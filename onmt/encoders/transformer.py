"""
Implementation of "Attention is All You Need"
"""

import torch.nn as nn
from onmt.GCN import *
from onmt.MYGCN import *
import time
import onmt
from onmt.MPNNs.MPNN import * 
import onmt.myutils as myutils
from onmt.encoders.encoder import EncoderBase
# from onmt.utils.misc import aeq
from onmt.modules.position_ffn import PositionwiseFeedForward
# from onmt.encoders import myutils
# from onmt.encoders.MPNN.MPNN import MPNN
from onmt.GATGATE import *
class TransformerEncoderLayer(nn.Module):
    """
    A single layer of the transformer encoder.

    Args:
        d_model (int): the dimension of keys/values/queries in
                   MultiHeadedAttention, also the input size of
                   the first-layer of the PositionwiseFeedForward.
        heads (int): the number of head for MultiHeadedAttention.
        d_ff (int): the second-layer of the PositionwiseFeedForward.
        dropout (float): dropout probability(0-1.0).
    """

    def __init__(self, d_model, heads, d_ff, dropout):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = onmt.modules.MultiHeadedAttention(
            heads, d_model, dropout=dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.layer_norm = onmt.modules.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs, mask):
        """
        Transformer Encoder Layer definition.

        Args:
            inputs (`FloatTensor`): `[batch_size x src_len x model_dim]`
            mask (`LongTensor`): `[batch_size x src_len x src_len]`

        Returns:
            (`FloatTensor`):

            * outputs `[batch_size x src_len x model_dim]`
        """
        input_norm = self.layer_norm(inputs)
        context, _ = self.self_attn(input_norm, input_norm, input_norm,
                                    mask=mask)
        out = self.dropout(context) + inputs
        return self.feed_forward(out)


class TransformerEncoder(EncoderBase):
    """
    The Transformer encoder from "Attention is All You Need".


    .. mermaid::

       graph BT
          A[input]
          B[multi-head self-attn]
          C[feed forward]
          O[output]
          A --> B
          B --> C
          C --> O

    Args:
        num_layers (int): number of encoder layers
        d_model (int): size of the model
        heads (int): number of heads
        d_ff (int): size of the inner FF layer
        dropout (float): dropout parameters
        embeddings (:obj:`onmt.modules.Embeddings`):
          embeddings to use, should have positional encodings

    Returns:
        (`FloatTensor`, `FloatTensor`):

        * embeddings `[src_len x batch_size x model_dim]`
        * memory_bank `[src_len x batch_size x model_dim]`
    """

    def __init__(self, num_layers, d_model, heads, d_ff,
                 dropout, embeddings):
        super(TransformerEncoder, self).__init__()
        self.num_layers = num_layers
        self.embeddings = embeddings
        self.transformer = nn.ModuleList(
            [TransformerEncoderLayer(d_model, heads, d_ff, dropout)
             for _ in range(num_layers)])
        self.layer_norm = onmt.modules.LayerNorm(d_model)
        #self.gcn = Net()
        self.gcn = GATGATE(21,256,4,2)
        # self.fc = nn.Linear(512, 256)
        
        # --- Improvement: Cross-Attention Fusion (Local + Global) ---
        # 1. Project graph embedding (256) to d_model for Attention calculation
        self.graph_proj = nn.Linear(256, d_model)
        
        # 2. Cross-Attention: Query=Seq, Key=Graph, Value=Graph
        self.fusion_attn = onmt.modules.MultiHeadedAttention(heads, d_model, dropout=dropout)
        
        # 3. Fusion Layer: Concatenate [Seq, Graph_Local, Graph_Global] -> d_model
        # Seq (d_model) + Graph_Local (256) + Graph_Global (d_model)
        # self.fusion_fc = nn.Linear(d_model + 256 + d_model, d_model)
        
        # --- Improvement: Gated Residual for Attention ---
        self.context_gate = nn.Linear(d_model + 256 + d_model, d_model)
        self.fusion_fc = nn.Linear(d_model + 256, d_model)
        
        self.fusion_norm = onmt.modules.LayerNorm(d_model)
        self.fusion_dropout = nn.Dropout(dropout)



    def forward(self, src, lengths=None):
        """ See :obj:`EncoderBase.forward()`"""
        gs = src[1]
 
        src = src[0]

     
        # SMILES = myutils.recover_to_smiles(src, myutils.inver_vocab, myutils.invalid_words)
        #emb2 = myutils.gcn_emb(self.gcn, gs)

        #emb2 = emb2.view(src.size(1), -1, 21)   # emb2 is batch graph node embeddings, so it need unbatch.
        
        emb = self.embeddings(src)

        out = emb.transpose(0, 1).contiguous()
        
        emb2 = myutils.gcn_emb(self.gcn, gs)
        emb2 = emb2.view(src.size(1), -1 , 256)
        
        # --- Improvement: Cross-Attention Fusion Implementation (Local + Global) ---
        
        # A. Prepare Global Context via Attention
        # 1. Project graph features to align with d_model
        graph_feat_proj = self.graph_proj(emb2) # [Batch, Len, d_model]
        
        # 2. Prepare mask
        words = src[:, :, 0].transpose(0, 1)
        w_batch, w_len = words.size()
        padding_idx = self.embeddings.word_padding_idx
        mask = words.data.eq(padding_idx).unsqueeze(1) \
            .expand(w_batch, w_len, w_len)
 
        # 3. Cross Attention: Seq queries Graph
        context, attn_weights = self.fusion_attn(
            key=graph_feat_proj, 
            value=graph_feat_proj, 
            query=out, 
            mask=mask
        )
      
        
        # B. Fusion Strategy: Gated Residual + Concatenation
        # We combine:
        # 1. out: Original Sequence Features (d_model)
        # 2. emb2: Original Local Graph Features (256) - Strong Inductive Bias!
        # 3. context: Global Graph Context (d_model) - New Info!
        
        # Calculate Gate
        gate_input = torch.cat((out, emb2, context), dim=2)
        z = torch.sigmoid(self.context_gate(gate_input))
        
        # Apply Gated Residual for Attention Context
        out = out + z * context
        
        # Fuse with Local Graph
        fusion_input = torch.cat((out, emb2), dim=2) # [Batch, Len, d_model + 256]
        
        # Compress back to d_model
        out = self.fusion_fc(fusion_input)
        out = self.fusion_dropout(out)
        out = self.fusion_norm(out)
        
        # ----------------------------------------------------------
        
        # out = torch.cat((out, emb2), dim = 2)
        # out = self.fc(out)
       
        # Run the forward pass of every layer of the tranformer.
  
        for i in range(self.num_layers):
            out = self.transformer[i](out, mask)
        out = self.layer_norm(out)
 
        return emb, out.transpose(0, 1).contiguous(), lengths

