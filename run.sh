unset LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/opt/data/private/retro/envs/lib
export PATH=/opt/data/private/anaconda/bin:$PATH

# conda相关（适配你的Anaconda路径）
# >>> conda initialize >>>
__conda_setup="$('/opt/data/private/anaconda/bin/conda' 'shell.bash' 'hook' 2> /dev/null)"
if [ $? -eq 0 ]; then
    eval "$__conda_setup"
else
    if [ -f "/opt/data/private/anaconda/etc/profile.d/conda.sh" ]; then
        . "/opt/data/private/anaconda/etc/profile.d/conda.sh"
    else
        export PATH="/opt/data/private/anaconda/bin:$PATH"
    fi
fi
unset __conda_setup
# <<< conda initialize <<<

# 关键修正：激活具体环境名（必须写完整环境名，不是envs目录！）
# 先执行 ls /opt/data/private/retro/envs 看环境名，比如是torch_env，就改成：
# conda activate /opt/data/private/retro/envs/torch_env
# 临时兼容：如果envs下只有一个环境，用source激活（避免conda activate报错）
conda activate /opt/data/private/retro/envs


# 你的程序设定
#### your running code
# 强制指定只用第0张卡
export DGLBACKEND=pytorch
export CUDA_VISIBLE_DEVICES=0,1,2,3

# 修正日志重定向，保留所有日志
python -u train.py \
  -data data2/seqdata \
  -save_model experiments/checkpoints/model \
  -train_from experiments/checkpoints2/model_step_130000.pt \
  -seed 42 \
  -gpu_ranks 0 1 2 3 \
  -world_size 4 \
  -master_port 25432 \
  -accum_count 1 \
  -batch_size 4096 \
  -learning_rate 2 \
  -report_every 100 \
  -save_checkpoint_steps 10000 \
  -keep_checkpoint 20 \
  -train_steps 500000 \
  -param_init 0 \
  -param_init_glorot \
  -max_generator_batches 32 \
  -batch_type tokens \
  -normalization tokens \
  -max_grad_norm 0 \
  -optim adam \
  -adam_beta1 0.9 \
  -adam_beta2 0.998 \
  -decay_method noam \
  -warmup_steps 8000 \
  -layers 4 \
  -rnn_size 256 \
  -word_vec_size 256 \
  -encoder_type transformer \
  -decoder_type transformer \
  -dropout 0.1 \
  -position_encoding \
  -share_embeddings \
  -global_attention general \
  -global_attention_function softmax \
  -self_attn_type scaled-dot \
  -heads 8 \
  -transformer_ff 2048 \
  > train2.out 2>&1