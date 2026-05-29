""" Main entry point of the ONMT library """
from __future__ import division, print_function

import sys
try:
    import torchtext.data  # noqa: F401
except Exception:
    import types
    m = types.ModuleType("torchtext.data")
    from replace_torchtext.field import Field, RawField, ReversibleField, SubwordField, NestedField
    from replace_torchtext.iterator import Iterator, BucketIterator
    from replace_torchtext.dataset import Dataset, Example
    from replace_torchtext.batch import Batch, batch
    m.Field = Field
    m.RawField = RawField
    m.ReversibleField = ReversibleField
    m.SubwordField = SubwordField
    m.NestedField = NestedField
    m.Iterator = Iterator
    m.BucketIterator = BucketIterator
    m.Dataset = Dataset
    m.Example = Example
    m.Batch = Batch
    m.batch = batch
    sys.modules["torchtext.data"] = m

import onmt.inputters
import onmt.encoders
import onmt.decoders
import onmt.models
import onmt.utils
import onmt.modules
from onmt.trainer import Trainer
import onmt.utils.optimizers
onmt.utils.optimizers.Optim = onmt.utils.optimizers.Optimizer
sys.modules["onmt.Optim"] = onmt.utils.optimizers

# For Flake
__all__ = [onmt.inputters, onmt.encoders, onmt.decoders, onmt.models,
           onmt.utils, onmt.modules, "Trainer"]

__version__ = "0.4.1"
