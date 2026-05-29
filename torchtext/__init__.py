from . import data
from . import utils
from . import vocab

# Optional: datasets may rely on legacy interfaces like TabularDataset.
# To keep core usage (data, utils, vocab) available even when datasets'
# internals don't match, load it lazily and ignore failures.
try:
    from . import datasets  # noqa: F401
except Exception:
    datasets = None

__version__ = '0.3.1'

__all__ = ['data', 'utils', 'vocab'] + (['datasets'] if datasets is not None else [])
