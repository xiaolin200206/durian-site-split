"""SiteCast: target-free, locked and falsifiable forecasts of a model's accuracy at a new site.

The protocol has four steps:

1. hold out each site in turn and exclude it from training, early stopping and
   checkpoint selection (leave-one-site-out, LOSO);
2. forecast the next site's score as the range of the K held-out-site scores, at
   nominal level (K-1)/(K+1), with explicit predictions and failure criteria;
3. lock forecast, predictions, model hashes and test-set fingerprint before the new
   site is scored (and, ideally, before it is sampled);
4. verify the lock, score the new site once, and report every prediction.

See README.md for the command-line interface.
"""
__version__ = "1.0.0"

from . import evaluate, fingerprint, forecast, intervals, predictions  # noqa: E402,F401
from .forecast import make_forecast  # noqa: E402,F401
