"""cosetedi: replica-aware coset challenges for edge data integrity verification.

Reference implementation accompanying the manuscript
"Sharing Cloud Verification Work Across Replicated Edge Caches with Coset Challenges".

BLAS threading is pinned to one thread by default so that timings are reproducible;
set OPENBLAS_NUM_THREADS (or the other variables below) before import to override.
"""
import os as _os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_var, "1")

__version__ = "1.0.0"

from .field import BabyBear, Ext4, ExtVec  # noqa: E402,F401
