"""Comparator schemes reconstructed from published edge-data-integrity (EDI) designs.

Every scheme implements `AuditScheme` (see `base.py`), so the proposed polynomial strategies,
the published-style baselines and matrix PoR run through one harness on the same objects,
placement, machine and (optionally) network.

The baselines are reconstructions from the published descriptions; they are not the authors'
code. Each class states which paper it follows and what was simplified or added.
"""
from .assurance import miss_probability, samples_for_detection
from .base import AuditScheme, SchemeInfo
from .hash_schemes import HMACCommon, HMACPerServer, MerkleSaltedRoot, MerkleSampled
from .algsig import AlgSigFresh, AlgSigTags
from .adapters import MatrixPoRScheme, PolynomialScheme
from .protected import MaskedScheme
from .registry import SCHEMES, make_scheme

__all__ = ["AuditScheme", "SchemeInfo", "HMACCommon", "HMACPerServer", "MerkleSaltedRoot", "MerkleSampled",
           "AlgSigTags", "AlgSigFresh", "PolynomialScheme", "MatrixPoRScheme", "MaskedScheme", "SCHEMES", "make_scheme",
           "miss_probability", "samples_for_detection"]
