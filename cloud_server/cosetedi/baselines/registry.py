"""Scheme registry: names used on the command line, in SETUP messages and in result files."""
from __future__ import annotations

from typing import Callable, Dict

from .adapters import MatrixPoRScheme, PolynomialScheme
from .algsig import AlgSigFresh, AlgSigTags
from .base import AuditScheme
from .hash_schemes import HMACCommon, HMACPerServer, MerkleSaltedRoot, MerkleSampled
from .protected import MaskedScheme

SCHEMES: Dict[str, Callable[..., AuditScheme]] = {
    "coset": lambda **kw: PolynomialScheme("coset"),
    "common": lambda **kw: PolynomialScheme("common"),
    "coset-masked": lambda **kw: MaskedScheme(PolynomialScheme("coset"), "coset-masked", "Masked coset points"),
    "common-masked": lambda **kw: MaskedScheme(PolynomialScheme("common"), "common-masked", "Masked common point"),
    "hash-common-masked": lambda **kw: MaskedScheme(HMACCommon(), "hash-common-masked", "Masked common HMAC", "hash"),
    "blake2-common-masked": lambda **kw: MaskedScheme(HMACCommon("blake2b"), "blake2-common-masked",
                                                      "Masked common BLAKE2b", "hash"),
    "blake2-per-server": lambda **kw: HMACPerServer("blake2b"),
    "independent": lambda **kw: PolynomialScheme("independent"),
    "hmac-common": lambda **kw: HMACCommon(),
    "hmac-per-server": lambda **kw: HMACPerServer(),
    "merkle-root": lambda **kw: MerkleSaltedRoot(),
    "merkle-sampled": lambda **kw: MerkleSampled(samples=kw.get("samples", 460)),
    "algsig-tags": lambda **kw: AlgSigTags(samples=kw.get("samples", 460)),
    "algsig-fresh": lambda **kw: AlgSigFresh(samples=kw.get("samples", 460)),
    "matrix": lambda **kw: MatrixPoRScheme(rows=kw.get("rows", 1024)),
}


def make_scheme(name: str, **kw) -> AuditScheme:
    if name not in SCHEMES:
        raise KeyError(f"unknown scheme {name!r}; choose from {sorted(SCHEMES)}")
    return SCHEMES[name](**kw)
