"""Common interface for every audit scheme in the comparison.

Round structure (identical for all schemes):
    chals = scheme.challenges(manifests, rng)                    CS, before sending
    prep  = scheme.prepare(catalog, manifests, chals)            CS work that needs no response
    resp  = scheme.respond(store, manifest, chals[s])            ES s
    ok    = scheme.check(prep, catalog, manifests[s], chals[s], resp)   CS work per response
CS computation per round = prepare + sum of checks. Preprocessing (`setup`) and persistent
verification metadata (`state_bytes`) are reported separately, as is the cost of refreshing
metadata after an object is replaced (`update`).
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from ..encoding import Manifest, ObjectCatalog, StoredObject


@dataclass(frozen=True)
class SchemeInfo:
    name: str            # short identifier used in results
    label: str           # label used in figures and tables
    family: str          # "proposed", "keyed hash", "Merkle tree", "algebraic signature", "matrix PoR"
    coverage: str        # "full" or "sampled"
    challenge: str       # "common", "per-server", "coset"
    source: str          # the published design it follows
    note: str = ""       # what the reconstruction adds or simplifies


class AuditScheme(ABC):
    info: SchemeInfo

    # ---- preprocessing and persistent state (default: none)
    def setup(self, catalog: ObjectCatalog, manifests: Dict[int, Manifest]) -> float:
        return 0.0

    def state_bytes(self) -> int:
        return 0

    def update(self, catalog: ObjectCatalog, obj: StoredObject) -> float:
        """Seconds to refresh verification metadata after `obj` replaces an older version."""
        return 0.0

    # ---- secrets and round identity (used only by masked schemes)
    def bind_keyring(self, keyring) -> None:
        """CS side: per-server keys."""

    def bind_server_key(self, key: bytes) -> None:
        """ES side: this server's own key."""

    def bind_round(self, round_id: bytes) -> None:
        """Both sides: the authenticated round identifier."""

    # ---- one round
    @abstractmethod
    def challenges(self, manifests: Dict[int, Manifest], rng: np.random.Generator) -> Dict[int, bytes]:
        ...

    def prepare(self, catalog: ObjectCatalog, manifests: Dict[int, Manifest], chals: Dict[int, bytes]):
        return None

    @abstractmethod
    def respond(self, store: Dict[int, StoredObject], manifest: Manifest, chal: bytes) -> bytes:
        ...

    @abstractmethod
    def check(self, prep, catalog: ObjectCatalog, manifest: Manifest, chal: bytes, resp: bytes) -> bool:
        ...

    # ---- assurance
    def units(self, manifest: Manifest) -> int:
        """Number of sampling units in a server batch (full-coverage schemes: 1 unit = whole batch)."""
        return 1

    def samples(self, manifest: Manifest) -> int:
        return self.units(manifest)

    def forgery_bound(self, manifest: Manifest) -> float:
        """Probability that a wrong batch is accepted when every unit is read (cryptographic term)."""
        return 2.0 ** -128

    def miss_probability(self, manifest: Manifest, bad_units: int) -> float:
        """One-round probability that b corrupted units go undetected (sampling term + forgery term)."""
        from .assurance import miss_probability
        if self.info.coverage == "full":
            return self.forgery_bound(manifest)
        return min(1.0, miss_probability(self.units(manifest), bad_units, self.samples(manifest))
                   + self.forgery_bound(manifest))


def prg(seed: bytes, label: bytes) -> np.random.Generator:
    """Deterministic generator derived from a challenge seed with SHAKE-128 (benchmark use;
    a deployment would use a keyed PRF such as AES-CTR for indices and coefficients)."""
    key = int.from_bytes(hashlib.shake_128(label + seed).digest(16), "little")
    return np.random.Generator(np.random.Philox(key=key))


def manifest_objects(store: Dict[int, StoredObject], manifest: Manifest) -> Optional[List[StoredObject]]:
    out = []
    for e in manifest.entries:
        o = store.get(e.object_id)
        if o is None or o.version != e.version:
            return None
        out.append(o)
    return out


def catalog_objects(catalog: ObjectCatalog, manifest: Manifest) -> List[StoredObject]:
    return [catalog.get(e.object_id, e.version) for e in manifest.entries]


MISSING = b"\x00MISSING"
