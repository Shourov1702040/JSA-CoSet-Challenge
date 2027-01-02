"""Algebraic-signature comparators over the same field E used by the proposed design.

The algebraic signature of a block b = (b_0, ..., b_{B-1}) at a point a is
    sig_a(b) = sum_j b_j a^j,
which is linear: sig_a(sum_i c_i b_i) = sum_i c_i sig_a(b_i).

AlgSigTags  - EDI-SA (Qiao, Li, Wang, Yang, Ad Hoc Networks 2022), sampled batch auditing with
              algebraic signatures: the CS keeps a secret a and one tag T = sig_a(b) per block
              (preprocessing + state), samples s blocks with fresh coefficients c_i per server,
              the server returns the aggregated block mu = sum c_i b_i, and the CS accepts iff
              sig_a(mu) = sum c_i T_i. Localisation and the paper's improved sampling are omitted.
AlgSigFresh - EDI-DA (Ding, Li, Yang, Zhang, J. Syst. Archit. 2022) style: only elementary
              modular arithmetic, no stored tags; a fresh point a_i and sample per server, the
              server returns sig_{a_i}(mu) (16 B) and the CS recomputes it from the originals.
Both are reconstructions from the published descriptions, not the authors' code.
"""
from __future__ import annotations

import os
import time
from typing import Dict, List

import numpy as np

from ..encoding import Manifest, ObjectCatalog, StoredObject
from ..field import Ext4, ExtVec, P
from ..kernels import LimbTable, _pad_to
from .base import MISSING, AuditScheme, SchemeInfo, catalog_objects, manifest_objects, prg

SIG_BLOCK = 1366          # field elements per block (3 bytes each: about 4 KiB, as for the hash schemes)
E_SIZE = float(P) ** 4


def _limb_powers(alpha: Ext4, B: int) -> np.ndarray:
    return LimbTable.split(ExtVec.power_table(alpha, B))            # (B, 12)


def block_signatures(payload: np.ndarray, alpha: Ext4, B: int = SIG_BLOCK, TF=None) -> np.ndarray:
    """Tags of every block of one object: (nblocks, 4). Exact: 24-bit x 11-bit products, B < 2^18 terms."""
    TF = _limb_powers(alpha, B) if TF is None else TF
    X = _pad_to(np.asarray(payload, dtype=np.float64), B).reshape(-1, B)
    return LimbTable.combine(X @ TF, 4)


def signature_31bit(mu: np.ndarray, TF: np.ndarray) -> np.ndarray:
    """sig of a vector with entries < p (31 bits), split into 16-bit halves to stay exact."""
    lo = (mu & 0xFFFF).astype(np.float64)
    hi = (mu >> 16).astype(np.float64)
    s_lo = LimbTable.combine(lo[None] @ TF, 4)[0]
    s_hi = LimbTable.combine(hi[None] @ TF, 4)[0]
    return (s_lo + (s_hi << 16) % P) % P


class _Sampler:
    def __init__(self, B: int):
        self.B = B

    def index(self, manifest: Manifest):
        elems = [-(-e.nbytes // 3) for e in manifest.entries]
        counts = [max(1, -(-n // self.B)) for n in elems]
        starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        return starts

    def draw(self, seed: bytes, N: int, s: int):
        g = prg(seed, b"alg")
        idx = np.sort(g.choice(N, size=min(s, N), replace=False))
        coef = g.integers(1, P, size=idx.size, dtype=np.int64)
        return idx, coef

    def gather(self, objs: List[StoredObject], starts: np.ndarray, idx: np.ndarray) -> np.ndarray:
        B = self.B
        X = np.zeros((idx.size, B), dtype=np.int64)
        owner = np.searchsorted(starts, idx, side="right") - 1
        for r, (g, t) in enumerate(zip(idx, owner)):
            l = int(g - starts[t])
            seg = objs[int(t)].payload[l * B:(l + 1) * B]
            X[r, :seg.size] = seg
        return X


def aggregate_blocks(X: np.ndarray, coef: np.ndarray) -> np.ndarray:
    return ((coef[:, None] * X) % P).sum(axis=0) % P


class AlgSigTags(AuditScheme):
    info = SchemeInfo("algsig-tags", "EDI-SA-style algebraic signature", "algebraic signature", "sampled",
                      "per-server", "Qiao et al. 2022 (EDI-SA)",
                      "secret point, one 16 B tag per 4 KiB block kept by the CS; aggregated block returned")

    def __init__(self, samples: int = 460, block: int = SIG_BLOCK, alpha: Ext4 | None = None):
        self.s, self.B = samples, block
        self.alpha = alpha or Ext4.random()
        self.TF = _limb_powers(self.alpha, block)
        self.tags: Dict[tuple, np.ndarray] = {}
        self.sampler = _Sampler(block)

    def setup(self, catalog, manifests):
        t0 = time.perf_counter()
        for m in manifests.values():
            for e in m.entries:
                k = (e.object_id, e.version)
                if k not in self.tags:
                    self.tags[k] = block_signatures(catalog.get(*k).payload, self.alpha, self.B, self.TF)
        return time.perf_counter() - t0

    def update(self, catalog, obj):
        t0 = time.perf_counter()
        self.tags.pop((obj.object_id, obj.version - 1), None)
        self.tags[(obj.object_id, obj.version)] = block_signatures(obj.payload, self.alpha, self.B, self.TF)
        return time.perf_counter() - t0

    def state_bytes(self):
        return 16 + 16 * sum(t.shape[0] for t in self.tags.values())

    def units(self, manifest):
        return int(self.sampler.index(manifest)[-1])

    def samples(self, manifest):
        return min(self.s, self.units(manifest))

    def forgery_bound(self, manifest):
        return (self.B - 1) / (E_SIZE - 1)

    def challenges(self, manifests, rng):
        return {s: os.urandom(16) for s in manifests}

    def respond(self, store, manifest, chal):
        objs = manifest_objects(store, manifest)
        if objs is None:
            return MISSING
        starts = self.sampler.index(manifest)
        idx, coef = self.sampler.draw(chal, int(starts[-1]), self.s)
        mu = aggregate_blocks(self.sampler.gather(objs, starts, idx), coef)
        return mu.astype("<u4").tobytes()

    def check(self, prep, catalog, manifest, chal, resp):
        if len(resp) != 4 * self.B:
            return False
        mu = np.frombuffer(resp, dtype="<u4").astype(np.int64)
        starts = self.sampler.index(manifest)
        idx, coef = self.sampler.draw(chal, int(starts[-1]), self.s)
        owner = np.searchsorted(starts, idx, side="right") - 1
        keys = [(e.object_id, e.version) for e in manifest.entries]
        T = np.stack([self.tags[keys[int(t)]][int(g - starts[t])] for g, t in zip(idx, owner)])
        rhs = ((coef[:, None] * T) % P).sum(axis=0) % P
        return bool(np.array_equal(signature_31bit(mu, self.TF), rhs))


class AlgSigFresh(AuditScheme):
    info = SchemeInfo("algsig-fresh", "EDI-DA-style sampled signature", "algebraic signature", "sampled",
                      "per-server", "Ding et al. 2022 (EDI-DA)",
                      "no stored tags; fresh point and sample per server; CS recomputes from originals")

    def __init__(self, samples: int = 460, block: int = SIG_BLOCK):
        self.s, self.B = samples, block
        self.sampler = _Sampler(block)

    def units(self, manifest):
        return int(self.sampler.index(manifest)[-1])

    def samples(self, manifest):
        return min(self.s, self.units(manifest))

    def forgery_bound(self, manifest):
        return (self.B - 1) / (E_SIZE - 1)

    def challenges(self, manifests, rng):
        return {s: os.urandom(16) + Ext4.random(rng).to_bytes() for s in manifests}

    def _value(self, objs, manifest, chal) -> bytes:
        starts = self.sampler.index(manifest)
        idx, coef = self.sampler.draw(chal[:16], int(starts[-1]), self.s)
        mu = aggregate_blocks(self.sampler.gather(objs, starts, idx), coef)
        TF = _limb_powers(Ext4.from_bytes(chal[16:32]), self.B)
        return signature_31bit(mu, TF).astype("<u4").tobytes()

    def prepare(self, catalog, manifests, chals):
        return {s: self._value(catalog_objects(catalog, m), m, chals[s]) for s, m in manifests.items()}

    def respond(self, store, manifest, chal):
        objs = manifest_objects(store, manifest)
        if objs is None:
            return MISSING
        return self._value(objs, manifest, chal)

    def check(self, prep, catalog, manifest, chal, resp):
        return resp == prep[manifest.server_id]
