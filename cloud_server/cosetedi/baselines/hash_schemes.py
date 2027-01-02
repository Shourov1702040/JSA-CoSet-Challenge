"""Hash-based comparators (SHA-256 / HMAC-SHA256 from the platform's OpenSSL).

HMACCommon     - MVMS-HMAC (Qin, Miao, Chen, J. Mach. Learn. Inf. Secur. 2025): a fresh key K per
                 round is sent to every edge server; each returns HMAC(K, d) for its cached items,
                 aggregated; the vendor computes HMAC(K, d) once per original. Full coverage,
                 common challenge. We aggregate by hashing the ordered list of item MACs (32 B).
HMACPerServer  - the per-server-key variant of the same idea (fresh K_i per server), built for this
                 comparison as the hash analogue of independent polynomial points: responses differ
                 across holders, so the CS must hash every copy.
MerkleSaltedRoot - MEDI-V (Islam et al., IEEE TMC 2025): the vendor builds a Merkle hash tree over
                 the original, the edge server rebuilds it from its replica and returns the root.
                 We add a fresh per-round salt in every leaf so that a stored root cannot be
                 replayed; the vendor builds one tree per original per round (shared by holders).
MerkleSampled  - sampled Merkle/VMHT auditing in the style of EDI-V (Li et al., IEEE TPDS 2021)
                 and OR-EDI: the server hashes s sampled salted blocks; the CS recomputes the same
                 blocks from its originals. Per-server salt and sample; assurance is probabilistic.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import struct
from typing import Dict, List

import numpy as np

from ..encoding import Manifest, ObjectCatalog, StoredObject
from .base import MISSING, AuditScheme, SchemeInfo, catalog_objects, manifest_objects, prg

HASH_BLOCK = 4096


def _item_header(o: StoredObject) -> bytes:
    return struct.pack("<IIQ", o.object_id, o.version, o.nbytes)


def item_mac(key: bytes, o: StoredObject, algo: str = "sha256") -> bytes:
    """Keyed hash of one item: HMAC-SHA256, or BLAKE2b in its keyed mode (no CPU SHA instructions needed)."""
    if algo == "blake2b":
        h = hashlib.blake2b(_item_header(o), key=key, digest_size=32)
    else:
        h = hmac.new(key, _item_header(o), hashlib.sha256)
    h.update(o.raw_bytes())
    return h.digest()


def aggregate(digests: List[bytes]) -> bytes:
    return hashlib.sha256(b"".join(digests)).digest()


class HMACCommon(AuditScheme):
    info = SchemeInfo("hmac-common", "MVMS-HMAC (common key)", "keyed hash", "full", "common",
                      "Qin et al. 2025 (MVMS-HMAC)",
                      "item MACs aggregated by hashing the ordered list")

    def __init__(self, algo: str = "sha256"):
        self.algo = algo

    def challenges(self, manifests, rng):
        k = os.urandom(16)
        return {s: k for s in manifests}

    def prepare(self, catalog, manifests, chals):
        key = next(iter(chals.values()))
        done: Dict[tuple, bytes] = {}
        for m in manifests.values():
            for e in m.entries:
                kk = (e.object_id, e.version)
                if kk not in done:
                    done[kk] = item_mac(key, catalog.get(*kk), self.algo)
        return done

    def respond(self, store, manifest, chal):
        objs = manifest_objects(store, manifest)
        if objs is None:
            return MISSING
        return aggregate([item_mac(chal, o, self.algo) for o in objs])

    def expected(self, prep, manifest):
        return aggregate([prep[(e.object_id, e.version)] for e in manifest.entries])

    def check(self, prep, catalog, manifest, chal, resp):
        return hmac.compare_digest(resp, self.expected(prep, manifest))


class HMACPerServer(HMACCommon):
    info = SchemeInfo("hmac-per-server", "HMAC (per-server key)", "keyed hash", "full", "per-server",
                      "per-server-key variant of MVMS-HMAC (this comparison)",
                      "CS hashes every copy; no work is shared between holders")

    def challenges(self, manifests, rng):
        return {s: os.urandom(16) for s in manifests}

    def prepare(self, catalog, manifests, chals):
        return {s: aggregate([item_mac(chals[s], o, self.algo) for o in catalog_objects(catalog, m)])
                for s, m in manifests.items()}

    def expected(self, prep, manifest):
        return prep[manifest.server_id]

    def check(self, prep, catalog, manifest, chal, resp):
        return hmac.compare_digest(resp, prep[manifest.server_id])


def merkle_root(salt: bytes, o: StoredObject, block: int = HASH_BLOCK) -> bytes:
    raw = memoryview(o.raw_bytes())
    sha = hashlib.sha256
    level = [sha(salt + struct.pack("<Q", i) + raw[off:off + block]).digest()
             for i, off in enumerate(range(0, max(1, len(raw)), block))]
    while len(level) > 1:
        nxt = [sha(b"\x01" + level[i] + level[i + 1]).digest() for i in range(0, len(level) - 1, 2)]
        if len(level) % 2:
            nxt.append(level[-1])
        level = nxt
    return sha(b"\x02" + salt + _item_header(o) + level[0]).digest()


class MerkleSaltedRoot(AuditScheme):
    info = SchemeInfo("merkle-root", "MEDI-V-style MHT root", "Merkle tree", "full", "common",
                      "Islam et al. 2025 (MEDI-V)",
                      "fresh per-round salt added to every leaf; 4 KiB leaves")

    def challenges(self, manifests, rng):
        salt = os.urandom(16)
        return {s: salt for s in manifests}

    def prepare(self, catalog, manifests, chals):
        salt = next(iter(chals.values()))
        done: Dict[tuple, bytes] = {}
        for m in manifests.values():
            for e in m.entries:
                kk = (e.object_id, e.version)
                if kk not in done:
                    done[kk] = merkle_root(salt, catalog.get(*kk))
        return done

    def respond(self, store, manifest, chal):
        objs = manifest_objects(store, manifest)
        if objs is None:
            return MISSING
        return aggregate([merkle_root(chal, o) for o in objs])

    def check(self, prep, catalog, manifest, chal, resp):
        return hmac.compare_digest(resp, aggregate([prep[(e.object_id, e.version)] for e in manifest.entries]))


class _BlockIndex:
    """Global block numbering over a server batch (manifest order)."""

    def __init__(self, manifest: Manifest, block: int):
        self.counts = [max(1, -(-e.nbytes // block)) for e in manifest.entries]
        self.starts = np.concatenate([[0], np.cumsum(self.counts)]).astype(np.int64)
        self.N = int(self.starts[-1])

    def locate(self, g: int):
        t = int(np.searchsorted(self.starts, g, side="right") - 1)
        return t, int(g - self.starts[t])


class MerkleSampled(AuditScheme):
    info = SchemeInfo("merkle-sampled", "EDI-V-style sampled hash", "Merkle tree", "sampled", "per-server",
                      "Li et al. 2021 (EDI-V); OR-EDI",
                      "server hashes s sampled salted 4 KiB blocks; CS recomputes them from originals")

    def __init__(self, samples: int = 460, block: int = HASH_BLOCK):
        self.s, self.block = samples, block

    def units(self, manifest):
        return _BlockIndex(manifest, self.block).N

    def samples(self, manifest):
        return min(self.s, self.units(manifest))

    def _indices(self, chal: bytes, N: int) -> np.ndarray:
        return np.sort(prg(chal, b"idx").choice(N, size=min(self.s, N), replace=False))

    def _digest(self, objs: List[StoredObject], manifest: Manifest, chal: bytes) -> bytes:
        bi = _BlockIndex(manifest, self.block)
        h = hashlib.sha256(chal)
        raws = {}
        for g in self._indices(chal, bi.N):
            t, l = bi.locate(int(g))
            if t not in raws:
                raws[t] = memoryview(objs[t].raw_bytes())
            h.update(struct.pack("<Q", int(g)))
            h.update(raws[t][l * self.block:(l + 1) * self.block])
        return h.digest()

    def challenges(self, manifests, rng):
        return {s: os.urandom(16) for s in manifests}

    def prepare(self, catalog, manifests, chals):
        return {s: self._digest(catalog_objects(catalog, m), m, chals[s]) for s, m in manifests.items()}

    def respond(self, store, manifest, chal):
        objs = manifest_objects(store, manifest)
        if objs is None:
            return MISSING
        return self._digest(objs, manifest, chal)

    def check(self, prep, catalog, manifest, chal, resp):
        return hmac.compare_digest(resp, prep[manifest.server_id])
