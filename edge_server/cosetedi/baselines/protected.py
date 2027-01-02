"""Response protection: per-server secret masking of a fingerprint (round-3 comparator).

With a common challenge every holder computes the same object values, so an observer could reuse
a peer's response. The simplest remedy uses the key each edge server already shares with the CS:
    polynomial fingerprints:  y_i = z_i + PRF(K_i^mask; round id, server id, manifest digest)  in E
    hash fingerprints:        y_i = HMAC(K_i^mask; round id, server id, manifest digest, z_i)
The first form is a Wegman-Carter authenticator whose universal hash is evaluated once per object
for all servers. K_i^mask is derived from the per-server key under its own label, separately from
the key that authenticates messages. Round identifiers must never repeat under one key.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import struct
from dataclasses import replace
from typing import Optional

import numpy as np

from ..field import P
from ..protocol import KeyRing
from .base import MISSING, AuditScheme


def mask_subkey(server_key: bytes) -> bytes:
    return hmac.new(server_key, b"cosetedi-mask-v1", hashlib.sha256).digest()


def prf_input(round_id: bytes, manifest) -> bytes:
    return round_id + struct.pack("<I", manifest.server_id) + manifest.digest()


def field_mask(key: bytes, msg: bytes) -> np.ndarray:
    """Pseudorandom element of E: 512 PRF bits, 128 per coordinate, reduced mod p (bias < 2^-96)."""
    d = hmac.digest(key, msg, "sha512")
    return np.array([int.from_bytes(d[16 * i:16 * (i + 1)], "little") % P for i in range(4)], dtype=np.int64)


class MaskedScheme(AuditScheme):
    """Wraps a full-coverage scheme; `kind` is "field" (additive mask in E) or "hash" (keyed finalisation)."""

    def __init__(self, inner: AuditScheme, name: str, label: str, kind: str = "field"):
        self.inner, self.kind = inner, kind
        self.info = replace(inner.info, name=name, label=label,
                            note=inner.info.note + "; response masked with a per-server secret PRF value")
        self.keyring: Optional[KeyRing] = KeyRing()
        self._es_key: Optional[bytes] = None
        self._round = os.urandom(16)

    # ---- key and round binding (CS: key ring; ES: only its own key)
    def bind_keyring(self, keyring: KeyRing) -> None:
        self.keyring = keyring

    def bind_server_key(self, key: bytes) -> None:
        self._es_key, self.keyring = mask_subkey(key), None

    def bind_round(self, round_id: bytes) -> None:
        self._round = round_id

    def _key(self, sid: int) -> bytes:
        return self._es_key if self._es_key is not None else mask_subkey(self.keyring.key(sid))

    # ---- round
    def setup(self, catalog, manifests):
        return self.inner.setup(catalog, manifests)

    def challenges(self, manifests, rng):
        return self.inner.challenges(manifests, rng)

    def prepare(self, catalog, manifests, chals):
        return self.inner.prepare(catalog, manifests, chals)

    def respond(self, store, manifest, chal):
        z = self.inner.respond(store, manifest, chal)
        if z == MISSING:
            return z
        k, msg = self._key(manifest.server_id), prf_input(self._round, manifest)
        if self.kind == "hash":
            return hmac.digest(k, msg + z, "sha256")
        v = (np.frombuffer(z, dtype="<u4").astype(np.int64) + field_mask(k, msg)) % P
        return v.astype("<u4").tobytes()

    def check(self, prep, catalog, manifest, chal, resp):
        k, msg = self._key(manifest.server_id), prf_input(self._round, manifest)
        if self.kind == "hash":
            return hmac.compare_digest(resp, hmac.digest(k, msg + self.inner.expected(prep, manifest), "sha256"))
        if len(resp) != 16:
            return False
        v = np.frombuffer(resp, dtype="<u4").astype(np.int64)
        if (v >= P).any():
            return False
        z = (v - field_mask(k, msg)) % P
        return self.inner.check(prep, catalog, manifest, chal, z.astype("<u4").tobytes())

    def forgery_bound(self, manifest):
        return self.inner.forgery_bound(manifest)
