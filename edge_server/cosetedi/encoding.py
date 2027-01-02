"""Object encoding, batch layout and manifests.

Payload packing: 3 bytes per base-field element (values < 2^24 < p), so the map from
byte strings of a given length to field vectors is injective. The last element is
zero-padded; the true byte length is carried in the header, so padding is unambiguous.

Header: 6 base-field elements of 24 bits each
    [DOMAIN_TAG, id_hi, id_lo, version, len_hi, len_lo]
which encodes object identifiers < 2^48, versions < 2^24 and byte lengths < 2^48
injectively. A batch is the concatenation, in manifest order, of header + payload for
each entry, so its degree bound L = sum(6 + n_j) is fixed by the manifest.
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

BYTES_PER_ELEMENT = 3
HEADER_ELEMENTS = 6
P_FIELD = 15 * (1 << 27) + 1      # BabyBear prime (also in field.py)
DOMAIN_TAG = 0xC05E7A           # fixed 24-bit tag for this protocol version
MASK24 = (1 << 24) - 1


def elements_for_bytes(nbytes: int) -> int:
    return (nbytes + BYTES_PER_ELEMENT - 1) // BYTES_PER_ELEMENT


def pack_bytes(data: bytes | np.ndarray) -> np.ndarray:
    """Pack bytes into a float64 vector of 24-bit integers (exact in float64)."""
    raw = np.frombuffer(data, dtype=np.uint8) if not isinstance(data, np.ndarray) else data.astype(np.uint8)
    n = elements_for_bytes(raw.size)
    buf = np.zeros(n * BYTES_PER_ELEMENT + 1, dtype=np.uint8)          # zero padding, one spare byte
    buf[: raw.size] = raw
    words = np.ndarray((n,), dtype="<u4", buffer=buf, strides=(BYTES_PER_ELEMENT,))   # overlapping 32-bit reads
    return (words & MASK24).astype(np.float64)


def header_elements(object_id: int, version: int, nbytes: int) -> np.ndarray:
    if not (0 <= object_id < 1 << 48 and 0 <= version < 1 << 24 and 0 <= nbytes < 1 << 48):
        raise ValueError("header field out of range")
    return np.array([DOMAIN_TAG, object_id >> 24, object_id & MASK24, version,
                     nbytes >> 24, nbytes & MASK24], dtype=np.int64)


@dataclass
class StoredObject:
    """One version of an object: its identity and its packed payload."""
    object_id: int
    version: int
    nbytes: int
    payload: np.ndarray            # float64 vector of 24-bit integers
    raw: Optional[bytes] = None    # original bytes (kept for hash-based baselines)

    @property
    def n(self) -> int:
        return int(self.payload.size)

    @property
    def header(self) -> np.ndarray:
        return header_elements(self.object_id, self.version, self.nbytes)

    @staticmethod
    def from_bytes(object_id: int, version: int, data: bytes) -> "StoredObject":
        return StoredObject(object_id, version, len(data), pack_bytes(data), bytes(data))

    def copy(self) -> "StoredObject":
        return StoredObject(self.object_id, self.version, self.nbytes, self.payload.copy(), self.raw)

    def raw_bytes(self) -> bytes:
        """Original bytes (rebuilt from the packed payload if they were not kept)."""
        if self.raw is not None:
            return self.raw
        v = self.payload.astype(np.uint32)
        b = np.stack([v & 255, (v >> 8) & 255, (v >> 16) & 255], axis=1).astype(np.uint8).reshape(-1)
        return b[: self.nbytes].tobytes()


@dataclass(frozen=True)
class ManifestEntry:
    object_id: int
    version: int
    nbytes: int

    @property
    def n(self) -> int:
        return elements_for_bytes(self.nbytes)

    @property
    def length(self) -> int:
        return HEADER_ELEMENTS + self.n


@dataclass
class Manifest:
    """Ordered list of (object, version, length) a server must hold; agreed at placement time."""
    server_id: int
    entries: List[ManifestEntry] = field(default_factory=list)

    def canonical(self) -> "Manifest":
        return Manifest(self.server_id, sorted(self.entries, key=lambda e: e.object_id))

    def digest(self) -> bytes:
        h = hashlib.sha256()
        h.update(b"cosetedi-manifest-v1")
        h.update(struct.pack("<II", self.server_id, len(self.entries)))
        for e in self.entries:
            h.update(struct.pack("<QIQ", e.object_id, e.version, e.nbytes))
        return h.digest()

    @property
    def batch_length(self) -> int:
        return sum(e.length for e in self.entries)

    def offsets(self) -> List[int]:
        out, off = [], 0
        for e in self.entries:
            out.append(off)
            off += e.length
        return out

    def to_wire(self) -> bytes:
        body = struct.pack("<II", self.server_id, len(self.entries))
        return body + b"".join(struct.pack("<QIQ", e.object_id, e.version, e.nbytes) for e in self.entries)

    @staticmethod
    def from_wire(b: bytes) -> "Manifest":
        sid, cnt = struct.unpack_from("<II", b, 0)
        ents = [ManifestEntry(*struct.unpack_from("<QIQ", b, 8 + 20 * i)) for i in range(cnt)]
        return Manifest(sid, ents)


class ObjectCatalog:
    """Originals held by the cloud server, keyed by (object_id, version)."""

    def __init__(self) -> None:
        self._objs: Dict[Tuple[int, int], StoredObject] = {}

    def put(self, obj: StoredObject) -> None:
        self._objs[(obj.object_id, obj.version)] = obj

    def get(self, object_id: int, version: int) -> StoredObject:
        return self._objs[(object_id, version)]

    def entry(self, object_id: int, version: int) -> ManifestEntry:
        o = self.get(object_id, version)
        return ManifestEntry(o.object_id, o.version, o.nbytes)

    def __contains__(self, key: Tuple[int, int]) -> bool:
        return key in self._objs

    def __len__(self) -> int:
        return len(self._objs)


def batch_vector(objs: Sequence[StoredObject]) -> np.ndarray:
    """Full concatenated batch (for reference checks on small inputs only)."""
    parts = []
    for o in objs:
        parts.append(o.header.astype(np.float64))
        parts.append(o.payload)
    return np.concatenate(parts) if parts else np.zeros(0)


def synthetic_bytes(seed: int, object_id: int, version: int, nbytes: int) -> bytes:
    """Deterministic pseudo-random content, reproducible on every node from (seed, id, version)."""
    rng = np.random.Generator(np.random.PCG64([seed, object_id, version]))
    return rng.integers(0, 256, size=nbytes, dtype=np.uint8).tobytes()


def synthetic_object(seed: int, object_id: int, version: int, nbytes: int) -> StoredObject:
    return StoredObject.from_bytes(object_id, version, synthetic_bytes(seed, object_id, version, nbytes))


def flatten(xs: Iterable[Iterable]) -> list:
    return [y for x in xs for y in x]


class FieldCipher:
    """Field-uniform encoding for private artifacts (end-to-end encrypted objects).

    c_t = m_t + k_t (mod p), with m the 24-bit packed plaintext and k_t a keystream that is
    uniform on F_p. Edge servers store and serve c (4 bytes per element); clients or enclaves
    holding the object key decrypt. Without the key, c is (computationally) uniform on F_p^n,
    which is the data model of the non-transferability theorem. One key per object (not per
    replica) keeps replicas identical, so coset challenges still share the CS work.

    The keystream here comes from SHAKE-256 seeding NumPy's Philox generator, which is adequate
    for benchmarks only; a deployment would use AES-CTR with rejection sampling to F_p.
    The evaluation kernel stays exact for 31-bit data: 31-bit x 11-bit limbs, 1024-term sums < 2^53.
    """

    def __init__(self, key: bytes):
        self.key = key

    def keystream(self, object_id: int, version: int, n: int) -> np.ndarray:
        import hashlib
        seed = int.from_bytes(hashlib.shake_256(self.key + struct.pack("<QI", object_id, version)).digest(16), "little")
        g = np.random.Generator(np.random.Philox(key=seed))
        return g.integers(0, P_FIELD, size=n, dtype=np.int64)

    def encrypt(self, obj: StoredObject) -> StoredObject:
        k = self.keystream(obj.object_id, obj.version, obj.n)
        c = (obj.payload.astype(np.int64) + k) % P_FIELD
        return StoredObject(obj.object_id, obj.version, obj.nbytes, c.astype(np.float64),
                            c.astype("<u4").tobytes())

    def decrypt(self, obj: StoredObject) -> bytes:
        k = self.keystream(obj.object_id, obj.version, obj.n)
        m = ((obj.payload.astype(np.int64) - k) % P_FIELD).astype(np.uint32)
        b = np.stack([m & 255, (m >> 8) & 255, (m >> 16) & 255], axis=1).astype(np.uint8).reshape(-1)
        return b[: obj.nbytes].tobytes()
