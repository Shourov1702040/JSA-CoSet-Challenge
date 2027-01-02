"""Wire protocol: challenges, responses and their authentication.

Challenge (91 + 16 t bytes):
    version u8 | kind u8 | round_id 16B | server_id u32 | manifest_digest 32B | t u8 |
    t points (16B each) | deadline_ms u32 | HMAC-SHA256 32B
Response (60 + 16 c bytes for c returned field values; c = t, or c = r rows for matrix PoR):
    version u8 | round_id 16B | server_id u32 | status u8 | count u16 | values (16B each) |
    es_compute_us u32 | HMAC-SHA256 32B

Session binding: each message is authenticated with a per-server key derived from a
master secret, over every field, so a response is bound to (round, server, manifest).
A fresh point and an authenticated round identifier serve different purposes: the point
makes the expected value unpredictable; the round identifier and MAC bind the message.
"""
from __future__ import annotations

import enum
import hashlib
import hmac
import os
import struct
from dataclasses import dataclass, field
from typing import List

from .field import Ext4

VERSION = 1


class Status(enum.IntEnum):
    OK = 0
    MISSING_OBJECT = 1
    STALE_MANIFEST = 2
    BAD_MAC = 3
    ERROR = 4


class Verdict(enum.Enum):
    PASS = "pass"
    FAIL_MISMATCH = "fail-mismatch"
    FAIL_MISSING = "fail-missing"
    FAIL_STALE = "fail-stale"
    FAIL_AUTH = "fail-auth"
    TIMEOUT = "timeout"


class KeyRing:
    def __init__(self, master: bytes | None = None):
        self.master = master or os.urandom(32)

    def key(self, server_id: int) -> bytes:
        return hmac.new(self.master, b"es-key" + struct.pack("<I", server_id), hashlib.sha256).digest()


@dataclass
class Challenge:
    round_id: bytes
    server_id: int
    manifest_digest: bytes
    points: List[Ext4]
    deadline_ms: int = 5000
    kind: int = 0              # 0 = polynomial fingerprint, 1 = matrix PoR
    mac: bytes = b""

    def body(self) -> bytes:
        return (struct.pack("<BB", VERSION, self.kind) + self.round_id + struct.pack("<I", self.server_id)
                + self.manifest_digest + struct.pack("<B", len(self.points))
                + b"".join(p.to_bytes() for p in self.points) + struct.pack("<I", self.deadline_ms))

    def sign(self, key: bytes) -> "Challenge":
        self.mac = hmac.new(key, self.body(), hashlib.sha256).digest()
        return self

    def verify(self, key: bytes) -> bool:
        return hmac.compare_digest(self.mac, hmac.new(key, self.body(), hashlib.sha256).digest())

    def to_bytes(self) -> bytes:
        return self.body() + self.mac

    @staticmethod
    def from_bytes(b: bytes) -> "Challenge":
        ver, kind = struct.unpack_from("<BB", b, 0)
        if ver != VERSION:
            raise ValueError("unsupported protocol version")
        rid = b[2:18]
        (sid,) = struct.unpack_from("<I", b, 18)
        dig = b[22:54]
        (t,) = struct.unpack_from("<B", b, 54)
        pts = [Ext4.from_bytes(b[55 + 16 * i:71 + 16 * i]) for i in range(t)]
        off = 55 + 16 * t
        (dl,) = struct.unpack_from("<I", b, off)
        return Challenge(rid, sid, dig, pts, dl, kind, b[off + 4:off + 36])


@dataclass
class Response:
    round_id: bytes
    server_id: int
    status: Status
    values: List[Ext4] = field(default_factory=list)
    es_compute_us: int = 0
    mac: bytes = b""

    def body(self) -> bytes:
        return (struct.pack("<B", VERSION) + self.round_id
                + struct.pack("<IBH", self.server_id, int(self.status), len(self.values))
                + b"".join(v.to_bytes() for v in self.values) + struct.pack("<I", self.es_compute_us))

    def sign(self, key: bytes) -> "Response":
        self.mac = hmac.new(key, self.body(), hashlib.sha256).digest()
        return self

    def verify(self, key: bytes) -> bool:
        return hmac.compare_digest(self.mac, hmac.new(key, self.body(), hashlib.sha256).digest())

    def to_bytes(self) -> bytes:
        return self.body() + self.mac

    @staticmethod
    def from_bytes(b: bytes) -> "Response":
        rid = b[1:17]
        sid, st, cnt = struct.unpack_from("<IBH", b, 17)
        vals = [Ext4.from_bytes(b[24 + 16 * i:40 + 16 * i]) for i in range(cnt)]
        off = 24 + 16 * cnt
        (us,) = struct.unpack_from("<I", b, off)
        return Response(rid, sid, Status(st), vals, us, b[off + 4:off + 36])


def new_round_id() -> bytes:
    return os.urandom(16)


@dataclass
class SchemeChallenge:
    """Generic envelope for any `AuditScheme` (used by the comparison over the network).

    version u8 | kind=2 u8 | round_id 16B | server_id u32 | manifest_digest 32B | len u16 |
    payload | deadline_ms u32 | HMAC-SHA256 32B          (92 + len bytes)
    """
    round_id: bytes
    server_id: int
    manifest_digest: bytes
    payload: bytes
    deadline_ms: int = 5000
    mac: bytes = b""

    def body(self) -> bytes:
        return (struct.pack("<BB", VERSION, 2) + self.round_id + struct.pack("<I", self.server_id)
                + self.manifest_digest + struct.pack("<H", len(self.payload)) + self.payload
                + struct.pack("<I", self.deadline_ms))

    def sign(self, key: bytes) -> "SchemeChallenge":
        self.mac = hmac.new(key, self.body(), hashlib.sha256).digest()
        return self

    def verify(self, key: bytes) -> bool:
        return hmac.compare_digest(self.mac, hmac.new(key, self.body(), hashlib.sha256).digest())

    def to_bytes(self) -> bytes:
        return self.body() + self.mac

    @staticmethod
    def from_bytes(b: bytes) -> "SchemeChallenge":
        rid = b[2:18]
        (sid,) = struct.unpack_from("<I", b, 18)
        dig = b[22:54]
        (n,) = struct.unpack_from("<H", b, 54)
        payload = b[56:56 + n]
        (dl,) = struct.unpack_from("<I", b, 56 + n)
        return SchemeChallenge(rid, sid, dig, payload, dl, b[60 + n:92 + n])


@dataclass
class SchemeResponse:
    """version u8 | round_id 16B | server_id u32 | status u8 | len u32 | blob | es_compute_us u32 | HMAC 32B
    (62 + len bytes)."""
    round_id: bytes
    server_id: int
    status: Status
    blob: bytes = b""
    es_compute_us: int = 0
    mac: bytes = b""

    def body(self) -> bytes:
        return (struct.pack("<B", VERSION) + self.round_id
                + struct.pack("<IBI", self.server_id, int(self.status), len(self.blob)) + self.blob
                + struct.pack("<I", self.es_compute_us))

    def sign(self, key: bytes) -> "SchemeResponse":
        self.mac = hmac.new(key, self.body(), hashlib.sha256).digest()
        return self

    def verify(self, key: bytes) -> bool:
        return hmac.compare_digest(self.mac, hmac.new(key, self.body(), hashlib.sha256).digest())

    def to_bytes(self) -> bytes:
        return self.body() + self.mac

    @staticmethod
    def from_bytes(b: bytes) -> "SchemeResponse":
        rid = b[1:17]
        sid, st, n = struct.unpack_from("<IBI", b, 17)
        blob = b[26:26 + n]
        (us,) = struct.unpack_from("<I", b, 26 + n)
        return SchemeResponse(rid, sid, Status(st), blob, us, b[30 + n:62 + n])
