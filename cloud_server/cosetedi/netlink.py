"""Message framing over plain Python sockets, shared by the cloud server and the edge servers.

A frame is: length (4 bytes) | type (1 byte) | payload. `FrameSocket` keeps unread bytes in a
buffer, so a timeout in the middle of a frame never breaks the stream.
"""
from __future__ import annotations

import json
import socket
import struct
import time
from typing import Optional, Tuple

HELLO, SETUP, INSTALL, SCHEME, SELECT, AUDIT, RESP, STATS, FAULT, PING, RATES, ACK, ERROR, BYE = range(1, 15)
HEADER = struct.Struct(">IB")
MAX_FRAME = 1 << 30
APP = "coset-edi"                 # name used in discovery messages
PROTOCOL = 1


class FrameSocket:
    def __init__(self, sock: socket.socket):
        self.sock = sock
        self._buf = bytearray()
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)      # notice a peer that lost power
        for opt, seconds in (("TCP_KEEPIDLE", 10), ("TCP_KEEPINTVL", 5), ("TCP_KEEPCNT", 3)):
            if hasattr(socket, opt):
                sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, opt), seconds)

    def send(self, kind: int, payload: bytes = b"") -> int:
        """Send one frame; returns the bytes written, framing included."""
        self.sock.settimeout(60)
        self.sock.sendall(HEADER.pack(len(payload) + 1, kind) + payload)
        return HEADER.size + len(payload)

    def send_json(self, kind: int, obj) -> int:
        return self.send(kind, json.dumps(obj).encode())

    def recv(self, timeout: Optional[float] = None) -> Tuple[int, bytes]:
        """Next frame. Raises socket.timeout after `timeout` seconds, ConnectionError if the peer closed."""
        end = None if timeout is None else time.monotonic() + timeout
        self._fill(HEADER.size, end)
        n, kind = HEADER.unpack_from(self._buf)
        if not 1 <= n <= MAX_FRAME:
            raise ConnectionError("invalid frame length")
        total = HEADER.size + n - 1
        self._fill(total, end)
        payload = bytes(self._buf[HEADER.size:total])
        del self._buf[:total]
        return kind, payload

    def _fill(self, need: int, end: Optional[float]) -> None:
        while len(self._buf) < need:
            if end is None:
                self.sock.settimeout(None)
            else:
                left = end - time.monotonic()
                if left <= 0:
                    raise socket.timeout("no complete frame before the deadline")
                self.sock.settimeout(left)
            chunk = self.sock.recv(1 << 18)
            if not chunk:
                raise ConnectionError("connection closed by the other side")
            self._buf += chunk

    def close(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_RDWR)       # wakes a thread that is waiting on this socket
        except OSError:
            pass
        self.sock.close()
