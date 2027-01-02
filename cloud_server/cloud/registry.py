"""Accepts edge servers, announces the cloud server on the network and keeps the list of live connections."""
from __future__ import annotations

import json
import socket
import threading
from typing import Dict, List, Tuple

from cosetedi.netlink import ACK, APP, ERROR, HELLO, PROTOCOL, RESP, FrameSocket


class EdgeLost(Exception):
    """An edge server disconnected or stopped answering control messages."""


class EdgeLink:
    """Connection to one edge server instance."""

    def __init__(self, link: FrameSocket, hello: dict, address: str):
        self.link, self.address = link, address
        self.name, self.instance, self.instances = hello["name"], hello["instance"], hello["instances"]
        self.device = hello["device"]
        self.host = address                            # one address = one physical device
        self.key = (address, self.instance)

    def request(self, kind: int, payload: bytes = b"", timeout: float = 300.0) -> dict:
        """Control message; waits for its acknowledgement and skips audit responses that arrive late."""
        try:
            self.link.send(kind, payload)
            while True:
                k, data = self.link.recv(timeout)
                if k == RESP:
                    continue
                if k == ERROR:
                    raise RuntimeError(f"{self.name}: {json.loads(data)['error']}")
                if k == ACK:
                    return json.loads(data)
                raise EdgeLost(f"{self.name} sent an unexpected message")
        except OSError as e:
            raise EdgeLost(f"{self.name} disconnected or did not answer") from e

    def alive(self) -> bool:
        """False if the other side has closed the connection (checked without waiting)."""
        s = self.link.sock
        try:
            s.setblocking(False)
            return s.recv(1, socket.MSG_PEEK) != b""
        except (BlockingIOError, InterruptedError):
            return True
        except OSError:
            return False


def local_addresses() -> List[str]:
    found = set()
    try:
        found.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))             # no packet is sent; selects the outgoing interface
        found.add(s.getsockname()[0])
    except OSError:
        pass
    finally:
        s.close()
    return sorted(a for a in found if not a.startswith("127."))


class EdgeRegistry:
    def __init__(self, port: int, discovery_port: int):
        self.port, self.discovery_port = port, discovery_port
        self._edges: Dict[Tuple[str, int], EdgeLink] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.prompt = ""                               # printed again after a connection message

    def start(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):     # Windows
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", self.port))
        srv.listen(64)
        self._srv = srv
        for fn in (self._accept_loop, self._announce_loop):
            threading.Thread(target=fn, daemon=True).start()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                sock, addr = self._srv.accept()
            except OSError:
                return
            threading.Thread(target=self._welcome, args=(sock, addr[0]), daemon=True).start()

    def _welcome(self, sock: socket.socket, address: str) -> None:
        link = FrameSocket(sock)
        try:
            kind, data = link.recv(10)
            hello = json.loads(data)
            if kind != HELLO or hello.get("protocol") != PROTOCOL:
                raise ValueError("different software version; copy the same release to both devices")
            edge = EdgeLink(link, hello, address)
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"\n[cloud] refused a connection from {address}: {e}", flush=True)
            link.close()
            return
        with self._lock:
            old = self._edges.get(edge.key)
            self._edges[edge.key] = edge
            n = len(self._edges)
        if old:
            old.link.close()
        print(f"\n[cloud] + edge server {edge.name} connected from {address}   (connected: {n})\n{self.prompt}", end="", flush=True)

    def _announce_loop(self) -> None:
        msg = json.dumps({"app": APP, "port": self.port}).encode()
        while not self._stop.is_set():
            for ip in local_addresses() or [""]:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                try:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                    s.bind((ip, 0))
                    s.sendto(msg, ("255.255.255.255", self.discovery_port))
                    if ip.count(".") == 3:
                        s.sendto(msg, (ip.rsplit(".", 1)[0] + ".255", self.discovery_port))
                except OSError:
                    pass
                finally:
                    s.close()
            self._stop.wait(1.0)

    def edges(self) -> List[EdgeLink]:
        """Live edge servers in a fixed order (device, instance number)."""
        with self._lock:
            for key in [k for k, e in self._edges.items() if not e.alive()]:
                self._edges.pop(key).link.close()
            return sorted(self._edges.values(), key=lambda e: (e.host, e.instance))

    def stop(self) -> None:
        self._stop.set()
        self._srv.close()
        for e in list(self._edges.values()):
            e.link.close()
