"""Finds the cloud server on the local network from the messages it broadcasts."""
from __future__ import annotations

import json
import socket
import time
from typing import Tuple

from cosetedi.netlink import APP


class CloudFinder:
    def __init__(self, discovery_port: int):
        self.port = discovery_port

    def wait(self) -> Tuple[str, int]:
        """Block until a cloud server announces itself; returns (ip, tcp port)."""
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("", self.port))
        s.settimeout(1.0)
        started, hinted = time.time(), False
        try:
            while True:
                try:
                    data, addr = s.recvfrom(1024)
                    msg = json.loads(data)
                    if msg.get("app") == APP:
                        return addr[0], int(msg["port"])
                except (socket.timeout, ValueError, KeyError, TypeError, AttributeError):
                    pass
                if not hinted and time.time() - started > 15:
                    hinted = True
                    print("[edge] still searching. If the cloud server is running, start me with its address:\n"
                          "       python3 run_edge.py --cloud 192.168.x.x", flush=True)
        finally:
            s.close()
