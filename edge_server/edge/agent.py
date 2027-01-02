"""One edge server instance: connects to the cloud server, stores objects, answers challenges."""
from __future__ import annotations

import json
import socket
import struct
import time

from cosetedi.baselines import make_scheme
from cosetedi.encoding import Manifest, ManifestEntry, StoredObject
from cosetedi.netlink import (ACK, AUDIT, BYE, ERROR, FAULT, HELLO, INSTALL, PING, PROTOCOL, RATES, RESP, SCHEME,
                              SELECT, SETUP, STATS, FrameSocket)
from cosetedi.nodes import EdgeProver
from cosetedi.protocol import SchemeChallenge

from .device import Device


class EdgeAgent:
    RETRY_SECONDS = 2.0

    def __init__(self, cloud_ip: str, port: int, instance: int, instances: int):
        self.addr, self.instance, self.instances = (cloud_ip, port), instance, instances
        self.device = Device.describe()
        self.name = f"{self.device['host']}#{instance}"
        self._reset()

    def _reset(self) -> None:
        self.prover = None
        self.schemes, self.active, self.last_cpu_ms = {}, "", 0.0

    def log(self, *a) -> None:
        print(f"[edge {self.instance}]", *a, flush=True)

    # ---- connection
    def run_forever(self) -> None:
        """Connect, serve, and connect again whenever the cloud server goes away."""
        waiting = False
        while True:
            try:
                sock = socket.create_connection(self.addr, timeout=5)
            except OSError:
                if not waiting:
                    self.log(f"waiting for the cloud server at {self.addr[0]}:{self.addr[1]} ...")
                    waiting = True
                time.sleep(self.RETRY_SECONDS)
                continue
            link = FrameSocket(sock)
            try:
                link.send_json(HELLO, {"protocol": PROTOCOL, "name": self.name, "instance": self.instance,
                                       "instances": self.instances, "device": self.device})
                self.log(f"connected to the cloud server at {self.addr[0]}:{self.addr[1]}")
                waiting = False
                self._serve(link)
            except OSError:
                pass
            finally:
                link.close()
            self._reset()
            self.log("disconnected; I will connect again automatically")
            time.sleep(self.RETRY_SECONDS)

    def _serve(self, link: FrameSocket) -> None:
        handlers = {SETUP: self._setup, INSTALL: self._install, SCHEME: self._scheme, SELECT: self._select,
                    STATS: self._stats, FAULT: self._fault, PING: self._ping, RATES: self._rates}
        while True:
            kind, payload = link.recv()
            if kind == BYE:
                return
            if kind == AUDIT:
                self._audit(link, payload)
                continue
            try:
                link.send_json(ACK, handlers[kind](payload) or {})
            except OSError:
                raise
            except Exception as e:                       # report the problem to the cloud console
                link.send_json(ERROR, {"error": f"{type(e).__name__}: {e}"})

    # ---- commands
    def _setup(self, p: bytes) -> dict:
        """New manifest. Objects that are no longer listed are dropped; the reply names the missing ones."""
        cfg = json.loads(p)
        sid, key = cfg["server_id"], bytes.fromhex(cfg["key"])
        old = self.prover.store if self.prover else {}
        self.prover = EdgeProver(sid, key)
        entries = [ManifestEntry(*e) for e in cfg["manifest"]]
        missing = []
        for e in entries:
            o = old.get(e.object_id)
            if o is not None and o.version == e.version and o.nbytes == e.nbytes:
                self.prover.install(o)
            else:
                missing.append(e.object_id)
        self.prover.set_manifest(Manifest(sid, entries))
        for s in self.schemes.values():
            s.bind_server_key(key)
        return {"missing": missing}

    def _install(self, p: bytes) -> None:
        object_id, version = struct.unpack_from("<QI", p)
        self.prover.install(StoredObject.from_bytes(object_id, version, p[12:]))

    def _scheme(self, p: bytes) -> None:
        cfg = json.loads(p)
        s = make_scheme(cfg["name"], **cfg.get("params", {}))
        s.bind_server_key(self.prover.key)
        self.schemes[cfg["name"]] = s

    def _select(self, p: bytes) -> None:
        name = p.decode()
        if name not in self.schemes:
            raise KeyError(name)
        self.active = name

    def _stats(self, _: bytes) -> dict:
        return {"cpu_ms": self.last_cpu_ms}

    def _ping(self, _: bytes) -> dict:
        return {"temperature_C": Device.temperature()}

    def _rates(self, _: bytes) -> dict:
        return Device.rates()

    def _fault(self, p: bytes) -> None:
        """Deliberate faults, used only by the operational test."""
        f = json.loads(p)
        if f["op"] == "corrupt":
            self.prover.corrupt(f["object_id"], f.get("element", 0))
        elif f["op"] == "delete":
            self.prover.delete(f["object_id"])
        elif f["op"] == "delay":
            self.prover.delay_s = float(f["seconds"])
        else:
            raise ValueError(f["op"])

    def _audit(self, link: FrameSocket, payload: bytes) -> None:
        c0 = time.process_time()
        resp = self.prover.respond_scheme(SchemeChallenge.from_bytes(payload), self.schemes[self.active])
        self.last_cpu_ms = (time.process_time() - c0) * 1e3
        if self.prover.delay_s:
            time.sleep(self.prover.delay_s)
        link.send(RESP, resp.to_bytes())
