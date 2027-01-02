"""One group of edge servers under audit: distributes objects and manifests and runs audit rounds."""
from __future__ import annotations

import json
import socket
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from cosetedi.baselines import make_scheme
from cosetedi.encoding import Manifest, ObjectCatalog
from cosetedi.netlink import AUDIT, INSTALL, RESP, SCHEME, SELECT, SETUP, STATS
from cosetedi.protocol import KeyRing, SchemeChallenge, SchemeResponse, new_round_id

from .registry import EdgeLink, EdgeLost


@dataclass
class RoundOutcome:
    audit_ms: float                   # first challenge sent -> last verdict
    cs_ms: float                      # cloud computation: references + checks
    es_ms: Dict[int, float]           # edge computation reported by each edge server (wall clock)
    verdicts: Dict[int, str]
    bytes_down: int
    bytes_up: int
    retries: int = 0


class AuditCoordinator:
    def __init__(self, edges: List[EdgeLink], keyring: KeyRing, seed: int):
        self.edges = dict(enumerate(edges))                    # server id -> connection
        self.keyring, self.catalog = keyring, ObjectCatalog()
        self.manifests: Dict[int, Manifest] = {}
        self.schemes: dict = {}
        self.rng = np.random.default_rng(seed)
        self.pool = ThreadPoolExecutor(max_workers=len(edges))

    def close(self) -> None:
        self.pool.shutdown(wait=False)

    def _all(self, fn, ids=None) -> list:
        return list(self.pool.map(fn, sorted(self.edges) if ids is None else ids))

    # ---- objects and manifests
    def deploy(self, manifests: Dict[int, Manifest], ids=None) -> Tuple[int, float]:
        """Send manifests and every object an edge server lacks. Returns (bytes sent, seconds)."""
        self.manifests.update(manifests)
        t0 = time.perf_counter()
        return sum(self._all(self._deploy_one, ids)), time.perf_counter() - t0

    def _deploy_one(self, s: int) -> int:
        man = self.manifests[s]
        ack = self.edges[s].request(SETUP, json.dumps({
            "server_id": s, "key": self.keyring.key(s).hex(),
            "manifest": [[e.object_id, e.version, e.nbytes] for e in man.entries]}).encode())
        return sum(self.install(s, j) for j in ack["missing"])

    def install(self, s: int, object_id: int) -> int:
        version = next(e.version for e in self.manifests[s].entries if e.object_id == object_id)
        raw = self.catalog.get(object_id, version).raw_bytes()
        self.edges[s].request(INSTALL, struct.pack("<QI", object_id, version) + raw)
        return len(raw)

    def load_schemes(self, names: List[str], params: dict) -> Dict[str, float]:
        """Prepare each method on both sides; returns the cloud preprocessing time in ms."""
        cost = {}
        for n in names:
            sc = make_scheme(n, **params)
            sc.bind_keyring(self.keyring)
            t0 = time.perf_counter()
            sc.setup(self.catalog, self.manifests)
            cost[n] = (time.perf_counter() - t0) * 1e3
            self.schemes[n] = sc
            msg = json.dumps({"name": n, "params": params}).encode()
            self._all(lambda s: self.edges[s].request(SCHEME, msg))
        return cost

    # ---- audit rounds
    def _exchange(self, s: int, ch: SchemeChallenge, deadline: float):
        """Send one challenge and wait for the response that carries its round identifier."""
        link, end = self.edges[s].link, time.monotonic() + deadline
        try:
            down = link.send(AUDIT, ch.to_bytes())
            while True:
                kind, data = link.recv(max(1e-3, end - time.monotonic()))
                if kind != RESP:
                    raise EdgeLost(f"{self.edges[s].name} sent an unexpected message")
                resp = SchemeResponse.from_bytes(data)
                if resp.round_id == ch.round_id:
                    return s, resp, down, len(data) + 5
        except socket.timeout:
            return s, None, len(ch.to_bytes()) + 5, 0
        except OSError as e:
            raise EdgeLost(f"{self.edges[s].name} disconnected") from e

    def _attempt(self, scheme, ids: List[int], deadline: float):
        mans = {s: self.manifests[s] for s in ids}
        rid = new_round_id()
        scheme.bind_round(rid)
        payloads = scheme.challenges(mans, self.rng)
        chs = {s: SchemeChallenge(rid, s, mans[s].digest(), payloads[s], int(deadline * 1000)).sign(self.keyring.key(s))
               for s in ids}
        waits = [self.pool.submit(self._exchange, s, chs[s], deadline) for s in ids]
        t = time.perf_counter()
        prep = scheme.prepare(self.catalog, mans, payloads)            # runs while the edge servers work
        cs = time.perf_counter() - t
        results = [w.result() for w in waits]
        t = time.perf_counter()
        verdicts, es, down, up = {}, {}, 0, 0
        for s, resp, d, u in results:
            down, up = down + d, up + u
            if resp is None:
                verdicts[s] = "timeout"
            elif resp.server_id != s or not resp.verify(self.keyring.key(s)):
                verdicts[s] = "fail-auth"
            elif resp.status != 0:
                verdicts[s] = {1: "fail-missing", 2: "fail-stale"}.get(int(resp.status), "fail-auth")
            else:
                es[s] = resp.es_compute_us / 1e3
                ok = scheme.check(prep, self.catalog, mans[s], payloads[s], resp.blob)
                verdicts[s] = "pass" if ok else "fail-mismatch"
        return verdicts, es, cs + time.perf_counter() - t, down, up

    def select(self, name: str) -> None:
        self._all(lambda s: self.edges[s].request(SELECT, name.encode()))

    def edge_cpu_ms(self) -> Dict[int, float]:
        return dict(zip(sorted(self.edges), (r["cpu_ms"] for r in self._all(lambda s: self.edges[s].request(STATS)))))

    def round(self, name: str, deadline: float, retry: bool = True) -> RoundOutcome:
        """One audit round over all edge servers; a late one is retried once with a fresh challenge."""
        self.select(name)                                              # not timed
        scheme = self.schemes[name]
        t0 = time.perf_counter()
        verdicts, es, cs, down, up = self._attempt(scheme, sorted(self.edges), deadline)
        late = [s for s, v in verdicts.items() if v == "timeout"] if retry else []
        for s in late:
            v2, es2, cs2, d2, u2 = self._attempt(scheme, [s], deadline)
            verdicts.update(v2)
            es.update(es2)
            cs, down, up = cs + cs2, down + d2, up + u2
        return RoundOutcome((time.perf_counter() - t0) * 1e3, cs * 1e3, es, verdicts, down, up, len(late))
