"""The physical experiment: audit time against the number of edge servers, then deliberate faults."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List

import numpy as np

from cosetedi.encoding import Manifest
from cosetedi.experiments.base import environment
from cosetedi.netlink import FAULT, PING, RATES
from cosetedi.protocol import KeyRing

from .coordinator import AuditCoordinator
from .registry import EdgeLink, EdgeLost
from .results import LABELS, ResultsFolder
from .workload import CacheWorkload


class PhysicalExperiment:
    def __init__(self, edges: List[EdgeLink], cfg: dict, base: Path, quick: bool = False):
        self.edges, self.cfg, self.base, self.quick = edges, cfg, base, quick
        self.rounds = 3 if quick else cfg["rounds"]
        self.params = {"samples": cfg["sampled_blocks"], "rows": 1024}
        self.out = ResultsFolder(base / "results", quick)
        self.raw, self.per_edge, self.ops, self.setup = [], [], [], []

    # ---- helpers
    def _counts(self) -> List[int]:
        n, want = len(self.edges), self.cfg["edge_counts"]
        if want != "auto":
            chosen = sorted({int(k) for k in want if 1 <= int(k) <= n})
            if not chosen:
                raise ValueError(f"edge_counts in cloud_config.json needs more than the {n} connected edge server(s)")
            return chosen
        ks = {n}
        k = 2
        while k < n:
            ks.add(k)
            k *= 2
        return sorted(ks)

    def _devices(self) -> List[dict]:
        """Describe each physical edge device once and measure its speed and its round-trip time."""
        out = []
        for host in dict.fromkeys(e.host for e in self.edges):
            mine = [e for e in self.edges if e.host == host]
            rtt = []
            for _ in range(20):
                t = time.perf_counter()
                mine[0].request(PING)
                rtt.append((time.perf_counter() - t) * 1e3)
            print(f"[cloud] measuring {mine[0].device['host']} ({len(mine)} edge server(s)) ...", flush=True)
            out.append({**mine[0].device, "address": mine[0].address, "instances": len(mine), "rtt_ms": float(np.median(rtt)),
                        "rates": mine[0].request(RATES)})
        return out

    # ---- experiment 1
    def _audit_times(self) -> None:
        names, order = self.cfg["methods"], np.random.default_rng(self.cfg["seed"])
        plan = [(ov, n) for n in self._counts() for ov in self.cfg["cache_overlap"] if n > 1 or ov == self.cfg["cache_overlap"][0]]
        for step, (ov, n) in enumerate(plan, 1):
            wl = CacheWorkload(self.base / "data", n, self.cfg)
            place = wl.placement(ov)
            if ov == "high" and "low" in self.cfg["cache_overlap"] and place == wl.placement("low"):
                print(f"\n[cloud] part {step}/{len(plan)} skipped: all files fit in every cache, so low and high overlap are the same")
                continue
            co = AuditCoordinator(self.edges[:n], KeyRing(), self.cfg["seed"])
            try:
                for j in sorted(place.holders()):
                    co.catalog.put(wl.load(j))
                print(f"\n[cloud] part {step}/{len(plan)}: {n} edge server(s), {ov} overlap, "
                      f"{place.copies} copies of {place.distinct} objects", flush=True)
                sent, sec = co.deploy(wl.manifests(place, co.catalog))
                print(f"[cloud]   sent {sent / 2**20:.0f} MiB of objects in {sec:.1f} s", flush=True)
                prep = co.load_schemes(names, self.params)
                hot = [e.request(PING)["temperature_C"] for e in self.edges[:n]]
                self.setup.append({"cache_overlap": ov, "edges": n, "replication": wl.rho(place), "copies": place.copies,
                                   "distinct": place.distinct, "objects_sent_bytes": sent, "objects_sent_seconds": sec,
                                   "preprocessing_ms": prep, "edge_temperature_C": hot})
                t0 = time.time()
                for i in range(self.rounds + 1):                       # round 0 is the warm-up
                    for m in order.permutation(names):
                        self._measure(co, str(m), ov, n, wl.rho(place), i)
                    left = (time.time() - t0) / (i + 1) * (self.rounds - i)
                    print(f"\r[cloud]   round {i}/{self.rounds}, about {left:.0f} s left in this part   ", end="", flush=True)
                print()
                self._print_block(ov, n)
            finally:
                co.close()

    def _measure(self, co: AuditCoordinator, m: str, ov: str, n: int, rho: float, i: int) -> None:
        r = co.round(m, self.cfg["deadline_seconds"])
        cpu = co.edge_cpu_ms()                                         # not timed
        if i == 0:
            return
        self.raw.append({"cache_overlap": ov, "edges": n, "replication": rho, "method": m, "round": i, "audit_ms": r.audit_ms,
                         "cloud_ms": r.cs_ms, "edge_slowest_ms": max(r.es_ms.values(), default=float("nan")),
                         "edge_cpu_max_ms": max(cpu.values()), "bytes_down": r.bytes_down, "bytes_up": r.bytes_up,
                         "retries": r.retries, "all_pass": all(v == "pass" for v in r.verdicts.values())})
        for s, v in sorted(r.verdicts.items()):
            self.per_edge.append({"cache_overlap": ov, "edges": n, "method": m, "round": i, "server_id": s, "edge": co.edges[s].name,
                                  "verdict": v, "edge_ms": r.es_ms.get(s, ""), "edge_cpu_ms": cpu[s]})

    def _summary(self, rows: List[dict]) -> List[dict]:
        """Summary rows with the methods in the order of cloud_config.json."""
        return sorted(ResultsFolder.summarise(rows), key=lambda r: (r["edges"], self.cfg["cache_overlap"].index(r["cache_overlap"]),
                                                                    self.cfg["methods"].index(r["method"])))

    def _print_block(self, ov: str, n: int) -> None:
        for r in self._summary([x for x in self.raw if x["cache_overlap"] == ov and x["edges"] == n]):
            print(f"[cloud]   {r['label']:28s} audit {r['audit_median_ms']:8.1f} ms   cloud {r['cloud_median_ms']:8.1f} ms   "
                  f"edge {r['edge_slowest_median_ms']:8.1f} ms   passed {r['rounds_all_pass']}/{r['rounds']}", flush=True)

    # ---- experiment 2
    def _operational(self) -> None:
        """Corruption, a missing object, a version change and a missed deadline must give the right verdicts."""
        n = min(4, len(self.edges))
        if n < 2:
            print("\n[cloud] operational test skipped: it needs at least 2 edge servers")
            return
        print("\n[cloud] operational test with deliberate faults", flush=True)
        name = "coset-masked"
        wl = CacheWorkload(self.base / "data", n, self.cfg)
        place = wl.placement("low")
        shared = next((j for j, h in place.holders().items() if len(h) >= 2), None)
        if shared is None:
            place = wl.placement("high")
            shared = place.servers[0][0]
        a, b = place.holders()[shared][:2]
        co = AuditCoordinator(self.edges[:n], KeyRing(), self.cfg["seed"])
        everyone = {s: "pass" for s in range(n)}
        long = float(self.cfg["deadline_seconds"])

        def check(label, expect, deadline=long):
            r = co.round(name, deadline)
            v = {str(s): r.verdicts[s] for s in sorted(r.verdicts)}
            self.ops.append({"scenario": label, "verdicts": v, "expected": {str(s): x for s, x in sorted(expect.items())},
                             "as_expected": r.verdicts == expect, "audit_ms": r.audit_ms, "retries": r.retries})
            print(f"[cloud]   {'ok ' if r.verdicts == expect else 'BAD'} {label}: {v}", flush=True)
            return r

        def fault(s, **op):
            co.edges[s].request(FAULT, json.dumps(op).encode())

        try:
            for j in sorted(place.holders()):
                co.catalog.put(wl.load(j))
            co.deploy(wl.manifests(place, co.catalog))
            co.load_schemes([name], self.params)
            co.round(name, long)                                       # warm-up
            base = check("no fault", everyone)
            fault(b, op="corrupt", object_id=shared, element=0)
            check(f"one element of object {shared} changed at edge {b}", {**everyone, b: "fail-mismatch"})
            co.install(b, shared)
            fault(a, op="delete", object_id=shared)
            check(f"object {shared} missing at edge {a}", {**everyone, a: "fail-missing"})
            co.install(a, shared)
            co.catalog.put(wl.load(shared, 2))                         # new version, first delivered to edge a only
            holders = [s for s in place.holders()[shared]]
            new = {s: Manifest(s, [co.catalog.entry(e.object_id, 2 if e.object_id == shared else e.version)
                                   for e in co.manifests[s].entries]) for s in holders}
            co.manifests.update(new)
            co.deploy({a: new[a]}, [a])
            check(f"new version of object {shared} delivered to edge {a} only",
                  {**everyone, **{s: "fail-stale" for s in holders if s != a}})
            co.deploy({s: new[s] for s in holders if s != a}, [s for s in holders if s != a])
            check("new version delivered to all holders", everyone)
            limit = max(1.0, 4 * base.audit_ms / 1e3)
            fault(b, op="delay", seconds=1.5 * limit)
            check(f"edge {b} misses the {limit:.1f} s deadline twice", {**everyone, b: "timeout"}, limit)
            fault(b, op="delay", seconds=0)
            check("deadline met again", everyone)
        finally:
            co.close()

    # ---- run
    def run(self) -> Path:
        meta = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "complete", "quick": self.quick, "config": self.cfg,
                "cloud": environment(), "edge_devices": [], "objects": ""}
        real = CacheWorkload(self.base / "data", 1, self.cfg).real
        meta["objects"] = "real files from data/" if real else "generated packages of 0.5-8 MiB"
        try:
            meta["edge_devices"] = self._devices()
            self._audit_times()
            if self.cfg["operational_test"]:
                self._operational()
        except KeyboardInterrupt:
            meta["status"] = "stopped by the user"
        except EdgeLost as e:
            meta["status"] = f"stopped: {e}"
        except Exception as e:                                         # keep what was measured so far
            meta["status"] = f"stopped: {type(e).__name__}: {e}"
        finally:
            self._save(meta)
        if meta["status"] != "complete":
            for e in self.edges:                                       # drop half-finished exchanges; edges reconnect
                e.link.close()
            print(f"\n[cloud] {meta['status']}; the rounds measured so far are saved")
        return self.out.path

    def _save(self, meta: dict) -> None:
        summary = self._summary(self.raw)
        self.out.json("settings_and_devices.json", {**meta, "deployments": self.setup, "labels": LABELS})
        self.out.csv("rounds_raw.csv", self.raw)
        self.out.csv("per_edge_raw.csv", self.per_edge)
        self.out.csv("summary.csv", summary)
        if self.ops:
            self.out.json("operational.json", self.ops)
        self.out.report(meta, summary, self.ops)
        if summary:
            self.out.figures(summary)
