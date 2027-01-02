"""Edge prover and cloud verifier (transport-independent logic).

`EdgeProver` holds cached objects and its manifest, checks challenges and computes responses.
`CloudVerifier` holds originals and manifests, issues challenges, computes references with a
strategy and turns responses into per-server verdicts. Decision policies are separate objects.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .batch import BatchComposer
from .encoding import Manifest, ObjectCatalog, StoredObject
from .field import Ext4
from .kernels import EvalKernel
from .matrix_por import MatrixPoRProver, MatrixPoRVerifier
from .protocol import (Challenge, KeyRing, Response, SchemeChallenge, SchemeResponse, Status, Verdict,
                       new_round_id)
from .strategies import ChallengeStrategy, RoundPlan


class EdgeProver:
    def __init__(self, server_id: int, key: bytes, kernel: EvalKernel | None = None):
        self.server_id = server_id
        self.key = key
        self.kernel = kernel or EvalKernel()
        self.store: Dict[int, StoredObject] = {}
        self.manifest = Manifest(server_id)
        self.delay_s = 0.0                       # fault injection for timeout experiments

    # ---- cache management
    def install(self, obj: StoredObject) -> None:
        self.store[obj.object_id] = obj

    def set_manifest(self, manifest: Manifest) -> None:
        self.manifest = manifest

    def delete(self, object_id: int) -> None:
        self.store.pop(object_id, None)

    def corrupt(self, object_id: int, element: int = 0, delta: float = 1.0) -> None:
        o = self.store[object_id]
        o.payload = o.payload.copy()
        o.payload[element] = (o.payload[element] + delta) % (1 << 24)
        o.raw = None                                   # raw bytes are rebuilt from the changed payload

    # ---- audit
    def _batch(self) -> Optional[List[StoredObject]]:
        objs = []
        for e in self.manifest.entries:
            o = self.store.get(e.object_id)
            if o is None:
                return None
            if o.version != e.version or o.nbytes != e.nbytes:
                raise LookupError("version")
            objs.append(o)
        return objs

    def respond(self, ch: Challenge) -> Response:
        t0 = time.perf_counter()
        if not ch.verify(self.key):
            return Response(ch.round_id, self.server_id, Status.BAD_MAC).sign(self.key)
        if ch.manifest_digest != self.manifest.digest():
            return Response(ch.round_id, self.server_id, Status.STALE_MANIFEST).sign(self.key)
        try:
            objs = self._batch()
        except LookupError:
            return Response(ch.round_id, self.server_id, Status.STALE_MANIFEST).sign(self.key)
        if objs is None:
            return Response(ch.round_id, self.server_id, Status.MISSING_OBJECT).sign(self.key)
        if ch.kind != 0:
            return Response(ch.round_id, self.server_id, Status.ERROR).sign(self.key)
        values = []
        for x in ch.points:
            comp = BatchComposer([self.manifest], [x])
            for key in comp.objects():
                refs = comp.holders(key)
                comp.add(refs, self.kernel.eval_base_multi(self.store[key[0]].payload, [x]))
            values.append(comp.results()[0])
        us = int((time.perf_counter() - t0) * 1e6)
        return Response(ch.round_id, self.server_id, Status.OK, values, us).sign(self.key)

    def respond_scheme(self, ch: SchemeChallenge, scheme) -> SchemeResponse:
        """Answer a challenge of any `AuditScheme` (comparison baselines) in the generic envelope."""
        t0 = time.perf_counter()
        if not ch.verify(self.key):
            return SchemeResponse(ch.round_id, self.server_id, Status.BAD_MAC).sign(self.key)
        if ch.manifest_digest != self.manifest.digest():
            return SchemeResponse(ch.round_id, self.server_id, Status.STALE_MANIFEST).sign(self.key)
        try:
            objs = self._batch()
        except LookupError:
            return SchemeResponse(ch.round_id, self.server_id, Status.STALE_MANIFEST).sign(self.key)
        if objs is None:
            return SchemeResponse(ch.round_id, self.server_id, Status.MISSING_OBJECT).sign(self.key)
        scheme.bind_round(ch.round_id)
        blob = scheme.respond(self.store, self.manifest, ch.payload)
        us = int((time.perf_counter() - t0) * 1e6)
        return SchemeResponse(ch.round_id, self.server_id, Status.OK, blob, us).sign(self.key)

    def respond_matrix(self, ch: Challenge, rows: int) -> Response:
        t0 = time.perf_counter()
        if not ch.verify(self.key) or ch.manifest_digest != self.manifest.digest():
            return Response(ch.round_id, self.server_id, Status.STALE_MANIFEST).sign(self.key)
        objs = self._batch()
        if objs is None:
            return Response(ch.round_id, self.server_id, Status.MISSING_OBJECT).sign(self.key)
        y = MatrixPoRProver(rows).respond(objs, ch.points[0])
        vals = [Ext4(tuple(int(v) for v in row)) for row in y]  # type: ignore[arg-type]
        us = int((time.perf_counter() - t0) * 1e6)
        return Response(ch.round_id, self.server_id, Status.OK, vals, us).sign(self.key)


@dataclass
class RoundResult:
    round_id: bytes
    plan: RoundPlan
    references: Dict[int, List[Ext4]]
    verdicts: Dict[int, Verdict]
    ref_seconds: float
    stats: dict = field(default_factory=dict)


class CloudVerifier:
    def __init__(self, keyring: KeyRing, catalog: ObjectCatalog | None = None):
        self.keyring = keyring
        self.catalog = catalog or ObjectCatalog()
        self.manifests: Dict[int, Manifest] = {}

    def register(self, manifest: Manifest) -> None:
        self.manifests[manifest.server_id] = manifest

    def challenges(self, plan: RoundPlan, round_id: bytes | None = None,
                   deadline_ms: int = 5000) -> Dict[int, Challenge]:
        rid = round_id or new_round_id()
        return {s: Challenge(rid, s, self.manifests[s].digest(), plan.points[s], deadline_ms)
                .sign(self.keyring.key(s)) for s in self.manifests}

    def references(self, strategy: ChallengeStrategy, plan: RoundPlan) -> Dict[int, List[Ext4]]:
        return strategy.references(self.catalog, self.manifests, plan)

    def verdict(self, server_id: int, round_id: bytes, ref: List[Ext4], resp: Optional[Response]) -> Verdict:
        if resp is None:
            return Verdict.TIMEOUT
        if resp.round_id != round_id or resp.server_id != server_id or not resp.verify(self.keyring.key(server_id)):
            return Verdict.FAIL_AUTH
        if resp.status == Status.MISSING_OBJECT:
            return Verdict.FAIL_MISSING
        if resp.status == Status.STALE_MANIFEST:
            return Verdict.FAIL_STALE
        if resp.status != Status.OK:
            return Verdict.FAIL_AUTH
        return Verdict.PASS if resp.values == ref else Verdict.FAIL_MISMATCH

    def run_local_round(self, strategy: ChallengeStrategy, provers: Dict[int, EdgeProver],
                        seeds: int = 1, rng: np.random.Generator | None = None) -> RoundResult:
        """One complete round without a network (used by tests and logical experiments)."""
        plan = strategy.plan(sorted(self.manifests), seeds, rng)
        chs = self.challenges(plan)
        rid = next(iter(chs.values())).round_id
        resps = {s: provers[s].respond(c) for s, c in chs.items()}
        refs = self.references(strategy, plan)
        verdicts = {s: self.verdict(s, rid, refs[s], resps.get(s)) for s in self.manifests}
        return RoundResult(rid, plan, refs, verdicts, strategy.stats.seconds,
                           {"es_us": {s: r.es_compute_us for s, r in resps.items()}})


class DecisionPolicy:
    """Maps per-server verdicts to an operational decision."""
    name = "abstract"

    def decide(self, verdicts: Dict[int, Verdict]) -> dict:
        raise NotImplementedError


class PerServerAdmission(DecisionPolicy):
    """Each passing server stays in service; failing servers are quarantined individually.
    Relevant failure event: at least one corrupted server passes (any-escape)."""
    name = "per-server-admission"

    def decide(self, verdicts):
        keep = sorted(s for s, v in verdicts.items() if v == Verdict.PASS)
        return {"retain": keep, "quarantine": sorted(set(verdicts) - set(keep))}


class FleetAlarm(DecisionPolicy):
    """The fleet is cleared only if every server passes.
    Relevant failure event: every corrupted server passes (joint acceptance)."""
    name = "fleet-alarm"

    def decide(self, verdicts):
        return {"alarm": any(v != Verdict.PASS for v in verdicts.values())}
