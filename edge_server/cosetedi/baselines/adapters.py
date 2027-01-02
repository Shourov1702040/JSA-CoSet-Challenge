"""Adapters: the proposed polynomial strategies and matrix PoR behind the `AuditScheme` interface."""
from __future__ import annotations

import time
from typing import Dict

import numpy as np

from ..batch import BatchComposer
from ..field import Ext4, ExtVec
from ..kernels import EvalKernel
from ..matrix_por import MatrixPoRProver, MatrixPoRVerifier
from ..strategies import ChallengeStrategy, CommonStrategy, CosetStrategy, IndependentStrategy
from .base import MISSING, AuditScheme, SchemeInfo, manifest_objects

E_SIZE = float(2013265921) ** 4

_INFO = {
    "coset": SchemeInfo("coset", "Coset (proposed)", "proposed", "full", "coset", "this work",
                        "distinct points r*w^i; one polyphase pass per distinct object"),
    "common": SchemeInfo("common", "Common point", "proposed", "full", "common", "this work (ablation)",
                         "one shared point; identical responses across holders"),
    "independent": SchemeInfo("independent", "Independent points", "proposed", "full", "per-server",
                              "this work (ablation)", "uniform point per server; fused multi-point pass"),
}


def poly_response(kernel: EvalKernel, store, manifest, x: Ext4) -> np.ndarray:
    comp = BatchComposer([manifest], [x])
    for key in comp.objects():
        comp.add(comp.holders(key), kernel.eval_base_multi(store[key[0]].payload, [x]))
    return comp.acc[0]


class PolynomialScheme(AuditScheme):
    def __init__(self, kind: str = "coset", strategy: ChallengeStrategy | None = None):
        self.kind = kind
        self.strategy = strategy or {"coset": CosetStrategy, "common": CommonStrategy,
                                     "independent": lambda: IndependentStrategy("fused")}[kind]()
        self.info = _INFO[kind]
        self.kernel = EvalKernel()

    def challenges(self, manifests, rng):
        plan = self.strategy.plan(sorted(manifests), 1, rng)
        self._plan = plan
        return {s: plan.points[s][0].to_bytes() for s in manifests}

    def prepare(self, catalog, manifests, chals):
        refs = self.strategy.references(catalog, manifests, self._plan)
        return {s: refs[s][0].to_bytes() for s in manifests}

    def respond(self, store, manifest, chal):
        if manifest_objects(store, manifest) is None:
            return MISSING
        v = poly_response(self.kernel, store, manifest, Ext4.from_bytes(chal))
        return Ext4(tuple(int(a) for a in v)).to_bytes()

    def check(self, prep, catalog, manifest, chal, resp):
        return resp == prep[manifest.server_id]

    def forgery_bound(self, manifest):
        L = sum(-(-e.nbytes // 3) + 6 for e in manifest.entries)
        return (L - 1) / (E_SIZE - 1)


class MatrixPoRScheme(AuditScheme):
    def __init__(self, rows: int = 1024):
        self.rows = rows
        self.info = SchemeInfo(f"matrix-r{rows}", f"Matrix PoR (r={rows})", "matrix PoR", "full", "per-server",
                               "Anthoine et al. 2021 (adapted batch check)",
                               "secret sigma and per-object column state kept by the CS")
        self.ver = MatrixPoRVerifier(rows)
        self.prover = MatrixPoRProver(rows)

    def setup(self, catalog, manifests):
        t0 = time.perf_counter()
        for m in manifests.values():
            for e in m.entries:
                if (e.object_id, e.version) not in self.ver.states:
                    self.ver.setup_object(catalog.get(e.object_id, e.version))
        return time.perf_counter() - t0

    def update(self, catalog, obj):
        self.ver.states.pop((obj.object_id, obj.version - 1), None)
        return self.ver.setup_object(obj)

    def state_bytes(self):
        return self.ver.state_bytes()

    def challenges(self, manifests, rng):
        return {s: Ext4.random(rng).to_bytes() for s in manifests}

    def respond(self, store, manifest, chal):
        objs = manifest_objects(store, manifest)
        if objs is None:
            return MISSING
        y = self.prover.respond(objs, Ext4.from_bytes(chal))
        return y.astype("<u4").tobytes()

    def check(self, prep, catalog, manifest, chal, resp):
        if len(resp) != 16 * self.rows:
            return False
        y = np.frombuffer(resp, dtype="<u4").astype(np.int64).reshape(self.rows, 4)
        return self.ver.verify(manifest.entries, Ext4.from_bytes(chal), y)

    def forgery_bound(self, manifest):
        return (self.rows - 1) / (E_SIZE - 1)
