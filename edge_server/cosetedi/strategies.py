"""Challenge strategies: how points are assigned and how the CS computes its references.

Every strategy produces, for each server and each of t seeds, one evaluation point in E,
and computes reference values A_i(x_i) over the originals held in an `ObjectCatalog`.

  * IndependentStrategy - a uniform point per server (modes: fused, separate, fastmp)
  * CommonStrategy      - the same point for every server
  * CosetStrategy       - x_i = r_g * w^{pos(i)} within coset groups of servers
"""
from __future__ import annotations

import abc
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .batch import BatchComposer
from .encoding import Manifest, ObjectCatalog
from .field import BabyBear, Ext4, ExtVec, P
from .kernels import CosetCombiner, EvalKernel
from .multipoint import FastMultipoint


def next_pow2(n: int) -> int:
    return 1 << max(0, (n - 1).bit_length())


@dataclass
class RoundPlan:
    strategy: str
    seeds: int
    points: Dict[int, List[Ext4]]                    # server id -> t points
    groups: List[Tuple[List[int], int, List[Ext4]]] = field(default_factory=list)  # (servers, G, r per seed)


@dataclass
class ReferenceStats:
    seconds: float = 0.0
    components_passes: int = 0
    object_passes: int = 0
    combine_direct: int = 0
    combine_ntt: int = 0


class ChallengeStrategy(abc.ABC):
    name = "abstract"

    def __init__(self, kernel: EvalKernel | None = None):
        self.kernel = kernel or EvalKernel()
        self.stats = ReferenceStats()

    @abc.abstractmethod
    def plan(self, server_ids: Sequence[int], seeds: int, rng: np.random.Generator | None = None) -> RoundPlan:
        ...

    @abc.abstractmethod
    def _object_values(self, payload: np.ndarray, plan: RoundPlan, seed: int,
                       holders: Sequence[int]) -> np.ndarray:
        """Values F(x_i) for the holders (server ids) under one seed: (len(holders), 4)."""

    def references(self, catalog: ObjectCatalog, manifests: Dict[int, Manifest],
                   plan: RoundPlan) -> Dict[int, List[Ext4]]:
        t0 = time.perf_counter()
        self.stats = ReferenceStats()
        sids = sorted(manifests)
        out: Dict[int, List[Ext4]] = {s: [] for s in sids}
        for seed in range(plan.seeds):
            comp = BatchComposer([manifests[s] for s in sids], [plan.points[s][seed] for s in sids])
            for key in comp.objects():                       # one visit per distinct object
                refs = comp.holders(key)
                holders = [sids[r.server] for r in refs]
                vals = self._object_values(catalog.get(*key).payload, plan, seed, holders)
                comp.add(refs, vals)
            for s, v in zip(sids, comp.results()):
                out[s].append(v)
        self.stats.seconds = time.perf_counter() - t0
        return out


class IndependentStrategy(ChallengeStrategy):
    def __init__(self, mode: str = "fused", kernel: EvalKernel | None = None):
        super().__init__(kernel)
        if mode not in ("fused", "separate", "fastmp"):
            raise ValueError("mode must be fused, separate or fastmp")
        self.mode = mode
        self.name = f"independent-{mode}"
        self._fmp = FastMultipoint()

    def plan(self, server_ids, seeds, rng=None) -> RoundPlan:
        pts = {s: [Ext4.random(rng) for _ in range(seeds)] for s in server_ids}
        return RoundPlan(self.name, seeds, pts)

    def _object_values(self, payload, plan, seed, holders):
        xs = [plan.points[h][seed] for h in holders]
        if self.mode == "separate":
            self.stats.object_passes += len(xs)
            return np.stack([self.kernel.eval_base_multi(payload, [x])[0] for x in xs])
        if self.mode == "fastmp" and len(xs) > 1:
            self.stats.object_passes += 1
            return self._fmp.evaluate(payload.astype(np.int64), xs)
        self.stats.object_passes += 1
        return self.kernel.eval_base_multi(payload, xs)


class CommonStrategy(ChallengeStrategy):
    name = "common"

    def plan(self, server_ids, seeds, rng=None) -> RoundPlan:
        common = [Ext4.random(rng) for _ in range(seeds)]
        return RoundPlan(self.name, seeds, {s: list(common) for s in server_ids})

    def _object_values(self, payload, plan, seed, holders):
        self.stats.object_passes += 1
        x = plan.points[holders[0]][seed]
        v = self.kernel.eval_base_multi(payload, [x])
        return np.repeat(v, len(holders), axis=0)


class CosetStrategy(ChallengeStrategy):
    """Servers are split into coset groups of at most `group_size` members (default: one group)."""

    def __init__(self, group_size: int | None = None, kernel: EvalKernel | None = None):
        super().__init__(kernel)
        self.group_size = group_size
        self.combiner = CosetCombiner()
        self.name = "coset" if group_size is None else f"coset-g{group_size}"

    def plan(self, server_ids, seeds, rng=None) -> RoundPlan:
        ids = sorted(server_ids)
        gs = self.group_size or len(ids)
        groups, pts = [], {}
        for start in range(0, len(ids), gs):
            members = ids[start:start + gs]
            G = next_pow2(len(members))
            w = BabyBear.root_of_unity(G)
            rs = [Ext4.random(rng) for _ in range(seeds)]
            groups.append((members, G, rs))
            for pos, s in enumerate(members):
                pts[s] = [r * pow(w, pos, P) for r in rs]
        plan = RoundPlan(self.name, seeds, pts, groups)
        plan._pos = {s: (gi, pos) for gi, (mem, _, _) in enumerate(groups) for pos, s in enumerate(mem)}  # type: ignore[attr-defined]
        return plan

    def _object_values(self, payload, plan, seed, holders):
        pos = plan._pos  # type: ignore[attr-defined]
        out = np.zeros((len(holders), 4), dtype=np.int64)
        by_group: Dict[int, List[int]] = {}
        for idx, h in enumerate(holders):
            by_group.setdefault(pos[h][0], []).append(idx)
        for gi, idxs in by_group.items():
            members, G, rs = plan.groups[gi]
            r = rs[seed]
            if len(idxs) == 1:                                 # a lone holder: plain evaluation
                self.stats.object_passes += 1
                out[idxs[0]] = self.kernel.eval_base_multi(payload, [plan.points[holders[idxs[0]]][seed]])[0]
                continue
            self.stats.components_passes += 1
            comps = self.kernel.components(payload, r ** G, G)
            exps = np.array([pos[holders[i]][1] for i in idxs], dtype=np.int64)
            out[idxs] = self.combiner.combine(comps, r, G, exps)
            if self.combiner.last_branch == "ntt":
                self.stats.combine_ntt += 1
            else:
                self.stats.combine_direct += 1
        return out


def make_strategy(name: str, **kw) -> ChallengeStrategy:
    if name == "coset":
        return CosetStrategy(kw.get("group_size"))
    if name == "common":
        return CommonStrategy()
    if name.startswith("independent"):
        mode = name.split("-", 1)[1] if "-" in name else "fused"
        return IndependentStrategy(mode)
    raise ValueError(f"unknown strategy {name}")


def soundness_bits(batch_length: int, seeds: int = 1, field_bits: float = 4 * math.log2(BabyBear.P)) -> float:
    """-log2 of the per-server fixed-error bound ((L-1)/(|E|-1))^t."""
    return seeds * (field_bits - math.log2(max(1, batch_length - 1)))
