"""Workload generators: Zipf cache placement and an edge model-package catalogue."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .encoding import Manifest, ObjectCatalog, StoredObject, synthetic_object


@dataclass
class Placement:
    servers: Dict[int, List[int]]          # server id -> sorted object ids

    @property
    def copies(self) -> int:
        return sum(len(v) for v in self.servers.values())

    def holders(self) -> Dict[int, List[int]]:
        h: Dict[int, List[int]] = {}
        for s, objs in self.servers.items():
            for j in objs:
                h.setdefault(j, []).append(s)
        return h

    @property
    def distinct(self) -> int:
        return len(self.holders())

    @property
    def max_holders(self) -> int:
        return max(len(v) for v in self.holders().values())


class ZipfPlacement:
    """Each of m servers caches `per_server` distinct objects out of D, drawn without
    replacement with probability proportional to rank^-alpha (numpy weighted sampling
    without replacement, seeded)."""

    def __init__(self, m: int, D: int, per_server: int, alpha: float, seed: int):
        self.m, self.D, self.c, self.alpha, self.seed = m, D, per_server, alpha, seed

    def generate(self) -> Placement:
        rng = np.random.default_rng(self.seed)
        w = np.arange(1, self.D + 1, dtype=np.float64) ** (-self.alpha)
        p = w / w.sum()
        return Placement({s: sorted(int(j) for j in rng.choice(self.D, size=self.c, replace=False, p=p))
                          for s in range(self.m)})


class ModelPackageWorkload:
    """Immutable inference-model packages of heterogeneous size cached across edge sites.
    Sizes follow a small discrete distribution typical of compressed edge models; each site
    fills a byte budget by popularity-weighted sampling without replacement, giving a mix of
    shared (popular) and unique (cold) packages."""

    SIZES_MIB = (0.5, 1, 2, 4, 8)
    SIZE_PROBS = (0.15, 0.25, 0.3, 0.2, 0.1)

    def __init__(self, sites: int, packages: int, budget_mib: float, alpha: float, seed: int):
        self.sites, self.packages, self.budget, self.alpha, self.seed = sites, packages, budget_mib, alpha, seed
        rng = np.random.default_rng(seed)
        self.sizes = {j: int(float(rng.choice(self.SIZES_MIB, p=self.SIZE_PROBS)) * (1 << 20)) for j in range(packages)}

    def placement(self, identical: bool = False) -> Placement:
        """`identical=True`: every site caches the first site's selection (high-overlap scenario)."""
        rng = np.random.default_rng(self.seed + 1)
        w = np.arange(1, self.packages + 1, dtype=np.float64) ** (-self.alpha)
        servers = {}
        for s in range(self.sites):
            order = rng.choice(self.packages, size=self.packages, replace=False, p=w / w.sum())
            chosen, used = [], 0
            for j in order:
                if used + self.sizes[int(j)] <= self.budget * (1 << 20):
                    chosen.append(int(j))
                    used += self.sizes[int(j)]
            servers[s] = sorted(chosen)
        if identical:
            servers = {s: list(servers[0]) for s in servers}
        return Placement(servers)


class FileWorkload(ModelPackageWorkload):
    """Real files (e.g. model packages) in a directory, identified by sorted file name.
    Every node must hold the same directory; sites fill a byte budget by Zipf popularity."""

    def __init__(self, directory: str, sites: int, budget_mib: float, alpha: float, seed: int):
        import os
        self.directory = directory
        self.names = sorted(f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f)))
        if not self.names:
            raise ValueError(f"no files in {directory}")
        self.sites, self.packages, self.budget, self.alpha, self.seed = sites, len(self.names), budget_mib, alpha, seed
        self.sizes = {j: os.path.getsize(os.path.join(directory, n)) for j, n in enumerate(self.names)}

    def load(self, object_id: int, version: int = 1) -> StoredObject:
        import os
        with open(os.path.join(self.directory, self.names[object_id]), "rb") as f:
            return StoredObject.from_bytes(object_id, version, f.read())


def build_catalog(object_sizes: Dict[int, int], seed: int, version: int = 1) -> ObjectCatalog:
    cat = ObjectCatalog()
    for j, nbytes in object_sizes.items():
        cat.put(synthetic_object(seed, j, version, nbytes))
    return cat


def manifests_for(placement: Placement, catalog: ObjectCatalog, version: int = 1) -> Dict[int, Manifest]:
    return {s: Manifest(s, [catalog.entry(j, version) for j in objs]) for s, objs in placement.servers.items()}
