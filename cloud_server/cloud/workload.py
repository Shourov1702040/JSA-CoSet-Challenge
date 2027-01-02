"""What each edge server caches: real files from data/ if there are any, generated packages otherwise."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

from cosetedi.encoding import Manifest, StoredObject, synthetic_object
from cosetedi.workloads import FileWorkload, ModelPackageWorkload, Placement


class CacheWorkload:
    def __init__(self, data_dir: Path, edges: int, cfg: dict):
        files = [p for p in data_dir.iterdir() if p.is_file() and p.name != "README.txt" and not p.name.startswith(".")] \
            if data_dir.is_dir() else []
        self.real = bool(files)
        budget, skew, self.seed = cfg["cache_mib_per_edge"], cfg["popularity_skew"], cfg["seed"]
        if self.real:
            self.wl = _DataFolder(str(data_dir), edges, budget, skew, self.seed)
        else:
            self.wl = ModelPackageWorkload(edges, cfg["packages"], budget, skew, self.seed)
        self.sizes: Dict[int, int] = self.wl.sizes

    def placement(self, overlap: str) -> Placement:
        p = self.wl.placement(identical=overlap == "high")
        if any(not objs for objs in p.servers.values()):
            raise ValueError("no file fits in an edge cache; raise cache_mib_per_edge in cloud_config.json")
        return p

    def load(self, object_id: int, version: int = 1) -> StoredObject:
        """Version 2 is a changed file of the same size, used by the update test."""
        if not self.real:
            return synthetic_object(self.seed, object_id, version, self.sizes[object_id])
        o = self.wl.load(object_id, version)
        if version > 1:
            raw = bytearray(o.raw)
            raw[0] ^= 0xFF
            o = StoredObject.from_bytes(object_id, version, bytes(raw))
        return o

    def rho(self, p: Placement) -> float:
        h = p.holders()
        return sum(self.sizes[j] * len(v) for j, v in h.items()) / sum(self.sizes[j] for j in h)

    @staticmethod
    def manifests(p: Placement, catalog) -> Dict[int, Manifest]:
        return {s: Manifest(s, [catalog.entry(j, 1) for j in objs]) for s, objs in p.servers.items()}


class _DataFolder(FileWorkload):
    def __init__(self, directory: str, *a):
        super().__init__(directory, *a)
        keep = [j for j, n in enumerate(self.names) if n != "README.txt" and not n.startswith(".") and self.sizes[j] > 0]
        self.sizes = {i: self.sizes[j] for i, j in enumerate(keep)}
        self.names = [self.names[j] for j in keep]
        self.packages = len(self.names)
