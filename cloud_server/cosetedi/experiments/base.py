from __future__ import annotations

import csv
import json
import os
import platform
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, List


def environment() -> dict:
    import numpy as np
    info = {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(),
            "processor": platform.processor(), "system": platform.platform(),
            "cpu_count": os.cpu_count(), "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "timer": "time.perf_counter", "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        with open("/proc/cpuinfo") as f:
            txt = f.read()
        for key in ("model name", "CPU part", "CPU implementer"):
            for line in txt.splitlines():
                if line.startswith(key):
                    info[key] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        with open("/proc/meminfo") as f:
            info["mem_total"] = f.readline().split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        info["affinity"] = sorted(os.sched_getaffinity(0))
    except AttributeError:
        pass
    return info


class Experiment(ABC):
    name = "experiment"

    def __init__(self, out_dir: str | os.PathLike = "results", quick: bool = False):
        self.out = Path(out_dir) / self.name
        self.out.mkdir(parents=True, exist_ok=True)
        self.quick = quick

    @abstractmethod
    def run(self) -> dict:
        ...

    def log(self, *a) -> None:
        print(f"[{self.name}]", *a, flush=True)

    def save_rows(self, rows: List[dict], fname: str = "rows.csv") -> None:
        if not rows:
            return
        keys: List[str] = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(self.out / fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(r)

    def save_json(self, obj, fname: str = "summary.json") -> None:
        with open(self.out / fname, "w") as f:
            json.dump(obj, f, indent=1, default=str)

    def execute(self) -> dict:
        t0 = time.perf_counter()
        res = self.run()
        res["environment"] = environment()
        res["wall_seconds"] = time.perf_counter() - t0
        self.save_json(res)
        self.log(f"done in {res['wall_seconds']:.1f} s -> {self.out}")
        return res


def chunks(xs: Iterable, n: int):
    xs = list(xs)
    for i in range(0, len(xs), n):
        yield xs[i:i + n]
