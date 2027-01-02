"""Description and basic speed of the device an edge server runs on."""
from __future__ import annotations

import hashlib
import hmac
import os
import platform
import socket
import time

import numpy as np


class Device:
    @staticmethod
    def _read(path: str) -> str:
        try:
            with open(path) as f:
                return f.read().strip("\x00\n ")
        except OSError:
            return ""

    @classmethod
    def describe(cls) -> dict:
        cpu = cls._read("/proc/cpuinfo")
        feats = next((ln for ln in cpu.splitlines() if ln.lower().startswith(("features", "flags"))), "")
        words = feats.split(":", 1)[-1].split()
        name = next((ln.split(":", 1)[1].strip() for ln in cpu.splitlines() if ln.lower().startswith("model name")), "")
        return {"host": socket.gethostname(), "model": cls._read("/proc/device-tree/model") or name or platform.processor(),
                "cores": os.cpu_count(), "sha2_instructions": ("sha2" in words or "sha_ni" in words) if words else None,
                "machine": platform.machine(), "system": platform.platform(), "python": platform.python_version(),
                "numpy": np.__version__, "memory": next(iter(cls._read("/proc/meminfo").splitlines()), "").split(":")[-1].strip()}

    @classmethod
    def temperature(cls):
        t = cls._read("/sys/class/thermal/thermal_zone0/temp")
        return int(t) / 1000 if t.lstrip("-").isdigit() else None

    @staticmethod
    def rates(mib: int = 4) -> dict:
        """Single-instance speed (MB/s) of the three fingerprint primitives on 4 MiB of data."""
        from cosetedi.encoding import pack_bytes
        from cosetedi.field import Ext4
        from cosetedi.kernels import EvalKernel
        data = np.random.default_rng(1).integers(0, 256, mib << 20, dtype=np.uint8).tobytes()
        v, x, k = pack_bytes(data), Ext4.random(), EvalKernel()

        def rate(fn) -> float:
            fn()
            ts = []
            for _ in range(5):
                t0 = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t0)
            return len(data) / sorted(ts)[2] / 1e6

        return {"polynomial_MBps": rate(lambda: k.eval_base_multi(v, [x])),
                "hmac_sha256_MBps": rate(lambda: hmac.new(b"k" * 32, data, hashlib.sha256).digest()),
                "blake2b_MBps": rate(lambda: hashlib.blake2b(data, key=b"k" * 32, digest_size=32).digest())}
