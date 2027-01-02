"""Starts several edge server instances on one device, each as its own process."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import List


class InstanceLauncher:
    def __init__(self, script: str, cloud_ip: str, port: int, instances: int):
        self.script, self.cloud_ip, self.port, self.n = script, cloud_ip, port, instances
        self.procs: List[subprocess.Popen] = []

    def run(self) -> None:
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")     # one core per instance
        self.procs = [subprocess.Popen([sys.executable, self.script, "--child", str(i), "--instances", str(self.n),
                                        "--cloud", self.cloud_ip, "--port", str(self.port)], env=env)
                      for i in range(1, self.n + 1)]
        try:
            while any(p.poll() is None for p in self.procs):
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        print("[edge] all instances stopped", flush=True)
