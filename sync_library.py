"""Copies the shared library from simulation/cosetedi to both device folders.

Each device folder is self-contained, so that it can be copied to its machine alone. Edit the library in
simulation/ and run `python sync_library.py` afterwards. `--check` only reports differences.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "simulation" / "cosetedi"
COMMON = ["__init__.py", "field.py", "ntt.py", "encoding.py", "kernels.py", "batch.py", "multipoint.py", "strategies.py",
          "protocol.py", "matrix_por.py", "nodes.py", "netlink.py", "baselines"]
TARGETS = {"edge_server": COMMON, "cloud_server": COMMON + ["workloads.py", "experiments/__init__.py", "experiments/base.py"]}


def files(items):
    for it in items:
        p = SRC / it
        yield from sorted(p.rglob("*.py")) if p.is_dir() else [p]


def main() -> int:
    check, bad = "--check" in sys.argv, 0
    for folder, items in TARGETS.items():
        dst = ROOT / folder / "cosetedi"
        if not check and dst.exists():
            shutil.rmtree(dst)
        for f in files(items):
            t = dst / f.relative_to(SRC)
            if check:
                if not t.exists() or t.read_bytes() != f.read_bytes():
                    print("differs:", t.relative_to(ROOT))
                    bad += 1
            else:
                t.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, t)
    print("checked" if check else "library copied to cloud_server/ and edge_server/")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
