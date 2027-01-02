"""CLOUD SERVER (mini PC). Start this first:

    python run_cloud.py

Then start the edge servers on the Raspberry Pi (python3 run_edge.py). They connect by themselves, and
this console asks when to start the experiment. Results are written to results/run_<date>_<time>/.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cosetedi  # noqa: E402,F401  (sets one BLAS thread before NumPy loads)

from cloud.experiments import PhysicalExperiment  # noqa: E402
from cloud.registry import EdgeRegistry, local_addresses  # noqa: E402
from cosetedi.baselines.registry import SCHEMES  # noqa: E402

MENU = "\n  [y] start the full experiment   [t] quick test (3 rounds)   [l] list edge servers   [q] quit\n"
PROMPT = "Start the experiment? > "


class Console:
    def __init__(self):
        with open(HERE / "cloud_config.json", encoding="utf-8") as f:
            self.cfg = json.load(f)
        if self.cfg["methods"] == "all":
            self.cfg["methods"] = list(SCHEMES)
        unknown = [m for m in self.cfg["methods"] if m not in SCHEMES]
        if unknown:
            sys.exit(f"unknown method(s) in cloud_config.json: {unknown}; choose from {sorted(SCHEMES)}")
        self.registry = EdgeRegistry(self.cfg["port"], self.cfg["discovery_port"])

    def list_edges(self) -> list:
        edges = self.registry.edges()
        print(f"\n[cloud] {len(edges)} edge server(s) connected")
        for host in dict.fromkeys(e.host for e in edges):
            mine = [e for e in edges if e.host == host]
            print(f"   {mine[0].device['host']} ({host}): {len(mine)} of {mine[0].instances} started, "
                  f"{mine[0].device['model']}, {mine[0].device['cores']} cores")
        return edges

    def start_experiment(self, quick: bool) -> None:
        edges = self.list_edges()
        if not edges:
            print("[cloud] start the edge servers first:  python3 run_edge.py")
            return
        if any(sum(x.host == e.host for x in edges) < e.instances for e in edges):
            if input("[cloud] some instances are still missing. Start anyway? [y/n] > ").strip().lower() != "y":
                return
        path = PhysicalExperiment(edges, self.cfg, HERE, quick).run()
        print("\n" + (path / "report.txt").read_text(encoding="utf-8"))
        print(f"[cloud] results saved in {path}")

    def run(self) -> None:
        try:
            self.registry.start()
        except OSError as e:
            sys.exit(f"[cloud] cannot listen on port {self.cfg['port']}: {e}\n"
                     "        Is another run_cloud.py still open? Otherwise change the port in both config files.")
        ips = local_addresses()
        print(f"[cloud] cloud server running on {', '.join(ips) or 'this device'}, port {self.cfg['port']}")
        print("[cloud] now start the edge servers on the Raspberry Pi:  python3 run_edge.py")
        print("[cloud] waiting for edge servers; they appear below as they connect")
        actions = {"y": lambda: self.start_experiment(False), "t": lambda: self.start_experiment(True), "l": self.list_edges}
        try:
            while True:
                print(MENU, end="")
                self.registry.prompt = PROMPT
                choice = input(PROMPT).strip().lower()
                self.registry.prompt = ""
                if choice == "q":
                    break
                if choice in actions:
                    actions[choice]()
        except (KeyboardInterrupt, EOFError):
            print()
        finally:
            self.registry.stop()
            print("[cloud] stopped")


if __name__ == "__main__":
    Console().run()
