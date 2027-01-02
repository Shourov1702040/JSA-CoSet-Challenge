"""EDGE SERVER (Raspberry Pi). Start this after the cloud server:

    python3 run_edge.py                     uses edge_config.json (4 instances, finds the cloud server itself)
    python3 run_edge.py --instances 8       8 edge servers on this device
    python3 run_edge.py --cloud 192.168.1.10     if the cloud server is not found automatically

Stop with Ctrl+C. The instances reconnect by themselves when the cloud server is restarted.
"""
import argparse
import json
import os
import signal
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main() -> None:
    with open(os.path.join(HERE, "edge_config.json")) as f:
        cfg = json.load(f)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cloud", default=cfg["cloud_ip"], help="IP address of the cloud server, or 'auto'")
    ap.add_argument("--port", type=int, default=cfg["port"])
    ap.add_argument("--instances", type=int, default=cfg["instances"], help="edge servers to run on this device")
    ap.add_argument("--child", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.instances < 1:
        ap.error("--instances must be at least 1")

    if a.child:
        import cosetedi  # noqa: F401  (sets one BLAS thread before NumPy loads)
        from edge.agent import EdgeAgent
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        try:
            EdgeAgent(a.cloud, a.port, a.child, a.instances).run_forever()
        except KeyboardInterrupt:
            pass
        return

    from edge.discovery import CloudFinder
    from edge.launcher import InstanceLauncher
    ip, port = a.cloud, a.port
    try:
        if ip == "auto":
            print("[edge] searching for the cloud server on this network ...", flush=True)
            ip, port = CloudFinder(cfg["discovery_port"]).wait()
            print(f"[edge] found the cloud server at {ip}:{port}", flush=True)
        print(f"[edge] starting {a.instances} edge server instance(s); press Ctrl+C to stop", flush=True)
        InstanceLauncher(os.path.abspath(__file__), ip, port, a.instances).run()
    except KeyboardInterrupt:
        print("\n[edge] stopped")


if __name__ == "__main__":
    main()
