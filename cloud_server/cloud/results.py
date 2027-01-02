"""Writes one results folder per experiment: raw data, summaries, a readable report and figures."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import List

import numpy as np

LABELS = {"coset-masked": "Masked coset points", "common-masked": "Masked common point",
          "coset": "Coset points, unmasked", "common": "Common point, unmasked", "independent": "Independent points",
          "hash-common-masked": "Masked common HMAC-SHA256", "blake2-common-masked": "Masked common BLAKE2b",
          "hmac-common": "MVMS-HMAC-style", "hmac-per-server": "HMAC, per-server key",
          "blake2-per-server": "BLAKE2b, per-server key", "merkle-root": "MEDI-V-style MHT root",
          "merkle-sampled": "EDI-V-style, sampled", "algsig-tags": "EDI-SA-style, sampled + tags",
          "algsig-fresh": "EDI-DA-style, sampled", "matrix": "Matrix PoR adaptation"}


class ResultsFolder:
    def __init__(self, root: Path, quick: bool):
        self.path = root / (time.strftime("run_%Y%m%d_%H%M%S") + ("_quick" if quick else ""))
        self.path.mkdir(parents=True, exist_ok=False)

    def json(self, name: str, obj) -> None:
        (self.path / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")

    def csv(self, name: str, rows: List[dict]) -> None:
        if rows:
            with open(self.path / name, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    @staticmethod
    def summarise(rounds: List[dict]) -> List[dict]:
        groups: dict = {}
        for r in rounds:
            groups.setdefault((r["cache_overlap"], r["edges"], r["method"]), []).append(r)
        out = []
        for (ov, n, m), rs in groups.items():
            col = lambda k: np.array([r[k] for r in rs], dtype=float)                       # noqa: E731
            out.append({"cache_overlap": ov, "edges": n, "replication": rs[0]["replication"], "method": m, "label": LABELS.get(m, m),
                        "rounds": len(rs), "rounds_all_pass": sum(r["all_pass"] for r in rs),
                        "audit_median_ms": float(np.median(col("audit_ms"))), "audit_p5_ms": float(np.percentile(col("audit_ms"), 5)),
                        "audit_p95_ms": float(np.percentile(col("audit_ms"), 95)), "cloud_median_ms": float(np.median(col("cloud_ms"))),
                        "edge_slowest_median_ms": float(np.median(col("edge_slowest_ms"))),
                        "edge_cpu_max_median_ms": float(np.median(col("edge_cpu_max_ms"))),
                        "bytes_down_per_round": int(np.median(col("bytes_down"))), "bytes_up_per_round": int(np.median(col("bytes_up")))})
        return out

    def report(self, meta: dict, summary: List[dict], ops: List[dict]) -> str:
        L = ["Physical experiment", f"  started   {meta['started']}", f"  status    {meta['status']}",
             f"  objects   {meta['objects']}", "", "Edge devices"]
        for h in meta["edge_devices"]:
            L.append(f"  {h['host']}: {h['model']}, {h['cores']} cores, SHA-2 instructions: {h['sha2_instructions']}, "
                     f"{h['instances']} edge server(s), round trip {h['rtt_ms']:.2f} ms")
            if h["instances"] > (h["cores"] or 1):
                L.append(f"    note: {h['instances']} edge servers share {h['cores']} cores; see edge_cpu_max for the time "
                         "without waiting for a core")
            r = h.get("rates")
            if r:
                L.append(f"    speed: polynomial {r['polynomial_MBps']:.0f}, HMAC-SHA256 {r['hmac_sha256_MBps']:.0f}, "
                         f"BLAKE2b {r['blake2b_MBps']:.0f} MB/s")
        last = None
        for r in summary:
            key = (r["cache_overlap"], r["edges"])
            if key != last:
                last = key
                L += ["", f"{r['edges']} edge server(s), {r['cache_overlap']} cache overlap (rho = {r['replication']:.2f})",
                      f"  {'method':28s}{'audit ms':>10s}{'p95':>9s}{'cloud ms':>10s}{'edge ms':>9s}{'edge CPU':>10s}{'passed':>10s}"]
            L.append(f"  {r['label']:28s}{r['audit_median_ms']:10.1f}{r['audit_p95_ms']:9.1f}{r['cloud_median_ms']:10.1f}"
                     f"{r['edge_slowest_median_ms']:9.1f}{r['edge_cpu_max_median_ms']:10.1f}{r['rounds_all_pass']:>6d}/{r['rounds']}")
        if ops:
            L += ["", "Operational test (deliberate faults)"]
            L += [f"  {'ok ' if o['as_expected'] else 'BAD'} {o['scenario']}: {o['verdicts']}  {o['audit_ms']:.0f} ms" for o in ops]
        text = "\n".join(L) + "\n"
        (self.path / "report.txt").write_text(text, encoding="utf-8")
        return text

    def figures(self, summary: List[dict]) -> None:
        """Audit time and cloud computation against the number of edge servers (needs Matplotlib)."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("[cloud] Matplotlib is not installed; figures skipped")
            return
        overlaps = list(dict.fromkeys(r["cache_overlap"] for r in summary))
        methods = list(dict.fromkeys(r["method"] for r in summary))
        colors = ["#257de0", "#00b894", "#5c5c5c", "#f47230", "#f2a600", "#a855c7", "#ee7fac", "#191919"]
        for metric, name, ylabel in (("audit_median_ms", "audit_time", "Complete audit time (ms)"),
                                     ("cloud_median_ms", "cloud_time", "Cloud computation per round (ms)")):
            fig, axes = plt.subplots(1, len(overlaps), figsize=(3.6 * len(overlaps) + 0.4, 3.9), squeeze=False, sharey=True)
            for ax, ov in zip(axes[0], overlaps):
                for i, m in enumerate(methods):
                    rs = sorted((r for r in summary if r["method"] == m and r["cache_overlap"] == ov), key=lambda r: r["edges"])
                    ax.plot([r["edges"] for r in rs], [r[metric] for r in rs], marker="osD^vPX*"[i % 8], ms=4.5, lw=1.4,
                            color=colors[i % len(colors)], label=LABELS.get(m, m))
                ns = sorted({r["edges"] for r in summary})
                ax.set_xscale("log", base=2)
                ax.set_xticks(ns)
                ax.set_xticklabels([str(n) for n in ns])
                ax.minorticks_off()
                ax.set_ylim(bottom=0)
                ax.set_xlabel("Edge servers")
                ax.set_title("Different caches" if ov == "low" else "Identical caches", fontsize=10)
                ax.grid(True, lw=0.5, color="#e6e6e6")
                ax.set_axisbelow(True)
            axes[0][0].set_ylabel(ylabel)
            h, lab = axes[0][0].get_legend_handles_labels()
            fig.legend(h, lab, loc="upper center", ncol=2 if len(overlaps) == 1 else 3, fontsize=8, frameon=False)
            fig.tight_layout(rect=(0, 0, 1, 1 - 0.055 * (1 + (len(methods) - 1) // (2 if len(overlaps) == 1 else 3))))
            for ext in ("pdf", "png"):
                fig.savefig(self.path / f"{name}.{ext}", dpi=200)
            plt.close(fig)
