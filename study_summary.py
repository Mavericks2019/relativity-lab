"""Summarize per-pose paired speed ratios from rotation_study.py."""
from collections import defaultdict
from pathlib import Path
import csv
import numpy as np


def summarize(rows):
    groups = defaultdict(dict)
    for row in rows:
        group = groups[(row["scene"], int(row["triangles"]))]
        pair = (int(row["pose"]), row["mode"])
        if pair in group:
            raise ValueError("Duplicate pose and method")
        group[pair] = row
    for (name, triangles), group in sorted(groups.items()):
        poses = sorted({p for p,_ in group})

        def values(method, key="gpu_ms"):
            return np.array([float(group[p, method][key]) for p in poses])

        curved, ray = values("curved"), values("ray")
        if np.any(curved <= 0) or np.any(ray <= 0):
            raise ValueError("GPU timer resolution insufficient, increase --batch")
        ratios = ray / curved
        out = dict(scene=name, triangles=triangles, poses=len(poses),
                   curved_wins=np.sum(curved < ray), min_speedup=ratios.min(),
                   median_speedup=np.median(ratios), max_speedup=ratios.max(),
                   median_candidates=int(np.median(values("curved","candidates"))),
                   wide_over_curved="", wide_candidates_ratio="", median_wide_ms="",
                   median_wide_candidates="")
        if (poses[0], "wide") in group:
            counts = values("wide", "candidates")
            out.update(wide_over_curved=np.median(values("wide")/curved),
                       wide_candidates_ratio=np.median(counts/values("curved","candidates")),
                       median_wide_ms=np.median(values("wide")),
                       median_wide_candidates=int(np.median(counts)))
        for method in ("vertex", "tess4", "curved", "ray"):
            out[method+"_ms"] = np.median(values(method))
            if method != "ray":
                out[method+"_median_xor"] = np.median(values(method,"xor_px"))
                out[method+"_max_xor"] = int(values(method,"xor_px").max())
                out[method+"_median_p99"] = np.median(values(method,"xyz_p99"))
                out[method+"_max_position"] = values(method,"xyz_max").max()
        yield out


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    with (root/"rotation-study.csv").open(encoding="utf-8") as f:
        summary = list(summarize(csv.DictReader(f)))
    with (root/"rotation-summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
