"""Finish part2_e3_gap_scaling: plot 5 (cheap centroid distances) + report + record.

The full pipeline already saved sweep_B.csv, metrics_C.csv, bootstrap_results.csv,
geometry_C.csv, selected.json and plots 1-4 before we killed the slow plot-5 loop.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import part2_common as P2  # noqa: E402
import part2_e3_gap_scaling as E3  # noqa: E402

out = P2.p2_dir("experiment_03_gap_scaling")
splits = P2.load_splits()

lambdas = [round(0.1 * i, 1) for i in range(16)]
allB = pd.read_csv(out / "sweep_B.csv")
rowsB = allB[allB.type == "shared"].to_dict("records")
rowsR = allB[allB.type == "random"].to_dict("records")
rowsG = allB[allB.type == "permod"].to_dict("records")
rowsGeo = pd.read_csv(out / "geometry_C.csv").to_dict("records")
selected = P2.load_json(out / "selected.json") if hasattr(P2, "load_json") else __import__("json").load(open(out / "selected.json"))
rowsC = pd.read_csv(out / "metrics_C.csv").to_dict("records")
boot = pd.read_csv(out / "bootstrap_results.csv").to_dict("records")

imgA, txtA = splits["img_A"].astype(np.float64), splits["txt_A"].astype(np.float64)
mu_i, _ = P2.fit_stats(imgA)
mu_t, _ = P2.fit_stats(txtA)
d = (mu_i - mu_t) / np.linalg.norm(mu_i - mu_t)


def apply_gap(z, dirv, lam):
    y = z.astype(np.float64) - lam * (z @ dirv)[:, None] * dirv[None, :]
    return y / np.linalg.norm(y, axis=1, keepdims=True)


def centroid_gap(zi, zt):
    return float(np.linalg.norm(zi.mean(axis=0) - zt.mean(axis=0)))


# ---- plot 5: retrieval vs residual gap (B)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

pd_ = out / "plots"
rowsG6 = []
for lam in lambdas:
    zi = apply_gap(splits["img_B"], d, lam)
    zt = apply_gap(splits["txt_B"], d, lam)
    r = [x for x in rowsB if abs(x["lambda_img"] - lam) < 1e-9][0]
    rowsG6.append((centroid_gap(zi, zt), r["I2T_R@1"] * 100, r["T2I_R@1"] * 100))

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, idx, lab in ((axes[0], 1, "I2T R@1 (B)"), (axes[1], 2, "T2I R@1 (B)")):
    gaps = np.array([x[0] for x in rowsG6])
    vals = np.array([x[idx] for x in rowsG6])
    order = np.argsort(gaps)
    ax.plot(gaps[order], vals[order], "o-", ms=3, color="tab:blue", label="gap direction")
    rr = pd.DataFrame(rowsR)
    samp = rr[rr.lambda_img.isin([0.0, 0.5, 1.0])]
    for _, rw in samp.iterrows():
        rd = E3.rand_dir(int(rw["seed"]))
        zi = apply_gap(splits["img_B"], rd, float(rw["lambda_img"]))
        zt = apply_gap(splits["txt_B"], rd, float(rw["lambda_img"]))
        ax.scatter(centroid_gap(zi, zt), rw[["I2T_R@1", "T2I_R@1"][idx - 1]] * 100,
                   color="grey", alpha=0.6, s=14)
    ax.set_xlabel("residual centroid distance")
    ax.set_ylabel(lab)
    P2.style_ax(ax)
    ax.legend(fontsize=8)
P2.savefig(fig, pd_ / "05_retrieval_vs_residual_gap_B.png")
print("[E3-finish] plot 5 saved")

E3.report(out, lambdas, rowsB, rowsR, rowsG, rowsGeo, selected, rowsC, boot)
P2.record(out, experiment="part2_e3_gap_scaling",
          best_shared_lambda=selected["best_shared_lambda"],
          best_permod=selected["best_permod"])
print("[E3-finish] report + record written")
