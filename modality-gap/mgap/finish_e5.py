"""Finish part2_e5_coral: plots 4-5 + report + record (data already saved)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import part2_common as P2  # noqa: E402
import part2_e5_coral as E5  # noqa: E402
import common as C  # noqa: E402

out = P2.p2_dir("experiment_05_coral")
allB = pd.read_csv(out / "coral_metrics_B.csv")
rowsE = pd.read_csv(out / "covariance_error.csv").to_dict("records")
rowsC = pd.read_csv(out / "metrics_C.csv").to_dict("records")
boot = pd.read_csv(out / "bootstrap_results.csv").to_dict("records")
sel = json.loads((out / "selection.json").read_text())
if not (allB.condition == "baseline").any():
    splits0 = P2.load_splits()
    bench0 = P2.load_bench_emb()
    baseB, _, _ = P2.retrieval_from_sim(splits0["txt_B"] @ splits0["img_B"].T)
    for b in C.BENCHES:
        baseB.update(P2.bench_eval(b, bench0[b]["img"], bench0[b]["txt"], bench0[b]["labels"]))
    allB.loc[len(allB)] = {**baseB, "condition": "baseline"}
best = allB[allB.condition == sel["best_on_B"]].iloc[0]
chosen_names = {k: None for k in sel["chosen"]}

splits = P2.load_splits()
imgC, txtC = splits["img_C"], splits["txt_C"]
mu_i, cov_i = P2.fit_stats(splits["img_A"].astype(np.float64))
mu_t, cov_t = P2.fit_stats(splits["txt_A"].astype(np.float64))
w_i, _ = P2.eigh_m(cov_i)
w_t, _ = P2.eigh_m(cov_t)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

pd_ = out / "plots"
c = {r["condition"]: r for r in rowsC}
best_name = next(k for k in c if k.startswith("best_"))

# reconstruct transform for the best condition
variant, eps = sel["best_on_B"].split("_eps")[0], float(sel["best_on_B"].split("_eps")[1])
tr = E5.build_transforms(mu_i, cov_i, mu_t, cov_t, eps)[variant]
zt = E5.apply_map(txtC, tr["txt"][0], tr["txt"][1])
zi = E5.apply_map(imgC, tr["img"][0], tr["img"][1])

# 4. PAIRED similarity before/after (per-row dot products — the intended semantics)
fig, ax = plt.subplots(figsize=(7, 4.2))
for lab, a, b, col in (("baseline", imgC, txtC, "grey"), ("CORAL", zi, zt, "tab:blue")):
    paired = (a.astype(np.float64) * b.astype(np.float64)).sum(axis=1)
    ax.hist(paired, bins=60, alpha=0.6, density=True,
            label=f"{lab} (mean {paired.mean():.3f})", color=col)
ax.set_xlabel("paired cosine similarity (C)")
P2.style_ax(ax, f"Paired similarity before/after {best_name}")
ax.legend(fontsize=8)
P2.savefig(fig, pd_ / "04_paired_sim_C.png")

# 5. covariance eigenvalue spectra before/after
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (w, lab) in ((axes[0], (w_i, "image")), (axes[1], (w_t, "text"))):
    ax.plot(np.sort(w)[::-1], "o-", ms=2.5, color="tab:grey", label=f"{lab} (A, before)")
    if lab == "image":
        zw = np.sort(np.linalg.eigvalsh(E5.cov_of(E5.apply_map(splits["img_C"], tr["img"][0], tr["img"][1]))))[::-1]
    else:
        zw = np.sort(np.linalg.eigvalsh(E5.cov_of(E5.apply_map(splits["txt_C"], tr["txt"][0], tr["txt"][1]))))[::-1]
    ax.plot(zw, "s-", ms=2.5, color="tab:blue", label=f"{lab} (after, C)")
    ax.set_yscale("log")
    ax.set_xlabel("eigenvalue index (desc)")
    ax.set_ylabel("eigenvalue")
    P2.style_ax(ax, f"{lab} covariance spectrum")
    ax.legend(fontsize=8)
P2.savefig(fig, pd_ / "05_cov_spectra.png")
print("[E5-finish] plots 4-5 saved")

E5.report(out, allB, rowsE, best, rowsC, boot, chosen_names)
P2.record(out, experiment="part2_e5_coral", best_on_B=sel["best_on_B"])
print("[E5-finish] report + record written")
