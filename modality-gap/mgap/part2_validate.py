"""Part 2 Stage 1: verify shared pipeline before running any experiment.

Checks (plan_2.md §9 Stage 1):
  - cached embeddings load, finite, correct shapes/dims
  - all embeddings L2-normalized
  - splits A/B/C disjoint (by construction in Part 1; re-verify sizes)
  - reproduce Part 1 baseline metrics on B (gap, paired sim, retrieval, bench Acc)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C        # noqa: E402
import part2_common as P2  # noqa: E402


def main() -> None:
    out = P2.p2_dir("stage1_validation")
    splits = P2.load_splits()
    report = {"checks": []}

    def check(name, ok, detail=""):
        report["checks"].append({"check": name, "pass": bool(ok), "detail": str(detail)})
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

    # --- shapes / finiteness / normalization
    for k, arr in splits.items():
        finite = bool(np.isfinite(arr).all())
        norms = np.linalg.norm(arr, axis=1)
        check(f"{k}: shape {arr.shape} finite={finite}", finite and arr.shape[1] == 256)
        mean_dev = float(abs(norms.mean() - 1))
        max_dev = float(abs(norms - 1).max())
        check(f"{k}: L2-normalized (mean dev={mean_dev:.2e}, max dev={max_dev:.2e})",
              max_dev < 1e-5)

    nA, nB, nC = len(splits["img_A"]), len(splits["img_B"]), len(splits["img_C"])
    check(f"splits sizes A={nA} B={nB} C={nC}", nA == 10000 and nB == 10000 and nC == 4000)

    # --- pair alignment within split (paired sim should be well above random)
    imgB, txtB = splits["img_B"], splits["txt_B"]
    paired = float(np.einsum("ij,ij->i", imgB, txtB).mean())
    check(f"B paired sim = {paired:.4f} (Part 1: 0.4711)", abs(paired - 0.4711) < 0.002)

    # --- reproduce Part 1 geometry on B
    g = C.gap_metrics(imgB, txtB)
    check(f"B centroid distance = {g['centroid_distance']:.4f} (Part 1: 0.7481)",
          abs(g["centroid_distance"] - 0.7481) < 0.002)
    check(f"B angular separation = {g['angular_separation_deg']:.2f} deg (Part 1: 57.96)",
          abs(g["angular_separation_deg"] - 57.96) < 0.2)

    # --- reproduce Part 1 retrieval on B
    sim = txtB @ imgB.T
    r, _, _ = P2.retrieval_from_sim(sim)
    check(f"B I2T_R@1 = {r['I2T_R@1']:.4f} (Part 1: 0.0187)", abs(r["I2T_R@1"] - 0.0187) < 0.001)
    check(f"B T2I_R@1 = {r['T2I_R@1']:.4f} (Part 1: 0.0197)", abs(r["T2I_R@1"] - 0.0197) < 0.001)

    # --- reproduce Part 1 bench classification (baseline = no transform)
    bench = P2.load_bench_emb()
    for b in C.BENCHES:
        be = bench[b]
        acc = float((np.argmax(be["txt"] @ be["img"].T, axis=0) == be["labels"]).mean())
        print(f"[info] {b} Acc@1 = {acc:.4f} (Part 1: "
              f"{0.315423 if b=='WHU-RS19' else 0.140977})")
        check(f"{b} Acc@1 reproduced", abs(acc - (0.315423 if b == "WHU-RS19" else 0.140977)) < 0.002)

    # --- fit stats sanity on A
    imgA, txtA = splits["img_A"], splits["txt_A"]
    mu_i, Sig_i = P2.fit_stats(imgA)
    mu_t, Sig_t = P2.fit_stats(txtA)
    w_i, _ = P2.eigh_m(Sig_i)
    w_t, _ = P2.eigh_m(Sig_t)
    report["cov_diagnostics"] = {
        "lambda_max_img": float(w_i.max()), "lambda_min_img": float(w_i.min()),
        "lambda_max_txt": float(w_t.max()), "lambda_min_txt": float(w_t.min()),
        "cond_img": float(w_i.max() / max(w_i.min(), 1e-12)),
        "cond_txt": float(w_t.max() / max(w_t.min(), 1e-12)),
        "eff_rank_img": P2.eff_rank(w_i), "eff_rank_txt": P2.eff_rank(w_t),
        "mu_img_norm": float(np.linalg.norm(mu_i)), "mu_txt_norm": float(np.linalg.norm(mu_t)),
        "gap_A": float(np.linalg.norm(mu_i - mu_t)),
        "paired_A": float(np.einsum('ij,ij->i', imgA, txtA).mean()),
    }
    print("\n[cov diagnostics A]", json.dumps(report["cov_diagnostics"], indent=2))

    P2.save_json(report, out / "validation_report.json")
    ok = all(c["pass"] for c in report["checks"])
    print(f"\nStage 1: {'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
