"""Part 2 shared infrastructure: A/B/C protocol, linear transforms, evaluation.

Protocol (plan_2.md §1):
  - Fit split A (10k pairs): all transformation statistics / alignment parameters.
  - Validation split B (10k pairs): hyper-parameter selection.
  - Test split C (4k pairs): final reporting only.
  - Conventions: transformation applied, then L2-normalize, then cosine via dot.
    float64 for covariance / sqrt / isqrt; eps*I added to eigenvalues; float32 for evaluation.
  - Selection rule (recorded): mean of I2T_R@1 and T2I_R@1 on B.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402

P2 = C.RESULTS / "part2"

SEL_KEYS = ["I2T_R@1", "T2I_R@1"]

# plotting helpers re-exported from common
style_ax = C.style_ax
savefig = C.savefig


def p2_dir(name: str) -> Path:
    d = P2 / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def sel_score(row: dict) -> float:
    return float(np.mean([row[k] for k in SEL_KEYS]))


# ---------------------------------------------------------------- data
def load_splits() -> dict:
    embd = C.COMMON / "embeddings"
    out = {}
    for s in "ABC":
        out[f"img_{s}"] = np.load(embd / f"img_{s}.npy").astype(np.float32)
        out[f"txt_{s}"] = np.load(embd / f"txt_{s}.npy").astype(np.float32)
    return out


BENCH_EMB_CACHE = C.COMMON / "bench_emb"


def load_bench_emb(force: bool = False) -> dict:
    """256-d normalized bench embeddings (backbone features + checkpoint heads), cached."""
    if (BENCH_EMB_CACHE / "meta.json").exists() and not force:
        out = {}
        for bench in C.BENCHES:
            out[bench] = {
                "img": np.load(BENCH_EMB_CACHE / f"{bench}_img.npy").astype(np.float32),
                "txt": np.load(BENCH_EMB_CACHE / f"{bench}_txt.npy").astype(np.float32),
                "labels": np.load(BENCH_EMB_CACHE / f"{bench}_labels.npy"),
                "classes": json.load(open(BENCH_EMB_CACHE / f"{bench}_classes.json")),
            }
        return out

    import torch
    heads = C.load_head_state()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    heads["image_proj"] = heads["image_proj"].to(dev).eval()
    heads["text_proj"] = heads["text_proj"].to(dev).eval()
    bench_cache = C.COMMON / "bench"
    BENCH_EMB_CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    for bench in C.BENCHES:
        img = C.project_one(torch.from_numpy(np.load(bench_cache / f"{bench}_img.npy")).to(dev),
                            heads["image_proj"]).cpu().numpy().astype(np.float32)
        txt = C.project_one(torch.from_numpy(np.load(bench_cache / f"{bench}_txt.npy")).to(dev),
                            heads["text_proj"]).cpu().numpy().astype(np.float32)
        labels = np.load(bench_cache / f"{bench}_labels.npy")
        classes = json.load(open(bench_cache / f"{bench}_classes.json"))
        out[bench] = {"img": img, "txt": txt, "labels": labels, "classes": classes}
        np.save(BENCH_EMB_CACHE / f"{bench}_img.npy", img)
        np.save(BENCH_EMB_CACHE / f"{bench}_txt.npy", txt)
        np.save(BENCH_EMB_CACHE / f"{bench}_labels.npy", labels)
        with open(BENCH_EMB_CACHE / f"{bench}_classes.json", "w") as f:
            json.dump(classes, f)
    with open(BENCH_EMB_CACHE / "meta.json", "w") as f:
        json.dump({"note": "256-d normalized bench embeddings = backbone feats @ checkpoint heads",
                   "sources": {b: str(C.COMMON / "bench" / f"{b}_{k}.npy")
                               for b in C.BENCHES for k in ("img", "txt", "labels")}}, f, indent=2)
    return out


# ---------------------------------------------------------------- fit statistics
def fit_stats(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean + covariance (float64, ddof=1) of a set of embeddings (fit split A)."""
    z64 = np.asarray(z, dtype=np.float64)
    mu = z64.mean(axis=0)
    Zc = z64 - mu
    Sigma = (Zc.T @ Zc) / (len(z) - 1)
    return mu, Sigma


def eigh_m(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ascending eigenvalues + orthonormal eigenvectors (columns) of symmetric S."""
    w, V = np.linalg.eigh(np.asarray(S, dtype=np.float64))
    return w, V


def isqrtm(S: np.ndarray, eps: float) -> np.ndarray:
    """Symmetric (S + eps*I)^{-1/2} via eigendecomposition (no explicit inverse)."""
    w, V = eigh_m(S)
    return V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T


def sqrtm(S: np.ndarray, eps: float) -> np.ndarray:
    """Symmetric (S + eps*I)^{1/2} via eigendecomposition."""
    w, V = eigh_m(S)
    return V @ np.diag(np.sqrt(np.clip(w + eps, 1e-12, None))) @ V.T


def shrink_cov(Sigma: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    c = float(np.trace(Sigma) / Sigma.shape[0])
    return (1.0 - alpha) * Sigma + alpha * c * np.eye(len(Sigma)), c


def eff_rank(w: np.ndarray) -> float:
    p = np.clip(w, 0, None)
    p = p / p.sum()
    nz = p > 0
    return float(np.exp(-(p[nz] * np.log(p[nz])).sum()))


# ---------------------------------------------------------------- transforms
def normalize_rows(z: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(z, axis=1, keepdims=True)
    n = np.where(n < 1e-12, 1.0, n)
    return (z / n).astype(np.float32)


def apply_cond(z: np.ndarray, A: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """y = normalize(z @ A + b).  A: (D x D') float64 (D' == D except PCA whitening)."""
    y = np.asarray(z, dtype=np.float32) @ np.asarray(A, dtype=np.float64)
    if b is not None:
        y = y + np.asarray(b, dtype=np.float64)
    return normalize_rows(y)


I256 = None


def eye() -> np.ndarray:
    global I256
    if I256 is None:
        I256 = np.eye(C.EMBED_DIM, dtype=np.float64)
    return I256


# Part-1 baselines, re-fitted on A for a consistent Part-2 protocol
def baselines_A(img_A: np.ndarray, txt_A: np.ndarray) -> dict:
    mu_i, _ = fit_stats(img_A)
    mu_t, _ = fit_stats(txt_A)
    d = mu_i - mu_t
    d = d / np.linalg.norm(d)
    randoms = [np.random.default_rng(s).normal(size=C.EMBED_DIM)
               for s in range(C.RANDOM_SEEDS)]
    randoms = [r / np.linalg.norm(r) for r in randoms]
    Id = eye()
    conds = {
        "original": (Id, None, Id, None),
        "center": (Id, -mu_i, Id, -mu_t),
        "gap_removal": (Id - np.outer(d, d), None, Id - np.outer(d, d), None),
    }
    for k, r in enumerate(randoms):
        P = Id - np.outer(r, r)
        conds[f"random_{k}"] = (P, None, P, None)
    return {"conds": conds, "d": d, "mu_img": mu_i, "mu_txt": mu_t, "randoms": randoms}


# ---------------------------------------------------------------- evaluation
def retrieval_from_sim(sim: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    """sim: (n_txt, n_img) 1:1 pairs (text i <-> image i). R@K, median rank, MRR + per-query ranks.

    I2T: for image j, rank of its caption text j among texts.
    T2I: for text i, rank of its image i among images.
    """
    n = sim.shape[0]
    diag = np.diag(sim)
    ranks_i2t = (sim > diag[None, :]).sum(axis=0) + 1
    ranks_t2i = (sim > diag[:, None]).sum(axis=1) + 1
    out = {}
    for k in (1, 5, 10):
        out[f"I2T_R@{k}"] = float((ranks_i2t <= k).mean())
        out[f"T2I_R@{k}"] = float((ranks_t2i <= k).mean())
    out["I2T_median_rank"] = float(np.median(ranks_i2t))
    out["T2I_median_rank"] = float(np.median(ranks_t2i))
    out["I2T_MRR"] = float((1.0 / ranks_i2t).mean())
    out["T2I_MRR"] = float((1.0 / ranks_t2i).mean())
    return out, ranks_i2t, ranks_t2i


def bench_eval(bench: str, img_t: np.ndarray, txt_t: np.ndarray, labels: np.ndarray) -> dict:
    sim = txt_t @ img_t.T  # (C, N)
    C_, N = sim.shape
    out = {}
    rt = np.argsort(-sim, axis=1)
    for k in (1, 5, 10):
        kk = min(k, N)
        out[f"{bench}_T2I_R@{k}"] = float(np.any(labels[rt[:, :kk]] == np.arange(C_)[:, None], axis=1).mean())
    ri = np.argsort(-sim, axis=0)
    for k in (1, 5, 10):
        out[f"{bench}_I2T_R@{k}"] = float(np.any(labels[None, :] == ri[:k, :], axis=0).mean())
    out[f"{bench}_Acc@1"] = float((np.argmax(sim, axis=0) == labels).mean())
    return out


def geometry_metrics(img: np.ndarray, txt: np.ndarray) -> dict:
    g = C.gap_metrics(img, txt)
    p = C.positive_negative_sim(img, txt)
    corr = C.cross_sim_correlation(img, txt)
    out = {**g, **p, **corr}
    out.pop("n", None)
    return out


def modality_classifier(img_A: np.ndarray, txt_A: np.ndarray,
                        img_B: np.ndarray, txt_B: np.ndarray,
                        img_C: np.ndarray, txt_C: np.ndarray,
                        C_grid=(0.01, 0.1, 1.0, 10.0, 100.0)) -> dict:
    """Linear modality classifier: fit on A (tune C on B), evaluate on C."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def stack(img, txt):
        X = np.vstack([img, txt])
        y = np.r_[np.zeros(len(img)), np.ones(len(txt))]
        return X, y

    XA, yA = stack(img_A, txt_A)
    XB, yB = stack(img_B, txt_B)
    XC, yC = stack(img_C, txt_C)
    best = None
    for c in C_grid:
        sc = StandardScaler().fit(XA)
        clf = LogisticRegression(C=c, max_iter=2000).fit(sc.transform(XA), yA)
        acc_b = float(clf.predict(sc.transform(XB)).mean() if False else (clf.predict(sc.transform(XB)) == yB).mean())
        if best is None or acc_b > best["acc_B"]:
            best = {"C": c, "acc_B": acc_b, "scaler": sc, "clf": clf}
    sc, clf = best["scaler"], best["clf"]
    acc_A = float((clf.predict(sc.transform(XA)) == yA).mean())
    acc_C = float((clf.predict(sc.transform(XC)) == yC).mean())
    return {"modality_C": float(best["C"]), "modality_acc_A": acc_A,
            "modality_acc_B": float(best["acc_B"]), "modality_acc_C": acc_C}


def bootstrap_r1(ranks_cond: np.ndarray, ranks_base: np.ndarray,
                 n_boot: int = 2000, seed: int = C.SEED) -> dict:
    """Paired bootstrap over queries: 95% CI of R@1(cond) - R@1(base)."""
    rng = np.random.default_rng(seed)
    n = len(ranks_cond)
    idx = rng.integers(0, n, size=(n_boot, n))
    h_c = (ranks_cond <= 1)[idx].mean(axis=1)
    h_b = (ranks_base <= 1)[idx].mean(axis=1)
    diff = h_c - h_b
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"delta": float(diff.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi)}


def eval_condition(name: str, A_img: np.ndarray, b_img, A_txt: np.ndarray, b_txt,
                   splits: dict, bench: dict,
                   geometry_B: bool = False) -> tuple[dict, dict, dict]:
    """Evaluate one linear condition on B (selection) and C (report).

    Condition = (z @ A + b) then L2-normalize, applied per modality.
    Returns (row_B, row_C, meta) with retrieval + bench classification on both splits,
    geometry on C (and B if requested) and the linear modality classifier fit on A,
    tuned on B, evaluated on C.  meta holds per-query ranks for bootstrapping.
    """
    rowB: dict = {"condition": name}
    rowC: dict = {"condition": name}
    meta: dict = {}

    for split, row in (("B", rowB), ("C", rowC)):
        zi = apply_cond(splits[f"img_{split}"], A_img, b_img)
        zt = apply_cond(splits[f"txt_{split}"], A_txt, b_txt)
        sim = zt @ zi.T
        r, ranks_i2t, ranks_t2i = retrieval_from_sim(sim)
        row.update(r)
        if split == "B":
            meta["ranks_B"] = (ranks_i2t, ranks_t2i)
        else:
            meta["ranks_C"] = (ranks_i2t, ranks_t2i)
        for b in C.BENCHES:
            be = bench[b]
            row.update(bench_eval(b, apply_cond(be["img"], A_img, b_img),
                                  apply_cond(be["txt"], A_txt, b_txt), be["labels"]))

    # geometry on C always (report split); on B when requested
    img_C, txt_C = splits["img_C"], splits["txt_C"]
    ziC = apply_cond(img_C, A_img, b_img)
    ztC = apply_cond(txt_C, A_txt, b_txt)
    geo_C = geometry_metrics(ziC, ztC)
    rowC.update(geo_C)
    if geometry_B:
        ziB = apply_cond(splits["img_B"], A_img, b_img)
        ztB = apply_cond(splits["txt_B"], A_txt, b_txt)
        rowB.update(geometry_metrics(ziB, ztB))

    # linear modality classifier: fit on A, tune on B, evaluate on C
    ziA = apply_cond(splits["img_A"], A_img, b_img)
    ztA = apply_cond(splits["txt_A"], A_txt, b_txt)
    rowC.update(modality_classifier(ziA, ztA,
                                    apply_cond(splits["img_B"], A_img, b_img),
                                    apply_cond(splits["txt_B"], A_txt, b_txt),
                                    ziC, ztC))
    return rowB, rowC, meta


# ---------------------------------------------------------------- io helpers
def save_rows(rows: list[dict], path: Path) -> None:
    import pandas as pd
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def record(out: Path, experiment: str, **extra) -> None:
    info = {"protocol": "fit A / select B / report C",
            "split_sizes": {"A": 10000, "B": 10000, "C": 4000},
            "selection_rule": "mean(I2T_R@1, T2I_R@1) on B",
            "precision": "float64 for covariance/sqrt; eps added to eigenvalues; "
                         "L2-normalize after transform; float32 for evaluation",
            **extra}
    C.record_run_info(out / "run_info.json", experiment=experiment, **{})
    # append protocol info into run_info.json
    p = out / "run_info.json"
    data = json.load(open(p))
    data.update(info)
    with open(p, "w") as f:
        json.dump(data, f, indent=2, default=str)
