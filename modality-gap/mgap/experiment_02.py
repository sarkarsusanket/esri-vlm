"""E2: How Does the Gap Emerge During Training?

Orchestrates 7 training runs of the CLIP-style projection heads (6 fixed-temperature
symmetric-softmax runs with tau in [0.01, 0.03, 0.05, 0.07, 0.10, 0.20] + 1 learnable
SigLIP-style run mirroring the production loss), saves checkpoints at 0/1/5/10/25/50/75/100%
progress, then evaluates every checkpoint on:
  * a fixed 4k-pair block_07 validation subset (gap metrics + I2T/T2I Recall@K),
  * zero-shot classification on WHU-RS19 and RSICB128 (backbone features cached once).

Outputs: experiment_02/{checkpoints, metrics_by_checkpoint.csv, temperature_comparison.csv,
plots/, report.md, run_info.json}
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402


# ---------------------------------------------------------------- benchmark features
def build_bench_cache() -> None:
    """Cache DINOv2 CLS states for benchmark images and Qwen EOS states for class names."""
    import torch.nn.functional as Fn
    from PIL import Image
    from torchvision import transforms
    from model import DINOV2_REPO  # noqa: F401

    cache = C.COMMON / "bench"
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / "meta.json").exists():
        return

    dev = torch.device("cuda:0")
    tf = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=C.IMAGENET_MEAN, std=C.IMAGENET_STD),
    ])

    dino = torch.hub.load(C.DINOV2_REPO, "dinov2_vits14", trust_repo=True).eval().to(dev)
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
    qwen = AutoModel.from_pretrained("Qwen/Qwen3-Embedding-0.6B",
                                    torch_dtype=torch.bfloat16).eval().to(dev)

    for bench in C.BENCHES:
        root = Path(C.BENCH_ROOT) / bench
        classes = sorted(d.name for d in root.iterdir() if d.is_dir())
        img_paths = []
        labels = []
        for ci, cls in enumerate(classes):
            for p in sorted((root / cls).iterdir()):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}:
                    img_paths.append(p)
                    labels.append(ci)
        print(f"[bench] {bench}: {len(img_paths)} images, {len(classes)} classes")

        all_feats = []
        BS = 256
        with torch.inference_mode():
            for s in range(0, len(img_paths), BS):
                batch = []
                for p in img_paths[s:s + BS]:
                    try:
                        im = Image.open(p).convert("RGB")
                    except Exception:
                        im = Image.new("RGB", (224, 224))
                    batch.append(tf(im))
                x = torch.stack(batch).to(dev)
                feats = dino.forward_features(x)["x_norm_clstoken"].float().cpu().numpy()
                all_feats.append(feats)
        img_feats = np.concatenate(all_feats)
        img_feats = img_feats / np.linalg.norm(img_feats, axis=-1, keepdims=True)
        np.save(cache / f"{bench}_img.npy", img_feats.astype(np.float32))
        np.save(cache / f"{bench}_labels.npy", np.array(labels, dtype=np.int64))

        prompts = [c.replace("_", " ") for c in classes]
        enc = tok(prompts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.inference_mode():
            h = qwen(input_ids=enc["input_ids"].to(dev),
                     attention_mask=enc["attention_mask"].to(dev)).last_hidden_state
        eos = h[:, -1].float().cpu().numpy()
        eos = eos / np.linalg.norm(eos, axis=-1, keepdims=True)
        np.save(cache / f"{bench}_txt.npy", eos.astype(np.float32))
        (cache / f"{bench}_classes.json").write_text(json.dumps(classes))

    meta = {"dino": "dinov2_vits14", "qwen": "Qwen/Qwen3-Embedding-0.6B",
            "img_transform": "Resize(224,BICUBIC)+CenterCrop(224)+IMAGENET norm",
            "text_pool": "last non-pad token (left padding), context 256",
            "benches": {b: {"classes": len(json.load(open(cache / f"{b}_classes.json"))),
                            "images": int(np.load(cache / f"{b}_img.npy", mmap_mode="r").shape[0])}
                        for b in C.BENCHES}}
    (cache / "meta.json").write_text(json.dumps(meta, indent=2))
    print("[bench] cached:", cache)


# ---------------------------------------------------------------- checkpoint evaluation
def load_heads_for_eval(ckpt_path: Path) -> dict:
    """Load a training checkpoint (or the pretrained ckpt) into fresh projection modules."""
    from model import build_projection

    if "p0" in ckpt_path.name or "p1" in ckpt_path.name:
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        img_proj = build_projection(384, C.EMBED_DIM, projection_type="mlp", dropout=0.0,
                                    num_layers=1, num_heads=8, ff_dim=1024)
        txt_proj = build_projection(1024, C.EMBED_DIM, projection_type="mlp", dropout=0.0,
                                    num_layers=1, num_heads=8, ff_dim=1024)
        img_proj.load_state_dict(st["image_proj"])
        txt_proj.load_state_dict(st["text_proj"])
        scale = float(st["logit_scale"])
        bias = float(st["logit_bias"]) if st.get("logit_bias") is not None else None
        meta = {"run": st["run"], "loss_family": st["loss_family"], "tau": st.get("tau"),
                "step": st["step"], "logit_scale": scale, "logit_bias": bias}
    else:
        h = C.load_head_state(str(ckpt_path))
        img_proj, txt_proj = h["image_proj"], h["text_proj"]
        scale, bias = h["logit_scale"], h["logit_bias"]
        meta = {"run": "pretrained", "loss_family": "siglip", "tau": None,
                "step": h.get("global_step"), "logit_scale": scale, "logit_bias": bias}
    dev = torch.device("cuda:0")
    img_proj = img_proj.to(dev).eval()
    txt_proj = txt_proj.to(dev).eval()
    return {"image_proj": img_proj, "text_proj": txt_proj, "meta": meta}


@torch.no_grad()
def eval_subset(heads: dict) -> dict:
    """Gap + retrieval on the fixed 4k validation subset C."""
    dev = torch.device("cuda:0")
    subs = dict(np.load(C.COMMON / "subsets.npz"))
    img_f = np.load(f"{C.SFT_FEAT}/image.npy", mmap_mode="r")
    txt_f = np.load(f"{C.SFT_FEAT}/text.npy", mmap_mode="r")
    idx = subs["C"]
    img = torch.from_numpy(np.asarray(img_f[idx], dtype=np.float32)).to(dev)
    txt = torch.from_numpy(np.asarray(txt_f[idx], dtype=np.float32)).to(dev)
    z_img, z_txt = C.apply_heads(img, txt, heads["image_proj"], heads["text_proj"])
    z_img, z_txt = z_img.cpu().numpy(), z_txt.cpu().numpy()

    m = C.gap_metrics(z_img, z_txt)
    m.update(C.retrieval_metrics(z_txt @ z_img.T))  # (n_txt, n_img)
    m.update(C.positive_negative_sim(z_img, z_txt, n_neg_per_pos=10))
    return m


@torch.no_grad()
def eval_benchmarks(heads: dict) -> dict:
    """Zero-shot classification on WHU-RS19 + RSICB128 (multi-label retrieval style)."""
    dev = torch.device("cuda:0")
    cache = C.COMMON / "bench"
    out = {}
    for bench in C.BENCHES:
        img = np.load(cache / f"{bench}_img.npy")
        labels = np.load(cache / f"{bench}_labels.npy")
        txt_cls = np.load(cache / f"{bench}_txt.npy")
        imgt = torch.from_numpy(img).to(dev)
        txtt = torch.from_numpy(txt_cls).to(dev)
        z_img = C.project_one(imgt, heads["image_proj"]).cpu().numpy()
        z_txt = C.project_one(txtt, heads["text_proj"]).cpu().numpy()
        sim = z_txt @ z_img.T  # (C, N)

        C_, N = sim.shape
        ranks_t2i = np.argsort(-sim, axis=1)          # per class: ranked images
        for k in (1, 5, 10):
            kk = min(k, N)
            hit = np.any(labels[ranks_t2i[:, :kk]] == np.arange(C_)[:, None], axis=1)
            out[f"{bench}_T2I_R@{k}"] = float(hit.mean())
        # image->text: per image, ranked classes (any class that is its own = hit)
        ranks_i2t = np.argsort(-sim, axis=0)          # (C, N)
        for k in (1, 5, 10):
            kk = min(k, C_)
            hit = np.any(labels[None, :] == ranks_i2t[:kk, :], axis=0)
            out[f"{bench}_I2T_R@{k}"] = float(hit.mean())
        out[f"{bench}_Acc@1"] = float((np.argmax(sim, axis=0) == labels).mean())
    return out


# ---------------------------------------------------------------- run orchestration
def train_all() -> list:
    out_root = C.exp_dir(2) / "checkpoints"
    out_root.mkdir(parents=True, exist_ok=True)
    runs = []
    for tau in C.TAUS:
        runs.append(dict(run_name=f"tau_{tau:.2f}",
                         args=["--run_name", f"tau_{tau:.2f}", "--loss", "infonce",
                               "--tau", f"{tau}",
                               "--steps", str(C.E2_STEPS), "--batch", str(C.E2_BATCH),
                               "--lr", str(C.E2_LR), "--wd", str(C.E2_WD),
                               "--warmup", str(C.E2_WARMUP),
                               "--out_dir", str(out_root)]))
    runs.append(dict(run_name="siglip_learnable",
                     args=["--run_name", "siglip_learnable", "--loss", "siglip",
                           "--steps", str(C.E2_STEPS), "--batch", str(C.E2_BATCH),
                           "--lr", str(C.E2_LR), "--wd", str(C.E2_WD),
                           "--warmup", str(C.E2_WARMUP), "--out_dir", str(out_root)]))
    cmd_base = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "4",
                str(Path(__file__).resolve().parent / "train_run.py")]
    for r in runs:
        d = out_root / r["run_name"]
        if (d / "p100.ckpt").exists():
            print(f"[train] skip {r['run_name']} (already complete)", flush=True)
            continue
        t0 = time.time()
        print(f"[train] START {r['run_name']}", flush=True)
        p = subprocess.run([*cmd_base, *r["args"]], cwd=str(C.ROOT),
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": "0,1,2,3"})
        print(f"[train] DONE  {r['run_name']} rc={p.returncode} ({time.time()-t0:.0f}s)", flush=True)
        if p.returncode != 0:
            raise RuntimeError(f"training run {r['run_name']} failed")
    return runs


def evaluate_all() -> None:
    out = C.exp_dir(2)
    rows = []
    cache = C.exp_dir(2) / "eval_cache"
    cache.mkdir(parents=True, exist_ok=True)

    # include the pretrained checkpoint as the 100%-trained reference point (same heads family)
    runs = sorted(d.name for d in (out / "checkpoints").iterdir() if d.is_dir())
    for run in runs:
        ckpts = sorted((out / "checkpoints" / run).glob("p*.ckpt"))
        for ck in ckpts:
            tag = f"{run}/{ck.stem}"
            cf = cache / (tag.replace("/", "__") + ".npz")
            heads = load_heads_for_eval(ck)
            m = eval_subset(heads)
            b = eval_benchmarks(heads)
            rows.append({"run": run, "ckpt": ck.stem, "step": m.get("step", ck.stem),
                         "tau": heads["meta"]["tau"], "logit_scale": heads["meta"]["logit_scale"],
                         "logit_bias": heads["meta"]["logit_bias"],
                         **m, **b})
            np.savez_compressed(cf, **{k: np.asarray(v) for k, v in m.items()
                                       if isinstance(v, (int, float)) and not isinstance(v, bool)})
            print(f"[eval] {tag}: gap={m['centroid_distance']:.4f} "
                  f"I2T_R@1={m['I2T_R@1']:.4f} T2I_R@1={m['T2I_R@1']:.4f} "
                  f"WHU_Acc1={b['WHU-RS19_Acc@1']:.4f}", flush=True)
            del heads
            torch.cuda.empty_cache()

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics_by_checkpoint.csv", index=False)

    # temperature comparison: final (100%) metrics per run
    final = df[df["ckpt"] == "p100"][["run", "tau", "centroid_distance", "angular_separation_deg",
                                      "paired_sim", "I2T_R@1", "I2T_R@5", "I2T_R@10",
                                      "T2I_R@1", "T2I_R@5", "T2I_R@10",
                                      "WHU-RS19_Acc@1", "RSICB128_Acc@1"]].copy()
    final.to_csv(out / "temperature_comparison.csv", index=False)
    print("[eval] wrote metrics_by_checkpoint.csv + temperature_comparison.csv")


def plots(df) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = C.exp_dir(2) / "plots"
    out.mkdir(parents=True, exist_ok=True)
    prog = {"p000": 0, "p001": 1, "p005": 5, "p010": 10, "p025": 25, "p050": 50, "p075": 75, "p100": 100}
    df = df.copy()
    df["progress"] = df["ckpt"].map(prog)
    runs = sorted(df["run"].unique())
    cmap = plt.get_cmap("tab10")

    def subplot(ax, col, title, ylabel):
        for i, run in enumerate(runs):
            d = df[df["run"] == run].sort_values("progress")
            ax.plot(d["progress"], d[col], marker="o", ms=4, color=cmap(i % 10),
                    label=run.replace("_learnable", ""))
        ax.set_xlabel("training progress (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        C.style_ax(ax)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    subplot(axes[0, 0], "centroid_distance", "E2.1  Modality gap vs training progress", "centroid distance")
    subplot(axes[0, 1], "paired_sim", "E2.2  Paired similarity vs progress", "paired sim")
    subplot(axes[0, 2], "I2T_R@1", "E2.3  Image→text R@1 vs progress", "R@1")
    subplot(axes[1, 0], "T2I_R@1", "Text→image R@1 vs progress", "R@1")
    subplot(axes[1, 1], "angular_separation_deg", "Angular separation vs progress", "deg")
    subplot(axes[1, 2], "WHU-RS19_Acc@1", "WHU-RS19 zero-shot Acc@1 vs progress", "Acc@1")
    C.savefig(fig, out / "e2_01_dynamics.png")

    fin = df[df["ckpt"] == "p100"]
    taus = fin[fin["run"].str.startswith("tau")].sort_values("tau")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(taus["tau"], taus["centroid_distance"], marker="o", color="#dc2626")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("tau (log scale)"); axes[0].set_ylabel("centroid distance")
    axes[0].set_title("E2.4  Temperature vs final modality gap"); C.style_ax(axes[0])
    axes[1].plot(taus["tau"], taus["I2T_R@1"], marker="o", color="#2563eb")
    axes[1].plot(taus["tau"], taus["T2I_R@1"], marker="s", color="#059669")
    axes[1].set_xscale("log"); axes[1].set_xlabel("tau (log scale)"); axes[1].set_ylabel("Recall@1")
    axes[1].set_title("E2.5  Temperature vs retrieval"); axes[1].legend(); C.style_ax(axes[1])
    ax = axes[2]
    for i, run in enumerate(runs):
        d = df[df["run"] == run]
        ax.scatter(d["centroid_distance"], d["I2T_R@1"], s=18, color=cmap(i % 10),
                   label=run.replace("_learnable", ""))
    ax.set_xlabel("centroid distance"); ax.set_ylabel("I2T R@1")
    ax.set_title("E2.6  Gap vs retrieval (all checkpoints & runs)"); ax.legend(fontsize=8)
    C.style_ax(ax)
    C.savefig(fig, out / "e2_02_temperature.png")


def report(df) -> None:
    out = C.exp_dir(2)
    fin = df[df["ckpt"] == "p100"].set_index("run")
    init = df[df["ckpt"] == "p000"].set_index("run")
    tau = C.exp_dir(2) / "temperature_comparison.csv"

    def row(r):
        return (f"| {r} | {fin.loc[r, 'tau'] if pd_notnone(fin.loc[r, 'tau']) else 'learned'} | "
                f"{init.loc[r, 'centroid_distance']:.3f} → **{fin.loc[r, 'centroid_distance']:.3f}** | "
                f"{fin.loc[r, 'angular_separation_deg']:.1f}° | {fin.loc[r, 'paired_sim']:.3f} | "
                f"{fin.loc[r, 'I2T_R@1']:.3f} / {fin.loc[r, 'T2I_R@1']:.3f} | "
                f"{fin.loc[r, 'WHU-RS19_Acc@1']:.3f} / {fin.loc[r, 'RSICB128_Acc@1']:.3f} |")

    def pd_notnone(x):
        try:
            import pandas as pd
            return not pd.isna(x)
        except Exception:
            return x is not None

    body = "\n".join(row(r) for r in sorted(fin.index))
    txt = f"""# Experiment 2 — How Does the Gap Emerge During Training?

**Setup.** Same architecture as the pretrained model (frozen DINOv2-vits14 + frozen Qwen3-Embedding-0.6B
+ 384→256 / 1024→256 residual-MLP heads). Only the heads train. Data: 500k block_07 pairs
(seed 300, disjoint from all analysis subsets). 4× GPUs (DDP),
batch {C.E2_BATCH}/GPU, {C.E2_STEPS:,} steps, AdamW lr={C.E2_LR}, wd={C.E2_WD},
warmup {C.E2_WARMUP}, cosine floor 2% (production optimizer settings). Seed {C.SEED} for
model init + data order on **every** run → identical initialization across temperatures.

Loss families:
* `tau_*` — symmetric softmax InfoNCE with **fixed** temperature tau (logit_scale = log(1/tau), frozen).
* `siglip_learnable` — production-style SigLIP: learnable logit_scale + logit_bias, sigmoid loss.

Checkpoints at 0/1/5/10/25/50/75/100% progress; evaluated on the fixed 4k-pair validation
subset C (gap + I2T/T2I R@1/5/10) and zero-shot classification on WHU-RS19 / RSICB128.

## Final (100%) results per run

| run | tau | gap (init → final) | angle | paired sim | I2T/T2I R@1 | WHU-RS19 / RSICB128 Acc@1 |
|---|---|---|---|---|---|---|
{body}

## Findings
See `metrics_by_checkpoint.csv` (all checkpoints), `temperature_comparison.csv`, and the
plots for the full curves. Key questions answered in `../findings.md`.

## Figures
* `plots/e2_01_dynamics.png` — gap, paired sim, retrieval, angle, classification vs progress (per run).
* `plots/e2_02_temperature.png` — temperature ablation + gap-vs-retrieval scatter.
"""
    (out / "report.md").write_text(txt)


def main() -> None:
    C.COMMON.mkdir(parents=True, exist_ok=True)
    build_bench_cache()
    train_all()
    evaluate_all()
    import pandas as pd
    df = pd.read_csv(C.exp_dir(2) / "metrics_by_checkpoint.csv")
    plots(df)
    report(df)
    C.record_run_info(C.exp_dir(2) / "run_info.json", experiment=2)
    print("[E2] complete")


if __name__ == "__main__":
    main()
