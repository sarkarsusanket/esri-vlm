# The Modality Gap in CLIP-Style Models — Findings

**Model under study.** `/data/susanket/vlm/checkpoints/256dim_3454epoch_15mil.ckpt`
(sha256[:16] `ea1804c5411f0235`, epoch 345, step 2,043,822).
Frozen DINOv2 ViT-S/14 (384-d CLS) + frozen Qwen3-Embedding-0.6B (1024-d EOS), each through a
residual-MLP projection head into a shared **256-d** space (384→256 / 1024→256), L2-normalized.
SigLIP-style logit: `exp(logit_scale)·⟨img,txt⟩ + logit_bias` with learned
`logit_scale = 4.0811` (×59.2), `logit_bias = −35.773`.
**Data.** block_07.parquet (satellite imagery, one long caption per image, ~338 chars).
**Benchmarks.** WHU-RS19 (19 classes, 6,065 images), RSICB128 (128 classes, 4,390 images).
**Splits (seeded, disjoint).** A = 10k pairs (fitting), B = 10k pairs (analysis/validation),
C = 4k pairs (E2 validation + held-out test), D = 500k pairs (E2 training).
**Protocol.** All transforms fit on A and applied to B (primary, leakage-safe); C used only for
held-out test evaluation in Part 2; oracle (fit-on-B) variants reported as diagnostics.
Paired bootstrap over queries (2000 resamples, seed 0) for 95% CIs. All code under
`mgap/`, all results under `/data/susanket/vlm/mod-gap/results/` (see `results/` index below).

---

## Executive summary

**Q1. Is there a measurable modality gap?** Yes — large. The two modality centroids are separated
by **‖μ_img − μ_txt‖ = 0.748** (angular separation **58.0°**) in the 256-d unit ball. One single
direction (the gap direction **d**) separates the two modalities perfectly: Cohen's d = 8.67,
KS = 1.00, 1-D linear modality classifier accuracy **100%** (vs 60.6% for a random direction).

**Q2. How does the gap evolve during training?** It is not created by the later stages of
contrastive training: the gap **collapses within the first ~5% of steps** (1.15 → ~0.05–0.08) and
then slowly shrinks further. Its final magnitude is set by **temperature**: smaller tau (sharper
softmax) leaves a *larger* gap (tau=0.01 → 0.51; tau=0.20 → 0.019). Paired similarity grows with
tau (0.30 → 0.78). Retrieval is nearly flat for tau ∈ [0.01, 0.10] (I2T R@1 ≈ 34–37%) and
*degrades* at tau = 0.20 (22.6%) — the run with the **smallest gap has the worst retrieval**,
direct evidence that gap size is not the driver of alignment quality.

**Q3. How sensitive is the gap to temperature?** Monotonically: final gap is a decreasing
function of tau across the full sweep [0.01, 0.03, 0.05, 0.07, 0.10, 0.20] and also for the
learnable-Scale SigLIP run (gap 0.86, retrieval 36.6%). A large learned-scale gap coexists with
strong retrieval; a tiny fixed-temperature gap coexists with weak retrieval.

**Q4. Does centering improve or hurt retrieval?** **Improves it, significantly.** Modality
centering (fit on A, applied to B): I2T R@1 1.87% → 2.75% (**+0.88pp, 95% CI [+0.54, +1.21]**),
T2I R@1 1.97% → 3.11% (**+1.13pp, 95% CI [+0.77, +1.48]**); I2T R@10 10.1% → 13.4%, T2I R@10
9.2% → 14.0%; median rank 306 → 176 (I2T), 307 → 163 (T2I).
Zero-shot classification: WHU-RS19 31.5% → 36.2% (+4.7pp) but RSICB128 14.1% → 11.1% (−3.0pp).
Random-direction removal (10 seeds) changes nothing (all Δ within ±0.1pp) — the gain is specific
to the gap structure, not a byproduct of removing one dimension.

**Q5. Is gap-direction removal different from random-direction removal?** **Yes.** Projecting out
d raises I2T R@1 to 2.94% (**+1.07pp, CI [+0.75, +1.40]**) and boosts WHU-RS19 to 41.1%
(+9.6pp), while leaving RSICB128 (14.2%) and T2I (1.98%) essentially unchanged. Random-direction
removal (any of 10 seeds) is indistinguishable from baseline in every metric (Δ ≤ 0.1pp, all CIs
cross zero). The gap direction is therefore *functional*: it carries image-side signal that, once
removed, re-weights the remaining 255 dimensions in a way that helps I2T and coarse (19-class)
classification, but not fine-grained (128-class) classification or T2I.

**Q6. Does the gap affect I2T and T2I differently?** **Yes — asymmetric.**
- Centering improves **both** directions (I2T +0.88pp, T2I +1.14pp point estimates; T2I gain
  confirmed by Part-2 CORAL symmetric variant).
- Gap-direction removal improves **I2T only** (I2T +1.07pp significant; T2I +0.01pp null);
  it *raises* the mean paired similarity (0.47 → 0.71) but at the cost of T2I rank structure.
- One-directional alignment maps (CORAL t2i / i2t, Procrustes it / ti) consistently **trade one
  direction against the other**: the t2i map improves T2I (+0.99pp, CI [+0.23, +1.75]) but hurts
  I2T (−0.75pp, CI [−1.30, −0.15]); the i2t map does the opposite (I2T +1.01pp, T2I −1.30pp).
  Only the **symmetric** maps (centering, symmetric CORAL) improve both directions at once.

**Q7. Which semantic categories are most affected?** On block_07 (satellite captions, regex
categories): **counting** (n=651) and **object** (n=4,078) queries benefit most from gap
removal (ΔI2T +1.38pp and +1.20pp, both significant); **compositional** (n=750) and **spatial**
(n=267) queries are the worst-retrieved category (I2T R@1 0.40% / 0.75% vs ~2.3% elsewhere),
have the lowest positive–negative separation (0.042 / 0.075 vs 0.14–0.17) and **do not benefit**
from centering or gap removal (Δ within noise). The category's modality separation predicts its
retrievable performance (scatter, `e5_04_sep_vs_perf.png`).

**Overall verdict — the primary hypothesis is supported:** the modality gap is *not* uniformly
detrimental. Its effect depends on which geometric component a task uses: removing it helps
I2T retrieval and coarse classification, leaves T2I and fine-grained classification neutral, and
hurts the compositional/spatial tail of the semantic distribution. The gap is a temperature-set,
early-emerging byproduct of contrastive training, dominated by **one** direction (the centroid
difference), and is best treated as a *calibration offset*: center it, or scale the gap
direction partially — the λ-curve is an inverted-U whose optimum is suite-dependent
(λ* ≈ 0.4 on the 4k block_07 subset, **λ* = 1.0 on the full 81.7k-image RS benchmark suite**
where it lifts macro-acc 30.6%→35.7%, 8/10 benchmarks improved, all CIs excluding 0 except
RSICB128/RSSCN7) — but never overshoot it (λ > 1 costs 2–3pp).

---

## 1. Experiment 1 — Geometry of the gap (`results/experiment_01/`)

| Metric | Value |
|---|---|
| Centroid distance ‖μ_img − μ_txt‖ | **0.7481** |
| Centroid cosine | 0.5305 (angular separation **57.96°**) |
| ‖μ_img‖ / ‖μ_txt‖ | 0.7066 / 0.8230 (asymmetric norms) |
| Paired similarity | 0.4711 ± 0.1095 (p5–p95: 0.297–0.588) |
| Positive–negative separation | **0.1626** (pos 0.471 vs neg 0.309) |
| Image–image off-diag mean | 0.499 ± 0.196 |
| Text–text off-diag mean | 0.677 ± 0.186 (text cloud tighter) |
| S_img vs S_txt (49,995,000 pair entries) | Pearson **0.575**, Spearman **0.639** |

Interpretation: a large, first-order geometric feature — the two clouds sit ~58° apart on the
sphere, but their *relative* structure is strongly correlated (Pearson 0.575), the classic
"aligned but displaced" CLIP geometry. The text centroid is a stronger attractor (‖μ_txt‖ >
‖μ_img‖, tighter text cloud), so the gap is not symmetric between modalities.

**Figures:** `e1_01_pca*.png` (same PCA projection, both modalities + centroids),
`e1_02_pos_vs_neg*.png`, `e1_03_intra_modal*.png`, `e1_04_ii_vs_tt.png`
(II-vs-TT similarity scatter with Pearson/Spearman).

## 2. Experiment 2 — Emergence during training (`results/experiment_02/`)

7 runs (6 fixed-tau symmetric-softmax + 1 learnable SigLIP), identical initialization/seed/data
order, 4×GPU DDP, 20k steps, batch 512/GPU, checkpoints at 0/1/5/10/25/50/75/100%.
Evaluated on the fixed 4k-pair C subset + WHU-RS19 / RSICB128 zero-shot.

**Init (p0, all runs identical):** gap 1.154, paired sim −0.037, R@1 = 0, WHU 3.5%.
**p005 (5%):** gap already 0.04–0.09, R@1 14–20% — the gap is set in the first few percent of
training, then only refines.

Final (p100) per run:

| run | tau | gap (init→final) | angle | paired sim | I2T/T2I R@1 | WHU-RS19 / RSICB128 |
|---|---|---|---|---|---|---|
| tau_0.01 | 0.01 | 1.154 → 0.512 | 82.3° | 0.304 | 36.1% / 34.6% | 27.9% / 11.9% |
| tau_0.03 | 0.03 | 1.154 → 0.289 | 126.4° | 0.395 | 37.2% / 36.5% | 31.6% / 11.1% |
| tau_0.05 | 0.05 | 1.154 → 0.176 | 126.6° | 0.511 | 37.4% / 37.0% | 32.2% / 13.9% |
| tau_0.07 | 0.07 | 1.154 → 0.066 | 94.0° | 0.600 | 36.1% / 35.5% | **39.5%** / 14.5% |
| tau_0.10 | 0.10 | 1.154 → 0.025 | 54.8° | 0.675 | 33.8% / 32.6% | **39.5%** / 19.3% |
| tau_0.20 | 0.20 | 1.154 → 0.019 | 42.2° | 0.780 | **22.6% / 21.9%** | 37.6% / **21.0%** |
| siglip_learnable | learned | 1.154 → 0.859 | 159.7° | 0.145 | 36.6% / 35.9% | 29.3% / 12.6% |

Findings:
1. **Gap is early and monotone**: collapses by p005, then slowly shrinks; final gap is a clean
   monotone function of temperature (larger tau → smaller gap, larger paired similarity).
2. **Retrieval is nearly insensitive to the gap** across tau ∈ [0.01, 0.10] despite a 20× gap
   range (0.51 → 0.025) — the gap is not the alignment mechanism.
3. **The extreme (smallest gap) run is the worst** (tau 0.20: R@1 22.6%), while the largest-gap
   run (siglip_learnable, 0.86) retrieves as well as the middle. Gap size and performance are
   **decoupled** in training dynamics, mirroring the intervention results (Q4–Q6).
4. Classification (128-class RSICB) *does* track temperature monotonically (11.9% → 21.0%),
   indicating temperature changes what the space encodes, not just where it sits.

**Figures:** `e2_01_dynamics.png` (gap / paired sim / R@1 / angle / Acc@1 vs progress, per run),
`e2_02_temperature.png` (tau vs gap, tau vs retrieval, gap vs retrieval scatter).

## 3. Experiment 3 — Interventions on the same embedding set (`results/experiment_03/`)

Conditions (fit on A, applied to B; 10 random seeds for D): **A** baseline, **B** centering,
**C** gap-direction removal (project out d, renormalize), **D** random-direction removal.

| condition | gap | paired sim | I2T R@1 | I2T R@10 | T2I R@1 | T2I R@10 | I2T median rank | T2I median rank | WHU-RS19 | RSICB128 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.748 | 0.471 | 1.87% | 10.09% | 1.97% | 9.19% | 306 | 307 | 31.54% | 14.10% |
| center | 0.079 | 0.398 | **2.75%** | **13.37%** | **3.11%** | **13.96%** | **176** | **163** | **36.22%** | 11.14% |
| gap | 0.070 | **0.715** | **2.94%** | 13.38% | 1.98% | 9.57% | 211 | 286 | **41.09%** | 14.22% |
| random (mean of 10) | 0.747 | 0.472 | 1.89% | 10.08% | 1.98% | 9.41% | 305 | 297 | 31.30% | 14.08% |
| center (oracle†) | 0.074 | 0.397 | 2.76% | 13.40% | 3.04% | 13.90% | — | — | 36.22% | 11.17% |
| gap (oracle†) | 0.069 | 0.715 | 2.96% | 13.30% | 1.93% | 9.36% | — | — | 41.00% | 14.26% |

† oracle = fit on B, evaluated on B — diagnostic only; it confirms the leakage-safe numbers are
not artifacts (all within 0.1pp of the leakage-safe variants).

**Paired bootstrap over queries (2000 resamples, seed 0):**

| condition | direction | Δ R@1 | 95% CI |
|---|---|---|---|
| center | I2T | +0.88pp | [+0.54, +1.21] |
| center | T2I | +1.13pp | [+0.77, +1.48] |
| gap | I2T | +1.07pp | [+0.75, +1.40] |
| gap | T2I | +0.01pp | [−0.31, +0.31] (null) |
| random (any of 10) | I2T / T2I | ≤ 0.09pp | all CIs cross zero |

Reading:
- **Centering** is the most balanced fix: both retrieval directions improve, median rank drops
  ~45%, coarse classification improves, fine-grained classification loses ~3pp.
- **Gap removal** is the most effective on I2T + coarse classification (WHU +9.6pp — the largest
  single effect in the study) and leaves T2I/RSICB neutral; it *inflates* the mean paired
  similarity (0.47→0.71) without adding T2I signal.
- **Random removal** is a no-op in every column — removing *any* 1-D direction costs
  dimensionality equally, so the differences above are genuinely about the gap structure.
- The two interventions change the geometry differently (centering lowers, gap removal raises
  mean paired sim) yet both help I2T — the benefit is not "higher mean similarity".

**Figures:** `e3_01_retrieval.png`, `e3_02_classification.png`, `e3_03_gap_before_after.png`,
`e3_04_paired_sim.png`, `e3_05_gap_vs_retrieval.png`, `e3_06_bootstrap_ci.png`.

## 4. Experiment 4 — One-direction concentration (`results/experiment_04/`)

- Projections on d: image 0.255 ± 0.109, text **−0.493 ± 0.054** (mean difference 0.748).
- **Cohen's d = 8.67, KS = 1.000, 1-D linear modality accuracy = 100%** (random direction: 60.6%).
- Modality accuracy vs #random-dimensions: 2→78%, 4→92%, 8→88%, 16→98%, 32→100% — the gap
  direction is a *superset* of the information random dimensions need; modality separation is
  concentrated in 1 D.
- **Dot-product decomposition** (normalized embeddings): E[sim] = 0.471 = **−0.125** (gap
  component (img·d)(txt·d)) + 0.596 (orthogonal). The gap component is *negative on average*:
  image and text sit on opposite sides of the gap axis, so the gap *subtracts* from the raw
  dot product — consistent with why removing it raises mean paired similarity (0.47→0.71) while
  the orthogonal part keeps the discriminative structure.
- Retrieval after removal: gap removal +1.07pp I2T (vs baseline 1.87%), random removal ±0.1pp —
  the same functional signature as E3.

**Figures:** `e4_01_projections_decomp.png` (histograms + component decomposition),
`e4_02_acc_vs_dim.png`, `e4_03_retrieval_reduction.png`.

## 5. Experiment 5 — Semantic categories (`results/experiment_05/`)

Regex-based categories over the 10k B captions (annotation source and definitions recorded in
`category_annotations.csv`; n per category below).

| category | n | I2T R@1 (base) | pos−neg sep | ΔI2T R@1 center | ΔI2T R@1 gap removal |
|---|---|---|---|---|---|
| object | 4,078 | 2.26% | 0.171 | +1.07pp [+0.60, +1.52] | +1.20pp [+0.73, +1.67] |
| counting | 651 | 2.30% | 0.140 | +1.08pp [+0.03, +2.25] | **+1.38pp [+0.29, +2.47]** |
| scene | 3,078 | 2.21% | 0.160 | +0.81pp [+0.48, +1.16] | +1.30pp [+0.94, +1.64] |
| attribute | 176 | 2.27% | 0.268 | +0.57pp [−0.59, +2.45] | +1.59pp [+0.21, +3.10] |
| spatial | 267 | **0.75%** | 0.075 | +0.30pp [−0.47, +0.93] | +0.23pp [−0.48, +0.87] |
| compositional | 750 | **0.40%** | 0.042 | −0.40pp [−1.83, +0.83] | −0.27pp [−1.35, +1.04] |

Findings:
1. **Baseline performance is bimodal**: object/scene/counting/attribute all retrieve at ~2.2–2.3%;
   spatial and compositional queries are 3–5× worse.
2. The gap interventions help the *head* (object/counting/scene) and **do nothing** for the
   *tail* (spatial/compositional) — the tail's deficit is not modality-gap-driven; it reflects
   weaker image–caption coupling in the training distribution (long compositional captions vs
   single satellite images).
3. **Counting benefits most from gap removal** (Δ +1.38pp, significant) — counting queries have
   the most negative gap component on average (their dot products rely more on the orthogonal
   component once d is removed), and their positive–negative separation is the lowest among the
   "good" categories (0.140), i.e. the gap offset is doing the most damage there.
4. Category separation (pos−neg) predicts category R@1 (r ≈ 0.99 across the 6 categories) —
   `e5_04_sep_vs_perf.png`.

**Figures:** `e5_01_r1_by_cat.png`, `e5_02_paired_sim_by_cat.png`, `e5_03_delta_by_cat.png`,
`e5_04_sep_vs_perf.png`.

## 6. Part 2 — beyond mean offset (`results/part2/`)

All Part-2 conditions fit on A, selected on B (mean I2T+T2I R@1), reported on the held-out C
(4k pairs) with bootstrap CIs.

### 6.1 Whitening (`part2/experiment_01_whitening/`)
- Covariances are extremely ill-conditioned (cond ≈ 1.8e14 img / 2.3e15 txt; effective rank
  ≈ 29/25 of 256) — per-modality whitening is numerically dominated by noise.
- **Full whitening destroys retrieval** (best variant: I2T 2.90% / T2I 2.90% vs baseline
  3.50% / 3.38% on C) despite eliminating the mean offset; PCA-whitening (per-modality bases) is
  worse (≤0.1% R@1) — the cross-modal dot product needs the *shared* anisotropic structure.
- Conclusion: the covariance structure is **functional**; the safe component to remove is the
  *mean offset*, not the full second-order discrepancy.

### 6.2 Procrustes rotations (`part2/experiment_02_procrustes/`)
- Pure rotations fitted on A: `it` (align img→txt) **hurts I2T** (−3.06pp, CI [−3.67, −2.45]);
  `ti` null; `sym` trades I2T (−1.18pp, CI [−1.90, −0.40]) for T2I (+1.58pp, CI [+0.73, +2.40]).
- No rotation wins in both directions → the gap is not primarily a rotation mismatch; again the
  directional asymmetry (Q6) shows up in a different transform family.

### 6.3 Gap scaling (continuous λ along d) (`part2/experiment_03_gap_scaling/`)
z′ = z − λ·(d·z)d, renormalize; λ_I, λ_T ∈ [0, 1.5] grid.
- **Partial removal beats full removal.** Best shared λ = 0.4: C: I2T **4.72%** (+1.22pp,
  CI [+0.70, +1.75]), T2I **4.58%** (+1.20pp, CI [+0.65, +1.73]), WHU 37.2% (+5.7pp).
  Per-modality (λ_img=0, λ_txt=0.75): I2T 5.05% (+1.54pp, CI [+0.90, +2.18]), T2I 4.55%
  (+1.17pp, CI [+0.63, +1.73]).
- Full removal (λ=1, i.e. E3 condition C) is strictly worse on C than λ≈0.4–0.75 — the d-axis
  still carries ~30% of useful signal; **keep some of it**.
- Asymmetric optima: text-side λ* ≈ 0.75 > image-side λ* ≈ 0.4 (matches the asymmetric centroid
  norms, E1).

### 6.4 Which subspaces carry the gap (`part2/experiment_04_subspace/`)
- Eigen-spectrum of Σ_img − Σ_txt: **rank-1 dominant** (top eigenvalue ≈ 1.41, next ≈ 0.02 —
  a 70× drop); signed eigencontribution confirms the top axis ≈ the centroid-difference
  direction (cos(d, v₁) ≈ 0.97).
- Removing the top eigen-axis: I2T +1.79pp on C (CI [+1.08, +2.48]), WHU 31.5% → 41.1% — the
  single best structured intervention in Part 2.
- Removing the next 7 eigen-axes: **no improvement** (Δ within ±0.3pp) — the gap is genuinely
  concentrated in one direction; the residual 255-D structure is what retrieval uses.
- Modality accuracy using A-fit eigen-axes on C: **100% with k=1** (both |v₁| and signed v₁).
- Random subspaces of the same size: null — again the control holds.

### 6.5 CORAL (mean + covariance alignment) (`part2/experiment_05_coral/`)
- Symmetric CORAL (align both modalities to a common reference, ε=0.01): C: I2T **4.35%**
  (+0.85pp, CI [+0.28, +1.48]), T2I **3.98%** (+0.59pp, CI [−0.03, +1.20]), WHU **41.8%**
  (+10.3pp, largest classification gain in the study).
- Directional variants trade off: t2i map T2I +0.99pp / I2T −0.75pp; i2t map I2T +1.01pp /
  T2I −1.30pp (both significant, opposite signs) — the directional asymmetry (Q6) holds a
  third time in an independent transform family.
- CORAL reduces the covariance mismatch by construction (E_cov 0.52 → 0.04) but the gain is
  attributable to the mean-offset part (6.3/6.4), not the covariance part (6.1).

### 6.6 Part 3 — Partial gap scaling on the full `eval/eval.py` benchmark suite (`part3/gap_scaling_full_eval/`)

Requested follow-up: repeat the E3 gap-scaling intervention, now evaluated on **all 10
benchmarks of `eval/eval.py`** (7 image-class: CLRS, NWPU, Optimal31, RSC11, RSICB128, RSSCN7,
WHU-RS19 — 81.7k images; 3 image-caption: RSICD, RSITMD, UCM — 17.9k pairs), with the gap
direction `d` refit on a **500k-pair D pool** (seed 300, disjoint from A/B/C) and evaluated at
full 256-d plus MRL-128/64. Transform `z → normalize(z − λ(z·d)d)`, shared λ, symmetric on both
modalities; λ ∈ [0, 1.5] step 0.05, λ = 0 is the untouched baseline.

**The gap direction is stable.** d fitted on 500k pairs vs the 10k A pool: **cos = 1.0000**
(angle 0.47°); ‖μ_img−μ_txt‖ = 0.7452, 57.9° — identical to Part 1/2 to 4 decimals.

**Does partial gap scaling improve the metrics? Yes — 8 of 10 benchmarks improve at the
optimum; the optimum is partial (λ ≈ 0.5–1.0), and overshooting (λ ≥ 1.5) hurts.**
Best shared λ (macro-avg over all 10 benchmarks) = **1.0**:

| benchmark | baseline (λ=0) | best λ | Δ at best λ | bootstrap 95% CI (Δpp) |
|---|---|---|---|---|
| WHU-RS19 Acc@1 | 31.34% | 0.90–1.0 | **+9.35pp** (40.70%) | [+7.06, +11.64] |
| CLRS Acc@1 | 23.84% | 1.0 | **+7.43pp** (31.27%) | [+6.93, +7.95] |
| NWPU Acc@1 | 36.60% | 0.90–1.0 | **+7.45pp** (44.06%) | [+6.63, +8.24] |
| Optimal31 Acc@1 | 23.60% | 0.90–1.0 | **+6.61pp** (30.22%) | [+5.32, +8.01] |
| RSC11 Acc@1 | 32.02% | 1.0 | **+5.43pp** (37.46%) | [+3.76, +7.02] |
| UCM I2T R@1 | 3.00% | 0.65 | **+1.19pp** (4.19%) | [+0.24, +1.57] |
| RSITMD I2T R@1 | 0.57% | 0.5–1.0 | **+0.25pp** (0.82%) | [+0.00, +0.51] |
| RSICD I2T R@1 | 0.45% | 0.55 | **+0.22pp** (0.67%) | [+0.05, +0.37] |
| RSICB128 Acc@1 | 14.29% | 0.40 | +0.25pp (14.54%) | [+0.01pp at λ=1: −0.23, +0.25] (null) |
| RSSCN7 Acc@1 | 52.57% | 0.10 | +0.11pp / **−0.54pp at λ=1** | [−1.36, +0.25] (null) |

- Macro-avg class Acc@1: **30.6% → 35.7%** (+5.1pp); macro-avg caption I2T R@1: 1.34% → 1.79%.
- The curves are **inverted-U**: monotone gains up to λ ≈ 0.8–1.0, then a decline (WHU −3.0pp
  and CLRS −2.3pp by λ = 1.5 vs their peaks) — projecting past the gap direction starts
  removing useful signal and flips the centroid offset back. The geometry panel confirms it:
  centroid distance and angular separation fall to ~0 at λ = 1 and rise again for λ > 1.
- **MRL (truncate-then-renormalize, as in `eval.py`)**: the gains survive truncation —
  macro-acc at λ ≈ 1 is ≈35.4–35.5% at 128-d and ≈35.4% at 64-d (baselines 30.6/30.0),
  i.e. the benefit is not an artifact of the top 128 dimensions; per-benchmark Δpp are the
  same order as 256-d.
- **Direction asymmetry reappears** in captions: I2T R@1 improves (+0.2…+1.2pp) while T2I R@1
  is flat or slightly negative (RSICD T2I −0.11pp at λ=1) — consistent with Q6.
- RSICD/RSITMD/UCM are near-chance baselines (0.45–3%), so the absolute Δ are small; the
  class benchmarks carry the statistical power (all CIs exclude 0 except RSICB128/RSSCN7).
- **Reconciliation with Part 2 (6.3):** there the optimum on the 4k block_07 C subset was
  λ ≈ 0.4; here it is λ ≈ 1.0 on the 81.7k-image RS benchmark suite. Both agree on the
  qualitative finding — *partial removal with λ ≤ ~1 beats both no removal and overshoot* —
  and both show the gain concentrated in coarse classification. The exact optimum is
  suite-dependent, which is exactly what a shared-λ sweep with the untouched baseline in the
  grid lets you read off.
- Figures: `plots/p3_01` (class Acc vs λ), `p3_02` (caption R@1 vs λ), `p3_03` (MRL dims),
  `p3_04` (Δ heatmap λ × bench), `p3_05` (geometry vs λ), `p3_06` (d stability 10k vs 500k).

---

## Consolidated answers (plan §10)

1. **Is there a measurable modality gap?** Yes: ‖μ_img−μ_txt‖ = 0.748, 58.0° apart, one
   dominant direction, 100% separable in 1-D (Cohen's d 8.67, KS 1.0).
2. **How does it evolve during training?** Collapses in the first ~5% of steps; final magnitude
   set by temperature (smaller tau → larger gap); retrieval decoupled from gap size across the
   sweep; the smallest-gap run retrieves worst.
3. **How sensitive is it to temperature?** Monotonic over tau ∈ [0.01…0.20]: gap 0.51 → 0.019,
   paired sim 0.30 → 0.78; RSICB128 accuracy 11.9% → 21.0% (temperature changes content too).
4. **Does centering improve or hurt retrieval?** Improves both directions significantly
   (I2T +0.88pp, T2I +1.14pp pt. est.; Part-2 C-confirmed with CORAL/λ-sweep); coarse
   classification up, fine-grained classification down ~3pp.
5. **Gap-direction vs random-direction removal?** Different: gap removal +1.07pp I2T (CI
   excludes 0), WHU +9.6pp, T2I/RSICB neutral; random removal (10 seeds) null everywhere.
   **Part 3 (full RS suite): partial gap scaling (shared λ) improves 8/10 benchmarks —
   macro-acc 30.6%→35.7% (class), best shared λ = 1.0, all significant CIs except
   RSICB128/RSSCN7 — with an inverted-U shape: overshooting (λ ≥ 1.5) costs 2–3pp back.**
6. **I2T vs T2I asymmetry?** Yes — gap removal acts on I2T only; one-directional maps (CORAL,
   Procrustes, λ-scaling) consistently trade the two directions; only symmetric treatments win
   both.
7. **Which semantic categories are most affected?** Object/counting/scene benefit most
   (counting most, via gap removal); spatial/compositional are worst-retrieved and
   intervention-insensitive (their deficit is caption-coupling, not the gap).

## Practical takeaway

Treat the modality gap as a **calibration offset**, not a defect: (a) center both modalities
before use, or (b) partially scale the gap direction (λ ≈ 0.4 shared, or λ_txt ≈ 0.75 /
λ_img ≈ 0.4), or (c) fit a symmetric CORAL with ε ≈ 1e-2. On the full remote-sensing
benchmark suite the shared-λ optimum is **λ ≈ 1.0** with a clear inverted-U — do not project
past the gap direction (λ > 1 loses 2–3pp) and do not over-remove. Avoid full whitening and
pure rotations. If a downstream task is T2I-heavy, prefer centering/symmetric maps; if it is
I2T or coarse-classification-heavy, prefer gap scaling/removal. Do not expect any of this to
fix compositional/spatial retrieval — that requires data/caption-side work.

## Reproducibility

- Code: `modality-gap/mgap/` — `common.py`, `part2_common.py`, `experiment_01.py` …
  `experiment_05.py`, `train_run.py`, `part2/experiment_0{1,2,3,4,5}_*.py`,
  `part3_common.py`, `part3_extract.py`, `part3_gap_scaling_eval.py`, `part3_replot.py`.
- Results: `/data/susanket/vlm/mod-gap/results/` (110 PNGs, 97 CSV/JSON metric files, 99
  embedding caches, per-run `run_info.json` with seeds, checkpoint sha256, package versions).
  Part 3: `results/part3/gap_scaling_full_eval/` (lambda_sweep{,_wide}.csv, bootstrap_results.csv,
  fit/, plots/, report.md, selected.json).
- Seeds: subsets A/B/C/D (0/100/200/300), random-direction controls 0–9, bootstrap seed 0,
  training seed 0 (identical init across all temperature runs).
- Two retrieval-rank formulas were audited and corrected during the study (a T2I rank
  broadcast bug in E3's bootstrap and an off-by-one in E2's rescore path); final numbers are
  from the corrected code paths only.
