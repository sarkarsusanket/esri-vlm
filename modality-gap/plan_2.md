# Modality Gap in CLIP — Part 2: Distribution and Subspace Alignment

## 0. Objective and relationship to Part 1

This document specifies the next set of experiments after Part 1's baseline geometry analysis and initial interventions (mean-centering, complete gap-direction removal, and random-direction controls).

The five experiments are ordered as follows:

1. Modality-wise whitening
2. Orthogonal Procrustes
3. Gap-direction scaling
4. Top-k modality subspace removal
5. CORAL alignment

The common question is whether the residual mismatch between image and text embeddings is explained by:
- covariance anisotropy within each modality;
- a rotation or coordinate-system mismatch;
- the magnitude of the centroid-gap direction;
- a higher-dimensional modality-discriminative subspace; or
- second-order distributional differences.

Do not assume that reducing a distributional distance improves semantic alignment. Every transformation must be evaluated on held-out retrieval and classification tasks.

---

# 1. Shared experimental protocol

## 1.1 Inputs

Reuse the cached, paired embeddings from Part 1:

- `image_embeddings`: shape `[N, D]`
- `text_embeddings`: shape `[N, D]`
- `pair_ids`: stable image-caption pair identifiers
- `category_labels`: optional semantic category labels

Embeddings must come from the same frozen CLIP checkpoint and preprocessing pipeline. Start with L2-normalized embeddings, but retain the original pre-normalization encoder outputs if available. Record which representation is used in every run.

For datasets with multiple captions per image, define the pairing protocol explicitly. Either:
- treat each image-caption pair as an independent paired example, while ensuring all captions from one image remain in the same split; or
- aggregate captions per image using a fixed, documented rule.

Do not allow captions for the same image to leak across fitting and evaluation splits.

## 1.2 Data splits

Create fixed, reproducible splits by image identity:

- **Fit split A:** fit all transformation statistics and alignment parameters.
- **Validation split B:** select hyperparameters, such as shrinkage strength or transformation strength.
- **Test split C:** final reporting only.

Use the same splits for all five experiments. If the dataset is too small for three splits, use grouped cross-validation and report fold-level results.

All means, covariance matrices, eigenspaces, whitening transforms, Procrustes rotations, and CORAL transforms must be estimated on A only. Validation B may select hyperparameters. Test C must not influence fitting or selection.

For paired transformations such as Procrustes, only use genuine matched image-text pairs in A.

## 1.3 Evaluation metrics

Report the following for every condition:

### Cross-modal retrieval
- Image-to-text Recall@1, Recall@5, Recall@10.
- Text-to-image Recall@1, Recall@5, Recall@10.
- Median rank.
- Mean reciprocal rank, if already supported by the evaluation pipeline.

Use the same candidate pools and query sets across conditions.

### Classification
- Zero-shot classification accuracy and per-class accuracy, using the same prompts and class set.
- If a transformation is applied to image embeddings, apply the corresponding compatible transformation to text class prototypes. Do not compare transformed image embeddings against untransformed prototypes unless that is the explicitly defined condition.

### Geometry
- Centroid distance and angular centroid separation.
- Mean paired image-text cosine similarity.
- Positive-versus-negative image-text similarity separation.
- Image-image and text-text similarity structure correlation (Pearson and Spearman).
- Linear modality-classification accuracy, with a held-out classifier evaluation split.

### Statistical reporting
- Report absolute metrics and change from the untransformed baseline.
- Use paired bootstrap confidence intervals over queries for retrieval differences.
- For random-subspace controls, use at least 10 random seeds and report mean, standard deviation, and confidence intervals.
- Keep test query and candidate sets fixed across methods.

## 1.4 Normalization and numerical conventions

Unless an experiment explicitly says otherwise:
1. Apply the learned transformation to an embedding.
2. L2-normalize the transformed embedding.
3. Compute cosine similarities using dot products.

This final normalization is important: whitening and covariance alignment change vector norms. Report pre-normalization diagnostics as well as the final normalized retrieval metrics where useful.

Use float64 when estimating covariance matrices and matrix square roots, then cast transformed embeddings to float32 for evaluation. Add a small numerical regularizer `epsilon * I` and record its value.

## 1.5 Baselines

Include these baselines in every relevant comparison:

- Original CLIP embeddings.
- Part 1 modality-specific mean-centering.
- Part 1 complete centroid-gap-direction removal.
- Random-direction or random-subspace control with matched dimensionality.

Do not silently substitute one baseline for another.

## 1.6 Suggested implementation structure

```text
experiments/
  whitening.py
  procrustes.py
  gap_scaling.py
  subspace_removal.py
  coral.py
evaluation/
  retrieval.py
  classification.py
  geometry.py
visualization/
  part2_plots.py
results/
  part2/
    experiment_01_whitening/
    experiment_02_procrustes/
    experiment_03_gap_scaling/
    experiment_04_subspace_removal/
    experiment_05_coral/
```

Each run should save:
- configuration and random seed;
- fit-split statistics or transformation parameters;
- validation metrics;
- test metrics;
- plots;
- a short `report.md` explaining the result and caveats.

---

# 2. Experiment 1 — Modality-wise whitening

**Priority: First**

## Motivation

Mean-centering corrects the first-order difference between modality distributions. Whitening additionally corrects covariance structure.

The question is:

> Is the remaining modality mismatch caused by anisotropy and covariance differences, beyond the centroid offset?

Whitening can amplify noisy low-variance directions. Therefore, compare full whitening with truncated PCA whitening and shrinkage whitening. Retrieval and classification must be evaluated together.

## 2.1 Mathematical definition

For modality \(m \in \{I,T\}\), estimate on fit split A:

\[
\mu_m = \frac{1}{N_A}\sum_{i \in A} z_i^m
\]

\[
\Sigma_m = \frac{1}{N_A-1}
\sum_{i \in A}(z_i^m-\mu_m)(z_i^m-\mu_m)^\top
\]

Full covariance whitening:

\[
z_i^{m,\mathrm{white}} =
(\Sigma_m+\epsilon I)^{-1/2}(z_i^m-\mu_m)
\]

Then L2-normalize:

\[
\hat z_i^{m,\mathrm{white}} =
\frac{z_i^{m,\mathrm{white}}}
{\|z_i^{m,\mathrm{white}}\|_2}
\]

Use a symmetric eigendecomposition for the inverse square root:

\[
\Sigma_m = Q_m \Lambda_m Q_m^\top
\]

\[
(\Sigma_m+\epsilon I)^{-1/2}
=
Q_m(\Lambda_m+\epsilon I)^{-1/2}Q_m^\top
\]

Do not explicitly invert the covariance matrix.

## 2.2 Conditions to run

### A. Full whitening

- Estimate the full covariance separately for images and text.
- Add diagonal regularization.
- Apply each modality's own whitening transform.
- L2-normalize transformed embeddings.

Run a small epsilon sweep, for example:

\[
\epsilon \in \{10^{-6},10^{-5},10^{-4},10^{-3},10^{-2}\}
\]

Scale epsilon relative to the covariance spectrum if feature scales differ. Record the exact convention.

### B. PCA whitening

Perform eigendecomposition of each modality covariance.

Retain the top:

\[
k \in \{32,64,128\}
\]

components, subject to \(k \leq D\).

For each modality:

1. Center embeddings using its fit-split mean.
2. Project into its own top-k PCA basis.
3. Scale each retained component by inverse square root eigenvalue, with regularization.
4. L2-normalize the resulting k-dimensional embeddings.
5. Evaluate image-text retrieval in the resulting common k-dimensional coordinate space.

Important: independently learned PCA bases for image and text do not have aligned axes. This is intentional for this diagnostic, but it means poor cross-modal performance could reflect incompatible bases rather than whitening alone. Report this limitation explicitly. Do not interpret PCA whitening as a pure covariance correction that preserves a shared coordinate system.

### C. Shrinkage whitening

Use a shrinkage covariance estimate:

\[
\Sigma_m^{\mathrm{shrunk}}
=(1-\alpha)\Sigma_m+\alpha c_m I
\]

where:

\[
c_m = \frac{\operatorname{tr}(\Sigma_m)}{D}
\]

Test:

\[
\alpha \in \{0.01,0.05,0.1,0.2,0.5\}
\]

Estimate covariance and shrinkage independently for each modality. Apply the corresponding inverse square root and L2-normalize.

If a standard shrinkage estimator such as Ledoit-Wolf is available, include it as an additional condition and record the estimated shrinkage coefficient.

## 2.3 Detailed execution steps

1. Load cached image and text embeddings.
2. Load the fixed A/B/C split IDs.
3. Estimate modality-specific means and covariance matrices using A only.
4. Compute covariance eigenvalue spectra for both modalities.
5. Save condition numbers and effective-rank diagnostics.
6. Fit full whitening transforms for each epsilon.
7. Fit PCA whitening transforms for k = 32, 64, 128.
8. Fit shrinkage whitening transforms for each alpha.
9. Transform B and C using the parameters fitted on A.
10. L2-normalize transformed embeddings.
11. Evaluate retrieval on B and select hyperparameters.
12. Freeze the selected configuration.
13. Evaluate once on C.
14. Compare with original, mean-centered, and gap-direction-removal baselines.

## 2.4 Plots

1. **Covariance eigenvalue spectra:** image and text eigenvalues on the same axes, before and after shrinkage.
2. **Condition number / effective rank:** compare modalities and whitening variants.
3. **Retrieval versus whitening configuration:** separate image-to-text and text-to-image Recall@K.
4. **Classification versus whitening configuration:** show the retrieval/classification trade-off.
5. **Centroid distance and paired similarity:** before and after transformation.
6. **Positive and negative similarity distributions:** compare baseline with the best whitening variants.

## 2.5 Interpretation

- If whitening improves retrieval, covariance anisotropy may contribute to the mismatch.
- If full whitening hurts but shrinkage whitening helps, low-variance directions may be noisy or unstable.
- If PCA whitening performs poorly, do not immediately conclude that covariance mismatch is irrelevant: independently learned PCA coordinate systems may be incompatible.
- If retrieval improves while zero-shot classification degrades, whitening may be helping pair-level alignment while damaging class-level geometry.

---

# 3. Experiment 2 — Orthogonal Procrustes

**Priority: Second**

## Motivation

Procrustes tests whether image and text representations have similar internal geometry but differ in their coordinate systems.

An orthogonal rotation preserves within-modality dot products and cosine similarities (before any additional centering or normalization changes), making it a useful diagnostic.

The question is:

> Is the mismatch predominantly a coordinate-system mismatch rather than a distributional mismatch?

## 3.1 Mathematical definition

Let \(X,Y \in \mathbb{R}^{N_A \times D}\) be paired image and text embeddings from fit split A.

Center both using fit-split means:

\[
X_c=X-\mu_X,\qquad Y_c=Y-\mu_Y
\]

Solve:

\[
R^*=\arg\min_{R^\top R=I}\|XR-Y\|_F^2
\]

Compute:

\[
X_c^\top Y_c=U\Sigma V^\top
\]

Then:

\[
R^*=UV^\top
\]

With this convention, the image embeddings are rotated toward text:

\[
X_{\mathrm{aligned}}=X_cR^*
\]

For the reverse direction, solve the corresponding problem mapping text to image.

## 3.2 Conditions to run

### A. Image-to-text alignment

- Fit the image-to-text rotation on paired A.
- Apply the rotation to image embeddings in B and C.
- Compare transformed images against the original text embeddings.

### B. Text-to-image alignment

- Fit the text-to-image rotation on paired A.
- Apply it to text embeddings in B and C.
- Compare original image embeddings against transformed text embeddings.

### C. Symmetric alignment

Construct a common reference space rather than arbitrarily privileging one modality.

One practical implementation:

1. Center paired A embeddings.
2. Compute the Procrustes rotation from image to text.
3. Apply a half-rotation to images and the inverse half-rotation to text, using a valid orthogonal matrix square-root construction.
4. Evaluate both modalities in the resulting common coordinate system.

If a stable real orthogonal half-rotation is not available for the fitted matrix, use a clearly documented alternative: align both modalities to a shared reference constructed from paired training embeddings, and state the exact optimization objective. Do not approximate a symmetric rotation without checking orthogonality.

## 3.3 Detailed execution steps

1. Load paired embeddings and grouped split IDs.
2. Select genuine matched pairs from A.
3. Estimate image and text means on A.
4. Center the paired A matrices.
5. Compute the cross-covariance matrix.
6. Perform SVD.
7. Construct the orthogonal rotation.
8. Verify numerically that \(R^\top R \approx I\).
9. Apply the learned transformation to B and C.
10. Evaluate retrieval in both directions.
11. Evaluate classification with compatible transformed image features and text prototypes.
12. Compare against untransformed and centered baselines.

Do not fit the rotation using B or C. Do not randomly pair images and captions to create the fitting set.

## 3.4 Plots

1. Retrieval performance before and after each Procrustes direction.
2. Paired cosine similarity before and after alignment.
3. Frobenius alignment error on fit A, validation B, and test C.
4. Image-image similarity matrix before versus after rotation.
5. Text-text similarity matrix before versus after rotation.
6. Train-fit error versus held-out error.

## 3.5 Interpretation

- If alignment improves strongly on A but not B/C, the rotation is overfitting pair-specific correspondences.
- If retrieval improves on held-out data, a relatively simple coordinate transformation may explain part of the mismatch.
- If image-to-text helps but text-to-image does not, the mismatch may be asymmetric.
- If Procrustes barely changes within-modality similarities but improves cross-modal retrieval, that is consistent with a coordinate mismatch.

A rotation cannot correct arbitrary differences in covariance eigenvalues. That is why this experiment should be compared with whitening and CORAL.

---

# 4. Experiment 3 — Gap-direction scaling

**Priority: Third; inexpensive and highly informative**

## Motivation

Part 1 tested complete removal of the centroid-gap direction. This experiment tests whether full removal is necessary.

The question is:

> Is there an optimal residual modality separation, or does retrieval improve monotonically as the gap direction is suppressed?

## 4.1 Mathematical definition

Estimate the modality means on A:

\[
d=\frac{\mu_I-\mu_T}{\|\mu_I-\mu_T\|_2}
\]

For either modality embedding \(z\), apply:

\[
z'(\lambda)=
\operatorname{norm}
\left(z-\lambda(z^\top d)d\right)
\]

Sweep:

\[
\lambda \in \{0,0.1,0.2,\ldots,1.5\}
\]

Interpretation:

- \(\lambda=0\): original embedding.
- \(0<\lambda<1\): partial suppression.
- \(\lambda=1\): complete removal of the component along d.
- \(\lambda>1\): reversal of the component beyond the original projection.

Use the same fit-split direction d for all validation and test embeddings.

## 4.2 Conditions

Run two variants:

### A. Shared lambda

Apply the same lambda to both modalities.

### B. Separate lambdas

Apply:

\[
\lambda_I,\lambda_T
\]

Select them on validation B using a small grid, for example:

\[
\lambda_I,\lambda_T \in \{0,0.25,0.5,0.75,1.0,1.25,1.5\}
\]

Use the shared-lambda sweep as the primary, easier-to-interpret experiment. Treat separate lambdas as a secondary diagnostic because they add degrees of freedom.

## 4.3 Detailed execution steps

1. Estimate image and text centroids on A.
2. Compute and normalize the gap direction d.
3. For every lambda, transform image and text embeddings.
4. L2-normalize transformed embeddings.
5. Evaluate retrieval and classification on B.
6. Plot performance against lambda.
7. Select any validation-optimal lambda.
8. Evaluate the selected configuration on C.
9. Compare with complete direction removal and random-direction scaling.

## 4.4 Plots

1. Image-to-text Recall@K versus lambda.
2. Text-to-image Recall@K versus lambda.
3. Zero-shot accuracy versus lambda.
4. Remaining centroid distance versus lambda.
5. Paired similarity versus lambda.
6. Retrieval performance versus remaining centroid distance.

Use confidence intervals across bootstrap query samples.

## 4.5 Controls

- Repeat the same lambda sweep using random unit directions.
- Use at least 10 random directions.
- Keep the lambda grid identical.
- Compare the gap direction against the distribution of random-direction outcomes.

## 4.6 Interpretation

- A peak at an intermediate lambda suggests that complete removal is not optimal.
- Monotonic improvement through lambda = 1 suggests the gap direction may interfere with retrieval.
- Improvement beyond lambda = 1 suggests that reversing the projection can be useful, but investigate whether this is a genuine held-out effect.
- If random directions produce similar gains, the effect may be generic dimensional perturbation rather than gap-specific.

This is one of the highest-priority experiments because it directly extends the earlier complete-removal result with a controlled dose-response curve.

---

# 5. Experiment 4 — Top-k modality subspace removal

## Motivation

The earlier analysis found that one direction separates image and text, while a linear modality classifier can achieve perfect modality prediction after removing only around 16 random-projection dimensions.

This motivates testing whether there are additional modality-specific directions beyond the centroid-gap direction.

The question is:

> Does removing additional modality-specific information improve alignment, or is the centroid direction uniquely responsible for the retrieval gain?

## 5.1 Method A: Covariance-difference subspace

Estimate centered modality covariance matrices on A:

\[
\Sigma_I,\qquad \Sigma_T
\]

Calculate:

\[
D=\Sigma_I-\Sigma_T
\]

Since D is symmetric, use eigendecomposition:

\[
D=U\Lambda U^\top
\]

Rank eigenvectors by absolute eigenvalue magnitude:

\[
|\lambda_1|\geq|\lambda_2|\geq\cdots
\]

Use the top-k eigenvectors as candidate directions of covariance mismatch.

For:

\[
k\in\{1,2,4,8,16\}
\]

let \(U_k\) contain the selected eigenvectors.

Remove the subspace:

\[
z'=z-U_kU_k^\top z
\]

Then L2-normalize.

Important: the largest positive and largest negative eigenvalues represent different covariance-change directions. Report signed eigenvalues and consider an additional analysis that separately removes the largest positive and most negative directions. The absolute-value ranking is the primary combined mismatch subspace.

## 5.2 Method B: Linear modality-classifier subspace

Train a linear classifier to distinguish image from text embeddings using A.

Requirements:

- Balance image and text examples.
- Use a regularized linear model.
- Tune regularization on B.
- Evaluate classifier accuracy on a held-out split.
- Extract the classifier's discriminative direction for binary logistic regression.

For a single linear classifier, the weight vector gives one direction, not automatically a multi-dimensional subspace.

To obtain a multi-dimensional discriminative subspace, use a documented method such as:
- top principal directions of modality-separating between-class structure;
- multiple directions from a regularized discriminant analysis method; or
- a linear subspace learned with an explicit modality-classification objective.

Do not claim that one binary linear classifier directly supplies 16 independent discriminative directions.

If using the classifier-derived method, document the exact extraction procedure and compare it separately from covariance-difference eigenvectors.

## 5.3 Conditions

For both subspace construction methods, test:

\[
k\in\{1,2,4,8,16\}
\]

Also test:
- centroid-gap direction alone;
- random k-dimensional subspaces;
- optionally, a random subspace constrained to be orthogonal to the centroid-gap direction.

Use at least 10 random subspaces per k.

## 5.4 Detailed execution steps

1. Estimate modality means and covariance matrices on A.
2. Compute covariance-difference eigenvectors.
3. Save the signed eigenvalue spectrum.
4. Construct U_k for each k.
5. Fit the classifier-derived subspace independently, if implementing Method B.
6. Transform A/B/C using the fitted subspaces.
7. L2-normalize transformed embeddings.
8. Evaluate retrieval, classification, geometry, and modality-classifier accuracy.
9. Repeat with matched-dimensional random subspaces.
10. Compare all results with centroid-only removal.

## 5.5 Plots

1. Eigenvalue spectrum of the covariance difference matrix.
2. Retrieval versus removed dimension k.
3. Classification versus removed dimension k.
4. Modality-classification accuracy versus k.
5. Gap-subspace removal versus random-subspace removal.
6. Performance change for centroid-only versus covariance-subspace removal.
7. Positive and negative eigenvalue contributions.

## 5.6 Interpretation

- If covariance-derived subspaces outperform random subspaces, covariance mismatch directions may contain modality-specific structure relevant to retrieval.
- If removing more directions steadily hurts classification, those directions may also encode useful semantic information.
- If centroid-only removal performs as well as top-k removal, the dominant mean-gap direction may explain most of the useful intervention effect.
- If random subspaces perform similarly, the gain may result from reducing dimensionality rather than removing modality-specific information.

---

# 6. Experiment 5 — CORAL alignment

## Motivation

CORAL (CORrelation ALignment) is a distribution-to-distribution alignment method. It transforms one modality so that its covariance approaches the covariance of the other modality.

This is related to whitening, but unlike independent modality-wise whitening, CORAL explicitly maps one distribution's second-order statistics toward the other.

The question is:

> Does matching second-order statistics improve retrieval beyond mean-centering?

## 6.1 Mathematical definition

Estimate means and covariance matrices on A:

\[
\mu_I,\mu_T,\Sigma_I,\Sigma_T
\]

Text-to-image CORAL:

\[
z'_T =
\Sigma_I^{1/2}
(\Sigma_T+\epsilon I)^{-1/2}
(z_T-\mu_T)+\mu_I
\]

Image-to-text CORAL:

\[
z'_I =
\Sigma_T^{1/2}
(\Sigma_I+\epsilon I)^{-1/2}
(z_I-\mu_I)+\mu_T
\]

L2-normalize the transformed embeddings before cosine-based retrieval.

Use symmetric covariance square roots computed through eigendecomposition, with eigenvalue clipping or regularization.

## 6.2 Conditions

### A. Text-to-image

Transform text statistics toward image statistics.

Evaluate original image embeddings against transformed text embeddings.

### B. Image-to-text

Transform image statistics toward text statistics.

Evaluate transformed image embeddings against original text embeddings.

### C. Symmetric alignment

Avoid assuming one modality is the canonical target.

Use a common covariance reference. One practical option is the arithmetic mean:

\[
\Sigma_{\mathrm{ref}}=
\frac{1}{2}(\Sigma_I+\Sigma_T)
\]

Then transform each modality toward the common reference:

\[
z'_m =
\Sigma_{\mathrm{ref}}^{1/2}
(\Sigma_m+\epsilon I)^{-1/2}
(z_m-\mu_m)+\mu_{\mathrm{ref}}
\]

where:

\[
\mu_{\mathrm{ref}}=\frac{1}{2}(\mu_I+\mu_T)
\]

This is a symmetric reference-space variant. It is not the only possible symmetric CORAL construction; document it as the chosen formulation.

### D. Regularization sweep

Test:

\[
\epsilon \in \{10^{-6},10^{-5},10^{-4},10^{-3},10^{-2}\}
\]

If covariance estimates are unstable, add shrinkage before computing square roots.

## 6.3 Detailed execution steps

1. Load paired embeddings and fixed splits.
2. Estimate modality means and covariance matrices on A.
3. Estimate a common reference mean and covariance for the symmetric condition.
4. Compute regularized covariance square roots and inverse square roots.
5. Fit all CORAL transforms on A.
6. Apply transforms to B and C.
7. L2-normalize transformed embeddings.
8. Evaluate retrieval and classification on B.
9. Select regularization on B.
10. Evaluate selected configurations on C.
11. Compare against mean-centering, whitening, and Procrustes.

## 6.4 Plots

1. Covariance alignment error before and after CORAL.
2. Retrieval performance for both directional and symmetric variants.
3. Classification performance for all variants.
4. Paired similarity distributions before and after CORAL.
5. Image and text covariance eigenvalue spectra before and after transformation.
6. Retrieval performance versus regularization strength.

For covariance alignment error, report a clearly defined metric, for example:

\[
E_{\mathrm{cov}}=
\frac{\|\Sigma'_I-\Sigma'_T\|_F}
{\|\Sigma_I\|_F+\|\Sigma_T\|_F+\epsilon}
\]

Calculate covariance on the transformed fit or validation embeddings as a diagnostic, but do not refit transformations on evaluation data. Clearly distinguish the covariance used to fit the transform from the covariance measured to assess it.

## 6.5 Interpretation

- If CORAL improves retrieval over mean-centering, second-order distribution matching may help.
- If covariance alignment error decreases but retrieval does not improve, matching covariance is not sufficient for semantic alignment.
- If one directional CORAL variant performs better, the choice of target modality matters.
- If symmetric CORAL is more stable, neither modality may be an appropriate canonical reference.
- If classification degrades, covariance matching may distort useful class structure.

---

# 7. Consolidated Part 2 Run Matrix

| Order | Experiment | Main sweep | Essential control |
|---|---|---|---|
| 1 | Modality-wise whitening | Full; PCA k=32/64/128; shrinkage alpha | Original, centering; regularization |
| 2 | Orthogonal Procrustes | Image→text; text→image; symmetric | Fit A, evaluate B/C |
| 3 | Gap-direction scaling | lambda=0.0 to 1.5, step 0.1 | Random directions |
| 4 | Top-k subspace removal | k=1,2,4,8,16 | Random subspaces |
| 5 | CORAL | Both directions; symmetric reference | Mean-centering and whitening |

---

# 8. Final Comparison Across Part 1 and Part 2

Create one consolidated table containing:

- Original CLIP.
- Mean-centering.
- Complete gap-direction removal.
- Best gap-direction scaling.
- Best full whitening.
- Best PCA whitening.
- Best shrinkage whitening.
- Image-to-text Procrustes.
- Text-to-image Procrustes.
- Symmetric Procrustes.
- Best covariance-difference subspace removal.
- Best classifier-derived subspace removal, if implemented.
- Best CORAL direction.
- Symmetric CORAL.
- Random-direction and random-subspace controls.

For each method, report:

| Metric | Required |
|---|---|
| Image-to-text R@1 / R@5 / R@10 | Yes |
| Text-to-image R@1 / R@5 / R@10 | Yes |
| Zero-shot accuracy | Yes |
| Paired cosine similarity | Yes |
| Centroid distance | Yes |
| Similarity-geometry correlation | Yes |
| Modality-classifier accuracy | Yes |
| Test-set confidence intervals | Yes |

Select hyperparameters on validation B only. The final comparison table must use test C results.

---

# 9. Agent Execution Order

## Stage 1: Verify the shared pipeline

- Load cached embeddings.
- Verify pair IDs and split integrity.
- Verify all embeddings are finite.
- Verify normalization and dimensions.
- Reproduce Part 1 baseline metrics.

Do not proceed until these checks pass.

## Stage 2: Run inexpensive experiments

1. Gap-direction scaling.
2. Full and shrinkage whitening.
3. PCA whitening.

These can be run directly from cached embeddings and should provide an early indication of whether the remaining mismatch is sensitive to covariance or gap-direction correction.

## Stage 3: Run alignment experiments

1. Procrustes in both directions.
2. Symmetric Procrustes.
3. CORAL in both directions.
4. Symmetric CORAL.

Verify orthogonality for Procrustes and covariance transformation numerics for CORAL.

## Stage 4: Run subspace experiments

1. Covariance-difference eigenspace.
2. Top-k removal.
3. Random-subspace controls.
4. Classifier-derived subspace, if implemented.

## Stage 5: Consolidate

- Generate all plots.
- Generate the comparison table.
- Calculate bootstrap confidence intervals.
- Write a report describing positive, negative, and null results.
- Explicitly flag unstable or inconclusive experiments.

---

# 10. Questions the Final Report Must Answer

1. Does covariance mismatch explain additional modality separation beyond the centroid offset?
2. Does whitening help, and is shrinkage necessary?
3. Can a simple orthogonal rotation improve cross-modal alignment on held-out pairs?
4. Is there an optimal amount of gap-direction suppression?
5. Are additional modality-specific directions responsible for retrieval degradation?
6. Does removing those directions outperform random dimensionality reduction?
7. Does CORAL improve retrieval beyond centering and whitening?
8. Are improvements symmetric across image-to-text and text-to-image retrieval?
9. Do retrieval and zero-shot classification respond differently?
10. Which intervention produces the best held-out performance without damaging within-modality semantic geometry?

## Final research objective

Determine whether the modality gap in CLIP is primarily a first-order mean offset, a second-order covariance mismatch, a coordinate-system mismatch, or a higher-dimensional modality-specific subspace—and establish which, if any, of these geometric differences causally affects cross-modal retrieval and semantic generalization.

Do not rank methods by how much they reduce the modality gap. Rank them by held-out task performance, robustness across seeds, and preservation of useful semantic structure.
