# Investigating the Modality Gap in CLIP

## 1. Research Objective

Investigate how the modality gap between image and text embeddings affects representation geometry, cross-modal alignment, and downstream performance in CLIP-style models.

The study aims to answer four questions:

1. How does the modality gap manifest geometrically?
2. How does it emerge during contrastive training?
3. Does reducing the gap improve or hurt downstream performance?
4. Are certain semantic concepts more affected by the modality gap than others?

### Primary hypothesis

The modality gap is not necessarily detrimental to multimodal representation learning. Its effect depends on which components of the representation geometry a downstream task relies on.

---

# 2. Experimental Setup

## 2.1 Models

Start with our pretrained model.

Use the same checkpoint throughout the post-hoc experiments.

Record:
- Architecture
- Checkpoint
- Embedding dimension
- Projection head dimensions
- Temperature
- Normalization strategy
- Dataset and preprocessing configuration

## 2.2 Datasets

The block-07.parquet

The objective is to test whether observations generalize beyond natural images.

Use:
- A fixed train/validation/test split.
- Multiple captions per image where available.
- Identical image preprocessing across experiments.
- A fixed number of paired examples for controlled comparisons.

Start with 10,000–20,000 paired examples for exploratory experiments if resources are limited.

Avoid using the evaluation set for training or intervention selection.

## 2.3 Embedding extraction

For every image-caption pair, extract:

    z_img = normalize(image_encoder(image))
    z_txt = normalize(text_encoder(caption))

Save:

    image_embeddings.npy
    text_embeddings.npy
    pair_ids.npy
    category_labels.npy

Also save the model checkpoint and configuration.

---

# 3. Experiment 1: Characterizing the Modality Gap

### Objective

Establish the geometric properties of the image and text embedding distributions before modifying the model.

### Steps

1. Load the pretrained CLIP checkpoint.
2. Load the paired image-text dataset.
3. Extract normalized image embeddings.
4. Extract normalized text embeddings.
5. Calculate the image and text centroids.
6. Calculate the distance between the centroids.
7. Calculate paired image-text cosine similarities.
8. Calculate unpaired image-text similarities.
9. Calculate image-image and text-text similarity distributions.
10. Calculate the correlation between image-image and text-text similarity matrices.

### Metrics

**A. Centroid distance**

    mu_img = mean(image_embeddings, axis=0)
    mu_txt = mean(text_embeddings, axis=0)

    gap = norm(mu_img - mu_txt)

**B. Angular separation**

    theta = arccos(
        cosine_similarity(mu_img, mu_txt)
    )

**C. Paired alignment**

    paired_sim = mean(
        cosine_similarity(img[i], txt[i])
    )

**D. Intra-modal similarities**

Calculate:
- Mean image-image cosine similarity.
- Mean text-text cosine similarity.
- Their variances.

**E. Cross-modal similarity**

Calculate:
- Positive image-text similarity.
- Random negative image-text similarity.
- Positive-negative separation.

**F. Geometric correspondence**

Construct:

    S_img = img_embeddings @ img_embeddings.T
    S_txt = txt_embeddings @ txt_embeddings.T

Calculate Spearman and Pearson correlation between their upper triangular entries.

Use sampled pairs if the dataset is too large to construct full similarity matrices.

### Plots

1. PCA visualization of image and text embeddings.
   - Different colors for each modality.
   - Mark modality centroids.
   - Use the same projection for both modalities.

2. Positive versus negative image-text similarity distributions.
   - Histograms or KDE plots.
   - Show mean and standard deviation.

3. Intra-modal similarity distributions.
   - Image-image.
   - Text-text.
   - Image-text.

4. Image-image versus text-text similarity scatter plot.
   - Add a regression line.
   - Report Pearson and Spearman correlation.

### Expected output
** save in /data/susanket/vlm/mod-gap/ dir
    results/experiment_01/
        metrics.json
        embeddings/
        plots/
        report.md

---

# 4. Experiment 2: How Does the Gap Emerge During Training?

### Objective

Investigate how the modality gap develops throughout contrastive training and whether its evolution is associated with retrieval performance.

### Experimental design

Train a CLIP-style model using the same architecture, dataset, and training configuration.

Save checkpoints at:

- Initialization.
- 1% training progress.
- 5%.
- 10%.
- 25%.
- 50%.
- 75%.
- 100%.

At each checkpoint:

1. Extract image embeddings on a fixed validation subset.
2. Extract corresponding text embeddings.
3. Calculate centroid distance.
4. Calculate angular separation.
5. Calculate paired cosine similarity.
6. Calculate image-to-text Recall@1, Recall@5 and Recall@10.
7. Calculate text-to-image Recall@1, Recall@5 and Recall@10.
8. Calculate zero-shot classification accuracy.
9. Save all metrics.

Keep the evaluation subset fixed across checkpoints.

### Temperature ablation

Run independent training experiments with different contrastive temperatures:

    tau = [0.01, 0.03, 0.05, 0.07, 0.10, 0.20]

Keep all other training parameters fixed.

If the implementation learns logit scale rather than fixing temperature, explicitly control or log its evolution.

For each temperature:
- Train the model.
- Save intermediate checkpoints.
- Calculate modality gap.
- Calculate alignment metrics.
- Calculate retrieval performance.

### Plots

1. Modality gap versus training progress.
2. Paired similarity versus training progress.
3. Recall@1 versus training progress.
4. Temperature versus final modality gap.
5. Temperature versus retrieval performance.
6. Modality gap versus retrieval performance across checkpoints and runs.

Use separate curves for each temperature.

### Important controls

- Same initialization across temperature runs where possible.
- Same dataset and sampling order.
- Same batch size.
- Same number of optimization steps.
- Same evaluation samples.
- Record actual learned temperature if applicable.

### Expected output

    results/experiment_02/
        checkpoints/
        metrics_by_checkpoint.csv
        temperature_comparison.csv
        plots/
        report.md

---

# 5. Experiment 3: Does Reducing the Modality Gap Improve CLIP?

### Objective

Test whether the modality gap itself affects downstream performance.

This is the central intervention experiment.

Use the pretrained checkpoint from Experiment 1.

Apply the following four conditions to the same embedding set.

## Condition A: Baseline

Use the original normalized image and text embeddings.

No intervention.

## Condition B: Modality-specific centering

Calculate:

    mu_img = mean(img_embeddings)
    mu_txt = mean(txt_embeddings)

Transform:

    img_centered = img_embeddings - mu_img
    txt_centered = txt_embeddings - mu_txt

Renormalize each embedding.

This removes the modality-specific centroid offset.

## Condition C: Gap-direction removal

Calculate the normalized gap direction:

    d = normalize(mu_img - mu_txt)

Project out the gap direction:

    img_projected = img_embeddings - (
        img_embeddings @ d
    ) * d

    txt_projected = txt_embeddings - (
        txt_embeddings @ d
    ) * d

Renormalize both sets.

## Condition D: Random-direction removal

Generate a random unit vector:

    r = normalize(random_vector(embedding_dim))

Project out this direction using the same procedure as Condition C.

This is an essential control.

Without it, a performance difference could simply result from reducing the embedding dimensionality.

Use multiple random seeds, preferably 10.

## Evaluation

For every condition, calculate:

### Retrieval
- Image-to-text Recall@1, Recall@5, Recall@10.
- Text-to-image Recall@1, Recall@5, Recall@10.
- Median retrieval rank.

### Classification
- Zero-shot classification accuracy.
- Per-class accuracy.

### Geometry
- Centroid distance.
- Angular separation.
- Paired cosine similarity.
- Intra-modal similarity.
- Image-text similarity distributions.
- Image-image versus text-text similarity correlation.

### Additional controls

Run centering and projection on:
- Training data centroids.
- Validation data centroids.

Use the training-derived transformation for the validation/test evaluation as the primary leakage-safe result.

A separate oracle-centering analysis using evaluation-set centroids can be reported only as a diagnostic, not as the primary result.

### Plots

1. Bar chart comparing retrieval performance across four conditions.
2. Bar chart comparing zero-shot accuracy.
3. Modality gap before and after each intervention.
4. Paired similarity before and after intervention.
5. Retrieval performance versus remaining modality gap.
6. Performance change relative to baseline, with confidence intervals.

### Statistical analysis

Use paired bootstrap resampling over queries to estimate 95% confidence intervals for retrieval differences.

Compare:
- Centering versus baseline.
- Gap removal versus baseline.
- Random removal versus baseline.

### Expected output

    results/experiment_03/
        intervention_metrics.csv
        bootstrap_results.csv
        transformed_embeddings/
        plots/
        report.md

---

# 6. Experiment 4: Is the Gap Concentrated Along One Direction?

### Objective

Investigate whether modality separation is explained by a single dominant direction or distributed across multiple dimensions.

### Steps

1. Calculate image and text centroids.
2. Calculate the normalized modality-gap direction.
3. Project every image embedding onto the gap direction.
4. Project every text embedding onto the gap direction.
5. Plot the resulting projection distributions.
6. Calculate the difference between their projected means.
7. Compare the distributions using:
   - Cohen's d.
   - KS statistic.
   - Linear modality-classification accuracy.
8. Remove the gap direction and evaluate retrieval.
9. Repeat with random directions.

### Additional analysis: Directional contribution

For each paired image-text example, decompose the unnormalized dot product:

    sim = dot(img, txt)

Into:

    gap_component = (
        dot(img, d) * dot(txt, d)
    )

    orthogonal_component = (
        sim - gap_component
    )

Analyze the distributions of both components.

Note that this is a decomposition of the dot product, not an independent causal attribution.

### Plots

1. Image and text projection histograms.
2. Modality classifier accuracy versus number of projection dimensions.
3. Gap-direction versus random-direction performance reduction.
4. Gap-component versus orthogonal-component distributions.

### Expected output

    results/experiment_04/
        projection_metrics.csv
        plots/
        report.md

---

# 7. Experiment 5: Does the Modality Gap Affect Different Semantic Concepts Differently?

### Objective

Determine whether modality separation disproportionately affects certain types of semantic information.

### Categories

Create semantic subsets for:

1. Object recognition.
2. Attributes.
3. Spatial relationships.
4. Scene descriptions.
5. Counting.
6. Compositional concepts.

Examples:

| Category | Example query |
|---|---|
| Object | Aircraft |
| Attribute | Red aircraft |
| Spatial | Aircraft beside a hangar |
| Scene | Airport surrounded by vegetation |
| Counting | Three aircraft |
| Compositional | Three aircraft parked beside a runway |

Use existing dataset annotations where possible.

Do not rely solely on manually assigned categories. Record the annotation source and category definitions.

### Steps

1. Create a category-labeled evaluation subset.
2. Extract embeddings using the same pretrained checkpoint.
3. Calculate paired similarities for each category.
4. Calculate category-wise retrieval Recall@K.
5. Calculate category-wise positive-negative similarity separation.
6. Repeat evaluation after each intervention from Experiment 3.
7. Compare the relative performance changes across categories.

### Plots

1. Category-wise Recall@1.
2. Category-wise paired image-text similarity.
3. Category-wise performance change after centering.
4. Category-wise performance change after gap-direction removal.
5. Scatter plot:
   - X-axis: category-wise modality separation.
   - Y-axis: category-wise retrieval performance.
   - Point: semantic category.

### Expected output

    results/experiment_05/
        category_metrics.csv
        category_annotations.csv
        plots/
        report.md

---

# 8. Consolidated Experiment Matrix

| Experiment | Main variable | Main outcome |
|---|---|---|
| E1: Geometry | Modality | Characterize gap |
| E2: Training dynamics | Training progress and temperature | Understand gap emergence |
| E3: Interventions | Centering and projection | Test downstream effects |
| E4: Directionality | Projection dimensions | Understand gap geometry |
| E5: Semantic analysis | Semantic category | Identify task-dependent effects |

---

# 9. Implementation Requirements

## Code organization

Suggested structure:

    modality_gap/
    ├── configs/
    │   ├── base.yaml
    │   └── temperature_sweep.yaml
    ├── data/
    │   ├── dataset.py
    │   └── preprocessing.py
    ├── models/
    │   └── clip_loader.py
    ├── experiments/
    │   ├── geometry.py
    │   ├── training_dynamics.py
    │   ├── interventions.py
    │   ├── directionality.py
    │   └── semantic_analysis.py
    ├── evaluation/
    │   ├── retrieval.py
    │   ├── classification.py
    │   └── metrics.py
    ├── visualization/
    │   └── plots.py
    ├── results/
    ├── run.py
    └── README.md

## Reproducibility

Every experiment must:
- Set and record random seeds.
- Save model checkpoint identifiers.
- Save dataset split identifiers.
- Save configuration files.
- Record software versions.
- Save raw numerical metrics.
- Avoid recomputing embeddings unnecessarily.
- Use identical evaluation subsets across interventions.

Use float32 for the primary geometry analysis. If mixed precision is used for extraction, verify that it does not materially alter the measurements.

## Computational efficiency

For large datasets:
- Extract embeddings once.
- Cache them.
- Use matrix multiplication for cosine similarity.
- Use sampled pairs for intra-modal geometry.
- Avoid constructing full N × N similarity matrices when unnecessary.
- Use PCA for visualization.
- Use UMAP only as supplementary analysis.

---

# 10. Final Deliverables

The agent should produce:

1. A reproducible implementation of all five experiments.
2. A CSV containing all experimental metrics.
3. A separate CSV for each ablation.
4. All requested plots in PNG format.
5. Configuration files for every run.
6. A consolidated Markdown report.

The final report must answer:

- Is there a measurable modality gap?
- How does it evolve during training?
- How sensitive is it to temperature?
- Does centering improve or hurt retrieval?
- Does removing the gap direction have a different effect from removing a random direction?
- Does the gap affect image-to-text and text-to-image retrieval differently?
- Which semantic categories are most