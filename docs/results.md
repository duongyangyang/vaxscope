# VaxScope Results API

Complete reference for all result dataclasses returned by the pipeline.

---

## AnalysisResult

**Returned by:** `VaxScopePipeline.run()`

Complete analysis output container. All fields after `original_data` default to `None` and are populated as stages complete.

### Fields

| Field | Type | Description |
|---|---|---|
| `original_data` | `pd.DataFrame` | Input data as passed to `run()` |
| `preprocessed_data` | `Optional[pd.DataFrame]` | After Stage 1 preprocessing |
| `reduction_result` | `Optional[ReductionResult]` | Stage 2 t-SNE/UMAP/PCA embedding |
| `cluster_results` | `Optional[List[ClusterResult]]` | All Stage 3 candidate results |
| `best_cluster` | `Optional[ClusterResult]` | Stage 4 selected best cluster |
| `ml_results` | `Optional[List[MLModelResult]]` | All Stage 5 models, sorted by AUROC desc |
| `best_ml_model` | `Optional[MLModelResult]` | Highest-AUROC model |
| `clustered_data` | `Optional[pd.DataFrame]` | `original_data` + `"vaxscope_cluster"` column |
| `ml_ready_data` | `Optional[pd.DataFrame]` | ML feature matrix (used for training) |
| `llm_interpretation` | `Optional[str]` | Stage 11 narrative text |
| `cluster_profiles` | `Optional[pd.DataFrame]` | Mean features per cluster (index=cluster label) |
| `feature_analysis` | `Optional[FeatureAnalysisResult]` | Stage 6 statistical analysis |
| `clustering_data` | `Optional[np.ndarray]` | Actual data used for clustering (may be PCA-reduced) |
| `validation_metadata` | `Dict[str, Any]` | Audit metadata (e.g., `"clustering_space"`) |
| `outcome_analysis` | `Optional[OutcomeAnalysisResult]` | **[ISE Stage 7]** Outcome linking |
| `biomarker_panel` | `Optional[BiomarkerPanelResult]` | **[ISE Stages 8-9]** Panel discovery + thresholds |
| `signature_card` | `Optional[SignatureCard]` | **[ISE Stage 9]** Clinical decision rules |
| `cop_assessment` | `Optional[CoPAssessmentResult]` | **[ISE Stage 10]** Prentice criteria |
| `config` | `Optional[Any]` | Reference to `VaxScopeConfig` used |
| `pipeline_log` | `List[str]` | Ordered log messages from each stage |
| `warnings` | `List[str]` | Non-fatal warnings (prefixed `"WARNING: "`) |

### Methods

#### `add_log(message: str) -> None`

Append a message to `pipeline_log`.

```python
result.add_log("Custom checkpoint reached")
```

#### `add_warning(message: str) -> None`

Append a warning to `warnings` (auto-prefixes `"WARNING: "`).

```python
result.add_warning("Outcome analysis inconclusive")
```

#### `get_cluster_summary() -> Optional[pd.DataFrame]`

Returns a DataFrame with per-cluster mean/std/count for all numeric features.

```python
summary = result.get_cluster_summary()
# Columns: ("feature_1", "mean"), ("feature_1", "std"), ("feature_1", "count"), ...
# Index: cluster labels
```

**Returns:** `None` if clustering did not complete.

---

## ReductionResult

**From:** Stage 2 (dimensionality reduction)

| Field | Type | Description |
|---|---|---|
| `embeddings` | `np.ndarray` | 2D embedding, shape `(n_samples, n_components)` |
| `method` | `str` | Algorithm used (`"tsne"`, `"umap"`, `"pca"`) |
| `perplexity` | `Optional[float]` | t-SNE perplexity |
| `n_iter` | `Optional[int]` | t-SNE iterations run |
| `kl_divergence` | `Optional[float]` | Final t-SNE KL divergence |
| `explained_variance_ratio` | `Optional[np.ndarray]` | PCA explained variance per component |
| `metadata` | `Dict[str, Any]` | Algorithm-specific metadata |

---

## ClusterResult

**From:** Stage 3 (clustering)

One result per clustering run (multiple in `result.cluster_results`; best in `result.best_cluster`).

| Field | Type | Description |
|---|---|---|
| `labels` | `np.ndarray` | Cluster label per sample; `-1` = outlier (DBSCAN) |
| `n_clusters` | `int` | Number of clusters (excluding `-1`) |
| `method` | `str` | Algorithm key (`"louvain"`, `"hierarchical"`, `"density"`, `"gmm"`, etc.) |
| `modularity` | `Optional[float]` | Louvain graph modularity |
| `silhouette_score` | `Optional[float]` | Silhouette coefficient [-1, 1]; higher is better |
| `davies_bouldin_index` | `Optional[float]` | Davies-Bouldin index; lower is better |
| `calinski_harabasz_index` | `Optional[float]` | Calinski-Harabasz index; higher is better |
| `resolution` | `Optional[float]` | Louvain resolution parameter |
| `min_modularity` | `Optional[float]` | Louvain minimum modularity threshold |
| `centroids` | `Optional[pd.DataFrame]` | Cluster centroid coordinates |
| `cluster_sizes` | `Optional[Dict[int, int]]` | Sample count per cluster label |
| `composite_score` | `Optional[float]` | Normalized composite score for ranking |
| `auto_selected_k` | `Optional[int]` | k chosen by auto-detection |
| `stability_score` | `Optional[float]` | Bootstrap ARI stability; [0, 1] |
| `clustering_space` | `str` | `"feature"` (always) or `"embedding"` |
| `metadata` | `Dict[str, Any]` | Algorithm metadata |

### Property

#### `method_display_name: str`

Human-readable algorithm name.

```python
print(cluster.method_display_name)
# Output: "Louvain Community Detection"
```

---

## FeatureTestResult

**From:** Stage 6 (feature analysis)

Statistical test result for one feature.

| Field | Type | Description |
|---|---|---|
| `feature` | `str` | Feature column name |
| `test_name` | `str` | Test used (`"anova"` or `"kruskal"`) |
| `statistic` | `float` | Test statistic |
| `p_value` | `float` | Raw p-value |
| `adjusted_p_value` | `Optional[float]` | Benjamini-Hochberg corrected p-value |
| `effect_size` | `Optional[float]` | eta² (ANOVA) or epsilon² (Kruskal) |
| `significant` | `bool` | True if adj. p-value < alpha |
| `effect_size_interpretation` | `str` | `"negligible"`, `"small"`, `"medium"`, or `"large"` |
| `cluster_means` | `Dict[int, float]` | Mean value per cluster label |
| `cluster_stds` | `Dict[int, float]` | Std dev per cluster label |

---

## FeatureAnalysisResult

**From:** Stage 6 (feature analysis)

Comprehensive feature contribution analysis.

| Field | Type | Description |
|---|---|---|
| `test_results` | `List[FeatureTestResult]` | One entry per feature |
| `feature_ranking` | `Optional[pd.DataFrame]` | Sorted by effect size; cols: `feature`, `test`, `p_adj`, `effect_size`, `significant` |
| `shap_values` | `Optional[np.ndarray]` | Raw SHAP values |
| `shap_feature_names` | `Optional[List[str]]` | Features aligned with SHAP columns |
| `shap_mean_abs` | `Optional[pd.Series]` | Mean \|SHAP\| per feature (index=feature name) |
| `pairwise_features` | `Optional[pd.DataFrame]` | Top discriminating features per cluster pair |
| `n_significant` | `int` | Count of significant features |
| `total_features_tested` | `int` | Total features tested |
| `stat_test_used` | `str` | Actual test applied |
| `validation_caveats` | `List[str]` | Double-dipping and statistical warnings |

---

## MLModelResult

**From:** Stage 5 (ML model selection)

One result per model; multiple in `result.ml_results` (sorted by AUROC desc); best in `result.best_ml_model`.

| Field | Type | Description |
|---|---|---|
| `model_name` | `str` | Model key (e.g., `"random_forest"`) |
| `trained_model` | `Any` | Fitted scikit-learn estimator |
| `auroc` | `Optional[float]` | AUROC on test set (or CV mean if using CV) |
| `weighted_auroc` | `Optional[float]` | Class-weighted AUROC |
| `macro_f1` | `Optional[float]` | Macro-averaged F1 |
| `accuracy` | `Optional[float]` | Overall accuracy |
| `confusion_matrix` | `Optional[np.ndarray]` | Confusion matrix array |
| `classification_report` | `Optional[str]` | scikit-learn classification report |
| `feature_importances` | `Optional[pd.Series]` | Per-feature importance (index=feature name) |
| `predictions` | `Optional[np.ndarray]` | Predicted class labels on test set |
| `probabilities` | `Optional[np.ndarray]` | Predicted class probabilities on test set |
| `is_binary` | `bool` | True for binary classification |
| `validation_type` | `str` | Always `"cluster_separability"` |
| `validation_note` | `str` | Static disclaimer about AUROC |
| `cv_scores` | `Optional[List[float]]` | Per-fold AUROC values |
| `cv_mean` | `Optional[float]` | Mean AUROC across folds |
| `cv_std` | `Optional[float]` | Std AUROC across folds |
| `auroc_ci_lower` | `Optional[float]` | Bootstrap 95% CI lower bound |
| `auroc_ci_upper` | `Optional[float]` | Bootstrap 95% CI upper bound |
| `metadata` | `Dict[str, Any]` | Additional metadata |

---

## ISE Result Dataclasses

### OutcomeAnalysisResult

**From:** ISE Stage 7 (outcome linking)

| Field | Type | Description |
|---|---|---|
| `outcome_column` | `str` | Outcome column name |
| `outcome_type` | `str` | `"binary"` or `"continuous"` |
| `cluster_outcome_table` | `pd.DataFrame` | Cluster × outcome crosstab |
| `odds_ratios` | `Optional[pd.DataFrame]` | OR, CI, p per cluster (binary only) |
| `cramers_v` | `Optional[float]` | Effect size (categorical) |
| `test_statistic` | `float` | Test statistic |
| `test_name` | `str` | `"Fisher's exact"`, `"Chi-squared"`, or `"Kruskal-Wallis"` |
| `p_value` | `float` | Test p-value |

---

### BiomarkerThreshold

**From:** ISE Stage 9 (threshold optimization)

Optimal threshold for a single biomarker.

| Field | Type | Description |
|---|---|---|
| `biomarker` | `str` | Biomarker name |
| `optimal_cutoff` | `float` | Optimal threshold value |
| `sensitivity` | `float` | Sensitivity at threshold |
| `specificity` | `float` | Specificity at threshold |
| `youden_j` | `float` | Youden's J statistic |
| `ppv` | `float` | Positive predictive value |
| `npv` | `float` | Negative predictive value |

---

### BiomarkerPanelResult

**From:** ISE Stages 8-9 (panel discovery + thresholds)

| Field | Type | Description |
|---|---|---|
| `selected_biomarkers` | `List[str]` | Biomarker names in panel |
| `importances` | `Optional[pd.Series]` | Per-biomarker importance |
| `panel_auroc` | `float` | AUROC of combined panel |
| `panel_auroc_ci` | `Tuple[float, float]` | 95% CI (lower, upper) |
| `individual_aurocs` | `Dict[str, float]` | Individual AUROC per biomarker |
| `thresholds` | `List[BiomarkerThreshold]` | Optimal threshold per biomarker |
| `selection_method` | `str` | `"stability_selection"` or `"elastic_net"` |
| `stepwise_aurocs` | `List[float]` | AUROC at each forward stepwise iteration |

---

### SignatureCard

**From:** ISE Stage 9 (threshold optimization)

Interpretable immune signature rule card.

| Field | Type | Description |
|---|---|---|
| `rules` | `List[str]` | IF/THEN decision rules (extracted from CART) |
| `prediction_probability` | `float` | Predicted probability of protection |
| `sensitivity` | `float` | Sensitivity |
| `specificity` | `float` | Specificity |
| `ppv` | `float` | Positive predictive value |
| `npv` | `float` | Negative predictive value |
| `panel_auroc` | `float` | Panel AUROC |
| `panel_auroc_ci` | `Tuple[float, float]` | 95% CI (lower, upper) |
| `clinical_action` | `str` | Recommended clinical action |

---

### CoPAssessmentResult

**From:** ISE Stage 10 (CoP assessment)

Prentice criteria and mediation analysis.

| Field | Type | Description |
|---|---|---|
| `criterion_1_met` | `Optional[bool]` | Vaccine affects marker (requires treatment_column) |
| `criterion_1_evidence` | `Optional[str]` | Supporting text |
| `criterion_2_met` | `bool` | Marker predicts outcome |
| `criterion_2_evidence` | `str` | Supporting text |
| `criterion_3_met` | `Optional[bool]` | Marker mediates vaccine effect (Baron-Kenny) |
| `criterion_3_evidence` | `Optional[str]` | Supporting text |
| `criterion_4_met` | `Optional[bool]` | Full surrogate (criterion 4) |
| `criterion_4_evidence` | `Optional[str]` | Supporting text |
| `ve_explained_proportion` | `Optional[float]` | % of vaccine efficacy explained by marker |
| `classification` | `str` | Final classification (see below) |
| `summary` | `str` | Narrative summary |

**Classification logic:**
- `"absolute_cop"` — all 4 criteria met
- `"relative_cop"` — criteria 1 + 2 met
- `"correlate_of_risk"` — criterion 2 met only
- `"not_established"` — none or insufficient evidence

---

## Usage Examples

**Accessing cluster results:**
```python
result = pipeline.run(data)

print(f"Best: {result.best_cluster.method_display_name}")
print(f"Clusters: {result.best_cluster.n_clusters}")
print(f"Stability: {result.best_cluster.stability_score:.3f}")
print(f"Sizes: {result.best_cluster.cluster_sizes}")
```

**Accessing ML results:**
```python
# All models (sorted by AUROC)
for model in result.ml_results:
    print(f"{model.model_name}: {model.auroc:.3f}")

# Best model
best = result.best_ml_model
print(f"Best: {best.model_name}")
print(f"AUROC: {best.auroc:.3f} [{best.auroc_ci_lower:.3f}, {best.auroc_ci_upper:.3f}]")
print(f"CV: {best.cv_mean:.3f} ± {best.cv_std:.3f}")
```

**Accessing feature analysis:**
```python
fa = result.feature_analysis
print(f"Significant: {fa.n_significant}/{fa.total_features_tested}")
print(fa.feature_ranking.head(10))

# SHAP values
print(fa.shap_mean_abs.sort_values(ascending=False).head())
```

**Accessing ISE results:**
```python
# Outcome linking
print(result.outcome_analysis.cluster_outcome_table)
print(f"p={result.outcome_analysis.p_value:.2e}")

# Panel
print(f"Panel: {result.biomarker_panel.selected_biomarkers}")
print(f"AUROC: {result.biomarker_panel.panel_auroc:.3f}")

# Signature card
print("Rules:")
for rule in result.signature_card.rules:
    print(f"  {rule}")

# CoP
cop = result.cop_assessment
print(f"Classification: {cop.classification}")
print(f"Criterion 1: {cop.criterion_1_met}")
print(f"Criterion 2: {cop.criterion_2_met}")
print(f"VE explained: {cop.ve_explained_proportion:.1%}")
```

**Pipeline logs:**
```python
for log in result.pipeline_log:
    print(f"  ✓ {log}")

if result.warnings:
    for warning in result.warnings:
        print(f"  ! {warning}")
```

---

See [Pipeline](pipeline.md) for method signatures and [Configuration](configuration.md) for input parameters.
