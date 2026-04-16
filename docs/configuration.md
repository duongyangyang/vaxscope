# VaxScope Configuration API

Complete reference for all configuration dataclasses. All are nested under `VaxScopeConfig`.

**Quick reference:**
```python
from vaxscope import VaxScopeConfig

config = VaxScopeConfig()
config.clustering.method = "auto"
config.selection.cv_folds = 10
result = pipeline.run(data)
```

**Load from dict:**
```python
config = VaxScopeConfig.from_dict({
    "clustering": {"method": "louvain"},
    "selection": {"cv_folds": 5},
})
```

---

## VaxScopeConfig (Master)

Master configuration dataclass. All sub-configs are nested fields.

| Field | Type | Default | Description |
|---|---|---|---|
| `preprocessing` | `PreprocessingConfig` | `PreprocessingConfig()` | Stage 1 settings |
| `reduction` | `ReductionConfig` | `ReductionConfig()` | Stage 2 settings |
| `clustering` | `ClusteringConfig` | `ClusteringConfig()` | Stage 3 settings |
| `evaluation` | `EvaluationConfig` | `EvaluationConfig()` | Stage 4 settings |
| `selection` | `SelectionConfig` | `SelectionConfig()` | Stage 5 settings |
| `feature_analysis` | `FeatureAnalysisConfig` | `FeatureAnalysisConfig()` | Stage 6 settings |
| `llm` | `LLMConfig` | `LLMConfig()` | Stage 11 settings |
| `report` | `ReportConfig` | `ReportConfig()` | Stage 12 settings |
| `visualization` | `VisualizationConfig` | `VisualizationConfig()` | Plot settings |
| `outcome` | `OutcomeConfig` | `OutcomeConfig()` | ISE Stage 7 settings |
| `panel_discovery` | `PanelDiscoveryConfig` | `PanelDiscoveryConfig()` | ISE Stage 8 settings |
| `threshold` | `ThresholdConfig` | `ThresholdConfig()` | ISE Stage 9 settings |
| `cop` | `CoPConfig` | `CoPConfig()` | ISE Stage 10 settings |
| `random_state` | `int` | `1337` | Global random seed (reproducibility) |
| `verbose` | `bool` | `True` | Verbose logging |
| `n_jobs` | `int` | `-1` | Parallel workers (`-1`=all CPUs) |

**Methods:**

- `from_dict(config_dict: Dict[str, Any]) -> VaxScopeConfig` — construct from nested dict
- `to_dict() -> Dict[str, Any]` — serialize to dict

---

## PreprocessingConfig

Stage 1: Imputation, outlier removal, scaling.

| Field | Type | Default | Description |
|---|---|---|---|
| `remove_na` | `bool` | `False` | Drop rows with any NaN before imputation |
| `na_threshold` | `float` | `0.5` | Drop columns where NaN% > this |
| `methods` | `List[str]` | `["median_impute", "scale", "center"]` | Pipeline of steps; order matters |
| `excluded_columns` | `List[str]` | `[]` | Columns dropped entirely |
| `grouping_variables` | `List[str]` | `[]` | Metadata cols (kept but excluded from clustering) |
| `color_variables` | `List[str]` | `[]` | Columns used only for plot coloring |
| `selected_columns` | `Optional[List[str]]` | `None` | If set, retain only these |
| `cut_off_column_size` | `int` | `50000` | Drop cols with magnitude > this |
| `categorical_variables` | `bool` | `False` | Dataset has categorical vars |

**Available methods:**
- `knn_impute` — k-NN imputation
- `bag_impute` — bagging imputation
- `median_impute` — median imputation
- `yeo_johnson` — power transformation
- `box_cox` — Box-Cox transformation
- `center` — mean-center features
- `scale` — standard scaling (z-score)
- `range` — min-max scaling
- `pca` — PCA dimensionality reduction
- `corr` — remove highly correlated features
- `zv` — remove zero-variance features
- `nzv` — remove near-zero-variance features

---

## ReductionConfig

Stage 2: Dimensionality reduction for visualization (t-SNE, UMAP, PCA).

| Field | Type | Default | Description |
|---|---|---|---|
| `method` | `Literal["tsne", "umap", "pca"]` | `"tsne"` | Algorithm |
| `n_components` | `int` | `2` | Output dimensions |
| `perplexity` | `float` | `50.0` | t-SNE perplexity; scale with N |
| `max_iter` | `int` | `700` | t-SNE iterations |
| `theta` | `float` | `0.1` | t-SNE Barnes-Hut parameter |
| `eta` | `float` | `500.0` | t-SNE learning rate |
| `exaggeration_factor` | `Optional[float]` | `None` | t-SNE early exaggeration |
| `random_state` | `int` | `1337` | Random seed |
| `pca_n_components` | `Optional[int]` | `None` | PCA components for pre-reduction |

**Note:** Embedding used for visualization only; clustering runs on feature space.

---

## ClusteringConfig

Stage 3: Unsupervised clustering (Louvain, Hierarchical, GMM, DBSCAN).

| Field | Type | Default | Description |
|---|---|---|---|
| `method` | `str` | `"auto"` | Algorithm: `"louvain"`, `"hierarchical"`, `"density"`, `"gmm"`, `"mclust"`, `"auto"` |
| `auto_n_clusters` | `bool` | `True` | Auto-detect k via BIC/elbow/silhouette |
| `resolution_increments` | `List[float]` | `[0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]` | Louvain resolution values |
| `min_modularities` | `List[float]` | `[0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9]` | Modularity thresholds (Louvain) |
| `target_clusters_range` | `List[int]` | `[3, 6]` | `[min, max]` acceptable k |
| `knn_clusters` | `int` | `60` | k for KNN graph |
| `linkage` | `str` | `"ward"` | Hierarchical linkage criterion |
| `n_clusters` | `int` | `3` | Fixed k when `auto_n_clusters=False` |
| `distance_metric` | `str` | `"euclidean"` | Distance metric |
| `min_pts_adjustment` | `float` | `1.0` | DBSCAN `min_samples` multiplier |
| `eps_quantile` | `float` | `0.9` | DBSCAN epsilon from kNN quantile |
| `exclude_outliers` | `bool` | `True` | Drop DBSCAN outliers (label `-1`) |
| `assign_outliers` | `bool` | `True` | Re-assign outliers to nearest cluster |
| `auto_methods` | `List[str]` | `["louvain", "hierarchical", "gmm", "density"]` | Methods to try in `auto` mode |
| `stability_n_bootstrap` | `int` | `20` | Bootstrap iterations for ARI stability |

---

## EvaluationConfig

Stage 4: Cluster evaluation and selection.

| Field | Type | Default | Description |
|---|---|---|---|
| `pick_best_method` | `str` | `"overall"` | Selection strategy: `"modularity"`, `"silhouette"`, `"overall"`, `"simon"` |
| `weights` | `Dict[str, float]` | `{"auroc": 0.4, "modularity": 0.2, "silhouette": 0.2, "stability": 0.2}` | Composite score weights (must sum to 1.0) |

---

## SelectionConfig

Stage 5: ML model selection (RF, GBM, SVM, Logistic).

| Field | Type | Default | Description |
|---|---|---|---|
| `outcome_column` | `str` | `"vaxscope_cluster"` | ML target column |
| `partition_split` | `float` | `0.7` | Train fraction (if no CV) |
| `packages` | `List[str]` | `["random_forest", "gradient_boosting", "svm", "logistic"]` | Models to train |
| `training_timeout` | `int` | `360` | Per-model timeout (seconds) |
| `preprocessing` | `List[str]` | `["scale", "center", "median_impute"]` | Pre-ML pipeline |
| `random_state` | `int` | `1337` | Random seed |
| `cv_folds` | `int` | `5` | Cross-validation folds |
| `use_cv` | `bool` | `True` | Use k-fold CV (vs. single split) |
| `bootstrap_ci` | `bool` | `True` | Compute 95% bootstrap CI for AUROC |
| `bootstrap_n` | `int` | `1000` | Bootstrap iterations |

---

## FeatureAnalysisConfig

Stage 6: Statistical tests, SHAP, effect sizes.

| Field | Type | Default | Description |
|---|---|---|---|
| `run_statistical_tests` | `bool` | `True` | Run ANOVA or Kruskal-Wallis |
| `stat_test` | `str` | `"auto"` | Test: `"auto"`, `"anova"`, `"kruskal"` |
| `effect_size` | `bool` | `True` | Compute eta²/epsilon² |
| `run_shap` | `bool` | `True` | Compute SHAP from best ML model |
| `shap_max_samples` | `int` | `200` | Cap samples for SHAP |
| `top_n_features` | `int` | `20` | Top features to return |
| `pairwise_analysis` | `bool` | `True` | Top discriminating features per pair |
| `alpha` | `float` | `0.05` | Significance threshold |
| `run_permutation_test` | `bool` | `False` | Permutation-based null distribution |
| `permutation_n` | `int` | `1000` | Permutation iterations |

---

## LLMConfig

Stage 11: LLM interpretation (OpenAI/DeepSeek).

| Field | Type | Default | Description |
|---|---|---|---|
| `provider` | `str` | `"openai"` | Provider: `"openai"` or `"deepseek"` |
| `model` | `str` | `"gpt-4o"` | Model name (auto-switched for DeepSeek) |
| `api_key` | `Optional[str]` | `None` | API key; falls back to env vars |
| `api_base_url` | `Optional[str]` | `None` | Custom endpoint; auto-set for DeepSeek |
| `max_tokens` | `int` | `4000` | Max response tokens |
| `temperature` | `float` | `0.0` | Sampling temperature (0=deterministic) |
| `language` | `str` | `"English"` | Output language |

**Environment variables:**
- `OPENAI_API_KEY` — OpenAI API key
- `DEEPSEEK_API_KEY` — DeepSeek API key

**Behavior:** If no API key found, pipeline logs a warning and uses template fallback.

---

## ReportConfig

Stage 12: PDF report generation.

| Field | Type | Default | Description |
|---|---|---|---|
| `output_dir` | `str` | `"./vaxscope_reports"` | PDF output directory |
| `filename` | `str` | `"vaxscope_analysis_report"` | Base filename |
| `include_llm_interpretation` | `bool` | `True` | Include LLM section |
| `include_visualizations` | `bool` | `True` | Embed plots |
| `include_statistics` | `bool` | `True` | Include cluster stats |
| `include_cluster_profiles` | `bool` | `True` | Include feature means |
| `include_feature_analysis` | `bool` | `True` | Include feature ranking |
| `include_pipeline_explanation` | `bool` | `True` | Include methodology |
| `title` | `str` | `"VaxScope Immunogenicity Analysis Report"` | Report title |
| `author` | `str` | `"VaxScope Analysis Pipeline"` | Author attribution |
| `institution` | `str` | `""` | Institution name |
| `logo_path` | `Optional[str]` | `None` | Path to logo image |
| `color_theme` | `str` | `"blue"` | Color scheme |

---

## VisualizationConfig

Plot rendering settings.

| Field | Type | Default | Description |
|---|---|---|---|
| `figure_size` | `tuple` | `(12, 8)` | Figure size (inches) |
| `dpi` | `int` | `150` | Image resolution (DPI) |
| `color_palette` | `str` | `"Set2"` | Color palette |
| `theme` | `str` | `"seaborn-v0_8-whitegrid"` | Matplotlib style |
| `point_size` | `float` | `1.5` | Scatter marker size |
| `font_size` | `int` | `12` | Base font size |
| `legend_position` | `str` | `"right"` | Legend placement |
| `aspect_ratio` | `float` | `1.0` | Plot aspect ratio |
| `output_format` | `str` | `"png"` | Saved format |
| `transparent_background` | `bool` | `False` | Transparent background |

---

## ISE Configuration Classes

### OutcomeConfig

Stage 7: Outcome linking.

| Field | Type | Default | Description |
|---|---|---|---|
| `enabled` | `bool` | `True` | Enable Stage 7 |

---

### PanelDiscoveryConfig

Stage 8: Biomarker panel discovery.

| Field | Type | Default | Description |
|---|---|---|---|
| `method` | `str` | `"stability_selection"` | Method: `"stability_selection"` or `"elastic_net"` |
| `max_panel_size` | `int` | `10` | Maximum biomarkers |
| `min_panel_size` | `int` | `2` | Minimum biomarkers |
| `cv_folds` | `int` | `5` | Cross-validation folds |
| `bootstrap_n` | `int` | `1000` | Bootstrap iterations for panel CI |
| `stability_threshold` | `float` | `0.6` | Subsampling selection frequency cutoff |
| `stability_n_iter` | `int` | `100` | LASSO subsampling iterations |
| `use_boruta` | `bool` | `False` | Use Boruta (requires `boruta_py`) |
| `random_state` | `int` | `1337` | Random seed |

---

### ThresholdConfig

Stage 9: Threshold optimization & signature cards.

| Field | Type | Default | Description |
|---|---|---|---|
| `method` | `str` | `"youden"` | Method: `"youden"` or `"cost_sensitive"` |
| `fn_weight` | `float` | `1.0` | FN cost relative to FP |
| `generate_signature_card` | `bool` | `True` | Generate CART decision rules |
| `tree_max_depth` | `int` | `3` | Max tree depth for CART |

---

### CoPConfig

Stage 10: Correlate of Protection assessment.

| Field | Type | Default | Description |
|---|---|---|---|
| `run_mediation` | `bool` | `True` | Run Baron-Kenny mediation (Prentice #3) |
| `mediation_bootstrap_n` | `int` | `1000` | Mediation bootstrap iterations |
| `random_state` | `int` | `1337` | Random seed |

---

## Usage Examples

**Quickstart:**
```python
from vaxscope import VaxScopeConfig, VaxScopePipeline

config = VaxScopeConfig()
pipeline = VaxScopePipeline(config=config)
result = pipeline.run(data)
```

**Customize single option:**
```python
config = VaxScopeConfig()
config.clustering.method = "louvain"
pipeline = VaxScopePipeline(config=config)
```

**Customize multiple:**
```python
config = VaxScopeConfig()
config.clustering.auto_n_clusters = True
config.clustering.target_clusters_range = [2, 10]
config.selection.cv_folds = 10
config.selection.bootstrap_n = 2000
config.panel_discovery.max_panel_size = 15
```

**Load from dict:**
```python
cfg_dict = {
    "clustering": {"method": "hierarchical", "n_clusters": 4},
    "selection": {"cv_folds": 10},
    "report": {"title": "My Custom Report"},
}
config = VaxScopeConfig.from_dict(cfg_dict)
```

**Save to dict:**
```python
config = VaxScopeConfig()
cfg_dict = config.to_dict()
# Modify and reload
cfg_dict["clustering"]["method"] = "gmm"
config2 = VaxScopeConfig.from_dict(cfg_dict)
```

---

See [Pipeline](pipeline.md) for method signatures and [Results](results.md) for output dataclasses.
