# VaxScopePipeline API

The `VaxScopePipeline` class orchestrates the complete 12-stage analysis pipeline.

## Table of Contents

1. [Initialization](#initialization)
2. [Main Method: run()](#main-method-run)
3. [Report Generation](#report-generation)
4. [Visualization](#visualization)
5. [Pipeline Stages](#pipeline-stages)

---

## Initialization

### `__init__`

```python
def __init__(self, config: Optional[VaxScopeConfig] = None, verbose: bool = True)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `config` | `Optional[VaxScopeConfig]` | `None` | Configuration object; uses `VaxScopeConfig()` defaults if `None` |
| `verbose` | `bool` | `True` | Enable detailed logging output |

**Example:**
```python
from vaxscope import VaxScopePipeline, VaxScopeConfig

# Use defaults
pipeline = VaxScopePipeline()

# Custom config
config = VaxScopeConfig()
config.clustering.method = "louvain"
config.selection.cv_folds = 10
pipeline = VaxScopePipeline(config=config, verbose=True)
```

---

## Main Method: run()

### Signature

```python
def run(
    self,
    data: pd.DataFrame,
    run_ml: bool = True,
    run_feature_analysis: bool = True,
    run_interpretation: bool = True,
    generate_report: bool = False,
    report_output_dir: Optional[str] = None,
    outcome_column: Optional[str] = None,
    treatment_column: Optional[str] = None,
) -> AnalysisResult
```

### Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `data` | `pd.DataFrame` | required | Input immunogenicity data; rows=samples, columns=features+metadata |
| `run_ml` | `bool` | `True` | Enable Stage 5: ML model selection (cluster separability validation) |
| `run_feature_analysis` | `bool` | `True` | Enable Stage 6: statistical tests + SHAP feature importance |
| `run_interpretation` | `bool` | `True` | Enable Stage 11: LLM narrative interpretation (or template fallback) |
| `generate_report` | `bool` | `False` | Generate PDF report (Stage 12) inline during `run()` |
| `report_output_dir` | `Optional[str]` | `None` | PDF output directory; ignored if `generate_report=False` |
| `outcome_column` | `Optional[str]` | `None` | Binary/continuous outcome column; enables ISE stages 7-10 |
| `treatment_column` | `Optional[str]` | `None` | Treatment/vaccine group column; enables Prentice criteria 1 + 3 |

### Returns

**`AnalysisResult`** ‚Ä? Complete analysis output with:
- Clustering results and best cluster
- ML model results and best model
- Feature analysis (statistical tests, SHAP)
- ISE results (if `outcome_column` provided): outcome linking, biomarker panel, signature card, CoP assessment
- LLM interpretation and cluster profiles
- Pipeline log and warnings

### ISE Conditional Execution

**Important:** Stages 7 (Outcome Linking), 8 (Panel Discovery), 9 (Threshold Optimization), and 10 (CoP Assessment) **only run when:**
1. `outcome_column` is provided
2. `outcome_column` resolves to a valid column in `data`

If either condition is false, all ISE result fields in `AnalysisResult` remain `None`, and the pipeline runs as stages 1-6 + 11-12 (equivalent to v5.x behavior).

### Examples

**Mode 1: Core pipeline (stages 1-6)**
```python
pipeline = VaxScopePipeline()
result = pipeline.run(df)
```

**Mode 2: With ML + features**
```python
result = pipeline.run(df, run_ml=True, run_feature_analysis=True)
```

**Mode 3: Full ISE pipeline**
```python
result = pipeline.run(
    df,
    run_ml=True,
    run_feature_analysis=True,
    outcome_column="protected",        # binary: 0/1
    treatment_column="treatment",      # optional
)
# ISE results now available in result.outcome_analysis, result.biomarker_panel, etc.
```

**Mode 4: With inline PDF**
```python
result = pipeline.run(
    df,
    outcome_column="protected",
    generate_report=True,
    report_output_dir="./reports",
)
# PDF automatically saved to ./reports/vaxscope_analysis_report.pdf
```

---

## Report Generation

### `generate_report()`

```python
def generate_report(
    self,
    result: AnalysisResult,
    output_dir: Optional[str] = None,
    output_path: Optional[str] = None,
) -> str
```

Generate a 9-section publication-quality PDF report.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `result` | `AnalysisResult` | required | Completed result from `run()` |
| `output_dir` | `Optional[str]` | `None` | Override `ReportConfig.output_dir` |
| `output_path` | `Optional[str]` | `None` | Full output path (takes precedence over `output_dir`) |

**Returns:** `str` ‚Ä? absolute path to generated PDF

**Report sections:**
1. Title page + study metadata
2. Cluster summary table + t-SNE embedding
3. ML validation results (per-model AUROC + CI)
4. Feature analysis (statistical tests, top features, SHAP)
5. Cluster profiles (mean ¬± std per cluster)
6. ISE results (if available): outcome linking, panel biomarkers, signature card, CoP classification
7. LLM interpretation (or template fallback)
8. Pipeline explanation (methodology for each stage)
9. Appendix (validation caveats, configuration summary)

**Example:**
```python
pdf_path = pipeline.generate_report(result, output_dir="./output")
print(f"Report saved: {pdf_path}")
```

---

## Visualization

### `generate_visualizations()`

```python
def generate_visualizations(self, result: AnalysisResult, output_dir: str) -> Dict[str, str]
```

Generate all analysis plots (PNG files) to disk.

| Parameter | Type | Description |
|---|---|---|
| `result` | `AnalysisResult` | Completed result from `run()` |
| `output_dir` | `str` | Directory where plot files are saved |

**Returns:** `Dict[str, str]` ‚Ä? mapping of plot name ‚Ü? file path

**Plots generated:**
- `embedding` ‚Ä? t-SNE/UMAP scatter colored by cluster (always)
- `feature_distributions` ‚Ä? violin/box plots per cluster (always)
- `cluster_heatmap` ‚Ä? z-scored feature means (always)
- `cluster_composition` ‚Ä? bar chart of cluster sizes (always)
- `correlation_matrix` ‚Ä? Pearson heatmap (always)
- `auroc_comparison` ‚Ä? AUROC bars per model (if ML results)
- `feature_importance` ‚Ä? importance bars (if ML has importances)
- `confusion_matrix` ‚Ä? raw + normalized (if ML results)
- `outcome_analysis` ‚Ä? outcome rate per cluster + odds ratio (if ISE)
- `biomarker_panel` ‚Ä? individual AUROC + stepwise curve (if ISE)
- `signature_card` ‚Ä? IF/THEN rules + metrics (if ISE)
- `cop_assessment` ‚Ä? Prentice criteria table (if ISE)

**Note:** Plots for unavailable data are silently skipped (e.g., if ISE stages didn't run).

**Example:**
```python
plots = pipeline.generate_visualizations(result, output_dir="./plots")
for name, path in plots.items():
    print(f"{name}: {path}")
```

---

## Pipeline Stages

Complete 12-stage orchestration:

| Stage | Name | Module | Input | Output | Purpose |
|-------|------|--------|-------|--------|---------|
| 1 | Preprocessing | `stages/preprocessing` | DataFrame | scaled/imputed DataFrame | Imputation, outlier removal, scaling |
| 2 | Dimensionality Reduction | `stages/reduction` | preprocessed data | t-SNE/UMAP/PCA embedding | 2D visualization (not used for clustering) |
| 3 | Clustering | `stages/clustering` | feature-space data | cluster labels + scores | Louvain / Hierarchical / GMM / DBSCAN on feature space |
| 4 | Evaluation | `stages/evaluation` | all cluster results | best cluster + composite score | Ranks clustering results; selects best |
| 5 | ML Selection | `stages/selection` | cluster labels + features | trained models, AUROC | Trains RF/GBM/SVM/Logistic; validates on cluster separability |
| 6 | Feature Analysis | `stages/feature_analysis` | features + clusters | test results, SHAP | Kruskal-Wallis + BH + effect sizes + SHAP |
| 7 | Outcome Linking | `stages/outcome` | clusters + outcome | odds ratios, Cram√©r's V | **[ISE]** Cluster-outcome association |
| 8 | Panel Discovery | `stages/panel` | features + outcome | selected biomarkers | **[ISE]** Stability selection + forward stepwise AUROC |
| 9 | Threshold Opt. | `stages/panel` | panel + outcome | thresholds, rules | **[ISE]** Youden's J + CART signature card |
| 10 | CoP Assessment | `stages/outcome` | panel + outcome + treatment | Prentice criteria | **[ISE]** Mediation analysis + classification |
| 11 | LLM Interpretation | `stages/interpretation` | all results | markdown text | OpenAI/DeepSeek (or template) |
| 12 | PDF Report | `utils/report_generator` | all results + plots | PDF file | 9-section publication report |

**[ISE]** = ImmuneSignatureEngine: stages 7-10 run only when `outcome_column` is provided.

---

## Error Handling

- **PreprocessingError**: invalid preprocessing settings or missing columns
- **ClusteringError**: clustering failed or no valid clusters found
- **MLError**: model training timeout or insufficient data
- **ISEError**: outcome/panel/CoP stages failed (non-fatal; continues with warnings)

Non-fatal errors are logged as warnings in `AnalysisResult.warnings` and do not halt the pipeline.
