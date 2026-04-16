<div align="center">
  <img src="docs/vaxscope-logo.png" alt="VaxScope logo" width="300">

> End-to-end ML framework for vaccine immunogenicity analysis and Correlates of Protection discovery.

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-2563eb.svg?style=flat-square)](https://python.org)
![Pipeline](https://img.shields.io/badge/pipeline-12%20stages-0f766e.svg?style=flat-square)
![LLM](https://img.shields.io/badge/LLM-OpenAI%20%2F%20DeepSeek-f97316.svg?style=flat-square)
![Status](https://img.shields.io/badge/status-Beta-b45309.svg?style=flat-square)
[![License](https://img.shields.io/badge/license-MIT-16a34a.svg?style=flat-square)](LICENSE)

[Quick Start](#quick-start) • [Python API](#python-api) • [Pipeline](#pipeline-architecture) • [Examples](#examples) • [Docs](#documentation)

</div>

<a id="why-vaxscope"></a>
## Why VaxScope

| Common vaccine immunogenicity analysis pain | What VaxScope does instead |
| --- | --- |
| Clustering results have no statistical backing | ML separability (AUROC ± bootstrap CI) + Kruskal-Wallis tests run automatically after every clustering run |
| Going from immune clusters to clinical decision rules requires many disconnected tools | Single pipeline: cluster → panel discovery → threshold optimization → signature card → PDF report |
| Correlates of Protection require manual Prentice criteria checks | Automated mediation analysis + 4-criterion classification built in as stage 10 |
| LLM summaries require custom immunology prompting | Structured scientific prose template with deterministic fallback — no API key needed to get output |
| Reproducibility is hard to guarantee across runs | Fixed `random_state`, pinned dependencies, deterministic LLM at `temperature=0` |

Under the hood, the current codebase includes:

- a 12-stage analysis pipeline from raw immune data to Prentice criteria classification
- four clustering algorithms (Louvain, Hierarchical, GMM, DBSCAN) with bootstrap stability analysis and composite scoring
- ML cluster separability validation with stratified k-fold CV and bootstrap confidence intervals
- non-parametric statistical tests (Kruskal-Wallis + BH correction), SHAP feature importance, and permutation testing
- an Immune Signature Engine (ISE) for outcome linking, stability-selected biomarker panels, Youden threshold optimization, and CoP assessment
- Baron-Kenny mediation analysis for vaccine efficacy explanation
- LLM-powered scientific interpretation via OpenAI or DeepSeek, with structured template fallback
- publication-quality PDF reports and visualization plots

<a id="quick-start"></a>
## Quick Start

### 1. Install

```bash
# Download VaxScope from Github
git clone https://github.com/duongyangyang/vaxscope.git
cd vaxscope

# Core dependencies only
pip install -e .

# Full (recommended) — clustering, SHAP, PDF reports, LLM support
pip install -e ".[full]"
```

### 2. Demo — no data needed

```bash
python examples/vaxscope_demo.py --output-dir ./output
```

Generates synthetic immune-response data, runs Louvain clustering, and saves t-SNE plots. No external files or API keys required.

### 3. Run on your own CSV

```bash
python examples/vaxscope_lite.py \
  --data your_data.csv \
  --output-dir ./output

# Specify feature columns explicitly (otherwise all numeric columns are used)
python examples/vaxscope_lite.py \
  --data your_data.csv \
  --features col1 col2 col3 \
  --grouping-cols subject_id label \
  --output-dir ./output
```

### 4. Full ISE pipeline — clustering through CoP

```bash
python examples/vaxscope_full.py \
  --data your_data.csv \
  --outcome-col protected \
  --treatment-col treatment \
  --output-dir ./output

# With LLM interpretation and PDF report
python examples/vaxscope_full.py \
  --data your_data.csv \
  --outcome-col protected \
  --treatment-col treatment \
  --openai-key sk-... \
  --output-dir ./output
```

Use `--skip ml shap permutation` to disable expensive stages during development.

<a id="python-api"></a>
## Python API

```python
from vaxscope import VaxScopePipeline, VaxScopeConfig

config = VaxScopeConfig()
pipeline = VaxScopePipeline(config=config)

# Core pipeline — stages 1–6
result = pipeline.run(df, run_ml=True, run_feature_analysis=True)

# Full ISE pipeline — stages 1–12
result = pipeline.run(
    df,
    run_ml=True,
    run_feature_analysis=True,
    outcome_column="protected",    # binary or continuous; enables stages 7–10
    treatment_column="treatment",  # optional; enables Prentice criteria 1 and 3
    generate_report=True,
    report_output_dir="./output",
)

# Access results
result.best_cluster        # method, n_clusters, silhouette, stability, composite
result.ml_results          # per-model AUROC ± CV mean/std ± bootstrap CI
result.feature_analysis    # ranked features, effect sizes, SHAP, p-values
result.outcome_analysis    # cluster-outcome table, odds ratios, Cramér's V
result.biomarker_panel     # selected markers, importances, individual/panel AUROCs
result.signature_card      # IF/AND/THEN rules, sensitivity, specificity, PPV, NPV
result.cop_assessment      # Prentice criteria 1–4, classification, mediation %
result.llm_interpretation  # scientific prose summary
```

<a id="pipeline-architecture"></a>
## Pipeline Architecture

```
Input CSV
  ↓
[1] Preprocessing     — imputation, scaling, feature removal (ZV/NZV/corr)
  ↓
[2] Reduction         — t-SNE/UMAP/PCA (visualization only)
  ↓
[3] Clustering        — Louvain / Hierarchical / GMM / DBSCAN (on feature space)
  ↓
[4] Evaluation        — composite score + stability-weighted selection
  ↓
[5] ML Validation     — stratified k-fold CV, AUROC ± bootstrap CI
  ↓
[6] Feature Analysis  — Kruskal-Wallis + effect sizes + SHAP
  ↓
[7] Outcome Linking   — cluster-outcome table, odds ratios, Cramér's V  [ISE]
  ↓
[8] Panel Discovery   — stability selection + forward stepwise AUROC    [ISE]
  ↓
[9] Thresholds        — Youden's J + CART signature cards               [ISE]
  ↓
[10] CoP Assessment   — Prentice criteria + mediation analysis          [ISE]
  ↓
[11] Interpretation   — LLM or template-based scientific prose
  ↓
[12] Reporting        — PDF with pipeline explanation + visualizations
```

Stages 7–10 (ISE) are optional. Omit `outcome_column` to run only stages 1–6.

<a id="what-you-get-today"></a>
## What You Get Today

### Core clustering and evaluation

- four clustering algorithms: Louvain (graph-based), Hierarchical, GMM, DBSCAN
- `method="auto"` tries all methods and selects the best by composite score
- composite score aggregates modularity, silhouette, Davies-Bouldin, Calinski-Harabasz, and bootstrap stability
- stability analysis via bootstrap ARI across configurable resampling iterations

### Statistical analysis

- Kruskal-Wallis H-test with Benjamini-Hochberg FDR correction
- epsilon-squared effect sizes with interpretation tiers
- SHAP feature importance via gradient-boosting models
- permutation test for rigorous null-hypothesis p-values
- ML cluster separability: Random Forest and Gradient Boosting, 5-fold CV, bootstrap CI

### Immune Signature Engine (ISE — stages 7–10)

- per-cluster outcome rates, Fisher exact test, odds ratios with 95% CI, Cramér's V
- stability selection (LASSO subsampling) + forward stepwise AUROC for minimal biomarker panel
- Youden's J threshold optimization; cost-sensitive threshold as alternative
- CART-derived IF/AND/THEN signature cards with sensitivity, specificity, PPV, NPV
- Prentice criteria 1–4 assessment: vaccine → marker, marker → outcome, mediation, full surrogate
- Baron-Kenny mediation analysis with bootstrap CIs, percentage VE explained

### LLM interpretation and reporting

- OpenAI (GPT-4o) and DeepSeek providers; deterministic template fallback with no API key
- structured scientific prose covering clustering rationale, panel composition, and CoP classification
- PDF report: 9-section layout covering all pipeline stages with embedded figures
- visualization plots: t-SNE scatter, cluster heatmap, SHAP summary, AUROC curves, panel bar charts

<a id="examples"></a>
## Examples

| Script | Purpose |
| --- | --- |
| `examples/vaxscope_demo.py` | Synthetic data, Louvain clustering, t-SNE plots — no external files needed |
| `examples/vaxscope_lite.py` | Any CSV → preprocessing → clustering → visualization (stages 1–4) |
| `examples/vaxscope_full.py` | Full ISE pipeline (stages 1–12) with outcome, treatment, LLM, PDF |

## Output Examples

### Outcome Analysis
```
Cluster  n    Positive  Rate    OR      95% CI        p-value
0        70   14        20.0%   1.0     —             —
1        70   46        65.7%   7.67    [3.6, 16.2]   1.2e-08
2        70   64        91.4%   42.3    [14.1, 127]   2.1e-14
```

### Biomarker Panel
```
Biomarker         Importance  Individual AUROC
H1_HAI_FC         0.412       0.83
B_HA_IgA_FC       0.198       0.76
H1_CD8_IFNg_FC    0.153       0.71
──────────────────────────────────────
Panel AUROC: 0.913 [0.87, 0.95]
```

### Immune Signature Card
```
IF   H1_HAI_FC >= 4.0×
AND  B_HA_IgA_FC >= 2.1×
THEN → 87% probability of protection
       Sensitivity: 82%  |  Specificity: 78%
       PPV: 0.81  |  NPV: 0.79
```

### CoP Assessment
```
Classification: RELATIVE CORRELATE OF PROTECTION

Criterion 1 (vaccine → marker):    ✅ p < 0.001
Criterion 2 (marker → outcome):    ✅ AUROC = 0.91
Criterion 3 (marker explains VE):  ⚠ 67% explained
Criterion 4 (full surrogate):      ❌ 12% residual VE
```

## Configuration

All configuration is handled through `VaxScopeConfig` (Python dataclasses, no external config files needed).

| Config class | Key parameters |
|---|---|
| `ClusteringConfig` | `method` (auto/louvain/hierarchical/gmm/density), `target_clusters_range`, `stability_n_bootstrap` |
| `SelectionConfig` | `packages`, `cv_folds`, `use_cv`, `bootstrap_ci`, `bootstrap_n` |
| `FeatureAnalysisConfig` | `run_shap`, `run_permutation_test`, `top_n_features`, `permutation_n` |
| `PanelDiscoveryConfig` | `max_panel_size`, `stability_threshold`, `stability_n_iter` |
| `ThresholdConfig` | `method` (youden/cost_sensitive), `generate_signature_card` |
| `CoPConfig` | `run_mediation`, `mediation_bootstrap_n` |
| `LLMConfig` | `provider` (openai/deepseek), `model`, `temperature`, `api_key` |

See `src/vaxscope/config/settings.py` for all fields and defaults.

## LLM Setup

```bash
# OpenAI
export OPENAI_API_KEY="sk-..."

# DeepSeek (cost-effective alternative)
export DEEPSEEK_API_KEY="ds-..."
```

Without a key, the pipeline uses a deterministic template fallback — all other stages run normally.

## Dependencies

### Core
```
numpy>=1.24, pandas>=2.0, scikit-learn>=1.3, scipy>=1.10
matplotlib>=3.7, seaborn>=0.12
```

### Optional
```
igraph, leidenalg      — Louvain/Leiden clustering
umap-learn             — UMAP reduction
shap                   — SHAP feature importance
reportlab              — PDF report generation
statsmodels            — CoP mediation analysis
openai                 — LLM interpretation
```

Install all optional dependencies: `pip install -e ".[full]"`

## Testing

```bash
# All tests
pytest tests/ -v

# Fast (skip slow integration tests)
pytest tests/ -v -k "not Integration and not PipelineWithOutcome"

# Coverage
pytest tests/ --cov=vaxscope --cov-report=html
```

All **102 tests** pass across unit, integration, and pipeline levels.

## Reproducibility

- **Python:** 3.9–3.12 tested
- **Random seed:** `random_state=1337` by default — all stochastic operations are seeded
- **LLM:** `temperature=0.0` — deterministic output across runs
- **Dependencies:** Pinned in `requirements-lock.txt`

<a id="documentation"></a>
## Documentation

- [Pipeline API](docs/pipeline.md) — `VaxScopePipeline`, `run()` parameters, all 12 stages
- [Configuration](docs/configuration.md) — full reference for all config dataclasses
- [Results](docs/results.md) — `AnalysisResult` and all result dataclass fields
- [Examples](docs/examples.md) — runnable code patterns and common use cases
- [Index](docs/index.md) — overview and quick reference

## Status

The current codebase is best described as:

- already solid on the core clustering pipeline, statistical analysis, and ISE stages — all tested with 102 passing tests
- already usable for end-to-end CoP discovery on any immune response CSV dataset
- still ahead: broader input format support (Excel, AnnData), a web console for interactive exploration, and CI/CD integration for automated report generation

## License

MIT — see [LICENSE](LICENSE).
