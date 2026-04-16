# VaxScope Usage Examples

This page walks through three runnable examples, from beginner to advanced.

## Table of Contents

1. [Example 1: Quickstart (Simulated Data)](#example-1-quickstart-simulated-data)
2. [Example 2: Clustering + ML](#example-2-clustering--ml)
3. [Example 3: Full CoP Analysis](#example-3-full-cop-analysis)
4. [Common Patterns](#common-patterns)

---

## Example 1: Quickstart (Simulated Data)

**File:** `examples/01_demo_simulated.py`

**Complexity:** Beginner  
**Data:** Synthetic immune biomarkers (no external file needed)  
**Output:** Clustering results, t-SNE plots, feature distributions

**Purpose:** See the full pipeline end-to-end with zero setup.

### Run it

```bash
python examples/01_demo_simulated.py --output-dir ./output
```

### Code

```python
import numpy as np
import pandas as pd
from vaxscope import VaxScopePipeline, VaxScopeConfig

# Generate synthetic 150×12 immune response dataset
n_samples = 150
n_features = 12
data = pd.DataFrame(
    np.random.randn(n_samples, n_features),
    columns=[f"biomarker_{i}" for i in range(n_features)]
)

# Create and run pipeline
config = VaxScopeConfig()
pipeline = VaxScopePipeline(config=config, verbose=True)

# Stages 1-6: clustering + ML + features (no ISE)
result = pipeline.run(
    data,
    run_ml=True,
    run_feature_analysis=True,
)

# Access results
print(f"Clusters: {result.best_cluster.n_clusters}")
print(f"Top features: {result.feature_analysis.feature_ranking.head()}")

# Generate plots
plots = pipeline.generate_visualizations(result, output_dir="./output")
```

### Output

```
cluster_assignments.csv      ← cluster labels per sample
*.png                       ← 5 plots (embedding, heatmap, distributions, etc.)
```

---

## Example 2: Clustering + ML

**File:** `examples/02_laiv_clustering.py`

**Complexity:** Intermediate  
**Data:** Real influenza vaccine trial (LAIV_Integrated_Dataset.csv, 244 samples)  
**Features:** 26 fold-change biomarkers (HAI, IgA, CD8 T-cell, etc.)  
**Output:** ML results, top features (SHAP), cluster profiles

**Purpose:** Discover immune response subtypes and validate ML separability.

### Run it

```bash
# Requires the LAIV dataset in your working directory
python examples/02_laiv_clustering.py --data LAIV_Integrated_Dataset.csv --output-dir ./results

# Or with LLM interpretation
python examples/02_laiv_clustering.py --data LAIV_Integrated_Dataset.csv --openai-key sk-...
```

### Code

```python
import pandas as pd
from vaxscope import VaxScopePipeline, VaxScopeConfig
from vaxscope.config.settings import ClusteringConfig, SelectionConfig, LLMConfig

# Load data
df = pd.read_csv("LAIV_Integrated_Dataset.csv")

# Define feature columns (26 immune biomarkers)
feature_cols = [
    "H1_HAI_FC", "H3_HAI_FC", "B_HAI_FC",
    "H1_CD8_IFNg_FC", "H3_CD8_IFNg_FC",
    # ... (20 more)
]

# Extract features + grouping vars
data = df[feature_cols + ["subject_ID", "year"]].copy()

# Customize config
config = VaxScopeConfig()
config.clustering.method = "auto"            # Try all methods, pick best
config.clustering.auto_n_clusters = True     # Auto-detect k
config.selection.cv_folds = 5                # 5-fold CV for ML
config.preprocessing.grouping_variables = ["subject_ID", "year"]

# Run pipeline (stages 1-6)
pipeline = VaxScopePipeline(config=config)
result = pipeline.run(df, run_ml=True, run_feature_analysis=True)

# Access results
best_cluster = result.best_cluster
print(f"Best method: {best_cluster.method_display_name}")
print(f"Clusters: {best_cluster.n_clusters}")
print(f"Stability: {best_cluster.stability_score:.3f}")

# ML results
best_ml = result.best_ml_model
print(f"Best model: {best_ml.model_name}")
print(f"AUROC: {best_ml.auroc:.3f} [{best_ml.auroc_ci_lower:.3f}, {best_ml.auroc_ci_upper:.3f}]")
print(f"CV mean: {best_ml.cv_mean:.3f} ± {best_ml.cv_std:.3f}")

# Feature analysis
fa = result.feature_analysis
print(f"\nTop 5 features by effect size:")
print(fa.feature_ranking.head())
```

### Output

```
cluster_assignments.csv      ← cluster labels
biomarker_panel.csv         ← (empty if no ISE)
*.png                       ← 8+ plots including AUROC comparison
vaxscope_interpretation.txt ← LLM narrative (if API key provided)
```

---

## Example 3: Full CoP Analysis

**File:** `examples/03_laiv_full_cop_analysis.py`

**Complexity:** Advanced  
**Data:** LAIV trial with binary outcome (seroconversion responder status)  
**Pipeline:** All 12 stages including ISE (stages 7-10)  
**Output:** Biomarker panel, immune signature card, Prentice criteria, PDF report

**Purpose:** Discover correlates of protection end-to-end.

### Run it

```bash
# Full ISE pipeline (stages 1-12)
python examples/03_laiv_full_cop_analysis.py \
    --data LAIV_Integrated_Dataset.csv \
    --output-dir ./cop_results

# With LLM interpretation and inline report generation
python examples/03_laiv_full_cop_analysis.py \
    --data LAIV_Integrated_Dataset.csv \
    --openai-key sk-... \
    --generate-report
```

### Code

```python
import pandas as pd
from vaxscope import VaxScopePipeline, VaxScopeConfig
from vaxscope.config.settings import (
    PanelDiscoveryConfig, ThresholdConfig, CoPConfig, LLMConfig
)

# Load data with outcome
df = pd.read_csv("LAIV_Integrated_Dataset.csv")

# Feature cols (26 biomarkers)
feature_cols = [...]  # same as Example 2

# ISE-specific config
config = VaxScopeConfig()
config.clustering.method = "auto"
config.selection.cv_folds = 5

# ISE config: panel discovery
config.panel_discovery.method = "stability_selection"
config.panel_discovery.max_panel_size = 10
config.panel_discovery.stability_threshold = 0.6

# ISE config: threshold optimization
config.threshold.method = "youden"
config.threshold.generate_signature_card = True

# ISE config: CoP assessment
config.cop.run_mediation = True

# LLM config (optional)
config.llm.provider = "openai"  # or "deepseek"
config.llm.model = "gpt-4o"
# API key auto-loaded from OPENAI_API_KEY env var

# Run FULL pipeline with ISE
pipeline = VaxScopePipeline(config=config)
result = pipeline.run(
    df[feature_cols],
    run_ml=True,
    run_feature_analysis=True,
    outcome_column="max_HAI_responder",  # binary: 0/1
    treatment_column="year",              # enables Prentice criterion 1 + 3
    run_interpretation=True,
    generate_report=True,
    report_output_dir="./cop_results",
)

# ─────────────────────────────────────────────────────────────────
# ISE RESULTS (Stages 7-10)
# ─────────────────────────────────────────────────────────────────

# Stage 7: Outcome Linking
oa = result.outcome_analysis
print(f"Outcome analysis: {oa.test_name} p={oa.p_value:.2e}")
print(oa.cluster_outcome_table)

# Stage 8-9: Biomarker Panel
bp = result.biomarker_panel
print(f"\nPanel biomarkers ({len(bp.selected_biomarkers)}):")
for marker in bp.selected_biomarkers:
    print(f"  {marker}: AUROC={bp.individual_aurocs[marker]:.3f}")
print(f"Panel AUROC: {bp.panel_auroc:.3f} [{bp.panel_auroc_ci[0]:.3f}, {bp.panel_auroc_ci[1]:.3f}]")

# Stage 9: Signature Card
sc = result.signature_card
print(f"\nSignature Card ({len(sc.rules)} rules):")
for rule in sc.rules:
    print(f"  {rule}")
print(f"Sensitivity: {sc.sensitivity:.1%}, Specificity: {sc.specificity:.1%}")
print(f"PPV: {sc.ppv:.1%}, NPV: {sc.npv:.1%}")

# Stage 10: CoP Assessment
cop = result.cop_assessment
print(f"\nCoP Classification: {cop.classification}")
print(f"  Criterion 1 (vaccine → marker): {'✅' if cop.criterion_1_met else '❌'}")
print(f"  Criterion 2 (marker → outcome): {'✅' if cop.criterion_2_met else '❌'}")
print(f"  Criterion 3 (mediation): {'✅' if cop.criterion_3_met else '⚠️' if cop.criterion_3_met is None else '❌'}")
print(f"  Criterion 4 (full surrogate): {'✅' if cop.criterion_4_met else '❌'}")
print(f"VE explained: {cop.ve_explained_proportion:.1%}")

# ─────────────────────────────────────────────────────────────────
# PIPELINE LOGS
# ─────────────────────────────────────────────────────────────────
print(f"\nPipeline log ({len(result.pipeline_log)} entries):")
for entry in result.pipeline_log:
    print(f"  ✓ {entry}")

if result.warnings:
    print(f"\nWarnings ({len(result.warnings)}):")
    for warning in result.warnings:
        print(f"  ! {warning}")
```

### Output

```
vaxscope_analysis_report.pdf     ← 9-section publication PDF
cluster_assignments.csv          ← cluster labels
biomarker_panel.csv             ← minimal panel + thresholds
cop_assessment.csv              ← Prentice criteria results
signature_card.csv              ← decision rules + metrics
vaxscope_interpretation.txt     ← LLM narrative
*.png                           ← 12+ plots including CoP results
```

---

## Common Patterns

### Custom Configuration

```python
from vaxscope import VaxScopeConfig
from vaxscope.config.settings import ClusteringConfig, SelectionConfig

# Load from dict
config_dict = {
    "clustering": {"method": "louvain", "target_clusters_range": [2, 8]},
    "selection": {"cv_folds": 10, "bootstrap_n": 2000},
}
config = VaxScopeConfig.from_dict(config_dict)

# Modify nested configs
config.clustering.resolution_increments = [0.1, 0.3, 0.5]
config.preprocessing.excluded_columns = ["subject_ID", "study_site"]

# Save to dict
saved = config.to_dict()
```

### Accessing Results

```python
result = pipeline.run(data, outcome_column="protected")

# Clustering results
print(f"Best: {result.best_cluster.method_display_name}")
print(f"Clusters: {result.best_cluster.n_clusters}")
print(f"Cluster sizes: {result.best_cluster.cluster_sizes}")

# ML results (all models, best first)
for model in result.ml_results:
    print(f"{model.model_name}: AUROC={model.auroc:.3f}")

# Feature analysis
print(f"Significant features: {result.feature_analysis.n_significant}")
print(result.feature_analysis.feature_ranking)

# ISE (if outcome_column provided)
if result.outcome_analysis:
    print(result.outcome_analysis.cluster_outcome_table)

if result.biomarker_panel:
    print(f"Panel: {result.biomarker_panel.selected_biomarkers}")

if result.cop_assessment:
    print(f"Classification: {result.cop_assessment.classification}")
```

### Handling Missing LLM Key

```python
result = pipeline.run(data, run_interpretation=True)

# If no API key set, falls back to template
if result.llm_interpretation:
    print("LLM interpretation available")
    print(result.llm_interpretation)
else:
    print("No LLM key; using template fallback")
```

### Generating Visualizations Separately

```python
# Run analysis
result = pipeline.run(data)

# Generate plots later
plots = pipeline.generate_visualizations(result, output_dir="./plots")

# Generate report later
pdf = pipeline.generate_report(result, output_dir="./reports")
```

---

**See [Configuration](configuration.md) and [Results](results.md) for full API documentation.**
