# VaxScope API Reference

**VaxScope** is a Python framework for end-to-end vaccine immunogenicity analysis with Correlates of Protection (CoP) discovery. It orchestrates a 12-stage pipeline: from raw immune data through unsupervised clustering, ML validation, and statistical feature analysis, to biomarker panel discovery, threshold optimization, and Prentice criteria assessment.

## Installation

```bash
# Core dependencies
pip install -e .

# Full (recommended) — clustering, SHAP, PDF reports, LLM
pip install -e ".[full]"
```

## Documentation

| Page | Purpose |
|------|---------|
| **[Pipeline](pipeline.md)** | VaxScopePipeline class and 12-stage orchestration |
| **[Configuration](configuration.md)** | All configuration dataclasses (VaxScopeConfig, PreprocessingConfig, etc.) |
| **[Results](results.md)** | All output dataclasses (AnalysisResult, ClusterResult, etc.) |
| **[Examples](examples.md)** | 3 runnable code examples (demo, clustering, full CoP) |

## Quick Start

```python
from vaxscope import VaxScopePipeline
import pandas as pd

# Load data
df = pd.read_csv("your_data.csv")

# Create and run pipeline
pipeline = VaxScopePipeline()
result = pipeline.run(df, outcome_column="protected")

# Generate report
pdf = pipeline.generate_report(result, output_dir="./reports")
```

## Core Classes

- **`VaxScopePipeline`** — main orchestrator; call `.run()` with your data
- **`VaxScopeConfig`** — configuration for all 12 stages; nested dataclass hierarchy
- **`AnalysisResult`** — output container with clustering, ML, features, ISE results, logs

## Key Concepts

- **12-stage pipeline**: Preprocessing → Reduction → Clustering → Evaluation → ML → Features → (ISE 7-10) → LLM → Report
- **ISE stages (7-10)**: Outcome Linking → Panel Discovery → Thresholds → CoP Assessment; only run if `outcome_column` is provided
- **Feature space clustering**: Clustering always runs on feature space (PCA if >50 features), NOT t-SNE embeddings
- **Reproducibility**: all stochastic operations seeded (default `random_state=1337`); LLM deterministic (temperature=0.0)
- **Validation caveats**: circular validation and double-dipping automatically disclosed in results

---

See each page for full API documentation.
