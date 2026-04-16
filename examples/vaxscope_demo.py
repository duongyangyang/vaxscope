"""
VaxScope Example 01 — Beginner Quickstart: Simulated Immune Response Data
=========================================================================

This script demonstrates VaxScope's clustering pipeline with *no external
files and no API keys required*.  It generates a synthetic dataset of 150
vaccine-study participants with 12 immunological fold-change features, runs
clustering (Louvain), produces a t-SNE embedding, and saves visualisation
plots to disk.

Intended audience: first-time users who want to see the full pipeline end-to-
end before bringing their own data.

Run:
    python examples/vaxscope_demo.py
    python examples/vaxscope_demo.py --n-samples 300 --output-dir ./out
"""

# ── Standard library ──────────────────────────────────────────────────────────
import argparse
import logging
import sys
from pathlib import Path

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd

# ── VaxScope — fall back to a src-layout import if the package is not
#    installed in editable mode yet (e.g. during development / CI).
try:
    from vaxscope import VaxScopePipeline, VaxScopeConfig
    from vaxscope.visualization import VisualizationEngine
    from vaxscope.core.utils import setup_logging
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from vaxscope import VaxScopePipeline, VaxScopeConfig
    from vaxscope.visualization import VisualizationEngine
    from vaxscope.core.utils import setup_logging

# Silence matplotlib / seaborn chatter — we only want VaxScope messages.
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("seaborn").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

# ── Feature names ─────────────────────────────────────────────────────────────
# 12 fake immune biomarker names that mirror a real influenza vaccine study
# (HAI = hemagglutination inhibition, NA = neuraminidase, IgA = mucosal Ab,
#  CD8 IFNg = cytotoxic T-cell IFN-γ response, FC = fold-change from baseline).
FC_FEATURE_NAMES = [
    "H1_HAI_FC",       # H1N1 hemagglutination inhibition fold-change
    "H3_HAI_FC",       # H3N2 hemagglutination inhibition fold-change
    "B_HAI_FC",        # Influenza-B HAI fold-change
    "H1N1_NA_FC",      # H1N1 neuraminidase inhibition fold-change
    "B_HA_IgA_FC",     # Influenza-B HA IgA fold-change
    "H3_HA_IgA_FC",    # H3N2 HA IgA fold-change
    "B_NA_IgA_FC",     # Influenza-B NA IgA fold-change
    "H3_NA_IgA_FC",    # H3N2 NA IgA fold-change
    "H1_CD8_IFNg_FC",  # H1N1 CD8+ T-cell IFN-γ fold-change
    "H3_CD8_IFNg_FC",  # H3N2 CD8+ T-cell IFN-γ fold-change
    "HAB_CD8_IFNg_FC", # H3N2+B cross-reactive CD8 response fold-change
    "cH6_FC",          # chimeric H6 HA stalk antibody fold-change
]


# ── Synthetic data generator ──────────────────────────────────────────────────

def generate_synthetic_data(
    n_samples: int = 150,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Create a synthetic immune-response dataset with three separable clusters.

    Each cluster represents a distinct biological response phenotype:
      * Cluster 0 — "High responders":  strong HAI + IgA increases
      * Cluster 1 — "Low responders":   near-baseline responses across all arms
      * Cluster 2 — "Mixed responders": elevated CD8 T-cell responses, moderate HAI

    Parameters
    ----------
    n_samples : int
        Total number of simulated participants.
    random_state : int
        NumPy random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Shape (n_samples, 13) — 12 fold-change features + a 'true_cluster' label
        column that lets you verify the algorithm recovered the ground truth.
    """
    np.random.seed(random_state)
    n_clusters = 3
    n_per_cluster = n_samples // n_clusters  # samples per group (may be unequal at edges)

    # Each row is the *centre* of a Gaussian for one cluster.
    # These values are fold-changes (>1 = up from baseline).
    cluster_centers = [
        # High responders — strong antibody AND T-cell signals
        [2.5, 3.0, 1.2, 4.0, 1.5, 2.0, 3.5, 1.0, 2.8, 1.3, 3.2, 2.1],
        # Low responders — modest increases close to 1× baseline
        [1.2, 1.4, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.2, 1.1, 1.4, 1.0],
        # Mixed responders — elevated T-cell arm, moderate HA titers
        [4.5, 2.0, 3.5, 2.5, 5.0, 1.8, 4.2, 3.0, 5.5, 2.5, 3.0, 4.0],
    ]

    dfs = []
    for i, center in enumerate(cluster_centers):
        # Covariance = identity * 0.4 so clusters are well-separated but
        # still have realistic within-group noise.
        cov = np.eye(len(center)) * 0.4
        samples = np.random.multivariate_normal(center, cov, n_per_cluster)
        # Fold-changes are always positive — clip negatives that stray below 0.
        samples = np.abs(samples)
        df_c = pd.DataFrame(samples, columns=FC_FEATURE_NAMES)
        df_c["true_cluster"] = i  # ground-truth label for later validation
        dfs.append(df_c)

    df = pd.concat(dfs, ignore_index=True)
    # Shuffle so cluster identity is not encoded in row order.
    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return df


# ── Results printer ───────────────────────────────────────────────────────────

def print_results(result) -> None:
    """
    Print a human-readable summary of the VaxScope clustering results.

    Covers:
    - Number of clusters found and cluster sizes
    - Silhouette score (how compact / separated the clusters are; higher is better)
    - Stability score (bootstrap ARI; how reproducible the clustering is; higher = more stable)
    - Top discriminating features by effect size (when feature_analysis ran)
    """
    print("\n" + "=" * 60)
    print("=== VaxScope Clustering Results ===")
    print("=" * 60)

    best = result.best_cluster
    if best is None:
        print("  No clustering result available.")
        return

    print(f"\n  Clustering method : {best.method_display_name}")
    print(f"  Clusters found    : {best.n_clusters}")

    # Silhouette score: -1 (worst) to +1 (best). >0.5 is considered good.
    if best.silhouette_score is not None:
        print(f"  Silhouette score  : {best.silhouette_score:.4f}")
    else:
        print("  Silhouette score  : N/A")

    # Stability (bootstrap ARI): 0 (random) to 1 (perfectly reproducible).
    if best.stability_score is not None:
        print(f"  Stability (ARI)   : {best.stability_score:.4f}")
    else:
        print("  Stability (ARI)   : N/A")

    # Per-cluster sample counts.
    print("\n  Cluster sizes:")
    if best.cluster_sizes:
        for label, count in sorted(best.cluster_sizes.items()):
            tag = " (outliers)" if label == -1 else ""
            print(f"    Cluster {label}{tag}: {count} samples")
    else:
        print("    (not available)")

    # Feature analysis — only printed when run_feature_analysis=True.
    if result.feature_analysis is not None:
        fa = result.feature_analysis
        print(
            f"\n  Feature analysis  : {fa.n_significant}/{fa.total_features_tested}"
            " features significant (BH-corrected)"
        )
        if fa.feature_ranking is not None and not fa.feature_ranking.empty:
            print("\n  Top features by effect size:")
            top = fa.feature_ranking.head(5)
            for _, row in top.iterrows():
                effect = row.get("effect_size", float("nan"))
                p_adj = row.get("p_adjusted", float("nan"))
                feat = row.get("feature", "?")
                print(f"    {feat:<25}  effect={effect:.4f}  p_adj={p_adj:.2e}")

    print("\n" + "=" * 60)


# ── Main entry point ──────────────────────────────────────────────────────────

def main() -> None:
    """
    End-to-end demo: generate data → configure pipeline → cluster → visualise.
    """
    # Set up VaxScope logging first, before any log statements
    setup_logging(verbose=True)

    # ── 1. Parse command-line arguments ──────────────────────────────────────
    parser = argparse.ArgumentParser(
        description="VaxScope beginner demo — synthetic immune data, no API keys needed",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        default="/tmp/vaxscope_demo",
        help="Directory where plot images will be saved",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=150,
        help="Number of synthetic participants to generate",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for data generation and the pipeline",
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        default=[],
        metavar="TARGET",
        help="Skip clustering methods or pipeline stages. "
             "Methods: louvain, hierarchical, gmm, density. "
             "Stages: ml, feature_analysis, shap, permutation, interpretation, report.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 2. Generate synthetic data ────────────────────────────────────────────
    logger.info("Generating synthetic immune-response data …")
    df = generate_synthetic_data(
        n_samples=args.n_samples,
        random_state=args.seed,
    )
    # Select only the feature columns — the pipeline should discover the clusters,
    # not be given the ground-truth 'true_cluster' label we added for reference.
    feature_df = df[FC_FEATURE_NAMES]
    logger.info("Generated synthetic data: immune-response (%d samples × %d features)", *feature_df.shape)

    # ── 3. Configure VaxScope ─────────────────────────────────────────────────
    # We keep the config minimal for a beginner demo:
    #   • Only Louvain clustering (fastest, good for small-to-medium N)
    #   • t-SNE for visualization (low perplexity/iter for small dataset)
    #   • Simple preprocessing: impute missing values, centre, scale
    #   • LLM disabled (no API key needed)
    logger.info("Building VaxScope configuration …")
    config = VaxScopeConfig()

    # Clustering: use Louvain with a narrow k range so the demo runs fast.
    config.clustering.method = "louvain"
    config.clustering.target_clusters_range = [2, 5]
    config.clustering.stability_n_bootstrap = 15  # fewer bootstraps → faster

    # Reduction: lower perplexity and iteration count are appropriate for
    # n=150.  The default (perplexity=50, 700 iter) is tuned for larger sets.
    config.reduction.perplexity = 15.0
    config.reduction.max_iter = 500

    # Preprocessing: impute any missing values with median, then standardise.
    config.preprocessing.methods = ["median_impute", "scale", "center"]

    config.verbose = True
    config.random_state = args.seed

    # Disable LLM — no API key required for this demo.
    config.llm.api_key = None

    # ── 4. Run the pipeline ───────────────────────────────────────────────────
    # We skip ML validation and feature analysis to keep this demo focused on
    # the core unsupervised clustering workflow and keep runtime short.
    logger.info("Initialising VaxScope pipeline …")
    pipeline = VaxScopePipeline(config=config, verbose=True)

    # ── Apply --skip ─────────────────────────────────────────────────────────
    CLUSTERING_METHODS = {"louvain", "hierarchical", "gmm", "density", "dbscan"}
    STAGE_ALIASES = {"llm": "interpretation", "pdf": "report", "dbscan": "density"}
    skips = {STAGE_ALIASES.get(s, s) for s in args.skip}

    for method in CLUSTERING_METHODS & skips:
        if method in config.clustering.auto_methods:
            config.clustering.auto_methods.remove(method)
            logger.info(f"--skip: removed '{method}' from clustering methods")

    if "shap" in skips:
        config.feature_analysis.run_shap = False
        logger.info("--skip: disabled SHAP")
    if "permutation" in skips:
        config.feature_analysis.run_permutation_test = False
        logger.info("--skip: disabled permutation tests")

    skip_ml = "ml" in skips
    skip_fa = "feature_analysis" in skips

    logger.info("Running pipeline (clustering only — ML and feature analysis skipped) …")
    result = pipeline.run(
        feature_df,
        run_ml=False,
        run_feature_analysis=False,
        run_interpretation=False,  # no LLM key
    )

    # ── 5. Print results ──────────────────────────────────────────────────────
    print_results(result)

    # ── 6. Save visualisation plots ───────────────────────────────────────────
    # VisualizationEngine.generate_all() tries every plot type and silently
    # skips any that require data we didn't produce (e.g. AUROC without ML).
    logger.info("Generating visualisation plots …")
    viz = VisualizationEngine(config=config.visualization)
    plots = viz.generate_all(result, output_dir=str(output_dir))

    if plots:
        print(f"\n  Plots saved ({len(plots)}):")
        for name, path in plots.items():
            print(f"    {name:<20} → {path}")
    else:
        logger.warning("No plots were generated — check that matplotlib is installed.")

    print(f"\nDone! Plots saved to: {output_dir}\n")


if __name__ == "__main__":
    main()
