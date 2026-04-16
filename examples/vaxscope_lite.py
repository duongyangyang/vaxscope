"""
VaxScope Example 2 — Quick Pipeline
=====================================
Load any CSV → preprocess → cluster → visualize.

Usage:
  python examples/vaxscope_lite.py --data path/to/data.csv
  python examples/vaxscope_lite.py --data data.csv --features col1 col2 col3
  python examples/vaxscope_lite.py --data data.csv --grouping-cols subject_id label
  python examples/vaxscope_lite.py --data data.csv --method louvain --output-dir ./out
"""

import argparse
import logging
import sys
from pathlib import Path

try:
    from vaxscope import VaxScopePipeline, VaxScopeConfig
    from vaxscope.visualization import VisualizationEngine
    from vaxscope.core.utils import setup_logging
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    from vaxscope import VaxScopePipeline, VaxScopeConfig
    from vaxscope.visualization import VisualizationEngine
    from vaxscope.core.utils import setup_logging

import pandas as pd

# Silence matplotlib / seaborn chatter
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("seaborn").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def get_feature_columns(df: pd.DataFrame, feature_args: list, exclude: list) -> list:
    """Return feature column names: explicit list or all numeric columns minus exclusions."""
    if feature_args:
        missing = [c for c in feature_args if c not in df.columns]
        if missing:
            print(f"[ERROR] Feature columns not found: {missing}")
            sys.exit(1)
        return feature_args
    exclude_set = set(exclude)
    features = [c for c in df.columns
                if pd.api.types.is_numeric_dtype(df[c]) and c not in exclude_set]
    if not features:
        print("[ERROR] No numeric feature columns found. Use --features to specify them.")
        sys.exit(1)
    logger.info("Auto-detected %d numeric feature columns", len(features))
    return features


def print_results(result) -> None:
    best = result.best_cluster
    if best is None:
        print("\n[WARNING] No clustering result.")
        return
    print("\n=== Clustering Results ===")
    print(f"Method    : {best.method_display_name}")
    print(f"Clusters  : {best.n_clusters}")
    if best.silhouette_score is not None:
        print(f"Silhouette: {best.silhouette_score:.4f}")
    if best.stability_score is not None:
        print(f"Stability : {best.stability_score:.4f}")
    if best.cluster_sizes:
        print("\nCluster sizes:")
        for cid, n in sorted(best.cluster_sizes.items()):
            print(f"  Cluster {cid}: {n}")


def main() -> None:
    # Set up VaxScope logging with proper format
    setup_logging(verbose=True)

    parser = argparse.ArgumentParser(
        description="VaxScope quick pipeline — clustering and visualization for any CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", required=True, help="Path to input CSV file")
    parser.add_argument("--features", nargs="+", default=[], metavar="COL",
                        help="Feature columns to use (default: all numeric columns)")
    parser.add_argument("--grouping-cols", nargs="+", default=[], metavar="COL",
                        help="Non-feature columns to keep (IDs, labels, etc.)")
    parser.add_argument("--output-dir", default="./vaxscope_results",
                        help="Directory for output plots")
    parser.add_argument("--method", default="auto",
                        help="Clustering method: louvain | hierarchical | gmm | density | auto")
    parser.add_argument("--n-clusters", type=int, default=None,
                        help="Fix number of clusters (skips auto-detection)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[ERROR] File not found: {data_path}")
        sys.exit(1)

    df = pd.read_csv(data_path)
    logger.info("Loaded data: %s (%d samples × %d columns)", data_path.name, *df.shape)

    features = get_feature_columns(df, args.features, args.grouping_cols)
    grouping = [c for c in args.grouping_cols if c in df.columns]
    all_cols = features + grouping

    config = VaxScopeConfig()
    config.preprocessing.selected_columns = all_cols
    config.preprocessing.grouping_variables = grouping
    config.preprocessing.methods = ["median_impute", "scale", "center"]
    config.reduction.method = "tsne"
    config.reduction.perplexity = min(30.0, max(5.0, len(df) / 5))
    config.reduction.max_iter = 700
    config.clustering.method = args.method
    config.clustering.target_clusters_range = [2, 6]
    config.clustering.stability_n_bootstrap = 20
    if args.n_clusters is not None:
        config.clustering.n_clusters = args.n_clusters
        config.clustering.auto_n_clusters = False
    config.evaluation.pick_best_method = "overall"
    config.llm.api_key = None
    config.random_state = args.seed

    pipeline = VaxScopePipeline(config=config, verbose=True)
    result = pipeline.run(
        df[all_cols],
        run_ml=False,
        run_feature_analysis=False,
        run_interpretation=False,
    )

    print_results(result)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    viz = VisualizationEngine(config=config.visualization)
    plots = viz.generate_all(result, output_dir=str(output_dir))
    if plots:
        print(f"\nPlots saved to: {output_dir}/")
        for name, path in plots.items():
            print(f"  {name}: {path}")

    print("\n[Done]")


if __name__ == "__main__":
    main()
