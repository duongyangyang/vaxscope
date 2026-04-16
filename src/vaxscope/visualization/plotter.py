"""
VaxScope Statistical Visualization Module

Provides comprehensive plotting capabilities for immunogenicity analysis:
- t-SNE / UMAP embedding scatter plots with cluster coloring
- Feature distribution plots (violin, box, density)
- Cluster comparison heatmaps
- ML model performance charts (AUROC, confusion matrix)
- Feature importance bar charts
- Correlation matrices
- Cluster size / composition plots

All plots are designed for use in PDF reports and interactive dashboards.
"""

import logging
import io
import warnings
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import seaborn as sns
from matplotlib.gridspec import GridSpec

from vaxscope.stages.clustering.clusterer import OUTLIER_LABEL

warnings.filterwarnings("ignore", category=FutureWarning)
matplotlib.use("Agg")  # Non-interactive backend for report generation

from vaxscope.config.settings import VisualizationConfig
from vaxscope.core.models import (
    AnalysisResult,
    ClusterResult,
    MLModelResult,
    OutcomeAnalysisResult,
    BiomarkerPanelResult,
    SignatureCard,
    CoPAssessmentResult,
)

logger = logging.getLogger(__name__)

# ── Color Palettes ────────────────────────────────────────────────────────────
CLUSTER_PALETTES = {
    "Set2": sns.color_palette("Set2", 12),
    "tab10": sns.color_palette("tab10", 12),
    "Paired": sns.color_palette("Paired", 12),
    "husl": sns.color_palette("husl", 12),
}


def _setup_style(config: VisualizationConfig):
    """Apply matplotlib style settings."""
    try:
        plt.style.use(config.theme)
    except Exception:
        plt.style.use("seaborn-v0_8-whitegrid")

    matplotlib.rcParams.update({
        "font.size": config.font_size,
        "axes.titlesize": config.font_size + 2,
        "axes.labelsize": config.font_size,
        "xtick.labelsize": config.font_size - 2,
        "ytick.labelsize": config.font_size - 2,
        "legend.fontsize": config.font_size - 2,
        "figure.dpi": config.dpi,
    })


def _get_cluster_colors(labels: np.ndarray, palette_name: str = "Set2") -> Dict:
    """Map cluster labels to colors."""
    unique_labels = sorted(set(labels))
    palette = CLUSTER_PALETTES.get(palette_name, CLUSTER_PALETTES["Set2"])
    colors = {}
    color_idx = 0
    for lbl in unique_labels:
        if lbl == OUTLIER_LABEL:
            colors[lbl] = "#AAAAAA"  # Gray for outliers
        else:
            colors[lbl] = palette[color_idx % len(palette)]
            color_idx += 1
    return colors


def _fig_to_bytes(fig: plt.Figure, fmt: str = "png", dpi: int = 150) -> bytes:
    """Convert matplotlib figure to bytes."""
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.read()


# ── 1. Embedding Scatter Plot ─────────────────────────────────────────────────

def plot_embedding(
    result: AnalysisResult,
    config: VisualizationConfig,
    color_by: str = "cluster",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot t-SNE / UMAP embeddings colored by cluster assignment.
    Mirrors immunaut's plot_clustered_tsne.

    Args:
        result: Full AnalysisResult
        config: Visualization configuration
        color_by: 'cluster' or a column name from the clustered data
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure object
    """
    _setup_style(config)

    if result.reduction_result is None or result.best_cluster is None:
        raise ValueError("Reduction and clustering results required for embedding plot")

    embeddings = result.reduction_result.embeddings
    labels = result.best_cluster.labels
    method = result.reduction_result.method.upper()

    fig, ax = plt.subplots(figsize=config.figure_size)
    colors = _get_cluster_colors(labels, config.color_palette)

    # Plot each cluster separately for legend
    unique_labels = sorted(set(labels))
    for lbl in unique_labels:
        mask = labels == lbl
        cluster_name = "Outliers" if lbl == OUTLIER_LABEL else f"Cluster {lbl}"
        n_samples = mask.sum()
        ax.scatter(
            embeddings[mask, 0],
            embeddings[mask, 1],
            c=[colors[lbl]],
            s=config.point_size * 20,
            alpha=0.7,
            label=f"{cluster_name} (n={n_samples})",
            edgecolors="none",
            rasterized=True,
        )

    # Add cluster centroids and labels
    if result.best_cluster.centroids is not None:
        centroids = result.best_cluster.centroids
        for _, row in centroids.iterrows():
            lbl = row["cluster"]
            if lbl != OUTLIER_LABEL:
                ax.annotate(
                    str(int(lbl)),
                    xy=(row["dim1"], row["dim2"]),
                    fontsize=config.font_size + 2,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
                )

    ax.set_xlabel(f"{method} Dimension 1", fontsize=config.font_size)
    ax.set_ylabel(f"{method} Dimension 2", fontsize=config.font_size)
    ax.set_title(
        f"VaxScope Immunophenotypic Clusters ({method})\n"
        f"{result.best_cluster.n_clusters} clusters identified",
        fontsize=config.font_size + 2,
        fontweight="bold",
    )

    legend_loc = "upper right" if config.legend_position == "right" else config.legend_position
    ax.legend(
        loc=legend_loc,
        framealpha=0.9,
        edgecolor="gray",
        fontsize=config.font_size - 2,
    )

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.dpi, bbox_inches="tight")
        logger.info(f"Embedding plot saved to {save_path}")

    return fig


# ── 2. Feature Distribution Plot ─────────────────────────────────────────────

def plot_feature_distributions(
    result: AnalysisResult,
    config: VisualizationConfig,
    features: Optional[List[str]] = None,
    n_features: int = 12,
    plot_type: str = "violin",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot feature distributions per cluster using violin or box plots.

    Args:
        result: Full AnalysisResult
        config: Visualization configuration
        features: Specific features to plot (auto-selects top by variance if None)
        n_features: Number of features to display (if auto-selecting)
        plot_type: 'violin', 'box', or 'strip'
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure object
    """
    _setup_style(config)

    if result.clustered_data is None or result.best_cluster is None:
        raise ValueError("Clustered data required for distribution plots")

    cluster_col = "vaxscope_cluster"
    df = result.clustered_data.copy()

    if cluster_col not in df.columns:
        raise ValueError(f"Column '{cluster_col}' not found in clustered data")

    # Select features
    if features is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [c for c in numeric_cols if c != cluster_col]
        if len(numeric_cols) == 0:
            raise ValueError("No numeric columns available for distribution plot")

        # Use feature importances if available, else sort by variance
        if result.best_ml_model and result.best_ml_model.feature_importances is not None:
            imp = result.best_ml_model.feature_importances
            features = [f for f in imp.index if f in numeric_cols][:n_features]
        else:
            variances = df[numeric_cols].var().sort_values(ascending=False)
            features = variances.index[:n_features].tolist()
    else:
        features = [f for f in features if f in df.columns]

    n_plots = len(features)
    if n_plots == 0:
        raise ValueError("No valid features to plot")

    ncols = min(3, n_plots)
    nrows = (n_plots + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(config.figure_size[0], nrows * 3),
        squeeze=False,
    )

    # Prepare cluster labels for display
    df["Cluster"] = df[cluster_col].apply(
        lambda x: "Outliers" if x == OUTLIER_LABEL else f"Cluster {int(x)}"
    )

    colors = _get_cluster_colors(result.best_cluster.labels, config.color_palette)
    palette = {
        ("Outliers" if k == OUTLIER_LABEL else f"Cluster {int(k)}"): v
        for k, v in colors.items()
    }

    for idx, feature in enumerate(features):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]

        plot_data = df[["Cluster", feature]].dropna()

        if plot_type == "violin":
            sns.violinplot(
                data=plot_data,
                x="Cluster",
                y=feature,
                hue="Cluster",
                palette=palette,
                ax=ax,
                cut=0,
                inner="quartile",
                linewidth=0.8,
                legend=False,
            )
        elif plot_type == "box":
            sns.boxplot(
                data=plot_data,
                x="Cluster",
                y=feature,
                hue="Cluster",
                palette=palette,
                ax=ax,
                linewidth=0.8,
                fliersize=3,
                legend=False,
            )
        else:  # strip
            sns.stripplot(
                data=plot_data,
                x="Cluster",
                y=feature,
                palette=palette,
                ax=ax,
                size=3,
                alpha=0.6,
                jitter=True,
            )

        ax.set_title(feature, fontsize=config.font_size - 1, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Value", fontsize=config.font_size - 2)
        ax.tick_params(axis="x", rotation=30, labelsize=config.font_size - 3)

    # Hide empty subplots
    for idx in range(n_plots, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    fig.suptitle(
        f"Feature Distributions by Cluster ({plot_type.title()} Plot)",
        fontsize=config.font_size + 2,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.dpi, bbox_inches="tight")
        logger.info(f"Distribution plot saved to {save_path}")

    return fig


# ── 3. Cluster Heatmap ────────────────────────────────────────────────────────

def plot_cluster_heatmap(
    result: AnalysisResult,
    config: VisualizationConfig,
    n_features: int = 30,
    standardize: bool = True,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot a heatmap of mean feature values per cluster.
    Rows = features, columns = clusters.

    Args:
        result: Full AnalysisResult
        config: Visualization configuration
        n_features: Max number of features to include
        standardize: Whether to z-score features across clusters
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure object
    """
    _setup_style(config)

    if result.clustered_data is None or result.best_cluster is None:
        raise ValueError("Clustered data required for heatmap")

    cluster_col = "vaxscope_cluster"
    df = result.clustered_data.copy()
    df = df[df[cluster_col] != OUTLIER_LABEL]  # Exclude outliers

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != cluster_col]

    # Use top N features by variance or importance
    if result.best_ml_model and result.best_ml_model.feature_importances is not None:
        top_features = [
            f for f in result.best_ml_model.feature_importances.index
            if f in numeric_cols
        ][:n_features]
    else:
        variances = df[numeric_cols].var().sort_values(ascending=False)
        top_features = variances.index[:n_features].tolist()

    # Compute cluster means
    cluster_means = df.groupby(cluster_col)[top_features].mean()
    cluster_means.index = [f"Cluster {int(i)}" for i in cluster_means.index]

    # Standardize if requested (z-score across clusters per feature)
    if standardize:
        cluster_means_plot = cluster_means.T
        cluster_means_plot = (
            cluster_means_plot - cluster_means_plot.mean(axis=1).values[:, np.newaxis]
        )
        std = cluster_means_plot.std(axis=1).values[:, np.newaxis].copy()
        std[std == 0] = 1.0  # Avoid division by zero
        cluster_means_plot = cluster_means_plot / std
        cbar_label = "Z-score (mean per cluster)"
        cmap = "RdBu_r"
    else:
        cluster_means_plot = cluster_means.T
        cbar_label = "Mean value"
        cmap = "viridis"

    fig_height = max(6, len(top_features) * 0.3)
    fig, ax = plt.subplots(figsize=(8, fig_height))

    sns.heatmap(
        cluster_means_plot,
        ax=ax,
        cmap=cmap,
        center=0 if standardize else None,
        annot=len(top_features) <= 20,
        fmt=".2f" if len(top_features) <= 20 else "",
        linewidths=0.3,
        linecolor="gray",
        cbar_kws={"label": cbar_label, "shrink": 0.6},
        xticklabels=True,
        yticklabels=True,
    )

    ax.set_title(
        "Cluster Feature Profiles\n(Mean feature values per cluster)",
        fontsize=config.font_size + 1,
        fontweight="bold",
    )
    ax.set_xlabel("Cluster", fontsize=config.font_size)
    ax.set_ylabel("Feature", fontsize=config.font_size)
    ax.tick_params(axis="y", labelsize=config.font_size - 3)
    ax.tick_params(axis="x", labelsize=config.font_size - 2, rotation=0)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.dpi, bbox_inches="tight")
        logger.info(f"Heatmap saved to {save_path}")

    return fig


# ── 4. AUROC Bar Chart ────────────────────────────────────────────────────────

def plot_auroc_comparison(
    result: AnalysisResult,
    config: VisualizationConfig,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Bar chart comparing AUROC scores across ML models.
    Mirrors immunaut's AUROC visualization.

    Args:
        result: Full AnalysisResult
        config: Visualization configuration
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure object
    """
    _setup_style(config)

    if not result.ml_results:
        raise ValueError("ML results required for AUROC comparison plot")

    model_names = []
    auroc_values = []
    weighted_aurocs = []

    for ml_r in result.ml_results:
        model_names.append(ml_r.model_name)
        auroc_values.append(ml_r.auroc or 0.0)
        weighted_aurocs.append(ml_r.weighted_auroc or ml_r.auroc or 0.0)

    fig, ax = plt.subplots(figsize=config.figure_size)

    x = np.arange(len(model_names))
    width = 0.35
    palette = CLUSTER_PALETTES.get(config.color_palette, CLUSTER_PALETTES["Set2"])

    bars1 = ax.bar(
        x - width / 2, auroc_values, width,
        label="AUROC (Macro)",
        color=palette[0],
        alpha=0.85,
        edgecolor="white",
        linewidth=0.5,
    )

    has_weighted = any(r.weighted_auroc is not None for r in result.ml_results)
    if has_weighted:
        bars2 = ax.bar(
            x + width / 2, weighted_aurocs, width,
            label="AUROC (Weighted)",
            color=palette[1],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )

    # Annotate bars
    for bar in bars1:
        h = bar.get_height()
        if h > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                h + 0.01,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=config.font_size - 3,
                fontweight="bold",
            )

    ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.7, label="Random (0.5)", linewidth=1)
    ax.axhline(y=0.8, color="green", linestyle=":", alpha=0.5, label="Good (0.8)", linewidth=1)

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=30, ha="right", fontsize=config.font_size - 1)
    ax.set_ylabel("AUROC Score", fontsize=config.font_size)
    ax.set_title(
        "ML Model Performance: AUROC Comparison\n(Cluster Predictability)",
        fontsize=config.font_size + 1,
        fontweight="bold",
    )
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=config.font_size - 2)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.dpi, bbox_inches="tight")
        logger.info(f"AUROC comparison plot saved to {save_path}")

    return fig


# ── 5. Feature Importance Plot ────────────────────────────────────────────────

def plot_feature_importance(
    result: AnalysisResult,
    config: VisualizationConfig,
    n_features: int = 20,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Horizontal bar chart of top feature importances from the best ML model.

    Args:
        result: Full AnalysisResult
        config: Visualization configuration
        n_features: Number of top features to display
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure object
    """
    _setup_style(config)

    if result.best_ml_model is None or result.best_ml_model.feature_importances is None:
        raise ValueError("Feature importances required")

    importances = result.best_ml_model.feature_importances.head(n_features)
    model_name = result.best_ml_model.model_name

    palette = CLUSTER_PALETTES.get(config.color_palette, CLUSTER_PALETTES["Set2"])

    fig_height = max(5, n_features * 0.4)
    fig, ax = plt.subplots(figsize=(9, fig_height))

    colors = [palette[0]] * len(importances)
    # Highlight top 5
    for i in range(min(5, len(importances))):
        colors[i] = palette[2]

    bars = ax.barh(
        range(len(importances)),
        importances.values,
        color=colors,
        alpha=0.85,
        edgecolor="white",
        linewidth=0.5,
    )

    ax.set_yticks(range(len(importances)))
    ax.set_yticklabels(importances.index, fontsize=config.font_size - 2)
    ax.invert_yaxis()

    # Annotate bars
    for bar, val in zip(bars, importances.values):
        ax.text(
            val + importances.max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=config.font_size - 3,
        )

    ax.set_xlabel("Feature Importance", fontsize=config.font_size)
    ax.set_title(
        f"Top {n_features} Predictive Biomarkers\n(Model: {model_name})",
        fontsize=config.font_size + 1,
        fontweight="bold",
    )

    legend_elements = [
        mpatches.Patch(color=palette[2], label="Top 5 biomarkers"),
        mpatches.Patch(color=palette[0], label="Other biomarkers"),
    ]
    ax.legend(handles=legend_elements, fontsize=config.font_size - 2)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.dpi, bbox_inches="tight")
        logger.info(f"Feature importance plot saved to {save_path}")

    return fig


# ── 6. Cluster Size / Composition ─────────────────────────────────────────────

def plot_cluster_composition(
    result: AnalysisResult,
    config: VisualizationConfig,
    grouping_col: Optional[str] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Bar chart or stacked bar of cluster sizes, optionally broken down by a grouping variable.

    Args:
        result: Full AnalysisResult
        config: Visualization configuration
        grouping_col: Optional column to show composition within each cluster
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure object
    """
    _setup_style(config)

    if result.best_cluster is None:
        raise ValueError("Clustering results required for composition plot")

    cluster_sizes = {
        k: v for k, v in result.best_cluster.cluster_sizes.items() if k != OUTLIER_LABEL
    }

    palette = CLUSTER_PALETTES.get(config.color_palette, CLUSTER_PALETTES["Set2"])
    colors = _get_cluster_colors(
        np.array(list(cluster_sizes.keys())), config.color_palette
    )

    fig, ax = plt.subplots(figsize=config.figure_size)

    cluster_labels = [f"Cluster {k}" for k in sorted(cluster_sizes.keys())]
    sizes = [cluster_sizes[k] for k in sorted(cluster_sizes.keys())]
    bar_colors = [colors[k] for k in sorted(cluster_sizes.keys())]

    bars = ax.bar(
        cluster_labels,
        sizes,
        color=bar_colors,
        alpha=0.85,
        edgecolor="white",
        linewidth=0.8,
    )

    total = sum(sizes)
    for bar, size in zip(bars, sizes):
        pct = size / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2.,
            bar.get_height() + total * 0.01,
            f"n={size}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=config.font_size - 1,
            fontweight="bold",
        )

    ax.set_ylabel("Number of Samples", fontsize=config.font_size)
    ax.set_title(
        f"Immunophenotypic Cluster Composition\n(Total: {total} samples)",
        fontsize=config.font_size + 1,
        fontweight="bold",
    )
    ax.set_ylim(0, max(sizes) * 1.25)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.dpi, bbox_inches="tight")
        logger.info(f"Cluster composition plot saved to {save_path}")

    return fig


# ── 7. Confusion Matrix ───────────────────────────────────────────────────────

def plot_confusion_matrix(
    result: AnalysisResult,
    config: VisualizationConfig,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Heatmap of the confusion matrix from the best ML model.

    Args:
        result: Full AnalysisResult
        config: Visualization configuration
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure object
    """
    _setup_style(config)

    if result.best_ml_model is None or result.best_ml_model.confusion_matrix is None:
        raise ValueError("ML model with confusion matrix required")

    cm = result.best_ml_model.confusion_matrix
    n_classes = cm.shape[0]

    # Normalize confusion matrix
    cm_normalized = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis]

    class_labels = [f"Cluster {i}" for i in range(n_classes)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Raw counts
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
        ax=axes[0],
        linewidths=0.5,
        cbar_kws={"label": "Count"},
    )
    axes[0].set_title("Confusion Matrix (Counts)", fontweight="bold")
    axes[0].set_xlabel("Predicted Cluster")
    axes[0].set_ylabel("True Cluster")

    # Normalized
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        xticklabels=class_labels,
        yticklabels=class_labels,
        ax=axes[1],
        linewidths=0.5,
        cbar_kws={"label": "Proportion"},
        vmin=0,
        vmax=1,
    )
    axes[1].set_title("Confusion Matrix (Normalized)", fontweight="bold")
    axes[1].set_xlabel("Predicted Cluster")
    axes[1].set_ylabel("True Cluster")

    model_name = result.best_ml_model.model_name
    fig.suptitle(
        f"Classification Performance: {model_name}",
        fontsize=config.font_size + 2,
        fontweight="bold",
    )

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.dpi, bbox_inches="tight")
        logger.info(f"Confusion matrix plot saved to {save_path}")

    return fig


# ── 8. Correlation Heatmap ────────────────────────────────────────────────────

def plot_correlation_matrix(
    result: AnalysisResult,
    config: VisualizationConfig,
    n_features: int = 25,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Correlation heatmap of top features in the dataset.

    Args:
        result: Full AnalysisResult
        config: Visualization configuration
        n_features: Max number of features to include
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure object
    """
    _setup_style(config)

    data = result.preprocessed_data if result.preprocessed_data is not None else result.original_data
    if data is None:
        raise ValueError("Data required for correlation matrix")

    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    exclude = ["vaxscope_cluster"]
    numeric_cols = [c for c in numeric_cols if c not in exclude]

    # Select top features by variance
    if len(numeric_cols) > n_features:
        variances = data[numeric_cols].var().sort_values(ascending=False)
        numeric_cols = variances.index[:n_features].tolist()

    corr_matrix = data[numeric_cols].corr()

    fig_size = max(8, len(numeric_cols) * 0.4)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        annot=len(numeric_cols) <= 15,
        fmt=".2f" if len(numeric_cols) <= 15 else "",
        linewidths=0.2,
        square=True,
        cbar_kws={"label": "Pearson Correlation", "shrink": 0.6},
    )

    ax.set_title(
        "Feature Correlation Matrix",
        fontsize=config.font_size + 1,
        fontweight="bold",
        pad=15,
    )
    ax.tick_params(axis="both", labelsize=config.font_size - 3)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.dpi, bbox_inches="tight")
        logger.info(f"Correlation matrix saved to {save_path}")

    return fig


# ── 9. Outcome Analysis (ISE Stage 7) ────────────────────────────────────────

def plot_outcome_analysis(
    result: AnalysisResult,
    config: VisualizationConfig,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Visualise cluster–outcome association from Stage 7 (Outcome Linking).

    For binary outcomes: grouped bar chart of protection/event rates per cluster
    with odds-ratio annotations.
    For continuous outcomes: box plot of outcome values per cluster.

    Args:
        result: Full AnalysisResult (must have outcome_analysis populated)
        config: Visualization configuration
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure object
    """
    _setup_style(config)

    oa: Optional[OutcomeAnalysisResult] = result.outcome_analysis
    if oa is None:
        raise ValueError("outcome_analysis is None — run the pipeline with outcome_column set")

    palette = CLUSTER_PALETTES.get(config.color_palette, CLUSTER_PALETTES["Set2"])

    # ── Binary outcome ──────────────────────────────────────────────────────
    if oa.outcome_type == "binary":
        tbl = oa.cluster_outcome_table.copy()

        # Expect columns: cluster, n, n_outcome, outcome_rate  (or similar)
        # Normalise column access gracefully
        rate_col = next(
            (c for c in tbl.columns if "rate" in c.lower() or "prop" in c.lower()), None
        )
        cluster_col = next((c for c in tbl.columns if "cluster" in c.lower()), tbl.columns[0])

        if rate_col is None:
            # Fallback: compute from first two numeric columns
            num_cols = tbl.select_dtypes(include=[np.number]).columns.tolist()
            if len(num_cols) >= 2:
                tbl["_rate"] = tbl[num_cols[1]] / tbl[num_cols[0]]
                rate_col = "_rate"
            else:
                raise ValueError("Cannot determine outcome rate column from cluster_outcome_table")

        clusters = tbl[cluster_col].tolist()
        rates = tbl[rate_col].tolist()
        bar_colors = [palette[i % len(palette)] for i in range(len(clusters))]

        # Optional OR from odds_ratios table
        or_labels = {}
        if oa.odds_ratios is not None:
            or_df = oa.odds_ratios
            or_cluster_col = next(
                (c for c in or_df.columns if "cluster" in c.lower()), or_df.columns[0]
            )
            or_val_col = next(
                (c for c in or_df.columns if c.lower() in ("or", "odds_ratio", "odds ratio")),
                None,
            )
            if or_val_col:
                for _, row in or_df.iterrows():
                    cl = row[or_cluster_col]
                    or_labels[cl] = row[or_val_col]

        fig, ax = plt.subplots(figsize=config.figure_size)
        x = np.arange(len(clusters))
        bars = ax.bar(x, [r * 100 for r in rates], color=bar_colors, alpha=0.85,
                      edgecolor="white", linewidth=0.8, width=0.6)

        for bar, cl, rate in zip(bars, clusters, rates):
            label_parts = [f"{rate * 100:.1f}%"]
            if cl in or_labels:
                or_val = or_labels[cl]
                if or_val == or_val:  # not NaN
                    try:
                        label_parts.append(f"OR={float(or_val):.2f}")
                    except (TypeError, ValueError):
                        label_parts.append(f"OR={or_val}")
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                bar.get_height() + 1.5,
                "\n".join(label_parts),
                ha="center", va="bottom",
                fontsize=config.font_size - 2,
                fontweight="bold",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"Cluster {c}" for c in clusters],
            fontsize=config.font_size - 1,
        )
        ax.set_ylabel("Outcome Rate (%)", fontsize=config.font_size)
        ax.set_ylim(0, min(110, max(r * 100 for r in rates) * 1.35))

        p_str = f"p = {oa.p_value:.4f}" if oa.p_value < 0.05 else f"p = {oa.p_value:.3f} (n.s.)"
        test_str = oa.test_name or "Chi-squared"
        ax.set_title(
            f"Cluster–Outcome Association\n({test_str}: {p_str})",
            fontsize=config.font_size + 1,
            fontweight="bold",
        )
        ax.set_xlabel("Immunophenotypic Cluster", fontsize=config.font_size)

    # ── Continuous outcome ──────────────────────────────────────────────────
    else:
        tbl = oa.cluster_outcome_table.copy()
        cluster_col = next((c for c in tbl.columns if "cluster" in c.lower()), tbl.columns[0])

        # Try to use clustered_data if available, else use summary table
        if result.clustered_data is not None and oa.outcome_column in result.clustered_data.columns:
            plot_df = result.clustered_data[
                ["vaxscope_cluster", oa.outcome_column]
            ].rename(columns={"vaxscope_cluster": "Cluster"})
            plot_df = plot_df[plot_df["Cluster"] != OUTLIER_LABEL].copy()
            plot_df["Cluster"] = plot_df["Cluster"].apply(lambda x: f"Cluster {int(x)}")
            colors_map = {
                f"Cluster {int(k)}": palette[i % len(palette)]
                for i, k in enumerate(sorted(plot_df["Cluster"].unique()))
            }
            fig, ax = plt.subplots(figsize=config.figure_size)
            sns.boxplot(
                data=plot_df, x="Cluster", y=oa.outcome_column,
                palette=colors_map, ax=ax, linewidth=0.8, fliersize=3,
            )
        else:
            # Fallback: bar chart of mean outcome per cluster
            mean_col = next(
                (c for c in tbl.columns if "mean" in c.lower()), tbl.columns[1]
            )
            clusters = tbl[cluster_col].tolist()
            means = tbl[mean_col].tolist()
            bar_colors = [palette[i % len(palette)] for i in range(len(clusters))]
            fig, ax = plt.subplots(figsize=config.figure_size)
            ax.bar(
                [f"Cluster {c}" for c in clusters],
                means, color=bar_colors, alpha=0.85, edgecolor="white",
            )
            ax.set_ylabel(f"Mean {oa.outcome_column}", fontsize=config.font_size)

        p_str = f"p = {oa.p_value:.4f}"
        ax.set_title(
            f"Cluster–Outcome Distribution: {oa.outcome_column}\n"
            f"({oa.test_name or 'Kruskal-Wallis'}: {p_str})",
            fontsize=config.font_size + 1,
            fontweight="bold",
        )

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.dpi, bbox_inches="tight")
        logger.info(f"Outcome analysis plot saved to {save_path}")

    return fig


# ── 10. Biomarker Panel (ISE Stage 8-9) ──────────────────────────────────────

def plot_biomarker_panel(
    result: AnalysisResult,
    config: VisualizationConfig,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Visualise the minimal biomarker panel from Stage 8-9.

    Left panel: horizontal bar chart of individual AUROC values.
    Right panel: stepwise panel AUROC curve (incremental gain).

    Args:
        result: Full AnalysisResult (must have biomarker_panel populated)
        config: Visualization configuration
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure object
    """
    _setup_style(config)

    bp: Optional[BiomarkerPanelResult] = result.biomarker_panel
    if bp is None:
        raise ValueError("biomarker_panel is None — run the pipeline with outcome_column set")
    if not bp.selected_biomarkers:
        raise ValueError("biomarker_panel.selected_biomarkers is empty")

    palette = CLUSTER_PALETTES.get(config.color_palette, CLUSTER_PALETTES["Set2"])
    n_markers = len(bp.selected_biomarkers)

    has_stepwise = len(bp.stepwise_aurocs) >= 2

    fig, axes = plt.subplots(
        1, 2 if has_stepwise else 1,
        figsize=(config.figure_size[0], max(5, n_markers * 0.55 + 2)),
    )
    if not has_stepwise:
        axes = [axes]

    # ── Left: individual AUROCs ────────────────────────────────────────────
    ax_left = axes[0]
    biomarkers = list(bp.selected_biomarkers)
    aurocs = [bp.individual_aurocs.get(b, 0.0) for b in biomarkers]

    # Sort by AUROC descending
    sorted_pairs = sorted(zip(aurocs, biomarkers), reverse=True)
    aurocs_sorted = [a for a, _ in sorted_pairs]
    biomarkers_sorted = [b for _, b in sorted_pairs]

    bar_colors = [palette[0]] * len(biomarkers_sorted)
    if len(bar_colors) > 0:
        bar_colors[0] = palette[2]  # Highlight top biomarker

    bars = ax_left.barh(
        range(len(biomarkers_sorted)), aurocs_sorted,
        color=bar_colors, alpha=0.85, edgecolor="white", linewidth=0.5,
    )
    ax_left.set_yticks(range(len(biomarkers_sorted)))
    ax_left.set_yticklabels(biomarkers_sorted, fontsize=config.font_size - 2)
    ax_left.invert_yaxis()
    ax_left.axvline(x=0.5, color="red", linestyle="--", alpha=0.6, linewidth=1, label="Random (0.5)")
    ax_left.axvline(x=0.8, color="green", linestyle=":", alpha=0.5, linewidth=1, label="Good (0.8)")
    ax_left.set_xlim(0.3, 1.05)

    for bar, val in zip(bars, aurocs_sorted):
        ax_left.text(
            val + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center", fontsize=config.font_size - 3,
        )

    ci_lo, ci_hi = bp.panel_auroc_ci
    ax_left.set_title(
        f"Individual Biomarker AUROC\nPanel AUROC = {bp.panel_auroc:.3f} [{ci_lo:.3f}–{ci_hi:.3f}]",
        fontsize=config.font_size,
        fontweight="bold",
    )
    ax_left.set_xlabel("AUROC", fontsize=config.font_size)
    ax_left.legend(fontsize=config.font_size - 3, loc="lower right")

    # ── Right: stepwise AUROC curve ────────────────────────────────────────
    if has_stepwise:
        ax_right = axes[1]
        steps = list(range(1, len(bp.stepwise_aurocs) + 1))
        ax_right.plot(
            steps, bp.stepwise_aurocs,
            marker="o", color=palette[0], linewidth=2, markersize=8, label="Panel AUROC",
        )
        ax_right.fill_between(steps, bp.stepwise_aurocs, alpha=0.15, color=palette[0])
        ax_right.axhline(y=0.5, color="red", linestyle="--", alpha=0.6, linewidth=1)
        ax_right.axhline(
            y=bp.panel_auroc, color=palette[2],
            linestyle=":", alpha=0.7, linewidth=1.5, label=f"Final AUROC = {bp.panel_auroc:.3f}",
        )

        # Annotate each step
        for step, auroc_val in zip(steps, bp.stepwise_aurocs):
            ax_right.annotate(
                f"{auroc_val:.3f}",
                xy=(step, auroc_val),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=config.font_size - 3,
            )

        ax_right.set_xticks(steps)
        if len(bp.selected_biomarkers) == len(bp.stepwise_aurocs):
            ax_right.set_xticklabels(
                bp.selected_biomarkers[:len(steps)],
                rotation=30, ha="right", fontsize=config.font_size - 3,
            )
        ax_right.set_ylabel("Panel AUROC", fontsize=config.font_size)
        ax_right.set_xlabel("Biomarkers Added (Stepwise)", fontsize=config.font_size)
        ax_right.set_ylim(0.3, 1.05)
        ax_right.set_title(
            "Incremental Panel Gain",
            fontsize=config.font_size,
            fontweight="bold",
        )
        ax_right.legend(fontsize=config.font_size - 3)

    fig.suptitle(
        f"Minimal Biomarker Panel ({n_markers} markers)",
        fontsize=config.font_size + 2,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.dpi, bbox_inches="tight")
        logger.info(f"Biomarker panel plot saved to {save_path}")

    return fig


# ── 11. Signature Card (ISE Stage 9) ─────────────────────────────────────────

def plot_signature_card(
    result: AnalysisResult,
    config: VisualizationConfig,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Render the immune signature card as a formatted figure.

    Shows IF/THEN decision rules, prediction probability, and performance
    metrics (sensitivity, specificity, PPV, NPV) in a clinical report style.

    Args:
        result: Full AnalysisResult (must have signature_card populated)
        config: Visualization configuration
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure object
    """
    _setup_style(config)

    sc: Optional[SignatureCard] = result.signature_card
    if sc is None:
        raise ValueError("signature_card is None — run the pipeline with outcome_column set")

    palette = CLUSTER_PALETTES.get(config.color_palette, CLUSTER_PALETTES["Set2"])

    fig = plt.figure(figsize=(config.figure_size[0], max(7, len(sc.rules) * 1.2 + 5)))
    gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

    # ── Top-left: decision rules ───────────────────────────────────────────
    ax_rules = fig.add_subplot(gs[0, :])  # spans both columns
    ax_rules.set_xlim(0, 1)
    ax_rules.set_ylim(0, 1)
    ax_rules.axis("off")

    rule_lines = []
    for i, rule in enumerate(sc.rules):
        prefix = "IF  " if i == 0 else "AND "
        rule_lines.append(f"{prefix}{rule}")
    if rule_lines:
        rule_lines.append(
            f"THEN → {sc.prediction_probability * 100:.1f}% probability of outcome"
        )
    if sc.clinical_action:
        rule_lines.append(f"\nClinical action: {sc.clinical_action}")

    rule_text = "\n".join(rule_lines)
    ax_rules.text(
        0.05, 0.95, rule_text,
        transform=ax_rules.transAxes,
        va="top", ha="left",
        fontsize=config.font_size - 1,
        fontfamily="monospace",
        bbox=dict(
            boxstyle="round,pad=0.6",
            facecolor="#F0F8FF",
            edgecolor=palette[0],
            linewidth=1.5,
            alpha=0.9,
        ),
        wrap=False,
    )
    ax_rules.set_title(
        "Immune Signature Card — Decision Rules",
        fontsize=config.font_size + 1,
        fontweight="bold",
        pad=8,
    )

    # ── Bottom-left: performance bar chart ────────────────────────────────
    ax_metrics = fig.add_subplot(gs[1, 0])
    metric_names = ["Sensitivity", "Specificity", "PPV", "NPV"]
    metric_values = [sc.sensitivity, sc.specificity, sc.ppv, sc.npv]
    bar_colors_m = [palette[i % len(palette)] for i in range(len(metric_names))]

    bars = ax_metrics.bar(
        metric_names,
        [v * 100 for v in metric_values],
        color=bar_colors_m,
        alpha=0.85,
        edgecolor="white",
        linewidth=0.8,
    )
    for bar, val in zip(bars, metric_values):
        ax_metrics.text(
            bar.get_x() + bar.get_width() / 2.,
            bar.get_height() + 1.5,
            f"{val * 100:.1f}%",
            ha="center", va="bottom",
            fontsize=config.font_size - 2,
            fontweight="bold",
        )
    ax_metrics.set_ylim(0, 120)
    ax_metrics.axhline(y=80, color="green", linestyle=":", alpha=0.5, linewidth=1)
    ax_metrics.set_ylabel("Performance (%)", fontsize=config.font_size)
    ax_metrics.set_title("Diagnostic Performance", fontsize=config.font_size, fontweight="bold")
    ax_metrics.tick_params(axis="x", labelsize=config.font_size - 2)

    # ── Bottom-right: AUROC summary box ──────────────────────────────────
    ax_auroc = fig.add_subplot(gs[1, 1])
    ax_auroc.set_xlim(0, 1)
    ax_auroc.set_ylim(0, 1)
    ax_auroc.axis("off")

    ci_lo, ci_hi = sc.panel_auroc_ci
    summary_text = (
        f"Panel AUROC\n\n"
        f"{sc.panel_auroc:.3f}\n"
        f"95% CI: [{ci_lo:.3f} – {ci_hi:.3f}]\n\n"
        f"Prediction probability:\n{sc.prediction_probability * 100:.1f}%"
    )
    ax_auroc.text(
        0.5, 0.5, summary_text,
        transform=ax_auroc.transAxes,
        va="center", ha="center",
        fontsize=config.font_size,
        multialignment="center",
        bbox=dict(
            boxstyle="round,pad=0.7",
            facecolor="#FFFACD",
            edgecolor=palette[2],
            linewidth=2,
            alpha=0.95,
        ),
    )
    ax_auroc.set_title("Panel Summary", fontsize=config.font_size, fontweight="bold")

    fig.suptitle(
        "VaxScope Immune Signature Card",
        fontsize=config.font_size + 3,
        fontweight="bold",
        y=1.02,
    )

    if save_path:
        fig.savefig(save_path, dpi=config.dpi, bbox_inches="tight")
        logger.info(f"Signature card plot saved to {save_path}")

    return fig


# ── 12. CoP Assessment (ISE Stage 10) ────────────────────────────────────────

def plot_cop_assessment(
    result: AnalysisResult,
    config: VisualizationConfig,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Visualise the Correlate of Protection assessment (Prentice criteria).

    Shows a 4-criterion evidence table and a radial/gauge chart summarising
    how many criteria are met and the CoP classification.

    Args:
        result: Full AnalysisResult (must have cop_assessment populated)
        config: Visualization configuration
        save_path: Optional path to save the figure

    Returns:
        matplotlib Figure object
    """
    _setup_style(config)

    cop: Optional[CoPAssessmentResult] = result.cop_assessment
    if cop is None:
        raise ValueError("cop_assessment is None — run the pipeline with outcome_column set")

    palette = CLUSTER_PALETTES.get(config.color_palette, CLUSTER_PALETTES["Set2"])

    CRITERION_LABELS = [
        "C1: Vaccine affects\nbiomarker",
        "C2: Biomarker predicts\noutcome",
        "C3: Biomarker explains\nvaccine effect",
        "C4: Full surrogate\nof protection",
    ]
    CRITERION_VALUES = [
        cop.criterion_1_met,
        cop.criterion_2_met,
        cop.criterion_3_met,
        cop.criterion_4_met,
    ]
    CRITERION_EVIDENCE = [
        cop.criterion_1_evidence or "",
        cop.criterion_2_evidence or "",
        cop.criterion_3_evidence or "",
        cop.criterion_4_evidence or "",
    ]

    # Classification colour and display name
    CLASS_COLORS = {
        "absolute_cop": "#2ECC71",       # green
        "relative_cop": "#F39C12",       # amber
        "correlate_of_risk": "#3498DB",  # blue
        "not_established": "#E74C3C",    # red
    }
    CLASS_DISPLAY = {
        "absolute_cop": "ABSOLUTE CoP",
        "relative_cop": "RELATIVE CoP",
        "correlate_of_risk": "CORRELATE OF RISK",
        "not_established": "NOT ESTABLISHED",
    }
    class_color = CLASS_COLORS.get(cop.classification, "#95A5A6")
    class_label = CLASS_DISPLAY.get(cop.classification, cop.classification.upper())

    fig, axes = plt.subplots(1, 2, figsize=(config.figure_size[0], 8))

    # ── Left: criteria table ──────────────────────────────────────────────
    ax_table = axes[0]
    ax_table.set_xlim(0, 1)
    ax_table.set_ylim(0, len(CRITERION_LABELS))
    ax_table.axis("off")

    ICON = {True: "[YES]", False: "[NO]", None: "[ — ]"}
    ICON_COLOR = {True: "#27AE60", False: "#E74C3C", None: "#95A5A6"}

    for i, (label, met, evidence) in enumerate(
        zip(reversed(CRITERION_LABELS), reversed(CRITERION_VALUES), reversed(CRITERION_EVIDENCE))
    ):
        y = i + 0.5
        icon = ICON.get(met, "—")
        ic = ICON_COLOR.get(met, "#95A5A6")

        # Background rectangle
        bg_color = "#F2FEF5" if met is True else ("#FEF2F2" if met is False else "#F8F8F8")
        rect = mpatches.FancyBboxPatch(
            (0.01, y - 0.42), 0.98, 0.84,
            boxstyle="round,pad=0.02",
            facecolor=bg_color,
            edgecolor="#CCCCCC",
            linewidth=0.8,
        )
        ax_table.add_patch(rect)

        # Icon
        ax_table.text(
            0.08, y, icon,
            ha="center", va="center",
            fontsize=config.font_size + 4,
            color=ic,
            fontweight="bold",
        )
        # Criterion label
        ax_table.text(
            0.18, y + 0.12, label,
            ha="left", va="center",
            fontsize=config.font_size - 2,
            fontweight="bold",
        )
        # Evidence snippet (truncate to fit)
        if evidence:
            short_ev = (evidence[:60] + "…") if len(evidence) > 60 else evidence
            ax_table.text(
                0.18, y - 0.15, short_ev,
                ha="left", va="center",
                fontsize=config.font_size - 4,
                color="#555555",
                style="italic",
            )

    ax_table.set_title(
        "Prentice Criteria Assessment",
        fontsize=config.font_size + 1,
        fontweight="bold",
        pad=10,
    )

    # ── Right: classification summary ─────────────────────────────────────
    ax_class = axes[1]
    ax_class.set_xlim(0, 1)
    ax_class.set_ylim(0, 1)
    ax_class.axis("off")

    # Criteria met count (excluding None)
    n_met = sum(1 for v in CRITERION_VALUES if v is True)
    n_assessed = sum(1 for v in CRITERION_VALUES if v is not None)

    # Big classification badge
    ax_class.add_patch(
        mpatches.FancyBboxPatch(
            (0.05, 0.60), 0.90, 0.30,
            boxstyle="round,pad=0.04",
            facecolor=class_color,
            edgecolor="white",
            linewidth=2,
            alpha=0.92,
        )
    )
    ax_class.text(
        0.50, 0.755, class_label,
        ha="center", va="center",
        fontsize=config.font_size + 2,
        fontweight="bold",
        color="white",
    )

    # Criteria tally
    ax_class.text(
        0.50, 0.50,
        f"Criteria met: {n_met} / {n_assessed}",
        ha="center", va="center",
        fontsize=config.font_size + 1,
        fontweight="bold",
        color="#333333",
    )

    # VE explained bar (if available)
    if cop.ve_explained_proportion is not None:
        ve_pct = cop.ve_explained_proportion * 100
        ax_class.text(
            0.50, 0.38,
            f"Vaccine effect mediated: {ve_pct:.1f}%",
            ha="center", va="center",
            fontsize=config.font_size - 1,
            color="#555555",
        )
        # Small horizontal bar
        ax_class.add_patch(
            mpatches.Rectangle(
                (0.10, 0.295), 0.80 * cop.ve_explained_proportion, 0.04,
                facecolor=class_color, alpha=0.7, edgecolor="none",
            )
        )
        ax_class.add_patch(
            mpatches.Rectangle(
                (0.10, 0.295), 0.80, 0.04,
                facecolor="none", edgecolor="#CCCCCC", linewidth=0.8,
            )
        )

    # Summary text
    if cop.summary:
        short_summary = (cop.summary[:180] + "…") if len(cop.summary) > 180 else cop.summary
        ax_class.text(
            0.50, 0.17,
            short_summary,
            ha="center", va="center",
            fontsize=config.font_size - 3,
            color="#444444",
            wrap=True,
            multialignment="center",
        )

    ax_class.set_title(
        "CoP Classification",
        fontsize=config.font_size + 1,
        fontweight="bold",
        pad=10,
    )

    fig.suptitle(
        "Correlates of Protection Assessment",
        fontsize=config.font_size + 3,
        fontweight="bold",
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.dpi, bbox_inches="tight")
        logger.info(f"CoP assessment plot saved to {save_path}")

    return fig


# ── Master Plot Generator ─────────────────────────────────────────────────────

class VisualizationEngine:
    """
    Orchestrates generation of all visualization assets for a VaxScope analysis.
    """

    def __init__(self, config: VisualizationConfig):
        self.config = config

    def generate_all(
        self,
        result: AnalysisResult,
        output_dir: str,
    ) -> Dict[str, str]:
        """
        Generate all standard plots and save to output_dir.

        Returns:
            Dictionary mapping plot name -> saved file path
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        saved = {}

        plot_functions = [
            ("embedding", plot_embedding, {}),
            ("distributions", plot_feature_distributions, {}),
            ("heatmap", plot_cluster_heatmap, {}),
            ("composition", plot_cluster_composition, {}),
            ("correlation", plot_correlation_matrix, {}),
        ]

        if result.ml_results:
            plot_functions.extend([
                ("auroc_comparison", plot_auroc_comparison, {}),
            ])
        if result.best_ml_model and result.best_ml_model.feature_importances is not None:
            plot_functions.append(("feature_importance", plot_feature_importance, {}))
        if result.best_ml_model and result.best_ml_model.confusion_matrix is not None:
            plot_functions.append(("confusion_matrix", plot_confusion_matrix, {}))

        # ISE plots (Stages 7-10) — only when outcome_column was provided
        if result.outcome_analysis is not None:
            plot_functions.append(("outcome_analysis", plot_outcome_analysis, {}))
        if result.biomarker_panel is not None and result.biomarker_panel.selected_biomarkers:
            plot_functions.append(("biomarker_panel", plot_biomarker_panel, {}))
        if result.signature_card is not None and result.signature_card.rules:
            plot_functions.append(("signature_card", plot_signature_card, {}))
        if result.cop_assessment is not None:
            plot_functions.append(("cop_assessment", plot_cop_assessment, {}))

        for name, fn, kwargs in plot_functions:
            try:
                save_path = str(output_path / f"{name}.{self.config.output_format}")
                fig = fn(result, self.config, save_path=save_path, **kwargs)
                plt.close(fig)
                saved[name] = save_path
                logger.info(f"Generated plot: {name}")
            except Exception as e:
                logger.warning(f"Failed to generate plot '{name}': {e}")

        return saved

    def get_figure_bytes(
        self, result: AnalysisResult, plot_name: str
    ) -> Optional[bytes]:
        """Generate a single plot and return as bytes (for embedding in PDF)."""
        plot_map = {
            "embedding": plot_embedding,
            "distributions": plot_feature_distributions,
            "heatmap": plot_cluster_heatmap,
            "composition": plot_cluster_composition,
            "auroc": plot_auroc_comparison,
            "importance": plot_feature_importance,
            "confusion": plot_confusion_matrix,
            "correlation": plot_correlation_matrix,
            # ISE plots
            "outcome_analysis": plot_outcome_analysis,
            "biomarker_panel": plot_biomarker_panel,
            "signature_card": plot_signature_card,
            "cop_assessment": plot_cop_assessment,
        }

        fn = plot_map.get(plot_name)
        if fn is None:
            logger.warning(f"Unknown plot name: {plot_name}")
            return None

        try:
            fig = fn(result, self.config)
            img_bytes = _fig_to_bytes(fig, fmt="png", dpi=self.config.dpi)
            plt.close(fig)
            return img_bytes
        except Exception as e:
            logger.warning(f"Failed to generate '{plot_name}' as bytes: {e}")
            return None
