"""VaxScope visualization module."""
from vaxscope.visualization.plotter import (
    VisualizationEngine,
    plot_embedding,
    plot_feature_distributions,
    plot_cluster_heatmap,
    plot_auroc_comparison,
    plot_feature_importance,
    plot_cluster_composition,
    plot_confusion_matrix,
    plot_correlation_matrix,
    # ISE visualization (Stages 7-10)
    plot_outcome_analysis,
    plot_biomarker_panel,
    plot_signature_card,
    plot_cop_assessment,
)

__all__ = [
    "VisualizationEngine",
    "plot_embedding",
    "plot_feature_distributions",
    "plot_cluster_heatmap",
    "plot_auroc_comparison",
    "plot_feature_importance",
    "plot_cluster_composition",
    "plot_confusion_matrix",
    "plot_correlation_matrix",
    # ISE
    "plot_outcome_analysis",
    "plot_biomarker_panel",
    "plot_signature_card",
    "plot_cop_assessment",
]
