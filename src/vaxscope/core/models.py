"""
VaxScope Core Data Models
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Tuple
import numpy as np
import pandas as pd


@dataclass
class ReductionResult:
    """Result from dimensionality reduction stage."""
    embeddings: np.ndarray
    method: str
    perplexity: Optional[float] = None
    n_iter: Optional[int] = None
    kl_divergence: Optional[float] = None
    explained_variance_ratio: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ClusterResult:
    """Result from a single clustering run."""
    labels: np.ndarray
    n_clusters: int
    method: str
    modularity: Optional[float] = None
    silhouette_score: Optional[float] = None
    davies_bouldin_index: Optional[float] = None
    calinski_harabasz_index: Optional[float] = None
    resolution: Optional[float] = None
    min_modularity: Optional[float] = None
    centroids: Optional[pd.DataFrame] = None
    cluster_sizes: Optional[Dict[int, int]] = None
    composite_score: Optional[float] = None   # normalized composite score
    auto_selected_k: Optional[int] = None     # k chosen by auto-detection
    stability_score: Optional[float] = None   # bootstrap ARI stability (0-1)
    clustering_space: str = "feature"          # "feature" or "embedding"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def method_display_name(self) -> str:
        """Human-readable method name for reports."""
        names = {
            "louvain": "Louvain Community Detection",
            "leiden": "Leiden Community Detection",
            "louvain_fallback": "Agglomerative (Louvain fallback)",
            "hierarchical": "Hierarchical Clustering (Ward)",
            "density": "DBSCAN Density-Based",
            "gmm": "Gaussian Mixture Model",
            "mclust": "Gaussian Mixture Model",
        }
        return names.get(self.method, self.method.title())


@dataclass
class FeatureTestResult:
    """Statistical test result for one feature across clusters."""
    feature: str
    test_name: str                       # "anova" or "kruskal"
    statistic: float
    p_value: float
    adjusted_p_value: Optional[float]    # BH-corrected
    effect_size: Optional[float]         # eta^2 or epsilon^2
    significant: bool
    effect_size_interpretation: str = ""  # "negligible"/"small"/"medium"/"large"
    cluster_means: Dict[int, float] = field(default_factory=dict)
    cluster_stds: Dict[int, float] = field(default_factory=dict)


@dataclass
class FeatureAnalysisResult:
    """
    Complete feature contribution analysis.
    Explains which features drive cluster separation.
    """
    # Statistical tests (one row per feature)
    test_results: List[FeatureTestResult] = field(default_factory=list)

    # Summary DataFrame sorted by effect size
    feature_ranking: Optional[pd.DataFrame] = None  # columns: feature, test, p_adj, effect_size, significant

    # SHAP values from best ML model
    shap_values: Optional[np.ndarray] = None
    shap_feature_names: Optional[List[str]] = None
    shap_mean_abs: Optional[pd.Series] = None        # mean |SHAP| per feature

    # Pairwise cluster discrimination
    pairwise_features: Optional[pd.DataFrame] = None  # top features separating each cluster pair

    # Number of significantly different features
    n_significant: int = 0
    total_features_tested: int = 0

    # Method used
    stat_test_used: str = "kruskal"

    # Validation caveats for double-dipping awareness
    validation_caveats: List[str] = field(default_factory=list)


@dataclass
class MLModelResult:
    """Result from a single ML model training run."""
    model_name: str
    trained_model: Any
    auroc: Optional[float] = None
    weighted_auroc: Optional[float] = None
    macro_f1: Optional[float] = None
    accuracy: Optional[float] = None
    confusion_matrix: Optional[np.ndarray] = None
    classification_report: Optional[str] = None
    feature_importances: Optional[pd.Series] = None
    predictions: Optional[np.ndarray] = None
    probabilities: Optional[np.ndarray] = None
    is_binary: bool = False
    validation_type: str = "cluster_separability"
    validation_note: str = (
        "AUROC measures cluster separability in feature space, not biological validity. "
        "High AUROC confirms clusters are well-separated but does not prove biological meaning."
    )
    cv_scores: Optional[List[float]] = None      # per-fold AUROC from k-fold CV
    cv_mean: Optional[float] = None               # mean AUROC across folds
    cv_std: Optional[float] = None                # std AUROC across folds
    auroc_ci_lower: Optional[float] = None        # 95% CI lower bound (bootstrap)
    auroc_ci_upper: Optional[float] = None        # 95% CI upper bound (bootstrap)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ── ISE Result Models (Stages 7-10) ──────────────────────────────────────────

@dataclass
class OutcomeAnalysisResult:
    """Result from Stage 7: Outcome Linking."""
    outcome_column: str
    outcome_type: str                                # "binary" / "continuous"
    cluster_outcome_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    odds_ratios: Optional[pd.DataFrame] = None       # OR, CI, p per cluster (binary only)
    cramers_v: Optional[float] = None                # effect size (categorical)
    test_statistic: float = 0.0
    test_name: str = ""                              # "Fisher's exact" / "Chi-squared" / "Kruskal-Wallis"
    p_value: float = 1.0


@dataclass
class BiomarkerThreshold:
    """Optimal threshold for a single biomarker."""
    biomarker: str
    optimal_cutoff: float
    sensitivity: float
    specificity: float
    youden_j: float
    ppv: float
    npv: float


@dataclass
class BiomarkerPanelResult:
    """Result from Stage 8-9: Biomarker Panel Discovery + Threshold Optimization."""
    selected_biomarkers: List[str] = field(default_factory=list)
    importances: Optional[pd.Series] = None
    panel_auroc: float = 0.0
    panel_auroc_ci: Tuple[float, float] = (0.0, 0.0)
    individual_aurocs: Dict[str, float] = field(default_factory=dict)
    thresholds: List[BiomarkerThreshold] = field(default_factory=list)
    selection_method: str = "stability_selection"
    stepwise_aurocs: List[float] = field(default_factory=list)


@dataclass
class SignatureCard:
    """Interpretable immune signature rule card."""
    rules: List[str] = field(default_factory=list)
    prediction_probability: float = 0.0
    sensitivity: float = 0.0
    specificity: float = 0.0
    ppv: float = 0.0
    npv: float = 0.0
    panel_auroc: float = 0.0
    panel_auroc_ci: Tuple[float, float] = (0.0, 0.0)
    clinical_action: str = ""


@dataclass
class CoPAssessmentResult:
    """Result from Stage 10: Correlate of Protection Assessment (Prentice criteria)."""
    criterion_1_met: Optional[bool] = None           # vaccine affects marker (needs treatment)
    criterion_1_evidence: Optional[str] = None
    criterion_2_met: bool = False                    # marker predicts outcome
    criterion_2_evidence: str = ""
    criterion_3_met: Optional[bool] = None           # marker explains vaccine effect (mediation)
    criterion_3_evidence: Optional[str] = None
    criterion_4_met: Optional[bool] = None           # full surrogate
    criterion_4_evidence: Optional[str] = None
    ve_explained_proportion: Optional[float] = None  # % of vaccine efficacy explained
    classification: str = "correlate_of_risk"        # "absolute_cop" / "relative_cop" / "correlate_of_risk"
    summary: str = ""


@dataclass
class AnalysisResult:
    """Complete result from the VaxScope analysis pipeline."""
    original_data: pd.DataFrame
    preprocessed_data: Optional[pd.DataFrame] = None

    reduction_result: Optional[ReductionResult] = None
    cluster_results: Optional[List[ClusterResult]] = None  # all candidates
    best_cluster: Optional[ClusterResult] = None
    ml_results: Optional[List[MLModelResult]] = None
    best_ml_model: Optional[MLModelResult] = None

    clustered_data: Optional[pd.DataFrame] = None
    ml_ready_data: Optional[pd.DataFrame] = None

    llm_interpretation: Optional[str] = None
    cluster_profiles: Optional[pd.DataFrame] = None
    feature_analysis: Optional[FeatureAnalysisResult] = None

    clustering_data: Optional[np.ndarray] = None  # feature-space data used for clustering
    validation_metadata: Dict[str, Any] = field(default_factory=dict)

    # ISE results (Stages 7-10) — populated when outcome_column is provided
    outcome_analysis: Optional[OutcomeAnalysisResult] = None
    biomarker_panel: Optional[BiomarkerPanelResult] = None
    signature_card: Optional[SignatureCard] = None
    cop_assessment: Optional[CoPAssessmentResult] = None

    config: Optional[Any] = None
    pipeline_log: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def add_log(self, message: str):
        self.pipeline_log.append(message)

    def add_warning(self, message: str):
        self.warnings.append(f"WARNING: {message}")

    def get_cluster_summary(self) -> Optional[pd.DataFrame]:
        if self.best_cluster is None or self.clustered_data is None:
            return None
        cluster_col = "vaxscope_cluster"
        if cluster_col not in self.clustered_data.columns:
            return None
        numeric_cols = self.clustered_data.select_dtypes(include=[np.number]).columns
        numeric_cols = [c for c in numeric_cols if c != cluster_col]
        summary = self.clustered_data.groupby(cluster_col)[numeric_cols].agg(["mean", "std", "count"])
        return summary
