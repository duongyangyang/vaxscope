"""
VaxScope Configuration Settings
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Literal
import os

logger = logging.getLogger(__name__)

@dataclass
class PreprocessingConfig:
    remove_na: bool = False
    na_threshold: float = 0.5
    methods: List[str] = field(default_factory=lambda: ["median_impute", "scale", "center"])
    excluded_columns: List[str] = field(default_factory=list)
    grouping_variables: List[str] = field(default_factory=list)
    color_variables: List[str] = field(default_factory=list)
    selected_columns: Optional[List[str]] = None
    cut_off_column_size: int = 50000
    categorical_variables: bool = False


@dataclass
class ReductionConfig:
    method: Literal["tsne", "umap", "pca"] = "tsne"
    n_components: int = 2
    perplexity: float = 50.0
    max_iter: int = 700
    theta: float = 0.1
    eta: float = 500.0
    exaggeration_factor: Optional[float] = None
    random_state: int = 1337
    pca_n_components: Optional[int] = None


@dataclass
class ClusteringConfig:
    """
    method = "auto"  → run all 4 methods, select best by composite score.
    auto_n_clusters  → each method searches optimal k via BIC/elbow/silhouette.
    """
    method: str = "auto"  # louvain | hierarchical | density | gmm | mclust | auto
    auto_n_clusters: bool = True

    # Louvain
    resolution_increments: List[float] = field(
        default_factory=lambda: [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    )
    min_modularities: List[float] = field(
        default_factory=lambda: [0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9]
    )
    target_clusters_range: List[int] = field(default_factory=lambda: [3, 6])
    knn_clusters: int = 60

    # Hierarchical / GMM
    linkage: str = "ward"
    n_clusters: int = 3          # fallback when auto_n_clusters=False
    distance_metric: str = "euclidean"

    # DBSCAN
    min_pts_adjustment: float = 1.0
    eps_quantile: float = 0.9
    exclude_outliers: bool = True
    assign_outliers: bool = True

    # Auto mode
    auto_methods: List[str] = field(
        default_factory=lambda: ["louvain", "hierarchical", "gmm", "density"]
    )

    # Stability analysis
    stability_n_bootstrap: int = 20    # number of bootstrap iterations for ARI


@dataclass
class EvaluationConfig:
    pick_best_method: str = "overall"  # modularity | silhouette | overall | simon
    weights: Dict[str, float] = field(
        default_factory=lambda: {"auroc": 0.4, "modularity": 0.2, "silhouette": 0.2, "stability": 0.2}
    )

    def __post_init__(self):
        total = sum(self.weights.values())
        if abs(total - 1.0) > 0.01:
            raise ValueError(
                f"Evaluation weights must sum to 1.0, got {total:.3f}. "
                f"Weights: {self.weights}"
            )


@dataclass
class FeatureAnalysisConfig:
    """Feature contribution analysis: statistical tests + SHAP."""
    run_statistical_tests: bool = True
    stat_test: str = "auto"          # auto | anova | kruskal
    effect_size: bool = True
    run_shap: bool = True
    shap_max_samples: int = 200
    top_n_features: int = 20
    pairwise_analysis: bool = True
    alpha: float = 0.05
    run_permutation_test: bool = False   # permutation-based null distribution
    permutation_n: int = 1000            # number of permutations


@dataclass
class SelectionConfig:
    outcome_column: str = "vaxscope_cluster"
    partition_split: float = 0.7
    packages: List[str] = field(
        default_factory=lambda: ["random_forest", "gradient_boosting", "svm", "logistic"]
    )
    training_timeout: int = 360
    preprocessing: List[str] = field(
        default_factory=lambda: ["scale", "center", "median_impute"]
    )
    random_state: int = 1337
    cv_folds: int = 5                    # stratified k-fold cross-validation
    use_cv: bool = True                  # use k-fold CV instead of single split
    bootstrap_ci: bool = True            # compute bootstrap confidence intervals
    bootstrap_n: int = 1000              # bootstrap iterations for CI


@dataclass
class LLMConfig:
    provider: str = "openai"  # openai | deepseek
    model: str = "gpt-4o"
    api_key: Optional[str] = None
    api_base_url: Optional[str] = None
    max_tokens: int = 4000
    temperature: float = 0.0
    language: str = "English"

    def __post_init__(self):
        if self.provider == "openai" and self.api_key is None:
            self.api_key = os.environ.get("OPENAI_API_KEY")
        elif self.provider == "deepseek":
            if self.api_key is None:
                self.api_key = os.environ.get("DEEPSEEK_API_KEY")
            if self.api_base_url is None:
                self.api_base_url = "https://api.deepseek.com/v1"
            if self.model == "gpt-4o":
                self.model = "deepseek-chat"
        if self.provider and not self.api_key:
            logger.warning(
                "LLM provider '%s' configured but no API key found. "
                "Will use template fallback for interpretation.",
                self.provider,
            )


@dataclass
class ReportConfig:
    output_dir: str = "./vaxscope_reports"
    filename: str = "vaxscope_analysis_report"
    include_llm_interpretation: bool = True
    include_visualizations: bool = True
    include_statistics: bool = True
    include_cluster_profiles: bool = True
    include_feature_analysis: bool = True
    include_pipeline_explanation: bool = True
    title: str = "VaxScope Immunogenicity Analysis Report"
    author: str = "VaxScope Analysis Pipeline"
    institution: str = ""
    logo_path: Optional[str] = None
    color_theme: str = "blue"


@dataclass
class VisualizationConfig:
    figure_size: tuple = (12, 8)
    dpi: int = 150
    color_palette: str = "Set2"
    theme: str = "seaborn-v0_8-whitegrid"
    point_size: float = 1.5
    font_size: int = 12
    legend_position: str = "right"
    aspect_ratio: float = 1.0
    output_format: str = "png"
    transparent_background: bool = False


# ── ISE Config Classes (Stages 7-10) ─────────────────────────────────────────

@dataclass
class OutcomeConfig:
    """Configuration for Stage 7: Outcome Linking."""
    enabled: bool = True


@dataclass
class PanelDiscoveryConfig:
    """Configuration for Stage 8: Biomarker Panel Discovery."""
    method: str = "stability_selection"      # "stability_selection" / "elastic_net"
    max_panel_size: int = 10
    min_panel_size: int = 2
    cv_folds: int = 5
    bootstrap_n: int = 1000
    stability_threshold: float = 0.6        # for stability selection
    stability_n_iter: int = 100             # number of subsampling iterations
    use_boruta: bool = False                # optional dependency (boruta_py)
    random_state: int = 1337


@dataclass
class ThresholdConfig:
    """Configuration for Stage 9: Threshold Optimization."""
    method: str = "youden"                   # "youden" / "cost_sensitive"
    fn_weight: float = 1.0                   # FN cost relative to FP (for cost_sensitive)
    generate_signature_card: bool = True
    tree_max_depth: int = 3                  # for CART rule extraction


@dataclass
class CoPConfig:
    """Configuration for Stage 10: Correlate of Protection Assessment."""
    run_mediation: bool = True               # Baron-Kenny causal mediation
    mediation_bootstrap_n: int = 1000
    random_state: int = 1337


@dataclass
class VaxScopeConfig:
    """Master configuration for the VaxScope pipeline."""
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    reduction: ReductionConfig = field(default_factory=ReductionConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    feature_analysis: FeatureAnalysisConfig = field(default_factory=FeatureAnalysisConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    report: ReportConfig = field(default_factory=ReportConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    # ISE configs (Stages 7-10)
    outcome: OutcomeConfig = field(default_factory=OutcomeConfig)
    panel_discovery: PanelDiscoveryConfig = field(default_factory=PanelDiscoveryConfig)
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    cop: CoPConfig = field(default_factory=CoPConfig)
    random_state: int = 1337
    verbose: bool = True
    n_jobs: int = -1

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "VaxScopeConfig":
        config = cls()
        for key, value in config_dict.items():
            if hasattr(config, key) and isinstance(value, dict):
                section = getattr(config, key)
                for k, v in value.items():
                    if hasattr(section, k):
                        setattr(section, k, v)
        return config

    def to_dict(self) -> Dict[str, Any]:
        import dataclasses
        return dataclasses.asdict(self)
