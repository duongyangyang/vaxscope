"""
VaxScope Test Suite — Integration & Core Tests

Contains: core utils, config, pipeline integration, visualization, pipeline+ISE integration.
Stage-level tests are in tests/test_stages/.
ISE unit tests are in tests/test_stages/test_outcome/ and tests/test_stages/test_panel/.
Model/config tests are in tests/test_core/.

Run with: pytest tests/ -v
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

# Add src to path for direct testing without install
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from vaxscope.config.settings import (
    VaxScopeConfig, PreprocessingConfig, ReductionConfig,
    ClusteringConfig, EvaluationConfig, SelectionConfig, LLMConfig,
)
from vaxscope.core.models import (
    AnalysisResult, ClusterResult,
    BiomarkerPanelResult, SignatureCard, CoPAssessmentResult,
)
from vaxscope.core.utils import (
    normalize_scores, validate_dataframe, cast_non_numeric_to_na,
    generate_file_header, get_numeric_columns,
)


# ── Core Utility Tests ────────────────────────────────────────────────────────

class TestCoreUtils:
    """Tests for vaxscope.core.utils functions."""

    def test_normalize_scores_basic(self):
        scores = np.array([0.0, 0.5, 1.0, 2.0])
        normalized = normalize_scores(scores)
        assert normalized.min() == pytest.approx(0.0)
        assert normalized.max() == pytest.approx(1.0)

    def test_normalize_scores_constant(self):
        scores = np.array([3.0, 3.0, 3.0])
        normalized = normalize_scores(scores)
        assert all(n == pytest.approx(0.5) for n in normalized)

    def test_validate_dataframe_valid(self, synthetic_data):
        errors = validate_dataframe(synthetic_data)
        assert len(errors) == 0

    def test_validate_dataframe_too_few_rows(self):
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        errors = validate_dataframe(df, min_rows=10)
        assert any("rows" in e for e in errors)

    def test_validate_dataframe_no_numeric(self):
        df = pd.DataFrame({"a": ["x", "y", "z", "w", "v"], "b": ["1", "2", "3", "4", "5"]})
        errors = validate_dataframe(df, require_numeric=True)
        assert any("numeric" in e.lower() for e in errors)

    def test_cast_non_numeric_to_na(self):
        df = pd.DataFrame({
            "numeric": [1.0, 2.0, 3.0],
            "string_num": ["1.5", "2.5", "3.5"],
            "mixed": ["1", "abc", "3"],
            "exclude": ["A", "B", "C"],
        })
        result = cast_non_numeric_to_na(df, exclude_columns=["exclude"])
        assert pd.api.types.is_numeric_dtype(result["numeric"])
        assert result["mixed"].isna().sum() == 1  # "abc" -> NaN
        assert (result["exclude"] == ["A", "B", "C"]).all()

    def test_generate_file_header(self, synthetic_data):
        header = generate_file_header(synthetic_data)
        assert "original" in header.columns
        assert "remapped" in header.columns
        assert len(header) == len(synthetic_data.columns)
        assert header["remapped"].tolist() == [
            f"column{i}" for i in range(len(synthetic_data.columns))
        ]

    def test_get_numeric_columns(self, synthetic_data):
        numeric_cols = get_numeric_columns(synthetic_data)
        assert "group_var" not in numeric_cols
        assert all(f"feature_{i}" in numeric_cols for i in range(15))

    def test_get_numeric_columns_with_exclude(self, synthetic_data):
        numeric_cols = get_numeric_columns(synthetic_data, exclude=["feature_0", "feature_1"])
        assert "feature_0" not in numeric_cols
        assert "feature_1" not in numeric_cols
        assert "feature_2" in numeric_cols


# ── Configuration Tests ───────────────────────────────────────────────────────

class TestConfig:
    """Tests for VaxScopeConfig."""

    def test_default_config_creation(self):
        config = VaxScopeConfig()
        assert config.clustering.method == "auto"
        assert config.reduction.method == "tsne"
        assert config.random_state == 1337

    def test_config_from_dict(self):
        config_dict = {
            "clustering": {"method": "hierarchical", "n_clusters": 5},
            "reduction": {"method": "umap"},
        }
        config = VaxScopeConfig.from_dict(config_dict)
        assert config.clustering.method == "hierarchical"
        assert config.clustering.n_clusters == 5
        assert config.reduction.method == "umap"

    def test_llm_config_openai_env(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "test-key-123")
        cfg = LLMConfig(provider="openai")
        assert cfg.api_key == "test-key-123"

    def test_llm_config_deepseek_defaults(self):
        cfg = LLMConfig(provider="deepseek", api_key="ds-key")
        assert cfg.api_base_url == "https://api.deepseek.com/v1"
        assert cfg.model == "deepseek-chat"

    def test_config_to_dict_roundtrip(self):
        config = VaxScopeConfig()
        config_dict = config.to_dict()
        assert "clustering" in config_dict
        assert "reduction" in config_dict
        assert config_dict["clustering"]["method"] == "auto"


# ── Full Pipeline Integration Tests ──────────────────────────────────────────

class TestPipelineIntegration:
    """End-to-end integration tests for the full pipeline."""

    def test_full_pipeline_minimal(self, minimal_data, default_config):
        from vaxscope.pipeline import VaxScopePipeline

        pipeline = VaxScopePipeline(config=default_config)
        result = pipeline.run(
            data=minimal_data,
            run_ml=False,
            run_interpretation=False,
        )

        assert result is not None
        assert result.original_data is not None
        assert result.preprocessed_data is not None
        assert result.reduction_result is not None
        assert result.best_cluster is not None
        assert result.clustered_data is not None
        assert "vaxscope_cluster" in result.clustered_data.columns

    def test_full_pipeline_with_ml(self, synthetic_data, default_config):
        from vaxscope.pipeline import VaxScopePipeline

        default_config.preprocessing.grouping_variables = ["group_var"]
        default_config.selection.training_timeout = 30
        default_config.selection.packages = ["random_forest"]

        pipeline = VaxScopePipeline(config=default_config)
        result = pipeline.run(
            data=synthetic_data,
            run_ml=True,
            run_interpretation=False,
        )

        assert result.ml_results is not None
        assert len(result.ml_results) > 0
        assert result.best_ml_model is not None

    def test_pipeline_warnings_preserved(self, default_config):
        from vaxscope.pipeline import VaxScopePipeline

        df = pd.DataFrame(np.random.randn(20, 5), columns=[f"f{i}" for i in range(5)])

        pipeline = VaxScopePipeline(config=default_config)
        result = pipeline.run(data=df, run_ml=False, run_interpretation=False)

        assert result is not None
        assert isinstance(result.pipeline_log, list)
        assert isinstance(result.warnings, list)

    def test_cluster_profiles_computed(self, synthetic_data, default_config):
        from vaxscope.pipeline import VaxScopePipeline

        default_config.preprocessing.grouping_variables = ["group_var"]
        pipeline = VaxScopePipeline(config=default_config)
        result = pipeline.run(
            data=synthetic_data,
            run_ml=False,
            run_interpretation=False,
        )

        assert result.cluster_profiles is not None
        assert isinstance(result.cluster_profiles, pd.DataFrame)

    def test_analysis_result_cluster_summary(self, synthetic_data, default_config):
        from vaxscope.pipeline import VaxScopePipeline

        default_config.preprocessing.grouping_variables = ["group_var"]
        pipeline = VaxScopePipeline(config=default_config)
        result = pipeline.run(
            data=synthetic_data,
            run_ml=False,
            run_interpretation=False,
        )

        summary = result.get_cluster_summary()
        assert summary is None or isinstance(summary, pd.DataFrame)


# ── Visualization Tests ───────────────────────────────────────────────────────

class TestVisualization:
    """Tests for the visualization module."""

    @pytest.fixture
    def mock_result(self, synthetic_data):
        """Create a mock AnalysisResult for visualization testing."""
        from vaxscope.core.models import ReductionResult

        np.random.seed(42)
        n = len(synthetic_data)
        embeddings = np.random.randn(n, 2)
        labels = np.tile([0, 1, 2], n // 3 + 1)[:n]

        reduction = ReductionResult(
            embeddings=embeddings,
            method="tsne",
            perplexity=30.0,
        )
        cluster = ClusterResult(
            labels=labels,
            n_clusters=3,
            method="louvain",
            modularity=0.7,
            silhouette_score=0.4,
            cluster_sizes={0: 50, 1: 50, 2: 50},
            centroids=pd.DataFrame({
                "cluster": [0, 1, 2],
                "dim1": [0.0, 1.0, -1.0],
                "dim2": [0.0, 1.0, -1.0],
                "n_samples": [50, 50, 50],
                "label": ["0 - 50", "1 - 50", "2 - 50"],
            }),
        )

        result = AnalysisResult(original_data=synthetic_data)
        result.reduction_result = reduction
        result.best_cluster = cluster

        clustered = synthetic_data.copy()
        clustered["vaxscope_cluster"] = labels
        result.clustered_data = clustered
        result.preprocessed_data = synthetic_data.copy()

        return result

    def test_embedding_plot(self, mock_result):
        import matplotlib.pyplot as plt
        from vaxscope.visualization import plot_embedding
        from vaxscope.config.settings import VisualizationConfig

        config = VisualizationConfig(dpi=72, figure_size=(8, 6))
        fig = plot_embedding(mock_result, config)

        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_cluster_heatmap(self, mock_result):
        import matplotlib.pyplot as plt
        from vaxscope.visualization import plot_cluster_heatmap
        from vaxscope.config.settings import VisualizationConfig

        config = VisualizationConfig(dpi=72)
        fig = plot_cluster_heatmap(mock_result, config, n_features=10)

        assert fig is not None
        plt.close(fig)

    def test_cluster_composition(self, mock_result):
        import matplotlib.pyplot as plt
        from vaxscope.visualization import plot_cluster_composition
        from vaxscope.config.settings import VisualizationConfig

        config = VisualizationConfig(dpi=72)
        fig = plot_cluster_composition(mock_result, config)

        assert fig is not None
        plt.close(fig)

    def test_visualization_engine_generate_all(self, mock_result, tmp_path):
        from vaxscope.visualization.plotter import VisualizationEngine
        from vaxscope.config.settings import VisualizationConfig

        config = VisualizationConfig(dpi=72, output_format="png")
        engine = VisualizationEngine(config)

        saved = engine.generate_all(mock_result, str(tmp_path))

        assert isinstance(saved, dict)
        assert len(saved) > 0
        for name, path in saved.items():
            from pathlib import Path as P
            assert P(path).exists(), f"Plot file not found: {path}"


# ── Pipeline + ISE Integration Tests ─────────────────────────────────────────

class TestPipelineWithOutcome:
    """Integration tests: full pipeline with outcome_column."""

    def test_pipeline_with_outcome(self, synthetic_data_with_outcome):
        from vaxscope.pipeline import VaxScopePipeline
        from vaxscope.config.settings import VaxScopeConfig

        config = VaxScopeConfig()
        config.clustering.method = "louvain"
        config.clustering.target_clusters_range = [2, 4]
        config.clustering.resolution_increments = [0.1, 0.3]
        config.clustering.min_modularities = [0.3, 0.5]
        config.reduction.max_iter = 300
        config.reduction.perplexity = 10.0
        config.selection.packages = ["random_forest"]
        config.selection.training_timeout = 30
        config.selection.use_cv = False  # speed
        config.panel_discovery.stability_n_iter = 20
        config.panel_discovery.stability_threshold = 0.2
        config.panel_discovery.max_panel_size = 3
        config.panel_discovery.bootstrap_n = 30
        config.cop.mediation_bootstrap_n = 30
        config.verbose = False

        pipeline = VaxScopePipeline(config=config)
        result = pipeline.run(
            data=synthetic_data_with_outcome,
            run_ml=True,
            run_feature_analysis=False,
            run_interpretation=False,
            outcome_column="protected",
            treatment_column="treatment",
        )

        assert result.best_cluster is not None
        assert result.ml_results is not None
        assert result.outcome_analysis is not None
        assert result.outcome_analysis.outcome_type == "binary"
        assert result.biomarker_panel is not None
        assert len(result.biomarker_panel.selected_biomarkers) > 0
        assert result.cop_assessment is not None
        assert result.cop_assessment.classification in {
            "absolute_cop", "relative_cop", "correlate_of_risk", "not_established"
        }

    def test_pipeline_without_outcome_backward_compat(self, synthetic_data_with_outcome):
        """Pipeline without outcome_column should skip ISE stages."""
        from vaxscope.pipeline import VaxScopePipeline
        from vaxscope.config.settings import VaxScopeConfig

        config = VaxScopeConfig()
        config.clustering.method = "louvain"
        config.clustering.target_clusters_range = [2, 4]
        config.clustering.resolution_increments = [0.1, 0.3]
        config.clustering.min_modularities = [0.3, 0.5]
        config.reduction.max_iter = 300
        config.reduction.perplexity = 10.0
        config.verbose = False

        pipeline = VaxScopePipeline(config=config)
        result = pipeline.run(
            data=synthetic_data_with_outcome,
            run_ml=False,
            run_interpretation=False,
        )

        assert result.best_cluster is not None
        assert result.outcome_analysis is None
        assert result.biomarker_panel is None
        assert result.signature_card is None


# ── ISE Visualization Tests ───────────────────────────────────────────────────

class TestISEVisualization:
    """Tests for ISE-specific visualization functions (Stages 7-10)."""

    @pytest.fixture
    def ise_result(self, synthetic_data):
        """AnalysisResult with all four ISE fields populated."""
        from vaxscope.core.models import (
            ReductionResult, OutcomeAnalysisResult,
            BiomarkerPanelResult, SignatureCard, CoPAssessmentResult,
        )

        np.random.seed(42)
        n = len(synthetic_data)
        labels = np.tile([0, 1, 2], n // 3 + 1)[:n]

        result = AnalysisResult(original_data=synthetic_data)
        result.preprocessed_data = synthetic_data.copy()
        result.reduction_result = ReductionResult(
            embeddings=np.random.randn(n, 2),
            method="tsne",
        )
        result.best_cluster = ClusterResult(
            labels=labels,
            n_clusters=3,
            method="hierarchical",
            silhouette_score=0.45,
            cluster_sizes={0: 50, 1: 50, 2: 50},
        )
        clustered = synthetic_data.copy()
        clustered["vaxscope_cluster"] = labels
        result.clustered_data = clustered

        result.outcome_analysis = OutcomeAnalysisResult(
            outcome_column="protected",
            outcome_type="binary",
            cluster_outcome_table=pd.DataFrame(
                {
                    "cluster": [0, 1, 2],
                    "n": [50, 50, 50],
                    "positive": [10, 30, 45],
                    "rate": [0.20, 0.60, 0.90],
                }
            ),
            p_value=0.001,
        )
        result.biomarker_panel = BiomarkerPanelResult(
            selected_biomarkers=["feature_0", "feature_1", "feature_2"],
            importances=pd.Series(
                {"feature_0": 0.5, "feature_1": 0.35, "feature_2": 0.15}
            ),
            panel_auroc=0.88,
            panel_auroc_ci=(0.81, 0.95),
            individual_aurocs={
                "feature_0": 0.82,
                "feature_1": 0.76,
                "feature_2": 0.68,
            },
            stepwise_aurocs=[0.82, 0.86, 0.88],
        )
        result.signature_card = SignatureCard(
            rules=[
                "IF feature_0 >= 1.2 THEN protected",
                "IF feature_1 >= 0.8 THEN protected",
            ],
            sensitivity=0.84,
            specificity=0.78,
            ppv=0.80,
            npv=0.82,
            panel_auroc=0.88,
            clinical_action="High-response immune profile — candidate for reduced dosing.",
        )
        result.cop_assessment = CoPAssessmentResult(
            criterion_2_met=True,
            classification="correlate_of_risk",
            summary="Panel meets criterion 2; classified as correlate of risk.",
        )
        return result

    def test_plot_outcome_analysis_returns_figure(self, ise_result):
        """plot_outcome_analysis returns a Figure without raising."""
        import matplotlib.pyplot as plt
        from vaxscope.visualization import plot_outcome_analysis
        from vaxscope.config.settings import VisualizationConfig

        config = VisualizationConfig(dpi=72)
        fig = plot_outcome_analysis(ise_result, config)

        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_outcome_analysis_raises_without_data(self, synthetic_data):
        """plot_outcome_analysis raises ValueError when outcome_analysis is None."""
        from vaxscope.visualization import plot_outcome_analysis
        from vaxscope.config.settings import VisualizationConfig

        bare_result = AnalysisResult(original_data=synthetic_data)
        config = VisualizationConfig(dpi=72)

        with pytest.raises(ValueError, match="outcome_analysis is None"):
            plot_outcome_analysis(bare_result, config)

    def test_plot_biomarker_panel_returns_figure(self, ise_result):
        """plot_biomarker_panel returns a Figure without raising."""
        import matplotlib.pyplot as plt
        from vaxscope.visualization import plot_biomarker_panel
        from vaxscope.config.settings import VisualizationConfig

        config = VisualizationConfig(dpi=72)
        fig = plot_biomarker_panel(ise_result, config)

        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_signature_card_returns_figure(self, ise_result):
        """plot_signature_card returns a Figure without raising."""
        import matplotlib.pyplot as plt
        from vaxscope.visualization import plot_signature_card
        from vaxscope.config.settings import VisualizationConfig

        config = VisualizationConfig(dpi=72)
        fig = plot_signature_card(ise_result, config)

        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_cop_assessment_returns_figure(self, ise_result):
        """plot_cop_assessment returns a Figure without raising."""
        import matplotlib.pyplot as plt
        from vaxscope.visualization import plot_cop_assessment
        from vaxscope.config.settings import VisualizationConfig

        config = VisualizationConfig(dpi=72)
        fig = plot_cop_assessment(ise_result, config)

        assert fig is not None
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_visualization_engine_includes_ise_plots(self, ise_result, tmp_path):
        """VisualizationEngine.generate_all saves ISE plots when fields are set."""
        from vaxscope.visualization.plotter import VisualizationEngine
        from vaxscope.config.settings import VisualizationConfig

        config = VisualizationConfig(dpi=72, output_format="png")
        engine = VisualizationEngine(config)
        saved = engine.generate_all(ise_result, str(tmp_path))

        assert isinstance(saved, dict)
        ise_keys = {"outcome_analysis", "biomarker_panel", "signature_card", "cop_assessment"}
        found = ise_keys.intersection(saved.keys())
        assert len(found) > 0, (
            f"Expected at least one ISE plot key in saved dict, got: {list(saved.keys())}"
        )
        for key in found:
            assert Path(saved[key]).exists(), f"ISE plot file missing: {saved[key]}"

    def test_plot_outcome_analysis_save_path(self, ise_result, tmp_path):
        """plot_outcome_analysis writes a file when save_path is given."""
        import matplotlib.pyplot as plt
        from vaxscope.visualization import plot_outcome_analysis
        from vaxscope.config.settings import VisualizationConfig

        save_path = str(tmp_path / "outcome.png")
        config = VisualizationConfig(dpi=72)
        fig = plot_outcome_analysis(ise_result, config, save_path=save_path)

        assert Path(save_path).exists()
        assert Path(save_path).stat().st_size > 0
        plt.close(fig)
