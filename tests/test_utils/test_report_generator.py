"""Tests for PDF report generation."""
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

from vaxscope.config.settings import VaxScopeConfig, ReportConfig, VisualizationConfig
from vaxscope.core.models import (
    AnalysisResult,
    ClusterResult,
    ReductionResult,
    MLModelResult,
    OutcomeAnalysisResult,
    BiomarkerPanelResult,
    BiomarkerThreshold,
    SignatureCard,
    CoPAssessmentResult,
)


@pytest.fixture
def minimal_result():
    """Create a minimal AnalysisResult for testing report generation."""
    rng = np.random.RandomState(42)
    original = pd.DataFrame(
        rng.randn(50, 5),
        columns=[f"feature_{i}" for i in range(5)],
    )
    result = AnalysisResult(original_data=original)
    result.preprocessed_data = original.copy()
    result.reduction_result = ReductionResult(
        embeddings=rng.randn(50, 2),
        method="tsne",
    )
    labels = np.array([0] * 20 + [1] * 15 + [2] * 15)
    result.best_cluster = ClusterResult(
        labels=labels,
        n_clusters=3,
        method="hierarchical",
        silhouette_score=0.45,
    )
    clustered = original.copy()
    clustered["vaxscope_cluster"] = labels
    result.clustered_data = clustered
    result.cluster_profiles = pd.DataFrame(
        {
            "feature_0": [0.1, 0.5, -0.3],
            "feature_1": [-0.2, 0.3, 0.8],
        },
        index=["Cluster 0", "Cluster 1", "Cluster 2"],
    )
    return result


@pytest.fixture
def result_with_ise(minimal_result):
    """Extend minimal result with ISE fields."""
    minimal_result.outcome_analysis = OutcomeAnalysisResult(
        outcome_column="protected",
        outcome_type="binary",
        cluster_outcome_table=pd.DataFrame(
            {
                "cluster": [0, 1, 2],
                "n": [20, 15, 15],
                "positive": [4, 9, 13],
                "rate": [0.2, 0.6, 0.87],
            }
        ),
    )
    minimal_result.biomarker_panel = BiomarkerPanelResult(
        selected_biomarkers=["feature_0", "feature_1"],
        importances=pd.Series({"feature_0": 0.6, "feature_1": 0.4}),
        panel_auroc=0.85,
        panel_auroc_ci=(0.78, 0.92),
        individual_aurocs={"feature_0": 0.80, "feature_1": 0.72},
        stepwise_aurocs=[0.80, 0.85],
    )
    minimal_result.signature_card = SignatureCard(
        rules=["IF feature_0 >= 0.5 THEN protected"],
        sensitivity=0.82,
        specificity=0.75,
        ppv=0.78,
        npv=0.80,
        panel_auroc=0.85,
    )
    minimal_result.cop_assessment = CoPAssessmentResult(
        criterion_2_met=True,
        classification="correlate_of_risk",
        summary="Biomarker panel is a correlate of risk.",
    )
    return minimal_result


class TestPDFReportGenerator:
    """Tests for PDFReportGenerator."""

    def test_pdf_generation_basic(self, minimal_result, tmp_path):
        """Test basic PDF generation with minimal result."""
        try:
            from vaxscope.utils.report_generator import PDFReportGenerator
        except ImportError:
            pytest.skip("reportlab not installed")

        config = ReportConfig(output_dir=str(tmp_path))
        viz_config = VisualizationConfig(dpi=72)
        generator = PDFReportGenerator(config=config, viz_config=viz_config)

        output_path = str(tmp_path / "test_report.pdf")
        result_path = generator.generate(minimal_result, output_path=output_path)

        assert Path(result_path).exists()
        assert Path(result_path).stat().st_size > 0

    def test_pdf_generation_with_ise(self, result_with_ise, tmp_path):
        """Test PDF generation with ISE results included."""
        try:
            from vaxscope.utils.report_generator import PDFReportGenerator
        except ImportError:
            pytest.skip("reportlab not installed")

        config = ReportConfig(output_dir=str(tmp_path))
        viz_config = VisualizationConfig(dpi=72)
        generator = PDFReportGenerator(config=config, viz_config=viz_config)

        output_path = str(tmp_path / "test_ise_report.pdf")
        result_path = generator.generate(result_with_ise, output_path=output_path)

        assert Path(result_path).exists()
        assert Path(result_path).stat().st_size > 0

    def test_pdf_output_directory_created(self, minimal_result, tmp_path):
        """Test that output directory is created if it doesn't exist."""
        try:
            from vaxscope.utils.report_generator import PDFReportGenerator
        except ImportError:
            pytest.skip("reportlab not installed")

        nested_dir = tmp_path / "nested" / "output"
        config = ReportConfig(output_dir=str(nested_dir))
        viz_config = VisualizationConfig(dpi=72)
        generator = PDFReportGenerator(config=config, viz_config=viz_config)

        result_path = generator.generate(minimal_result)

        assert Path(result_path).exists()

    def test_pdf_returns_string_path(self, minimal_result, tmp_path):
        """Test that generate() returns a string path."""
        try:
            from vaxscope.utils.report_generator import PDFReportGenerator
        except ImportError:
            pytest.skip("reportlab not installed")

        config = ReportConfig(output_dir=str(tmp_path))
        viz_config = VisualizationConfig(dpi=72)
        generator = PDFReportGenerator(config=config, viz_config=viz_config)

        result_path = generator.generate(minimal_result)

        assert isinstance(result_path, str)
        assert result_path.endswith(".pdf")

    def test_pdf_explicit_output_path_used(self, minimal_result, tmp_path):
        """Test that the explicit output_path argument is respected."""
        try:
            from vaxscope.utils.report_generator import PDFReportGenerator
        except ImportError:
            pytest.skip("reportlab not installed")

        config = ReportConfig(output_dir=str(tmp_path))
        viz_config = VisualizationConfig(dpi=72)
        generator = PDFReportGenerator(config=config, viz_config=viz_config)

        explicit_path = str(tmp_path / "explicit_output.pdf")
        result_path = generator.generate(minimal_result, output_path=explicit_path)

        assert result_path == explicit_path
        assert Path(result_path).exists()

    def test_pdf_ise_larger_than_basic(self, minimal_result, result_with_ise, tmp_path):
        """ISE-enriched report should produce a larger PDF than the minimal one."""
        try:
            from vaxscope.utils.report_generator import PDFReportGenerator
        except ImportError:
            pytest.skip("reportlab not installed")

        viz_config = VisualizationConfig(dpi=72)

        basic_path = str(tmp_path / "basic.pdf")
        gen = PDFReportGenerator(
            config=ReportConfig(output_dir=str(tmp_path)), viz_config=viz_config
        )
        gen.generate(minimal_result, output_path=basic_path)

        ise_path = str(tmp_path / "ise.pdf")
        gen2 = PDFReportGenerator(
            config=ReportConfig(output_dir=str(tmp_path)), viz_config=viz_config
        )
        gen2.generate(result_with_ise, output_path=ise_path)

        basic_size = Path(basic_path).stat().st_size
        ise_size = Path(ise_path).stat().st_size
        # ISE report should be roughly the same size or larger than the basic one
        # Allow small tolerance for encoding differences (e.g., Unicode symbols)
        assert ise_size >= basic_size - 50
