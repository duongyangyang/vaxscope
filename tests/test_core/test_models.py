"""Tests for ISE dataclass defaults and field types in core/models.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import pytest
import numpy as np
import pandas as pd

from vaxscope.core.models import (
    OutcomeAnalysisResult,
    BiomarkerThreshold,
    BiomarkerPanelResult,
    SignatureCard,
    CoPAssessmentResult,
    AnalysisResult,
)


class TestOutcomeAnalysisResultDefaults:
    """Tests for OutcomeAnalysisResult dataclass."""

    def test_basic_construction(self):
        r = OutcomeAnalysisResult(outcome_column="prot", outcome_type="binary")
        assert r.p_value == pytest.approx(1.0)
        assert r.test_statistic == pytest.approx(0.0)
        assert r.test_name == ""

    def test_cluster_outcome_table_is_empty_df(self):
        r = OutcomeAnalysisResult(outcome_column="x", outcome_type="binary")
        assert isinstance(r.cluster_outcome_table, pd.DataFrame)
        assert len(r.cluster_outcome_table) == 0

    def test_optional_fields_none_by_default(self):
        r = OutcomeAnalysisResult(outcome_column="x", outcome_type="binary")
        assert r.odds_ratios is None
        assert r.cramers_v is None


class TestBiomarkerThreshold:
    """Tests for BiomarkerThreshold dataclass."""

    def test_all_fields_stored(self):
        t = BiomarkerThreshold(
            biomarker="IgG", optimal_cutoff=125.0,
            sensitivity=0.82, specificity=0.78,
            youden_j=0.60, ppv=0.73, npv=0.86,
        )
        assert t.biomarker == "IgG"
        assert t.optimal_cutoff == pytest.approx(125.0)
        assert t.youden_j == pytest.approx(0.60)
        assert t.ppv == pytest.approx(0.73)

    def test_youden_j_formula(self):
        s, sp = 0.82, 0.78
        expected_j = s + sp - 1
        t = BiomarkerThreshold(
            biomarker="x", optimal_cutoff=1.0,
            sensitivity=s, specificity=sp,
            youden_j=expected_j, ppv=0.8, npv=0.8,
        )
        assert t.youden_j == pytest.approx(expected_j, abs=1e-6)


class TestBiomarkerPanelResultDefaults:
    """Tests for BiomarkerPanelResult dataclass."""

    def test_empty_panel_valid(self):
        r = BiomarkerPanelResult()
        assert r.selected_biomarkers == []
        assert r.panel_auroc == pytest.approx(0.0)
        assert r.thresholds == []

    def test_panel_auroc_ci_default_tuple(self):
        r = BiomarkerPanelResult()
        assert isinstance(r.panel_auroc_ci, tuple)
        assert len(r.panel_auroc_ci) == 2

    def test_panel_auroc_ci_custom(self):
        r = BiomarkerPanelResult(panel_auroc_ci=(0.72, 0.91))
        assert r.panel_auroc_ci[0] == pytest.approx(0.72)
        assert r.panel_auroc_ci[1] == pytest.approx(0.91)

    def test_individual_aurocs_empty_dict(self):
        assert isinstance(BiomarkerPanelResult().individual_aurocs, dict)
        assert len(BiomarkerPanelResult().individual_aurocs) == 0


class TestSignatureCardDefaults:
    """Tests for SignatureCard dataclass."""

    def test_rules_empty_by_default(self):
        assert SignatureCard().rules == []

    def test_metric_defaults_zero(self):
        c = SignatureCard()
        assert c.prediction_probability == pytest.approx(0.0)
        assert c.sensitivity == pytest.approx(0.0)
        assert c.specificity == pytest.approx(0.0)
        assert c.ppv == pytest.approx(0.0)
        assert c.npv == pytest.approx(0.0)

    def test_clinical_action_empty_string(self):
        assert SignatureCard().clinical_action == ""


class TestCoPAssessmentResultDefaults:
    """Tests for CoPAssessmentResult dataclass."""

    def test_criterion_1_defaults_none(self):
        r = CoPAssessmentResult()
        assert r.criterion_1_met is None   # requires treatment column

    def test_criterion_2_defaults_false(self):
        r = CoPAssessmentResult()
        assert r.criterion_2_met is False  # not yet assessed

    def test_criteria_3_4_default_none(self):
        r = CoPAssessmentResult()
        assert r.criterion_3_met is None
        assert r.criterion_4_met is None

    def test_classification_default_correlate_of_risk(self):
        assert CoPAssessmentResult().classification == "correlate_of_risk"

    def test_summary_default_empty(self):
        assert CoPAssessmentResult().summary == ""


class TestAnalysisResultISEFields:
    """Tests for ISE fields added to AnalysisResult."""

    def test_ise_fields_none_by_default(self):
        r = AnalysisResult(original_data=pd.DataFrame({"a": [1, 2]}))
        assert r.outcome_analysis is None
        assert r.biomarker_panel is None
        assert r.signature_card is None
        assert r.cop_assessment is None

    def test_clustering_data_none_by_default(self):
        r = AnalysisResult(original_data=pd.DataFrame({"a": [1, 2]}))
        assert r.clustering_data is None

    def test_validation_metadata_empty_dict(self):
        r = AnalysisResult(original_data=pd.DataFrame({"a": [1, 2]}))
        assert isinstance(r.validation_metadata, dict)
        assert len(r.validation_metadata) == 0
