"""Tests for CoPAssessor stage."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))

import pytest
import numpy as np
import pandas as pd


class TestCoPAssessor:
    """Tests for Stage 10: Correlate of Protection Assessment."""

    def test_without_treatment(self, synthetic_data_with_outcome):
        from vaxscope.stages.outcome import CoPAssessor
        from vaxscope.stages.panel import PanelDiscovery
        from vaxscope.config.settings import PanelDiscoveryConfig, CoPConfig

        config = PanelDiscoveryConfig(
            stability_n_iter=20,
            stability_threshold=0.2,
            max_panel_size=3,
            bootstrap_n=30,
        )
        discoverer = PanelDiscovery(config=config)
        features = synthetic_data_with_outcome.drop(columns=["protected", "treatment"])
        outcome = synthetic_data_with_outcome["protected"]
        panel = discoverer.discover(features=features, outcome=outcome)

        assessor = CoPAssessor(config=CoPConfig(mediation_bootstrap_n=30))
        result = assessor.assess(
            features=features, outcome=outcome, panel=panel, treatment=None,
        )

        assert result.criterion_1_met is None
        assert result.criterion_2_met is True or result.criterion_2_met is False
        assert result.criterion_3_met is None
        assert result.classification in {"correlate_of_risk", "not_established"}

    def test_with_treatment(self, synthetic_data_with_outcome):
        from vaxscope.stages.outcome import CoPAssessor
        from vaxscope.stages.panel import PanelDiscovery
        from vaxscope.config.settings import PanelDiscoveryConfig, CoPConfig

        config = PanelDiscoveryConfig(
            stability_n_iter=20,
            stability_threshold=0.2,
            max_panel_size=3,
            bootstrap_n=30,
        )
        discoverer = PanelDiscovery(config=config)
        features = synthetic_data_with_outcome.drop(columns=["protected", "treatment"])
        outcome = synthetic_data_with_outcome["protected"]
        panel = discoverer.discover(features=features, outcome=outcome)

        assessor = CoPAssessor(config=CoPConfig(mediation_bootstrap_n=30))
        result = assessor.assess(
            features=features,
            outcome=outcome,
            panel=panel,
            treatment=synthetic_data_with_outcome["treatment"],
        )

        assert result.criterion_1_met is not None
        assert result.criterion_2_met is True or result.criterion_2_met is False
        assert result.classification in {
            "absolute_cop", "relative_cop", "correlate_of_risk", "not_established"
        }
        assert result.summary != ""

    def test_classification_logic(self):
        from vaxscope.stages.outcome.cop_assessor import CoPAssessor
        from vaxscope.core.models import CoPAssessmentResult

        assessor = CoPAssessor()

        r = CoPAssessmentResult(
            criterion_1_met=True, criterion_2_met=True,
            criterion_3_met=True, criterion_4_met=True,
        )
        assert assessor._classify(r) == "absolute_cop"

        r = CoPAssessmentResult(
            criterion_1_met=True, criterion_2_met=True,
            criterion_3_met=False, criterion_4_met=False,
        )
        assert assessor._classify(r) == "relative_cop"

        r = CoPAssessmentResult(criterion_2_met=True)
        assert assessor._classify(r) == "correlate_of_risk"

        r = CoPAssessmentResult(criterion_2_met=False)
        assert assessor._classify(r) == "not_established"


class TestCoPAssessorEdgeCases:
    """Edge-case tests for CoPAssessor classification logic."""

    def test_no_treatment_only_criterion_2(self, synthetic_data_with_outcome):
        """Without treatment, criteria 1/3/4 = None → classification is risk/not_established."""
        from vaxscope.stages.outcome import CoPAssessor
        from vaxscope.stages.panel import PanelDiscovery
        from vaxscope.config.settings import PanelDiscoveryConfig, CoPConfig

        config = PanelDiscoveryConfig(
            stability_n_iter=10, stability_threshold=0.1, max_panel_size=2, bootstrap_n=20,
        )
        features = synthetic_data_with_outcome.drop(columns=["protected", "treatment"])
        outcome = synthetic_data_with_outcome["protected"]
        panel = PanelDiscovery(config=config).discover(features=features, outcome=outcome)

        assessor = CoPAssessor(config=CoPConfig(mediation_bootstrap_n=10))
        result = assessor.assess(features=features, outcome=outcome, panel=panel, treatment=None)

        assert result.criterion_1_met is None
        assert result.criterion_3_met is None
        assert result.criterion_4_met is None
        assert result.classification in {"correlate_of_risk", "not_established"}

    def test_classify_c1_c2_true_relative_cop(self):
        """c1=True, c2=True, c3/c4=False → relative_cop."""
        from vaxscope.stages.outcome.cop_assessor import CoPAssessor
        from vaxscope.core.models import CoPAssessmentResult

        assessor = CoPAssessor()
        r = CoPAssessmentResult(
            criterion_1_met=True, criterion_2_met=True,
            criterion_3_met=False, criterion_4_met=None,
        )
        assert assessor._classify(r) == "relative_cop"

    def test_classify_all_none_except_c2_true(self):
        """c2=True, everything else None → correlate_of_risk."""
        from vaxscope.stages.outcome.cop_assessor import CoPAssessor
        from vaxscope.core.models import CoPAssessmentResult

        assessor = CoPAssessor()
        r = CoPAssessmentResult(
            criterion_1_met=None, criterion_2_met=True,
            criterion_3_met=None, criterion_4_met=None,
        )
        assert assessor._classify(r) == "correlate_of_risk"

    def test_classify_absolute_cop_requires_all_four(self):
        """Only absolute CoP when all 4 criteria met."""
        from vaxscope.stages.outcome.cop_assessor import CoPAssessor
        from vaxscope.core.models import CoPAssessmentResult

        assessor = CoPAssessor()
        # 3 out of 4 → not absolute
        r = CoPAssessmentResult(
            criterion_1_met=True, criterion_2_met=True,
            criterion_3_met=True, criterion_4_met=False,
        )
        assert assessor._classify(r) != "absolute_cop"

        # All 4 → absolute
        r.criterion_4_met = True
        assert assessor._classify(r) == "absolute_cop"

    def test_ve_proportion_accessible(self, synthetic_data_with_outcome):
        """ve_explained_proportion is None or a valid float when run."""
        from vaxscope.stages.outcome import CoPAssessor
        from vaxscope.stages.panel import PanelDiscovery
        from vaxscope.config.settings import PanelDiscoveryConfig, CoPConfig

        config = PanelDiscoveryConfig(
            stability_n_iter=10, stability_threshold=0.1, max_panel_size=2, bootstrap_n=20,
        )
        features = synthetic_data_with_outcome.drop(columns=["protected", "treatment"])
        outcome = synthetic_data_with_outcome["protected"]
        panel = PanelDiscovery(config=config).discover(features=features, outcome=outcome)

        assessor = CoPAssessor(config=CoPConfig(mediation_bootstrap_n=10))
        result = assessor.assess(
            features=features,
            outcome=outcome,
            panel=panel,
            treatment=synthetic_data_with_outcome["treatment"],
        )

        if result.ve_explained_proportion is not None:
            assert 0.0 <= result.ve_explained_proportion <= 1.0
