"""Tests for ThresholdOptimizer stage."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))

import pytest
import numpy as np
import pandas as pd

from vaxscope.config.settings import PanelDiscoveryConfig


class TestThresholdOptimizer:
    """Tests for Stage 9: Threshold Optimization."""

    def test_youden_threshold(self, synthetic_data_with_outcome):
        from vaxscope.stages.panel import ThresholdOptimizer

        optimizer = ThresholdOptimizer()
        features = synthetic_data_with_outcome[["feature_0", "feature_1", "feature_2"]]
        outcome = synthetic_data_with_outcome["protected"]

        thresholds = optimizer.optimize(features=features, outcome=outcome)

        assert len(thresholds) > 0
        for t in thresholds:
            assert 0.0 <= t.sensitivity <= 1.0
            assert 0.0 <= t.specificity <= 1.0
            assert 0.0 <= t.ppv <= 1.0
            assert 0.0 <= t.npv <= 1.0
            assert t.youden_j >= -1.0

    def test_signature_card(self, synthetic_data_with_outcome):
        from vaxscope.stages.panel import PanelDiscovery, ThresholdOptimizer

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

        optimizer = ThresholdOptimizer()
        panel_cols = [c for c in panel.selected_biomarkers if c in features.columns]
        panel.thresholds = optimizer.optimize(
            features=features[panel_cols],
            outcome=outcome,
        )

        card = optimizer.build_signature_card(
            features=features, outcome=outcome, panel=panel,
        )

        assert card is not None
        assert len(card.rules) > 0
        assert 0.0 <= card.sensitivity <= 1.0
        assert 0.0 <= card.specificity <= 1.0
        assert card.clinical_action != ""


class TestThresholdOptimizerEdgeCases:
    """Edge-case tests for ThresholdOptimizer."""

    def test_threshold_within_data_range(self, synthetic_data_with_outcome):
        """optimal_cutoff must be within [min, max] of the feature."""
        from vaxscope.stages.panel import ThresholdOptimizer

        optimizer = ThresholdOptimizer()
        features = synthetic_data_with_outcome[["feature_0"]]
        outcome = synthetic_data_with_outcome["protected"]

        thresholds = optimizer.optimize(features=features, outcome=outcome)

        assert len(thresholds) == 1
        t = thresholds[0]
        feat_min = features["feature_0"].min()
        feat_max = features["feature_0"].max()
        assert feat_min <= t.optimal_cutoff <= feat_max

    def test_youden_j_equals_sens_plus_spec_minus_one(self, synthetic_data_with_outcome):
        """youden_j == sensitivity + specificity - 1 (within tolerance)."""
        from vaxscope.stages.panel import ThresholdOptimizer

        optimizer = ThresholdOptimizer()
        features = synthetic_data_with_outcome[["feature_1"]]
        outcome = synthetic_data_with_outcome["protected"]

        thresholds = optimizer.optimize(features=features, outcome=outcome)

        assert len(thresholds) >= 1
        t = thresholds[0]
        expected = t.sensitivity + t.specificity - 1.0
        assert t.youden_j == pytest.approx(expected, abs=1e-4)

    def test_signature_card_has_rules(self, synthetic_data_with_outcome):
        """Signature card built from a valid panel must have at least one rule."""
        from vaxscope.stages.panel import PanelDiscovery, ThresholdOptimizer

        config = PanelDiscoveryConfig(
            stability_n_iter=10, stability_threshold=0.1, max_panel_size=2, bootstrap_n=20,
        )
        features = synthetic_data_with_outcome.drop(columns=["protected", "treatment"])
        outcome = synthetic_data_with_outcome["protected"]
        panel = PanelDiscovery(config=config).discover(features=features, outcome=outcome)

        optimizer = ThresholdOptimizer()
        panel_cols = [c for c in panel.selected_biomarkers if c in features.columns]
        if panel_cols:
            panel.thresholds = optimizer.optimize(
                features=features[panel_cols], outcome=outcome,
            )
            card = optimizer.build_signature_card(
                features=features, outcome=outcome, panel=panel,
            )
            assert len(card.rules) > 0
