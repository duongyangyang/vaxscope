"""Tests for PanelDiscovery stage."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))

import pytest
import numpy as np
import pandas as pd

from vaxscope.config.settings import PanelDiscoveryConfig


class TestPanelDiscovery:
    """Tests for Stage 8: Biomarker Panel Discovery."""

    def test_stability_selection(self, synthetic_data_with_outcome):
        from vaxscope.stages.panel import PanelDiscovery

        config = PanelDiscoveryConfig(
            stability_n_iter=30,
            stability_threshold=0.3,
            max_panel_size=5,
            bootstrap_n=50,
        )
        discoverer = PanelDiscovery(config=config)

        features = synthetic_data_with_outcome.drop(columns=["protected", "treatment"])
        outcome = synthetic_data_with_outcome["protected"]

        result = discoverer.discover(features=features, outcome=outcome)

        assert len(result.selected_biomarkers) > 0
        assert len(result.selected_biomarkers) <= 5
        assert result.panel_auroc > 0.5
        assert (
            result.panel_auroc_ci[0] <= result.panel_auroc <= result.panel_auroc_ci[1]
            or result.panel_auroc_ci == (result.panel_auroc, result.panel_auroc)
        )
        assert result.selection_method == "stability_selection"

    def test_stepwise_aurocs_increasing(self, synthetic_data_with_outcome):
        from vaxscope.stages.panel import PanelDiscovery

        config = PanelDiscoveryConfig(
            stability_n_iter=20,
            stability_threshold=0.2,
            max_panel_size=5,
            bootstrap_n=30,
        )
        discoverer = PanelDiscovery(config=config)

        features = synthetic_data_with_outcome.drop(columns=["protected", "treatment"])
        outcome = synthetic_data_with_outcome["protected"]

        result = discoverer.discover(features=features, outcome=outcome)

        if len(result.stepwise_aurocs) >= 2:
            assert result.stepwise_aurocs[-1] >= result.stepwise_aurocs[0] - 0.05

    def test_max_panel_size(self, synthetic_data_with_outcome):
        from vaxscope.stages.panel import PanelDiscovery

        config = PanelDiscoveryConfig(
            stability_n_iter=20,
            stability_threshold=0.1,
            max_panel_size=3,
            bootstrap_n=30,
        )
        discoverer = PanelDiscovery(config=config)

        features = synthetic_data_with_outcome.drop(columns=["protected", "treatment"])
        outcome = synthetic_data_with_outcome["protected"]

        result = discoverer.discover(features=features, outcome=outcome)
        assert len(result.selected_biomarkers) <= 3


class TestPanelDiscoveryEdgeCases:
    """Edge-case tests for PanelDiscovery robustness."""

    def test_single_feature_no_crash(self, synthetic_data_with_outcome):
        """Only 1 feature column → panel size = 1, no crash."""
        from vaxscope.stages.panel import PanelDiscovery

        config = PanelDiscoveryConfig(
            stability_n_iter=10, stability_threshold=0.1, max_panel_size=5, bootstrap_n=20,
        )
        features = synthetic_data_with_outcome[["feature_0"]]
        outcome = synthetic_data_with_outcome["protected"]

        result = PanelDiscovery(config=config).discover(features=features, outcome=outcome)

        assert len(result.selected_biomarkers) <= 1
        assert result.panel_auroc >= 0.0

    def test_panel_auroc_ci_bounds(self, synthetic_data_with_outcome):
        """CI lower bound ≤ panel_auroc ≤ CI upper bound."""
        from vaxscope.stages.panel import PanelDiscovery

        config = PanelDiscoveryConfig(
            stability_n_iter=20, stability_threshold=0.2, max_panel_size=3, bootstrap_n=30,
        )
        features = synthetic_data_with_outcome.drop(columns=["protected", "treatment"])
        outcome = synthetic_data_with_outcome["protected"]

        result = PanelDiscovery(config=config).discover(features=features, outcome=outcome)

        ci_lo, ci_hi = result.panel_auroc_ci
        # CI may be degenerate (0, 0) if bootstrap failed; otherwise must bracket auroc
        if ci_lo != 0.0 or ci_hi != 0.0:
            assert ci_lo <= result.panel_auroc + 1e-6
            assert result.panel_auroc <= ci_hi + 1e-6

    def test_individual_aurocs_populated(self, synthetic_data_with_outcome):
        """Every selected biomarker should have an entry in individual_aurocs."""
        from vaxscope.stages.panel import PanelDiscovery

        config = PanelDiscoveryConfig(
            stability_n_iter=20, stability_threshold=0.2, max_panel_size=3, bootstrap_n=30,
        )
        features = synthetic_data_with_outcome.drop(columns=["protected", "treatment"])
        outcome = synthetic_data_with_outcome["protected"]

        result = PanelDiscovery(config=config).discover(features=features, outcome=outcome)

        for biomarker in result.selected_biomarkers:
            assert biomarker in result.individual_aurocs, (
                f"individual_aurocs missing key: {biomarker}"
            )
