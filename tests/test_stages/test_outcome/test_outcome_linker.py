"""Tests for OutcomeLinker stage."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "src"))

import pytest
import numpy as np
import pandas as pd


class TestOutcomeLinker:
    """Tests for Stage 7: Outcome Linking."""

    def test_binary_outcome(self, synthetic_data_with_outcome, cluster_labels_for_ise):
        from vaxscope.stages.outcome import OutcomeLinker

        linker = OutcomeLinker()
        result = linker.analyze(
            labels=cluster_labels_for_ise,
            outcome=synthetic_data_with_outcome["protected"],
            outcome_column="protected",
        )

        assert result.outcome_type == "binary"
        assert result.outcome_column == "protected"
        assert result.test_name == "Chi-squared"
        assert result.p_value < 0.05
        assert result.cramers_v is not None
        assert result.cramers_v > 0

        table = result.cluster_outcome_table
        assert len(table) == 3
        assert "cluster" in table.columns
        assert "n_positive" in table.columns
        assert "protection_rate" in table.columns

        assert result.odds_ratios is not None
        assert len(result.odds_ratios) == 3
        assert "odds_ratio" in result.odds_ratios.columns

    def test_continuous_outcome(self, cluster_labels_for_ise):
        from vaxscope.stages.outcome import OutcomeLinker

        np.random.seed(99)
        outcome = pd.Series(
            np.concatenate([
                np.random.normal(10, 2, 50),
                np.random.normal(20, 2, 50),
                np.random.normal(30, 2, 50),
            ])
        )

        linker = OutcomeLinker()
        result = linker.analyze(
            labels=cluster_labels_for_ise,
            outcome=outcome,
        )

        assert result.outcome_type == "continuous"
        assert result.test_name == "Kruskal-Wallis"
        assert result.p_value < 0.05
        assert "mean" in result.cluster_outcome_table.columns

    def test_outliers_excluded(self):
        from vaxscope.stages.outcome import OutcomeLinker
        from vaxscope.stages.clustering.clusterer import OUTLIER_LABEL

        labels = np.array([0, 0, 1, 1, OUTLIER_LABEL, OUTLIER_LABEL])
        outcome = pd.Series([0, 1, 1, 1, 0, 0])

        linker = OutcomeLinker()
        result = linker.analyze(labels=labels, outcome=outcome)

        assert len(result.cluster_outcome_table) == 2


class TestOutcomeLinkerEdgeCases:
    """Edge-case tests for OutcomeLinker robustness."""

    def test_single_cluster_no_crash(self):
        """All samples in one cluster → table has 1 row."""
        from vaxscope.stages.outcome import OutcomeLinker

        labels = np.zeros(20, dtype=int)
        outcome = pd.Series(np.random.randint(0, 2, 20))

        linker = OutcomeLinker()
        result = linker.analyze(labels=labels, outcome=outcome)

        assert len(result.cluster_outcome_table) == 1

    def test_all_same_binary_outcome_no_crash(self, cluster_labels_for_ise):
        """All outcome = 0 → no crash (falls through to contingency path)."""
        from vaxscope.stages.outcome import OutcomeLinker

        outcome = pd.Series(np.zeros(150, dtype=int))
        linker = OutcomeLinker()
        result = linker.analyze(labels=cluster_labels_for_ise, outcome=outcome)

        assert result is not None
        assert len(result.cluster_outcome_table) > 0

    def test_continuous_with_nan_handled(self, cluster_labels_for_ise):
        """NaN in continuous outcome → result still computes without crashing."""
        from vaxscope.stages.outcome import OutcomeLinker

        np.random.seed(7)
        values = np.random.normal(0, 1, 150).astype(float)
        values[[5, 60, 110]] = np.nan
        outcome = pd.Series(values)

        linker = OutcomeLinker()
        result = linker.analyze(labels=cluster_labels_for_ise, outcome=outcome)

        assert result is not None
        assert "mean" in result.cluster_outcome_table.columns

    def test_float_binary_outcome_detected(self, cluster_labels_for_ise):
        """0.0/1.0 float outcome should be detected as binary."""
        from vaxscope.stages.outcome import OutcomeLinker

        outcome = pd.Series(np.tile([0.0, 1.0], 75))
        linker = OutcomeLinker()
        result = linker.analyze(labels=cluster_labels_for_ise, outcome=outcome)

        assert result.outcome_type == "binary"
