"""
VaxScope Stage 7: Outcome Linking

Links discovered immune clusters with external clinical outcomes
(e.g., protected/unprotected, titer levels). Computes odds ratios,
Fisher's exact tests, and Cramer's V for binary outcomes;
Kruskal-Wallis for continuous outcomes.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from vaxscope.config.settings import OutcomeConfig
from vaxscope.core.models import OutcomeAnalysisResult
from vaxscope.core.utils import timer
from vaxscope.stages.clustering.clusterer import OUTLIER_LABEL

logger = logging.getLogger(__name__)


class OutcomeLinker:
    """Links cluster assignments with clinical outcome data."""

    def __init__(self, config: Optional[OutcomeConfig] = None):
        self.config = config or OutcomeConfig()

    @timer
    def analyze(
        self,
        labels: np.ndarray,
        outcome: pd.Series,
        outcome_column: str = "outcome",
    ) -> OutcomeAnalysisResult:
        """
        Analyze association between cluster assignments and clinical outcome.

        Parameters
        ----------
        labels : np.ndarray
            Cluster labels for each sample.
        outcome : pd.Series
            Clinical outcome values (binary 0/1 or continuous).
        outcome_column : str
            Name of the outcome column (for reporting).

        Returns
        -------
        OutcomeAnalysisResult
        """
        labels = np.asarray(labels)
        outcome = outcome.reset_index(drop=True)

        # Filter out outliers
        mask = labels != OUTLIER_LABEL
        labels_clean = labels[mask]
        outcome_clean = outcome[mask]

        # Explicit type coercion to int64 (handle str, float, bool types)
        outcome_clean = pd.to_numeric(outcome_clean, errors='coerce').fillna(0).astype('int64')

        # Diagnostic check: if all zeros after conversion, warn
        if outcome_clean.sum() == 0:
            logger.warning(
                f"Outcome column shows no positive cases (all 0 or coercion failed). "
                f"Raw unique values: {outcome.unique()[:5]}, dtype: {outcome.dtype}"
            )

        n_unique = outcome_clean.nunique()
        is_binary = n_unique == 2 and set(outcome_clean.dropna().unique()).issubset({0, 1, 0.0, 1.0})

        if is_binary:
            logger.info("Outcome type: binary — running Fisher's exact + OR analysis")
            return self._analyze_binary(labels_clean, outcome_clean, outcome_column)
        else:
            logger.info("Outcome type: continuous — running Kruskal-Wallis analysis")
            return self._analyze_continuous(labels_clean, outcome_clean, outcome_column)

    def _analyze_binary(
        self,
        labels: np.ndarray,
        outcome: pd.Series,
        outcome_column: str,
    ) -> OutcomeAnalysisResult:
        """Analyze binary outcome (e.g., protected/unprotected)."""
        is_binary = outcome.nunique() <= 2
        if is_binary and outcome.nunique() < 2:
            logger.warning("Outcome has only 1 unique value (no variance). Results will be degenerate.")

        outcome_arr = outcome.values.astype(int)
        unique_clusters = sorted(set(labels))

        # Build contingency table
        rows = []
        for cid in unique_clusters:
            mask = labels == cid
            n = int(mask.sum())
            n_positive = int(outcome_arr[mask].sum())
            n_negative = n - n_positive
            rate = n_positive / n if n > 0 else 0.0
            rows.append({
                "cluster": cid,
                "n": n,
                "n_positive": n_positive,
                "n_negative": n_negative,
                "protection_rate": round(rate, 4),
            })

        table = pd.DataFrame(rows)

        # Odds ratios with reference cluster (lowest protection rate)
        ref_cluster = table.loc[table["protection_rate"].idxmin(), "cluster"]
        ref_row = table[table["cluster"] == ref_cluster].iloc[0]

        or_rows = []
        for _, row in table.iterrows():
            cid = row["cluster"]
            if cid == ref_cluster:
                or_rows.append({
                    "cluster": cid,
                    "odds_ratio": 1.0,
                    "or_ci_lower": np.nan,
                    "or_ci_upper": np.nan,
                    "p_value": np.nan,
                    "reference": True,
                })
                continue

            # 2x2 table: [[a, b], [c, d]]
            a = row["n_positive"]
            b = row["n_negative"]
            c = ref_row["n_positive"]
            d = ref_row["n_negative"]

            # Fisher's exact test
            contingency_2x2 = np.array([[a, b], [c, d]])
            try:
                odds_ratio_val, p_val = stats.fisher_exact(contingency_2x2)
            except Exception:
                odds_ratio_val, p_val = np.nan, np.nan

            if np.isinf(odds_ratio_val):
                logger.debug(
                    f"  Cluster {cid}: OR=inf (zero cell in 2×2 table, n={row['n']})"
                )

            # Woolf method for CI: log(OR) ± 1.96 * SE
            ci_lower, ci_upper = np.nan, np.nan
            if a > 0 and b > 0 and c > 0 and d > 0:
                log_or = np.log(odds_ratio_val) if odds_ratio_val > 0 else np.nan
                se = np.sqrt(1/a + 1/b + 1/c + 1/d)
                if not np.isnan(log_or):
                    ci_lower = np.exp(log_or - 1.96 * se)
                    ci_upper = np.exp(log_or + 1.96 * se)

            or_rows.append({
                "cluster": cid,
                "odds_ratio": round(odds_ratio_val, 4) if not np.isnan(odds_ratio_val) else np.nan,
                "or_ci_lower": round(ci_lower, 4) if not np.isnan(ci_lower) else np.nan,
                "or_ci_upper": round(ci_upper, 4) if not np.isnan(ci_upper) else np.nan,
                "p_value": p_val,
                "reference": False,
            })

        or_df = pd.DataFrame(or_rows)

        # Warn about small clusters where OR / p-value may be unreliable
        small_clusters = [r for r in or_rows if table[table["cluster"] == r["cluster"]]["n"].iloc[0] < 5]
        if small_clusters:
            small_ids = [str(r["cluster"]) for r in small_clusters]
            logger.warning(
                f"Clusters with < 5 samples ({', '.join(small_ids)}): "
                f"odds ratios and p-values may be unreliable."
            )

        # Overall chi-squared test + Cramer's V
        contingency = pd.crosstab(labels, outcome_arr)
        try:
            chi2, p_overall, dof, _ = stats.chi2_contingency(contingency)
        except Exception:
            chi2, p_overall, dof = 0.0, 1.0, 0

        n_total = len(labels)
        k = min(contingency.shape) - 1
        cramers_v = np.sqrt(chi2 / (n_total * k)) if n_total > 0 and k > 0 else 0.0

        logger.info(
            f"Outcome linking: {len(unique_clusters)} clusters, "
            f"chi2={chi2:.2f}, p={p_overall:.2e}, Cramer's V={cramers_v:.4f}"
        )

        return OutcomeAnalysisResult(
            outcome_column=outcome_column,
            outcome_type="binary",
            cluster_outcome_table=table,
            odds_ratios=or_df,
            cramers_v=round(cramers_v, 4),
            test_statistic=chi2,
            test_name="Chi-squared",
            p_value=p_overall,
        )

    def _analyze_continuous(
        self,
        labels: np.ndarray,
        outcome: pd.Series,
        outcome_column: str,
    ) -> OutcomeAnalysisResult:
        """Analyze continuous outcome (e.g., titer level)."""
        outcome_arr = outcome.values.astype(float)
        unique_clusters = sorted(set(labels))

        # Per-cluster statistics
        rows = []
        groups = []
        for cid in unique_clusters:
            mask = labels == cid
            vals = outcome_arr[mask]
            vals = vals[~np.isnan(vals)]
            if len(vals) < 5:
                logger.debug(
                    f"  Cluster {cid}: only {len(vals)} samples — statistics may be unreliable"
                )
            groups.append(vals)
            rows.append({
                "cluster": cid,
                "n": len(vals),
                "mean": round(float(np.mean(vals)), 4) if len(vals) > 0 else np.nan,
                "median": round(float(np.median(vals)), 4) if len(vals) > 0 else np.nan,
                "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else np.nan,
            })

        table = pd.DataFrame(rows)

        # Kruskal-Wallis test
        try:
            stat, p_val = stats.kruskal(*[g for g in groups if len(g) > 0])
        except Exception:
            stat, p_val = 0.0, 1.0

        logger.info(
            f"Outcome linking (continuous): {len(unique_clusters)} clusters, "
            f"H={stat:.2f}, p={p_val:.2e}"
        )

        return OutcomeAnalysisResult(
            outcome_column=outcome_column,
            outcome_type="continuous",
            cluster_outcome_table=table,
            odds_ratios=None,
            cramers_v=None,
            test_statistic=stat,
            test_name="Kruskal-Wallis",
            p_value=p_val,
        )
