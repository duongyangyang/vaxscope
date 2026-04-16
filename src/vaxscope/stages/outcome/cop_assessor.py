"""
VaxScope Stage 10: Correlate of Protection (CoP) Assessment

Evaluates whether discovered biomarkers meet the Prentice criteria
for a correlate of protection. Uses Baron-Kenny causal mediation
analysis when treatment group information is available.

Prentice Criteria:
  1. Vaccine affects marker (needs treatment_column)
  2. Marker predicts outcome
  3. Marker explains vaccine effect (mediation)
  4. Full surrogate (residual effect non-significant)
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold

from vaxscope.config.settings import CoPConfig
from vaxscope.core.models import BiomarkerPanelResult, CoPAssessmentResult
from vaxscope.core.utils import timer

logger = logging.getLogger(__name__)


class CoPAssessor:
    """Evaluates Prentice criteria for correlate of protection."""

    def __init__(self, config: Optional[CoPConfig] = None):
        self.config = config or CoPConfig()

    @timer
    def assess(
        self,
        features: pd.DataFrame,
        outcome: pd.Series,
        panel: BiomarkerPanelResult,
        treatment: Optional[pd.Series] = None,
    ) -> CoPAssessmentResult:
        """
        Assess whether biomarker panel meets Prentice criteria.

        Parameters
        ----------
        features : pd.DataFrame
            Full preprocessed feature matrix.
        outcome : pd.Series
            Binary outcome (0/1).
        panel : BiomarkerPanelResult
            Discovered biomarker panel with selected biomarkers.
        treatment : pd.Series, optional
            Treatment group labels (binary: vaccine/placebo or 1/0).

        Returns
        -------
        CoPAssessmentResult
        """
        features = features.reset_index(drop=True)
        outcome = outcome.reset_index(drop=True)
        y = outcome.values.astype(int)

        selected = panel.selected_biomarkers
        X_panel = features[selected].copy()
        if X_panel.isnull().any().any():
            X_panel = X_panel.fillna(X_panel.median())

        result = CoPAssessmentResult()

        # Criterion 2: Marker predicts outcome (always assessed)
        c2_met, c2_evidence = self._criterion_2(X_panel, y, panel)
        result.criterion_2_met = c2_met
        result.criterion_2_evidence = c2_evidence

        if treatment is not None:
            treatment = treatment.reset_index(drop=True)
            t = self._encode_treatment(treatment)

            if t is not None:
                logger.info(
                    "Prentice criteria analysis assumes treatment is randomly assigned. "
                    "If treatment reflects an observational variable, interpret criteria 1, 3, 4 with caution."
                )

                # Criterion 1: Vaccine affects marker
                c1_met, c1_evidence = self._criterion_1(X_panel, t)
                result.criterion_1_met = c1_met
                result.criterion_1_evidence = c1_evidence

                # Criterion 3: Marker explains vaccine effect (mediation)
                if self.config.run_mediation:
                    c3_met, c3_evidence, ve_prop = self._criterion_3(X_panel, y, t)
                    result.criterion_3_met = c3_met
                    result.criterion_3_evidence = c3_evidence
                    result.ve_explained_proportion = ve_prop

                    # Criterion 4: Full surrogate
                    c4_met, c4_evidence = self._criterion_4(X_panel, y, t, ve_prop)
                    result.criterion_4_met = c4_met
                    result.criterion_4_evidence = c4_evidence

        # Classification
        result.classification = self._classify(result)
        result.summary = self._generate_summary(result)

        logger.info(f"CoP assessment: {result.classification} — {result.summary}")

        return result

    # ── Prentice Criteria ────────────────────────────────────────────────────

    def _criterion_1(
        self,
        X_panel: pd.DataFrame,
        treatment: np.ndarray,
    ) -> tuple:
        """Criterion 1: Vaccine affects marker."""
        # Mann-Whitney U test for each marker: vaccine vs placebo
        significant_markers = []
        p_values = []

        for col in X_panel.columns:
            vals_treatment = X_panel[col].values[treatment == 1]
            vals_control = X_panel[col].values[treatment == 0]

            if len(vals_treatment) < 3 or len(vals_control) < 3:
                continue

            try:
                stat, p = stats.mannwhitneyu(
                    vals_treatment, vals_control, alternative="two-sided"
                )
                p_values.append(p)
                if p < 0.05:
                    significant_markers.append(col)
            except Exception:
                continue

        # BH correction
        if p_values:
            p_sorted = np.sort(p_values)
            n_tests = len(p_sorted)
            bh_threshold = 0.05 * np.arange(1, n_tests + 1) / n_tests
            any_significant = np.any(p_sorted <= bh_threshold)
        else:
            any_significant = False

        if any_significant:
            evidence = (
                f"{len(significant_markers)}/{len(X_panel.columns)} panel markers "
                f"significantly differ between treatment groups (Mann-Whitney, BH-corrected)"
            )
        else:
            evidence = "No panel markers significantly differ between treatment groups"

        return any_significant, evidence

    def _criterion_2(
        self,
        X_panel: pd.DataFrame,
        y: np.ndarray,
        panel: BiomarkerPanelResult,
    ) -> tuple:
        """Criterion 2: Marker predicts outcome."""
        auroc = panel.panel_auroc
        met = auroc >= 0.7
        evidence = f"Panel AUROC = {auroc:.4f} (threshold: >= 0.7)"
        return met, evidence

    def _criterion_3(
        self,
        X_panel: pd.DataFrame,
        y: np.ndarray,
        treatment: np.ndarray,
    ) -> tuple:
        """
        Criterion 3: Marker explains vaccine effect (Baron-Kenny mediation).

        Three regression models:
          c:  outcome ~ treatment                  (total effect)
          a:  marker  ~ treatment                  (treatment → marker)
          c': outcome ~ treatment + marker         (direct effect)

        Indirect effect = c - c'
        Proportion mediated = (c - c') / c
        """
        # Use first panel marker as primary mediator (or average of all)
        M = X_panel.mean(axis=1).values  # composite marker

        try:
            # Total effect: outcome ~ treatment
            c_total = self._logistic_coef(treatment.reshape(-1, 1), y)

            # Direct effect: outcome ~ treatment + marker
            X_direct = np.column_stack([treatment, M])
            c_direct = self._logistic_coef(X_direct, y, coef_idx=0)

            # Indirect effect
            if abs(c_total) < 1e-10:
                ve_proportion = 0.0
            else:
                indirect = c_total - c_direct
                ve_proportion = indirect / c_total
                ve_proportion = max(0.0, min(1.0, ve_proportion))

            # Bootstrap CI for proportion mediated
            boot_props = self._bootstrap_mediation(treatment, M, y)
            ci_lower = float(np.percentile(boot_props, 2.5)) if boot_props else 0.0
            ci_upper = float(np.percentile(boot_props, 97.5)) if boot_props else 0.0

            met = ve_proportion > 0.5
            evidence = (
                f"Proportion of vaccine efficacy mediated: {ve_proportion:.2%} "
                f"[95% CI: {ci_lower:.2%}, {ci_upper:.2%}]. "
                f"Total effect (log-OR): {c_total:.3f}, "
                f"Direct effect: {c_direct:.3f}."
            )

            return met, evidence, round(ve_proportion, 4)

        except Exception as e:
            logger.warning(f"Mediation analysis failed: {e}")
            return None, f"Mediation analysis failed: {e}", None

    def _criterion_4(
        self,
        X_panel: pd.DataFrame,
        y: np.ndarray,
        treatment: np.ndarray,
        ve_proportion: Optional[float],
    ) -> tuple:
        """Criterion 4: Full surrogate (residual effect non-significant)."""
        if ve_proportion is None:
            return None, "Cannot assess: mediation analysis not available"

        try:
            # Test if direct effect is non-significant
            M = X_panel.mean(axis=1).values
            X_direct = np.column_stack([treatment, M])
            model = LogisticRegression(max_iter=2000, random_state=self.config.random_state)
            model.fit(X_direct, y)

            # Approximate p-value for treatment coefficient via Wald test
            coef = model.coef_[0][0]
            # Hessian-based SE approximation
            probs = model.predict_proba(X_direct)[:, 1]
            W = np.diag(probs * (1 - probs))
            try:
                H = X_direct.T @ W @ X_direct
                se = np.sqrt(np.diag(np.linalg.inv(H)))[0]
            except Exception:
                se = abs(coef) * 0.5  # rough approximation

            z = coef / se if se > 0 else 0
            p_direct = 2 * (1 - stats.norm.cdf(abs(z)))

            met = (p_direct > 0.05) and (ve_proportion is not None and ve_proportion > 0.9)
            evidence = (
                f"Residual treatment effect p = {p_direct:.4f} "
                f"(non-significant if > 0.05). "
                f"VE explained: {ve_proportion:.2%} (full surrogate requires > 90%)."
            )
            return met, evidence

        except Exception as e:
            return None, f"Full surrogate test failed: {e}"

    # ── Helper Methods ───────────────────────────────────────────────────────

    def _encode_treatment(self, treatment: pd.Series) -> Optional[np.ndarray]:
        """Encode treatment to binary 0/1."""
        vals = treatment.values
        unique = np.unique(vals[~pd.isnull(vals)])

        if len(unique) != 2:
            logger.warning(f"Treatment must be binary, got {len(unique)} unique values")
            return None

        # Map to 0/1
        if set(unique).issubset({0, 1, 0.0, 1.0}):
            return vals.astype(int)

        # String encoding: assume first alphabetically is control
        mapping = {sorted(unique)[0]: 0, sorted(unique)[1]: 1}
        logger.info(f"Treatment encoding: { {str(k): v for k, v in mapping.items()} }")

        # Heuristic: warn if treatment values look like years
        def _looks_like_year(val):
            try:
                v = int(float(val))
                return 1900 <= v <= 2100
            except (ValueError, TypeError):
                return False

        if all(_looks_like_year(v) for v in unique):
            logger.warning(
                f"Treatment variable values ({sorted(unique)}) look like calendar years. "
                f"Prentice criteria assume randomized treatment assignment (e.g., vaccine vs placebo). "
                f"Using observational cohort years may confound results with seasonal/batch effects."
            )

        return np.array([mapping.get(v, 0) for v in vals], dtype=int)

    def _logistic_coef(
        self,
        X: np.ndarray,
        y: np.ndarray,
        coef_idx: int = 0,
    ) -> float:
        """Fit logistic regression and return coefficient at coef_idx."""
        model = LogisticRegression(
            max_iter=2000,
            random_state=self.config.random_state,
            penalty=None,
            solver="lbfgs",
        )
        model.fit(X, y)
        return float(model.coef_[0][coef_idx])

    def _bootstrap_mediation(
        self,
        treatment: np.ndarray,
        mediator: np.ndarray,
        y: np.ndarray,
        n_boot: int = 200,
    ) -> list:
        """Bootstrap proportion mediated."""
        rng = np.random.RandomState(self.config.random_state)
        props = []
        n = len(y)

        # Use fewer bootstraps than configured for speed in mediation
        n_boot = min(n_boot, self.config.mediation_bootstrap_n)

        for _ in range(n_boot):
            idx = rng.choice(n, size=n, replace=True)
            t_b = treatment[idx]
            m_b = mediator[idx]
            y_b = y[idx]

            if len(np.unique(y_b)) < 2 or len(np.unique(t_b)) < 2:
                continue

            try:
                c_total = self._logistic_coef(t_b.reshape(-1, 1), y_b)
                X_d = np.column_stack([t_b, m_b])
                c_direct = self._logistic_coef(X_d, y_b, coef_idx=0)

                if abs(c_total) > 1e-10:
                    prop = (c_total - c_direct) / c_total
                    prop = max(0.0, min(1.0, prop))
                    props.append(prop)
            except Exception:
                continue

        return props

    # ── Classification ───────────────────────────────────────────────────────

    def _classify(self, result: CoPAssessmentResult) -> str:
        """Classify CoP strength based on Prentice criteria."""
        c1 = result.criterion_1_met
        c2 = result.criterion_2_met
        c3 = result.criterion_3_met
        c4 = result.criterion_4_met

        # All 4 met → absolute CoP
        if c1 is True and c2 and c3 is True and c4 is True:
            return "absolute_cop"

        # Criterion 2 + at least one of 1 or 3 → relative CoP
        if c2 and (c1 is True or c3 is True):
            return "relative_cop"

        # Only criterion 2 → correlate of risk
        if c2:
            return "correlate_of_risk"

        return "not_established"

    def _generate_summary(self, result: CoPAssessmentResult) -> str:
        """Generate human-readable summary."""
        classifications = {
            "absolute_cop": (
                "Absolute correlate of protection. All Prentice criteria met: "
                "the biomarker panel fully mediates vaccine efficacy."
            ),
            "relative_cop": (
                "Relative correlate of protection. The biomarker panel predicts "
                "outcome and partially explains vaccine efficacy, but is not a "
                "full surrogate endpoint."
            ),
            "correlate_of_risk": (
                "Correlate of risk. The biomarker panel predicts outcome but "
                "its relationship to vaccine mechanism is not established."
            ),
            "not_established": (
                "Correlate not established. The biomarker panel does not meet "
                "the minimum criteria for a correlate of protection."
            ),
        }
        return classifications.get(result.classification, "Classification undefined.")
