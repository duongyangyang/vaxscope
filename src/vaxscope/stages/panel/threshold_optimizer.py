"""
VaxScope Stage 9: Threshold Optimization + Signature Card

Finds optimal cutoffs for each biomarker using Youden's J statistic
or cost-sensitive optimization. Generates interpretable immune signature
cards via CART decision tree rule extraction.
"""

import logging
from typing import Optional, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, confusion_matrix
from sklearn.tree import DecisionTreeClassifier

from vaxscope.config.settings import ThresholdConfig
from vaxscope.core.models import BiomarkerThreshold, BiomarkerPanelResult, SignatureCard
from vaxscope.core.utils import timer

logger = logging.getLogger(__name__)


class ThresholdOptimizer:
    """Optimizes biomarker thresholds and builds interpretable signature cards."""

    def __init__(self, config: Optional[ThresholdConfig] = None):
        self.config = config or ThresholdConfig()

    @timer
    def optimize(
        self,
        features: pd.DataFrame,
        outcome: pd.Series,
    ) -> List[BiomarkerThreshold]:
        """
        Find optimal cutoff for each biomarker.

        Parameters
        ----------
        features : pd.DataFrame
            Selected biomarker columns only.
        outcome : pd.Series
            Binary outcome (0/1).

        Returns
        -------
        List[BiomarkerThreshold]
        """
        outcome = outcome.reset_index(drop=True)
        features = features.reset_index(drop=True)
        y = outcome.values.astype(int)

        thresholds = []
        for col in features.columns:
            vals = features[col].values.astype(float)
            # Skip if all same value
            if np.nanstd(vals) < 1e-10:
                continue

            threshold = self._optimize_single(col, vals, y)
            if threshold is not None:
                thresholds.append(threshold)

        logger.info(f"Threshold optimization: {len(thresholds)} biomarker cutoffs computed")

        # Check if thresholds seem to be on standardized scale
        if thresholds:
            cutoffs = [t.optimal_cutoff for t in thresholds]
            if all(abs(c) < 3.0 for c in cutoffs):  # z-scores are typically in [-3, 3]
                has_negative = any(c < 0 for c in cutoffs)
                if has_negative:
                    logger.info(
                        "Some thresholds are negative — if data was standardized (center+scale), "
                        "negative values mean 'below the sample mean', not necessarily biologically low."
                    )

        return thresholds

    def _optimize_single(
        self,
        biomarker: str,
        values: np.ndarray,
        y: np.ndarray,
    ) -> Optional[BiomarkerThreshold]:
        """Compute optimal threshold for one biomarker."""
        # Remove NaN
        valid = ~np.isnan(values)
        values = values[valid]
        y_valid = y[valid]

        if len(y_valid) < 10 or len(np.unique(y_valid)) < 2:
            return None

        try:
            fpr, tpr, thresh = roc_curve(y_valid, values)
        except Exception:
            return None

        # Youden's J = sensitivity + specificity - 1 = tpr + (1-fpr) - 1 = tpr - fpr
        if self.config.method == "cost_sensitive":
            # Weighted: maximize fn_weight * tpr - fpr
            j_scores = self.config.fn_weight * tpr - fpr
        else:
            j_scores = tpr - fpr

        best_idx = np.argmax(j_scores)
        optimal_cutoff = float(thresh[best_idx])
        sensitivity = float(tpr[best_idx])
        specificity = float(1 - fpr[best_idx])
        youden_j = float(j_scores[best_idx])

        # Compute PPV and NPV at optimal threshold
        pred = (values >= optimal_cutoff).astype(int)
        try:
            tn, fp, fn, tp = confusion_matrix(y_valid, pred, labels=[0, 1]).ravel()
            ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        except Exception:
            ppv, npv = 0.0, 0.0

        return BiomarkerThreshold(
            biomarker=biomarker,
            optimal_cutoff=round(optimal_cutoff, 4),
            sensitivity=round(sensitivity, 4),
            specificity=round(specificity, 4),
            youden_j=round(youden_j, 4),
            ppv=round(ppv, 4),
            npv=round(npv, 4),
        )

    def build_signature_card(
        self,
        features: pd.DataFrame,
        outcome: pd.Series,
        panel: BiomarkerPanelResult,
    ) -> SignatureCard:
        """
        Build interpretable immune signature card.

        Uses CART decision tree rules or threshold-based AND-rules
        to create a clinically interpretable decision rule.
        """
        features = features.reset_index(drop=True)
        outcome = outcome.reset_index(drop=True)
        y = outcome.values.astype(int)
        selected = panel.selected_biomarkers

        logger.info(
            "Building signature card (note: metrics are in-sample estimates; "
            "external validation recommended for clinical decisions)"
        )

        # Use only numeric panel features
        X = features[selected].copy()
        if X.isnull().any().any():
            X = X.fillna(X.median())

        # Detect if data appears to be standardized (z-scored)
        # Heuristic: if feature means are near 0 and stds near 1, data is likely standardized
        feature_means = features[selected].mean()
        feature_stds = features[selected].std()
        if (feature_means.abs() < 0.5).all() and (feature_stds.between(0.5, 1.5)).all():
            logger.warning(
                "Signature card thresholds are on STANDARDIZED scale (z-scores, mean=0, sd=1). "
                "To interpret biologically, convert back to original units using the "
                "preprocessing scaler's mean and std for each biomarker."
            )

        # Strategy: threshold-based AND-rule from optimized thresholds
        if panel.thresholds:
            return self._card_from_thresholds(X, y, panel)

        # Fallback: CART tree
        return self._card_from_cart(X, y, panel)

    def _card_from_thresholds(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        panel: BiomarkerPanelResult,
    ) -> SignatureCard:
        """Build signature card from threshold-based AND-rule."""
        rules = []
        for t in panel.thresholds:
            rules.append(f"{t.biomarker} >= {t.optimal_cutoff}")

        # Combined prediction: all thresholds met
        pred = np.ones(len(y), dtype=int)
        for t in panel.thresholds:
            if t.biomarker in X.columns:
                pred &= (X[t.biomarker].values >= t.optimal_cutoff).astype(int)

        # Compute metrics
        try:
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        except Exception:
            tp, tn, fp, fn = 0, 0, 0, 0

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        pred_prob = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        # Guard: AND-rule is degenerate when thresholds are too restrictive
        # (e.g. thresholds derived in scaled space).  Fall back to CART so the
        # card remains clinically interpretable.
        if sensitivity < 0.05:
            logger.warning(
                f"AND-rule sensitivity too low ({sensitivity:.1%}). "
                f"Falling back to CART-based signature card."
            )
            return self._card_from_cart(X, y, panel)

        clinical_action = self._generate_clinical_action(sensitivity, specificity, ppv)

        logger.info(
            f"Signature card: {len(rules)} rules, "
            f"PPV={ppv:.2f}, Sens={sensitivity:.2f}, Spec={specificity:.2f}"
        )

        card = SignatureCard(
            rules=rules,
            prediction_probability=round(pred_prob, 4),
            sensitivity=round(sensitivity, 4),
            specificity=round(specificity, 4),
            ppv=round(ppv, 4),
            npv=round(npv, 4),
            panel_auroc=panel.panel_auroc,
            panel_auroc_ci=panel.panel_auroc_ci,
            clinical_action=clinical_action,
        )

        # Warn about in-sample evaluation
        if card.sensitivity > 0.95 and card.specificity > 0.95:
            logger.warning(
                f"Signature card metrics (Sens={card.sensitivity:.1%}, Spec={card.specificity:.1%}) "
                f"are near-perfect. These are computed in-sample (no holdout) and may overestimate "
                f"real-world performance. External validation is recommended before clinical use."
            )
        elif card.ppv >= 1.0 or card.npv >= 1.0:
            logger.warning(
                f"Signature card PPV={card.ppv:.4f}/NPV={card.npv:.4f} — perfect values likely "
                f"reflect in-sample evaluation. External validation recommended."
            )

        return card

    def _card_from_cart(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        panel: BiomarkerPanelResult,
    ) -> SignatureCard:
        """Build signature card from CART decision tree rules."""
        try:
            tree = DecisionTreeClassifier(
                max_depth=self.config.tree_max_depth,
                random_state=1337,
            )
            tree.fit(X.values, y)

            # Extract rules from the best leaf (highest positive rate)
            rules = self._extract_tree_rules(tree, X.columns.tolist())

            pred = tree.predict(X.values)
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        except Exception as e:
            logger.warning(f"CART rule extraction failed: {e}")
            rules = [f"{panel.selected_biomarkers[0]} >= median"]
            sensitivity = specificity = ppv = npv = 0.0

        clinical_action = self._generate_clinical_action(sensitivity, specificity, ppv)

        card = SignatureCard(
            rules=rules,
            prediction_probability=round(ppv, 4),
            sensitivity=round(sensitivity, 4),
            specificity=round(specificity, 4),
            ppv=round(ppv, 4),
            npv=round(npv, 4),
            panel_auroc=panel.panel_auroc,
            panel_auroc_ci=panel.panel_auroc_ci,
            clinical_action=clinical_action,
        )

        # Warn about in-sample evaluation
        if card.sensitivity > 0.95 and card.specificity > 0.95:
            logger.warning(
                f"Signature card metrics (Sens={card.sensitivity:.1%}, Spec={card.specificity:.1%}) "
                f"are near-perfect. These are computed in-sample (no holdout) and may overestimate "
                f"real-world performance. External validation is recommended before clinical use."
            )
        elif card.ppv >= 1.0 or card.npv >= 1.0:
            logger.warning(
                f"Signature card PPV={card.ppv:.4f}/NPV={card.npv:.4f} — perfect values likely "
                f"reflect in-sample evaluation. External validation recommended."
            )

        return card

    def _extract_tree_rules(self, tree, feature_names: List[str]) -> List[str]:
        """Extract decision rules from a fitted decision tree."""
        tree_ = tree.tree_
        rules = []

        # Find the leaf with the highest positive class proportion
        leaf_nodes = np.where(tree_.children_left == -1)[0]
        best_leaf = -1
        best_rate = -1

        for leaf in leaf_nodes:
            values = tree_.value[leaf][0]
            total = values.sum()
            if total > 0:
                pos_rate = values[1] / total if len(values) > 1 else 0
                if pos_rate > best_rate:
                    best_rate = pos_rate
                    best_leaf = leaf

        if best_leaf == -1:
            return ["No clear rule identified"]

        # Trace path from root to best leaf
        node = 0
        path = [0]
        stack = [(0, [])]
        found_path = []

        def _find_path(node_id, current_path):
            if node_id == best_leaf:
                return current_path[:]
            left = tree_.children_left[node_id]
            right = tree_.children_right[node_id]
            if left != -1:
                result = _find_path(left, current_path + [(node_id, "left")])
                if result is not None:
                    return result
            if right != -1:
                result = _find_path(right, current_path + [(node_id, "right")])
                if result is not None:
                    return result
            return None

        path_to_leaf = _find_path(0, [])
        if path_to_leaf:
            for node_id, direction in path_to_leaf:
                feat_idx = tree_.feature[node_id]
                threshold = tree_.threshold[node_id]
                feat_name = feature_names[feat_idx]
                if direction == "right":
                    rules.append(f"{feat_name} >= {threshold:.4f}")
                else:
                    rules.append(f"{feat_name} < {threshold:.4f}")

        return rules if rules else ["No clear rule identified"]

    def _generate_clinical_action(
        self,
        sensitivity: float,
        specificity: float,
        ppv: float,
    ) -> str:
        """Generate a template clinical action recommendation."""
        if ppv >= 0.8 and sensitivity >= 0.7:
            return (
                "Strong predictive signature. Consider biomarker-guided "
                "clinical decisions based on this panel."
            )
        elif ppv >= 0.6:
            return (
                "Moderate predictive signature. Panel may support clinical "
                "stratification but requires validation in an independent cohort."
            )
        else:
            return (
                "Exploratory signature. Further validation needed before "
                "clinical application. Consider expanding the biomarker panel."
            )
