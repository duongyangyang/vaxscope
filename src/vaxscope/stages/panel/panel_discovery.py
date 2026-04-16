"""
VaxScope Stage 8: Biomarker Panel Discovery

Finds the minimal set of biomarkers that predict a clinical outcome.
Uses stability selection (default), elastic net, or forward stepwise
selection. Computes per-biomarker and panel AUROC with bootstrap CI.
"""

import logging
from typing import Optional, List, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from vaxscope.config.settings import PanelDiscoveryConfig
from vaxscope.core.models import BiomarkerPanelResult
from vaxscope.core.utils import timer

logger = logging.getLogger(__name__)


class PanelDiscovery:
    """Discovers minimal biomarker panels predictive of clinical outcomes."""

    def __init__(self, config: Optional[PanelDiscoveryConfig] = None):
        self.config = config or PanelDiscoveryConfig()

    @timer
    def discover(
        self,
        features: pd.DataFrame,
        outcome: pd.Series,
    ) -> BiomarkerPanelResult:
        """
        Discover a minimal biomarker panel from preprocessed features.

        Parameters
        ----------
        features : pd.DataFrame
            Preprocessed feature matrix (numeric columns only).
        outcome : pd.Series
            Binary outcome (0/1).

        Returns
        -------
        BiomarkerPanelResult
        """
        outcome = outcome.reset_index(drop=True)
        features = features.reset_index(drop=True)

        # Use only numeric columns
        numeric_cols = features.select_dtypes(include=[np.number]).columns.tolist()
        X = features[numeric_cols].copy()

        # Handle NaN
        if X.isnull().any().any():
            X = X.fillna(X.median())

        y = outcome.values.astype(int)

        # Scale features for regularized models
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X),
            columns=numeric_cols,
            index=X.index,
        )

        # Step 1: Feature selection
        if self.config.method == "stability_selection":
            selected, importances = self._stability_selection(X_scaled, y, numeric_cols)
        elif self.config.method == "elastic_net":
            selected, importances = self._elastic_net_selection(X_scaled, y, numeric_cols)
        else:
            selected, importances = self._stability_selection(X_scaled, y, numeric_cols)

        if not selected:
            logger.warning("No features selected — falling back to top 3 by univariate AUROC")
            individual = self._compute_individual_aurocs(X_scaled, y, numeric_cols)
            selected = sorted(individual, key=individual.get, reverse=True)[:3]
            importances = pd.Series({f: individual[f] for f in selected})

        # Enforce panel size bounds
        selected = selected[:self.config.max_panel_size]
        if len(selected) < self.config.min_panel_size:
            # Fill from individual AUROCs
            individual = self._compute_individual_aurocs(X_scaled, y, numeric_cols)
            remaining = [f for f in sorted(individual, key=individual.get, reverse=True)
                        if f not in selected]
            selected.extend(remaining[:self.config.min_panel_size - len(selected)])

        logger.info(f"Panel discovery: {len(selected)} biomarkers selected via {self.config.method}")

        # Step 2: Forward stepwise AUROC tracking
        stepwise_aurocs = self._forward_stepwise_auroc(X_scaled, y, selected)

        # Step 3: Individual AUROCs
        individual_aurocs = self._compute_individual_aurocs(X_scaled, y, selected)

        # Step 4: Panel AUROC + bootstrap CI
        panel_auroc, panel_ci = self._compute_panel_auroc_ci(X_scaled[selected], y)

        logger.info(
            f"Panel AUROC: {panel_auroc:.4f} "
            f"[{panel_ci[0]:.4f}, {panel_ci[1]:.4f}] "
            f"({len(selected)} biomarkers)"
        )

        return BiomarkerPanelResult(
            selected_biomarkers=selected,
            importances=importances if isinstance(importances, pd.Series) else pd.Series(importances),
            panel_auroc=panel_auroc,
            panel_auroc_ci=panel_ci,
            individual_aurocs=individual_aurocs,
            thresholds=[],  # filled by Stage 9
            selection_method=self.config.method,
            stepwise_aurocs=stepwise_aurocs,
        )

    # ── Feature Selection Methods ────────────────────────────────────────────

    def _stability_selection(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        feature_names: List[str],
    ) -> Tuple[List[str], pd.Series]:
        """
        Stability selection: random subsampling + L1 regularization.
        Features selected in >threshold fraction of iterations are retained.
        """
        n_samples = len(y)
        n_sub = max(int(n_samples * 0.5), 10)
        selection_counts = np.zeros(len(feature_names))
        rng = np.random.RandomState(self.config.random_state)

        for i in range(self.config.stability_n_iter):
            # Random subsample (50% of data)
            idx = rng.choice(n_samples, size=n_sub, replace=False)
            X_sub = X.iloc[idx].values
            y_sub = y[idx]

            # Skip if only one class in subsample
            if len(np.unique(y_sub)) < 2:
                continue

            # L1-penalized logistic regression
            try:
                model = LogisticRegression(
                    penalty="l1",
                    solver="saga",
                    C=1.0,
                    l1_ratio=1.0,
                    max_iter=5000,
                    tol=1e-3,
                    random_state=self.config.random_state + i,
                )
                model.fit(X_sub, y_sub)
                nonzero = np.abs(model.coef_[0]) > 1e-6
                selection_counts += nonzero
            except Exception:
                continue

        # Selection frequencies
        n_valid = max(self.config.stability_n_iter, 1)
        frequencies = selection_counts / n_valid
        freq_series = pd.Series(frequencies, index=feature_names)

        # Select features above threshold
        selected = freq_series[freq_series >= self.config.stability_threshold]
        selected = selected.sort_values(ascending=False)

        return selected.index.tolist(), selected

    def _elastic_net_selection(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        feature_names: List[str],
    ) -> Tuple[List[str], pd.Series]:
        """Elastic net selection via LogisticRegression with elasticnet penalty."""
        try:
            model = LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                C=1.0,
                l1_ratio=0.5,
                max_iter=3000,
                random_state=self.config.random_state,
            )
            model.fit(X.values, y)
            coefs = np.abs(model.coef_[0])
            coef_series = pd.Series(coefs, index=feature_names)
            nonzero = coef_series[coef_series > 1e-6].sort_values(ascending=False)
            return nonzero.index.tolist(), nonzero
        except Exception as e:
            logger.warning(f"Elastic net failed: {e}, falling back to stability selection")
            return self._stability_selection(X, y, feature_names)

    # ── AUROC Computation ────────────────────────────────────────────────────

    def _forward_stepwise_auroc(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        ordered_features: List[str],
    ) -> List[float]:
        """Track AUROC as features are added one by one."""
        aurocs = []
        for i in range(1, len(ordered_features) + 1):
            subset = ordered_features[:i]
            try:
                cv = StratifiedKFold(n_splits=min(self.config.cv_folds, len(y) // 2),
                                      shuffle=True, random_state=self.config.random_state)
                model = LogisticRegression(max_iter=2000, random_state=self.config.random_state)
                probs = cross_val_predict(model, X[subset].values, y, cv=cv, method="predict_proba")
                auroc = roc_auc_score(y, probs[:, 1])
            except Exception:
                auroc = 0.5
            aurocs.append(round(auroc, 4))
        return aurocs

    def _compute_individual_aurocs(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        feature_names: List[str],
    ) -> Dict[str, float]:
        """Compute single-feature AUROC for each biomarker."""
        aurocs = {}
        for feat in feature_names:
            try:
                cv = StratifiedKFold(n_splits=min(self.config.cv_folds, len(y) // 2),
                                      shuffle=True, random_state=self.config.random_state)
                model = LogisticRegression(max_iter=2000, random_state=self.config.random_state)
                probs = cross_val_predict(model, X[[feat]].values, y, cv=cv, method="predict_proba")
                aurocs[feat] = round(roc_auc_score(y, probs[:, 1]), 4)
            except Exception:
                aurocs[feat] = 0.5
        return aurocs

    def _compute_panel_auroc_ci(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
    ) -> Tuple[float, Tuple[float, float]]:
        """Compute panel AUROC with bootstrap 95% CI."""
        # Fit model on all data with CV predictions
        try:
            cv = StratifiedKFold(n_splits=min(self.config.cv_folds, len(y) // 2),
                                  shuffle=True, random_state=self.config.random_state)
            model = LogisticRegression(max_iter=2000, random_state=self.config.random_state)
            probs = cross_val_predict(model, X.values, y, cv=cv, method="predict_proba")
            panel_auroc = roc_auc_score(y, probs[:, 1])
        except Exception:
            return 0.5, (0.5, 0.5)

        # Bootstrap CI
        rng = np.random.RandomState(self.config.random_state)
        boot_aurocs = []
        n = len(y)
        for _ in range(self.config.bootstrap_n):
            idx = rng.choice(n, size=n, replace=True)
            y_boot = y[idx]
            p_boot = probs[idx, 1]
            if len(np.unique(y_boot)) < 2:
                continue
            try:
                boot_aurocs.append(roc_auc_score(y_boot, p_boot))
            except Exception:
                continue

        if boot_aurocs:
            ci_lower = float(np.percentile(boot_aurocs, 2.5))
            ci_upper = float(np.percentile(boot_aurocs, 97.5))
        else:
            ci_lower = ci_upper = panel_auroc

        return round(panel_auroc, 4), (round(ci_lower, 4), round(ci_upper, 4))
