"""
VaxScope Feature Analysis Stage
"""

import logging
import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Any

from scipy import stats

from vaxscope.config.settings import FeatureAnalysisConfig
from vaxscope.core.models import (
    AnalysisResult, FeatureAnalysisResult, FeatureTestResult, MLModelResult
)
from vaxscope.core.utils import timer
from vaxscope.stages.clustering.clusterer import OUTLIER_LABEL

logger = logging.getLogger(__name__)


def _bh_correction(p_values: List[float], alpha: float = 0.05):
    """
    Benjamini-Hochberg FDR correction (FIXED).
    """
    n = len(p_values)
    if n == 0:
        return np.array([])

    p_arr = np.array(p_values, dtype=float)

    # FIX: correct sorting + mapping
    order = np.argsort(p_arr)
    sorted_p = p_arr[order]

    adj = sorted_p * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)

    result = np.empty(n)
    result[order] = adj
    return result


def _effect_size_label(effect_size: float, test_type: str = "kruskal") -> str:
    """
    Interpret effect size magnitude using standard thresholds.

    For eta² (ANOVA): small ≥ 0.01, medium ≥ 0.06, large ≥ 0.14
    For epsilon² (Kruskal-Wallis): same thresholds (analogous to eta²)
    Reference: Cohen (1988), Tomczak & Tomczak (2014).
    """
    if effect_size is None or np.isnan(effect_size):
        return "n/a"
    if effect_size >= 0.14:
        return "large"
    elif effect_size >= 0.06:
        return "medium"
    elif effect_size >= 0.01:
        return "small"
    else:
        return "negligible"


class FeatureAnalyzer:
    """
    Computes statistical + optional SHAP-based feature importance for cluster interpretation.
    """

    def __init__(self, config: FeatureAnalysisConfig):
        self.config = config

    @timer
    def analyze(self, result: AnalysisResult) -> FeatureAnalysisResult:
        if result.clustered_data is None or result.best_cluster is None:
            logger.warning("No clustered data available for feature analysis")
            return FeatureAnalysisResult()

        cluster_col = "vaxscope_cluster"
        df = result.clustered_data[result.clustered_data[cluster_col] != OUTLIER_LABEL].copy()

        if df.empty:
            return FeatureAnalysisResult()

        excluded = [cluster_col]
        if result.config and result.config.preprocessing.grouping_variables:
            excluded += result.config.preprocessing.grouping_variables

        feature_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c not in excluded
        ]

        if not feature_cols:
            logger.warning("No numeric feature columns for analysis")
            return FeatureAnalysisResult()

        fa_result = FeatureAnalysisResult()
        fa_result.total_features_tested = len(feature_cols)

        # ── Double-dipping warning ───────────────────────────────────
        logger.warning(
            "NOTE: Statistical tests are applied to the same features used for "
            "clustering. P-values may be inflated (double-dipping). "
            "Interpret effect sizes rather than p-values for biological importance."
        )

        # ── 1. Statistical tests ─────────────────────────────────────────
        if self.config.run_statistical_tests:
            logger.info(f"Running statistical tests for {len(feature_cols)} features...")
            test_type = self._detect_test_type(df, feature_cols)
            fa_result.stat_test_used = test_type

            test_results = self._run_statistical_tests(df, feature_cols, cluster_col, test_type)
            fa_result.test_results = test_results
            fa_result.n_significant = sum(1 for t in test_results if t.significant)

            if test_results:
                rows = []
                for tr in test_results:
                    rows.append({
                        "feature": tr.feature,
                        "test": tr.test_name,
                        "statistic": tr.statistic,
                        "p_value": tr.p_value,
                        "p_adjusted": tr.adjusted_p_value,
                        "effect_size": tr.effect_size,
                        "effect_label": _effect_size_label(tr.effect_size, tr.test_name),
                        "significant": tr.significant,
                    })
                rank_df = pd.DataFrame(rows)
                rank_df = rank_df.sort_values("effect_size", ascending=False, na_position="last")
                rank_df = rank_df.reset_index(drop=True)
                fa_result.feature_ranking = rank_df

                logger.info(
                    f"  → {fa_result.n_significant}/{len(feature_cols)} features "
                    f"significant (FDR q<{self.config.alpha})"
                )

        # ── 2. SHAP values ───────────────────────────────────────────────
        if self.config.run_shap and result.best_ml_model is not None:
            logger.info("Computing SHAP feature importances...")
            shap_vals, shap_feats, shap_mean = self._compute_shap(
                result.best_ml_model, result.ml_ready_data
            )
            fa_result.shap_values = shap_vals
            fa_result.shap_feature_names = shap_feats
            fa_result.shap_mean_abs = shap_mean

            if shap_mean is not None:
                logger.info(f"  → Top SHAP: {shap_mean.head(5).index.tolist()}")
            else:
                logger.info("  → SHAP not available (no shap package or tree model)")

        # ── 3. Permutation p-values for top features ────────────────────
        if (
            self.config.run_statistical_tests
            and self.config.run_permutation_test
            and fa_result.feature_ranking is not None
            and not fa_result.feature_ranking.empty
        ):
            logger.info("Computing permutation p-values (corrects double-dipping)...")
            top_features = fa_result.feature_ranking.head(
                self.config.top_n_features
            )["feature"].tolist()
            perm_pvalues = {}
            test_type = fa_result.stat_test_used
            for feat in top_features:
                perm_p = self._permutation_pvalue(
                    df, feat, cluster_col, test_type,
                    n_permutations=self.config.permutation_n,
                )
                perm_pvalues[feat] = perm_p
            fa_result.feature_ranking["p_permutation"] = (
                fa_result.feature_ranking["feature"].map(perm_pvalues)
            )
            n_perm_sig = sum(1 for p in perm_pvalues.values() if p < self.config.alpha)
            logger.info(
                f"  → {n_perm_sig}/{len(top_features)} top features significant "
                f"by permutation test (p<{self.config.alpha})"
            )

        # ── 4. Pairwise ──────────────────────────────────────────────────
        if self.config.pairwise_analysis:
            logger.info("Running pairwise cluster feature analysis...")
            pairwise_df = self._pairwise_analysis(df, feature_cols, cluster_col)
            fa_result.pairwise_features = pairwise_df

        return fa_result

    # ── Statistical tests ───────────────────────────────────────────────

    def _detect_test_type(self, df: pd.DataFrame, feature_cols: List[str]) -> str:
        if self.config.stat_test != "auto":
            return self.config.stat_test

        sample_cols = feature_cols[:min(10, len(feature_cols))]
        normal_count = 0

        for col in sample_cols:
            vals = df[col].dropna()
            if len(vals) < 3:
                continue
            try:
                sample = vals.sample(min(50, len(vals)), random_state=1337)
                _, p = stats.shapiro(sample)
                if p > 0.05:
                    normal_count += 1
            except Exception:
                pass

        ratio = normal_count / max(len(sample_cols), 1)
        if ratio > 0.5:
            logger.info("Data appears normally distributed → ANOVA")
            return "anova"
        else:
            logger.info("Non-normal data detected → Kruskal-Wallis")
            return "kruskal"

    def _run_statistical_tests(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        cluster_col: str,
        test_type: str,
    ) -> List[FeatureTestResult]:

        cluster_ids = sorted(df[cluster_col].unique())
        groups_map = {c: df[df[cluster_col] == c] for c in cluster_ids}

        raw_results = []
        p_values = []

        for feat in feature_cols:

            # FIX: giữ mapping đúng cluster ↔ data
            valid_groups = []
            for cid in cluster_ids:
                vals = groups_map[cid][feat].dropna().values
                if len(vals) >= 2:
                    valid_groups.append((cid, vals))

            if len(valid_groups) < 2:
                continue

            group_data = [g for _, g in valid_groups]

            try:
                if test_type == "anova":
                    stat, p = stats.f_oneway(*group_data)
                    effect = self._eta_squared(group_data)
                    test_name = "anova"
                else:
                    stat, p = stats.kruskal(*group_data)

                    # FIX epsilon-squared
                    n_total = sum(len(g) for g in group_data)
                    k = len(group_data)
                    effect = self._epsilon_squared(stat, n_total, k)

                    test_name = "kruskal"

                c_means = {int(cid): float(np.mean(g)) for cid, g in valid_groups}
                c_stds  = {int(cid): float(np.std(g))  for cid, g in valid_groups}

                raw_results.append({
                    "feature": feat,
                    "test_name": test_name,
                    "statistic": float(stat),
                    "p_value": float(p),
                    "effect_size": effect,
                    "cluster_means": c_means,
                    "cluster_stds": c_stds,
                })
                p_values.append(float(p))

            except Exception as e:
                logger.debug(f"Test failed for {feat}: {e}")

        if not raw_results:
            return []

        p_adj = _bh_correction(p_values, self.config.alpha)

        test_results = []
        for row, pa in zip(raw_results, p_adj):
            tr = FeatureTestResult(
                feature=row["feature"],
                test_name=row["test_name"],
                statistic=row["statistic"],
                p_value=row["p_value"],
                adjusted_p_value=float(pa),
                effect_size=row["effect_size"],
                significant=float(pa) < self.config.alpha,
                cluster_means=row["cluster_means"],
                cluster_stds=row["cluster_stds"],
            )
            test_results.append(tr)

        return test_results

    def _eta_squared(self, groups: List[np.ndarray]) -> float:
        try:
            grand_mean = np.mean(np.concatenate(groups))
            ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
            ss_total = sum(np.sum((g - grand_mean) ** 2) for g in groups)
            return float(ss_between / ss_total) if ss_total > 0 else 0.0
        except Exception:
            return 0.0

    def _epsilon_squared(self, h_stat: float, n_total: int, k: int) -> float:
        try:
            return float((h_stat - k + 1) / (n_total - k)) if n_total > k else 0.0
        except Exception:
            return 0.0

    def _permutation_pvalue(
        self,
        df: pd.DataFrame,
        feature_col: str,
        cluster_col: str,
        test_type: str,
        n_permutations: int = 500,
    ) -> float:
        """
        Compute permutation-based p-value by shuffling cluster labels.

        This addresses the double-dipping problem: observed p-values from
        standard tests are inflated because features were used for clustering.
        Permutation tests provide a valid null distribution.
        """
        cluster_ids = sorted(df[cluster_col].unique())

        # Observed statistic
        groups = [df[df[cluster_col] == c][feature_col].dropna().values for c in cluster_ids]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) < 2:
            return 1.0

        try:
            if test_type == "anova":
                obs_stat, _ = stats.f_oneway(*groups)
            else:
                obs_stat, _ = stats.kruskal(*groups)
        except Exception:
            return 1.0

        # Permutation null distribution
        all_vals = df[feature_col].dropna().values
        labels = df.loc[df[feature_col].notna(), cluster_col].values
        n_extreme = 0
        rng = np.random.RandomState(1337)

        for _ in range(n_permutations):
            perm_labels = rng.permutation(labels)
            perm_groups = [all_vals[perm_labels == c] for c in cluster_ids]
            perm_groups = [g for g in perm_groups if len(g) >= 2]
            if len(perm_groups) < 2:
                continue
            try:
                if test_type == "anova":
                    perm_stat, _ = stats.f_oneway(*perm_groups)
                else:
                    perm_stat, _ = stats.kruskal(*perm_groups)
                if perm_stat >= obs_stat:
                    n_extreme += 1
            except Exception:
                continue

        return (n_extreme + 1) / (n_permutations + 1)

    # ── SHAP ────────────────────────────────────────────────────────────

    def _compute_shap(self, ml_result: MLModelResult, ml_data: Optional[pd.DataFrame]):

        if ml_data is None or ml_result.trained_model is None:
            return None, None, None

        try:
            import shap
        except ImportError:
            logger.info("shap not installed — skipping SHAP (pip install shap)")
            return None, None, None

        try:
            outcome_col = "vaxscope_cluster"

            # tránh leakage nếu có train data
            if hasattr(ml_result, "X_train"):
                X = ml_result.X_train.copy()
            else:
                feature_cols = [c for c in ml_data.columns if c != outcome_col]
                X = ml_data[feature_cols]

            X = X.select_dtypes(include=[np.number]).dropna()

            if X.empty:
                return None, None, None

            if len(X) > self.config.shap_max_samples:
                X = X.sample(self.config.shap_max_samples, random_state=1337)

            model = ml_result.trained_model
            model_type = type(model).__name__.lower()

            n_classes = len(getattr(model, "classes_", [])) if hasattr(model, "classes_") else 2
            is_gbm = type(model).__name__ == "GradientBoostingClassifier"
            is_tree_compatible = (
                any(k in model_type for k in ("forest", "tree", "boost", "gradient"))
                and not (is_gbm and n_classes > 2)
            )

            if is_tree_compatible:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X)
            else:
                bg = shap.sample(X, min(50, len(X)))
                predict_fn = model.predict_proba if hasattr(model, "predict_proba") else model.predict
                # Silence shap's verbose internal logging (np.sum, phi arrays, etc)
                logging.getLogger("shap").setLevel(logging.WARNING)
                explainer = shap.KernelExplainer(predict_fn, bg)
                shap_values = explainer.shap_values(X)

            # Handle all SHAP output formats: list, 2D, or 3D arrays
            # - list: multiclass older shap (list of (n_samples, n_features) per class)
            # - 2D: binary or KernelExplainer (n_samples, n_features)
            # - 3D: newer TreeExplainer multiclass (n_samples, n_features, n_classes)
            if isinstance(shap_values, list):
                # Average over classes for each sample/feature
                shap_arr = np.mean(np.abs(np.stack(shap_values)), axis=0)   # → (n_samples, n_features)
            else:
                shap_arr = np.abs(shap_values)
                # If 3D (n_samples, n_features, n_classes), average over classes
                if shap_arr.ndim == 3:
                    shap_arr = shap_arr.mean(axis=2)                        # → (n_samples, n_features)

            # Now shap_arr is guaranteed (n_samples, n_features), safe to compute per-feature mean
            mean_abs = pd.Series(shap_arr.mean(axis=0), index=X.columns).sort_values(ascending=False)

            logger.info(f"SHAP computed for {len(X)} samples")
            return shap_arr, list(X.columns), mean_abs

        except Exception as e:
            logger.warning(f"SHAP failed: {e}")
            return None, None, None

    # ── Pairwise ────────────────────────────────────────────────────────

    def _pairwise_analysis(
        self, df: pd.DataFrame, feature_cols: List[str], cluster_col: str
    ) -> pd.DataFrame:

        cluster_ids = sorted(df[cluster_col].unique())
        rows = []

        for i, cid_a in enumerate(cluster_ids):
            for cid_b in cluster_ids[i + 1:]:

                ga = df[df[cluster_col] == cid_a]
                gb = df[df[cluster_col] == cid_b]

                pair_label = f"C{cid_a} vs C{cid_b}"

                feat_ps = []
                for feat in feature_cols:
                    a_vals = ga[feat].dropna().values
                    b_vals = gb[feat].dropna().values

                    if len(a_vals) < 2 or len(b_vals) < 2:
                        continue

                    try:
                        u_stat, p = stats.mannwhitneyu(a_vals, b_vals, alternative="two-sided")
                        n_a, n_b = len(a_vals), len(b_vals)
                        r = abs(1 - (2 * u_stat) / (n_a * n_b))

                        feat_ps.append((feat, float(p), float(r)))
                    except Exception:
                        pass

                feat_ps.sort(key=lambda x: x[1])

                for feat, p_val, eff in feat_ps[:self.config.top_n_features]:
                    rows.append({
                        "cluster_pair": pair_label,
                        "feature": feat,
                        "p_value": p_val,
                        "effect_size_r": eff,
                        "significant": p_val < self.config.alpha,
                    })

        return pd.DataFrame(rows) if rows else pd.DataFrame()