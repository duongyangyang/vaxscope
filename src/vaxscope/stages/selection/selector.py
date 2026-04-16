"""
VaxScope ML Model Selection Stage
"""

import logging
import time
import numpy as np
import pandas as pd
from typing import List, Optional, Dict, Tuple
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_validate
from sklearn.metrics import make_scorer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
    classification_report,
    f1_score,
)
from sklearn.inspection import permutation_importance

from vaxscope.config.settings import SelectionConfig
from vaxscope.core.models import MLModelResult
from vaxscope.core.utils import timer

logger = logging.getLogger(__name__)

# Available model registry
MODEL_REGISTRY = {
    "random_forest": lambda rs: RandomForestClassifier(
        n_estimators=100, random_state=rs, n_jobs=-1
    ),
    "gradient_boosting": lambda rs: GradientBoostingClassifier(
        n_estimators=100, random_state=rs
    ),
    "svm": lambda rs: SVC(
        probability=True, random_state=rs, kernel="rbf"
    ),
    "logistic": lambda rs: LogisticRegression(
        penalty=None, random_state=rs, max_iter=1000, solver="lbfgs"
    ),
    "naive_bayes": lambda rs: GaussianNB(),
    "rf": lambda rs: RandomForestClassifier(n_estimators=100, random_state=rs, n_jobs=-1),
    "gb": lambda rs: GradientBoostingClassifier(n_estimators=100, random_state=rs),
    "nb": lambda rs: GaussianNB(),
}


class ModelSelector:
    """
    Automated ML model training and evaluation for cluster separability.

    NOTE: This stage measures how well clusters are separable in feature
    space. High AUROC indicates well-separated clusters, but does NOT prove
    biological or clinical significance of the clustering.
    """

    def __init__(self, config: SelectionConfig):
        self.config = config

    @timer
    def run(self, dataset: pd.DataFrame) -> Tuple[List[MLModelResult], bool]:
        """
        Train and evaluate multiple ML models on cluster assignments.

        Uses stratified k-fold cross-validation (default) or single split.

        Returns:
            Tuple of (list of MLModelResult, is_binary_classification)
        """
        outcome_col = self.config.outcome_column

        if outcome_col not in dataset.columns:
            raise ValueError(
                f"Outcome column '{outcome_col}' not found in dataset. "
                f"Available columns: {list(dataset.columns)}"
            )

        # Prepare features and target
        X = dataset.drop(columns=[outcome_col])
        y = dataset[outcome_col].astype(str)

        # Validate names for sklearn
        y = y.apply(lambda v: f"c{v}" if v[0].isdigit() else v)

        # Encode labels
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        classes = le.classes_

        is_binary = len(classes) == 2
        logger.info(
            f"ML Separability: {len(classes)} classes "
            f"({'binary' if is_binary else 'multiclass'} classification)"
        )
        logger.info(f"Training models: {self.config.packages}")

        # Filter out singleton classes (< 2 samples) — they cannot be split
        # into train AND test, breaking stratification, CV, and AUROC computation.
        # A 1-sample class is not statistically meaningful for ML separability.
        unique_classes_enc, class_counts = np.unique(y_encoded, return_counts=True)
        singleton_mask = class_counts < 2

        if singleton_mask.any():
            singleton_classes = unique_classes_enc[singleton_mask]
            singleton_names = [str(classes[c]) for c in singleton_classes]
            logger.warning(
                f"Filtering {len(singleton_classes)} singleton class(es) from ML dataset: "
                f"{singleton_names} (each has < 2 samples). "
                f"Stratified split and AUROC require ≥ 2 samples per class."
            )

            # Remove rows belonging to singleton classes
            keep_mask = ~np.isin(y_encoded, singleton_classes)
            X = X[keep_mask]
            y_encoded = y_encoded[keep_mask]

            # Re-encode to ensure contiguous labels (0, 1, 2, ...) after filtering
            le = LabelEncoder()
            y_encoded = le.fit_transform(y_encoded)
            classes = le.classes_
            is_binary = len(classes) == 2

            logger.info(
                f"ML dataset after filtering: {len(X)} samples, {len(classes)} classes"
            )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_encoded,
            test_size=1.0 - self.config.partition_split,
            random_state=self.config.random_state,
            stratify=y_encoded,
        )

        # Apply preprocessing
        X_train, X_test = self._preprocess_features(X_train, X_test)

        results = []
        for model_name in self.config.packages:
            result = self._train_evaluate_model(
                model_name=model_name,
                X_train=X_train,
                X_test=X_test,
                y_train=y_train,
                y_test=y_test,
                X_full=pd.concat([X_train, X_test]),
                y_full=np.concatenate([y_train, y_test]),
                classes=classes,
                le=le,
                is_binary=is_binary,
            )
            if result is not None:
                results.append(result)

        # Sort by AUROC
        results.sort(
            key=lambda r: r.weighted_auroc or r.auroc or 0.0, reverse=True
        )
        if results:
            best = results[0]
            auroc_str = f"{best.auroc:.4f}" if best.auroc is not None else "N/A"
            cv_str = ""
            if best.metadata.get("cv_auroc_mean") is not None:
                cv_str = f", CV={best.metadata['cv_auroc_mean']:.4f}±{best.metadata['cv_auroc_std']:.4f}"
            logger.info(
                f"ML Separability complete. Best model: {best.model_name} "
                f"(AUROC={auroc_str}{cv_str})"
            )
        else:
            logger.warning("ML Separability: no models were successfully trained")

        return results, is_binary

    def _preprocess_features(
        self, X_train: pd.DataFrame, X_test: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Apply preprocessing to feature matrices."""
        from sklearn.preprocessing import StandardScaler
        from sklearn.impute import SimpleImputer

        X_train = X_train.copy()
        X_test = X_test.copy()

        # Remove non-numeric columns
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        X_train = X_train[numeric_cols]
        X_test = X_test[numeric_cols]

        # Impute
        imputer = SimpleImputer(strategy="median")
        X_train = pd.DataFrame(
            imputer.fit_transform(X_train), columns=numeric_cols
        )
        X_test = pd.DataFrame(
            imputer.transform(X_test), columns=numeric_cols
        )

        # Scale
        if "scale" in self.config.preprocessing or "center" in self.config.preprocessing:
            scaler = StandardScaler()
            X_train = pd.DataFrame(
                scaler.fit_transform(X_train), columns=numeric_cols
            )
            X_test = pd.DataFrame(
                scaler.transform(X_test), columns=numeric_cols
            )

        return X_train, X_test

    def _train_evaluate_model(
        self,
        model_name: str,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: np.ndarray,
        y_test: np.ndarray,
        X_full: pd.DataFrame,
        y_full: np.ndarray,
        classes: np.ndarray,
        le: LabelEncoder,
        is_binary: bool,
    ) -> Optional[MLModelResult]:
        """Train a single model and compute evaluation metrics."""
        if model_name not in MODEL_REGISTRY:
            logger.warning(f"Unknown model '{model_name}', skipping")
            return None

        logger.info(f"Training model: {model_name}")
        start_time = time.time()

        try:
            model = MODEL_REGISTRY[model_name](self.config.random_state)

            # Train model (with soft timeout via signal on Unix, direct call otherwise)
            trained = False
            try:
                import signal

                def _timeout_handler(signum, frame):
                    raise TimeoutError(
                        f"Training exceeded {self.config.training_timeout}s"
                    )

                if hasattr(signal, "SIGALRM"):
                    signal.signal(signal.SIGALRM, _timeout_handler)
                    signal.alarm(int(self.config.training_timeout))

                model.fit(X_train, y_train)
                trained = True

                if hasattr(signal, "SIGALRM"):
                    signal.alarm(0)  # Cancel alarm

            except TimeoutError:
                logger.warning(f"Model '{model_name}' training timed out after "
                               f"{self.config.training_timeout}s")
                return None

            if not trained:
                return None

            # Predictions
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

            # Metrics
            cm = confusion_matrix(y_test, y_pred, labels=np.arange(len(classes)))
            report = classification_report(
                y_test, y_pred,
                labels=np.arange(len(classes)),
                target_names=[str(c) for c in classes],
                zero_division=0
            )

            # AUROC
            auroc = None
            weighted_auroc = None
            macro_f1 = None

            if y_prob is not None:
                if is_binary:
                    auroc = float(roc_auc_score(y_test, y_prob[:, 1]))
                else:
                    try:
                        auroc = float(
                            roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro")
                        )
                        weighted_auroc = float(
                            roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")
                        )
                    except Exception:
                        auroc = None

                    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))

            # Feature importances
            feature_importances = None
            if hasattr(model, "feature_importances_"):
                feature_importances = pd.Series(
                    model.feature_importances_, index=X_train.columns
                ).sort_values(ascending=False)
            elif hasattr(model, "coef_"):
                feature_importances = pd.Series(
                    np.abs(model.coef_[0]) if is_binary else np.abs(model.coef_).mean(axis=0),
                    index=X_train.columns,
                ).sort_values(ascending=False)

            # ── k-fold cross-validation ──────────────────────────────
            cv_auroc_mean = None
            cv_auroc_std = None
            n_folds = self.config.cv_folds
            try:
                cv_model = MODEL_REGISTRY[model_name](self.config.random_state)

                # Check if any class has fewer samples than n_folds
                # StratifiedKFold requires min_samples_per_group >= n_splits
                unique_classes, class_counts = np.unique(y_full, return_counts=True)
                min_class_count = int(np.min(class_counts))

                if min_class_count < 2:
                    # Safety net — singletons should already be filtered in run()
                    minority_class = int(unique_classes[np.argmin(class_counts)])
                    logger.info(
                        f"  CV skipped for {model_name}: class {minority_class} has only "
                        f"{min_class_count} sample(s) — StratifiedKFold requires ≥ 2 per class."
                    )
                    raise ValueError(f"CV skipped: singleton class {minority_class}")
                elif min_class_count < n_folds:
                    # Reduce n_folds to match min samples per class (safe: min_class_count >= 2)
                    n_folds_original = n_folds
                    n_folds = min_class_count
                    logger.debug(
                        f"  CV: class {int(unique_classes[np.argmin(class_counts)])} "
                        f"has only {min_class_count} sample(s) — reducing folds {n_folds_original} → {n_folds}."
                    )

                skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=self.config.random_state)

                if is_binary:
                    # Standard binary scorer — no missing-class risk.
                    cv_scores = cross_val_score(
                        cv_model, X_full, y_full, cv=skf, scoring="roc_auc"
                    )
                    cv_scores = np.array(cv_scores, dtype=float)
                else:
                    # Multiclass: some folds may not contain every class in their
                    # test split (sparse clusters, heavy class imbalance).  The
                    # built-in "roc_auc_ovr" string scorer raises ValueError in
                    # that situation and aborts the entire CV run.  Instead we
                    # score each fold manually and return NaN for any fold where
                    # class coverage is incomplete, then warn so the user knows.
                    all_classes = np.unique(y_full)

                    def _safe_ovr_auroc_scorer(y_true, y_pred, **kwargs):
                        """Per-fold OVR AUROC scorer; returns NaN if a class is absent."""
                        present = np.unique(y_true)
                        if len(present) < len(all_classes):
                            return np.nan
                        try:
                            return roc_auc_score(
                                y_true, y_pred, multi_class="ovr", average="macro",
                                labels=all_classes,
                            )
                        except ValueError:
                            return np.nan

                    safe_scorer = make_scorer(_safe_ovr_auroc_scorer, needs_proba=True)
                    cv_results = cross_validate(
                        cv_model, X_full, y_full, cv=skf, scoring=safe_scorer
                    )
                    cv_scores = np.array(cv_results["test_score"], dtype=float)

                valid_mask = ~np.isnan(cv_scores)
                n_skipped = int(np.sum(~valid_mask))
                valid_scores = cv_scores[valid_mask]

                if valid_scores.size > 0:
                    cv_auroc_mean = float(np.mean(valid_scores))
                    cv_auroc_std = float(np.std(valid_scores))
                    logger.info(
                        f"  {model_name} {n_folds}-fold CV AUROC: "
                        f"{cv_auroc_mean:.4f} ± {cv_auroc_std:.4f}"
                        + (f" ({n_skipped} fold(s) skipped)" if n_skipped > 0 else "")
                    )
                else:
                    logger.debug(
                        f"  {model_name} CV: all {n_folds} fold(s) skipped — cv_auroc_mean left as None."
                    )
            except Exception as e:
                logger.debug(f"  CV skipped for {model_name}: {e}")

            # ── Bootstrap confidence interval for AUROC ──────────────
            auroc_ci_lower = None
            auroc_ci_upper = None
            n_boot = self.config.bootstrap_n
            if auroc is not None and y_prob is not None and n_boot > 0:
                try:
                    boot_aurocs = []
                    rng = np.random.RandomState(self.config.random_state)
                    for _ in range(n_boot):
                        idx = rng.choice(len(y_test), size=len(y_test), replace=True)
                        if len(np.unique(y_test[idx])) < 2:
                            continue
                        if is_binary:
                            score = roc_auc_score(y_test[idx], y_prob[idx, 1])
                        else:
                            try:
                                score = roc_auc_score(
                                    y_test[idx], y_prob[idx], multi_class="ovr", average="macro"
                                )
                            except Exception:
                                continue
                        boot_aurocs.append(score)
                    if boot_aurocs:
                        auroc_ci_lower = float(np.percentile(boot_aurocs, 2.5))
                        auroc_ci_upper = float(np.percentile(boot_aurocs, 97.5))
                        logger.info(
                            f"  {model_name} AUROC 95% CI: "
                            f"[{auroc_ci_lower:.4f}, {auroc_ci_upper:.4f}]"
                        )
                except Exception as e:
                    logger.debug(f"  Bootstrap CI failed for {model_name}: {e}")

            elapsed = time.time() - start_time
            auroc_display = f"{auroc:.4f}" if auroc is not None else "N/A"
            logger.info(
                f"Model '{model_name}' trained in {elapsed:.2f}s | "
                f"AUROC={auroc_display}"
            )

            return MLModelResult(
                model_name=model_name,
                trained_model=model,
                auroc=auroc,
                weighted_auroc=weighted_auroc,
                macro_f1=macro_f1,
                accuracy=float((y_pred == y_test).mean()),
                confusion_matrix=cm,
                classification_report=report,
                feature_importances=feature_importances,
                predictions=y_pred,
                probabilities=y_prob,
                is_binary=is_binary,
                metadata={
                    "training_time_seconds": elapsed,
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "classes": list(classes),
                    "cv_folds": n_folds,
                    "cv_auroc_mean": cv_auroc_mean,
                    "cv_auroc_std": cv_auroc_std,
                    "auroc_ci_lower": auroc_ci_lower,
                    "auroc_ci_upper": auroc_ci_upper,
                },
            )

        except Exception as e:
            logger.error(f"Failed to train model '{model_name}': {e}")
            return None

    def compute_average_auroc(
        self, results: List[MLModelResult], top_n: int = 5
    ) -> float:
        """
        Compute average AUROC of top N models.
        Used for SIMON cluster selection.
        """
        aurocs = []
        for r in results:
            score = r.weighted_auroc or r.auroc
            if score is not None:
                aurocs.append(score)

        if not aurocs:
            return 0.0

        top_aurocs = sorted(aurocs, reverse=True)[:top_n]
        return float(np.mean(top_aurocs))
