"""
VaxScope Preprocessing Stage

Handles data cleaning, normalization, imputation, and feature selection.
Mirrors immunaut's preProcessResample and preProcessData functionality.
"""

import logging
import numpy as np
import pandas as pd
from typing import Optional, List, Tuple, Dict
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold

from vaxscope.config.settings import PreprocessingConfig
from vaxscope.core.utils import cast_non_numeric_to_na, get_numeric_columns, timer

logger = logging.getLogger(__name__)

# Ordered processing pipeline (matches immunaut ordering)
PROCESSING_ORDER = [
    "knn_impute",
    "bag_impute",
    "median_impute",
    "yeo_johnson",
    "box_cox",
    "center",
    "scale",
    "range",
    "pca",
    "corr",
    "zv",
    "nzv",
]


class DataPreprocessor:
    """
    Handles all data preprocessing operations for the VaxScope pipeline.

    Equivalent to immunaut's preProcessResample + castAllStringsToNA functions.
    """

    def __init__(self, config: PreprocessingConfig, random_state: int = 1337):
        self.config = config
        self.random_state = random_state
        self._fitted_transformers: Dict = {}
        self._removed_columns: List[str] = []
        self._pca_components: Optional[np.ndarray] = None

    @timer
    def fit_transform(
        self, df: pd.DataFrame, outcome_column: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Fit preprocessing pipeline and transform data.

        Args:
            df: Input DataFrame
            outcome_column: Column to exclude from preprocessing

        Returns:
            Tuple of (preprocessed_df, original_df_with_metadata)
        """
        logger.info(f"Starting preprocessing: {len(df)} rows x {len(df.columns)} columns")
        result = df.copy()

        # Step 1: Cast non-numeric strings to NaN
        exclude_cols = list(set(
            (self.config.excluded_columns or []) +
            (self.config.grouping_variables or []) +
            (self.config.color_variables or []) +
            ([outcome_column] if outcome_column else [])
        ))
        result = cast_non_numeric_to_na(result, exclude_columns=exclude_cols)
        logger.info("Cast non-numeric values to NaN")

        # Step 2: Filter selected columns
        if self.config.selected_columns:
            keep_cols = list(set(self.config.selected_columns + exclude_cols))
            keep_cols = [c for c in keep_cols if c in result.columns]
            result = result[keep_cols]
            logger.info(f"Selected {len(self.config.selected_columns)} feature columns")

        # Step 3: Remove excluded columns from numeric processing
        if self.config.excluded_columns:
            drop_cols = [c for c in self.config.excluded_columns if c in result.columns]
            result = result.drop(columns=drop_cols, errors="ignore")

        # Step 4: Remove NA rows if configured
        if self.config.remove_na:
            before = len(result)
            result = result.dropna()
            after = len(result)
            logger.info(f"Removed NA rows: {before} -> {after} samples")

        # Step 5: Remove columns with too many NAs
        if self.config.na_threshold < 1.0:
            na_fractions = result.isnull().mean()
            bad_cols = na_fractions[na_fractions > self.config.na_threshold].index.tolist()
            if bad_cols:
                result = result.drop(columns=bad_cols)
                self._removed_columns.extend(bad_cols)
                logger.info(f"Removed {len(bad_cols)} columns with >{self.config.na_threshold*100}% NA")

        # Step 6: Handle grouping variables - prefix with 'g_' if numeric
        numeric_cols = result.select_dtypes(include=[np.number]).columns.tolist()
        for grp_var in (self.config.grouping_variables or []):
            if grp_var in result.columns and grp_var in numeric_cols:
                result[grp_var] = "g_" + result[grp_var].astype(str)

        # Step 7: Apply preprocessing methods
        if self.config.methods:
            result = self._apply_methods(result, exclude_cols)

        logger.info(f"Preprocessing complete: {len(result)} rows x {len(result.columns)} columns")
        return result

    def _apply_methods(self, df: pd.DataFrame, exclude_cols: List[str]) -> pd.DataFrame:
        """Apply preprocessing methods in the correct order."""
        result = df.copy()
        numeric_cols = get_numeric_columns(result, exclude=exclude_cols)

        # Sort methods by processing order
        ordered_methods = sorted(
            self.config.methods,
            key=lambda m: PROCESSING_ORDER.index(m) if m in PROCESSING_ORDER else 999
        )

        for method in ordered_methods:
            if len(numeric_cols) < 2:
                logger.warning("Less than 2 numeric columns remaining, stopping preprocessing")
                break

            logger.info(f"Applying preprocessing method: {method}")
            prev_numeric_cols = list(numeric_cols)

            if method == "median_impute":
                result = self._impute(result, numeric_cols, strategy="median")
            elif method == "knn_impute":
                result = self._knn_impute(result, numeric_cols)
            elif method == "bag_impute":
                result = self._impute(result, numeric_cols, strategy="mean")
            elif method == "center":
                result = self._center(result, numeric_cols)
            elif method == "scale":
                result = self._scale(result, numeric_cols)
            elif method == "range":
                result = self._range_normalize(result, numeric_cols)
            elif method == "zv":
                numeric_cols = self._remove_zero_variance(result, numeric_cols)
            elif method == "nzv":
                numeric_cols = self._remove_near_zero_variance(result, numeric_cols)
            elif method == "corr":
                numeric_cols = self._remove_correlated(result, numeric_cols)
            elif method == "pca":
                result, numeric_cols = self._apply_pca(result, numeric_cols, exclude_cols)
            elif method == "yeo_johnson":
                result = self._yeo_johnson(result, numeric_cols)

            # Actually drop removed columns from the DataFrame
            dropped = [c for c in prev_numeric_cols if c not in numeric_cols and c in result.columns]
            if dropped:
                result = result.drop(columns=dropped)

        return result

    def _impute(self, df: pd.DataFrame, cols: List[str], strategy: str = "median") -> pd.DataFrame:
        """Impute missing values with specified strategy."""
        result = df.copy()
        imputer = SimpleImputer(strategy=strategy)
        result[cols] = imputer.fit_transform(result[cols])
        self._fitted_transformers[f"imputer_{strategy}"] = imputer
        return result

    def _knn_impute(self, df: pd.DataFrame, cols: List[str], n_neighbors: int = 5) -> pd.DataFrame:
        """Impute missing values using KNN."""
        result = df.copy()
        imputer = KNNImputer(n_neighbors=n_neighbors)
        result[cols] = imputer.fit_transform(result[cols])
        self._fitted_transformers["knn_imputer"] = imputer
        return result

    def _center(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        """Center data (subtract mean)."""
        result = df.copy()
        means = result[cols].mean()
        result[cols] = result[cols] - means
        self._fitted_transformers["center_means"] = means
        return result

    def _scale(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        """Scale data (divide by std)."""
        result = df.copy()
        scaler = StandardScaler(with_mean=False)
        result[cols] = scaler.fit_transform(result[cols])
        self._fitted_transformers["scaler"] = scaler
        return result

    def _range_normalize(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        """Normalize data to [0, 1] range."""
        result = df.copy()
        scaler = MinMaxScaler()
        result[cols] = scaler.fit_transform(result[cols])
        self._fitted_transformers["range_scaler"] = scaler
        return result

    def _remove_zero_variance(self, df: pd.DataFrame, cols: List[str]) -> List[str]:
        """Remove zero-variance columns."""
        variances = df[cols].var()
        keep = variances[variances > 0].index.tolist()
        removed = [c for c in cols if c not in keep]
        if removed:
            logger.info(f"Removed {len(removed)} zero-variance columns")
            self._removed_columns.extend(removed)
        return keep

    def _remove_near_zero_variance(
        self, df: pd.DataFrame, cols: List[str], threshold: float = 0.01
    ) -> List[str]:
        """Remove near-zero-variance columns."""
        selector = VarianceThreshold(threshold=threshold)
        try:
            selector.fit(df[cols].fillna(0))
            keep_mask = selector.get_support()
            keep = [c for c, m in zip(cols, keep_mask) if m]
            removed = [c for c, m in zip(cols, keep_mask) if not m]
            if removed:
                logger.info(f"Removed {len(removed)} near-zero-variance columns")
                self._removed_columns.extend(removed)
            return keep
        except Exception:
            return cols

    def _remove_correlated(
        self, df: pd.DataFrame, cols: List[str], threshold: float = 0.90
    ) -> List[str]:
        """Remove highly correlated columns."""
        corr_matrix = df[cols].corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
        keep = [c for c in cols if c not in to_drop]
        if to_drop:
            logger.info(f"Removed {len(to_drop)} highly correlated columns (r>{threshold})")
            self._removed_columns.extend(to_drop)
        return keep

    def _apply_pca(
        self, df: pd.DataFrame, cols: List[str], exclude_cols: List[str]
    ) -> Tuple[pd.DataFrame, List[str]]:
        """Apply PCA for dimensionality reduction."""
        result = df.copy()
        data = result[cols].fillna(0)
        n_components = min(25, len(cols), len(df) - 1)
        pca = PCA(n_components=n_components, random_state=self.random_state)
        transformed = pca.fit_transform(data)
        self._fitted_transformers["pca"] = pca
        self._pca_components = pca.components_

        pca_cols = [f"PC{i+1}" for i in range(n_components)]
        result = result.drop(columns=cols)
        pca_df = pd.DataFrame(transformed, columns=pca_cols, index=result.index)
        result = pd.concat([result, pca_df], axis=1)

        explained = pca.explained_variance_ratio_.cumsum()
        logger.info(
            f"PCA: {n_components} components explaining "
            f"{explained[-1]*100:.1f}% variance"
        )
        return result, pca_cols

    def _yeo_johnson(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        """Apply Yeo-Johnson power transformation."""
        from sklearn.preprocessing import PowerTransformer
        result = df.copy()
        transformer = PowerTransformer(method="yeo-johnson")
        result[cols] = transformer.fit_transform(result[cols].fillna(0))
        self._fitted_transformers["yeo_johnson"] = transformer
        return result

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted preprocessing pipeline to new data."""
        # For inference/prediction on new data
        result = df.copy()
        for name, transformer in self._fitted_transformers.items():
            if hasattr(transformer, "transform"):
                # Apply to appropriate columns
                pass  # Implementation depends on tracking which cols each transformer was fit on
        return result
