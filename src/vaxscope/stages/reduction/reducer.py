"""
VaxScope Dimensionality Reduction Stage

Implements t-SNE, UMAP, and PCA dimensionality reduction.
Mirrors immunaut's calculate_tsne with additional methods.
"""

import logging
import numpy as np
import pandas as pd
from typing import Optional, List, Tuple
from sklearn.decomposition import PCA

from vaxscope.config.settings import ReductionConfig
from vaxscope.core.models import ReductionResult
from vaxscope.core.utils import get_numeric_columns, timer

logger = logging.getLogger(__name__)


class DimensionalityReducer:
    """
    Handles dimensionality reduction for the VaxScope pipeline.

    Supports t-SNE (primary), UMAP, and PCA methods.
    Mirrors immunaut's calculate_tsne function with extended capabilities.
    """

    def __init__(self, config: ReductionConfig, random_state: int = 1337):
        self.config = config
        self.random_state = random_state
        self._reducer = None
        self._pca_preprocessor = None

    @timer
    def fit_transform(
        self,
        df: pd.DataFrame,
        grouping_variables: Optional[List[str]] = None,
    ) -> ReductionResult:
        """
        Perform dimensionality reduction on the input data.

        Args:
            df: Preprocessed DataFrame
            grouping_variables: Columns to exclude from reduction

        Returns:
            ReductionResult with embeddings and metadata
        """
        # Extract numeric columns only (exclude grouping variables)
        exclude = grouping_variables or []
        numeric_data = self._prepare_data(df, exclude)

        logger.info(
            f"Dimensionality reduction ({self.config.method}): "
            f"{numeric_data.shape[0]} samples x {numeric_data.shape[1]} features"
        )

        # Validate sufficient data
        if len(numeric_data) < 4:
            raise ValueError(
                f"Insufficient data: {len(numeric_data)} samples "
                f"(minimum 4 required for dimensionality reduction)"
            )

        # Apply PCA as initial preprocessing step (as in immunaut)
        data_for_reduction, initial_dims, explained_variance = self._apply_initial_pca(
            numeric_data
        )

        # Apply selected reduction method
        if self.config.method == "tsne":
            embeddings, metadata = self._run_tsne(data_for_reduction)
        elif self.config.method == "umap":
            embeddings, metadata = self._run_umap(data_for_reduction)
        elif self.config.method == "pca":
            embeddings, metadata = self._run_pca(numeric_data)
        else:
            raise ValueError(f"Unknown reduction method: {self.config.method}")

        result = ReductionResult(
            embeddings=embeddings,
            method=self.config.method,
            perplexity=self.config.perplexity if self.config.method == "tsne" else None,
            n_iter=self.config.max_iter if self.config.method == "tsne" else None,
            explained_variance_ratio=explained_variance,
            metadata={
                "initial_dims": initial_dims,
                "n_samples": len(numeric_data),
                "n_features": numeric_data.shape[1],
                "random_state": self.random_state,
                **metadata,
            }
        )

        logger.info(f"Reduction complete. Embedding shape: {embeddings.shape}")
        return result

    def _prepare_data(self, df: pd.DataFrame, exclude: List[str]) -> pd.DataFrame:
        """Prepare numeric data for reduction."""
        numeric_cols = get_numeric_columns(df, exclude=exclude)

        if not numeric_cols:
            raise ValueError("No numeric columns available for dimensionality reduction")

        data = df[numeric_cols].copy()

        # Remove zero-variance columns
        variances = data.var()
        zero_var_cols = variances[variances == 0].index.tolist()
        if zero_var_cols:
            data = data.drop(columns=zero_var_cols)
            logger.info(f"Removed {len(zero_var_cols)} zero-variance columns before reduction")

        # Check for remaining NaN values
        if data.isnull().any().any():
            logger.warning("NaN values detected before reduction - filling with column medians")
            data = data.fillna(data.median())

        return data

    def _apply_initial_pca(
        self, data: pd.DataFrame
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        """
        Apply PCA as initial dimensionality reduction step.
        Mirrors immunaut's initial PCA step in calculate_tsne.
        """
        n_samples, n_features = data.shape

        # Determine number of PCA components
        if self.config.pca_n_components is not None:
            initial_dims = self.config.pca_n_components
        else:
            # Auto-determine: explain 90% variance
            pca_full = PCA(n_components=min(n_samples - 1, n_features))
            pca_full.fit(data)
            cumulative_var = np.cumsum(pca_full.explained_variance_ratio_)
            initial_dims = np.argmax(cumulative_var >= 0.90) + 1
            initial_dims = max(1, min(initial_dims, n_features, 100))

        logger.info(f"Initial PCA: {initial_dims} components")

        # Fit PCA
        self._pca_preprocessor = PCA(
            n_components=initial_dims, random_state=self.random_state
        )
        pca_data = self._pca_preprocessor.fit_transform(data)
        explained_variance = self._pca_preprocessor.explained_variance_ratio_

        return pca_data, initial_dims, explained_variance

    def _run_tsne(self, data: np.ndarray) -> Tuple[np.ndarray, dict]:
        """Run t-SNE dimensionality reduction."""
        from sklearn.manifold import TSNE

        n_samples = len(data)

        # Adjust perplexity dynamically
        perplexity = self.config.perplexity
        max_perplexity = (n_samples - 1) / 3
        if perplexity >= max_perplexity:
            perplexity = min(30.0, max_perplexity)
            logger.info(f"Adjusted perplexity to {perplexity:.1f} for {n_samples} samples")

        # Adjust parameters based on dataset size (mirrors immunaut logic)
        max_iter = self.config.max_iter
        eta = self.config.eta
        theta = self.config.theta
        exaggeration_factor = self.config.exaggeration_factor

        if max_iter == 0 or eta == 0:
            if n_samples < 500:
                max_iter = 10000
                theta = 0.0
                eta = 500.0
            else:
                base_iter = 3000
                complexity = np.sqrt(n_samples * data.shape[1]) / 500
                max_iter = min(int(base_iter + 500 * complexity), 10000)
                eta = 250.0 if n_samples < 5000 else 250.0
                theta = 0.2 if n_samples < 5000 else 0.5

        if exaggeration_factor is None:
            if n_samples < 500:
                exaggeration_factor = 4.0
            elif n_samples < 2000:
                exaggeration_factor = 8.0
            else:
                exaggeration_factor = 12.0

        logger.info(
            f"t-SNE params: perplexity={perplexity:.1f}, max_iter={max_iter}, "
            f"eta={eta:.0f}, theta={theta:.1f}"
        )

        tsne = TSNE(
            n_components=self.config.n_components,
            perplexity=perplexity,
            max_iter=max_iter,
            learning_rate=eta,
            angle=theta,
            random_state=self.random_state,
            n_jobs=1,
        )
        self._reducer = tsne
        embeddings = tsne.fit_transform(data)

        return embeddings, {
            "perplexity": perplexity,
            "max_iter": max_iter,
            "eta": eta,
            "theta": theta,
            "exaggeration_factor": exaggeration_factor,
            "kl_divergence": float(tsne.kl_divergence_),
        }

    def _run_umap(self, data: np.ndarray) -> Tuple[np.ndarray, dict]:
        """Run UMAP dimensionality reduction."""
        try:
            from umap import UMAP
        except ImportError:
            raise ImportError(
                "UMAP is not installed. Install it with: pip install umap-learn"
            )

        n_neighbors = min(15, len(data) - 1)
        umap = UMAP(
            n_components=self.config.n_components,
            n_neighbors=n_neighbors,
            random_state=self.random_state,
        )
        self._reducer = umap
        embeddings = umap.fit_transform(data)

        return embeddings, {"n_neighbors": n_neighbors}

    def _run_pca(self, data: pd.DataFrame) -> Tuple[np.ndarray, dict]:
        """Run PCA as standalone reduction method."""
        pca = PCA(
            n_components=self.config.n_components, random_state=self.random_state
        )
        embeddings = pca.fit_transform(data)
        self._reducer = pca

        return embeddings, {
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist()
        }
