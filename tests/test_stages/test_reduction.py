"""Tests for DimensionalityReducer stage."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import pytest
import numpy as np
import pandas as pd

from vaxscope.config.settings import ReductionConfig


class TestReduction:
    """Tests for DimensionalityReducer."""

    def test_tsne_basic(self, minimal_data):
        from vaxscope.stages.reduction import DimensionalityReducer

        config = ReductionConfig(
            method="tsne",
            perplexity=5.0,
            max_iter=300,
        )
        reducer = DimensionalityReducer(config=config, random_state=42)
        result = reducer.fit_transform(minimal_data)

        assert result.embeddings.shape == (30, 2)
        assert result.method == "tsne"
        assert result.perplexity is not None

    def test_pca_basic(self, minimal_data):
        from vaxscope.stages.reduction import DimensionalityReducer

        config = ReductionConfig(method="pca", n_components=2)
        reducer = DimensionalityReducer(config=config, random_state=42)
        result = reducer.fit_transform(minimal_data)

        assert result.embeddings.shape == (30, 2)
        assert result.method == "pca"

    def test_reduction_with_grouping_vars(self, synthetic_data):
        from vaxscope.stages.reduction import DimensionalityReducer

        config = ReductionConfig(method="pca", n_components=2)
        reducer = DimensionalityReducer(config=config, random_state=42)
        result = reducer.fit_transform(synthetic_data, grouping_variables=["group_var"])

        assert result.embeddings.shape[0] == len(synthetic_data)

    def test_reduction_raises_on_too_few_samples(self):
        from vaxscope.stages.reduction import DimensionalityReducer

        tiny_df = pd.DataFrame(np.random.randn(3, 5), columns=[f"f{i}" for i in range(5)])
        config = ReductionConfig(method="pca", n_components=2)
        reducer = DimensionalityReducer(config=config)

        with pytest.raises(ValueError, match="Insufficient data"):
            reducer.fit_transform(tiny_df)

    def test_umap_basic(self, minimal_data):
        """Test UMAP dimensionality reduction."""
        pytest.importorskip("umap")
        from vaxscope.stages.reduction import DimensionalityReducer

        config = ReductionConfig(method="umap", n_components=2)
        reducer = DimensionalityReducer(config=config, random_state=42)
        result = reducer.fit_transform(minimal_data)

        assert result.embeddings.shape == (30, 2)
        assert result.method == "umap"
