"""Tests for ClusterEngine stage."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import pytest
import numpy as np

from vaxscope.config.settings import ClusteringConfig


class TestClustering:
    """Tests for ClusterEngine."""

    @pytest.fixture
    def sample_embeddings(self):
        np.random.seed(42)
        centers = [(0, 0), (5, 5), (-5, 5)]
        data = []
        for cx, cy in centers:
            cluster = np.random.randn(25, 2) + [cx, cy]
            data.append(cluster)
        return np.vstack(data)

    def test_hierarchical_clustering(self, sample_embeddings):
        from vaxscope.stages.clustering import ClusterEngine

        config = ClusteringConfig(
            method="hierarchical",
            n_clusters=3,
            linkage="ward",
        )
        engine = ClusterEngine(config=config, random_state=42)
        results = engine.cluster(sample_embeddings)

        assert len(results) == 1
        result = results[0]
        assert result.n_clusters == 3
        assert len(result.labels) == len(sample_embeddings)

    def test_dbscan_clustering(self, sample_embeddings):
        from vaxscope.stages.clustering import ClusterEngine

        config = ClusteringConfig(
            method="density",
            eps_quantile=0.9,
            min_pts_adjustment=1.0,
        )
        engine = ClusterEngine(config=config, random_state=42)
        results = engine.cluster(sample_embeddings)

        assert len(results) == 1
        result = results[0]
        assert result.n_clusters >= 1
        assert len(result.labels) == len(sample_embeddings)

    def test_gmm_clustering(self, sample_embeddings):
        from vaxscope.stages.clustering import ClusterEngine

        config = ClusteringConfig(
            method="mclust",
            n_clusters=3,
        )
        engine = ClusterEngine(config=config, random_state=42)
        results = engine.cluster(sample_embeddings)

        assert len(results) == 1
        result = results[0]
        assert result.n_clusters >= 1

    def test_cluster_result_metrics(self, sample_embeddings):
        from vaxscope.stages.clustering import ClusterEngine

        config = ClusteringConfig(method="hierarchical", n_clusters=3)
        engine = ClusterEngine(config=config, random_state=42)
        results = engine.cluster(sample_embeddings)

        r = results[0]
        assert r.silhouette_score is not None
        assert r.davies_bouldin_index is not None
        assert r.cluster_sizes is not None
        assert sum(r.cluster_sizes.values()) == len(sample_embeddings)
        assert r.centroids is not None

    def test_louvain_clustering(self, sample_embeddings):
        """Test Louvain community detection clustering."""
        pytest.importorskip("igraph")
        pytest.importorskip("leidenalg")
        from vaxscope.stages.clustering import ClusterEngine

        config = ClusteringConfig(
            method="louvain",
            target_clusters_range=[2, 4],
            resolution_increments=[0.1, 0.5],
            min_modularities=[0.1, 0.3],
        )
        engine = ClusterEngine(config=config, random_state=42)
        results = engine.cluster(sample_embeddings)

        assert len(results) >= 1
        result = results[0]
        # Louvain may return outlier label -1 for noise; valid clusters >= 1
        unique_labels = set(result.labels)
        non_outlier = unique_labels - {-1}
        assert len(non_outlier) >= 1
        assert len(result.labels) == len(sample_embeddings)
