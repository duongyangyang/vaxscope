"""Tests for ClusterEvaluator stage."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import pytest
import numpy as np

from vaxscope.config.settings import EvaluationConfig
from vaxscope.core.models import ClusterResult


class TestEvaluation:
    """Tests for ClusterEvaluator."""

    def _make_cluster_result(
        self, n_clusters: int, modularity: float, silhouette: float
    ) -> ClusterResult:
        labels = np.repeat(np.arange(n_clusters), 10)
        np.random.shuffle(labels)
        return ClusterResult(
            labels=labels,
            n_clusters=n_clusters,
            method="test",
            modularity=modularity,
            silhouette_score=silhouette,
            davies_bouldin_index=1.0 - silhouette,
            calinski_harabasz_index=silhouette * 100,
            cluster_sizes={i: 10 for i in range(n_clusters)},
        )

    def test_pick_by_modularity(self):
        from vaxscope.stages.evaluation import ClusterEvaluator

        results = [
            self._make_cluster_result(3, modularity=0.6, silhouette=0.4),
            self._make_cluster_result(4, modularity=0.8, silhouette=0.3),
            self._make_cluster_result(2, modularity=0.5, silhouette=0.5),
        ]
        config = EvaluationConfig(pick_best_method="modularity")
        evaluator = ClusterEvaluator(config=config)
        best = evaluator.select_best(results)

        assert best.modularity == pytest.approx(0.8)
        assert best.n_clusters == 4

    def test_pick_by_silhouette(self):
        from vaxscope.stages.evaluation import ClusterEvaluator

        results = [
            self._make_cluster_result(3, modularity=0.6, silhouette=0.4),
            self._make_cluster_result(4, modularity=0.8, silhouette=0.3),
            self._make_cluster_result(2, modularity=0.5, silhouette=0.6),
        ]
        config = EvaluationConfig(pick_best_method="silhouette")
        evaluator = ClusterEvaluator(config=config)
        best = evaluator.select_best(results)

        assert best.silhouette_score == pytest.approx(0.6)
        assert best.n_clusters == 2

    def test_pick_by_overall(self):
        from vaxscope.stages.evaluation import ClusterEvaluator

        results = [
            self._make_cluster_result(3, modularity=0.7, silhouette=0.5),
            self._make_cluster_result(4, modularity=0.5, silhouette=0.2),
        ]
        config = EvaluationConfig(pick_best_method="overall")
        evaluator = ClusterEvaluator(config=config)
        best = evaluator.select_best(results)

        assert best is not None

    def test_single_result_returned_directly(self):
        from vaxscope.stages.evaluation import ClusterEvaluator

        results = [self._make_cluster_result(3, 0.7, 0.5)]
        config = EvaluationConfig(pick_best_method="modularity")
        evaluator = ClusterEvaluator(config=config)
        best = evaluator.select_best(results)

        assert best.n_clusters == 3

    def test_empty_results_raises(self):
        from vaxscope.stages.evaluation import ClusterEvaluator

        config = EvaluationConfig()
        evaluator = ClusterEvaluator(config=config)
        with pytest.raises(ValueError, match="No cluster results"):
            evaluator.select_best([])
