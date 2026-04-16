"""
VaxScope Cluster Evaluation Stage
"""

import logging
import numpy as np
from typing import List, Optional

from vaxscope.config.settings import EvaluationConfig
from vaxscope.core.models import ClusterResult
from vaxscope.core.utils import normalize_scores, timer

logger = logging.getLogger(__name__)


class ClusterEvaluator:
    """
    Selects the best clustering configuration from multiple candidates.
    """

    def __init__(self, config: EvaluationConfig):
        self.config = config

    @timer
    def select_best(
        self,
        cluster_results: List[ClusterResult],
        data: Optional[np.ndarray] = None,
    ) -> ClusterResult:
        """
        Select the best clustering result using the configured method.

        Args:
            cluster_results: List of ClusterResult objects to evaluate
            data: Feature-space data (for reference; metrics are pre-computed in ClusterResult)

        Returns:
            The best ClusterResult
        """
        if not cluster_results:
            raise ValueError("No cluster results provided for evaluation")

        if len(cluster_results) == 1:
            logger.info("Only one clustering result available, returning it directly")
            return cluster_results[0]

        method = self.config.pick_best_method
        logger.info(f"Selecting best cluster using method: {method}")

        if method == "modularity":
            return self._pick_by_modularity(cluster_results)
        elif method == "silhouette":
            return self._pick_by_silhouette(cluster_results)
        elif method == "overall":
            return self._pick_by_overall_score(cluster_results)
        elif method == "simon":
            # SIMON requires ML training - handled in selection stage
            # Fall back to modularity here
            logger.info("SIMON method requires ML stage - using modularity for pre-selection")
            return self._pick_by_modularity(cluster_results)
        else:
            logger.warning(f"Unknown method '{method}', defaulting to modularity")
            return self._pick_by_modularity(cluster_results)

    def _pick_by_modularity(self, results: List[ClusterResult]) -> ClusterResult:
        """Pick clustering with highest modularity score."""
        valid = [r for r in results if r.modularity is not None]
        if not valid:
            logger.warning("No results with modularity scores, returning first result")
            return results[0]

        best = max(valid, key=lambda r: r.modularity)
        logger.info(
            f"Best by modularity: {best.n_clusters} clusters, "
            f"modularity={best.modularity:.4f}"
        )
        return best

    def _pick_by_silhouette(self, results: List[ClusterResult]) -> ClusterResult:
        """Pick clustering with highest average silhouette score."""
        valid = [r for r in results if r.silhouette_score is not None]
        if not valid:
            logger.warning("No results with silhouette scores, returning first result")
            return results[0]

        best = max(valid, key=lambda r: r.silhouette_score)
        logger.info(
            f"Best by silhouette: {best.n_clusters} clusters, "
            f"silhouette={best.silhouette_score:.4f}"
        )
        return best

    def _pick_by_overall_score(self, results: List[ClusterResult]) -> ClusterResult:
        """
        Pick clustering using combined score of modularity, silhouette, DBI, CHI,
        and stability (bootstrap ARI).
        """
        modularities = np.array([r.modularity or 0.0 for r in results])
        silhouettes = np.array([r.silhouette_score or 0.0 for r in results])
        dbis = np.array([r.davies_bouldin_index or 0.0 for r in results])
        chis = np.array([r.calinski_harabasz_index or 0.0 for r in results])
        stabilities = np.array([r.stability_score or 0.0 for r in results])

        # Normalize each metric
        norm_mod = normalize_scores(modularities)
        norm_sil = normalize_scores(silhouettes)
        norm_dbi = 1.0 - normalize_scores(dbis)  # Lower DBI is better
        norm_chi = normalize_scores(chis)
        norm_stab = normalize_scores(stabilities)

        # Check if stability data is available
        has_stability = any(r.stability_score is not None for r in results)

        if has_stability:
            # 5-metric combined score with stability
            combined = (norm_mod + norm_sil + norm_dbi + norm_chi + norm_stab) / 5.0
        else:
            # Fallback: 4-metric without stability
            combined = (norm_mod + norm_sil + norm_dbi + norm_chi) / 4.0

        # Log all scores for diagnostics
        for i, (r, score) in enumerate(zip(results, combined)):
            stab_str = f", stab={norm_stab[i]:.3f}" if has_stability else ""
            logger.debug(
                f"Cluster config {i+1}: {r.n_clusters}cl ({r.method}) | "
                f"mod={norm_mod[i]:.3f}, sil={norm_sil[i]:.3f}, "
                f"dbi={norm_dbi[i]:.3f}, chi={norm_chi[i]:.3f}{stab_str} | "
                f"combined={score:.3f}"
            )

        best_idx = int(np.argmax(combined))
        best = results[best_idx]
        logger.info(
            f"Best by overall score: {best.n_clusters} clusters ({best.method}), "
            f"combined_score={combined[best_idx]:.4f}"
        )
        return best

    def select_best_with_simon(
        self,
        cluster_results: List[ClusterResult],
        auroc_scores: List[float],
        weights: Optional[dict] = None,
    ) -> ClusterResult:
        """
        SIMON-based selection using ML AUROC + modularity + silhouette + stability.
        """
        weights = weights or self.config.weights

        aurocs = np.array(auroc_scores)
        modularities = np.array([r.modularity or 0.0 for r in cluster_results])
        silhouettes = np.array([r.silhouette_score or 0.0 for r in cluster_results])
        stabilities = np.array([r.stability_score or 0.0 for r in cluster_results])

        # Normalize
        norm_aurocs = normalize_scores(aurocs)
        norm_mods = normalize_scores(modularities)
        norm_sils = normalize_scores(silhouettes)
        norm_stabs = normalize_scores(stabilities)

        best_score = -np.inf
        best_cluster = None

        for i, (r, auroc, mod, sil, stab) in enumerate(
            zip(cluster_results, norm_aurocs, norm_mods, norm_sils, norm_stabs)
        ):
            combined = (
                weights.get("auroc", 0.4) * auroc
                + weights.get("modularity", 0.2) * mod
                + weights.get("silhouette", 0.2) * sil
                + weights.get("stability", 0.2) * stab
            )

            logger.info(
                f"SIMON Cluster {i+1}: {r.n_clusters}cl ({r.method}) | "
                f"MOD={mod:.3f} SIL={sil:.3f} AUROC={auroc:.3f} STAB={stab:.3f} => CS={combined:.3f}"
            )

            if combined > best_score:
                best_score = combined
                best_cluster = r

        logger.info(
            f"SIMON best: {best_cluster.n_clusters} clusters ({best_cluster.method}), "
            f"combined_score={best_score:.4f}"
        )
        return best_cluster
