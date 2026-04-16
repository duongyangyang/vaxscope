"""
VaxScope Clustering Stage
"""

import logging
import numpy as np
import pandas as pd
from typing import Optional, List, Tuple, Dict

from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import resample

from vaxscope.config.settings import ClusteringConfig
from vaxscope.core.models import ClusterResult
from vaxscope.core.utils import timer

logger = logging.getLogger(__name__)

OUTLIER_LABEL = -1


# ── Leiden helper (version-agnostic) ─────────────────────────────────────────

def _leiden_partition(graph, leidenalg_mod, resolution=None, random_state=1337):
    """
    Call leidenalg.find_partition choosing the right partition class.
    Priority: RBConfigurationVertexPartition → CPMVertexPartition → ModularityVertexPartition
    """
    if resolution is not None:
        for ptype_name in ("RBConfigurationVertexPartition", "CPMVertexPartition"):
            ptype = getattr(leidenalg_mod, ptype_name, None)
            if ptype is None:
                continue
            try:
                return leidenalg_mod.find_partition(
                    graph, ptype,
                    resolution_parameter=float(resolution),
                    seed=random_state,
                )
            except Exception:
                continue
    return leidenalg_mod.find_partition(
        graph,
        leidenalg_mod.ModularityVertexPartition,
        seed=random_state,
    )


# ── Main ClusterEngine ────────────────────────────────────────────────────────

class ClusterEngine:
    """
    Manages clustering operations for the VaxScope pipeline.

    When method="auto", runs all configured algorithms and returns the full
    list for ClusterEvaluator to rank and select the best.
    """

    def __init__(self, config: ClusteringConfig, random_state: int = 1337):
        self.config = config
        self.random_state = random_state
        self._k_min, self._k_max = config.target_clusters_range[0], config.target_clusters_range[1]

    @timer
    def cluster(
        self,
        data: np.ndarray,
        **kwargs,
    ) -> List[ClusterResult]:
        """
        Run clustering on feature-space data (NOT t-SNE embeddings).

        Args:
            data: numpy array of shape (n_samples, n_features) in feature space.

        Returns a list of ClusterResult objects for evaluation.
        """
        method = self.config.method

        if method == "auto":
            return self._run_all_methods(data)
        elif method == "louvain":
            return self._run_louvain_sweep(data)
        elif method in ("hierarchical",):
            return [self._run_hierarchical(data)]
        elif method in ("density",):
            return [self._run_dbscan(data)]
        elif method in ("gmm", "mclust"):
            return [self._run_gmm(data)]
        else:
            logger.warning(f"Unknown method '{method}', defaulting to auto")
            return self._run_all_methods(data)

    # ─── Auto mode: run all methods ─────────────────────────────────────────

    def _run_all_methods(self, embeddings: np.ndarray) -> List[ClusterResult]:
        """
        Run all configured clustering methods and collect all results.
        Each method may produce multiple parameter-variant results.
        """
        all_results: List[ClusterResult] = []
        methods = self.config.auto_methods

        for method_name in methods:
            try:
                logger.info(f"── Running {method_name} clustering ──")
                if method_name == "louvain":
                    results = self._run_louvain_sweep(embeddings)
                elif method_name == "hierarchical":
                    results = self._run_hierarchical_sweep(embeddings)
                elif method_name in ("gmm", "mclust"):
                    results = self._run_gmm_sweep(embeddings)
                elif method_name == "density":
                    results = [self._run_dbscan(embeddings)]
                else:
                    continue
                all_results.extend(results)
                logger.info(f"  → {method_name}: {len(results)} configs generated")
            except Exception as e:
                logger.warning(f"  → {method_name} failed: {e}")

        if not all_results:
            logger.warning("All methods failed — using fallback")
            fallback = self._run_louvain_sklearn_fallback(embeddings)
            if fallback:
                all_results.append(fallback)

        logger.info(f"Total clustering candidates: {len(all_results)}")
        return all_results

    # ─── Hierarchical sweep (auto k) ─────────────────────────────────────────

    def _run_hierarchical_sweep(self, embeddings: np.ndarray) -> List[ClusterResult]:
        """Try k in target range; select by silhouette if auto_n_clusters=True."""
        results = []
        k_range = range(self._k_min, self._k_max + 1)

        _, non_noise_idx, noise_idx = self._detect_outliers_dbscan(embeddings)
        data_for_clust = (
            embeddings[non_noise_idx] if self.config.exclude_outliers else embeddings
        )
        indices_for_clust = (
            non_noise_idx if self.config.exclude_outliers else np.arange(len(embeddings))
        )

        if len(data_for_clust) < self._k_min + 1:
            return [self._run_hierarchical(embeddings)]

        for k in k_range:
            try:
                agg = AgglomerativeClustering(n_clusters=k, linkage=self.config.linkage)
                cluster_labels_clust = agg.fit_predict(data_for_clust)

                labels = np.full(len(embeddings), OUTLIER_LABEL, dtype=int)
                labels[indices_for_clust] = cluster_labels_clust

                result = self._build_cluster_result(
                    labels=labels,
                    embeddings=embeddings,
                    method="hierarchical",
                    noise_indices=noise_idx,
                )
                result.auto_selected_k = k
                result.metadata["k_tested"] = k
                results.append(result)

                sil_str = f"{result.silhouette_score:.3f}" if result.silhouette_score else "N/A"
                logger.debug(f"  Hierarchical k={k}: silhouette={sil_str}")
            except Exception as e:
                logger.debug(f"  Hierarchical k={k} failed: {e}")

        return results if results else [self._run_hierarchical(embeddings)]

    # ─── GMM sweep (auto k via BIC) ──────────────────────────────────────────

    def _run_gmm_sweep(self, embeddings: np.ndarray) -> List[ClusterResult]:
        """
        Fit GMM for k in target range, select by BIC (lower = better).
        Returns all variants; evaluator picks best by composite score.
        """
        results = []
        k_range = range(self._k_min, self._k_max + 1)

        _, non_noise_idx, noise_idx = self._detect_outliers_dbscan(embeddings)
        data_for_clust = (
            embeddings[non_noise_idx] if self.config.exclude_outliers else embeddings
        )
        indices_for_clust = (
            non_noise_idx if self.config.exclude_outliers else np.arange(len(embeddings))
        )

        bic_scores = {}
        for k in k_range:
            try:
                gmm = GaussianMixture(
                    n_components=k,
                    covariance_type="full",
                    random_state=self.random_state,
                    max_iter=200,
                )
                gmm.fit(data_for_clust)
                bic_scores[k] = gmm.bic(data_for_clust)
                logger.debug(f"  GMM k={k}: BIC={bic_scores[k]:.1f}")
            except Exception as e:
                logger.debug(f"  GMM k={k} BIC failed: {e}")

        # Build results for all k; mark BIC-optimal
        best_k_bic = min(bic_scores, key=bic_scores.get) if bic_scores else self.config.n_clusters

        for k in k_range:
            try:
                gmm = GaussianMixture(
                    n_components=k,
                    covariance_type="full",
                    random_state=self.random_state,
                    max_iter=200,
                )
                cluster_labels_clust = gmm.fit_predict(data_for_clust)

                labels = np.full(len(embeddings), OUTLIER_LABEL, dtype=int)
                labels[indices_for_clust] = cluster_labels_clust

                result = self._build_cluster_result(
                    labels=labels,
                    embeddings=embeddings,
                    method="gmm",
                    noise_indices=noise_idx,
                )
                result.auto_selected_k = k
                result.metadata["k_tested"] = k
                result.metadata["bic"] = bic_scores.get(k)
                result.metadata["bic_optimal"] = (k == best_k_bic)
                results.append(result)
            except Exception as e:
                logger.debug(f"  GMM k={k} fit failed: {e}")

        return results if results else [self._run_gmm(embeddings)]

    # ─── Louvain / Leiden ────────────────────────────────────────────────────

    def _run_louvain_sweep(self, embeddings: np.ndarray) -> List[ClusterResult]:
        """Run Louvain/Leiden across resolution × modularity combos."""
        results = []
        for res_increment in self.config.resolution_increments:
            for min_mod in self.config.min_modularities:
                result = self._run_single_louvain(
                    embeddings,
                    resolution_increment=res_increment,
                    min_modularity=min_mod,
                )
                if result is None:
                    continue
                n_clust = result.n_clusters
                if not (self._k_min <= n_clust <= self._k_max):
                    logger.debug(f"Skipping: {n_clust} clusters outside [{self._k_min}, {self._k_max}]")
                    continue
                result.metadata["resolution_increment"] = res_increment
                result.metadata["min_modularity"] = min_mod
                results.append(result)

                mod_str = f"{result.modularity:.3f}" if result.modularity is not None else "N/A"
                sil_str = f"{result.silhouette_score:.3f}" if result.silhouette_score is not None else "N/A"
                logger.info(
                    f"Louvain [res={res_increment}, mod={min_mod}]: "
                    f"{n_clust} clusters, modularity={mod_str}, silhouette={sil_str}"
                )

        if not results:
            logger.warning("No Louvain configs in target range — AgglomerativeClustering fallback")
            fallback = self._run_louvain_sklearn_fallback(embeddings)
            if fallback:
                results.append(fallback)
        return results

    def _run_single_louvain(
        self,
        embeddings: np.ndarray,
        resolution_increment: float = 0.1,
        min_modularity: float = 0.5,
    ) -> Optional[ClusterResult]:
        try:
            import igraph as ig
            import leidenalg
            return self._leiden_cluster(embeddings, ig, leidenalg, resolution_increment, min_modularity)
        except ImportError:
            pass
        try:
            import community as community_louvain
            import networkx as nx
            return self._community_cluster(embeddings, community_louvain, nx, resolution_increment, min_modularity)
        except ImportError:
            pass
        return self._run_louvain_sklearn_fallback(embeddings)

    def _leiden_cluster(self, embeddings, ig, leidenalg, resolution_increment, min_modularity):
        knn_k = max(1, min(self.config.knn_clusters, len(embeddings) // 2))
        knn = NearestNeighbors(n_neighbors=knn_k, algorithm="auto")
        knn.fit(embeddings)
        distances, indices = knn.kneighbors(embeddings)

        n_samples = len(embeddings)
        edges, weights = [], []
        for i in range(n_samples):
            for j, d in zip(indices[i], distances[i]):
                if i != int(j):
                    edges.append((i, int(j)))
                    weights.append(1.0 / (1.0 + float(d)))

        g = ig.Graph(n=n_samples, edges=edges)
        g.es["weight"] = weights
        g = g.simplify(combine_edges="max")

        optimal_res = self._find_optimal_resolution(g, leidenalg, resolution_increment, min_modularity)

        best_labels = None
        best_mod = -1.0
        for _ in range(10):
            try:
                partition = _leiden_partition(g, leidenalg, optimal_res, self.random_state)
                try:
                    mod = float(partition.quality())
                except Exception:
                    mod = 0.0
                if mod > best_mod:
                    best_mod = mod
                    best_labels = list(partition.membership)
            except Exception:
                pass

        if best_labels is None:
            return None

        labels = np.array(best_labels, dtype=int)
        return self._build_cluster_result(
            labels=labels,
            embeddings=embeddings,
            modularity=best_mod,
            method="louvain",
            resolution=optimal_res,
            min_modularity=min_modularity,
        )

    def _community_cluster(self, embeddings, community_louvain, nx, resolution_increment, min_modularity):
        knn_k = max(1, min(self.config.knn_clusters, len(embeddings) // 2))
        knn = NearestNeighbors(n_neighbors=knn_k, algorithm="auto")
        knn.fit(embeddings)
        distances, indices = knn.kneighbors(embeddings)

        G = nx.Graph()
        G.add_nodes_from(range(len(embeddings)))
        for i in range(len(embeddings)):
            for j, d in zip(indices[i], distances[i]):
                if i != int(j):
                    w = 1.0 / (1.0 + float(d))
                    if G.has_edge(i, int(j)):
                        G[i][int(j)]["weight"] = max(G[i][int(j)]["weight"], w)
                    else:
                        G.add_edge(i, int(j), weight=w)

        resolution = resolution_increment if resolution_increment > 0 else 1.0
        partition = community_louvain.best_partition(G, resolution=resolution, random_state=self.random_state)
        labels = np.array([partition[i] for i in range(len(embeddings))], dtype=int)
        modularity = community_louvain.modularity(partition, G)

        return self._build_cluster_result(
            labels=labels,
            embeddings=embeddings,
            modularity=modularity,
            method="louvain",
            resolution=resolution,
            min_modularity=min_modularity,
        )

    def _run_louvain_sklearn_fallback(self, embeddings: np.ndarray) -> Optional[ClusterResult]:
        n_clusters = max(2, sum(self.config.target_clusters_range) // 2)
        logger.info(f"Using AgglomerativeClustering fallback (n_clusters={n_clusters})")
        agg = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
        labels = agg.fit_predict(embeddings)
        return self._build_cluster_result(labels=labels, embeddings=embeddings, method="louvain_fallback")

    def _find_optimal_resolution(self, graph, leidenalg, resolution_increment, min_modularity):
        min_c, max_c = self._k_min, self._k_max
        results = []
        res = 0.1
        while res <= 10.0:
            try:
                partition = _leiden_partition(graph, leidenalg, res, self.random_state)
                n_clusters = len(set(partition.membership))
                try:
                    mod = float(partition.quality())
                except Exception:
                    mod = 0.0
                if min_c <= n_clusters <= max_c and mod >= min_modularity:
                    results.append({"resolution": res, "n_clusters": n_clusters, "modularity": mod})
            except Exception:
                pass
            res = round(res + resolution_increment, 4)

        if not results:
            return None
        df = pd.DataFrame(results)
        most_frequent = df["n_clusters"].mode()[0]
        freq_df = df[df["n_clusters"] == most_frequent]
        return float(freq_df["resolution"].median())

    # ─── Hierarchical ────────────────────────────────────────────────────────

    def _run_hierarchical(self, embeddings: np.ndarray) -> ClusterResult:
        _, non_noise_idx, noise_idx = self._detect_outliers_dbscan(embeddings)
        data_for_clust = embeddings[non_noise_idx] if self.config.exclude_outliers else embeddings
        indices_for_clust = non_noise_idx if self.config.exclude_outliers else np.arange(len(embeddings))

        k = self.config.n_clusters
        agg = AgglomerativeClustering(n_clusters=k, linkage=self.config.linkage)
        cluster_labels_clust = agg.fit_predict(data_for_clust)

        labels = np.full(len(embeddings), OUTLIER_LABEL, dtype=int)
        labels[indices_for_clust] = cluster_labels_clust

        return self._build_cluster_result(
            labels=labels, embeddings=embeddings, method="hierarchical", noise_indices=noise_idx
        )

    # ─── Density (DBSCAN) ────────────────────────────────────────────────────

    def _run_dbscan(self, embeddings: np.ndarray) -> ClusterResult:
        minPts = max(2, int(self.config.min_pts_adjustment * embeddings.shape[1] * 2))
        nbrs = NearestNeighbors(n_neighbors=minPts - 1).fit(embeddings)
        distances, _ = nbrs.kneighbors(embeddings)
        eps = float(np.quantile(distances[:, -1], self.config.eps_quantile))

        labels = DBSCAN(eps=eps, min_samples=minPts).fit_predict(embeddings)
        # OUTLIER_LABEL is -1, which is DBSCAN's native noise label — no conversion needed

        result = self._build_cluster_result(labels=labels, embeddings=embeddings, method="density")
        result.metadata["eps"] = eps
        result.metadata["minPts"] = minPts
        return result

    # ─── GMM ─────────────────────────────────────────────────────────────────

    def _run_gmm(self, embeddings: np.ndarray) -> ClusterResult:
        _, non_noise_idx, noise_idx = self._detect_outliers_dbscan(embeddings)
        data_for_clust = embeddings[non_noise_idx] if self.config.exclude_outliers else embeddings
        indices_for_clust = non_noise_idx if self.config.exclude_outliers else np.arange(len(embeddings))

        gmm = GaussianMixture(
            n_components=self.config.n_clusters,
            covariance_type="full",
            random_state=self.random_state,
            max_iter=200,
        )
        cluster_labels_clust = gmm.fit_predict(data_for_clust)

        labels = np.full(len(embeddings), OUTLIER_LABEL, dtype=int)
        labels[indices_for_clust] = cluster_labels_clust

        return self._build_cluster_result(
            labels=labels, embeddings=embeddings, method="gmm", noise_indices=noise_idx
        )

    # ─── Shared Utilities ────────────────────────────────────────────────────

    def _compute_stability(
        self,
        data: np.ndarray,
        labels: np.ndarray,
        method: str,
        n_bootstrap: int = 20,
    ) -> float:
        """
        Compute cluster stability via bootstrap resampling.

        Resamples the data N times, re-clusters with the same algorithm and k,
        and measures Adjusted Rand Index (ARI) between original and bootstrap labels.
        Returns mean ARI (0-1 scale; higher = more stable).
        """
        non_outlier_mask = labels != OUTLIER_LABEL
        clean_data = data[non_outlier_mask]
        clean_labels = labels[non_outlier_mask]
        n_clusters = len(np.unique(clean_labels))

        if n_clusters < 2 or len(clean_data) < n_clusters + 2:
            return 0.0

        ari_scores = []
        for i in range(n_bootstrap):
            try:
                # Resample with replacement
                indices = np.random.RandomState(self.random_state + i).choice(
                    len(clean_data), size=len(clean_data), replace=True
                )
                boot_data = clean_data[indices]
                boot_true_labels = clean_labels[indices]

                # Re-cluster with same method and k
                if method in ("hierarchical", "louvain_fallback"):
                    clust = AgglomerativeClustering(n_clusters=n_clusters, linkage=self.config.linkage)
                    boot_labels = clust.fit_predict(boot_data)
                elif method in ("gmm", "mclust"):
                    gmm = GaussianMixture(
                        n_components=n_clusters,
                        covariance_type="full",
                        random_state=self.random_state,
                        max_iter=200,
                    )
                    boot_labels = gmm.fit_predict(boot_data)
                elif method == "density":
                    minPts = max(2, int(self.config.min_pts_adjustment * boot_data.shape[1] * 2))
                    nbrs = NearestNeighbors(n_neighbors=minPts - 1).fit(boot_data)
                    distances, _ = nbrs.kneighbors(boot_data)
                    eps = float(np.quantile(distances[:, -1], self.config.eps_quantile))
                    boot_labels = DBSCAN(eps=eps, min_samples=minPts).fit_predict(boot_data)
                else:
                    # Louvain/Leiden — use hierarchical as proxy for speed
                    clust = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
                    boot_labels = clust.fit_predict(boot_data)

                # Only compute ARI if we got more than 1 cluster
                if len(np.unique(boot_labels[boot_labels != OUTLIER_LABEL])) > 1:
                    ari = adjusted_rand_score(boot_true_labels, boot_labels)
                    ari_scores.append(ari)
            except Exception:
                continue

        return float(np.mean(ari_scores)) if ari_scores else 0.0

    def _detect_outliers_dbscan(self, embeddings):
        minPts = max(2, int(self.config.min_pts_adjustment * embeddings.shape[1] * 2))
        nbrs = NearestNeighbors(n_neighbors=minPts - 1).fit(embeddings)
        distances, _ = nbrs.kneighbors(embeddings)
        eps = float(np.quantile(distances[:, -1], self.config.eps_quantile))
        labels = DBSCAN(eps=eps, min_samples=minPts).fit_predict(embeddings)
        non_noise_idx = np.where(labels != -1)[0]
        noise_idx = np.where(labels == -1)[0]
        return labels, non_noise_idx, noise_idx

    def _build_cluster_result(
        self,
        labels: np.ndarray,
        embeddings: np.ndarray,
        method: str,
        modularity: Optional[float] = None,
        resolution: Optional[float] = None,
        min_modularity: Optional[float] = None,
        noise_indices: Optional[np.ndarray] = None,
    ) -> ClusterResult:
        unique_labels = np.unique(labels)
        cluster_labels = [l for l in unique_labels if l != OUTLIER_LABEL]
        n_clusters = len(cluster_labels)

        silhouette = dbi = chi = None
        non_outlier_mask = labels != OUTLIER_LABEL
        if non_outlier_mask.sum() > 1 and n_clusters > 1:
            try:
                sil_lbl = labels[non_outlier_mask]
                sil_emb = embeddings[non_outlier_mask]
                if len(np.unique(sil_lbl)) > 1:
                    silhouette = float(silhouette_score(sil_emb, sil_lbl))
                    dbi = float(davies_bouldin_score(sil_emb, sil_lbl))
                    chi = float(calinski_harabasz_score(sil_emb, sil_lbl))
            except Exception as e:
                logger.debug(f"Quality metrics error: {e}")

        centroid_data = []
        for lbl in unique_labels:
            mask = labels == lbl
            if mask.sum() > 0:
                c = embeddings[mask].mean(axis=0)
                centroid_data.append({
                    "cluster": lbl,
                    "dim1": c[0],
                    "dim2": c[1] if len(c) > 1 else 0.0,
                    "n_samples": int(mask.sum()),
                })
        centroids_df = pd.DataFrame(centroid_data)
        if not centroids_df.empty:
            centroids_df["label"] = (
                centroids_df["cluster"].astype(str) + " - " + centroids_df["n_samples"].astype(str)
            )

        cluster_sizes = {int(l): int((labels == l).sum()) for l in unique_labels}

        # Compute bootstrap stability if configured
        stability = None
        n_bootstrap = self.config.stability_n_bootstrap
        if n_bootstrap > 0 and n_clusters > 1:
            try:
                stability = self._compute_stability(embeddings, labels, method, n_bootstrap)
                logger.debug(f"  {method} stability (ARI): {stability:.3f}")
            except Exception as e:
                logger.debug(f"  Stability computation failed: {e}")

        return ClusterResult(
            labels=labels,
            n_clusters=n_clusters,
            method=method,
            modularity=modularity,
            silhouette_score=silhouette,
            davies_bouldin_index=dbi,
            calinski_harabasz_index=chi,
            resolution=resolution,
            min_modularity=min_modularity,
            centroids=centroids_df,
            cluster_sizes=cluster_sizes,
            stability_score=stability,
            clustering_space="feature",
            metadata={},
        )
