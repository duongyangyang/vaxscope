"""
Shared pytest fixtures for all VaxScope tests.
Auto-discovered by pytest from all test subdirectories.
"""
import sys
from pathlib import Path

# Add src to path for direct testing without install
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest
import numpy as np
import pandas as pd


# ── Core fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_data():
    """Generate synthetic immunogenicity dataset with 3 clusters."""
    np.random.seed(42)
    n_per_cluster = 50
    n_features = 15
    data = []

    for cluster_id in range(3):
        center = np.random.randn(n_features) * 3
        noise = np.random.randn(n_per_cluster, n_features)
        cluster_data = center + noise
        data.append(cluster_data)

    data_arr = np.vstack(data)
    cols = [f"feature_{i}" for i in range(n_features)]
    df = pd.DataFrame(data_arr, columns=cols)
    df["group_var"] = np.repeat(["A", "B", "C"], n_per_cluster)
    df["year"] = np.random.choice([2017, 2018], size=len(df))

    # Introduce some NaN values
    mask = np.random.random(data_arr.shape) < 0.05
    for i, col in enumerate(cols):
        df.loc[mask[:, i], col] = np.nan

    return df


@pytest.fixture
def minimal_data():
    """Minimal valid dataset for quick tests."""
    np.random.seed(0)
    return pd.DataFrame(
        np.random.randn(30, 8),
        columns=[f"f{i}" for i in range(8)]
    )


@pytest.fixture
def default_config():
    """Default VaxScope configuration with fast settings."""
    from vaxscope.config.settings import VaxScopeConfig
    config = VaxScopeConfig()
    config.clustering.method = "louvain"
    config.clustering.target_clusters_range = [2, 4]
    config.clustering.resolution_increments = [0.1, 0.3]
    config.clustering.min_modularities = [0.3, 0.5]
    config.reduction.max_iter = 300
    config.reduction.perplexity = 10.0
    config.selection.packages = ["random_forest"]
    config.selection.training_timeout = 30
    config.verbose = False
    return config


# ── ISE fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_data_with_outcome():
    """Synthetic data with clear cluster structure + binary outcome."""
    np.random.seed(42)
    n_per_cluster = 50
    n_features = 10
    data = []

    for cluster_id in range(3):
        center = np.random.randn(n_features) * (cluster_id + 1) * 2
        noise = np.random.randn(n_per_cluster, n_features) * 0.5
        cluster_data = center + noise
        data.append(cluster_data)

    data_arr = np.vstack(data)
    cols = [f"feature_{i}" for i in range(n_features)]
    df = pd.DataFrame(data_arr, columns=cols)

    # Binary outcome correlated with cluster structure
    protection = np.zeros(n_per_cluster * 3, dtype=int)
    protection[:n_per_cluster] = np.random.binomial(1, 0.2, n_per_cluster)
    protection[n_per_cluster:2*n_per_cluster] = np.random.binomial(1, 0.6, n_per_cluster)
    protection[2*n_per_cluster:] = np.random.binomial(1, 0.9, n_per_cluster)
    df["protected"] = protection

    # Treatment column
    df["treatment"] = np.tile(["vaccine", "placebo"], len(df) // 2)

    return df


@pytest.fixture
def cluster_labels_for_ise():
    """Pre-made cluster labels matching synthetic_data_with_outcome."""
    return np.repeat([0, 1, 2], 50)
