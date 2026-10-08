import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin
from collections import defaultdict

def hierarchical_kmeans(data, ki, random_state=42):
    """
    Simplified hierarchical k-means clustering.
    Args:
        data (np.ndarray): Input data.
        ki (list of int): Number of clusters at each level.
    Returns:
        centroids_list: List of centroids at each level.
    """
    centroids_list = []
    current_data = data
    for k in ki:
        kmeans = KMeans(n_clusters=k, random_state=random_state)
        kmeans.fit(current_data)
        centroids = kmeans.cluster_centers_
        centroids_list.append(centroids)
        
        # Assign points to closest cluster and split for next level
        labels = kmeans.predict(current_data)
        new_data = []
        for i in range(k):
            cluster_points = current_data[labels == i]
            if len(cluster_points) > 0:
                new_data.append(cluster_points[np.random.randint(0, len(cluster_points))])
        current_data = np.array(new_data)
    return centroids_list

def assign_clusters(data, centroids):
    """
    Assign each point in data to the nearest centroid.
    """
    return pairwise_distances_argmin(data, centroids)

def resample(LT, rho, eta):
    """
    Diversity-aware sampling from cluster assignments.
    Args:
        LT (np.ndarray): Cluster assignments for each point.
        rho (float): Reduction ratio.
        eta (float): Diversity parameter [0, 1].
    Returns:
        selected_indices: List of selected sample indices.
    """
    n = len(LT)
    n_target = int(rho * n)
    clusters = defaultdict(list)
    for idx, label in enumerate(LT):
        clusters[label].append(idx)
    
    selected_indices = []
    n_clusters = len(clusters)
    n_per_cluster = max(1, n_target // n_clusters)

    for cluster_id, indices in clusters.items():
        if len(indices) <= n_per_cluster:
            selected = indices
        else:
            # Add diversity-aware randomness
            np.random.shuffle(indices)
            take = int(eta * n_per_cluster + (1 - eta) * len(indices))
            selected = np.random.choice(indices, size=min(n_per_cluster, take), replace=False)
        selected_indices.extend(selected)

    # If under target, fill the rest randomly
    if len(selected_indices) < n_target:
        remaining = list(set(range(n)) - set(selected_indices))
        needed = n_target - len(selected_indices)
        selected_indices.extend(np.random.choice(remaining, size=needed, replace=False))
    
    return selected_indices

def modified_hkmeans_resample(
    D: pd.DataFrame,
    nc: int,
    L: int,
    ki: list,
    eta: float,
    rho: float,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Modified Hierarchical KMeans with Resampling.
    Args:
        D: Full dataset as a pandas DataFrame
        nc: Subsample size for clustering
        L: Number of hierarchical levels
        ki: List of cluster counts per level
        eta: Sampling diversity [0, 1]
        rho: Reduction ratio [0, 1]
    Returns:
        Reduced dataset as a pandas DataFrame
    """
    assert L == len(ki), "Length of ki must match number of levels L"
    assert 0 < eta <= 1, "eta must be in (0, 1]"
    assert 0 < rho <= 1, "rho must be in (0, 1]"
    n = D.shape[0]

    np.random.seed(random_state)
    Inc = np.random.choice(n, nc, replace=False)
    Dsmall = D.iloc[Inc].values

    centroids_list = hierarchical_kmeans(Dsmall, ki, random_state=random_state)
    final_centroids = centroids_list[-1]

    LT = assign_clusters(D.values, final_centroids)
    selected_indices = resample(LT, rho, eta)
    D_reduced = D.iloc[selected_indices].reset_index(drop=True)

    return D_reduced, selected_indices