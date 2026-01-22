"""
Hierarchical Clustering Implementation
Agglomerative (bottom-up) clustering algorithm.
"""

import numpy as np
from scipy.spatial.distance import pdist, squareform


class HierarchicalClustering:
    """
    Agglomerative Hierarchical Clustering.
    Bottom-up approach that iteratively merges nearest clusters.
    """
    
    def __init__(self, n_clusters: int = 3, linkage: str = 'single'):
        """
        Initialize Hierarchical Clustering.
        
        Args:
            n_clusters: Number of clusters to form
            linkage: Linkage method ('single', 'complete', 'average', 'ward')
        """
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.clusters = None
        self.distances = None
    
    @staticmethod
    def euclidean_distance(x1: np.ndarray, x2: np.ndarray) -> float:
        """Calculate Euclidean distance between two points."""
        return np.sqrt(np.sum((x1 - x2) ** 2))
    
    def fit(self, X: np.ndarray) -> None:
        """
        Fit hierarchical clustering model.
        
        Args:
            X: Input data (n_samples, n_features)
        """
        n_samples = X.shape[0]
        
        # Initialize each sample as its own cluster
        clusters = [[i] for i in range(n_samples)]
        
        # Calculate pairwise distances
        distances = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(n_samples):
                distances[i, j] = self.euclidean_distance(X[i], X[j])
        
        # Agglomerative clustering
        while len(clusters) > self.n_clusters:
            # Find two nearest clusters
            min_distance = np.inf
            merge_i, merge_j = 0, 1
            
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    if self.linkage == 'single':
                        # Single linkage: minimum distance between clusters
                        cluster_distance = min(
                            distances[X1_idx, X2_idx]
                            for X1_idx in clusters[i]
                            for X2_idx in clusters[j]
                        )
                    elif self.linkage == 'complete':
                        # Complete linkage: maximum distance between clusters
                        cluster_distance = max(
                            distances[X1_idx, X2_idx]
                            for X1_idx in clusters[i]
                            for X2_idx in clusters[j]
                        )
                    elif self.linkage == 'average':
                        # Average linkage: mean distance between clusters
                        cluster_distance = np.mean([
                            distances[X1_idx, X2_idx]
                            for X1_idx in clusters[i]
                            for X2_idx in clusters[j]
                        ])
                    
                    if cluster_distance < min_distance:
                        min_distance = cluster_distance
                        merge_i, merge_j = i, j
            
            # Merge clusters
            clusters[merge_i].extend(clusters[merge_j])
            clusters.pop(merge_j)
        
        # Assign cluster labels
        self.clusters = np.zeros(n_samples, dtype=int)
        for cluster_idx, cluster in enumerate(clusters):
            for sample_idx in cluster:
                self.clusters[sample_idx] = cluster_idx
    
    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Fit model and return cluster labels.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Cluster labels (n_samples,)
        """
        self.fit(X)
        return self.clusters
