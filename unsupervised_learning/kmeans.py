"""
K-Means Clustering Implementation
Unsupervised clustering algorithm for grouping similar data points.
"""

import numpy as np


class KMeans:
    """
    K-Means clustering algorithm.
    Partitions data into k clusters by minimizing within-cluster variance.
    """
    
    def __init__(self, k: int = 3, max_iterations: int = 100, random_state: int = None):
        """
        Initialize K-Means clustering.
        
        Args:
            k: Number of clusters
            max_iterations: Maximum iterations for training
            random_state: Seed for reproducibility
        """
        self.k = k
        self.max_iterations = max_iterations
        self.random_state = random_state
        self.centroids = None
        self.clusters = None
    
    def fit(self, X: np.ndarray) -> None:
        """
        Fit K-Means model.
        
        Args:
            X: Input data (n_samples, n_features)
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        n_samples, n_features = X.shape
        
        # Randomly initialize centroids
        random_indices = np.random.choice(n_samples, self.k, replace=False)
        self.centroids = X[random_indices].copy()
        
        # K-Means iterations
        for _ in range(self.max_iterations):
            # Assign samples to nearest centroid
            distances = np.zeros((n_samples, self.k))
            for k_idx, centroid in enumerate(self.centroids):
                distances[:, k_idx] = np.sqrt(np.sum((X - centroid) ** 2, axis=1))
            
            self.clusters = np.argmin(distances, axis=1)
            
            # Update centroids
            new_centroids = np.zeros((self.k, n_features))
            for k_idx in range(self.k):
                cluster_points = X[self.clusters == k_idx]
                if len(cluster_points) > 0:
                    new_centroids[k_idx] = cluster_points.mean(axis=0)
                else:
                    new_centroids[k_idx] = self.centroids[k_idx]
            
            # Check for convergence
            if np.allclose(self.centroids, new_centroids):
                break
            
            self.centroids = new_centroids
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for new data.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Cluster labels (n_samples,)
        """
        distances = np.zeros((X.shape[0], self.k))
        for k_idx, centroid in enumerate(self.centroids):
            distances[:, k_idx] = np.sqrt(np.sum((X - centroid) ** 2, axis=1))
        
        return np.argmin(distances, axis=1)
    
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
    
    def inertia(self, X: np.ndarray) -> float:
        """
        Calculate sum of squared distances to nearest centroid.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Inertia value
        """
        distances = np.zeros(X.shape[0])
        for idx, point in enumerate(X):
            distances[idx] = min([np.sqrt(np.sum((point - centroid) ** 2)) 
                                 for centroid in self.centroids])
        return np.sum(distances ** 2)
