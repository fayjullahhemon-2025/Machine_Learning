"""
K-Nearest Neighbors Implementation
Simple non-parametric classifier based on nearest neighbors.
"""

import numpy as np
from collections import Counter


class KNearestNeighbors:
    """
    K-Nearest Neighbors classifier.
    Classifies based on the majority vote of k nearest neighbors.
    """
    
    def __init__(self, k: int = 3):
        """
        Initialize KNN classifier.
        
        Args:
            k: Number of nearest neighbors to consider
        """
        self.k = k
        self.X_train = None
        self.y_train = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Store training data (lazy learner).
        
        Args:
            X: Training features (n_samples, n_features)
            y: Training labels (n_samples,)
        """
        self.X_train = X
        self.y_train = y
    
    @staticmethod
    def euclidean_distance(x1: np.ndarray, x2: np.ndarray) -> float:
        """Calculate Euclidean distance between two points."""
        return np.sqrt(np.sum((x1 - x2) ** 2))
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict classes for new data.
        
        Args:
            X: Features to predict (n_samples, n_features)
            
        Returns:
            Predicted classes (n_samples,)
        """
        predictions = []
        
        for x in X:
            # Calculate distances to all training points
            distances = [
                self.euclidean_distance(x, x_train)
                for x_train in self.X_train
            ]
            
            # Get k nearest neighbors
            k_indices = np.argsort(distances)[:self.k]
            k_labels = self.y_train[k_indices]
            
            # Majority vote
            most_common = Counter(k_labels).most_common(1)[0][0]
            predictions.append(most_common)
        
        return np.array(predictions)
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate accuracy score.
        
        Args:
            X: Features
            y: True labels
            
        Returns:
            Accuracy score
        """
        y_pred = self.predict(X)
        return np.mean(y_pred == y)
