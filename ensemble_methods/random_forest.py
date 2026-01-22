"""
Random Forest Implementation
Ensemble method combining multiple decision trees.
"""

import numpy as np
from collections import Counter
import sys
sys.path.insert(0, r'e:\machine learning\supervised_learning')
from decision_tree import DecisionTree, Node


class RandomForest:
    """
    Random Forest classifier.
    Ensemble of decision trees trained on random subsets of features and data.
    """
    
    def __init__(self, n_trees: int = 10, max_depth: int = 10, 
                 min_samples_split: int = 2, random_state: int = None):
        """
        Initialize Random Forest classifier.
        
        Args:
            n_trees: Number of trees in forest
            max_depth: Maximum depth of each tree
            min_samples_split: Minimum samples required to split
            random_state: Seed for reproducibility
        """
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.trees = []
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit Random Forest model.
        
        Args:
            X: Training features (n_samples, n_features)
            y: Training labels (n_samples,)
        """
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        n_samples, n_features = X.shape
        
        # Create multiple decision trees
        for _ in range(self.n_trees):
            # Random sampling with replacement (bootstrap)
            indices = np.random.choice(n_samples, n_samples, replace=True)
            X_sample = X[indices]
            y_sample = y[indices]
            
            # Create and train decision tree
            tree = DecisionTree(max_depth=self.max_depth, 
                              min_samples_split=self.min_samples_split)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using ensemble.
        
        Args:
            X: Features to predict (n_samples, n_features)
            
        Returns:
            Predicted classes (n_samples,)
        """
        predictions = []
        
        # Get predictions from all trees
        tree_predictions = np.array([tree.predict(X) for tree in self.trees])
        
        # Majority voting
        for i in range(X.shape[0]):
            votes = tree_predictions[:, i]
            most_common = Counter(votes).most_common(1)[0][0]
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
