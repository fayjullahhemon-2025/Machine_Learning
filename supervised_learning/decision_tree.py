"""
Decision Tree Implementation
Classification tree built recursively by minimizing information entropy.
"""

import numpy as np
from collections import Counter


class Node:
    """Represents a node in the decision tree."""
    
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        """
        Initialize a tree node.
        
        Args:
            feature: Index of feature to split on
            threshold: Value to split feature on
            left: Left child node
            right: Right child node
            value: Class label if leaf node
        """
        self.feature = feature        # Index of feature to split
        self.threshold = threshold    # Threshold value for split
        self.left = left              # Left subtree
        self.right = right            # Right subtree
        self.value = value            # Class label (if leaf)


class DecisionTree:
    """
    Decision Tree classifier.
    Builds tree recursively by finding best splits using information gain.
    """
    
    def __init__(self, max_depth: int = 10, min_samples_split: int = 2):
        """
        Initialize Decision Tree classifier.
        
        Args:
            max_depth: Maximum depth of tree
            min_samples_split: Minimum samples required to split a node
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None
    
    @staticmethod
    def entropy(y: np.ndarray) -> float:
        """Calculate Shannon entropy."""
        counter = Counter(y)
        entropy = 0
        for count in counter.values():
            probability = count / len(y)
            entropy -= probability * np.log2(probability + 1e-10)
        return entropy
    
    @staticmethod
    def information_gain(parent: np.ndarray, left_child: np.ndarray, 
                        right_child: np.ndarray) -> float:
        """Calculate information gain from a split."""
        n = len(parent)
        n_left, n_right = len(left_child), len(right_child)
        
        if n_left == 0 or n_right == 0:
            return 0
        
        parent_entropy = DecisionTree.entropy(parent)
        left_entropy = DecisionTree.entropy(left_child)
        right_entropy = DecisionTree.entropy(right_child)
        
        weighted_child_entropy = (n_left / n) * left_entropy + (n_right / n) * right_entropy
        return parent_entropy - weighted_child_entropy
    
    def best_split(self, X: np.ndarray, y: np.ndarray) -> tuple:
        """Find the best split for a node."""
        best_gain = -1
        best_feature = None
        best_threshold = None
        
        for feature_idx in range(X.shape[1]):
            feature_values = X[:, feature_idx]
            thresholds = np.unique(feature_values)
            
            for threshold in thresholds:
                left_mask = feature_values <= threshold
                right_mask = ~left_mask
                
                if np.sum(left_mask) < self.min_samples_split or np.sum(right_mask) < self.min_samples_split:
                    continue
                
                gain = self.information_gain(y, y[left_mask], y[right_mask])
                
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold
        
        return best_feature, best_threshold
    
    def build_tree(self, X: np.ndarray, y: np.ndarray, depth: int = 0) -> Node:
        """Recursively build the decision tree."""
        n_samples = len(y)
        n_classes = len(np.unique(y))
        
        # Stopping criteria
        if (depth >= self.max_depth or 
            n_samples < self.min_samples_split or 
            n_classes == 1):
            leaf_value = Counter(y).most_common(1)[0][0]
            return Node(value=leaf_value)
        
        # Find best split
        best_feature, best_threshold = self.best_split(X, y)
        
        if best_feature is None:
            leaf_value = Counter(y).most_common(1)[0][0]
            return Node(value=leaf_value)
        
        # Recursively build left and right subtrees
        left_mask = X[:, best_feature] <= best_threshold
        right_mask = ~left_mask
        
        left_subtree = self.build_tree(X[left_mask], y[left_mask], depth + 1)
        right_subtree = self.build_tree(X[right_mask], y[right_mask], depth + 1)
        
        return Node(feature=best_feature, threshold=best_threshold, 
                   left=left_subtree, right=right_subtree)
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit the decision tree model.
        
        Args:
            X: Training features (n_samples, n_features)
            y: Training labels (n_samples,)
        """
        self.tree = self.build_tree(X, y)
    
    def predict_sample(self, x: np.ndarray, node: Node) -> int:
        """Recursively predict for a single sample."""
        if node.value is not None:
            return node.value
        
        if x[node.feature] <= node.threshold:
            return self.predict_sample(x, node.left)
        else:
            return self.predict_sample(x, node.right)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Features to predict (n_samples, n_features)
            
        Returns:
            Predicted classes (n_samples,)
        """
        return np.array([self.predict_sample(x, self.tree) for x in X])
    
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
