"""
Gradient Boosting Implementation
Sequential ensemble method for regression and classification.
"""

import numpy as np
from collections import Counter


class DecisionStump:
    """Simple decision stump (shallow decision tree with depth 1)."""
    
    def __init__(self):
        """Initialize decision stump."""
        self.feature = None
        self.threshold = None
        self.left_value = None
        self.right_value = None
    
    def fit(self, X: np.ndarray, residuals: np.ndarray) -> None:
        """
        Fit decision stump to residuals.
        
        Args:
            X: Features
            residuals: Residuals from previous model
        """
        best_loss = np.inf
        
        for feature_idx in range(X.shape[1]):
            feature_values = X[:, feature_idx]
            thresholds = np.unique(feature_values)
            
            for threshold in thresholds:
                left_mask = feature_values <= threshold
                right_mask = ~left_mask
                
                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue
                
                # Calculate MSE loss
                left_pred = np.mean(residuals[left_mask])
                right_pred = np.mean(residuals[right_mask])
                
                left_loss = np.sum((residuals[left_mask] - left_pred) ** 2)
                right_loss = np.sum((residuals[right_mask] - right_pred) ** 2)
                total_loss = left_loss + right_loss
                
                if total_loss < best_loss:
                    best_loss = total_loss
                    self.feature = feature_idx
                    self.threshold = threshold
                    self.left_value = left_pred
                    self.right_value = right_pred
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Features
            
        Returns:
            Predictions
        """
        predictions = np.zeros(X.shape[0])
        left_mask = X[:, self.feature] <= self.threshold
        predictions[left_mask] = self.left_value
        predictions[~left_mask] = self.right_value
        return predictions


class GradientBoosting:
    """
    Gradient Boosting regressor.
    Sequentially builds weak learners to minimize loss function.
    """
    
    def __init__(self, n_estimators: int = 10, learning_rate: float = 0.1):
        """
        Initialize Gradient Boosting.
        
        Args:
            n_estimators: Number of boosting stages
            learning_rate: Shrinkage parameter
        """
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.models = []
        self.init_prediction = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit Gradient Boosting model.
        
        Args:
            X: Training features (n_samples, n_features)
            y: Training labels (n_samples,)
        """
        # Initial prediction (mean for regression)
        self.init_prediction = np.mean(y)
        predictions = np.full(y.shape, self.init_prediction)
        
        # Boosting iterations
        for _ in range(self.n_estimators):
            # Calculate residuals (negative gradient for MSE loss)
            residuals = y - predictions
            
            # Fit weak learner to residuals
            stump = DecisionStump()
            stump.fit(X, residuals)
            self.models.append(stump)
            
            # Update predictions
            predictions += self.learning_rate * stump.predict(X)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Features (n_samples, n_features)
            
        Returns:
            Predictions (n_samples,)
        """
        predictions = np.full(X.shape[0], self.init_prediction)
        
        for model in self.models:
            predictions += self.learning_rate * model.predict(X)
        
        return predictions
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate R-squared score.
        
        Args:
            X: Features
            y: True labels
            
        Returns:
            R-squared score
        """
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)
