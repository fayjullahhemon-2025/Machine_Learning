"""
Linear Regression Implementation
Fits a linear model using the least squares method.
"""

import numpy as np
from typing import Tuple


class LinearRegression:
    """
    Simple Linear Regression model using least squares method.
    
    y = mx + b
    where m is slope and b is intercept
    """
    
    def __init__(self, learning_rate: float = 0.01, iterations: int = 1000):
        """
        Initialize the Linear Regression model.
        
        Args:
            learning_rate: Learning rate for gradient descent
            iterations: Number of iterations for training
        """
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.slope = None
        self.intercept = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit the linear regression model using gradient descent.
        
        Args:
            X: Training features (n_samples, n_features)
            y: Training labels (n_samples,)
        """
        n_samples, n_features = X.shape
        
        # Initialize weights
        self.slope = np.zeros(n_features)
        self.intercept = 0
        
        # Gradient descent
        for _ in range(self.iterations):
            # Predictions
            y_pred = np.dot(X, self.slope) + self.intercept
            
            # Calculate gradients
            dw = (1/n_samples) * np.dot(X.T, (y_pred - y))
            db = (1/n_samples) * np.sum(y_pred - y)
            
            # Update weights
            self.slope -= self.learning_rate * dw
            self.intercept -= self.learning_rate * db
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Features to predict (n_samples, n_features)
            
        Returns:
            Predictions (n_samples,)
        """
        return np.dot(X, self.slope) + self.intercept
    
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
