"""
Logistic Regression Implementation
Binary classification using sigmoid function.
"""

import numpy as np


class LogisticRegression:
    """
    Logistic Regression classifier for binary classification.
    Uses sigmoid function: 1 / (1 + e^-z)
    """
    
    def __init__(self, learning_rate: float = 0.01, iterations: int = 1000):
        """
        Initialize Logistic Regression model.
        
        Args:
            learning_rate: Learning rate for gradient descent
            iterations: Number of iterations for training
        """
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = None
    
    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        """Apply sigmoid activation function."""
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit the logistic regression model.
        
        Args:
            X: Training features (n_samples, n_features)
            y: Training labels (n_samples,) - binary 0 or 1
        """
        n_samples, n_features = X.shape
        
        # Initialize weights and bias
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Gradient descent
        for _ in range(self.iterations):
            # Linear combination
            z = np.dot(X, self.weights) + self.bias
            
            # Apply sigmoid
            y_pred = self.sigmoid(z)
            
            # Calculate gradients
            dw = (1/n_samples) * np.dot(X.T, (y_pred - y))
            db = (1/n_samples) * np.sum(y_pred - y)
            
            # Update weights
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Features to predict
            threshold: Classification threshold
            
        Returns:
            Predicted classes (0 or 1)
        """
        z = np.dot(X, self.weights) + self.bias
        y_pred = self.sigmoid(z)
        return (y_pred >= threshold).astype(int)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability of positive class.
        
        Args:
            X: Features
            
        Returns:
            Probability predictions
        """
        z = np.dot(X, self.weights) + self.bias
        return self.sigmoid(z)
    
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
