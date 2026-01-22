"""
Support Vector Machine (SVM) Implementation
Binary classifier using linear kernel.
"""

import numpy as np


class SVM:
    """
    Support Vector Machine classifier for binary classification.
    Uses gradient descent for optimization.
    """
    
    def __init__(self, learning_rate: float = 0.01, lambda_param: float = 0.01, 
                 iterations: int = 1000):
        """
        Initialize SVM classifier.
        
        Args:
            learning_rate: Learning rate for gradient descent
            lambda_param: Regularization parameter
            iterations: Number of iterations for training
        """
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.iterations = iterations
        self.weights = None
        self.bias = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit the SVM model.
        
        Args:
            X: Training features (n_samples, n_features)
            y: Training labels (n_samples,) - must be -1 or 1
        """
        n_samples, n_features = X.shape
        
        # Convert labels to -1, 1
        y = np.where(y <= 0, -1, 1)
        
        # Initialize weights and bias
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Gradient descent
        for _ in range(self.iterations):
            for idx, x_i in enumerate(X):
                # Check if point is misclassified or on wrong side of margin
                linear_output = np.dot(x_i, self.weights) + self.bias
                condition = y[idx] * linear_output >= 1
                
                if condition:
                    # Correctly classified, only update bias
                    self.weights -= self.learning_rate * (2 * self.lambda_param * self.weights)
                else:
                    # Misclassified, update both weights and bias
                    self.weights -= self.learning_rate * (
                        2 * self.lambda_param * self.weights - np.dot(x_i, y[idx])
                    )
                    self.bias -= self.learning_rate * y[idx]
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Features to predict (n_samples, n_features)
            
        Returns:
            Predicted classes (n_samples,)
        """
        linear_output = np.dot(X, self.weights) + self.bias
        return np.sign(linear_output)
    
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
        y = np.where(y <= 0, -1, 1)
        return np.mean(y_pred == y)
