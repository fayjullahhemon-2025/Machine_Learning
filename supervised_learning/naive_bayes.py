"""
Naive Bayes Implementation
Probabilistic classifier based on Bayes' theorem with strong independence assumptions.
"""

import numpy as np


class NaiveBayes:
    """
    Gaussian Naive Bayes classifier.
    Assumes features follow a Gaussian distribution for each class.
    """
    
    def __init__(self):
        """Initialize Naive Bayes classifier."""
        self.classes = None
        self.mean = None
        self.var = None
        self.priors = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fit the Naive Bayes model.
        
        Args:
            X: Training features (n_samples, n_features)
            y: Training labels (n_samples,)
        """
        self.classes = np.unique(y)
        n_classes = len(self.classes)
        n_features = X.shape[1]
        
        # Initialize parameters
        self.mean = np.zeros((n_classes, n_features))
        self.var = np.zeros((n_classes, n_features))
        self.priors = np.zeros(n_classes)
        
        # Calculate statistics for each class
        for idx, c in enumerate(self.classes):
            X_c = X[y == c]
            self.mean[idx, :] = X_c.mean(axis=0)
            self.var[idx, :] = X_c.var(axis=0)
            self.priors[idx] = len(X_c) / len(X)
    
    @staticmethod
    def gaussian_probability(x: float, mean: float, var: float) -> float:
        """Calculate Gaussian probability density."""
        numerator = np.exp(-(x - mean) ** 2 / (2 * var))
        denominator = np.sqrt(2 * np.pi * var)
        return numerator / denominator
    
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
            posteriors = []
            
            for idx, c in enumerate(self.classes):
                # Prior
                prior = np.log(self.priors[idx])
                
                # Likelihood
                likelihood = np.sum(
                    np.log(self.gaussian_probability(x, self.mean[idx, :], self.var[idx, :]))
                )
                
                # Posterior
                posterior = prior + likelihood
                posteriors.append(posterior)
            
            # Select class with highest posterior
            predictions.append(self.classes[np.argmax(posteriors)])
        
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
