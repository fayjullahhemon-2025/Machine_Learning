"""
Principal Component Analysis (PCA) Implementation
Unsupervised dimensionality reduction technique.
"""

import numpy as np


class PCA:
    """
    Principal Component Analysis.
    Reduces dimensionality by finding principal components that explain variance.
    """
    
    def __init__(self, n_components: int = 2):
        """
        Initialize PCA.
        
        Args:
            n_components: Number of principal components to keep
        """
        self.n_components = n_components
        self.mean = None
        self.components = None
        self.explained_variance = None
    
    def fit(self, X: np.ndarray) -> None:
        """
        Fit PCA model.
        
        Args:
            X: Input data (n_samples, n_features)
        """
        # Center the data
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean
        
        # Compute covariance matrix
        cov_matrix = np.cov(X_centered.T)
        
        # Compute eigenvalues and eigenvectors
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
        
        # Sort by eigenvalues in descending order
        idx = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Keep top n_components
        self.components = eigenvectors[:, :self.n_components]
        self.explained_variance = eigenvalues[:self.n_components]
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data to lower dimension.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Transformed data (n_samples, n_components)
        """
        X_centered = X - self.mean
        return np.dot(X_centered, self.components)
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit model and transform data.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Transformed data (n_samples, n_components)
        """
        self.fit(X)
        return self.transform(X)
    
    def inverse_transform(self, X_transformed: np.ndarray) -> np.ndarray:
        """
        Inverse transform back to original dimension.
        
        Args:
            X_transformed: Transformed data (n_samples, n_components)
            
        Returns:
            Original dimension data (n_samples, n_features)
        """
        return np.dot(X_transformed, self.components.T) + self.mean
    
    def explained_variance_ratio(self) -> np.ndarray:
        """
        Get explained variance ratio for each component.
        
        Returns:
            Variance ratio array
        """
        return self.explained_variance / np.sum(self.explained_variance)
