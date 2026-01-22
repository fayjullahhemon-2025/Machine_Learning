"""
Example usage of all implemented machine learning algorithms.
"""

import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Supervised Learning Examples
from supervised_learning.linear_regression import LinearRegression
from supervised_learning.logistic_regression import LogisticRegression
from supervised_learning.knn import KNearestNeighbors
from supervised_learning.naive_bayes import NaiveBayes
from supervised_learning.svm import SVM
from supervised_learning.decision_tree import DecisionTree

# Ensemble Methods
from ensemble_methods.random_forest import RandomForest
from ensemble_methods.gradient_boosting import GradientBoosting

# Unsupervised Learning
from unsupervised_learning.kmeans import KMeans
from unsupervised_learning.hierarchical_clustering import HierarchicalClustering

# Dimensionality Reduction
from dimensionality_reduction.pca import PCA


def example_regression():
    """Example: Linear Regression on Boston Housing Dataset"""
    print("=" * 60)
    print("LINEAR REGRESSION EXAMPLE")
    print("=" * 60)
    
    # Load data
    X, y = datasets.load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Normalize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Train model
    model = LinearRegression(learning_rate=0.01, iterations=100)
    model.fit(X_train, y_train)
    
    # Evaluate
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    print(f"Training R² Score: {train_score:.4f}")
    print(f"Testing R² Score: {test_score:.4f}")
    print()


def example_classification():
    """Example: Logistic Regression on Iris Dataset"""
    print("=" * 60)
    print("LOGISTIC REGRESSION EXAMPLE")
    print("=" * 60)
    
    # Load data (binary classification)
    iris = datasets.load_iris()
    X = iris.data
    y = (iris.target == 0).astype(int)  # Binary classification
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Normalize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Train model
    model = LogisticRegression(learning_rate=0.01, iterations=1000)
    model.fit(X_train, y_train)
    
    # Evaluate
    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)
    
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Testing Accuracy: {test_accuracy:.4f}")
    print()


def example_knn():
    """Example: K-Nearest Neighbors"""
    print("=" * 60)
    print("K-NEAREST NEIGHBORS EXAMPLE")
    print("=" * 60)
    
    # Load data
    iris = datasets.load_iris()
    X = iris.data
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = KNearestNeighbors(k=5)
    model.fit(X_train, y_train)
    
    # Evaluate
    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)
    
    print(f"Training Accuracy (k=5): {train_accuracy:.4f}")
    print(f"Testing Accuracy (k=5): {test_accuracy:.4f}")
    print()


def example_naive_bayes():
    """Example: Naive Bayes Classification"""
    print("=" * 60)
    print("NAIVE BAYES EXAMPLE")
    print("=" * 60)
    
    # Load data
    iris = datasets.load_iris()
    X = iris.data
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = NaiveBayes()
    model.fit(X_train, y_train)
    
    # Evaluate
    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)
    
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Testing Accuracy: {test_accuracy:.4f}")
    print()


def example_decision_tree():
    """Example: Decision Tree Classification"""
    print("=" * 60)
    print("DECISION TREE EXAMPLE")
    print("=" * 60)
    
    # Load data
    iris = datasets.load_iris()
    X = iris.data
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = DecisionTree(max_depth=5)
    model.fit(X_train, y_train)
    
    # Evaluate
    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)
    
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Testing Accuracy: {test_accuracy:.4f}")
    print()


def example_random_forest():
    """Example: Random Forest Classification"""
    print("=" * 60)
    print("RANDOM FOREST EXAMPLE")
    print("=" * 60)
    
    # Load data
    iris = datasets.load_iris()
    X = iris.data
    y = iris.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForest(n_trees=10, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    train_accuracy = model.score(X_train, y_train)
    test_accuracy = model.score(X_test, y_test)
    
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Testing Accuracy: {test_accuracy:.4f}")
    print()


def example_kmeans():
    """Example: K-Means Clustering"""
    print("=" * 60)
    print("K-MEANS CLUSTERING EXAMPLE")
    print("=" * 60)
    
    # Load data
    iris = datasets.load_iris()
    X = iris.data
    
    # Train model
    model = KMeans(k=3, max_iterations=100, random_state=42)
    clusters = model.fit_predict(X)
    
    print(f"Number of clusters: 3")
    print(f"Inertia: {model.inertia(X):.4f}")
    print(f"Cluster distribution: {np.bincount(clusters)}")
    print()


def example_pca():
    """Example: Principal Component Analysis"""
    print("=" * 60)
    print("PRINCIPAL COMPONENT ANALYSIS (PCA) EXAMPLE")
    print("=" * 60)
    
    # Load data
    iris = datasets.load_iris()
    X = iris.data
    
    # Apply PCA
    pca = PCA(n_components=2)
    X_transformed = pca.fit_transform(X)
    
    print(f"Original dimensions: {X.shape[1]}")
    print(f"Reduced dimensions: {X_transformed.shape[1]}")
    print(f"Explained variance ratio: {pca.explained_variance_ratio()}")
    print(f"Total explained variance: {sum(pca.explained_variance_ratio()):.4f}")
    print()


def example_gradient_boosting():
    """Example: Gradient Boosting for Regression"""
    print("=" * 60)
    print("GRADIENT BOOSTING EXAMPLE")
    print("=" * 60)
    
    # Load data
    X, y = datasets.load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Normalize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Train model
    model = GradientBoosting(n_estimators=10, learning_rate=0.1)
    model.fit(X_train, y_train)
    
    # Evaluate
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    print(f"Training R² Score: {train_score:.4f}")
    print(f"Testing R² Score: {test_score:.4f}")
    print()


if __name__ == "__main__":
    print("\n")
    print("#" * 60)
    print("# MACHINE LEARNING ALGORITHMS - EXAMPLES")
    print("#" * 60)
    print("\n")
    
    # Run all examples
    example_regression()
    example_classification()
    example_knn()
    example_naive_bayes()
    example_decision_tree()
    example_random_forest()
    example_kmeans()
    example_pca()
    example_gradient_boosting()
    
    print("#" * 60)
    print("# ALL EXAMPLES COMPLETED")
    print("#" * 60)
