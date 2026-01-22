# Machine Learning Algorithms Implementation

A comprehensive collection of machine learning algorithms implemented from scratch in Python. This repository contains clean, well-documented implementations of the most popular ML algorithms.

## 📋 Table of Contents

- [Features](#features)
- [Algorithms Implemented](#algorithms-implemented)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Algorithm Details](#algorithm-details)
- [Examples](#examples)
- [Requirements](#requirements)
- [License](#license)

## ✨ Features

- **From-Scratch Implementation**: All algorithms implemented from scratch without relying on ML libraries
- **Well-Documented Code**: Comprehensive docstrings and comments
- **Modular Design**: Organized into categories (supervised, unsupervised, ensemble, dimensionality reduction)
- **Example Usage**: Complete examples demonstrating how to use each algorithm
- **Educational Value**: Great for learning and understanding ML algorithms

## 🎯 Algorithms Implemented

### Supervised Learning (6 algorithms)
1. **Linear Regression** - Regression using least squares method
2. **Logistic Regression** - Binary classification using sigmoid function
3. **K-Nearest Neighbors (KNN)** - Instance-based classification
4. **Naive Bayes** - Probabilistic classifier based on Bayes' theorem
5. **Support Vector Machine (SVM)** - Linear classifier with margin maximization
6. **Decision Tree** - Tree-based classifier using entropy and information gain

### Unsupervised Learning (2 algorithms)
1. **K-Means Clustering** - Partitioning clustering algorithm
2. **Hierarchical Clustering** - Agglomerative clustering with multiple linkage methods

### Ensemble Methods (2 algorithms)
1. **Random Forest** - Ensemble of decision trees with bootstrap aggregating
2. **Gradient Boosting** - Sequential ensemble building weak learners

### Dimensionality Reduction (1 algorithm)
1. **Principal Component Analysis (PCA)** - Variance-preserving dimensionality reduction

## 📁 Project Structure

```
machine learning/
├── supervised_learning/
│   ├── linear_regression.py
│   ├── logistic_regression.py
│   ├── knn.py
│   ├── naive_bayes.py
│   ├── svm.py
│   └── decision_tree.py
├── unsupervised_learning/
│   ├── kmeans.py
│   └── hierarchical_clustering.py
├── ensemble_methods/
│   ├── random_forest.py
│   └── gradient_boosting.py
├── dimensionality_reduction/
│   └── pca.py
├── examples/
│   └── demo.py
└── README.md
```

## 💻 Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/machine-learning-algorithms.git
cd machine-learning-algorithms
```

2. Install required packages:
```bash
pip install numpy scikit-learn scipy
```

## 🚀 Usage

### Basic Example

```python
from supervised_learning.linear_regression import LinearRegression
from sklearn import datasets
from sklearn.model_selection import train_test_split
import numpy as np

# Load data
X, y = datasets.load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Create and train model
model = LinearRegression(learning_rate=0.01, iterations=1000)
model.fit(X_train, y_train)

# Make predictions and evaluate
predictions = model.predict(X_test)
score = model.score(X_test, y_test)
print(f"R² Score: {score:.4f}")
```

### Running Examples

Run all examples at once:
```bash
python examples/demo.py
```

## 📚 Algorithm Details

### Supervised Learning

#### Linear Regression
- **Use Case**: Predicting continuous values
- **Key Feature**: Minimize squared errors
- **Time Complexity**: O(n_features * iterations)
- **Space Complexity**: O(n_features)

#### Logistic Regression
- **Use Case**: Binary classification
- **Key Feature**: Sigmoid activation function
- **Time Complexity**: O(n_samples * n_features * iterations)
- **Space Complexity**: O(n_features)

#### K-Nearest Neighbors
- **Use Case**: Classification and regression
- **Key Feature**: Instance-based, lazy learning
- **Time Complexity**: O(n_samples) per prediction
- **Space Complexity**: O(n_samples * n_features)

#### Naive Bayes
- **Use Case**: Fast probabilistic classification
- **Key Feature**: Strong independence assumption
- **Time Complexity**: O(n_samples * n_features)
- **Space Complexity**: O(n_classes * n_features)

#### Support Vector Machine
- **Use Case**: Linear classification
- **Key Feature**: Margin maximization
- **Time Complexity**: O(n_samples * n_features * iterations)
- **Space Complexity**: O(n_features)

#### Decision Tree
- **Use Case**: Classification with interpretability
- **Key Feature**: Information gain based splitting
- **Time Complexity**: O(n_samples * n_features * log(n_samples))
- **Space Complexity**: O(tree_depth)

### Unsupervised Learning

#### K-Means Clustering
- **Use Case**: Partitioning data into k clusters
- **Key Feature**: Centroid-based clustering
- **Time Complexity**: O(k * n_samples * n_features * iterations)
- **Space Complexity**: O(n_samples + k * n_features)

#### Hierarchical Clustering
- **Use Case**: Creating dendrogram of clusters
- **Key Feature**: Agglomerative approach with multiple linkage methods
- **Time Complexity**: O(n_samples² * n_features)
- **Space Complexity**: O(n_samples²)

### Ensemble Methods

#### Random Forest
- **Use Case**: Robust classification with reduced overfitting
- **Key Feature**: Multiple decision trees with bootstrap sampling
- **Time Complexity**: O(n_trees * n_samples * n_features * log(n_samples))
- **Space Complexity**: O(n_trees * tree_size)

#### Gradient Boosting
- **Use Case**: Regression and classification with high accuracy
- **Key Feature**: Sequential weak learner boosting
- **Time Complexity**: O(n_estimators * n_samples * n_features)
- **Space Complexity**: O(n_estimators)

### Dimensionality Reduction

#### Principal Component Analysis
- **Use Case**: Reduce dimensions while preserving variance
- **Key Feature**: Eigenvalue decomposition of covariance matrix
- **Time Complexity**: O(n_samples * n_features²)
- **Space Complexity**: O(n_features²)

## 📖 Examples

The `examples/demo.py` file contains complete working examples of:
- Linear and Logistic Regression
- KNN, Naive Bayes, and SVM
- Decision Trees and Random Forests
- K-Means and Hierarchical Clustering
- PCA and Gradient Boosting

Run the examples with:
```bash
python examples/demo.py
```

## 📦 Requirements

- Python 3.7+
- NumPy
- scikit-learn (for datasets and utilities in examples)
- SciPy (optional, for some advanced features)

Install all requirements:
```bash
pip install numpy scikit-learn scipy
```

## 🎓 Learning Resources

These implementations are ideal for:
- Understanding ML algorithm fundamentals
- Learning how algorithms work internally
- Educational purposes and interviews
- Building custom variants of algorithms
- Prototyping ML solutions

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report issues
- Suggest improvements
- Add new algorithms
- Improve documentation
- Create pull requests

## ⭐ Highlights

- **Clean Code**: Readable and well-organized implementations
- **Educational**: Learn how popular ML algorithms work
- **Practical**: Use as reference or starting point
- **Complete**: All common algorithms in one place
- **Documented**: Extensive docstrings and comments

## 🔗 Quick Links

- [Algorithm Comparison](#algorithms-implemented)
- [Usage Guide](#usage)
- [Examples](examples/demo.py)

---

**Happy Learning!** 🚀

For questions or suggestions, feel free to open an issue or contact the maintainers.
