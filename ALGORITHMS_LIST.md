# Algorithms List

## Complete List of Implemented Machine Learning Algorithms

### 📊 Total: 11 Algorithms

---

## Supervised Learning (6 algorithms)

| # | Algorithm | Type | Use Case | File |
|---|-----------|------|----------|------|
| 1 | Linear Regression | Regression | Predicting continuous values | `linear_regression.py` |
| 2 | Logistic Regression | Classification | Binary classification | `logistic_regression.py` |
| 3 | K-Nearest Neighbors | Classification | Instance-based classification | `knn.py` |
| 4 | Naive Bayes | Classification | Probabilistic classification | `naive_bayes.py` |
| 5 | Support Vector Machine | Classification | Linear classification | `svm.py` |
| 6 | Decision Tree | Classification | Tree-based classification | `decision_tree.py` |

**Location**: `supervised_learning/`

---

## Unsupervised Learning (2 algorithms)

| # | Algorithm | Type | Use Case | File |
|---|-----------|------|----------|------|
| 7 | K-Means Clustering | Clustering | Partitioning data into clusters | `kmeans.py` |
| 8 | Hierarchical Clustering | Clustering | Creating hierarchical clusters | `hierarchical_clustering.py` |

**Location**: `unsupervised_learning/`

---

## Ensemble Methods (2 algorithms)

| # | Algorithm | Type | Use Case | File |
|---|-----------|------|----------|------|
| 9 | Random Forest | Classification | Multiple decision trees ensemble | `random_forest.py` |
| 10 | Gradient Boosting | Regression/Classification | Sequential boosting of weak learners | `gradient_boosting.py` |

**Location**: `ensemble_methods/`

---

## Dimensionality Reduction (1 algorithm)

| # | Algorithm | Type | Use Case | File |
|---|-----------|------|----------|------|
| 11 | Principal Component Analysis | Reduction | Dimensionality reduction | `pca.py` |

**Location**: `dimensionality_reduction/`

---

## Quick Reference

### By Problem Type

#### Regression Problems
- Linear Regression
- Gradient Boosting (regression mode)

#### Classification Problems
- Logistic Regression
- K-Nearest Neighbors
- Naive Bayes
- Support Vector Machine
- Decision Tree
- Random Forest
- Gradient Boosting (classification mode)

#### Clustering Problems
- K-Means Clustering
- Hierarchical Clustering

#### Dimensionality Reduction
- Principal Component Analysis

### By Learning Paradigm

#### Supervised Learning
1. Linear Regression
2. Logistic Regression
3. K-Nearest Neighbors
4. Naive Bayes
5. Support Vector Machine
6. Decision Tree

#### Unsupervised Learning
1. K-Means Clustering
2. Hierarchical Clustering
3. Principal Component Analysis

#### Ensemble Methods
1. Random Forest
2. Gradient Boosting

---

## Algorithm Characteristics

### By Complexity (Time)

**Simple/Fast O(n)**:
- Logistic Regression (single pass)
- Naive Bayes

**Moderate O(n log n)**:
- Decision Tree

**Complex O(n²)**:
- K-Nearest Neighbors
- Hierarchical Clustering

**Complex O(n * iterations)**:
- Linear Regression (gradient descent)
- Logistic Regression (gradient descent)
- Support Vector Machine
- K-Means Clustering
- Gradient Boosting

### By Interpretability

**Highly Interpretable**:
- Decision Tree
- Logistic Regression (linear)
- Linear Regression
- Naive Bayes

**Moderately Interpretable**:
- Random Forest
- K-Means Clustering

**Less Interpretable (Black Box)**:
- Support Vector Machine
- Gradient Boosting
- K-Nearest Neighbors
- PCA (feature projection)

---

## Feature Requirements

### Requires Feature Scaling
- Linear Regression
- Logistic Regression
- K-Nearest Neighbors
- Support Vector Machine
- Gradient Boosting

### Doesn't Require Feature Scaling
- Decision Tree
- Random Forest
- Naive Bayes
- K-Means Clustering
- Hierarchical Clustering
- PCA (internally handles it)

---

## Performance Notes

| Algorithm | Training Speed | Prediction Speed | Memory | Best For |
|-----------|-----------------|-----------------|--------|----------|
| Linear Regression | Fast | Very Fast | Low | Large datasets |
| Logistic Regression | Fast | Very Fast | Low | Large datasets |
| KNN | Very Fast | Slow | High | Small datasets |
| Naive Bayes | Fast | Very Fast | Low | Text, categorical data |
| SVM | Slow | Fast | Medium | Small-medium datasets |
| Decision Tree | Medium | Fast | Low | Interpretability |
| K-Means | Medium | Very Fast | Low | Fast clustering |
| Hierarchical | Slow | N/A | High | Dendrogram analysis |
| Random Forest | Slow | Medium | High | Accuracy |
| Gradient Boosting | Slow | Medium | Medium | Best accuracy |
| PCA | Medium | Very Fast | Medium | Dimensionality |

---

## Usage Pattern

All algorithms follow a consistent scikit-learn-like interface:

```python
# Training
model = Algorithm(hyperparameter=value)
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Evaluation
score = model.score(X_test, y_test)
```

---

## Getting Started

Choose an algorithm based on your problem:

1. **Start here**: Try Linear Regression or Decision Tree
2. **For accuracy**: Use Random Forest or Gradient Boosting
3. **For speed**: Use Logistic Regression or Naive Bayes
4. **For interpretability**: Use Decision Tree or Linear Regression
5. **For clustering**: Use K-Means for speed, Hierarchical for structure
6. **For high dimensions**: Use PCA first, then classification

---

## Next Steps

- ✅ Explore individual algorithm files
- ✅ Run `examples/demo.py` to see algorithms in action
- ✅ Check README.md for detailed documentation
- ✅ Experiment with hyperparameters
- ✅ Combine algorithms for better results

---

Last Updated: January 22, 2026
