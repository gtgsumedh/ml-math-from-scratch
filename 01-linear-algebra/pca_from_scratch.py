"""
Principal Component Analysis (PCA) from scratch using Numpy.
Projects higher dimensional data onto orthogonal axes of maximum variance.
"""

import numpy as np 

class PCAFromScratch:
  def __init__(self, n_components: int):
    self.n_components = n_components
    self.mean_ = None
    self.components_ = None
    self.explained_variance_ratio_ = None

  def fit(self, X: np.ndarray):
    # Center the data (subtract column means)
    self.mean_ = np.mean(X, axis=0)
    X_centered = X - self.mean_

    # Compute the covariance matrix (X^T @ X) / (n - 1)
    n_samples = X.shape[0]
    cov_matrix = (X_centered.T @ X_centered) / (n_samples - 1)

    # Eigendecomposition (eigh is faster/cleaner for symmetric matrices)
    eigen_vals , eigen_vecs = np.linalg.eigh(cov_matrix)

    # Sort eigenvalues and eigenvectors in descending order
    idx = np.argsort(eigen_vals)[::-1]
    eigen_vals = eigen_vals[idx]
    eigen_vecs = eigen_vecs[:, idx]

    # store top k components (shape: n_features x n_components)
    self.components_ = eigen_vecs[:, :self.n_components].T
    self.explained_variance_ratio_ = (eigen_vals[:self.n_components] / np.sum(eigen_vals))
    return self

  def transform(self, X: np.ndarray) -> np.ndarray:
    # Project data onto the principal components
    X_centered = X - self.mean_
    return X_centered @ self.components_.T


if __name__ == "__main__":
  import matplotlib.pyplot as plt
  from sklearn.datasets import load_iris
  from sklearn.decomposition import PCA

  data = load_iris()
  X, y = data.data, data.target

  my_pca = PCAFromScratch(n_components=2).fit(X)
  X_my = my_pca.transform(X)

  sk_pca = PCA(n_components=2).fit(X)
  X_sk = sk_pca.transform(X)

  # Verify explained variance and components (ignore sign flips)
  assert np.allclose(my_pca.explained_variance_ratio_, sk_pca.explained_variance_ratio_)
  assert np.allclose(np.abs(my_pca.components_), np.abs(sk_pca.components_))
  print("Verfication passed! Explained variance:", my_pca.explained_variance_ratio_)

  # Plot 2D projection
  plt.scatter(X_my[:, 0], X_my[:, 1], c=y, cmap='viridis', edgecolor='k')
  plt.xlabel("PC 1")
  plt.ylabel("PC 2")
  plt.title("Iris Dataset - PCA from Scratch")
  plt.show()

