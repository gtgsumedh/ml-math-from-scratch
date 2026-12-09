"""
Principal Component Analysis (PCA) from scratch using NumPy.
Projects higher dimensional data onto orthogonal axes of maximum variance.
"""

import numpy as np


class PCAFromScratch:
    def __init__(self, n_components: int):
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None

    def fit(self, X: np.ndarray):
        if not 1 <= self.n_components <= X.shape[1]:
            raise ValueError("n_components must be between 1 and n_features")

        # Center the data (subtract column means)
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_

        # Compute the covariance matrix (X^T @ X) / (n - 1)
        n_samples = X.shape[0]
        cov_matrix = (X_centered.T @ X_centered) / (n_samples - 1)

        # Eigendecomposition (eigh is faster/cleaner for symmetric matrices)
        eigen_vals, eigen_vecs = np.linalg.eigh(cov_matrix)

        # Sort eigenvalues and eigenvectors in descending order
        idx = np.argsort(eigen_vals)[::-1]
        eigen_vals = eigen_vals[idx]
        eigen_vecs = eigen_vecs[:, idx]

        # Store top k components (shape: n_components x n_features)
        self.components_ = eigen_vecs[:, :self.n_components].T
        self.explained_variance_ = eigen_vals[:self.n_components]
        self.explained_variance_ratio_ = self.explained_variance_ / np.sum(eigen_vals)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.components_ is None:
            raise RuntimeError("Call fit() before transform().")
        if X.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"Expected {self.mean_.shape[0]} features, got {X.shape[1]}"
            )
        X_centered = X - self.mean_
        return X_centered @ self.components_.T

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        if self.components_ is None:
            raise RuntimeError("Call fit() before inverse_transform().")
        if Z.shape[1] != self.components_.shape[0]:
            raise ValueError(
                f"Expected {self.components_.shape[0]} components, got {Z.shape[1]}"
            )
        return Z @ self.components_ + self.mean_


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

    # Verify explained variance, components, and projected data (ignore sign flips)
    assert np.allclose(my_pca.explained_variance_, sk_pca.explained_variance_)
    assert np.allclose(my_pca.explained_variance_ratio_, sk_pca.explained_variance_ratio_)
    assert np.allclose(np.abs(my_pca.components_), np.abs(sk_pca.components_))
    assert np.allclose(np.abs(X_my), np.abs(X_sk))

    # Cross-check explained variance ratio against SVD on centered data
    S = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
    ratio = S**2 / np.sum(S**2)
    assert np.allclose(ratio[:2], my_pca.explained_variance_ratio_)

    # Verify inverse_transform matches sklearn's reconstruction
    assert np.allclose(my_pca.inverse_transform(X_my), sk_pca.inverse_transform(X_sk))

    print("Verification passed! Explained variance ratio:", my_pca.explained_variance_ratio_)

    # Plot 2D projection
    plt.scatter(X_my[:, 0], X_my[:, 1], c=y, cmap="viridis", edgecolor="k")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.title("Iris Dataset - PCA from Scratch")
    plt.show()