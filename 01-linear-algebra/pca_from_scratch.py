"""
PCA from scratch using NumPy.

Steps: centre the data, build the covariance matrix, take its eigenvectors,
and project onto the ones with the largest eigenvalues (most variance).
"""

import numpy as np


def pca(X, k):
    """Return the data projected onto k components and the variance ratio of each."""
    X_centered = X - X.mean(axis=0)
    cov = X_centered.T @ X_centered / (len(X) - 1)

    vals, vecs = np.linalg.eigh(cov)      # eigh returns eigenvalues smallest -> largest
    vals = vals[::-1]                     # flip to largest -> smallest
    vecs = vecs[:, ::-1]

    components = vecs[:, :k]
    projected = X_centered @ components
    variance_ratio = vals[:k] / vals.sum()
    return projected, variance_ratio


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.datasets import load_iris
    from sklearn.decomposition import PCA

    data = load_iris()
    X, y = data.data, data.target
    Z, ratio = pca(X, 2)

    # Check against scikit-learn (abs ignores sign flips)
    sk = PCA(n_components=2).fit(X)
    assert np.allclose(ratio, sk.explained_variance_ratio_)
    assert np.allclose(np.abs(Z), np.abs(sk.transform(X)))

    # Check against SVD on the centred data
    S = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
    assert np.allclose(S[:2] ** 2 / np.sum(S ** 2), ratio)
    print("Checks passed. Variance ratio:", ratio)

    plt.scatter(Z[:, 0], Z[:, 1], c=y, cmap="viridis", edgecolor="k")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.title("Iris dataset - PCA from scratch")
    plt.show()