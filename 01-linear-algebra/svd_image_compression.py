"""
SVD image compression using NumPy.

A grayscale image is a matrix A. SVD splits it into A = U @ diag(S) @ Vt.
Keeping only the top-k singular values gives the best rank-k approximation,
which stores k * (m + n + 1) numbers instead of m * n.
"""

import numpy as np


def compress(image, k):
    """Rebuild the image using only the top-k singular values."""
    U, S, Vt = np.linalg.svd(image, full_matrices=False)
    return U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]


def compression_ratio(shape, k):
    m, n = shape
    return (m * n) / (k * (m + n + 1))


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.datasets import load_sample_image

    # Load a sample photo and convert to grayscale
    rgb = load_sample_image("china.jpg").astype(float)
    img = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # Check 1: using every singular value gives the image back
    full_rank = min(img.shape)
    assert np.allclose(compress(img, full_rank), img)

    # Check 2: squared error equals the sum of the discarded singular values squared
    S = np.linalg.svd(img, compute_uv=False)
    k = 20
    error = np.sum((img - compress(img, k)) ** 2)
    assert np.isclose(error, np.sum(S[k:] ** 2))
    print("Checks passed.")

    # Show results for a few values of k
    ks = [5, 20, 50]
    fig, axes = plt.subplots(1, len(ks) + 1, figsize=(16, 4))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Original")
    for ax, k in zip(axes[1:], ks):
        approx = np.clip(compress(img, k), 0, 255)
        ratio = compression_ratio(img.shape, k)
        print(f"k={k:>3} | {ratio:5.1f}x smaller | RMSE {rmse(img, approx):.2f}")
        ax.imshow(approx, cmap="gray")
        ax.set_title(f"k={k} ({ratio:.1f}x smaller)")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.show()