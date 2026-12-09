"""
Singular Value Decomposition (SVD) Image Compression from scratch using NumPy.

A grayscale image of size (m x n) is a matrix A. SVD factors it into:
    A = U @ diag(S) @ Vt
    
Keeping only the top-k singular values gives the Best Rank-k Approximation,
compressing storage from (m * n) numbers to k * (m + n + 1) numbers.
"""

from typing import Optional, Tuple

import numpy as np


class SVDImageCompressor:
    def __init__(self):
        self.U_ = None
        self.S_ = None
        self.Vt_ = None
        self.shape_ = None

    def _check_k(self, k: int) -> None:
        if self.S_ is None:
            raise RuntimeError("Call fit() before using this method.")
        max_rank = len(self.S_)
        if not (1 <= k <= max_rank):
            raise ValueError(f"k must be between 1 and {max_rank}, got {k}")

    def fit(self, image: np.ndarray):
        """Compute the compact SVD of a 2D grayscale image matrix."""
        if image.ndim != 2:
            raise ValueError(f"Expected a 2D grayscale image, got shape {image.shape}")

        self.shape_ = image.shape
        # full_matrices=False computes compact SVD:
        # U: (m, r), S: (r,), Vt: (r, n), where r = min(m, n)
        self.U_, self.S_, self.Vt_ = np.linalg.svd(image, full_matrices=False)
        return self

    def reconstruct(
        self,
        k: int,
        clip: bool = True,
        clip_range: Tuple[float, float] = (0.0, 255.0),
    ) -> np.ndarray:   
        """
        Reconstruct the image using only the top-k singular values.
        Defaults to clipping pixel intensities to [0, 255]; pass clip_range=(0.0, 1.0)
        for normalized images or clip=False for raw matrix approximations.
        """
        self._check_k(k)

        # U[:, :k] has shape (m, k), S[:k] is (k,), Vt[:k, :] is (k, n)
        approx = (self.U_[:, :k] * self.S_[:k]) @ self.Vt_[:k, :]
        return np.clip(approx, clip_range[0], clip_range[1]) if clip else approx

    def compression_ratio(self, k: int) -> float:
        """Ratio of original matrix elements to rank-k stored elements."""
        self._check_k(k)
        m, n = self.shape_
        original_elements = m * n
        compressed_elements = k * (m + n + 1)
        return original_elements / compressed_elements

    def energy_retained(self, k: int) -> float:
        """Fraction of total energy (squared Frobenius norm) kept by top-k."""
        self._check_k(k)
        total_energy = np.sum(self.S_ ** 2)
        return float(np.sum(self.S_[:k] ** 2) / total_energy)

    @staticmethod
    def rmse(original: np.ndarray, reconstructed: np.ndarray) -> float:
        """Root Mean Squared Error between original and reconstructed pixels."""
        return float(np.sqrt(np.mean((original - reconstructed) ** 2)))


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from sklearn.datasets import load_sample_image

    def load_grayscale_image(path: Optional[str] = None) -> np.ndarray:
        """Load a local image as 2D grayscale float64, or fall back to sklearn's sample."""
        if path is not None:
            from PIL import Image

            return np.array(Image.open(path).convert("L"), dtype=np.float64)

        rgb = load_sample_image("china.jpg").astype(np.float64)
        # Standard luminance conversion: RGB -> Grayscale
        return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    # Pass a local file path like load_grayscale_image("my_photo.jpg") to use your own
    img = load_grayscale_image()
    compressor = SVDImageCompressor().fit(img)

    # 1. Sanity check: full-rank reconstruction via reconstruct() must match original
    full_rank = len(compressor.S_)
    full_recon = compressor.reconstruct(full_rank, clip=False)
    assert np.allclose(img, full_recon), "Full-rank SVD reconstruction failed!"

    # 2. Stronger check: unclipped rank-k squared error equals sum of discarded singular values squared
    k_check = 20
    approx_unclipped = compressor.reconstruct(k_check, clip=False)
    expected_err_sq = np.sum(compressor.S_[k_check:] ** 2)
    assert np.isclose(np.sum((img - approx_unclipped) ** 2), expected_err_sq), (
        "Rank-k Frobenius error does not match discarded singular values!"
    )

    print(f"All verifications passed! Image shape: {img.shape}, Full rank: {full_rank}\n")

    # 3. Reconstruct at different ranks and print metrics
    k_values = [5, 20, 50]
    fig, axes = plt.subplots(1, len(k_values) + 1, figsize=(16, 4))

    axes[0].imshow(img, cmap="gray")
    axes[0].set_title(f"Original\n(rank={full_rank})")
    axes[0].axis("off")

    for ax, k in zip(axes[1:], k_values):
        recon = compressor.reconstruct(k)
        ratio = compressor.compression_ratio(k)
        energy = compressor.energy_retained(k) * 100
        err = compressor.rmse(img, recon)

        print(f"k={k:>3} | Compression: {ratio:5.2f}x | Energy: {energy:6.2f}% | RMSE: {err:5.2f}")

        ax.imshow(recon, cmap="gray")
        ax.set_title(f"k={k}\n{ratio:.1f}x smaller | {energy:.1f}% energy")
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    # 4. Plot singular value decay & cumulative energy and RMSE vs. k
    ks = np.arange(1, full_rank + 1)
    cumulative_energy = np.cumsum(compressor.S_ ** 2) / np.sum(compressor.S_ ** 2)
    rmses = [compressor.rmse(img, compressor.reconstruct(int(k))) for k in ks]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4))

    ax1.semilogy(compressor.S_)
    ax1.set_title("Singular Values (Log Scale)")
    ax1.set_xlabel("Index k")
    ax1.set_ylabel("Singular Value")
    ax1.grid(True, alpha=0.3)

    ax2.plot(cumulative_energy * 100)
    ax2.set_title("Cumulative Energy Retained")
    ax2.set_xlabel("Number of Singular Values (k)")
    ax2.set_ylabel("Energy Retained (%)")
    ax2.grid(True, alpha=0.3)

    ax3.plot(ks, rmses, color="tab:orange")
    ax3.set_title("Reconstruction RMSE vs. Rank")
    ax3.set_xlabel("Rank (k)")
    ax3.set_ylabel("RMSE (0-255 scale)")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    