"""
Gram-Schmidt Orthogonalization and QR Factorization from scratch using NumPy.

Given a matrix A whose columns are vectors v_1, ..., v_n:
    1. Gram-Schmidt builds an orthonormal basis Q for the column space of A
       (columns have unit length and are mutually perpendicular: Q.T @ Q = I).
    2. QR Factorization decomposes A = Q @ R, where R is upper triangular.
"""

from typing import Tuple
import numpy as np


def gram_schmidt(A: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """
    Compute an orthonormal basis for the column space of A using
    Modified Gram-Schmidt.

    Unlike qr_factorization (which requires full column rank and raises on
    dependence), gram_schmidt skips linearly dependent columns and returns
    an (m, r) orthonormal basis spanning col(A), where r = rank(A) <= n.
    """
    if A.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {A.shape}")

    m, n = A.shape
    basis = []

    for j in range(n):
        v = A[:, j].astype(np.float64).copy()
        col_norm = np.linalg.norm(v)
        if col_norm == 0.0:
            continue

        # Subtract projections onto all previously found orthonormal vectors
        for q in basis:
            proj = np.dot(q, v)
            v = v - proj * q

        # Relative tolerance: compares residual norm to original column scale
        norm = np.linalg.norm(v)
        if norm > tol * col_norm:
            basis.append(v / norm)

    if not basis:
        return np.empty((m, 0), dtype=np.float64)

    return np.column_stack(basis)


def qr_factorization(A: np.ndarray, tol: float = 1e-10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the reduced QR factorization A = Q @ R for a matrix A
    with linearly independent columns (full column rank).
    """
    if A.ndim != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {A.shape}")

    m, n = A.shape
    Q = np.zeros((m, n), dtype=np.float64)
    R = np.zeros((n, n), dtype=np.float64)

    for j in range(n):
        v = A[:, j].astype(np.float64).copy()
        col_norm = np.linalg.norm(v)

        # Project v onto earlier orthonormal columns q_0, ..., q_{j-1}
        for i in range(j):
            R[i, j] = np.dot(Q[:, i], v)
            v = v - R[i, j] * Q[:, i]

        R[j, j] = np.linalg.norm(v)
        if col_norm == 0.0 or R[j, j] <= tol * col_norm:
            raise ValueError(f"Column {j} is linearly dependent; QR requires full column rank.")

        Q[:, j] = v / R[j, j]

    return Q, R


if __name__ == "__main__":
    # 1. Test on a concrete 3x3 basis: columns (1,0,1), (1,1,1), (0,1,2)
    A = np.array(
        [
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 2.0],
        ]
    )

    Q, R = qr_factorization(A)
    Q_gs = gram_schmidt(A)

    # Verify orthonormality (Q^T Q = I), exact reconstruction (A = QR), and upper-triangular R
    assert np.allclose(Q, Q_gs), "gram_schmidt and qr_factorization Q matrices differ!"
    assert np.allclose(Q.T @ Q, np.eye(A.shape[1])), "Columns of Q are not orthonormal!"
    assert np.allclose(Q @ R, A), "Q @ R does not reconstruct A!"
    assert np.allclose(R, np.triu(R)), "R is not upper triangular!"

    # Cross-check against NumPy's built-in QR (ignoring column sign flips)
    Q_np, R_np = np.linalg.qr(A)
    assert np.allclose(np.abs(Q), np.abs(Q_np)), "Q does not match np.linalg.qr!"
    assert np.allclose(np.abs(R), np.abs(R_np)), "R does not match np.linalg.qr!"

    # 2. Test linear dependence handling (col 3 = col 1 + col 2)
    A_dep = np.array(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 2.0],
        ]
    )
    basis_dep = gram_schmidt(A_dep)
    assert basis_dep.shape == (3, 2), "Expected 2 basis vectors for rank-2 matrix!"
    assert np.allclose(basis_dep.T @ basis_dep, np.eye(2)), "Reduced basis is not orthonormal!"
    # Orthogonal projection P = Q @ Q.T onto col(A_dep) must recover A_dep exactly
    assert np.allclose(basis_dep @ (basis_dep.T @ A_dep), A_dep), (
        "Reduced basis does not span the column space of A_dep!"
    )

    # 3. Verify qr_factorization raises ValueError on dependent columns
    try:
        qr_factorization(A_dep)
        raise AssertionError("qr_factorization should have raised ValueError on dependent columns!")
    except ValueError:
        pass

    # 4. Verify relative tolerance preserves tiny but genuinely independent vectors
    A_tiny = np.array(
        [
            [1.0, 0.0],
            [0.0, 1e-12],
            [0.0, 0.0],
        ]
    )
    basis_tiny = gram_schmidt(A_tiny)
    assert basis_tiny.shape == (3, 2), "Relative tolerance failed on tiny independent column!"

    print("All verifications passed!\n")
    print("Orthonormal Basis Q:\n", np.round(Q, 4))
    print("\nUpper Triangular R:\n", np.round(R, 4))
    