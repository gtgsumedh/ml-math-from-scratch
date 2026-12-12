"""
Gram-Schmidt and QR factorization using NumPy.

Gram-Schmidt turns the columns of A into an orthonormal set Q
(unit length, mutually perpendicular). Recording the numbers it computes
gives the QR factorization A = Q @ R, where R is upper triangular.
"""

import numpy as np


def qr(A):
    """Modified Gram-Schmidt. Assumes the columns of A are independent."""
    m, n = A.shape
    Q = np.zeros((m, n))
    R = np.zeros((n, n))

    for j in range(n):
        v = A[:, j].astype(float)
        for i in range(j):
            R[i, j] = Q[:, i] @ v         # part of v along q_i
            v = v - R[i, j] * Q[:, i]     # remove it
        R[j, j] = np.linalg.norm(v)
        if np.isclose(R[j, j], 0):
            raise ValueError(f"Column {j} is linearly dependent")
        Q[:, j] = v / R[j, j]             # make length 1

    return Q, R


if __name__ == "__main__":
    # Columns (1,0,1), (1,1,1), (0,1,2)
    A = np.array([[1.0, 1.0, 0.0],
                  [0.0, 1.0, 1.0],
                  [1.0, 1.0, 2.0]])
    Q, R = qr(A)

    assert np.allclose(Q.T @ Q, np.eye(3))      # columns are orthonormal
    assert np.allclose(Q @ R, A)                # QR rebuilds A
    assert np.allclose(R, np.triu(R))           # R is upper triangular

    # Compare with NumPy (abs ignores sign flips)
    Q_np, R_np = np.linalg.qr(A)
    assert np.allclose(np.abs(Q), np.abs(Q_np))
    assert np.allclose(np.abs(R), np.abs(R_np))

    # Dependent columns should raise an error
    A_dep = np.array([[1.0, 0.0, 1.0],
                      [0.0, 1.0, 1.0],
                      [1.0, 1.0, 2.0]])
    try:
        qr(A_dep)
        raise AssertionError("Expected an error for dependent columns")
    except ValueError:
        pass

    print("Checks passed.")
    print("Q:\n", np.round(Q, 4))
    print("R:\n", np.round(R, 4))