"""Orthonormal shared-private projection initialization and coupling rank checks (NumPy)."""

from typing import Dict, List, Tuple
import numpy as np


def build_orthonormal_shared_private_basis(
    d_model: int = 768,
    shared_dim: int = 64,
    private_dim: int = 192,
    passes: int = 3,
    seed: int = 42,
) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
    """
    Construct [A | B_1 | ... | B_K] as columns of a random orthonormal basis in R^{D x (s + K*p)}.
    Sets C_k = B_k^T so Q_k P_{k+1} = diag(I_s, 0_p) at initialization.
    """
    total = shared_dim + passes * private_dim
    if total > d_model:
        raise ValueError(f"s + K*p = {total} exceeds d_model = {d_model}")

    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((d_model, total))
    q, _ = np.linalg.qr(mat, mode="reduced")

    A = q[:, :shared_dim].copy()
    Bs = []
    Cs = []
    offset = shared_dim
    for _ in range(passes):
        Bk = q[:, offset : offset + private_dim].copy()
        Bs.append(Bk)
        Cs.append(Bk.T.copy())
        offset += private_dim
    return A, Bs, Cs


def audit_projection_ranks(
    A: np.ndarray,
    Bs: List[np.ndarray],
    Cs: List[np.ndarray],
    tol: float = 1e-6,
) -> Dict[str, object]:
    """Verify read-union rank and adjacent cross-pass coupling rank of Q_k P_{k+1}."""
    P_all = np.concatenate([A] + Bs, axis=1)
    union_rank = int(np.linalg.matrix_rank(P_all, tol=tol))
    adj_ranks = []
    for k in range(len(Bs) - 1):
        Qk = np.concatenate([A.T, Cs[k]], axis=0)
        Pk1 = np.concatenate([A, Bs[k + 1]], axis=1)
        coupling = Qk @ Pk1
        adj_ranks.append(int(np.linalg.matrix_rank(coupling, tol=tol)))
    return {
        "read_union_rank": union_rank,
        "adjacent_coupling_ranks": adj_ranks,
        "shared_dim": A.shape[1],
        "private_dim": Bs[0].shape[1] if Bs else 0,
    }
