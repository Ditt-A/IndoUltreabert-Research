"""Eq. (2) Gradient-energy capture diagnostic: R_feat* vs R_seq(g) on real hidden gradients."""

from typing import Dict
import numpy as np


def compute_r_seq(G: np.ndarray, group_size: int = 4) -> float:
    """
    G: (L, D) gradient matrix at block 12 for one sequence.
    Returns fraction of Frobenius energy captured by rank-1 group updates of size g.
    """
    L, D = G.shape
    total_energy = float(np.sum(G ** 2))
    if total_energy == 0.0:
        return 0.0
    n_groups = L // group_size
    top_energy = 0.0
    for j in range(n_groups):
        Gj = G[j * group_size : (j + 1) * group_size]
        s = np.linalg.svd(Gj, compute_uv=False)
        top_energy += float(s[0] ** 2)
    return top_energy / total_energy


def compute_r_feat_optimal(G: np.ndarray, width_d: int = 256) -> float:
    """Optimal top-d feature subspace energy capture fraction R_feat*(d)."""
    total_energy = float(np.sum(G ** 2))
    if total_energy == 0.0:
        return 0.0
    s = np.linalg.svd(G, compute_uv=False)
    k = min(width_d, len(s))
    return float(np.sum(s[:k] ** 2)) / total_energy


def compare_compression_axes(G: np.ndarray, group_size: int = 4, width_d: int = 256) -> Dict[str, float]:
    r_seq = compute_r_seq(G, group_size=group_size)
    r_feat = compute_r_feat_optimal(G, width_d=width_d)
    return {
        "r_seq_g": r_seq,
        "r_feat_star": r_feat,
        "feature_minus_seq": r_feat - r_seq,
        "random_subspace_expectation": width_d / float(G.shape[1]),
    }
