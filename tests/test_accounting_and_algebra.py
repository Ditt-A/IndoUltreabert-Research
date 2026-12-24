"""Unit tests for analytical accounting, orthonormal ranks, masking, and gradient capture (CPU-only)."""

import os, sys, yaml
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from looped_indoultrabert.accounting import summarize_arm, width_scaled_lr
from looped_indoultrabert.modules.projections import build_orthonormal_shared_private_basis, audit_projection_ranks
from looped_indoultrabert.data.masking import sample_dual_rate_assignment, rate_balanced_mlm_loss_numpy
from looped_indoultrabert.diagnostics.gradient_capture import compare_compression_axes


def test_gmacs_match_and_params():
    with open(os.path.join(ROOT, "configs", "arms.yaml")) as f:
        arms = yaml.safe_load(f)["arms"]
    sp = summarize_arm("shared_private", arms["shared_private"])
    un = summarize_arm("unshared_narrow_3layer", arms["unshared_narrow_3layer"])
    ws = summarize_arm("wide_single_pass", arms["wide_single_pass"])
    tc = summarize_arm("token_compressed_matched", arms["token_compressed_matched"])

    assert abs(sp.gmacs - 1.862) < 0.01
    assert abs(un.gmacs - sp.gmacs) < 1e-6
    assert abs(ws.gmacs - sp.gmacs) < 0.01
    assert abs(tc.gmacs - 1.900) < 0.01
    assert sp.core_params == 1_490_944


def test_orthonormal_ranks():
    A, Bs, Cs = build_orthonormal_shared_private_basis(768, 64, 192, 3, seed=42)
    info = audit_projection_ranks(A, Bs, Cs)
    assert info["read_union_rank"] == 640
    assert info["adjacent_coupling_ranks"] == [64, 64]


def test_width_scaled_lr():
    assert abs(width_scaled_lr(256) - 2e-4) < 1e-12
    assert abs(width_scaled_lr(512) - 1e-4) < 1e-12
    assert abs(width_scaled_lr(768) - 2e-4 / 3.0) < 1e-12


def test_eq2_orthogonal_gradients():
    # 4 mutually orthogonal equal-norm token gradients -> R_seq(4) == 0.25
    G = np.eye(4, 768)
    out = compare_compression_axes(G, group_size=4, width_d=256)
    assert abs(out["r_seq_g"] - 0.25) < 1e-9
    assert out["r_feat_star"] == 1.0


def test_dual_rate_masking_balance():
    rates, head_ids = sample_dual_rate_assignment(40, 32, 8, 0.05, 0.50, seed=7)
    assert int(np.sum(head_ids == 0)) == 32
    assert int(np.sum(head_ids == 1)) == 8
    # Per-sequence balanced loss equals 1.0 if every sequence averages 1.0 regardless of mask count
    loss = rate_balanced_mlm_loss_numpy([np.ones(2), np.ones(50)])
    assert abs(loss - 1.0) < 1e-9
