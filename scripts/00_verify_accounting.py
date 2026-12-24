#!/usr/bin/env python3
"""CPU-only verification of GMACs, parameters, LR scaling, 2.0B token recipe, and Eq. (7) ranks."""

import sys, os, yaml
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from looped_indoultrabert.accounting import summarize_arm, estimate_fertility_tokens
from looped_indoultrabert.data.corpus import compute_source_quotas
from looped_indoultrabert.modules.projections import build_orthonormal_shared_private_basis, audit_projection_ranks


def main():
    root = os.path.join(os.path.dirname(__file__), "..")
    with open(os.path.join(root, "configs", "arms.yaml")) as f:
        arms = yaml.safe_load(f)["arms"]
    with open(os.path.join(root, "configs", "base_wd.yaml")) as f:
        base_cfg = yaml.safe_load(f)

    print("=== 1. Analytical Arm Budgets (L=512, D=768) ===")
    print(f"{'Arm':28s} {'GMACs':>8s} {'Params':>12s} {'mod_LR':>10s}")
    print("-" * 62)
    for name, cfg in arms.items():
        b = summarize_arm(name, cfg)
        print(f"{b.name:28s} {b.gmacs:8.3f} {b.core_params:12,d} {b.mod_lr:10.2e}")

    print("\n=== 2. Orthonormal Shared-Private Basis Check (Eq. 7) ===")
    A, Bs, Cs = build_orthonormal_shared_private_basis(768, 64, 192, 3, seed=42)
    print(audit_projection_ranks(A, Bs, Cs))

    print("\n=== 3. 2.0B Corpus Quotas & Fertility Equivalence ===")
    quotas = compute_source_quotas(base_cfg["corpus_mix"])
    print("Quotas:", quotas)
    print("830M Indonesian words @ 2.4x fertility ->", f"{estimate_fertility_tokens(830_000_000, 2.4):,d} tokens")


if __name__ == "__main__":
    main()
