# Looped-IndoUltraBERT

Modular, traceable research repository for **Can We Loop for Less? Shared–Private Bottleneck Recurrence for Compute-Efficient Indonesian UltraBERT Adaptation**.

## Design Highlights
- **Backbone:** `dmis-lab/UltraBERT-150M` (pinned rev `545ac9d9`), inserting a narrow token-aligned $K=3$ recurrent residual branch after block 12 (Prelude–Core–Coda layout).
- **Subspace Partitioning:** Bottleneck width $d=256$ split into a tied $64$D shared coordinate matrix $A$ (cross-pass communication) and per-pass $192$D private maps $B_k, C_k$ (refinement), initialized from a single orthonormal basis in $\mathbb{R}^{768 \times 640}$.
- **Stability:** Per-token norm cap + bounded scalar gate $\alpha_k = K^{-1}\tanh(a_k)$ initialized at $\alpha_k = 0.02$, plus $\mu$P-inspired width-scaled decoupled AdamW learning rates and a 2-stage warmup fallback if branch update ratio $< 1\%$.
- **Two-Regime Protocol:**
  1. **Screening (200M tokens):** All 9 controlled arms (FLOPs-matched where applicable) + placement check (block 8 vs 12 vs 16).
  2. **Full-Scale CPT (2.0B tokens):** Top 4 arms (`standard_cpt`, `unshared_narrow_3layer`, `token_compressed_matched`, `shared_private`), grounded in UltraBERT's $2.4\times$ Indonesian subword fertility ($\approx 830$M words) and $13.3$ tokens/param CPT scaling.
- **2.0B Corpus Mix:** 72.5% FineWeb-2 (`ind_Latn`, 1.45B) + 20% Indo4B (400M) + 7.5% Indonesian Wikipedia (150M), deduplicated against downstream test splits and MIRACL-id queries.

## Repository Structure
```text
looped-indo-ultrabert/
├── configs/
│   ├── base_wd.yaml
│   ├── arms.yaml
│   └── regimes/
│       ├── screening_200m.yaml
│       └── fullscale_2b.yaml
├── src/looped_indoultrabert/
│   ├── accounting.py              # GMACs, param counts, LR scaling, token budget checks
│   ├── modules/
│   │   ├── projections.py         # Orthonormal shared-private [A | B_k], Q_k init & rank audit
│   │   ├── recurrence.py          # SharedPrivateBottleneckRecurrence (RoPE, SwiGLU, RMSNorm, cap)
│   │   └── baselines.py           # WideSinglePass, UnsharedNarrow3Layer, TokenCompressedOperator
│   ├── data/
│   │   ├── corpus.py              # 2.0B streaming corpus mixer & leak-audit scaffold
│   │   └── masking.py             # Whole-word dual-rate masking (WD) & normalized loss
│   ├── diagnostics/
│   │   ├── gradient_capture.py    # Eq. (2) R_feat* vs R_seq(4) diagnostic on block-12 grads
│   │   └── gate_monitor.py        # |alpha_k| & branch-to-stream update ratio tracker
│   └── training/
│       └── trainer.py             # Width-scaled AdamW, FLOPs-matched loop, 2-stage warmup
├── scripts/
│   ├── 00_verify_accounting.py    # CPU-only verification (no GPU/PyTorch needed)
│   ├── 01_prepare_corpus.py
│   ├── 02_diagnose_gradients.py
│   ├── 03_run_cpt.py
│   └── 04_eval_downstream.py
└── tests/
    └── test_accounting_and_algebra.py
```

## Quickstart (CPU Verification — Ready Now)
```bash
pip install -e ".[dev]"
python3 scripts/00_verify_accounting.py
pytest -q
```

## Quickstart (Once GPU Compute Is Available)
```bash
pip install -e ".[train,eval]"
python3 scripts/01_prepare_corpus.py --config configs/regimes/fullscale_2b.yaml
python3 scripts/02_diagnose_gradients.py --checkpoint <path_to_indoultrabert_wd>
python3 scripts/03_run_cpt.py --arm shared_private --regime configs/regimes/screening_200m.yaml --seed 42
python3 scripts/03_run_cpt.py --arm shared_private --regime configs/regimes/fullscale_2b.yaml --seed 101
python3 scripts/04_eval_downstream.py --checkpoint outputs/shared_private_2b_s101 --tasks indonli,ner,pos,miracl
```
