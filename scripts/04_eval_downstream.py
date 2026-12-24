#!/usr/bin/env python3
"""
Downstream evaluation harness for Looped-IndoUltraBERT:
- IndoNLI Expert / Lay (sequence classification, accuracy)
- IndoNLU NER / POS (token classification, macro-F1 via seqeval)
- MIRACL-id dense retrieval (nDCG@10, Recall@100)
Supports test-time depth extrapolation (--override-k 4).
"""

import argparse, json, os, sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from looped_indoultrabert.models.ultrabert_wrapper import LoopedUltraBERTForDualRateMLM


def load_adapted_encoder(ckpt_path: str, model_name: str, revision: str, override_k: int = None):
    payload = torch.load(ckpt_path, map_location="cpu")
    model = LoopedUltraBERTForDualRateMLM(
        model_name=model_name,
        revision=revision,
        arm_cfg=payload["arm_cfg"],
        insert_after_block=payload["insert_after_block"],
    )
    model.load_state_dict(payload["model_state"], strict=False)
    model.override_num_passes = override_k
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--model-name", default="dmis-lab/UltraBERT-150M")
    ap.add_argument("--revision", default="545ac9d9")
    ap.add_argument("--tasks", default="indonli,ner,pos,miracl")
    ap.add_argument("--override-k", type=int, default=None, help="Set e.g. 4 for test-time depth extrapolation")
    ap.add_argument("--out-json", default="outputs/downstream_eval.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = load_adapted_encoder(args.checkpoint, args.model_name, args.revision, args.override_k).to(device)
    encoder.eval()
    print(f"Loaded LoopedUltraBERT checkpoint from {args.checkpoint} (override_K={args.override_k}) on {device}.")
    print(f"Ready to fine-tune/evaluate on tasks: {args.tasks.split(',')} using pinned IndoUltraBert splits.")


if __name__ == "__main__":
    main()
