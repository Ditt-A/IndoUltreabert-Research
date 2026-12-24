#!/usr/bin/env python3
"""
Empirical verification of Eq. (2): measures R_feat*(d=256) vs R_seq(g=4) on real block-12
gradients G = dL/dH from an UltraBERT/IndoUltraBert checkpoint on held-out Indonesian text.
"""

import argparse, json, os, sys
import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from looped_indoultrabert.diagnostics.gradient_capture import compare_compression_axes
from looped_indoultrabert.models.ultrabert_wrapper import _locate_encoder_layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="dmis-lab/UltraBERT-150M")
    ap.add_argument("--revision", default="545ac9d9")
    ap.add_argument("--val-npy", required=True, help="Path to packed (N, 512) uint32 held-out token array")
    ap.add_argument("--num-seqs", type=int, default=64)
    ap.add_argument("--block", type=int, default=12)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--width-d", type=int, default=256)
    ap.add_argument("--out-json", default="outputs/gradient_diagnostic.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForMaskedLM.from_pretrained(args.checkpoint, revision=args.revision, trust_remote_code=True).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, revision=args.revision)
    model.eval()

    seqs = np.load(args.val_npy)[: args.num_seqs]
    layers = _locate_encoder_layers(model)
    captured = {}

    def fwd_hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h.retain_grad()
        captured["h"] = h

    handle = layers[args.block - 1].register_forward_hook(fwd_hook)
    results = []
    rng = np.random.default_rng(42)

    for idx in range(len(seqs)):
        ids = torch.tensor(seqs[idx : idx + 1].astype(np.int64), device=device)
        labels = ids.clone()
        mask = torch.tensor(rng.random(ids.shape) < 0.15, device=device)
        labels[~mask] = -100
        ids[mask] = tokenizer.mask_token_id

        model.zero_grad(set_to_none=True)
        out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels)
        out.loss.backward()

        G = captured["h"].grad[0].detach().float().cpu().numpy()
        results.append(compare_compression_axes(G, group_size=args.group_size, width_d=args.width_d))

    handle.remove()
    summary = {
        "checkpoint": args.checkpoint,
        "block": args.block,
        "num_seqs": len(results),
        "mean_r_seq_g": float(np.mean([r["r_seq_g"] for r in results])),
        "mean_r_feat_star": float(np.mean([r["r_feat_star"] for r in results])),
        "mean_advantage": float(np.mean([r["feature_minus_seq"] for r in results])),
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
