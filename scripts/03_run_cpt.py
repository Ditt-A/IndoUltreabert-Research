#!/usr/bin/env python3
"""
End-to-end BF16 CPT runner for Looped-IndoUltraBERT (200M screening & 2.0B full-scale).
Implements width-scaled decoupled AdamW, Eq. (1) dual-rate WD loss, GateMonitor,
automatic 2-stage warmup fallback, and wall-clock/VRAM telemetry.
"""

import argparse, json, math, os, sys, time
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from looped_indoultrabert.models.ultrabert_wrapper import LoopedUltraBERTForDualRateMLM
from looped_indoultrabert.training.trainer import build_width_scaled_param_groups
from looped_indoultrabert.data.masking import sample_dual_rate_assignment
from looped_indoultrabert.diagnostics.gate_monitor import GateMonitor


def apply_random_mask_batch(batch_ids: torch.Tensor, rates: np.ndarray, mask_token_id: int, rng: np.random.Generator):
    labels = batch_ids.clone()
    corrupted = batch_ids.clone()
    B, L = batch_ids.shape
    for j in range(B):
        m = torch.tensor(rng.random(L) < float(rates[j]), device=batch_ids.device)
        labels[j, ~m] = -100
        corrupted[j, m] = mask_token_id
    return corrupted, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--base-config", default="configs/base_wd.yaml")
    ap.add_argument("--arms-config", default="configs/arms.yaml")
    ap.add_argument("--regime-config", default="configs/regimes/screening_200m.yaml")
    ap.add_argument("--data-npy", required=True, help="Packed (N, 512) uint32 training token file")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--insert-after-block", type=int, default=12)
    ap.add_argument("--peft-frozen-backbone", action="store_true")
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    with open(args.base_config) as f:
        base = yaml.safe_load(f)
    with open(args.arms_config) as f:
        arm_cfg = yaml.safe_load(f)["arms"][args.arm]
    with open(args.regime_config) as f:
        reg = yaml.safe_load(f)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(base["backbone"]["model_name"], revision=base["backbone"]["revision"])
    model = LoopedUltraBERTForDualRateMLM(
        model_name=base["backbone"]["model_name"],
        revision=base["backbone"]["revision"],
        arm_cfg=arm_cfg,
        insert_after_block=args.insert_after_block,
        alpha_init=float(base["optimizer"]["alpha_init"]),
        seed=args.seed,
    ).to(device)

    if args.peft_frozen_backbone:
        model.set_backbone_frozen(True)

    mod_named = list(model.branch.named_parameters()) if model.branch is not None else []
    param_groups = build_width_scaled_param_groups(
        backbone_params=list(model.backbone.parameters()) + list(model.high_rate_head.parameters()),
        module_named_params=mod_named,
        width=int(arm_cfg.get("width", 0)),
        base_lr=float(base["optimizer"]["base_lr"]),
        lr_at_256=float(base["optimizer"]["mod_lr_at_256"]),
        gate_lr=float(base["optimizer"]["gate_lr"]),
        weight_decay=float(base["optimizer"]["weight_decay"]),
    )
    opt = torch.optim.AdamW(param_groups)

    data = np.load(args.data_npy, mmap_mode="r")
    B_seq = int(reg["effective_batch_sequences"])
    L = int(base["backbone"]["max_seq_len"])
    total_steps = max(1, int(reg["eligible_tokens"]) // (B_seq * L))
    low_cnt = int(round(B_seq * 0.8))
    high_cnt = B_seq - low_cnt

    run_dir = os.path.join(args.out_dir, f"{args.arm}_{reg['name']}_b{args.insert_after_block}_s{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "metrics.jsonl")
    monitor = GateMonitor(threshold=float(base["optimizer"]["warmup_two_stage_threshold"]))
    two_stage_until = 0

    t0 = time.time()
    for step in range(1, total_steps + 1):
        # Cosine LR decay with 5% linear warmup
        warmup = max(1, int(0.05 * total_steps))
        mult = step / warmup if step <= warmup else 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
        for g in opt.param_groups:
            g["lr"] = g.get("initial_lr", g["lr"]) * mult
            g.setdefault("initial_lr", g["lr"] / max(mult, 1e-8))

        if two_stage_until > 0 and step == two_stage_until and not args.peft_frozen_backbone:
            model.set_backbone_frozen(False)

        idxs = rng.integers(0, len(data), size=B_seq)
        raw_ids = torch.tensor(np.array(data[idxs], dtype=np.int64), device=device)
        rates, head_ids = sample_dual_rate_assignment(B_seq, low_cnt, high_cnt, 0.05, 0.50, seed=args.seed + step)
        corrupted, labels = apply_random_mask_batch(raw_ids, rates, tokenizer.mask_token_id, rng)
        head_t = torch.tensor(head_ids, device=device)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            loss, stats = model.forward_dual_rate_loss(corrupted, torch.ones_like(corrupted), labels, head_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        monitor.log(stats)
        if step == 50 and two_stage_until == 0 and not args.peft_frozen_backbone and monitor.should_trigger_two_stage_warmup():
            model.set_backbone_frozen(True)
            two_stage_until = step + int(float(base["optimizer"]["warmup_freeze_fraction"]) * total_steps)

        if step % 50 == 0 or step == total_steps:
            rec = {"step": step, "tokens": step * B_seq * L, "loss": float(loss.item()), "elapsed_s": round(time.time() - t0, 2), "stats": stats}
            with open(log_path, "a") as lf:
                lf.write(json.dumps(rec) + "\n")

    torch.save({"model_state": model.state_dict(), "arm_cfg": arm_cfg, "insert_after_block": args.insert_after_block}, os.path.join(run_dir, "checkpoint.pt"))
    print("Saved checkpoint to", os.path.join(run_dir, "checkpoint.pt"))


if __name__ == "__main__":
    main()
