"""Traceable CPT training setup: width-scaled decoupled AdamW parameter groups & warmup control."""

from typing import Any, Dict, List


def build_width_scaled_param_groups(
    backbone_params: List[Any],
    module_named_params: List[tuple],
    width: int,
    base_lr: float = 5e-5,
    lr_at_256: float = 2e-4,
    gate_lr: float = 5e-4,
    weight_decay: float = 0.1,
) -> List[Dict[str, Any]]:
    """Separate backbone, width-scaled module matrices, and zero-WD scalar gates/RMSNorm gains."""
    mod_lr = lr_at_256 * (256.0 / float(width)) if width > 0 else base_lr
    mod_decay, gate_nodecay = [], []
    for name, p in module_named_params:
        if "gate" in name or "norm" in name or p.ndim == 1:
            gate_nodecay.append(p)
        else:
            mod_decay.append(p)
    groups = [{"params": backbone_params, "lr": base_lr, "weight_decay": weight_decay, "name": "backbone"}]
    if mod_decay:
        groups.append({"params": mod_decay, "lr": mod_lr, "weight_decay": weight_decay, "name": "module_matrices"})
    if gate_nodecay:
        groups.append({"params": gate_nodecay, "lr": gate_lr, "weight_decay": 0.0, "name": "gates_and_norms"})
    return groups
