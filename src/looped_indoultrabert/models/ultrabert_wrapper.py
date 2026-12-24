"""
End-to-end PyTorch wrapper around dmis-lab/UltraBERT-150M (rev 545ac9d9)
that injects any of the 9 controlled recurrent/baseline branches after block 12
(or any chosen block for placement ablations) while keeping all 24 blocks intact.
"""

import os
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
from transformers import AutoModelForMaskedLM, AutoConfig

from looped_indoultrabert.modules.recurrence import SharedPrivateBottleneckRecurrence, NarrowSwiGLUBlock
from looped_indoultrabert.modules.baselines import UnsharedNarrowThreeLayer, TokenCompressedRecurrence


class WideSinglePassBranch(nn.Module):
    """Exact-cost (1.862 GMACs) single-pass w=512, SwiGLU f=832 residual control."""

    def __init__(self, d_model: int = 768, width: int = 512, swiglu_dim: int = 832, alpha_init: float = 0.02):
        super().__init__()
        self.proj_in = nn.Linear(d_model, width, bias=False)
        self.core = NarrowSwiGLUBlock(width=width, swiglu_dim=swiglu_dim)
        self.proj_out = nn.Linear(width, d_model, bias=False)
        self.gate_logit = nn.Parameter(torch.tensor(float(torch.atanh(torch.tensor(alpha_init)))))

    def forward(self, h0: torch.Tensor, attn_mask: Optional[torch.Tensor] = None, **kwargs):
        u = self.core.forward_increment(self.proj_in(h0), attn_mask=attn_mask)
        v = self.proj_out(u)
        scale = torch.clamp(h0.norm(dim=-1, keepdim=True) / (v.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
        alpha = torch.tanh(self.gate_logit)
        h = h0 + alpha * (v * scale)
        ratio = float((alpha.abs() * (v * scale).norm() / (h0.norm() + 1e-6)).detach().item())
        return h, {"alphas": [float(alpha.detach().item())], "update_ratios": [ratio]}


class FullWidthRecurrentBranch(nn.Module):
    """Full-width D=768, K=3 recurrent control (8.456 GMACs)."""

    def __init__(self, d_model: int = 768, swiglu_dim: int = 1024, passes: int = 3, alpha_init: float = 0.02):
        super().__init__()
        self.passes = passes
        self.core = NarrowSwiGLUBlock(width=d_model, swiglu_dim=swiglu_dim)
        init_a = float(torch.atanh(torch.tensor(passes * alpha_init)))
        self.gate_logits = nn.Parameter(torch.full((passes,), init_a))

    def forward(self, h0: torch.Tensor, attn_mask: Optional[torch.Tensor] = None, num_passes: Optional[int] = None, **kwargs):
        K = self.passes if num_passes is None else num_passes
        h = h0
        stats = {"alphas": [], "update_ratios": []}
        for k in range(K):
            k_idx = min(k, self.passes - 1)
            v = self.core.forward_increment(h, attn_mask=attn_mask)
            scale = torch.clamp(h.norm(dim=-1, keepdim=True) / (v.norm(dim=-1, keepdim=True) + 1e-6), max=1.0)
            alpha = torch.tanh(self.gate_logits[k_idx]) / float(self.passes)
            h_next = h + alpha * (v * scale)
            stats["alphas"].append(float(alpha.detach().item()))
            stats["update_ratios"].append(float((alpha.abs() * (v * scale).norm() / (h.norm() + 1e-6)).detach().item()))
            h = h_next
        return h, stats


def build_branch_module(arm_cfg: Dict, d_model: int = 768, alpha_init: float = 0.02, seed: int = 42) -> Optional[nn.Module]:
    t = arm_cfg["type"]
    if t == "none":
        return None
    if t in ("shared_private", "untied_independent", "fully_shared"):
        return SharedPrivateBottleneckRecurrence(
            d_model=d_model,
            width=int(arm_cfg["width"]),
            swiglu_dim=int(arm_cfg["swiglu_dim"]),
            shared_dim=int(arm_cfg["shared_dim"]),
            passes=int(arm_cfg["passes"]),
            alpha_init=alpha_init,
            mode=t,
            seed=seed,
        )
    if t == "unshared_narrow":
        return UnsharedNarrowThreeLayer(
            d_model=d_model,
            width=int(arm_cfg["width"]),
            swiglu_dim=int(arm_cfg["swiglu_dim"]),
            shared_dim=int(arm_cfg["shared_dim"]),
            passes=int(arm_cfg["passes"]),
            alpha_init=alpha_init,
            seed=seed,
        )
    if t == "single_pass":
        return WideSinglePassBranch(
            d_model=d_model,
            width=int(arm_cfg["width"]),
            swiglu_dim=int(arm_cfg["swiglu_dim"]),
            alpha_init=alpha_init,
        )
    if t == "full_width":
        return FullWidthRecurrentBranch(
            d_model=d_model,
            swiglu_dim=int(arm_cfg["swiglu_dim"]),
            passes=int(arm_cfg["passes"]),
            alpha_init=alpha_init,
        )
    if t == "token_compressed":
        return TokenCompressedRecurrence(
            d_model=d_model,
            swiglu_dim=int(arm_cfg["swiglu_dim"]),
            latent_slots=arm_cfg["latent_slots"],
            alpha_init=alpha_init,
        )
    raise ValueError(f"Unsupported arm type: {t}")


def _locate_encoder_layers(backbone: nn.Module) -> nn.ModuleList:
    """Locate the 24-layer ModuleList across HF BERT/ModernBERT/UltraBERT layouts."""
    candidates = [
        ("model", "layers"),
        ("encoder", "layer"),
        ("encoder", "layers"),
        ("bert", "encoder", "layer"),
        ("ultrabert", "encoder", "layers"),
    ]
    for path in candidates:
        obj = backbone
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, nn.ModuleList) and len(obj) >= 12:
            return obj
    raise AttributeError("Could not locate encoder ModuleList on backbone; inspect model structure.")


class LoopedUltraBERTForDualRateMLM(nn.Module):
    """
    UltraBERT-150M + plug-in recurrent branch after block `insert_after_block` (1-indexed, default 12),
    with dual-rate MLM heads (low-rate 5% and high-rate 50%) and exact Eq. (1) rate-balanced loss.
    """

    def __init__(
        self,
        model_name: str,
        revision: str,
        arm_cfg: Dict,
        insert_after_block: int = 12,
        alpha_init: float = 0.02,
        head_50_path: Optional[str] = None,
        seed: int = 42,
    ):
        super().__init__()
        self.backbone = AutoModelForMaskedLM.from_pretrained(
            model_name, revision=revision, trust_remote_code=True
        )
        d_model = int(self.backbone.config.hidden_size)
        self.insert_after_block = insert_after_block
        self.branch = build_branch_module(arm_cfg, d_model=d_model, alpha_init=alpha_init, seed=seed)
        self.last_branch_stats: Dict = {}
        self.override_num_passes: Optional[int] = None

        # Clone low-rate MLM head for high-rate (50%) head, then load official head_50%.pth if present
        import copy
        self.high_rate_head = copy.deepcopy(self.backbone.get_output_embeddings())
        if head_50_path and os.path.isfile(head_50_path):
            state = torch.load(head_50_path, map_location="cpu")
            self.high_rate_head.load_state_dict(state, strict=False)

        # Register forward hook after target block (1-indexed -> index insert_after_block - 1)
        if self.branch is not None:
            layers = _locate_encoder_layers(self.backbone)
            target_layer = layers[insert_after_block - 1]
            target_layer.register_forward_hook(self._branch_hook)

    def _branch_hook(self, module, inputs, output):
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        out = self.branch(h, num_passes=self.override_num_passes, return_stats=True) if isinstance(
            self.branch, (SharedPrivateBottleneckRecurrence, FullWidthRecurrentBranch, WideSinglePassBranch)
        ) else (self.branch(h), {})
        h_new, stats = out
        self.last_branch_stats = stats
        if is_tuple:
            return (h_new,) + output[1:]
        return h_new

    def set_backbone_frozen(self, frozen: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = not frozen

    def forward_dual_rate_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        head_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Compute Eq. (1) rate-balanced per-sequence normalized MLM loss on masked positions only.
        head_ids: (B,) with 0 = low-rate (5%), 1 = high-rate (50%).
        """
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden = outputs.hidden_states[-1]  # (B, L, D)
        low_head = self.backbone.get_output_embeddings()
        B = input_ids.size(0)
        seq_losses = []
        loss_fn = nn.CrossEntropyLoss(reduction="mean")

        for j in range(B):
            mask = labels[j] != -100
            if not mask.any():
                continue
            h_m = hidden[j, mask]  # (|M_j|, D)
            y_m = labels[j, mask]
            logits = self.high_rate_head(h_m) if int(head_ids[j].item()) == 1 else low_head(h_m)
            seq_losses.append(loss_fn(logits, y_m))

        loss = torch.stack(seq_losses).mean() if seq_losses else hidden.sum() * 0.0
        return loss, self.last_branch_stats
