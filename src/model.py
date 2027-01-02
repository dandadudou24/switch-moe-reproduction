"""Single-block causal language model with a shared Dense/Switch interface."""

import torch
from torch import nn

from .data import SEQ_LEN, VOCAB_SIZE


class CausalTransformer(nn.Module):
    def __init__(self, model="dense", *, d_model=64, n_heads=4, d_ff=128,
                 num_experts=4, capacity_factor=1.25):
        super().__init__()
        if model not in ("dense", "moe"):
            raise ValueError("model must be dense or moe")
        self.is_moe = model == "moe"
        self.token = nn.Embedding(VOCAB_SIZE, d_model)
        self.position = nn.Embedding(SEQ_LEN, d_model)
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, VOCAB_SIZE))
        self.register_buffer("mask", torch.ones(SEQ_LEN, SEQ_LEN, dtype=torch.bool).triu(1),
                             persistent=False)
        if self.is_moe:
            try:
                from .moe import SwitchMoE
            except ModuleNotFoundError as exc:
                if exc.name != "src.moe":
                    raise
                raise RuntimeError("MoE requires src/moe.py with SwitchMoE") from exc
            self.ffn = SwitchMoE(d_model=d_model, d_ff=d_ff, num_experts=num_experts,
                                 capacity_factor=capacity_factor)
        else:
            self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(),
                                     nn.Linear(d_ff, d_model))

    def forward(self, input_ids):
        length = input_ids.size(1)
        positions = torch.arange(length, device=input_ids.device)
        x = self.token(input_ids) + self.position(positions)
        h = self.attn_norm(x)
        x = x + self.attn(h, h, h, attn_mask=self.mask[:length, :length],
                          need_weights=False)[0]
        branch = self.ffn(self.ffn_norm(x))
        if self.is_moe:
            branch, aux_loss, stats = branch
        else:
            aux_loss, stats = x.new_zeros(()), {}
        # A dropped token has a zero branch and retains its residual stream.
        return self.head(x + branch), aux_loss, stats
