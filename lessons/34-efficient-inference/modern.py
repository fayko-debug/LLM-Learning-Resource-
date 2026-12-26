"""The modern design built in lesson 29, saved as a module so later lessons can import it."""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModernConfig:
    vocab: int = 49152
    layers: int = 30
    heads: int = 9
    groups: int = 3           # how many key and value heads
    dim: int = 576
    hidden: int = 1536
    theta: float = 100_000.0


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return self.weight * x / (x.pow(2).mean(dim=-1, keepdim=True) + self.eps).sqrt()


def rotate(x, positions, theta):
    """Rotate pairs of numbers in x (batch, heads, length, size) by an angle that depends on the position."""
    half = x.shape[-1] // 2
    speeds = theta ** (-torch.arange(half, device=x.device) / half)
    angles = positions[:, None] * speeds
    cos, sin = angles.cos(), angles.sin()
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1).to(x.dtype)


class GroupedAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads, self.groups, self.theta = config.heads, config.groups, config.theta
        self.size = config.dim // config.heads
        self.q_proj = nn.Linear(config.dim, config.heads * self.size, bias=False)
        self.k_proj = nn.Linear(config.dim, config.groups * self.size, bias=False)
        self.v_proj = nn.Linear(config.dim, config.groups * self.size, bias=False)
        self.o_proj = nn.Linear(config.dim, config.dim, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.heads, self.size).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.groups, self.size).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.groups, self.size).transpose(1, 2)

        positions = torch.arange(T, device=x.device)
        q, k = rotate(q, positions, self.theta), rotate(k, positions, self.theta)

        shared_by = self.heads // self.groups
        k, v = k.repeat_interleave(shared_by, dim=1), v.repeat_interleave(shared_by, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class ModernBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = RMSNorm(config.dim)
        self.self_attn = GroupedAttention(config)
        self.post_attention_layernorm = RMSNorm(config.dim)
        self.mlp = SwiGLU(config.dim, config.hidden)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class ModernGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab, config.dim)
        self.layers = nn.ModuleList([ModernBlock(config) for _ in range(config.layers)])
        self.norm = RMSNorm(config.dim)

    def forward(self, ids):
        x = self.embed_tokens(ids)
        for block in self.layers:
            x = block(x)
        return self.norm(x) @ self.embed_tokens.weight.T      # the same table as at the input
