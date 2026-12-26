"""The GPT built in lesson 26, saved as a module so later lessons can import it."""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab: int = 65
    length: int = 128        # the longest text the model can read
    layers: int = 4
    heads: int = 4
    dim: int = 128
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.dropout = config.dropout
        self.to_qkv = nn.Linear(config.dim, 3 * config.dim, bias=False)
        self.project = nn.Linear(config.dim, config.dim, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (t.view(B, T, self.heads, C // self.heads).transpose(1, 2) for t in (q, k, v))
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.project(out.transpose(1, 2).reshape(B, T, C))


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.expand = nn.Linear(config.dim, 4 * config.dim)
        self.project = nn.Linear(4 * config.dim, config.dim)

    def forward(self, x):
        return self.project(F.gelu(self.expand(x)))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.dim)
        self.attention = CausalSelfAttention(config)
        self.norm2 = nn.LayerNorm(config.dim)
        self.feed_forward = FeedForward(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = x + self.dropout(self.attention(self.norm1(x)))
        x = x + self.dropout(self.feed_forward(self.norm2(x)))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token = nn.Embedding(config.vocab, config.dim)
        self.position = nn.Embedding(config.length, config.dim)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.dim)
        self.output = nn.Linear(config.dim, config.vocab, bias=False)
        self.output.weight = self.token.weight          # share one table for both jobs

        self.apply(self._start_weights)
        for name, p in self.named_parameters():
            if name.endswith("project.weight"):         # layers that add to the main path
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * config.layers))

    def _start_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, ids, targets=None):
        B, T = ids.shape
        assert T <= self.config.length, f"{T} tokens is more than the limit of {self.config.length}"
        x = self.token(ids) + self.position(torch.arange(T, device=ids.device))
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x)
        scores = self.output(self.norm(x))
        if targets is None:
            return scores
        return scores, F.cross_entropy(scores.flatten(0, 1), targets.flatten())

    @torch.no_grad()
    def generate(self, ids, count, temperature=1.0, top_k=None):
        self.eval()
        for _ in range(count):
            scores = self(ids[:, -self.config.length:])[:, -1] / temperature
            if top_k is not None:
                limit = scores.topk(top_k).values[:, [-1]]
                scores = scores.masked_fill(scores < limit, float("-inf"))
            next_id = torch.multinomial(scores.softmax(dim=-1), 1)
            ids = torch.cat([ids, next_id], dim=1)
        return ids
