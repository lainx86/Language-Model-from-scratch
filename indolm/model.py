import math

import torch
import torch.nn.functional as F
from torch import nn

from .data import CFG


class Block(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.a = nn.RMSNorm(d, eps=1e-5)
        self.b = nn.RMSNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 2 * f, bias=False)
        self.down = nn.Linear(f, d, bias=False)

    def forward(self, x, c, s, prev):
        B, T, D = x.shape
        q, k, v = (
            self.qkv(self.a(x))
            .reshape(B, T, 3, D // 64, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )

        def rotate(t):
            a, b = t.chunk(2, -1)
            return (t * c + torch.cat((-b, a), -1) * s).to(t.dtype)

        q, k = rotate(q), rotate(k)
        mask = None
        if prev is not None:
            k = torch.cat((prev[0], k), 2)
            v = torch.cat((prev[1], v), 2)
            mask = torch.ones(T, k.size(2), device=x.device, dtype=torch.bool).tril(
                k.size(2) - T
            )
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=prev is None
        )
        x = x + self.out(y.transpose(1, 2).reshape(B, T, D))
        gate, value = self.up(self.b(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * value), (k, v)


class LM(nn.Module):
    def __init__(self, name, vocab=8192):
        super().__init__()
        n, d, f = CFG["models"][name]
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, f) for _ in range(n))
        self.norm = nn.RMSNorm(d, eps=1e-5)
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.normal_(p, std=0.02)
        for block in self.blocks:
            for layer in (block.out, block.down):
                nn.init.normal_(layer.weight, std=0.02 / math.sqrt(2 * n))
        theta = torch.outer(
            torch.arange(CFG["context"]), 10000 ** (-torch.arange(32) / 32)
        ).repeat(1, 2)
        self.register_buffer("cos", theta.cos(), persistent=False)
        self.register_buffer("sin", theta.sin(), persistent=False)

    def forward(self, ids, cache=None):
        start = cache[0][0].size(2) if cache else 0
        end = start + ids.size(1)
        if end > len(self.cos):
            raise ValueError("Konteks terlalu panjang")
        x = self.emb(ids)
        result = []
        for i, block in enumerate(self.blocks):
            x, pair = block(
                x, self.cos[start:end], self.sin[start:end], cache[i] if cache else None
            )
            result.append(pair)
        return F.linear(self.norm(x), self.emb.weight), result
