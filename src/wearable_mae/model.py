"""BERT-style masked autoencoder over hourly tokens (one token = 19 channels + 19 missing flags for one hour)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .data import HOURS, N_CH


class HourMAE(nn.Module):
    def __init__(self, d=256, layers=6, heads=8, n_days=7, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(2 * N_CH, d)
        self.mask_tok = nn.Parameter(torch.zeros(d))
        self.hour = nn.Embedding(HOURS, d)
        self.day = nn.Embedding(n_days, d)  # position of day inside the window
        self.dow = nn.Embedding(7, d)
        enc = nn.TransformerEncoderLayer(
            d,
            heads,
            4 * d,
            dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_CH)
        nn.init.normal_(self.mask_tok, std=0.02)

    def embed(self, x, miss, dow, hide=None):
        T = x.shape[1]
        h = self.proj(torch.cat([x * (1 - miss), miss], -1))
        if hide is not None:
            h = torch.where(hide[..., None], self.mask_tok.expand_as(h), h)
        t = torch.arange(T, device=x.device)
        return h + self.hour(t % HOURS) + self.day(t // HOURS) + self.dow(dow)

    def forward(self, x, miss, dow, hide=None):
        """Returns per-token hidden states (B,T,d) and reconstruction (B,T,19)."""
        z = self.norm(self.enc(self.embed(x, miss, dow, hide)))
        return z, self.head(z)

    def loss(self, x, miss, dow, mask_ratio=0.7):
        """MSE on hidden tokens, counting only entries that were really recorded."""
        hide = torch.rand(x.shape[:2], device=x.device) < mask_ratio
        _, rec = self.forward(x, miss, dow, hide)
        w = (1 - miss) * hide[..., None]
        return (F.mse_loss(rec, x, reduction="none") * w).sum() / w.sum().clamp(min=1)
