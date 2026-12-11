# -*- coding: utf-8 -*-
"""
Created on Mon Dec 07 08:43:35 2026

@author: Александр
"""
import torch
import torch.nn as nn

class LSTMAttentionForecaster(nn.Module):
    """
    LSTM-энкодер -> self-attention -> линейная голова.
    Модель предсказывает ПРИРАЩЕНИЕ относительно последнего наблюдения:
    pred[t] = x_last + delta[t], delta инициализируется нулями,
    поэтому старт модели == persistence.
    """
    def __init__(self, n_features=1, hidden=128, n_layers=2, n_heads=4,
                 horizon=60, dropout=0.1, max_len=512):
        super().__init__()
        self.horizon = horizon
        self.pos = nn.Embedding(max_len, hidden)
        self.lstm = nn.LSTM(n_features, hidden, num_layers=n_layers,
                            batch_first=True,
                            dropout=dropout if n_layers > 1 else 0.0)
        self.attn = nn.MultiheadAttention(hidden, n_heads, dropout=dropout,
                                          batch_first=True)
        self.norm1 = nn.LayerNorm(hidden)
        self.ff = nn.Sequential(nn.Linear(hidden, hidden * 2), nn.GELU(),
                                nn.Dropout(dropout),
                                nn.Linear(hidden * 2, hidden))
        self.norm2 = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, horizon)
        # нулевая инициализация: на старте delta == 0, т.е. модель == persistence
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        B, T, _ = x.shape
        h, _ = self.lstm(x)
        h = h + self.pos.weight[:T].unsqueeze(0)
        a, _ = self.attn(h, h, h, need_weights=False)
        h = self.norm1(h + a)                # residual attention
        h = self.norm2(h + self.ff(h))       # residual FFN

        delta = self.head(h[:, -1])          # (B, horizon)
        last = x[:, -1, :1]                  # (B, 1) — последнее значение ряда
        return last + delta                  # (B, horizon)
