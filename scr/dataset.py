import numpy as np
import torch
from torch.utils.data import Dataset

def make_windows(x, lookback, horizon):
    """x — 1D numpy. Возвращает (N, lookback, 1) и (N, horizon)."""
    X, Y = [], []
    for i in range(len(x) - lookback - horizon + 1):
        X.append(x[i:i + lookback])
        Y.append(x[i + lookback:i + lookback + horizon])
    return np.array(X)[..., None].astype(np.float32), np.array(Y).astype(np.float32)

class SolarWindowDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.from_numpy(X)
        self.Y = torch.from_numpy(Y)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        return self.X[i], self.Y[i]

class ComponentScaler:
    """Z-score, посчитанный ТОЛЬКО на train-части — иначе утечка данных."""
    def __init__(self, x_train):
        self.mu = float(np.nanmean(x_train))
        self.sd = float(np.nanstd(x_train)) or 1.0
    def transform(self, x):
        return (x - self.mu) / self.sd
    def inverse(self, x):
        return x * self.sd + self.mu

def split_indices(n, train_frac=0.8, val_frac=0.1):
    i_tr = int(n * train_frac)
    i_va = int(n * (train_frac + val_frac))
    return i_tr, i_va, n - i_va
