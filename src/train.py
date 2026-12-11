import copy
import torch
import torch.nn as nn
from src.model import LSTMAttentionForecaster
from torch.utils.data import DataLoader

from config import (DATA_PATH, CKPT_DIR, LOOKBACK, HORIZON, DECOMP,
                    STL_PERIOD, EMD_MAX_IMF, HIDDEN, N_LAYERS, N_HEADS,
                    DROPOUT, BATCH, EPOCHS, LR, PATIENCE, TRAIN_FRAC, VAL_FRAC)
from src.preprocessing import load_f107, to_monthly, smooth, get_components
from src.dataset import (make_windows, SolarWindowDataset,
                         ComponentScaler, split_indices)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")                         

def train_one_component(x, name):
    x_train_end = int(len(x) * TRAIN_FRAC)
    scaler = ComponentScaler(x[:x_train_end])
    x_n = scaler.transform(x)

    X, Y = make_windows(x_n, LOOKBACK, HORIZON)
    i_tr, i_va, i_te = split_indices(len(X), TRAIN_FRAC, VAL_FRAC)

    ds_tr = SolarWindowDataset(X[:i_tr], Y[:i_tr])
    ds_va = SolarWindowDataset(X[i_tr:i_va], Y[i_tr:i_va])
    dl_tr = DataLoader(ds_tr, batch_size=BATCH, shuffle=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=BATCH, shuffle=False)

    model = LSTMAttentionForecaster(1, HIDDEN, N_LAYERS, N_HEADS,
                                    HORIZON, DROPOUT).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    loss_fn = nn.MSELoss()

    best = float("inf"); best_state = None; bad = 0
    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            va_loss = sum(loss_fn(model(xb.to(DEVICE)), yb.to(DEVICE)).item() * len(xb)
                          for xb, yb in dl_va) / max(len(ds_va), 1)        
            #va_loss = sum(loss_fn(model(xb), yb).item() * len(xb)
             #             for xb, yb in dl_va) / max(len(ds_va), 1)
        sched.step(va_loss)
        if va_loss < best - 1e-5:
            best, best_state, bad = va_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    path = CKPT_DIR / f"{name}.pt"
    torch.save({"state": best_state or model.state_dict(),
                "mu": scaler.mu, "sd": scaler.sd,
                "lookback": LOOKBACK, "horizon": HORIZON}, path)
    print(f"[{name}] best val MSE (norm): {best:.4f} -> {path}")
    return model, scaler, best_state

def main():
    series = to_monthly(smooth(load_f107(DATA_PATH), window=13)).dropna()
    comps = get_components(series, DECOMP, STL_PERIOD, EMD_MAX_IMF)
    for name, comp in comps.items():
        train_one_component(comp.values, name)

if __name__ == "__main__":
    main()
