import numpy as np, pandas as pd, torch
from config import (DATA_PATH, CKPT_DIR, LOOKBACK, HORIZON, DECOMP,
                    STL_PERIOD, EMD_MAX_IMF, HIDDEN, N_LAYERS, N_HEADS, DROPOUT)
from src.preprocessing import get_components, to_monthly, smooth, load_f107
from src.model import LSTMAttentionForecaster

HORIZONS = [6, 12, 24, 60]
STEP = 12          # сдвиг точки отсчёта
CYC = 132

def load_models(device):
    models = {}
    for ckpt_path in sorted(CKPT_DIR.glob("*.pt")):
        name = ckpt_path.stem
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        m = LSTMAttentionForecaster(1, HIDDEN, N_LAYERS, N_HEADS,
                                    ckpt["horizon"], DROPOUT).to(device)
        m.load_state_dict(ckpt["state"]); m.eval()
        models[name] = (m, ckpt)
    return models

def model_forecast(models, comps, series_index, t0, horizon, device):
    """Прогноз от точки t0 суммой компонент. Декомпозиция - только по данным до t0!"""
    preds = np.zeros(horizon)
    future_idx = series_index[t0+1 : t0+1+horizon]
    for name, comp in comps.items():
        comp_train = comp.iloc[:t0+1]
        mu, sd = comp_train.mean(), max(comp_train.std(), 1e-6)
        # декомпозиция заново на доступном прошлом - устраняем утечку из будущего
        comps_past = get_components(comp_train, DECOMP, STL_PERIOD, EMD_MAX_IMF)[name]
        x_n = (comps_past.values - mu) / sd
        m, ckpt = models[name]
        win = torch.tensor(x_n[-LOOKBACK:][None, :, None],
                           dtype=torch.float32, device=device)
        with torch.no_grad():
            p = m(win).cpu().numpy()[0][:horizon]
        preds += p * sd + mu
    return preds, future_idx

def metrics(y_true, y_pred):
    e = y_true - y_pred
    return dict(RMSE=np.sqrt(np.mean(e**2)), MAE=np.mean(np.abs(e)),
                R=np.corrcoef(y_true, y_pred)[0, 1])

def evaluate():
    series = pd.read_csv(DATA_PATH, parse_dates=["date"], index_col="date")["f107"]
    series = series.iloc[:-1] if series.index[-1].month == 12 else series
    y = series.values; n = len(y)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = load_models(device)
    comps = get_components(series, DECOMP, STL_PERIOD, EMD_MAX_IMF)
    comps = {k: v for k, v in comps.items() if k in models}  # оставляем только те, для которых есть чекпоинты
    rows = {h: [] for h in HORIZONS}
    for t0 in range(LOOKBACK, n - max(HORIZONS) - 1, STEP):
        pred, fidx = model_forecast(models, comps, series.index, t0, max(HORIZONS), device)
        for h in HORIZONS:
            rows[h].append(metrics(y[t0+1:t0+1+h], pred[:h]))

    table = pd.DataFrame({h: pd.DataFrame(v).mean() for h, v in rows.items()}).T
    # skill score относительно persistence и фазовой климатологии
    base = {6: 16.0, 12: 20.8, 24: 30.2, 60: 55.6}          # persistence RMSE
    clim = {6: 28.8, 12: 29.1, 24: 31.6, 60: 37.5}          # климатология RMSE
    table["SS_persist"] = 1 - table.RMSE / pd.Series(base)
    table["SS_clim"]    = 1 - table.RMSE / pd.Series(clim)
    print(table.round(2))
    table.to_csv(CKPT_DIR / "evaluation.csv")

if __name__ == "__main__":
    evaluate()
