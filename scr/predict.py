import torch
import numpy as np
import pandas as pd

from config import (DATA_PATH, CKPT_DIR, LOOKBACK, HORIZON, DECOMP,
                    STL_PERIOD, EMD_MAX_IMF, HIDDEN, N_LAYERS, N_HEADS, DROPOUT)
from src.preprocessing import load_f107, to_monthly, smooth, get_components
from src.model import LSTMAttentionForecaster

def forecast(years=5):
    series = to_monthly(smooth(load_f107(DATA_PATH), window=13)).dropna()
    comps = get_components(series, DECOMP, STL_PERIOD, EMD_MAX_IMF)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    horizon = min(HORIZON, years * 12)
    total = np.zeros(horizon)
    future_idx = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1),
                               periods=horizon, freq="MS")

    for name, comp in comps.items():
        ckpt = torch.load(CKPT_DIR / f"{name}.pt", map_location=device, weights_only=False)
        model = LSTMAttentionForecaster(1, HIDDEN, N_LAYERS, N_HEADS,
                                        ckpt["horizon"], DROPOUT).to(device)
        model.load_state_dict(ckpt["state"])
        model.eval()

        x_n = (comp.values - ckpt["mu"]) / ckpt["sd"]
        window = torch.tensor(x_n[-LOOKBACK:][None, :, None],
                              dtype=torch.float32, device=device)
        with torch.no_grad():
            pred = model(window).cpu().numpy()[0][:horizon]
        pred = pred * ckpt["sd"] + ckpt["mu"]
        total += pred

    return pd.Series(total, index=future_idx, name="f107_forecast")

if __name__ == "__main__":
    fc = forecast(years=5)
    print(fc.head(12).round(1))
    fc.to_csv(CKPT_DIR / "forecast_longterm.csv")
