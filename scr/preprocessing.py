import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

def load_f107(path):
    """Ожидается CSV с колонками: date,f107. Дата — первый день месяца."""
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    df = df[~df.index.duplicated(keep="first")].sort_index()
    s = df["f107"].astype(float)
    # заполнение пропусков: сначала интерполяция, потом просто прежнее значение
    s = s.interpolate(limit_direction="both")
    return s

def to_monthly(series):
    return series.resample("MS").mean()

def smooth(series, window=13):
    """13-месячная гауссова средняя — стандарт для солнечных индексов."""
    return series.rolling(window, center=True, win_type="gaussian",
                          min_periods=window // 2).mean(std=window / 6)

def decompose_stl(series, period=132):
    """Тренд + 11-летний цикл + остаток. Сумма компонент равна исходному ряду."""
    stl = STL(series.values, period=period, robust=True)
    res = stl.fit()
    return {
        "trend": pd.Series(res.trend, index=series.index),
        "cycle": pd.Series(res.seasonal, index=series.index),
        "resid": pd.Series(res.resid, index=series.index),
    }

def decompose_emd(series, max_imf=6):
    """EMD: K IMF-компонент + остаток. Требует пакет PyEMD."""
    from PyEMD import EMD
    imfs = EMD().emd(series.values, max_imf=max_imf)
    comps = {}
    for k, imf in enumerate(imfs):
        comps[f"imf{k}"] = pd.Series(imf, index=series.index)
    residual = series.values - imfs.sum(axis=0)
    comps["resid"] = pd.Series(residual, index=series.index)
    return comps

def get_components(series, decomp="stl", period=132, max_imf=6):
    if decomp == "stl":
        return decompose_stl(series, period)
    return decompose_emd(series, max_imf)
