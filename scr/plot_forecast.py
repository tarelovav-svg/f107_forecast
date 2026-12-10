import matplotlib.pyplot as plt
from config import DATA_PATH, CKPT_DIR
from src.preprocessing import load_f107, to_monthly, smooth
from src.predict import forecast

hist = to_monthly(smooth(load_f107(DATA_PATH), window=13)).dropna()
fc = forecast(years=5)

plt.figure(figsize=(12, 5))
plt.plot(hist.index, hist.values, label="F10.7 (13 мес. средняя)", lw=1)
plt.plot(fc.index, fc.values, "--", color="crimson", lw=2, label="Прогноз (сумма компонент)")
plt.fill_between(fc.index, fc.values - 25, fc.values + 25,
                 color="crimson", alpha=0.15, label="±25 sfu (типичный разброс)")
plt.legend(); plt.grid(alpha=0.3); plt.ylabel("sfu")
plt.title("Долгосрочный прогноз F10.7: декомпозиция + LSTM+attention")
plt.tight_layout()
plt.savefig(CKPT_DIR / "forecast.png", dpi=150)
plt.show()
