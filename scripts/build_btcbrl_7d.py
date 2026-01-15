"""
Constrói série BTC/BRL 7 dias/semana.

BTC/USD: CryptoDataDownload (inclui weekends)
USD/BRL: PTAX do BCB (seg-sex) + forward-fill para weekends

Output: dados_btcbrl_7d.csv (date, close, btcusd, usdbrl, is_weekend)
"""
import pandas as pd
import numpy as np

# ── BTC/USD ───────────────────────────────────────────────────────────
btc = pd.read_csv("btcusd_raw.csv", skiprows=1)
btc["date"] = pd.to_datetime(btc["date"]).dt.normalize()
btc = btc.sort_values("date").drop_duplicates(subset="date")
btc = btc.set_index("date")[["close"]].rename(columns={"close": "btcusd"})
btc["btcusd"] = pd.to_numeric(btc["btcusd"], errors="coerce")
btc = btc.dropna()

print(f"BTC/USD: {btc.index[0].date()} → {btc.index[-1].date()} ({len(btc)} dias)")
print(f"  Weekdays: {(btc.index.weekday < 5).sum()}")
print(f"  Weekends: {(btc.index.weekday >= 5).sum()}")

# ── USD/BRL (da série existente, extrair implicitamente) ──────────────
# A série dados_btcbrl.csv = btcusd × usdbrl, então:
# usdbrl = dados_btcbrl / btcusd (nos dias que ambos existem)
brl = pd.read_csv("dados_btcbrl.csv", parse_dates=["date"])
brl = brl.sort_values("date").drop_duplicates(subset="date")
brl = brl.set_index("date")[["close"]].rename(columns={"close": "btcbrl"})

# Merge para extrair câmbio implícito
merged = brl.join(btc, how="inner")
merged["usdbrl"] = merged["btcbrl"] / merged["btcusd"]

# Sanity check
print(f"\nUSD/BRL implícito:")
print(f"  Dias com ambos: {len(merged)}")
print(f"  Câmbio min: {merged['usdbrl'].min():.2f}")
print(f"  Câmbio max: {merged['usdbrl'].max():.2f}")
print(f"  Câmbio atual: {merged['usdbrl'].iloc[-1]:.2f}")

# ── Monta série USD/BRL com forward-fill para weekends ────────────────
# Cria calendário completo
date_range = pd.date_range(
    start=max(btc.index[0], brl.index[0]),
    end=min(btc.index[-1], brl.index[-1]),
    freq="D"
)

usdbrl_full = merged["usdbrl"].reindex(date_range).ffill()
print(f"\nUSD/BRL full (com ffill): {len(usdbrl_full)} dias")
print(f"  NaN restantes: {usdbrl_full.isna().sum()}")

# ── Monta BTC/BRL 7d ─────────────────────────────────────────────────
btcusd_aligned = btc["btcusd"].reindex(date_range)

# BTC/BRL = BTC/USD × USD/BRL
btcbrl_7d = btcusd_aligned * usdbrl_full

# Monta output
output = pd.DataFrame({
    "date": date_range,
    "close": btcbrl_7d.values,
    "btcusd": btcusd_aligned.values,
    "usdbrl": usdbrl_full.values,
    "is_weekend": (date_range.weekday >= 5).astype(int),
    "weekday_name": date_range.strftime("%A"),
})

output = output.dropna(subset=["close"])

print(f"\nBTC/BRL 7d final:")
print(f"  Período: {output['date'].iloc[0].date()} → {output['date'].iloc[-1].date()}")
print(f"  Total dias: {len(output)}")
print(f"  Weekdays: {(output['is_weekend'] == 0).sum()}")
print(f"  Weekends: {(output['is_weekend'] == 1).sum()}")
print(f"  % weekends: {(output['is_weekend'] == 1).sum() / len(output) * 100:.1f}%")

# Verifica continuidade
gaps = output["date"].diff().dt.days
big_gaps = gaps[gaps > 1]
if len(big_gaps) > 0:
    print(f"\n  GAPS > 1 dia: {len(big_gaps)}")
    for idx, gap in big_gaps.head(10).items():
        print(f"    {output['date'].iloc[idx-1].date()} → {output['date'].iloc[idx].date()} ({int(gap)}d)")
else:
    print(f"\n  Sem gaps — série contínua")

# Compara com série original (sanity check)
original = brl.reset_index()
original.columns = ["date", "close_original"]
compare = output.merge(original, on="date", how="inner")
diff = (compare["close"] - compare["close_original"]).abs() / compare["close_original"] * 100
print(f"\nSanity check vs série original:")
print(f"  Dias comparados: {len(compare)}")
print(f"  Diferença média: {diff.mean():.4f}%")
print(f"  Diferença max: {diff.max():.4f}%")

# Salva
output_csv = output[["date", "close", "btcusd", "usdbrl", "is_weekend"]].copy()
output_csv["date"] = output_csv["date"].dt.strftime("%Y-%m-%d")
output_csv.to_csv("dados_btcbrl_7d.csv", index=False)
print(f"\nSalvo: dados_btcbrl_7d.csv")

# ── Preview por dia da semana ─────────────────────────────────────────
print(f"\nPreview — dias por dia da semana:")
for day in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]:
    n = (output["weekday_name"] == day).sum()
    print(f"  {day:<12} {n:>5}")
