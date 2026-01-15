"""
Correlacao On-Chain — Validacao Externa do modelo Stacker
"""
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sp_stats
from pathlib import Path

def phi(z): return 0.5 * (1 + math.erf(z / math.sqrt(2)))

def mult_cdf(z, alpha=0.25):
    tail = phi(z) if z <= 0 else 1 - phi(z)
    tail = max(tail, 0.001)
    raridade = (0.5 / tail) ** alpha
    return raridade if z <= 0 else 1 / raridade

print("=" * 70)
print("CORRELACAO ON-CHAIN — VALIDACAO EXTERNA")
print("=" * 70)
print()

cm = pd.read_csv("btc_coinmetrics.csv", parse_dates=["time"])
cm = cm.rename(columns={"time": "date"}).sort_values("date")
cm = cm[cm["date"] >= "2018-01-01"].set_index("date")

brl = pd.read_csv("dados_btcbrl.csv", parse_dates=["date"])
brl = brl.sort_values("date").drop_duplicates(subset="date").set_index("date")

cm["puell"] = cm["IssTotUSD"] / cm["IssTotUSD"].rolling(365, min_periods=300).mean()
cm["net_flow_ex"] = cm["FlowInExUSD"] - cm["FlowOutExUSD"]

janela = 200
closes = brl["close"].values
datas = brl.index
records = []
for i in range(janela, len(closes)):
    w = closes[i-janela:i]
    mm, sigma = np.mean(w), np.std(w, ddof=1)
    z = (closes[i] - mm) / sigma if sigma > 0 else 0.0
    records.append({"date": datas[i], "z": z,
                    "mult_015": mult_cdf(z, 0.15),
                    "mult_025": mult_cdf(z, 0.25),
                    "mult_040": mult_cdf(z, 0.40)})

stacker = pd.DataFrame(records).set_index("date")

df = stacker.join(cm[["CapMVRVCur", "puell", "PriceUSD",
                       "volume_reported_spot_usd_1d", "net_flow_ex",
                       "HashRate", "IssTotUSD"]], how="inner")
df = df.rename(columns={"CapMVRVCur": "mvrv", "volume_reported_spot_usd_1d": "volume_usd"})
df["log_volume"] = np.log10(df["volume_usd"].clip(lower=1))
df["net_flow_norm"] = df["net_flow_ex"] / df["volume_usd"].clip(lower=1)

print(f"Dados alinhados: {len(df)} dias")
print(f"Periodo: {df.index[0].date()} -> {df.index[-1].date()}")
print()

# Correlacoes
print("=" * 70)
print("CORRELACAO: mult_cdf vs indicadores on-chain")
print("=" * 70)
print()

indicadores = {"MVRV": "mvrv", "Puell Multiple": "puell",
               "Log Volume USD": "log_volume", "Net Exchange Flow (norm)": "net_flow_norm"}

for alpha_label, mult_col in [("a=0.15","mult_015"),("a=0.25","mult_025"),("a=0.40","mult_040")]:
    print(f"  {alpha_label}:")
    for nome, col in indicadores.items():
        valid = df[[mult_col, col]].dropna()
        if len(valid) < 50: continue
        r, p = sp_stats.pearsonr(valid[mult_col], valid[col])
        rho, p_s = sp_stats.spearmanr(valid[mult_col], valid[col])
        print(f"    {nome:<30} Pearson r={r:+.4f} (p={p:.2e})  Spearman rho={rho:+.4f} (p={p_s:.2e})  n={len(valid)}")
    print()

# MVRV regimes
print("=" * 70)
print("mult_cdf MEDIO POR REGIME MVRV")
print("=" * 70)
print()

bins = [0, 1.0, 1.5, 2.5, 10]
labels = ["MVRV < 1 (undervalued)", "MVRV 1-1.5 (fair)", "MVRV 1.5-2.5 (extended)", "MVRV > 2.5 (overheated)"]
df["mvrv_regime"] = pd.cut(df["mvrv"], bins=bins, labels=labels, right=False)

print(f"{'Regime MVRV':<30} {'Dias':>6} {'mult_025':>10} {'z_med':>8} {'Puell':>8}")
print("-" * 68)
for regime in labels:
    sub = df[df["mvrv_regime"] == regime]
    if len(sub) == 0: continue
    puell_m = sub["puell"].mean()
    print(f"{regime:<30} {len(sub):>6} {sub['mult_025'].mean():>10.4f} "
          f"{sub['z'].mean():>+8.3f} {puell_m:>8.2f}")

# Concentracao MVRV < 1
print()
print("=" * 70)
print("CONCENTRACAO DE CAPITAL EM MVRV < 1")
print("=" * 70)
print()

df["aporte_dca"] = 1.0
df["aporte_025"] = df["mult_025"]
df["aporte_040"] = df["mult_040"]
pct_dias = len(df[df["mvrv"]<1.0]) / len(df) * 100

for label, col in [("DCA","aporte_dca"),("a=0.25","aporte_025"),("a=0.40","aporte_040")]:
    total = df[col].sum()
    under = df.loc[df["mvrv"]<1.0, col].sum()
    print(f"  {label:<10} capital em MVRV < 1: {under/total*100:.1f}%  (dias: {pct_dias:.1f}%)")

# Concentracao Puell < 0.5
print()
print("=" * 70)
print("CONCENTRACAO DE CAPITAL EM PUELL < 0.5 (CAPITULACAO)")
print("=" * 70)
print()

pv = df.dropna(subset=["puell"])
pct_d_puell = len(pv[pv["puell"]<0.5]) / len(pv) * 100
for label, col in [("DCA","aporte_dca"),("a=0.25","aporte_025"),("a=0.40","aporte_040")]:
    total = pv[col].sum()
    low = pv.loc[pv["puell"]<0.5, col].sum()
    print(f"  {label:<10} capital em Puell < 0.5: {low/total*100:.1f}%  (dias: {pct_d_puell:.1f}%)")

# Rolling correlation
print()
roll_mvrv = df["mult_025"].rolling(90).corr(df["mvrv"])
roll_puell = df["mult_025"].rolling(90).corr(df["puell"])
print(f"Correlacao rolante 90d:")
print(f"  vs MVRV:  media={roll_mvrv.mean():+.4f}  std={roll_mvrv.std():.4f}")
print(f"  vs Puell: media={roll_puell.mean():+.4f}  std={roll_puell.std():.4f}")

# ── Graficos ──────────────────────────────────────────────────────────
print()
print("Gerando graficos...")

plt.rcParams.update({
    "figure.facecolor": "#0d1117", "axes.facecolor": "#0d1117",
    "axes.edgecolor": "#30363d", "axes.labelcolor": "#c9d1d9",
    "text.color": "#c9d1d9", "xtick.color": "#8b949e",
    "ytick.color": "#8b949e", "grid.color": "#21262d", "grid.alpha": 0.8,
    "legend.facecolor": "#161b22", "legend.edgecolor": "#30363d",
    "font.size": 10, "figure.dpi": 150,
})
outdir = Path("results_onchain")
outdir.mkdir(exist_ok=True)

# 1. Scatter mult vs MVRV
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for idx, (al, mc) in enumerate([("a=0.15","mult_015"),("a=0.25","mult_025"),("a=0.40","mult_040")]):
    ax = axes[idx]
    v = df[[mc, "mvrv"]].dropna()
    ax.scatter(v["mvrv"], v[mc], c=v.index.astype(np.int64)//10**9, cmap="viridis", alpha=0.4, s=8)
    ax.axhline(1.0, color="#f85149", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.axvline(1.0, color="#f0883e", linewidth=0.8, linestyle="--", alpha=0.5)
    r, _ = sp_stats.pearsonr(v[mc], v["mvrv"])
    ax.set_title(f"{al}  (r={r:+.3f})", fontweight="bold")
    ax.set_xlabel("MVRV"); ax.set_ylabel("mult_cdf"); ax.grid(True, alpha=0.3)
fig.suptitle("mult_cdf vs MVRV Ratio (cor = tempo)", fontsize=14, fontweight="bold")
fig.tight_layout(); fig.savefig(outdir / "onchain_01_scatter_mvrv.png", bbox_inches="tight"); plt.close(fig)

# 2. Timeseries
fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
ax = axes[0]
ax.plot(df.index, df["mult_025"], color="#3fb950", alpha=0.7, linewidth=0.8, label="mult_cdf a=0.25")
ax.axhline(1.0, color="#f85149", linewidth=0.5, linestyle="--", alpha=0.5)
ax.set_ylabel("mult_cdf"); ax.legend(fontsize=9, loc="upper right"); ax.grid(True, alpha=0.3)
ax.set_title("Serie temporal: mult_cdf vs indicadores on-chain", fontweight="bold", fontsize=13)

ax = axes[1]
ax.plot(df.index, df["mvrv"], color="#58a6ff", alpha=0.7, linewidth=0.8, label="MVRV")
ax.axhline(1.0, color="#f0883e", linewidth=0.8, linestyle="--", alpha=0.5, label="MVRV = 1")
ax.axhline(2.5, color="#f85149", linewidth=0.5, linestyle="--", alpha=0.5, label="MVRV = 2.5")
ax.fill_between(df.index, 0, df["mvrv"], where=df["mvrv"]<1.0, color="#3fb950", alpha=0.2, label="Undervalued")
ax.set_ylabel("MVRV"); ax.legend(fontsize=8, loc="upper right"); ax.grid(True, alpha=0.3)

ax = axes[2]
pd_data = df["puell"].dropna()
ax.plot(pd_data.index, pd_data.values, color="#bc8cff", alpha=0.7, linewidth=0.8, label="Puell Multiple")
ax.axhline(0.5, color="#f0883e", linewidth=0.8, linestyle="--", alpha=0.5, label="Puell = 0.5")
ax.fill_between(pd_data.index, 0, pd_data.values, where=pd_data.values<0.5, color="#3fb950", alpha=0.2)
ax.set_ylabel("Puell"); ax.legend(fontsize=8, loc="upper right"); ax.grid(True, alpha=0.3)
fig.tight_layout(); fig.savefig(outdir / "onchain_02_timeseries.png", bbox_inches="tight"); plt.close(fig)

# 3. Capital por regime MVRV
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(labels)); width = 0.25
for i, (lb, col) in enumerate([("DCA","aporte_dca"),("a=0.25","aporte_025"),("a=0.40","aporte_040")]):
    pcts = [df.loc[df["mvrv_regime"]==r, col].sum()/df[col].sum()*100 for r in labels]
    cores = ["#8b949e","#3fb950","#f0883e"][i]
    bars = ax.bar(x+i*width, pcts, width, label=lb, color=cores, alpha=0.85)
    for bar, pct in zip(bars, pcts):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3, f"{pct:.1f}%", ha="center", fontsize=8, color="#c9d1d9")
dias_pct = [len(df[df["mvrv_regime"]==r])/len(df)*100 for r in labels]
for i, pct in enumerate(dias_pct):
    ax.text(i+width, -3.0, f"({pct:.0f}% dias)", ha="center", fontsize=8, color="#8b949e")
ax.set_xticks(x+width); ax.set_xticklabels([r.split("(")[0].strip() for r in labels], fontsize=9)
ax.set_ylabel("% capital"); ax.set_title("Alocacao por regime MVRV", fontweight="bold", fontsize=13)
ax.legend(fontsize=9); ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(outdir / "onchain_03_capital_mvrv.png", bbox_inches="tight"); plt.close(fig)

# 4. Rolling corr
fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(roll_mvrv.index, roll_mvrv.values, color="#58a6ff", alpha=0.7, linewidth=1, label="vs MVRV")
ax.plot(roll_puell.index, roll_puell.values, color="#bc8cff", alpha=0.7, linewidth=1, label="vs Puell")
ax.axhline(0, color="#f85149", linewidth=0.8, linestyle="--", alpha=0.5)
ax.set_ylabel("Correlacao (Pearson, 90d)"); ax.set_title("Correlacao rolante mult_cdf vs on-chain", fontweight="bold")
ax.legend(fontsize=9); ax.grid(True, alpha=0.3); ax.set_ylim(-1, 1)
fig.tight_layout(); fig.savefig(outdir / "onchain_04_rolling_corr.png", bbox_inches="tight"); plt.close(fig)

# 5. Scatter vs Puell
fig, ax = plt.subplots(figsize=(8, 6))
v = df[["mult_025","puell"]].dropna()
ax.scatter(v["puell"], v["mult_025"], c=v.index.astype(np.int64)//10**9, cmap="viridis", alpha=0.4, s=8)
ax.axhline(1.0, color="#f85149", linewidth=0.8, linestyle="--", alpha=0.5)
ax.axvline(0.5, color="#f0883e", linewidth=0.8, linestyle="--", alpha=0.5)
r, _ = sp_stats.pearsonr(v["mult_025"], v["puell"])
ax.set_title(f"mult_cdf a=0.25 vs Puell (r={r:+.3f})", fontweight="bold")
ax.set_xlabel("Puell"); ax.set_ylabel("mult_cdf"); ax.grid(True, alpha=0.3)
fig.tight_layout(); fig.savefig(outdir / "onchain_05_scatter_puell.png", bbox_inches="tight"); plt.close(fig)

df.to_csv(outdir / "onchain_merged.csv")
print(f"\nResultados em {outdir}/")
