"""
Backtest 7 dias/semana — Janelas + Monday Effect
═══════════════════════════════════════════════════════════════════════

Roda sobre BTC/BRL 7d (inclui weekends).
Testa:
  1. Janelas consolidadas (diário, SMA-5, SMA-7, semanal, híbrido) 
  2. Monday effect: captura implícita do modelo por dia da semana
  3. Comparação BTC/1000 BRL por dia da semana

Protocolo: sem carry-over, sem dip, baseline limpo.
"""
import math
import sys
import calendar
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Modelo ────────────────────────────────────────────────────────────
def phi(z): return 0.5 * (1 + math.erf(z / math.sqrt(2)))

def mult_cdf(z, alpha=0.25):
    tail = phi(z) if z <= 0 else 1 - phi(z)
    tail = max(tail, 0.001)
    raridade = (0.5 / tail) ** alpha
    return raridade if z <= 0 else 1 / raridade

# ── Dados ─────────────────────────────────────────────────────────────
def carregar_7d(caminho="dados_btcbrl_7d.csv"):
    df = pd.read_csv(caminho, parse_dates=["date"])
    df = df.sort_values("date").drop_duplicates(subset="date").set_index("date")
    return df

# ── Z-scores ──────────────────────────────────────────────────────────
def preparar_series_z(precos, janela=200):
    closes = precos["close"]
    datas = precos.index
    n = len(closes)
    vals = closes.values
    series = {}

    # 1. Diário
    z = pd.Series(np.nan, index=datas)
    for i in range(janela, n):
        w = vals[i-janela:i]
        mm, sigma = np.mean(w), np.std(w, ddof=1)
        z.iloc[i] = (vals[i] - mm) / sigma if sigma > 0 else 0.0
    series["Diário (baseline)"] = z

    # 2. SMA-5
    sma5 = closes.rolling(5, min_periods=5).mean()
    z5 = pd.Series(np.nan, index=datas)
    sv = sma5.values
    for i in range(janela, n):
        if np.isnan(sv[i]): continue
        w = sv[max(0,i-janela):i]
        w = w[~np.isnan(w)]
        if len(w) < 50: continue
        mm, sigma = np.mean(w), np.std(w, ddof=1)
        z5.iloc[i] = (sv[i] - mm) / sigma if sigma > 0 else 0.0
    series["SMA-5"] = z5

    # 3. SMA-7
    sma7 = closes.rolling(7, min_periods=7).mean()
    z7 = pd.Series(np.nan, index=datas)
    sv7 = sma7.values
    for i in range(janela, n):
        if np.isnan(sv7[i]): continue
        w = sv7[max(0,i-janela):i]
        w = w[~np.isnan(w)]
        if len(w) < 50: continue
        mm, sigma = np.mean(w), np.std(w, ddof=1)
        z7.iloc[i] = (sv7[i] - mm) / sigma if sigma > 0 else 0.0
    series["SMA-7"] = z7

    # 4. Semanal (close domingo → z atualiza 1x/semana)
    weekly = closes.resample("W-SUN").last().dropna()
    jw = janela // 7  # ~28 semanas
    zw = pd.Series(np.nan, index=weekly.index)
    wv = weekly.values
    for i in range(jw, len(wv)):
        w = wv[i-jw:i]
        mm, sigma = np.mean(w), np.std(w, ddof=1)
        zw.iloc[i] = (wv[i] - mm) / sigma if sigma > 0 else 0.0
    series["Semanal (domingo)"] = zw.reindex(datas, method="ffill")

    # 5. Híbrido (close diário vs stats semanais)
    zh = pd.Series(np.nan, index=datas)
    wd = weekly.index
    for i in range(janela, n):
        dt = datas[i]
        avail = weekly.loc[weekly.index <= dt]
        if len(avail) < jw: continue
        w = avail.values[-jw:]
        mm, sigma = np.mean(w), np.std(w, ddof=1)
        zh.iloc[i] = (vals[i] - mm) / sigma if sigma > 0 else 0.0
    series["Híbrido (diário vs semanal)"] = zh

    return series

# ── Simulação ─────────────────────────────────────────────────────────
@dataclass
class DiaRes:
    data: object
    preco: float
    aporte: float
    btc: float
    z: float
    mult: float
    saldo: float
    weekday: int

@dataclass
class Resultado:
    nome: str
    alpha: float
    janela_tipo: str
    dias: list = field(default_factory=list)
    total_brl: float = 0.0
    total_btc: float = 0.0
    custo_medio: float = 0.0

def simular(precos, z_series, alpha, nome="", janela_tipo="", 
            orcamento=1500.0, custo=0.0025, warmup=200):
    closes = precos["close"]
    datas = precos.index
    n = len(closes)
    
    res = Resultado(nome=nome, alpha=alpha, janela_tipo=janela_tipo)
    total_brl = total_btc = 0.0
    saldo = orcamento
    gasto_mes = 0.0
    mes_atual = datas[warmup].month
    ano_atual = datas[warmup].year

    for i in range(warmup, n):
        dt = datas[i]
        preco = closes.iloc[i]
        dia, mes, ano = dt.day, dt.month, dt.year

        if mes != mes_atual or ano != ano_atual:
            saldo = min(saldo + orcamento, orcamento)
            gasto_mes = 0.0
            mes_atual, ano_atual = mes, ano

        dias_no_mes = calendar.monthrange(ano, mes)[1]
        dias_restantes = dias_no_mes - dia + 1
        saldo_orc = max(0.0, orcamento - gasto_mes)
        base = saldo_orc / dias_restantes if dias_restantes > 0 else 0

        z = z_series.iloc[i] if not np.isnan(z_series.iloc[i]) else 0.0
        mult = 1.0 if alpha == 0 else mult_cdf(z, alpha)

        aporte = max(0.0, min(base * mult, saldo))
        btc = aporte * (1 - custo) / preco if preco > 0 else 0

        total_brl += aporte
        total_btc += btc
        gasto_mes += aporte
        saldo -= aporte

        res.dias.append(DiaRes(
            data=dt, preco=preco, aporte=aporte, btc=btc,
            z=z, mult=mult, saldo=saldo, weekday=dt.weekday()
        ))

    res.total_brl = total_brl
    res.total_btc = total_btc
    res.custo_medio = total_brl / total_btc if total_btc > 0 else 0
    return res

# ── Visualizações ─────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d1117", "axes.facecolor": "#0d1117",
    "axes.edgecolor": "#30363d", "axes.labelcolor": "#c9d1d9",
    "text.color": "#c9d1d9", "xtick.color": "#8b949e",
    "ytick.color": "#8b949e", "grid.color": "#21262d", "grid.alpha": 0.8,
    "legend.facecolor": "#161b22", "legend.edgecolor": "#30363d",
    "font.size": 10, "figure.dpi": 150,
})

CORES_J = {
    "Diário (baseline)": "#3fb950", "SMA-5": "#58a6ff",
    "SMA-7": "#bc8cff", "Semanal (domingo)": "#f0883e",
    "Híbrido (diário vs semanal)": "#f778ba",
}

DAY_NAMES = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]
DAY_FULL = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]

def plot_monday_7d(aporte_df, outdir, total_capital, total_btc):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    by_day = aporte_df.groupby("weekday").agg(
        aporte_total=("aporte","sum"), btc_total=("btc","sum"),
        mult_mean=("mult","mean"), z_mean=("z","mean"),
        count=("aporte","count"),
    )

    # 1. % Capital por dia
    ax = axes[0,0]
    pcts = by_day["aporte_total"] / total_capital * 100
    cores = ["#f0883e" if i == 0 else "#3fb950" if i >= 5 else "#58a6ff" for i in range(7)]
    bars = ax.bar(range(7), pcts.values, color=cores, alpha=0.85)
    ax.axhline(100/7, color="#f85149", linewidth=0.8, linestyle="--", alpha=0.5,
               label=f"Uniforme ({100/7:.1f}%)")
    ax.set_xticks(range(7)); ax.set_xticklabels(DAY_NAMES)
    ax.set_title("% Capital alocado por dia (α=0.25)", fontweight="bold")
    ax.set_ylabel("% capital"); ax.legend(fontsize=9); ax.grid(True, axis="y", alpha=0.3)
    for bar, pct in zip(bars, pcts.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                f"{pct:.1f}%", ha="center", fontsize=9, color="#c9d1d9")

    # 2. % BTC por dia
    ax = axes[0,1]
    pcts_btc = by_day["btc_total"] / total_btc * 100
    bars = ax.bar(range(7), pcts_btc.values, color=cores, alpha=0.85)
    ax.axhline(100/7, color="#f85149", linewidth=0.8, linestyle="--", alpha=0.5,
               label=f"Uniforme ({100/7:.1f}%)")
    ax.set_xticks(range(7)); ax.set_xticklabels(DAY_NAMES)
    ax.set_title("% BTC acumulado por dia (α=0.25)", fontweight="bold")
    ax.set_ylabel("% BTC"); ax.legend(fontsize=9); ax.grid(True, axis="y", alpha=0.3)
    for bar, pct in zip(bars, pcts_btc.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                f"{pct:.1f}%", ha="center", fontsize=9, color="#c9d1d9")

    # 3. Mult médio por dia (3 alphas)
    ax = axes[1,0]
    ax.set_title("Multiplicador médio por dia da semana", fontweight="bold")
    # Será preenchido no main

    # 4. Z-score médio + % dias z<-1
    ax = axes[1,1]
    z_means = aporte_df.groupby("weekday")["z"].mean()
    pct_tail = []
    for d in range(7):
        dd = aporte_df[aporte_df["weekday"]==d]
        pct_tail.append((dd["z"]<-1).sum()/len(dd)*100 if len(dd)>0 else 0)
    
    x = np.arange(7)
    w = 0.35
    bars1 = ax.bar(x-w/2, z_means.values, w, color="#58a6ff", alpha=0.7, label="Z médio")
    ax2 = ax.twinx()
    bars2 = ax2.bar(x+w/2, pct_tail, w, color="#f0883e", alpha=0.7, label="% z<-1")
    ax.set_xticks(range(7)); ax.set_xticklabels(DAY_NAMES)
    ax.set_title("Z-score médio + % eventos de cauda", fontweight="bold")
    ax.set_ylabel("Z médio", color="#58a6ff")
    ax2.set_ylabel("% z<-1", color="#f0883e")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labels1+labels2, fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Monday Effect — Série 7d (com weekends) — Captura implícita α=0.25",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(outdir / "7d_monday_effect.png", bbox_inches="tight")
    plt.close(fig)


def plot_delta_comparativo_7d(todos, outdir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    alphas = [0.15, 0.25, 0.40]

    for idx, alpha in enumerate(alphas):
        ax = axes[idx]
        janelas, deltas, cores = [], [], []
        for jt, ress in todos.items():
            dca = [r for r in ress if r.alpha==0][0]
            st = [r for r in ress if r.alpha==alpha][0]
            delta = ((dca.custo_medio / st.custo_medio) - 1) * 100
            janelas.append(jt); deltas.append(delta)
            cores.append(CORES_J.get(jt, "#c9d1d9"))
        bars = ax.barh(janelas, deltas, color=cores, alpha=0.85, height=0.6)
        ax.set_title(f"α = {alpha}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Δ vs DCA (%)")
        ax.axvline(0, color="#f85149", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.grid(True, axis="x", alpha=0.3)
        for bar, d in zip(bars, deltas):
            ax.text(bar.get_width()+0.05, bar.get_y()+bar.get_height()/2,
                    f"{d:+.2f}%", va="center", fontsize=9,
                    color="#3fb950" if d>0 else "#f85149")

    fig.suptitle("Vantagem vs DCA — Série 7d (com weekends)",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / "7d_delta_comparativo.png", bbox_inches="tight")
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────
def main():
    precos = carregar_7d()
    outdir = Path("results_7d")
    outdir.mkdir(exist_ok=True)

    print("=" * 70)
    print("BACKTEST 7D — JANELAS + MONDAY EFFECT (COM WEEKENDS)")
    print("=" * 70)
    print(f"Período:  {precos.index[0].date()} → {precos.index[-1].date()}")
    print(f"Dias:     {len(precos)} (weekdays: {(precos.index.weekday<5).sum()}, "
          f"weekends: {(precos.index.weekday>=5).sum()})")
    print(f"Orçamento: R$ 1.500/mês | Custo: 0,25% | Janela: 200d")
    print()

    # ── Z-scores ──────────────────────────────────────────────────────
    print("[1/4] Calculando z-scores...")
    series_z = preparar_series_z(precos)
    for nome, zs in series_z.items():
        v = zs.dropna()
        print(f"  {nome:<35} n={len(v):>5}  z_mean={v.mean():+.3f}  z_std={v.std():.3f}")
    print()

    # ── Simulações ────────────────────────────────────────────────────
    print("[2/4] Simulando...")
    alphas = [0, 0.15, 0.25, 0.40]
    todos = {}
    todas_metricas = []

    for jt, zs in series_z.items():
        ress = []
        custo_dca = None
        for a in alphas:
            label = "DCA puro" if a==0 else f"Stacker α={a:.2f}"
            r = simular(precos, zs, alpha=a, nome=f"{label} [{jt}]", janela_tipo=jt)
            ress.append(r)
            if a == 0: custo_dca = r.custo_medio
        todos[jt] = ress

        for r in ress:
            delta = ((custo_dca / r.custo_medio) - 1) * 100 if r.custo_medio > 0 else 0
            btc1k = r.total_btc / r.total_brl * 1000 if r.total_brl > 0 else 0
            todas_metricas.append({
                "janela": r.janela_tipo, "alpha": r.alpha,
                "capital": r.total_brl, "btc": r.total_btc,
                "custo_medio": r.custo_medio, "delta": delta,
                "btc_1k": btc1k, "n_dias": len(r.dias),
            })

    # ── Tabela janelas ────────────────────────────────────────────────
    print()
    print("═" * 90)
    print("JANELAS — Δ vs DCA (%) — SÉRIE 7D")
    print("═" * 90)
    print()
    print(f"{'Janela':<35} {'α=0.15':>10} {'α=0.25':>10} {'α=0.40':>10}")
    print("─" * 70)
    for jt in series_z.keys():
        ds = {}
        for m in todas_metricas:
            if m["janela"]==jt and m["alpha"]>0:
                ds[m["alpha"]] = m["delta"]
        print(f"{jt:<35} {ds.get(0.15,0):>+9.2f}% {ds.get(0.25,0):>+9.2f}% {ds.get(0.40,0):>+9.2f}%")

    # ── Monday effect (α=0.25, baseline diário) ──────────────────────
    print()
    print("═" * 100)
    print("MONDAY EFFECT — CAPTURA IMPLÍCITA (α=0.25, z diário, 7d)")
    print("═" * 100)
    print()

    stacker = [r for r in todos["Diário (baseline)"] if r.alpha==0.25][0]
    dca = [r for r in todos["Diário (baseline)"] if r.alpha==0][0]

    records = []
    for d in stacker.dias:
        records.append({"weekday": d.weekday, "aporte": d.aporte,
                        "btc": d.btc, "mult": d.mult, "z": d.z,
                        "preco": d.preco})
    adf = pd.DataFrame(records)

    dca_records = []
    for d in dca.dias:
        dca_records.append({"weekday": d.weekday, "aporte": d.aporte,
                            "btc": d.btc, "preco": d.preco})
    dca_df = pd.DataFrame(dca_records)

    total_cap = adf["aporte"].sum()
    total_btc = adf["btc"].sum()
    dca_total_cap = dca_df["aporte"].sum()
    dca_total_btc = dca_df["btc"].sum()

    print(f"{'Dia':<12} {'Capital':>10} {'%Cap':>7} {'BTC':>12} {'%BTC':>7} "
          f"{'Mult méd':>10} {'Z méd':>8} {'%z<-1':>7} {'%z<-2':>7} {'n':>5}")
    print("─" * 100)
    for wd in range(7):
        sub = adf[adf["weekday"]==wd]
        cap = sub["aporte"].sum()
        btc = sub["btc"].sum()
        n = len(sub)
        pct_cap = cap/total_cap*100
        pct_btc = btc/total_btc*100
        mult_m = sub["mult"].mean()
        z_m = sub["z"].mean()
        pct_z1 = (sub["z"]<-1).sum()/n*100 if n>0 else 0
        pct_z2 = (sub["z"]<-2).sum()/n*100 if n>0 else 0
        print(f"{DAY_FULL[wd]:<12} {cap:>10,.0f} {pct_cap:>6.1f}% {btc:>12.6f} {pct_btc:>6.1f}% "
              f"{mult_m:>10.4f} {z_m:>+8.3f} {pct_z1:>6.1f}% {pct_z2:>6.1f}% {n:>5}")

    # ── DCA por dia da semana (controle) ──────────────────────────────
    print()
    print("Controle — DCA puro por dia da semana:")
    print(f"{'Dia':<12} {'Capital':>10} {'%Cap':>7} {'BTC':>12} {'%BTC':>7} {'n':>5}")
    print("─" * 55)
    for wd in range(7):
        sub = dca_df[dca_df["weekday"]==wd]
        cap = sub["aporte"].sum()
        btc = sub["btc"].sum()
        n = len(sub)
        pct_cap = cap/dca_total_cap*100
        pct_btc = btc/dca_total_btc*100
        print(f"{DAY_FULL[wd]:<12} {cap:>10,.0f} {pct_cap:>6.1f}% {btc:>12.6f} {pct_btc:>6.1f}% {n:>5}")

    # ── BTC/R$1000 por dia: Stacker vs DCA ────────────────────────────
    print()
    print("Eficiência — BTC por R$1.000 investido, por dia da semana:")
    print(f"{'Dia':<12} {'Stacker':>12} {'DCA':>12} {'Δ':>8}")
    print("─" * 50)
    for wd in range(7):
        s_sub = adf[adf["weekday"]==wd]
        d_sub = dca_df[dca_df["weekday"]==wd]
        s_eff = s_sub["btc"].sum()/s_sub["aporte"].sum()*1000 if s_sub["aporte"].sum()>0 else 0
        d_eff = d_sub["btc"].sum()/d_sub["aporte"].sum()*1000 if d_sub["aporte"].sum()>0 else 0
        delta = ((d_eff/s_eff)-1)*-100 if s_eff>0 and d_eff>0 else 0
        # Actually: stacker efficiency advantage = (s_eff/d_eff - 1)*100
        delta2 = (s_eff/d_eff - 1)*100 if d_eff>0 else 0
        print(f"{DAY_FULL[wd]:<12} {s_eff:>12.5f} {d_eff:>12.5f} {delta2:>+7.2f}%")

    # ── Gráficos ──────────────────────────────────────────────────────
    print()
    print("[3/4] Gerando gráficos...")
    plot_delta_comparativo_7d(todos, outdir)
    plot_monday_7d(adf, outdir, total_cap, total_btc)

    # ── Salva CSV ─────────────────────────────────────────────────────
    print("[4/4] Salvando dados...")
    pd.DataFrame(todas_metricas).to_csv(outdir / "7d_metricas.csv", index=False)
    adf.to_csv(outdir / "7d_monday_detail.csv", index=False)

    print(f"\nResultados em {outdir}/")

if __name__ == "__main__":
    main()
