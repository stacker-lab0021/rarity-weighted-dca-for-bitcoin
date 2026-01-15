"""
Varredura de limiares — Alpha Adaptativo
Objetivo: encontrar par (limiar_alto, limiar_baixo) ótimo nos dados reais.
Métrica primária: delta_vs_dca (custo médio relativo ao DCA puro)
Métrica secundária: btc_por_1k (eficiência de capital)
"""

import math, calendar, itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ── Modelo ────────────────────────────────────────────────────────────────────
def phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))

def mult_cdf(z, alpha):
    tail = phi(z) if z <= 0 else 1 - phi(z)
    tail = max(tail, 0.001)
    r = (0.5 / tail) ** alpha
    return r if z <= 0 else 1 / r

# ── Engine adaptativo (inline, sem I/O) ───────────────────────────────────────
def simular(closes, datas, orcamento, janela, custo_trade,
            jvol, lim_alto, lim_baixo, a_cons, a_norm, a_agr):
    n = len(closes)
    inicio = janela  # usa só janela 200 — vol 30d sempre disponível dentro da janela
    total_brl = total_btc = gasto_mes = 0.0
    saldo = orcamento
    mes_atual = datas[inicio].month
    ano_atual = datas[inicio].year

    for i in range(inicio, n):
        dt = datas[i]
        preco = closes[i]
        mes, ano, dia = dt.month, dt.year, dt.day

        if mes != mes_atual or ano != ano_atual:
            saldo = min(saldo + orcamento, orcamento)
            gasto_mes = 0.0
            mes_atual, ano_atual = mes, ano

        dias_no_mes = calendar.monthrange(ano, mes)[1]
        dias_rest = dias_no_mes - dia + 1
        saldo_orc = max(0.0, orcamento - gasto_mes)
        base = saldo_orc / dias_rest if dias_rest > 0 else 0

        w200 = closes[i - janela:i]
        mm = np.mean(w200)
        sig200 = np.std(w200, ddof=1)
        z = (preco - mm) / sig200 if sig200 > 0 else 0.0

        # vol ratio usando log-retornos
        lr200 = np.diff(np.log(w200))
        lr_curta = np.diff(np.log(closes[max(0, i - jvol):i]))
        sl = np.std(lr200,   ddof=1) if len(lr200)   > 1 else 1e-6
        sc = np.std(lr_curta, ddof=1) if len(lr_curta) > 1 else sl
        vr = sc / sl if sl > 0 else 1.0

        alpha = a_cons if vr > lim_alto else (a_agr if vr < lim_baixo else a_norm)
        mult = mult_cdf(z, alpha)

        ap = min(base * mult, saldo)
        ap = max(0.0, ap)
        btc = ap * (1 - custo_trade) / preco if preco > 0 else 0

        total_brl += ap
        total_btc += btc
        gasto_mes += ap
        saldo -= ap

    custo_medio = total_brl / total_btc if total_btc > 0 else 0
    btc_por_1k = total_btc / total_brl * 1000 if total_brl > 0 else 0
    return custo_medio, btc_por_1k, total_brl, total_btc


def main():
    _root = Path(__file__).resolve().parent.parent
    CSV = str(_root / "data" / "dados_btcbrl.csv")
    ORC, CUSTO, JANELA, JVOL = 1500.0, 0.0025, 200, 30
    A_CONS, A_NORM, A_AGR = 0.15, 0.25, 0.40

    df = pd.read_csv(CSV, parse_dates=["date"])
    df = df.sort_values("date").drop_duplicates("date").set_index("date")[["close"]].dropna()
    closes = df["close"].values
    datas = df.index

    # Baseline DCA puro (alpha=0 → mult sempre 1)
    custo_dca, _, _, _ = simular(closes, datas, ORC, JANELA, CUSTO,
                                 JVOL, 9999, -9999, 0, 0, 0)
    print(f"DCA custo médio: R$ {custo_dca:,.0f}\n")

    # Grid
    limiares_alto  = [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5]
    limiares_baixo = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

    rows = []
    total = len(limiares_alto) * len(limiares_baixo)
    print(f"Rodando {total} combinações...")

    for la, lb in itertools.product(limiares_alto, limiares_baixo):
        if lb >= la:
            continue  # inválido
        cm, b1k, _, _ = simular(closes, datas, ORC, JANELA, CUSTO,
                                 JVOL, la, lb, A_CONS, A_NORM, A_AGR)
        delta = (custo_dca / cm - 1) * 100 if cm > 0 else 0
        rows.append({"lim_alto": la, "lim_baixo": lb,
                     "custo_medio": round(cm, 0),
                     "delta_pct": round(delta, 4),
                     "btc_por_1k": round(b1k, 6)})

    res = pd.DataFrame(rows).sort_values("delta_pct", ascending=False)
    print("\nTop 10 combinações (Δ vs DCA):")
    print(res.head(10).to_string(index=False))

    # Referência: α=0.25 fixo
    cm_025, _, _, _ = simular(closes, datas, ORC, JANELA, CUSTO,
                               JVOL, 9999, -9999, A_NORM, A_NORM, A_NORM)
    delta_025 = (custo_dca / cm_025 - 1) * 100
    print(f"\nα=0.25 fixo: delta={delta_025:.3f}%")
    print(f"Melhor adaptativo: delta={res.iloc[0]['delta_pct']:.3f}%")
    print(f"Ganho extra: {res.iloc[0]['delta_pct'] - delta_025:+.3f} p.p.\n")

    # Heatmap
    pivot_delta = res.pivot(index="lim_alto", columns="lim_baixo", values="delta_pct")
    pivot_delta = pivot_delta.sort_index(ascending=False)

    outdir = _root / "results_sweep"
    outdir.mkdir(exist_ok=True)

    plt.rcParams.update({
        "figure.facecolor": "#0d1117", "axes.facecolor": "#0d1117",
        "axes.edgecolor": "#30363d",   "axes.labelcolor": "#c9d1d9",
        "text.color": "#c9d1d9",       "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",      "figure.dpi": 150,
    })

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot_delta.values, aspect="auto", cmap="RdYlGn",
                   vmin=res["delta_pct"].min(), vmax=res["delta_pct"].max())
    ax.set_xticks(range(len(pivot_delta.columns)))
    ax.set_xticklabels([f"{v:.2f}" for v in pivot_delta.columns], fontsize=8)
    ax.set_yticks(range(len(pivot_delta.index)))
    ax.set_yticklabels([f"{v:.1f}" for v in pivot_delta.index], fontsize=8)
    ax.set_xlabel("Limiar baixo (→ α=0.40)", fontsize=10)
    ax.set_ylabel("Limiar alto (→ α=0.15)", fontsize=10)
    ax.set_title("Δ vs DCA (%) por par de limiares — Alpha Adaptativo\ndados reais BTC/BRL 2018–2026", fontsize=11)

    # Anotações de valor
    for r_idx in range(pivot_delta.shape[0]):
        for c_idx in range(pivot_delta.shape[1]):
            val = pivot_delta.values[r_idx, c_idx]
            if not np.isnan(val):
                ax.text(c_idx, r_idx, f"{val:.2f}", ha="center", va="center",
                        fontsize=7, color="black" if val > res["delta_pct"].median() else "white")

    # Marca o melhor
    best = res.iloc[0]
    if best["lim_alto"] in pivot_delta.index and best["lim_baixo"] in pivot_delta.columns:
        ri = list(pivot_delta.index).index(best["lim_alto"])
        ci = list(pivot_delta.columns).index(best["lim_baixo"])
        ax.add_patch(plt.Rectangle((ci-0.5, ri-0.5), 1, 1,
                                    fill=False, edgecolor="white", lw=2))

    # Linha de referência α=0.25
    ax.axhline(-0.5, color="#3fb950", linewidth=0, label=f"α=0.25 fixo: {delta_025:.2f}%")
    cb = plt.colorbar(im, ax=ax, label="Δ vs DCA (%)")
    cb.ax.yaxis.set_tick_params(color="#c9d1d9")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="#c9d1d9")

    plt.tight_layout()
    path = outdir / "sweep_heatmap.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Heatmap salvo: {path}")

    res.to_csv(outdir / "sweep_resultados.csv", index=False)
    print(f"CSV salvo: {outdir}/sweep_resultados.csv")

    return res, delta_025

if __name__ == "__main__":
    main()
