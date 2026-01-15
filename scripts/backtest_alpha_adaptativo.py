"""
Stacker — Backtest Alpha Adaptativo
════════════════════════════════════════════════════════════
Extensão direta do backtest.py: mesma engine, mesmo loop,
só o alpha vira função do vol_ratio diário.

Regra testada:
    vol_ratio = sigma_30d / sigma_200d
    alpha = 0.15 se vol_ratio > 1.5   (volátil → conservador)
    alpha = 0.40 se vol_ratio < 0.85  (calmo   → agressivo)
    alpha = 0.25 caso contrário        (normal  → base)

Uso:
    python backtest_alpha_adaptativo.py dados_btcbrl.csv

Dependências: pandas, numpy, scipy, matplotlib (mesmas do backtest.py)
"""

import math
import calendar
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─── Modelo (cópia standalone de backtest.py) ────────────────────────────────

def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))

def mult_cdf(z: float, alpha: float) -> float:
    tail = phi(z) if z <= 0 else 1 - phi(z)
    tail = max(tail, 0.001)
    raridade = (0.5 / tail) ** alpha
    return raridade if z <= 0 else 1 / raridade

# ─── Estruturas (idênticas ao backtest.py) ───────────────────────────────────

@dataclass
class DiaResultado:
    data: object
    preco: float
    aporte_brl: float
    btc_comprado: float
    z_score: float
    multiplicador: float
    alpha_usado: float        # novo campo — rastreia alpha diário
    saldo_caixa_pos: float

@dataclass
class ResultadoEstrategia:
    nome: str
    alpha: float              # para adaptativo: -1 (sentinela)
    dias: list = field(default_factory=list)
    total_brl: float = 0.0
    total_btc: float = 0.0
    custo_medio: float = 0.0
    sats: int = 0
    portfolio_values: list = field(default_factory=list)

# ─── Engine base (cópia exata do backtest.py, aceita alpha fixo) ─────────────

def simular_estrategia(precos, alpha, orcamento_mensal, janela=200,
                       custo_trade=0.0025, nome=None):
    """Engine canônica — alpha fixo. Cópia fiel do backtest.py."""
    if nome is None:
        nome = f"Stacker α={alpha:.2f}"

    closes = precos["close"].values
    datas = precos.index
    n = len(closes)
    resultado = ResultadoEstrategia(nome=nome, alpha=alpha)

    total_brl = total_btc = gasto_mes = 0.0
    saldo_caixa = orcamento_mensal
    mes_atual = datas[janela].month
    ano_atual = datas[janela].year

    for i in range(janela, n):
        dt = datas[i]
        preco = closes[i]
        mes, ano, dia = dt.month, dt.year, dt.day

        if mes != mes_atual or ano != ano_atual:
            saldo_caixa = min(saldo_caixa + orcamento_mensal, orcamento_mensal)
            gasto_mes = 0.0
            mes_atual, ano_atual = mes, ano

        dias_no_mes = calendar.monthrange(ano, mes)[1]
        dias_restantes = dias_no_mes - dia + 1
        saldo_orc = max(0.0, orcamento_mensal - gasto_mes)
        base = saldo_orc / dias_restantes if dias_restantes > 0 else 0

        window = closes[i - janela:i]
        mm = np.mean(window)
        sigma = np.std(window, ddof=1)
        z = (preco - mm) / sigma if sigma > 0 else 0.0

        mult = 1.0 if alpha == 0 else mult_cdf(z, alpha)

        aporte_bruto = base * mult
        aporte_real = min(aporte_bruto, saldo_caixa)
        aporte_real = max(0.0, aporte_real)
        aporte_liq = aporte_real * (1 - custo_trade)
        btc = aporte_liq / preco if preco > 0 else 0

        total_brl += aporte_real
        total_btc += btc
        gasto_mes += aporte_real
        saldo_caixa -= aporte_real

        resultado.dias.append(DiaResultado(
            data=dt, preco=preco, aporte_brl=aporte_real, btc_comprado=btc,
            z_score=z, multiplicador=mult, alpha_usado=alpha,
            saldo_caixa_pos=saldo_caixa,
        ))
        resultado.portfolio_values.append(total_btc * preco)

    resultado.total_brl = total_brl
    resultado.total_btc = total_btc
    resultado.sats = int(total_btc * 1e8)
    resultado.custo_medio = total_brl / total_btc if total_btc > 0 else 0
    return resultado


# ─── Engine adaptativo (mesmo loop, alpha vira função do vol_ratio) ──────────

def alpha_de_vol(vol_ratio: float,
                 limiar_alto: float = 1.5,
                 limiar_baixo: float = 0.85,
                 alpha_conserv: float = 0.15,
                 alpha_normal: float = 0.25,
                 alpha_agressivo: float = 0.40) -> float:
    """Regra três estados: conservador / normal / agressivo."""
    if vol_ratio > limiar_alto:
        return alpha_conserv
    if vol_ratio < limiar_baixo:
        return alpha_agressivo
    return alpha_normal


def simular_adaptativo(precos, orcamento_mensal, janela=200,
                       custo_trade=0.0025,
                       janela_vol_curta=30,
                       limiar_alto=1.5, limiar_baixo=0.85,
                       alpha_conserv=0.15, alpha_normal=0.25,
                       alpha_agressivo=0.40,
                       nome="Stacker α-adaptativo"):
    """
    Mesmo loop do simular_estrategia, mas alpha calculado dia a dia
    via vol_ratio = sigma_30d / sigma_200d.

    sigma_200d = std dos últimos 200 retornos log
    sigma_30d  = std dos últimos janela_vol_curta retornos log
    """
    closes = precos["close"].values
    datas = precos.index
    n = len(closes)

    # Precisamos de janela+janela_vol_curta pontos para ambas as janelas
    inicio = max(janela, janela_vol_curta)
    resultado = ResultadoEstrategia(nome=nome, alpha=-1)

    total_brl = total_btc = gasto_mes = 0.0
    saldo_caixa = orcamento_mensal
    mes_atual = datas[inicio].month
    ano_atual = datas[inicio].year

    alphas_usados = []

    for i in range(inicio, n):
        dt = datas[i]
        preco = closes[i]
        mes, ano, dia = dt.month, dt.year, dt.day

        if mes != mes_atual or ano != ano_atual:
            saldo_caixa = min(saldo_caixa + orcamento_mensal, orcamento_mensal)
            gasto_mes = 0.0
            mes_atual, ano_atual = mes, ano

        dias_no_mes = calendar.monthrange(ano, mes)[1]
        dias_restantes = dias_no_mes - dia + 1
        saldo_orc = max(0.0, orcamento_mensal - gasto_mes)
        base = saldo_orc / dias_restantes if dias_restantes > 0 else 0

        # Z-score (janela 200d — idêntico ao engine base)
        window_200 = closes[i - janela:i]
        mm = np.mean(window_200)
        sigma_200 = np.std(window_200, ddof=1)
        z = (preco - mm) / sigma_200 if sigma_200 > 0 else 0.0

        # Vol ratio: std(log-retornos 30d) / std(log-retornos 200d)
        log_rets_200 = np.diff(np.log(window_200))
        log_rets_30  = np.diff(np.log(closes[i - janela_vol_curta:i]))
        sigma_long  = np.std(log_rets_200, ddof=1) if len(log_rets_200) > 1 else 1e-6
        sigma_short = np.std(log_rets_30,  ddof=1) if len(log_rets_30)  > 1 else sigma_long
        vol_ratio = sigma_short / sigma_long if sigma_long > 0 else 1.0

        alpha = alpha_de_vol(vol_ratio, limiar_alto, limiar_baixo,
                             alpha_conserv, alpha_normal, alpha_agressivo)
        alphas_usados.append(alpha)

        mult = mult_cdf(z, alpha)

        aporte_bruto = base * mult
        aporte_real = min(aporte_bruto, saldo_caixa)
        aporte_real = max(0.0, aporte_real)
        aporte_liq = aporte_real * (1 - custo_trade)
        btc = aporte_liq / preco if preco > 0 else 0

        total_brl += aporte_real
        total_btc += btc
        gasto_mes += aporte_real
        saldo_caixa -= aporte_real

        resultado.dias.append(DiaResultado(
            data=dt, preco=preco, aporte_brl=aporte_real, btc_comprado=btc,
            z_score=z, multiplicador=mult, alpha_usado=alpha,
            saldo_caixa_pos=saldo_caixa,
        ))
        resultado.portfolio_values.append(total_btc * preco)

    resultado.total_brl = total_brl
    resultado.total_btc = total_btc
    resultado.sats = int(total_btc * 1e8)
    resultado.custo_medio = total_brl / total_btc if total_btc > 0 else 0
    resultado._alphas_usados = alphas_usados  # para análise
    return resultado


# ─── Métricas resumidas ──────────────────────────────────────────────────────

def resumo(r: ResultadoEstrategia, custo_dca: float) -> dict:
    pvs = np.array(r.portfolio_values)
    running_max = np.maximum.accumulate(pvs)
    dd = (pvs - running_max) / np.where(running_max > 0, running_max, 1)
    mults = [d.multiplicador for d in r.dias]
    delta_pct = (custo_dca / r.custo_medio - 1) * 100 if r.custo_medio > 0 else 0
    btc_por_1k = r.total_btc / r.total_brl * 1000 if r.total_brl > 0 else 0
    return {
        "nome": r.nome,
        "capital_brl": round(r.total_brl, 2),
        "btc": round(r.total_btc, 6),
        "custo_medio": round(r.custo_medio, 2),
        "delta_vs_dca_pct": round(delta_pct, 3),
        "btc_por_1k": round(btc_por_1k, 6),
        "max_drawdown": round(float(np.min(dd)), 4),
        "mult_media": round(float(np.mean(mults)), 4),
        "mult_p95": round(float(np.percentile(mults, 95)), 4),
    }


# ─── Análise de distribuição do alpha adaptativo ─────────────────────────────

def analisar_alphas(r: ResultadoEstrategia) -> dict:
    alphas = np.array(r._alphas_usados)
    n = len(alphas)
    return {
        "dias_conserv (0.15)":   int(np.sum(alphas == 0.15)),
        "dias_normal  (0.25)":   int(np.sum(alphas == 0.25)),
        "dias_agressivo (0.40)": int(np.sum(alphas == 0.40)),
        "pct_conserv":  round(np.mean(alphas == 0.15) * 100, 1),
        "pct_normal":   round(np.mean(alphas == 0.25) * 100, 1),
        "pct_agressivo":round(np.mean(alphas == 0.40) * 100, 1),
    }


# ─── Plot comparativo ────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.facecolor": "#0d1117", "axes.facecolor": "#0d1117",
    "axes.edgecolor": "#30363d",   "axes.labelcolor": "#c9d1d9",
    "text.color": "#c9d1d9",       "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",      "grid.color": "#21262d",
    "legend.facecolor": "#161b22", "legend.edgecolor": "#30363d",
    "font.size": 10,               "figure.dpi": 150,
})

def plot_comparativo(resultados: list, outdir: Path):
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    fig.suptitle("Alpha Adaptativo vs Fixo — BTC/BRL", fontsize=13, color="#c9d1d9")

    cores = {
        "DCA puro":             "#8b949e",
        "Stacker α=0.25":       "#3fb950",
        "Stacker α-adaptativo": "#f0883e",
    }

    # Painel 1: custo médio acumulado
    ax = axes[0]
    for r in resultados:
        datas = [d.data for d in r.dias]
        custos = []
        brl = btc = 0.0
        for d in r.dias:
            brl += d.aporte_brl
            btc += d.btc_comprado
            custos.append(brl / btc if btc > 0 else 0)
        cor = cores.get(r.nome, "#ffffff")
        ax.plot(datas, custos, label=r.nome, color=cor, linewidth=1.5)
    ax.set_ylabel("Custo médio BRL/BTC")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.4)
    ax.set_title("Custo médio acumulado", fontsize=10)

    # Painel 2: BTC acumulado
    ax = axes[1]
    for r in resultados:
        datas = [d.data for d in r.dias]
        btcs = []
        btc = 0.0
        for d in r.dias:
            btc += d.btc_comprado
            btcs.append(btc)
        cor = cores.get(r.nome, "#ffffff")
        ax.plot(datas, btcs, label=r.nome, color=cor, linewidth=1.5)
    ax.set_ylabel("BTC acumulado")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.4)
    ax.set_title("BTC acumulado", fontsize=10)

    # Painel 3: alpha diário do adaptativo
    ax = axes[2]
    r_adap = next(r for r in resultados if "adapt" in r.nome)
    datas = [d.data for d in r_adap.dias]
    alphas = r_adap._alphas_usados
    ax.plot(datas, alphas, color="#f0883e", linewidth=0.7, alpha=0.8)
    ax.axhline(0.15, color="#58a6ff", linewidth=0.8, linestyle="--", label="α=0.15 (conserv)")
    ax.axhline(0.25, color="#3fb950", linewidth=0.8, linestyle="--", label="α=0.25 (normal)")
    ax.axhline(0.40, color="#f778ba", linewidth=0.8, linestyle="--", label="α=0.40 (agressivo)")
    ax.set_ylabel("Alpha diário")
    ax.set_yticks([0.15, 0.25, 0.40])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.4)
    ax.set_title("Regime de alpha — adaptativo", fontsize=10)

    plt.tight_layout()
    path = outdir / "adaptativo_comparativo.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Gráfico salvo: {path}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    _root = Path(__file__).resolve().parent.parent
    csv_path = sys.argv[1] if len(sys.argv) > 1 else str(_root / "data" / "dados_btcbrl.csv")
    outdir = Path(sys.argv[2]) if len(sys.argv) > 2 else _root / "results_adaptativo"
    outdir.mkdir(exist_ok=True)

    print("=" * 60)
    print("STACKER — BACKTEST ALPHA ADAPTATIVO")
    print("=" * 60)

    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df.sort_values("date").drop_duplicates(subset="date").set_index("date")[["close"]].dropna()
    print(f"Período: {df.index[0].date()} → {df.index[-1].date()} ({len(df)} dias)\n")

    ORC = 1500.0
    CUSTO = 0.0025
    JANELA = 200

    print("Simulando DCA puro...")
    r_dca = simular_estrategia(df, alpha=0, orcamento_mensal=ORC,
                               janela=JANELA, custo_trade=CUSTO, nome="DCA puro")

    print("Simulando Stacker α=0.15 fixo...")
    r_015 = simular_estrategia(df, alpha=0.15, orcamento_mensal=ORC,
                               janela=JANELA, custo_trade=CUSTO, nome="Stacker α=0.15")

    print("Simulando Stacker α=0.25 fixo...")
    r_025 = simular_estrategia(df, alpha=0.25, orcamento_mensal=ORC,
                               janela=JANELA, custo_trade=CUSTO, nome="Stacker α=0.25")

    print("Simulando Stacker α=0.40 fixo...")
    r_040 = simular_estrategia(df, alpha=0.40, orcamento_mensal=ORC,
                               janela=JANELA, custo_trade=CUSTO, nome="Stacker α=0.40")

    print("Simulando Alpha Adaptativo (30d/200d vol ratio)...")
    r_adap = simular_adaptativo(df, orcamento_mensal=ORC,
                                janela=JANELA, custo_trade=CUSTO,
                                janela_vol_curta=30,
                                limiar_alto=1.5, limiar_baixo=0.85,
                                alpha_conserv=0.15, alpha_normal=0.25, alpha_agressivo=0.40)

    # ── Resultados ──────────────────────────────────────────────────────
    custo_dca = r_dca.custo_medio
    todos = [r_dca, r_015, r_025, r_040, r_adap]

    print()
    print("─" * 80)
    print(f"{'Estratégia':<28} {'Custo médio':>14} {'Δ vs DCA':>10} {'BTC/1k BRL':>12} {'Max DD':>8}")
    print("─" * 80)
    rows = []
    for r in todos:
        res = resumo(r, custo_dca)
        rows.append(res)
        print(f"{res['nome']:<28} R$ {res['custo_medio']:>11,.0f} "
              f"{res['delta_vs_dca_pct']:>+9.3f}% "
              f"{res['btc_por_1k']:>12.6f} "
              f"{res['max_drawdown']:>+7.2%}")
    print("─" * 80)
    print()

    # ── Análise do alpha adaptativo ─────────────────────────────────────
    print("Distribuição de regimes — Alpha Adaptativo:")
    dist = analisar_alphas(r_adap)
    for k, v in dist.items():
        print(f"  {k}: {v}")
    print()

    # Ganho extra vs α=0.25 fixo
    delta_adap = resumo(r_adap, custo_dca)["delta_vs_dca_pct"]
    delta_025  = resumo(r_025,  custo_dca)["delta_vs_dca_pct"]
    ganho_extra = delta_adap - delta_025
    print(f"Adaptativo vs α=0.25 fixo: {ganho_extra:+.3f} p.p.")
    print()

    # ── CSV e plot ──────────────────────────────────────────────────────
    pd.DataFrame(rows).to_csv(outdir / "adaptativo_metricas.csv", index=False)
    print(f"Métricas salvas: {outdir}/adaptativo_metricas.csv")

    print("Gerando gráfico...")
    plot_comparativo(todos, outdir)

    print("\nFinalizado.")


if __name__ == "__main__":
    main()
