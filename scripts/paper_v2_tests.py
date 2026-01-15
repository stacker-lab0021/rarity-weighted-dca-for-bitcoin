"""
Stacker v3 — Paper v2 tests:
  1. Carry-over: unspent budget rolls to next month
  2. Dip intraday: extra buy when intraday low drops >= 3% from prev close

Uses BTC/USD OHLC to derive intraday dip ratios, applied to BTC/BRL.
"""
import sys
from pathlib import Path
_SCRIPTS = Path(__file__).resolve().parent
_ROOT = _SCRIPTS.parent
sys.path.insert(0, str(_SCRIPTS))

import math
import calendar
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from backtest import (
    carregar_dados, simular_estrategia, calcular_metricas,
    classificar_regimes, metricas_por_regime,
    bootstrap_custo_medio, phi, mult_cdf, _fmt_brl, CORES,
)

OUTDIR = _ROOT / "results_v2"
OUTDIR.mkdir(exist_ok=True)

ORCAMENTO = 1500.0
CUSTO = 0.0025


# ═══════════════════════════════════════════════════════════════════════
# DATA PREP: merge BTC/BRL close + BTC/USD OHLC for dip ratios
# ═══════════════════════════════════════════════════════════════════════

def preparar_dados() -> pd.DataFrame:
    """
    Merge BTC/BRL (close) with BTC/USD (OHLC) to derive intraday dip ratio.
    dip_ratio = (prev_close_usd - low_usd) / prev_close_usd
    """
    brl = carregar_dados(str(_ROOT / "data" / "dados_btcbrl.csv"))

    usd = pd.read_csv(str(_ROOT / "data" / "btcusd_raw.csv"), skiprows=1)
    usd["date"] = pd.to_datetime(usd["date"])
    usd = usd.sort_values("date").drop_duplicates(subset="date").set_index("date")
    usd = usd[["open", "high", "low", "close"]].astype(float)
    usd.columns = ["usd_open", "usd_high", "usd_low", "usd_close"]

    # Dip ratio: how much the low dipped below previous close
    usd["prev_close"] = usd["usd_close"].shift(1)
    usd["dip_ratio"] = (usd["prev_close"] - usd["usd_low"]) / usd["prev_close"]
    usd["dip_ratio"] = usd["dip_ratio"].clip(lower=0)  # only dips, not rallies

    # Intraday low estimate for BRL
    # low_brl ≈ close_brl * (1 - dip_ratio) — conservative proxy
    merged = brl.join(usd[["dip_ratio"]], how="left")
    merged["dip_ratio"] = merged["dip_ratio"].fillna(0)
    merged["low_est"] = merged["close"] * (1 - merged["dip_ratio"])

    return merged


# ═══════════════════════════════════════════════════════════════════════
# SIMULATION ENGINE (extended with carry-over + dip check)
# ═══════════════════════════════════════════════════════════════════════

def simular_extended(
    dados: pd.DataFrame,
    alpha: float,
    janela: int = 200,
    carry_over: bool = False,    # unspent budget rolls
    carry_cap: float = None,     # max caixa (None = unlimited, 2.0 = 2× orcamento)
    dip_check: bool = False,     # simulate intraday dip buys
    dip_threshold: float = 0.03, # 3% drop triggers extra buy
    max_dip_buys: int = 3,       # max extra buys per day
    nome: str = None,
) -> dict:
    """
    Extended simulation with carry-over and dip check.
    Returns dict with full results for analysis.
    """
    closes = dados["close"].values
    dip_ratios = dados["dip_ratio"].values if "dip_ratio" in dados.columns else np.zeros(len(closes))
    low_ests = dados["low_est"].values if "low_est" in dados.columns else closes.copy()
    datas = dados.index
    n = len(closes)

    if nome is None:
        parts = [f"α={alpha:.2f}"]
        if carry_over:
            parts.append(f"carry{'_cap' + str(carry_cap) if carry_cap else ''}")
        if dip_check:
            parts.append("dip")
        nome = " ".join(parts)

    # State
    total_brl = 0.0
    total_btc = 0.0
    saldo_caixa = ORCAMENTO
    gasto_mes = 0.0
    mes_atual = datas[janela].month
    ano_atual = datas[janela].year
    dias_resultado = []
    dip_buys_total = 0
    dip_brl_total = 0.0
    dip_btc_total = 0.0

    for i in range(janela, n):
        dt = datas[i]
        preco = closes[i]
        low = low_ests[i]
        dip_ratio = dip_ratios[i]
        dia = dt.day
        mes = dt.month
        ano = dt.year

        # Monthly reset
        if mes != mes_atual or ano != ano_atual:
            if carry_over:
                saldo_caixa += ORCAMENTO
                if carry_cap is not None:
                    saldo_caixa = min(saldo_caixa, ORCAMENTO * carry_cap)
            else:
                saldo_caixa = min(saldo_caixa + ORCAMENTO, ORCAMENTO)
            gasto_mes = 0.0
            mes_atual = mes
            ano_atual = ano

        # Base dinamico
        dias_no_mes = calendar.monthrange(ano, mes)[1]
        dias_restantes = dias_no_mes - dia + 1
        saldo_orc = max(0.0, ORCAMENTO - gasto_mes)
        base = saldo_orc / dias_restantes if dias_restantes > 0 else 0

        # Z-score
        window = closes[i - janela:i]
        mm = np.mean(window)
        sigma = np.std(window, ddof=1)
        z = (preco - mm) / sigma if sigma > 0 else 0

        # Multiplier
        mult = mult_cdf(z, alpha) if alpha > 0 else 1.0

        # Main daily buy
        aporte_bruto = base * mult
        aporte = min(aporte_bruto, saldo_caixa)
        aporte = max(0.0, aporte)
        btc_comprado = aporte * (1 - CUSTO) / preco if preco > 0 else 0

        total_brl += aporte
        total_btc += btc_comprado
        gasto_mes += aporte
        saldo_caixa -= aporte

        # Dip check: extra buy if intraday low dipped >= threshold from prev close
        dip_btc_dia = 0
        dip_brl_dia = 0
        dip_count_dia = 0

        if dip_check and i > janela and dip_ratio >= dip_threshold and saldo_caixa > 0:
            # Z-score at the low
            z_low = (low - mm) / sigma if sigma > 0 else 0
            mult_low = mult_cdf(z_low, alpha) if alpha > 0 else 1.0

            # Extra buy(s) — up to max_dip_buys, each using remaining base
            for _ in range(max_dip_buys):
                extra_base = base * 0.5  # half-base per dip buy
                extra_aporte = min(extra_base * mult_low, saldo_caixa)
                if extra_aporte < 5:  # floor
                    break
                extra_btc = extra_aporte * (1 - CUSTO) / low if low > 0 else 0

                total_brl += extra_aporte
                total_btc += extra_btc
                gasto_mes += extra_aporte
                saldo_caixa -= extra_aporte
                dip_btc_dia += extra_btc
                dip_brl_dia += extra_aporte
                dip_count_dia += 1

                if saldo_caixa < 5:
                    break

            dip_buys_total += dip_count_dia
            dip_brl_total += dip_brl_dia
            dip_btc_total += dip_btc_dia

        dias_resultado.append({
            "data": dt,
            "preco": preco,
            "z": z,
            "mult": mult,
            "aporte": aporte,
            "btc": btc_comprado,
            "saldo_caixa": saldo_caixa,
            "dip_buys": dip_count_dia,
            "dip_brl": dip_brl_dia,
        })

    custo_medio = total_brl / total_btc if total_btc > 0 else 0
    eff = total_btc / total_brl * 1000 if total_brl > 0 else 0
    sats = int(total_btc * 1e8)
    dias_zero = sum(1 for d in dias_resultado if d["saldo_caixa"] < 1.0)

    return {
        "nome": nome,
        "alpha": alpha,
        "total_brl": total_brl,
        "total_btc": total_btc,
        "sats": sats,
        "custo_medio": custo_medio,
        "btc_per_1000": eff,
        "dias": len(dias_resultado),
        "dias_caixa_zero": dias_zero,
        "dip_buys_total": dip_buys_total,
        "dip_brl_total": dip_brl_total,
        "dip_btc_total": dip_btc_total,
        "dias_resultado": dias_resultado,
        "carry_over": carry_over,
        "dip_check": dip_check,
    }


# ═══════════════════════════════════════════════════════════════════════
# TESTS
# ═══════════════════════════════════════════════════════════════════════

def teste_carry_over(dados):
    """Compare: no carry-over vs carry-over vs carry-over capped at 2×."""
    print("=" * 70)
    print("TESTE 1: CARRY-OVER (saldo não-gasto acumula)")
    print("=" * 70)

    configs = [
        ("Sem carry (atual)",  False, None),
        ("Carry ilimitado",    True,  None),
        ("Carry cap 2×",       True,  2.0),
        ("Carry cap 3×",       True,  3.0),
    ]

    resultados = {}

    for label, carry, cap in configs:
        # DCA (alpha=0)
        r_dca = simular_extended(dados, alpha=0, carry_over=carry, carry_cap=cap,
                                  nome=f"DCA {label}")
        resultados[f"DCA {label}"] = r_dca

        for alpha in [0.25, 0.40]:
            r = simular_extended(dados, alpha=alpha, carry_over=carry, carry_cap=cap,
                                  nome=f"α={alpha:.2f} {label}")
            resultados[f"α={alpha:.2f} {label}"] = r

    # Print
    print(f"\n{'Config':<30} {'Estratégia':<12} {'Capital':>12} {'Custo médio':>14} {'Δ vs DCA':>9} {'BTC/1000':>10} {'Cx zero':>8}")
    print("─" * 100)

    for label, carry, cap in configs:
        dca = resultados[f"DCA {label}"]
        dca_cm = dca["custo_medio"]
        print(f"{label:<30} {'DCA':<12} {_fmt_brl(dca['total_brl']):>12} {_fmt_brl(dca_cm):>14} {'—':>9} {dca['btc_per_1000']:>10.6f} {dca['dias_caixa_zero']:>8}")
        for alpha in [0.25, 0.40]:
            r = resultados[f"α={alpha:.2f} {label}"]
            v = (dca_cm / r["custo_medio"] - 1) * 100
            print(f"{'':30} {f'α={alpha}':<12} {_fmt_brl(r['total_brl']):>12} {_fmt_brl(r['custo_medio']):>14} {v:>+8.2f}% {r['btc_per_1000']:>10.6f} {r['dias_caixa_zero']:>8}")
        print()

    return resultados


def teste_dip_intraday(dados):
    """Compare: no dip check vs with dip check (3% threshold, max 3/day)."""
    print("=" * 70)
    print("TESTE 2: DIP CHECK INTRADAY (compra extra em queda >= 3%)")
    print("=" * 70)

    # Count how many days had dips >= 3%
    n_dip_days = sum(1 for r in dados["dip_ratio"] if r >= 0.03)
    n_dip_5pct = sum(1 for r in dados["dip_ratio"] if r >= 0.05)
    print(f"\nDias com dip >= 3%: {n_dip_days} de {len(dados)}")
    print(f"Dias com dip >= 5%: {n_dip_5pct} de {len(dados)}")

    configs = [
        ("Sem dip check",    False, 0.03, 0),
        ("Dip 3% max 1/dia", True,  0.03, 1),
        ("Dip 3% max 3/dia", True,  0.03, 3),
        ("Dip 5% max 3/dia", True,  0.05, 3),
    ]

    resultados = {}

    for label, dip, thresh, max_buys in configs:
        r_dca = simular_extended(dados, alpha=0, dip_check=dip,
                                  dip_threshold=thresh, max_dip_buys=max_buys,
                                  nome=f"DCA {label}")
        resultados[f"DCA {label}"] = r_dca

        for alpha in [0.25, 0.40]:
            r = simular_extended(dados, alpha=alpha, dip_check=dip,
                                  dip_threshold=thresh, max_dip_buys=max_buys,
                                  nome=f"α={alpha:.2f} {label}")
            resultados[f"α={alpha:.2f} {label}"] = r

    # Print
    print(f"\n{'Config':<25} {'Estratégia':<12} {'Capital':>12} {'Custo médio':>14} {'Δ vs DCA':>9} {'BTC/1000':>10} {'Dip buys':>10} {'Dip BRL':>12}")
    print("─" * 110)

    for label, dip, thresh, max_buys in configs:
        dca = resultados[f"DCA {label}"]
        dca_cm = dca["custo_medio"]
        print(f"{label:<25} {'DCA':<12} {_fmt_brl(dca['total_brl']):>12} {_fmt_brl(dca_cm):>14} {'—':>9} {dca['btc_per_1000']:>10.6f} {dca['dip_buys_total']:>10} {_fmt_brl(dca['dip_brl_total']):>12}")
        for alpha in [0.25, 0.40]:
            r = resultados[f"α={alpha:.2f} {label}"]
            v = (dca_cm / r["custo_medio"] - 1) * 100
            print(f"{'':25} {f'α={alpha}':<12} {_fmt_brl(r['total_brl']):>12} {_fmt_brl(r['custo_medio']):>14} {v:>+8.2f}% {r['btc_per_1000']:>10.6f} {r['dip_buys_total']:>10} {_fmt_brl(r['dip_brl_total']):>12}")
        print()

    return resultados


def teste_combinado(dados):
    """Best combo: carry-over + dip check."""
    print("=" * 70)
    print("TESTE 3: COMBINADO (carry-over 2× + dip check 3%)")
    print("=" * 70)

    configs = [
        ("Baseline (atual)",        False, None,  False, 0.03, 0),
        ("Carry 2× only",           True,  2.0,   False, 0.03, 0),
        ("Dip 3% only",             False, None,  True,  0.03, 3),
        ("Carry 2× + Dip 3%",       True,  2.0,   True,  0.03, 3),
    ]

    resultados = {}

    for label, carry, cap, dip, thresh, max_buys in configs:
        r_dca = simular_extended(dados, alpha=0, carry_over=carry, carry_cap=cap,
                                  dip_check=dip, dip_threshold=thresh,
                                  max_dip_buys=max_buys, nome=f"DCA")
        for alpha in [0.25, 0.40]:
            r = simular_extended(dados, alpha=alpha, carry_over=carry, carry_cap=cap,
                                  dip_check=dip, dip_threshold=thresh,
                                  max_dip_buys=max_buys, nome=f"α={alpha:.2f}")
            resultados[(label, alpha)] = r
        resultados[(label, 0)] = r_dca

    print(f"\n{'Config':<25} {'α':>5} {'Capital':>12} {'Custo médio':>14} {'Δ vs DCA':>9} {'BTC/1000':>10} {'Cx zero':>8} {'Dip buys':>10}")
    print("─" * 100)

    for label, carry, cap, dip, thresh, max_buys in configs:
        dca = resultados[(label, 0)]
        dca_cm = dca["custo_medio"]
        for alpha in [0, 0.25, 0.40]:
            r = resultados[(label, alpha)]
            v = (dca_cm / r["custo_medio"] - 1) * 100 if alpha > 0 else 0
            a_str = "DCA" if alpha == 0 else f"{alpha:.2f}"
            print(f"{label if alpha == 0 else '':25} {a_str:>5} {_fmt_brl(r['total_brl']):>12} {_fmt_brl(r['custo_medio']):>14} {v:>+8.2f}% {r['btc_per_1000']:>10.6f} {r['dias_caixa_zero']:>8} {r['dip_buys_total']:>10}")
        print()

    return resultados


# ═══════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════

def plot_caixa_evolucao(dados, outdir):
    """Compare caixa balance over time: no carry vs carry."""
    print("\nGerando gráficos...")

    configs = [
        ("Sem carry α=0.25",    0.25, False, None, False),
        ("Carry 2× α=0.25",    0.25, True,  2.0,  False),
        ("Carry 2× + Dip α=0.25", 0.25, True, 2.0, True),
    ]

    fig, ax = plt.subplots(figsize=(14, 6))
    cores = ["#3fb950", "#58a6ff", "#f0883e"]

    for idx, (label, alpha, carry, cap, dip) in enumerate(configs):
        r = simular_extended(dados, alpha=alpha, carry_over=carry, carry_cap=cap,
                              dip_check=dip, dip_threshold=0.03, max_dip_buys=3)
        datas = [d["data"] for d in r["dias_resultado"]]
        saldos = [d["saldo_caixa"] for d in r["dias_resultado"]]
        # Rolling 30d average for readability
        saldos_ma = pd.Series(saldos).rolling(30, min_periods=1).mean()
        ax.plot(datas, saldos_ma, label=label, color=cores[idx], alpha=0.85, linewidth=1.5)

    ax.axhline(ORCAMENTO, color="#f85149", linewidth=0.8, linestyle="--", alpha=0.5, label="Orçamento mensal")
    ax.set_title("Saldo do caixa ao longo do tempo (média 30d)", fontsize=13, fontweight="bold")
    ax.set_ylabel("BRL")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    fig.tight_layout()
    fig.savefig(outdir / "11_caixa_evolucao.png")
    plt.close(fig)
    print(f"  Salvo: 11_caixa_evolucao.png")


def plot_dip_scatter(dados, outdir):
    """Scatter: dip days — when they happened and how big."""
    fig, ax = plt.subplots(figsize=(14, 5))

    dip_days = dados[dados["dip_ratio"] >= 0.03]
    ax.scatter(dip_days.index, dip_days["dip_ratio"] * 100,
               c="#f85149", s=15, alpha=0.7, label="Dip >= 3%")

    dip_5 = dados[dados["dip_ratio"] >= 0.05]
    ax.scatter(dip_5.index, dip_5["dip_ratio"] * 100,
               c="#f0883e", s=30, alpha=0.9, label="Dip >= 5%", zorder=5)

    ax.set_title("Dips intraday >= 3% (derivados de BTC/USD OHLC)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Dip intraday (%)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(outdir / "12_dip_scatter.png")
    plt.close(fig)
    print(f"  Salvo: 12_dip_scatter.png")


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("STACKER v3 — PAPER v2 TESTS")
    print("=" * 70)

    dados = preparar_dados()
    print(f"Dados: {dados.index[0].date()} → {dados.index[-1].date()} ({len(dados)} dias)")
    print(f"Dias com dip_ratio > 0: {(dados['dip_ratio'] > 0).sum()}")
    print()

    r1 = teste_carry_over(dados)
    r2 = teste_dip_intraday(dados)
    r3 = teste_combinado(dados)

    plot_caixa_evolucao(dados, OUTDIR)
    plot_dip_scatter(dados, OUTDIR)

    print("\n" + "=" * 70)
    print("CONCLUÍDO")
    print(f"Resultados em: {OUTDIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
