"""
Stacker — Stress test das críticas do review.

Testa 3 claims específicas:
  1. BTC/USD puro (sem câmbio) → vantagem cai para +1,2%?
  2. t-Student ν=4 no mult_cdf → vantagem cai para +0,9%?
  3. Walk-forward 2024-2026 → vantagem degrada?

Código > explicação.
"""
import sys
from pathlib import Path
_SCRIPTS = Path(__file__).resolve().parent
_ROOT = _SCRIPTS.parent
sys.path.insert(0, str(_SCRIPTS))

import math
import numpy as np
import pandas as pd

from backtest import (
    carregar_dados, simular_estrategia, calcular_metricas,
    phi, mult_cdf, _fmt_brl,
)


# ═══════════════════════════════════════════════════════════════════════
# t-Student mult_cdf
# ═══════════════════════════════════════════════════════════════════════

from scipy import stats as sp_stats

def mult_cdf_t(z: float, alpha: float = 0.25, nu: float = 4.0) -> float:
    """Multiplicador usando CDF da t-Student em vez da normal."""
    tail = sp_stats.t.cdf(z, df=nu) if z <= 0 else 1 - sp_stats.t.cdf(z, df=nu)
    tail = max(tail, 0.001)
    raridade = (0.5 / tail) ** alpha
    return raridade if z <= 0 else 1 / raridade


# Monkey-patch para testar t-Student no engine existente
import backtest as bt

_original_mult_cdf = bt.mult_cdf


def _patch_t_student(nu=4.0):
    """Substitui mult_cdf global por versão t-Student."""
    def _mult_t(z, alpha=0.25):
        return mult_cdf_t(z, alpha, nu)
    bt.mult_cdf = _mult_t


def _restore_normal():
    """Restaura mult_cdf original (normal)."""
    bt.mult_cdf = _original_mult_cdf


# ═══════════════════════════════════════════════════════════════════════
# Carregar dados
# ═══════════════════════════════════════════════════════════════════════

def carregar_btcusd(caminho: str) -> pd.DataFrame:
    """Carrega CSV BTC/USD do CryptoDataDownload."""
    df = pd.read_csv(caminho, skiprows=1)  # skip attribution line
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset="date")
    df = df.set_index("date")
    df = df[["close"]].dropna()
    df["close"] = df["close"].astype(float)
    return df


# ═══════════════════════════════════════════════════════════════════════
# Testes
# ═══════════════════════════════════════════════════════════════════════

def teste_btcusd_puro(precos_usd: pd.DataFrame, precos_brl: pd.DataFrame):
    """Claim 1: BTC/USD puro → vantagem cai para +1,2%?"""
    print("=" * 60)
    print("TESTE 1: BTC/USD PURO (sem câmbio)")
    print("=" * 60)

    # Alinhar período com BTC/BRL
    inicio = precos_brl.index[0]
    fim = precos_brl.index[-1]
    mask = (precos_usd.index >= inicio) & (precos_usd.index <= fim)
    precos_usd_aligned = precos_usd[mask]

    print(f"BTC/USD: {precos_usd_aligned.index[0].date()} → {precos_usd_aligned.index[-1].date()} ({len(precos_usd_aligned)} dias)")
    print(f"BTC/BRL: {precos_brl.index[0].date()} → {precos_brl.index[-1].date()} ({len(precos_brl)} dias)")
    print()

    # Rodar ambos
    resultados = {}

    for label, precos in [("BTC/BRL", precos_brl), ("BTC/USD", precos_usd_aligned)]:
        r_dca = simular_estrategia(precos, alpha=0, orcamento_mensal=1500,
                                    janela=200, custo_trade=0.0025, nome=f"DCA {label}")
        resultados[f"DCA {label}"] = calcular_metricas(r_dca)

        for alpha in [0.15, 0.25, 0.40]:
            r = simular_estrategia(precos, alpha=alpha, orcamento_mensal=1500,
                                    janela=200, custo_trade=0.0025,
                                    nome=f"α={alpha:.2f} {label}")
            resultados[f"α={alpha:.2f} {label}"] = calcular_metricas(r)

    # Tabela comparativa
    print(f"{'Estratégia':<25} {'Custo médio':>14} {'Δ vs DCA':>10} {'BTC/1000':>10}")
    print("─" * 65)

    for par in ["BTC/BRL", "BTC/USD"]:
        custo_dca = resultados[f"DCA {par}"].custo_medio
        for key, m in resultados.items():
            if par in key:
                vant = (custo_dca / m.custo_medio - 1) * 100 if m.custo_medio > 0 else 0
                print(f"{key:<25} {_fmt_brl(m.custo_medio):>14} {vant:>+9.2f}% {m.btc_por_1000brl:>10.6f}")
        print()

    return resultados


def teste_t_student(precos_brl: pd.DataFrame):
    """Claim 2: t-Student ν=4 → vantagem cai para +0,9%?"""
    print("=" * 60)
    print("TESTE 2: t-Student ν=4 vs Normal")
    print("=" * 60)

    resultados = {}

    # Normal (baseline)
    _restore_normal()
    r_dca = simular_estrategia(precos_brl, alpha=0, orcamento_mensal=1500,
                                janela=200, custo_trade=0.0025, nome="DCA")
    resultados["DCA"] = calcular_metricas(r_dca)

    for alpha in [0.15, 0.25, 0.40]:
        r = simular_estrategia(precos_brl, alpha=alpha, orcamento_mensal=1500,
                                janela=200, custo_trade=0.0025,
                                nome=f"Normal α={alpha:.2f}")
        resultados[f"Normal α={alpha:.2f}"] = calcular_metricas(r)

    # t-Student ν=4
    _patch_t_student(nu=4.0)
    for alpha in [0.15, 0.25, 0.40]:
        r = simular_estrategia(precos_brl, alpha=alpha, orcamento_mensal=1500,
                                janela=200, custo_trade=0.0025,
                                nome=f"t-Student(4) α={alpha:.2f}")
        resultados[f"t-Student(4) α={alpha:.2f}"] = calcular_metricas(r)

    # t-Student ν=6
    _patch_t_student(nu=6.0)
    for alpha in [0.15, 0.25, 0.40]:
        r = simular_estrategia(precos_brl, alpha=alpha, orcamento_mensal=1500,
                                janela=200, custo_trade=0.0025,
                                nome=f"t-Student(6) α={alpha:.2f}")
        resultados[f"t-Student(6) α={alpha:.2f}"] = calcular_metricas(r)

    _restore_normal()

    # Tabela
    custo_dca = resultados["DCA"].custo_medio
    print(f"\n{'Estratégia':<30} {'Custo médio':>14} {'Δ vs DCA':>10}")
    print("─" * 58)
    for key in sorted(resultados.keys()):
        m = resultados[key]
        vant = (custo_dca / m.custo_medio - 1) * 100 if m.custo_medio > 0 else 0
        print(f"{key:<30} {_fmt_brl(m.custo_medio):>14} {vant:>+9.2f}%")

    return resultados


def teste_walk_forward(precos_brl: pd.DataFrame):
    """Claim 3: Walk-forward 2024-2026 → vantagem degrada?"""
    print("\n" + "=" * 60)
    print("TESTE 3: WALK-FORWARD POR SUB-PERÍODO")
    print("=" * 60)

    periodos = [
        ("2018–2020", "2018-01-01", "2020-12-31"),
        ("2021–2022", "2020-01-01", "2022-12-31"),  # warmup desde 2020
        ("2023–2024", "2022-01-01", "2024-12-31"),  # warmup desde 2022
        ("2025–2026", "2024-01-01", "2026-12-31"),  # warmup desde 2024
    ]

    print(f"\n{'Período':<12} {'DCA custo':>14} {'α=0.25 custo':>14} {'Δ':>8} {'α=0.40 custo':>14} {'Δ':>8}")
    print("─" * 76)

    for nome, inicio, fim in periodos:
        mask = (precos_brl.index >= inicio) & (precos_brl.index <= fim)
        sub = precos_brl[mask]

        if len(sub) < 250:
            print(f"{nome:<12} dados insuficientes ({len(sub)} dias)")
            continue

        r_dca = simular_estrategia(sub, alpha=0, orcamento_mensal=1500,
                                    janela=200, custo_trade=0.0025, nome="DCA")
        m_dca = calcular_metricas(r_dca)

        r_25 = simular_estrategia(sub, alpha=0.25, orcamento_mensal=1500,
                                   janela=200, custo_trade=0.0025, nome="α=0.25")
        m_25 = calcular_metricas(r_25)

        r_40 = simular_estrategia(sub, alpha=0.40, orcamento_mensal=1500,
                                   janela=200, custo_trade=0.0025, nome="α=0.40")
        m_40 = calcular_metricas(r_40)

        v25 = (m_dca.custo_medio / m_25.custo_medio - 1) * 100
        v40 = (m_dca.custo_medio / m_40.custo_medio - 1) * 100

        print(f"{nome:<12} {_fmt_brl(m_dca.custo_medio):>14} {_fmt_brl(m_25.custo_medio):>14} {v25:>+7.2f}% {_fmt_brl(m_40.custo_medio):>14} {v40:>+7.2f}%")

    # Kurtosis empírica por sub-período
    print(f"\n{'Período':<12} {'Kurtosis':>10} {'z_min':>8} {'z_max':>8} {'dias |z|>3':>12}")
    print("─" * 52)

    for nome, inicio, fim in periodos:
        mask = (precos_brl.index >= inicio) & (precos_brl.index <= fim)
        sub = precos_brl[mask]
        if len(sub) < 250:
            continue

        closes = sub["close"].values
        # Rolling z-scores
        zs = []
        for i in range(200, len(closes)):
            window = closes[i-200:i]
            mm = np.mean(window)
            sigma = np.std(window, ddof=1)
            if sigma > 0:
                zs.append((closes[i] - mm) / sigma)

        zs = np.array(zs)
        returns = np.diff(np.log(closes[200:]))
        kurt = float(sp_stats.kurtosis(returns, fisher=True))  # excess kurtosis

        print(f"{nome:<12} {kurt:>10.2f} {np.min(zs):>+7.2f} {np.max(zs):>+7.2f} {np.sum(np.abs(zs) > 3):>12}")


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("STACKER — STRESS TEST DAS CRÍTICAS DO REVIEW")
    print("=" * 60)
    print()

    precos_brl = carregar_dados(str(_ROOT / "data" / "dados_btcbrl.csv"))
    precos_usd = carregar_btcusd(str(_ROOT / "data" / "btcusd_raw.csv"))

    print(f"BTC/BRL: {len(precos_brl)} dias")
    print(f"BTC/USD: {len(precos_usd)} dias")
    print()

    # Teste 1: BTC/USD puro
    r1 = teste_btcusd_puro(precos_usd, precos_brl)

    # Teste 2: t-Student
    r2 = teste_t_student(precos_brl)

    # Teste 3: Walk-forward
    teste_walk_forward(precos_brl)

    print("\n" + "=" * 60)
    print("FIM DOS TESTES")
    print("=" * 60)


if __name__ == "__main__":
    main()
