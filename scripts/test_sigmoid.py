"""
Stacker — Teste Sigmoide vs Normal CDF
═══════════════════════════════════════════════════════════════════════

Protocolo idêntico ao backtest.py:
  - dados_btcbrl.csv (2.061 dias)
  - janela 200, custo 0.25%, base dinâmico
  - sem carry, sem dip
  - alphas: 0.15, 0.25, 0.40

Sigmoide logística: substitui phi(z) por 1/(1+exp(-k*z))
Testa k = 1.0, 1.5, 2.0, 2.5, 3.0
"""
import math
import calendar
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import percentileofscore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest import (
    carregar_dados, DiaResultado, ResultadoEstrategia,
    calcular_metricas, bootstrap_custo_medio, phi, mult_cdf,
    _calcular_z_absoluto, _fmt_brl, simular_estrategia,
)


# ═══════════════════════════════════════════════════════════════════════
# MULT SIGMOIDE
# ═══════════════════════════════════════════════════════════════════════

def sigmoid(z: float, k: float = 2.0) -> float:
    """CDF logística com inclinação k."""
    return 1.0 / (1.0 + math.exp(-k * z))


def mult_sigmoid(z: float, alpha: float = 0.25, k: float = 2.0) -> float:
    """
    Multiplicador usando sigmoide logística em vez de Normal CDF.
    Estrutura idêntica a mult_cdf: tail → raridade → alpha → mult.
    """
    cdf_val = sigmoid(z, k)
    tail = cdf_val if z <= 0 else 1.0 - cdf_val
    tail = max(tail, 0.001)
    raridade = (0.5 / tail) ** alpha
    return raridade if z <= 0 else 1.0 / raridade


# ═══════════════════════════════════════════════════════════════════════
# SIMULAÇÃO SIGMOIDE (cópia exata, só troca mult)
# ═══════════════════════════════════════════════════════════════════════

def simular_sigmoid(
    precos: pd.DataFrame,
    alpha: float,
    k: float = 2.0,
    orcamento_mensal: float = 1500.0,
    janela: int = 200,
    custo_trade: float = 0.0025,
    nome: str = None,
) -> ResultadoEstrategia:
    if nome is None:
        nome = f"Sigmoid k={k} α={alpha}"

    closes = precos["close"].values
    datas = precos.index
    n = len(closes)

    resultado = ResultadoEstrategia(nome=nome, alpha=alpha)

    total_brl = 0.0
    total_btc = 0.0
    saldo_caixa = orcamento_mensal
    gasto_mes = 0.0
    mes_atual = datas[janela].month if n > janela else 1
    ano_atual = datas[janela].year if n > janela else 2018

    for i in range(janela, n):
        dt = datas[i]
        preco = closes[i]
        dia = dt.day
        mes = dt.month
        ano = dt.year

        # Reset mensal — EXATAMENTE igual ao backtest.py
        if mes != mes_atual or ano != ano_atual:
            saldo_caixa = min(saldo_caixa + orcamento_mensal, orcamento_mensal)
            gasto_mes = 0.0
            mes_atual = mes
            ano_atual = ano

        # Base dinâmico — EXATAMENTE igual
        dias_no_mes = calendar.monthrange(ano, mes)[1]
        dias_restantes = dias_no_mes - dia + 1
        saldo_orc = max(0.0, orcamento_mensal - gasto_mes)
        base = saldo_orc / dias_restantes if dias_restantes > 0 else 0

        # Z-score — EXATAMENTE igual (modo absoluto)
        window = closes[i - janela:i]
        mm = np.mean(window)
        sigma = np.std(window, ddof=1)
        z = _calcular_z_absoluto(preco, mm, sigma)

        # Multiplicador — ÚNICA DIFERENÇA
        if alpha == 0:
            mult = 1.0
        else:
            mult = mult_sigmoid(z, alpha, k)

        # Aporte — EXATAMENTE igual
        aporte_bruto = base * mult
        aporte_real = min(aporte_bruto, saldo_caixa)
        aporte_real = max(0.0, aporte_real)

        aporte_liquido = aporte_real * (1 - custo_trade)
        btc_comprado = aporte_liquido / preco if preco > 0 else 0

        total_brl += aporte_real
        total_btc += btc_comprado
        gasto_mes += aporte_real
        saldo_caixa -= aporte_real

        resultado.dias.append(DiaResultado(
            data=dt,
            preco=preco,
            aporte_brl=aporte_real,
            btc_comprado=btc_comprado,
            z_score=z,
            multiplicador=mult,
            base_usado=base,
            saldo_caixa_pos=saldo_caixa,
        ))
        resultado.portfolio_values.append(total_btc * preco)

    resultado.total_brl = total_brl
    resultado.total_btc = total_btc
    resultado.sats = int(total_btc * 1e8)
    resultado.custo_medio = total_brl / total_btc if total_btc > 0 else 0

    return resultado


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("STACKER — TESTE SIGMOIDE vs NORMAL CDF")
    print("=" * 70)
    print()

    _root = Path(__file__).resolve().parent.parent
    precos = carregar_dados(str(_root / "data" / "dados_btcbrl.csv"))
    print(f"Período: {precos.index[0].date()} → {precos.index[-1].date()}")
    print(f"Dias:    {len(precos)}")
    print(f"Protocolo: janela=200, custo=0.25%, base=dinâmico, sem carry, sem dip")
    print()

    ALPHAS = [0.15, 0.25, 0.40]
    KS = [1.0, 1.5, 2.0, 2.5, 3.0]
    ORC = 1500.0
    CUSTO = 0.0025
    JANELA = 200

    # ── DCA baseline ──────────────────────────────────────────────────
    print("[1/3] DCA + Normal CDF baseline...")
    r_dca = simular_estrategia(
        precos, alpha=0, orcamento_mensal=ORC,
        janela=JANELA, custo_trade=CUSTO, nome="DCA puro"
    )
    m_dca = calcular_metricas(r_dca)
    custo_dca = m_dca.custo_medio

    normais = {}
    for alpha in ALPHAS:
        r = simular_estrategia(
            precos, alpha=alpha, orcamento_mensal=ORC,
            janela=JANELA, custo_trade=CUSTO,
            nome=f"Normal α={alpha:.2f}"
        )
        normais[alpha] = r

    # ── Sigmoides ─────────────────────────────────────────────────────
    print("[2/3] Sigmoides (k = 1.0, 1.5, 2.0, 2.5, 3.0)...")
    sigmoids = {}  # (alpha, k) → resultado
    for alpha in ALPHAS:
        for k in KS:
            r = simular_sigmoid(
                precos, alpha=alpha, k=k,
                orcamento_mensal=ORC, janela=JANELA, custo_trade=CUSTO,
                nome=f"Sigmoid k={k} α={alpha:.2f}"
            )
            sigmoids[(alpha, k)] = r

    # ── Resultados ────────────────────────────────────────────────────
    print("[3/3] Calculando métricas...")
    print()
    print("=" * 100)
    print("RESULTADOS COMPLETOS")
    print("=" * 100)
    print()
    print(f"DCA puro: custo médio = R$ {_fmt_brl(custo_dca)}")
    print()

    for alpha in ALPHAS:
        print(f"{'─' * 95}")
        print(f"  α = {alpha:.2f}")
        print(f"{'─' * 95}")

        mn = calcular_metricas(normais[alpha])
        delta_n = (custo_dca / mn.custo_medio - 1) * 100
        print(f"  {'Normal CDF':<25} custo={_fmt_brl(mn.custo_medio):>14}  Δ vs DCA={delta_n:>+7.2f}%  Δ vs Normal={'—':>10}  sats/1k={mn.btc_por_1000brl*1e5:>8.2f}")

        for k in KS:
            ms = calcular_metricas(sigmoids[(alpha, k)])
            delta_s = (custo_dca / ms.custo_medio - 1) * 100
            delta_vs_n = delta_s - delta_n
            print(f"  {'Sigmoid k=' + str(k):<25} custo={_fmt_brl(ms.custo_medio):>14}  Δ vs DCA={delta_s:>+7.2f}%  Δ vs Normal={delta_vs_n:>+9.2f}pp  sats/1k={ms.btc_por_1000brl*1e5:>8.2f}")

    # ── Bootstrap α=0.25 ──────────────────────────────────────────────
    print()
    print("=" * 70)
    print("BOOTSTRAP IC 95% — α=0.25 (5.000 amostras, blocos 30d)")
    print("=" * 70)
    print()

    boot_targets = [
        ("DCA puro", r_dca),
        ("Normal α=0.25", normais[0.25]),
    ]
    for k in KS:
        boot_targets.append((f"Sigmoid k={k} α=0.25", sigmoids[(0.25, k)]))

    for label, resultado in boot_targets:
        lo, med, hi = bootstrap_custo_medio(resultado, n_boot=5000)
        largura = hi - lo
        print(f"  {label:<28} [{_fmt_brl(lo)}, {_fmt_brl(med)}, {_fmt_brl(hi)}]  largura={_fmt_brl(largura)}")

    # ── Diagnóstico tail probabilities ────────────────────────────────
    print()
    print("=" * 90)
    print("COMPARAÇÃO TAIL PROBABILITIES — Normal vs Sigmoide")
    print("=" * 90)
    print()

    z_samples = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

    header = f"  {'z':>6}  {'Normal':>8}"
    for k in KS:
        header += f"  {'k='+str(k):>8}"
    header += f"  {'m_Normal':>9}"
    for k in [2.0, 3.0]:
        header += f"  {'m_k='+str(k):>9}"
    print(header)
    print("  " + "─" * (len(header) - 2))

    for z_val in z_samples:
        tail_n = phi(z_val) if z_val <= 0 else 1 - phi(z_val)
        tails_s = {}
        for k in KS:
            cdf_s = sigmoid(z_val, k)
            tail_s = cdf_s if z_val <= 0 else 1 - cdf_s
            tails_s[k] = tail_s

        mult_n = mult_cdf(z_val, 0.25)
        mults_s = {}
        for k in [2.0, 3.0]:
            mults_s[k] = mult_sigmoid(z_val, 0.25, k)

        line = f"  {z_val:>+6.1f}  {tail_n:>8.4f}"
        for k in KS:
            line += f"  {tails_s[k]:>8.4f}"
        line += f"  {mult_n:>9.3f}"
        for k in [2.0, 3.0]:
            line += f"  {mults_s[k]:>9.3f}"
        print(line)

    # ── Diagnóstico multiplicadores ───────────────────────────────────
    print()
    print("=" * 70)
    print("DIAGNÓSTICO MULTIPLICADORES — α=0.25")
    print("=" * 70)
    print()

    diag_targets = [("Normal", normais[0.25])]
    for k in KS:
        diag_targets.append((f"Sigmoid k={k}", sigmoids[(0.25, k)]))

    for label, resultado in diag_targets:
        mults = np.array([d.multiplicador for d in resultado.dias])
        print(f"  {label:<20} média={mults.mean():.3f}  mediana={np.median(mults):.3f}  "
              f"P5={np.percentile(mults, 5):.3f}  P95={np.percentile(mults, 95):.3f}  "
              f"max={mults.max():.3f}")

    print()


if __name__ == "__main__":
    main()
