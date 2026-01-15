"""
Stacker — Teste CDF Empírica vs Normal CDF
═══════════════════════════════════════════════════════════════════════

Protocolo idêntico ao backtest.py:
  - dados_btcbrl.csv (2.061 dias)
  - janela 200, custo 0.25%, base dinâmico
  - sem carry, sem dip
  - alphas: 0.15, 0.25, 0.40

Única mudança: mult_ecdf usa percentileofscore dos z-scores
históricos da janela em vez de phi(z).
"""
import math
import calendar
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.stats import percentileofscore

# ═══════════════════════════════════════════════════════════════════════
# IMPORTAR ENGINE ORIGINAL
# ═══════════════════════════════════════════════════════════════════════
sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest import (
    carregar_dados, DiaResultado, ResultadoEstrategia,
    calcular_metricas, bootstrap_custo_medio, phi, mult_cdf,
    _calcular_z_absoluto, _fmt_brl,
)


# ═══════════════════════════════════════════════════════════════════════
# MULT ECDF
# ═══════════════════════════════════════════════════════════════════════

def mult_ecdf(z: float, z_historico: np.ndarray, alpha: float = 0.25) -> float:
    """
    Multiplicador usando CDF empírica dos z-scores observados.
    Substitui phi(z) por percentileofscore(z_historico, z).
    Resto da fórmula idêntico a mult_cdf.
    """
    # percentileofscore: % de valores em z_historico que são <= z
    pct = percentileofscore(z_historico, z, kind='weak') / 100.0

    # Mesmo tratamento de tail que mult_cdf
    tail = pct if z <= 0 else 1.0 - pct
    tail = max(tail, 0.001)

    raridade = (0.5 / tail) ** alpha
    return raridade if z <= 0 else 1.0 / raridade


# ═══════════════════════════════════════════════════════════════════════
# SIMULAÇÃO COM ECDF (cópia exata de simular_estrategia, só troca mult)
# ═══════════════════════════════════════════════════════════════════════

def simular_ecdf(
    precos: pd.DataFrame,
    alpha: float,
    orcamento_mensal: float = 1500.0,
    janela: int = 200,
    custo_trade: float = 0.0025,
    nome: str = None,
) -> ResultadoEstrategia:
    """
    Idêntico a simular_estrategia(modo_z='absoluto', base_tipo='dinamico'),
    exceto que usa mult_ecdf em vez de mult_cdf.

    O z-score é calculado igual. A diferença está APENAS em como
    o z é convertido em tail probability.
    """
    if nome is None:
        nome = f"ECDF α={alpha}"

    closes = precos["close"].values
    datas = precos.index
    n = len(closes)

    resultado = ResultadoEstrategia(nome=nome, alpha=alpha)

    # Estado — idêntico ao backtest.py
    total_brl = 0.0
    total_btc = 0.0
    saldo_caixa = orcamento_mensal
    gasto_mes = 0.0
    mes_atual = datas[janela].month if n > janela else 1
    ano_atual = datas[janela].year if n > janela else 2018

    # Acumula z-scores para ECDF
    z_historico = []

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

        # Acumula z no histórico
        z_historico.append(z)

        # Multiplicador — AQUI É A ÚNICA DIFERENÇA
        if alpha == 0:
            mult = 1.0
        else:
            z_hist_arr = np.array(z_historico)
            mult = mult_ecdf(z, z_hist_arr, alpha)

        # Aporte — EXATAMENTE igual
        aporte_bruto = base * mult
        aporte_real = min(aporte_bruto, saldo_caixa)
        aporte_real = max(0.0, aporte_real)

        aporte_liquido = aporte_real * (1 - custo_trade)
        btc_comprado = aporte_liquido / preco if preco > 0 else 0

        # Atualiza estado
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
# VARIANTE: ECDF com janela fixa (só últimos 200 z-scores)
# ═══════════════════════════════════════════════════════════════════════

def simular_ecdf_janela(
    precos: pd.DataFrame,
    alpha: float,
    orcamento_mensal: float = 1500.0,
    janela: int = 200,
    custo_trade: float = 0.0025,
    nome: str = None,
) -> ResultadoEstrategia:
    """
    ECDF usando apenas os últimos `janela` z-scores (rolling window).
    Mais coerente com o modelo: a MM e sigma são rolling, a ECDF também.
    """
    if nome is None:
        nome = f"ECDF janela α={alpha}"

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

    # Buffer circular de z-scores
    from collections import deque
    z_buffer = deque(maxlen=janela)

    for i in range(janela, n):
        dt = datas[i]
        preco = closes[i]
        dia = dt.day
        mes = dt.month
        ano = dt.year

        if mes != mes_atual or ano != ano_atual:
            saldo_caixa = min(saldo_caixa + orcamento_mensal, orcamento_mensal)
            gasto_mes = 0.0
            mes_atual = mes
            ano_atual = ano

        dias_no_mes = calendar.monthrange(ano, mes)[1]
        dias_restantes = dias_no_mes - dia + 1
        saldo_orc = max(0.0, orcamento_mensal - gasto_mes)
        base = saldo_orc / dias_restantes if dias_restantes > 0 else 0

        window = closes[i - janela:i]
        mm = np.mean(window)
        sigma = np.std(window, ddof=1)
        z = _calcular_z_absoluto(preco, mm, sigma)

        z_buffer.append(z)

        if alpha == 0:
            mult = 1.0
        elif len(z_buffer) < 30:
            # Fallback para normal nos primeiros dias (ECDF instável)
            mult = mult_cdf(z, alpha)
        else:
            z_hist_arr = np.array(z_buffer)
            mult = mult_ecdf(z, z_hist_arr, alpha)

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
    print("STACKER — TESTE CDF EMPÍRICA vs NORMAL CDF")
    print("=" * 70)
    print()

    # Carregar dados — mesmo CSV
    _root = Path(__file__).resolve().parent.parent
    precos = carregar_dados(str(_root / "data" / "dados_btcbrl.csv"))
    print(f"Período: {precos.index[0].date()} → {precos.index[-1].date()}")
    print(f"Dias:    {len(precos)}")
    print(f"Protocolo: janela=200, custo=0.25%, base=dinâmico, sem carry, sem dip")
    print()

    ALPHAS = [0.15, 0.25, 0.40]
    ORC = 1500.0
    CUSTO = 0.0025
    JANELA = 200

    # ── Rodar Normal (baseline — deve reproduzir números do paper) ────
    print("[1/4] Normal CDF (baseline)...")
    from backtest import simular_estrategia

    r_dca = simular_estrategia(
        precos, alpha=0, orcamento_mensal=ORC,
        janela=JANELA, custo_trade=CUSTO, nome="DCA puro"
    )
    m_dca = calcular_metricas(r_dca)

    normais = {}
    for alpha in ALPHAS:
        r = simular_estrategia(
            precos, alpha=alpha, orcamento_mensal=ORC,
            janela=JANELA, custo_trade=CUSTO,
            nome=f"Normal α={alpha:.2f}"
        )
        normais[alpha] = r

    # ── Rodar ECDF (acumulativo — todos os z-scores desde o início) ───
    print("[2/4] ECDF acumulativa...")
    ecdfs_acum = {}
    for alpha in ALPHAS:
        r = simular_ecdf(
            precos, alpha=alpha, orcamento_mensal=ORC,
            janela=JANELA, custo_trade=CUSTO,
            nome=f"ECDF acum α={alpha:.2f}"
        )
        ecdfs_acum[alpha] = r

    # ── Rodar ECDF janela (rolling — últimos 200 z-scores) ────────────
    print("[3/4] ECDF janela rolling (200 z-scores)...")
    ecdfs_janela = {}
    for alpha in ALPHAS:
        r = simular_ecdf_janela(
            precos, alpha=alpha, orcamento_mensal=ORC,
            janela=JANELA, custo_trade=CUSTO,
            nome=f"ECDF jan α={alpha:.2f}"
        )
        ecdfs_janela[alpha] = r

    # ── Resultados ────────────────────────────────────────────────────
    print()
    print("=" * 90)
    print("RESULTADOS")
    print("=" * 90)
    print()

    custo_dca = m_dca.custo_medio
    print(f"DCA puro: custo médio = R$ {_fmt_brl(custo_dca)}")
    print()

    header = f"{'Variante':<28} {'Custo Médio':>14} {'Δ vs DCA':>10} {'Δ vs Normal':>12} {'Sats/R$1k':>10}"
    print(header)
    print("─" * len(header))

    for alpha in ALPHAS:
        print(f"\n── α = {alpha:.2f} ──")

        # Normal
        mn = calcular_metricas(normais[alpha])
        delta_n = (custo_dca / mn.custo_medio - 1) * 100
        print(f"  {'Normal CDF':<26} {_fmt_brl(mn.custo_medio):>14} {delta_n:>+9.2f}% {'—':>12} {mn.btc_por_1000brl*1e5:>9.2f}")

        # ECDF acumulativa
        me_a = calcular_metricas(ecdfs_acum[alpha])
        delta_ea = (custo_dca / me_a.custo_medio - 1) * 100
        delta_vs_n_a = delta_ea - delta_n
        print(f"  {'ECDF acumulativa':<26} {_fmt_brl(me_a.custo_medio):>14} {delta_ea:>+9.2f}% {delta_vs_n_a:>+11.2f}pp {me_a.btc_por_1000brl*1e5:>9.2f}")

        # ECDF janela
        me_j = calcular_metricas(ecdfs_janela[alpha])
        delta_ej = (custo_dca / me_j.custo_medio - 1) * 100
        delta_vs_n_j = delta_ej - delta_n
        print(f"  {'ECDF janela 200':<26} {_fmt_brl(me_j.custo_medio):>14} {delta_ej:>+9.2f}% {delta_vs_n_j:>+11.2f}pp {me_j.btc_por_1000brl*1e5:>9.2f}")

    # ── Bootstrap (α=0.25 foco) ───────────────────────────────────────
    print()
    print("=" * 70)
    print("BOOTSTRAP IC 95% — α=0.25 (5.000 amostras, blocos 30d)")
    print("=" * 70)
    print()

    for label, resultado in [
        ("DCA puro", r_dca),
        ("Normal α=0.25", normais[0.25]),
        ("ECDF acum α=0.25", ecdfs_acum[0.25]),
        ("ECDF jan α=0.25", ecdfs_janela[0.25]),
    ]:
        lo, med, hi = bootstrap_custo_medio(resultado, n_boot=5000)
        largura = hi - lo
        print(f"  {label:<25} [{_fmt_brl(lo)}, {_fmt_brl(med)}, {_fmt_brl(hi)}]  largura={_fmt_brl(largura)}")

    # ── Diagnóstico: distribuição dos multiplicadores ──────────────────
    print()
    print("=" * 70)
    print("DIAGNÓSTICO MULTIPLICADORES — α=0.25")
    print("=" * 70)
    print()

    for label, resultado in [
        ("Normal", normais[0.25]),
        ("ECDF acum", ecdfs_acum[0.25]),
        ("ECDF janela", ecdfs_janela[0.25]),
    ]:
        mults = np.array([d.multiplicador for d in resultado.dias])
        print(f"  {label:<20} média={mults.mean():.3f}  mediana={np.median(mults):.3f}  "
              f"P5={np.percentile(mults, 5):.3f}  P95={np.percentile(mults, 95):.3f}  "
              f"max={mults.max():.3f}  min={mults.min():.3f}")

    # ── Diagnóstico: tail comparison (onde divergem?) ─────────────────
    print()
    print("=" * 70)
    print("COMPARAÇÃO TAIL PROBABILITIES — amostra de z-scores")
    print("=" * 70)
    print()

    # Pega z-scores reais da simulação normal
    zs_normal = np.array([d.z_score for d in normais[0.25].dias])
    z_samples = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

    print(f"  {'z':>6}  {'Φ(z) Normal':>12}  {'ECDF(z) full':>12}  {'ECDF(z) last200':>15}  {'mult Normal':>12}  {'mult ECDF':>10}")
    print("  " + "─" * 75)

    for z_val in z_samples:
        tail_normal = phi(z_val) if z_val <= 0 else 1 - phi(z_val)
        tail_ecdf_full = percentileofscore(zs_normal, z_val, kind='weak') / 100
        if z_val > 0:
            tail_ecdf_full = 1 - tail_ecdf_full
        tail_ecdf_full = max(tail_ecdf_full, 0.001)

        # Últimos 200
        zs_last200 = zs_normal[-200:]
        tail_ecdf_200 = percentileofscore(zs_last200, z_val, kind='weak') / 100
        if z_val > 0:
            tail_ecdf_200 = 1 - tail_ecdf_200
        tail_ecdf_200 = max(tail_ecdf_200, 0.001)

        mult_n = mult_cdf(z_val, 0.25)
        tail_ef = max(tail_ecdf_full, 0.001)
        raridade_e = (0.5 / tail_ef) ** 0.25
        mult_e = raridade_e if z_val <= 0 else 1.0 / raridade_e

        print(f"  {z_val:>+6.1f}  {tail_normal:>12.4f}  {tail_ecdf_full:>12.4f}  {tail_ecdf_200:>15.4f}  {mult_n:>12.3f}  {mult_e:>10.3f}")

    print()
    print("NOTA: se ECDF tail < Normal tail em z negativos → ECDF acha mais raro → mult maior → compra mais em dip")
    print("      se ECDF tail > Normal tail em z negativos → ECDF acha menos raro → mult menor → compra menos em dip")
    print()


if __name__ == "__main__":
    main()
