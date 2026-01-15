"""
Stacker v3 — Backtest Engine
═══════════════════════════════════════════════════════════════════════

Validação empírica do modelo Inverse Tail Probability Weighting.
Compara Stacker (vários alphas, definições de z) contra DCA puro.

Uso:
    python backtest.py dados_btcbrl.csv

CSV esperado: date,close (YYYY-MM-DD, preço de fechamento BTC/BRL ou BTC/USD)

Saídas:
    results/  — PNGs dos gráficos + CSV com métricas + resumo markdown

Dependências: pandas, numpy, matplotlib, scipy
"""
import math
import argparse
import calendar
import os
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats as sp_stats


# ═══════════════════════════════════════════════════════════════════════
# MODELO (cópia standalone de modelo.py — sem imports do projeto)
# ═══════════════════════════════════════════════════════════════════════

# CANONICAL: ../core.py — manter sincronizado. Cópia local pra standalone/portabilidade.
def phi(z: float) -> float:
    """CDF da distribuição normal padrão."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def mult_cdf(z: float, alpha: float = 0.25) -> float:
    """Multiplicador baseado na raridade estatística."""
    tail = phi(z) if z <= 0 else 1 - phi(z)
    tail = max(tail, 0.001)
    raridade = (0.5 / tail) ** alpha
    return raridade if z <= 0 else 1 / raridade


# ═══════════════════════════════════════════════════════════════════════
# DADOS
# ═══════════════════════════════════════════════════════════════════════

def carregar_dados(caminho: str) -> pd.DataFrame:
    """
    Carrega CSV com colunas date,close.
    Retorna DataFrame indexado por data, coluna 'close'.
    """
    df = pd.read_csv(caminho, parse_dates=["date"])
    df = df.sort_values("date").drop_duplicates(subset="date")
    df = df.set_index("date")
    df = df[["close"]].dropna()

    if len(df) < 250:
        print(f"[AVISO] Apenas {len(df)} dias de dados. Mínimo recomendado: 250 (200 warmup + 50 teste).")

    return df


def gerar_dados_sinteticos(dias: int = 2500, seed: int = 42) -> pd.DataFrame:
    """
    Gera série sintética com propriedades similares a BTC (para testes rápidos).
    GBM com volatilidade variável + jumps ocasionais.
    """
    rng = np.random.default_rng(seed)
    mu_anual = 0.60        # drift ~60% a.a. (BTC histórico)
    sigma_anual = 0.70     # vol ~70% a.a.
    dt = 1 / 365
    preco = 50_000.0       # preço inicial
    precos = [preco]

    for _ in range(dias - 1):
        # Volatilidade variável (regime switching simplificado)
        vol = sigma_anual * (1 + 0.5 * rng.standard_normal())
        vol = max(0.2, min(1.5, vol))
        retorno = (mu_anual - 0.5 * vol**2) * dt + vol * math.sqrt(dt) * rng.standard_normal()
        # Jump ocasional (~2% chance por dia)
        if rng.random() < 0.02:
            retorno += rng.standard_normal() * 0.05
        preco *= math.exp(retorno)
        precos.append(preco)

    datas = pd.date_range(start="2018-01-01", periods=dias, freq="D")
    return pd.DataFrame({"close": precos}, index=datas)


# ═══════════════════════════════════════════════════════════════════════
# ESTRATÉGIAS
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class DiaResultado:
    """Resultado de um dia de simulação."""
    data: date
    preco: float
    aporte_brl: float
    btc_comprado: float
    z_score: float
    multiplicador: float
    base_usado: float
    saldo_caixa_pos: float


@dataclass
class ResultadoEstrategia:
    """Resultado completo de uma estratégia."""
    nome: str
    alpha: float
    dias: list = field(default_factory=list)
    total_brl: float = 0.0
    total_btc: float = 0.0
    custo_medio: float = 0.0
    # Preenchidos após simulação
    sats: int = 0
    portfolio_values: list = field(default_factory=list)


def _calcular_z_absoluto(preco: float, mm: float, sigma: float) -> float:
    """Z-score em preço absoluto (atual do Stacker)."""
    if sigma == 0:
        return 0.0
    return (preco - mm) / sigma


def _calcular_z_log(preco: float, log_mm: float, log_sigma: float) -> float:
    """Z-score em log-prices."""
    if log_sigma == 0:
        return 0.0
    return (math.log(preco) - log_mm) / log_sigma


def simular_estrategia(
    precos: pd.DataFrame,
    alpha: float,
    orcamento_mensal: float,
    janela: int = 200,
    custo_trade: float = 0.0025,  # 0.25%
    modo_z: str = "absoluto",     # "absoluto" ou "log"
    base_tipo: str = "dinamico",  # "dinamico" ou "fixo"
    nome: str = None,
    mult_cap: float = None,       # cap no multiplicador (None = sem cap)
) -> ResultadoEstrategia:
    """
    Simula uma estratégia Stacker sobre a série de preços.

    Parâmetros:
        precos: DataFrame com coluna 'close', indexado por data
        alpha: agressividade (0 = DCA puro)
        orcamento_mensal: orçamento em BRL
        janela: janela da média móvel (200)
        custo_trade: custo por operação (percentual)
        modo_z: "absoluto" (preço) ou "log" (log-prices)
        base_tipo: "dinamico" (saldo/dias_restantes) ou "fixo" (orcamento/30)
        nome: label da estratégia
        mult_cap: teto do multiplicador (None = sem limite)

    Retorna:
        ResultadoEstrategia com todos os dados dia a dia
    """
    if nome is None:
        nome = f"Stacker α={alpha} {modo_z} {base_tipo}"

    closes = precos["close"].values
    datas = precos.index
    n = len(closes)

    resultado = ResultadoEstrategia(nome=nome, alpha=alpha)

    # Estado
    total_brl = 0.0
    total_btc = 0.0
    saldo_caixa = orcamento_mensal  # começa com 1 mês
    gasto_mes = 0.0
    mes_atual = datas[janela].month if n > janela else 1
    ano_atual = datas[janela].year if n > janela else 2018

    for i in range(janela, n):
        dt = datas[i]
        preco = closes[i]
        dia = dt.day
        mes = dt.month
        ano = dt.year

        # Reset mensal
        if mes != mes_atual or ano != ano_atual:
            # Recarrega caixa no início do mês
            saldo_caixa = min(saldo_caixa + orcamento_mensal, orcamento_mensal)
            gasto_mes = 0.0
            mes_atual = mes
            ano_atual = ano

        # Calcula base
        dias_no_mes = calendar.monthrange(ano, mes)[1]
        dias_restantes = dias_no_mes - dia + 1

        if base_tipo == "dinamico":
            saldo_orc = max(0.0, orcamento_mensal - gasto_mes)
            base = saldo_orc / dias_restantes if dias_restantes > 0 else 0
        else:  # fixo
            base = orcamento_mensal / dias_no_mes

        # Calcula z-score
        window = closes[i - janela:i]

        if modo_z == "log":
            log_window = np.log(window)
            log_mm = np.mean(log_window)
            log_sigma = np.std(log_window, ddof=1)
            z = _calcular_z_log(preco, log_mm, log_sigma)
        else:  # absoluto
            mm = np.mean(window)
            sigma = np.std(window, ddof=1)
            z = _calcular_z_absoluto(preco, mm, sigma)

        # Calcula multiplicador
        if alpha == 0:
            mult = 1.0  # DCA puro
        else:
            mult = mult_cdf(z, alpha)

        if mult_cap is not None:
            mult = min(mult, mult_cap)

        # Aporte
        aporte_bruto = base * mult
        aporte_real = min(aporte_bruto, saldo_caixa)
        aporte_real = max(0.0, aporte_real)

        # Custo de execução
        aporte_liquido = aporte_real * (1 - custo_trade)
        btc_comprado = aporte_liquido / preco if preco > 0 else 0

        # Atualiza estado
        total_brl += aporte_real
        total_btc += btc_comprado
        gasto_mes += aporte_real
        saldo_caixa -= aporte_real

        # Registra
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

        # Portfolio value (mark-to-market)
        resultado.portfolio_values.append(total_btc * preco)

    resultado.total_brl = total_brl
    resultado.total_btc = total_btc
    resultado.sats = int(total_btc * 1e8)
    resultado.custo_medio = total_brl / total_btc if total_btc > 0 else 0

    return resultado


# ═══════════════════════════════════════════════════════════════════════
# MÉTRICAS
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class Metricas:
    nome: str
    alpha: float
    num_dias: int
    capital_investido: float
    btc_acumulado: float
    sats: int
    custo_medio: float
    preco_final: float
    valor_portfolio: float
    retorno_total_pct: float
    btc_por_1000brl: float       # eficiência de capital
    # Risk
    max_drawdown_portfolio: float
    sharpe: float
    sortino: float
    # Distribuição de multiplicadores
    mult_media: float
    mult_mediana: float
    mult_p5: float
    mult_p95: float
    # Z-score stats
    z_media: float
    z_std: float
    # Dias com caixa esgotado
    dias_caixa_zero: int
    # Aporte stats
    aporte_medio: float
    aporte_max: float
    aporte_min_positivo: float


def calcular_metricas(r: ResultadoEstrategia) -> Metricas:
    """Calcula métricas completas para uma estratégia."""
    if not r.dias:
        raise ValueError(f"Estratégia '{r.nome}' sem dados")

    aportes = np.array([d.aporte_brl for d in r.dias])
    mults = np.array([d.multiplicador for d in r.dias])
    zs = np.array([d.z_score for d in r.dias])
    pvs = np.array(r.portfolio_values)
    preco_final = r.dias[-1].preco

    # Drawdown do portfolio
    running_max = np.maximum.accumulate(pvs)
    drawdowns = (pvs - running_max) / np.where(running_max > 0, running_max, 1)
    max_dd = float(np.min(drawdowns))

    # Returns diários do portfolio (para Sharpe/Sortino)
    pv_series = pd.Series(pvs)
    daily_returns = pv_series.pct_change().dropna()

    # Sharpe (anualizado)
    if len(daily_returns) > 30 and daily_returns.std() > 0:
        sharpe = float(daily_returns.mean() / daily_returns.std() * np.sqrt(365))
    else:
        sharpe = 0.0

    # Sortino (anualizado, downside deviation)
    neg_returns = daily_returns[daily_returns < 0]
    if len(neg_returns) > 10 and neg_returns.std() > 0:
        sortino = float(daily_returns.mean() / neg_returns.std() * np.sqrt(365))
    else:
        sortino = 0.0

    # Dias com caixa zerado
    dias_zero = sum(1 for d in r.dias if d.saldo_caixa_pos < 1.0)

    # Aportes positivos
    aportes_pos = aportes[aportes > 0]

    return Metricas(
        nome=r.nome,
        alpha=r.alpha,
        num_dias=len(r.dias),
        capital_investido=r.total_brl,
        btc_acumulado=r.total_btc,
        sats=r.sats,
        custo_medio=r.custo_medio,
        preco_final=preco_final,
        valor_portfolio=r.total_btc * preco_final,
        retorno_total_pct=(r.total_btc * preco_final / r.total_brl - 1) * 100 if r.total_brl > 0 else 0,
        btc_por_1000brl=(r.total_btc / r.total_brl * 1000) if r.total_brl > 0 else 0,
        max_drawdown_portfolio=max_dd,
        sharpe=sharpe,
        sortino=sortino,
        mult_media=float(np.mean(mults)),
        mult_mediana=float(np.median(mults)),
        mult_p5=float(np.percentile(mults, 5)),
        mult_p95=float(np.percentile(mults, 95)),
        z_media=float(np.mean(zs)),
        z_std=float(np.std(zs)),
        dias_caixa_zero=dias_zero,
        aporte_medio=float(np.mean(aportes_pos)) if len(aportes_pos) > 0 else 0,
        aporte_max=float(np.max(aportes_pos)) if len(aportes_pos) > 0 else 0,
        aporte_min_positivo=float(np.min(aportes_pos)) if len(aportes_pos) > 0 else 0,
    )


def bootstrap_custo_medio(r: ResultadoEstrategia, n_boot: int = 5000, ci: float = 0.95) -> tuple:
    """
    Bootstrap do custo médio para intervalos de confiança.
    Reamostra blocos de 30 dias para preservar autocorrelação.
    """
    dias = r.dias
    n = len(dias)
    block_size = 30
    n_blocks = n // block_size

    if n_blocks < 5:
        return r.custo_medio, r.custo_medio, r.custo_medio

    # Cria blocos
    blocos = []
    for i in range(n_blocks):
        start = i * block_size
        end = start + block_size
        blocos.append(dias[start:end])

    rng = np.random.default_rng(42)
    custos = []

    for _ in range(n_boot):
        # Reamostra blocos com reposição
        indices = rng.integers(0, n_blocks, size=n_blocks)
        total_brl = 0
        total_btc = 0
        for idx in indices:
            for d in blocos[idx]:
                total_brl += d.aporte_brl
                total_btc += d.btc_comprado
        if total_btc > 0:
            custos.append(total_brl / total_btc)

    custos = np.array(custos)
    alpha_half = (1 - ci) / 2
    return (
        float(np.percentile(custos, alpha_half * 100)),
        float(np.median(custos)),
        float(np.percentile(custos, (1 - alpha_half) * 100)),
    )


# ═══════════════════════════════════════════════════════════════════════
# ANÁLISE POR REGIME
# ═══════════════════════════════════════════════════════════════════════

def classificar_regimes(precos: pd.DataFrame, janela_tendencia: int = 60) -> pd.Series:
    """
    Classifica cada dia como bull/bear/lateral baseado na tendência de N dias.
    Bull: retorno > +20% anualizado
    Bear: retorno < -20% anualizado
    Lateral: entre -20% e +20%
    """
    closes = precos["close"]
    retorno = closes.pct_change(janela_tendencia)
    retorno_anual = retorno * (365 / janela_tendencia)

    regime = pd.Series("lateral", index=precos.index)
    regime[retorno_anual > 0.20] = "bull"
    regime[retorno_anual < -0.20] = "bear"

    return regime


def metricas_por_regime(
    resultado: ResultadoEstrategia,
    regimes: pd.Series,
) -> dict:
    """Calcula custo médio e capital alocado por regime."""
    out = {}
    for regime in ["bull", "bear", "lateral"]:
        brl = 0
        btc = 0
        count = 0
        for d in resultado.dias:
            dt = d.data
            if dt in regimes.index and regimes.loc[dt] == regime:
                brl += d.aporte_brl
                btc += d.btc_comprado
                count += 1
        custo = brl / btc if btc > 0 else 0
        out[regime] = {
            "dias": count,
            "capital_brl": round(brl, 2),
            "btc": round(btc, 8),
            "custo_medio": round(custo, 2),
            "pct_capital": round(brl / resultado.total_brl * 100, 1) if resultado.total_brl > 0 else 0,
        }
    return out


# ═══════════════════════════════════════════════════════════════════════
# VISUALIZAÇÕES
# ═══════════════════════════════════════════════════════════════════════

# Style
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#0d1117",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#c9d1d9",
    "text.color":       "#c9d1d9",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "grid.color":       "#21262d",
    "grid.alpha":       0.8,
    "legend.facecolor": "#161b22",
    "legend.edgecolor": "#30363d",
    "font.size":        10,
    "figure.dpi":       150,
})

CORES = {
    "DCA puro":   "#8b949e",
    0.15:         "#58a6ff",
    0.25:         "#3fb950",
    0.40:         "#f0883e",
    "log":        "#bc8cff",
    "base_fixo":  "#f778ba",
}


def _cor(resultado: ResultadoEstrategia) -> str:
    if "DCA" in resultado.nome:
        return CORES["DCA puro"]
    if "log" in resultado.nome:
        return CORES.get("log", "#bc8cff")
    if "fixo" in resultado.nome:
        return CORES.get("base_fixo", "#f778ba")
    return CORES.get(resultado.alpha, "#c9d1d9")


def plot_custo_medio_evolucao(resultados: list[ResultadoEstrategia], outdir: Path):
    """Evolução do custo médio por unidade ao longo do tempo."""
    fig, ax = plt.subplots(figsize=(14, 6))

    for r in resultados:
        custos = []
        brl_acc = 0
        btc_acc = 0
        datas = []
        for d in r.dias:
            brl_acc += d.aporte_brl
            btc_acc += d.btc_comprado
            custos.append(brl_acc / btc_acc if btc_acc > 0 else 0)
            datas.append(d.data)
        ax.plot(datas, custos, label=r.nome, color=_cor(r), alpha=0.85, linewidth=1.2)

    # Preço de mercado
    datas_mercado = [d.data for d in resultados[0].dias]
    precos_mercado = [d.preco for d in resultados[0].dias]
    ax.plot(datas_mercado, precos_mercado, label="Preço BTC", color="#484f58",
            alpha=0.4, linewidth=0.8, linestyle="--")

    ax.set_title("Evolução do custo médio por BTC", fontsize=13, fontweight="bold")
    ax.set_ylabel("BRL / BTC")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    fig.tight_layout()
    fig.savefig(outdir / "01_custo_medio_evolucao.png")
    plt.close(fig)


def plot_btc_acumulado(resultados: list[ResultadoEstrategia], outdir: Path):
    """BTC acumulado ao longo do tempo."""
    fig, ax = plt.subplots(figsize=(14, 6))

    for r in resultados:
        btc_acc = []
        datas = []
        acc = 0
        for d in r.dias:
            acc += d.btc_comprado
            btc_acc.append(acc)
            datas.append(d.data)
        ax.plot(datas, btc_acc, label=r.nome, color=_cor(r), alpha=0.85, linewidth=1.2)

    ax.set_title("BTC acumulado", fontsize=13, fontweight="bold")
    ax.set_ylabel("BTC")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(outdir / "02_btc_acumulado.png")
    plt.close(fig)


def plot_multiplicadores(resultados: list[ResultadoEstrategia], outdir: Path):
    """Distribuição de multiplicadores e scatter z vs mult."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histograma
    ax = axes[0]
    for r in resultados:
        if "DCA" in r.nome:
            continue
        mults = [d.multiplicador for d in r.dias]
        ax.hist(mults, bins=60, alpha=0.5, label=r.nome, color=_cor(r), density=True)
    ax.axvline(1.0, color="#f85149", linewidth=1, linestyle="--", alpha=0.7)
    ax.set_title("Distribuição dos multiplicadores", fontsize=11, fontweight="bold")
    ax.set_xlabel("Multiplicador")
    ax.set_ylabel("Densidade")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # Scatter z vs mult
    ax = axes[1]
    for r in resultados:
        if "DCA" in r.nome:
            continue
        zs = [d.z_score for d in r.dias]
        ms = [d.multiplicador for d in r.dias]
        ax.scatter(zs, ms, alpha=0.15, s=4, color=_cor(r), label=r.nome)
    ax.set_title("Z-score vs Multiplicador", fontsize=11, fontweight="bold")
    ax.set_xlabel("Z-score (σ)")
    ax.set_ylabel("Multiplicador")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(outdir / "03_multiplicadores.png")
    plt.close(fig)


def plot_capital_por_regime(resultados: list[ResultadoEstrategia], regimes: pd.Series, outdir: Path):
    """Alocação de capital por regime (bull/bear/lateral)."""
    fig, ax = plt.subplots(figsize=(10, 6))

    nomes = []
    bear_pcts = []
    lateral_pcts = []
    bull_pcts = []

    for r in resultados:
        dados_regime = metricas_por_regime(r, regimes)
        nomes.append(r.nome.replace("Stacker ", "").replace("absoluto ", "abs "))
        bear_pcts.append(dados_regime["bear"]["pct_capital"])
        lateral_pcts.append(dados_regime["lateral"]["pct_capital"])
        bull_pcts.append(dados_regime["bull"]["pct_capital"])

    x = np.arange(len(nomes))
    w = 0.6

    ax.bar(x, bear_pcts, w, label="Bear", color="#f85149", alpha=0.8)
    ax.bar(x, lateral_pcts, w, bottom=bear_pcts, label="Lateral", color="#8b949e", alpha=0.8)
    bottoms = [b + l for b, l in zip(bear_pcts, lateral_pcts)]
    ax.bar(x, bull_pcts, w, bottom=bottoms, label="Bull", color="#3fb950", alpha=0.8)

    ax.set_title("Alocação de capital por regime de mercado (%)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(nomes, fontsize=7, rotation=15)
    ax.set_ylabel("% do capital total")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2, axis="y")

    fig.tight_layout()
    fig.savefig(outdir / "04_capital_por_regime.png")
    plt.close(fig)


def plot_alpha_heatmap(precos: pd.DataFrame, orcamento: float, custo_trade: float, outdir: Path):
    """Heatmap: alpha vs custo médio / vantagem sobre DCA."""
    alphas = np.arange(0.05, 0.55, 0.025)
    janelas = [100, 200, 300]

    # Baseline DCA
    r_dca = simular_estrategia(precos, alpha=0, orcamento_mensal=orcamento,
                                custo_trade=custo_trade, nome="DCA")
    custo_dca = r_dca.custo_medio

    fig, axes = plt.subplots(1, len(janelas), figsize=(5 * len(janelas), 6))
    if len(janelas) == 1:
        axes = [axes]

    for idx, j in enumerate(janelas):
        vantagens = []
        for a in alphas:
            try:
                r = simular_estrategia(precos, alpha=a, orcamento_mensal=orcamento,
                                       janela=j, custo_trade=custo_trade,
                                       nome=f"a={a:.2f} j={j}")
                vant = (custo_dca / r.custo_medio - 1) * 100 if r.custo_medio > 0 else 0
            except Exception:
                vant = 0
            vantagens.append(vant)

        ax = axes[idx]
        colors = ["#f85149" if v < 0 else "#3fb950" for v in vantagens]
        ax.barh(range(len(alphas)), vantagens, color=colors, alpha=0.7)
        ax.set_yticks(range(len(alphas)))
        ax.set_yticklabels([f"{a:.2f}" for a in alphas], fontsize=7)
        ax.set_xlabel("Vantagem vs DCA (%)")
        ax.set_title(f"Janela = {j}d", fontsize=10, fontweight="bold")
        ax.axvline(0, color="#484f58", linewidth=1)
        ax.grid(True, alpha=0.2, axis="x")

    fig.suptitle("Vantagem no custo médio vs DCA puro (% menor = melhor)",
                 fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / "05_alpha_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_portfolio_value(resultados: list[ResultadoEstrategia], outdir: Path):
    """Valor do portfolio (mark-to-market) ao longo do tempo."""
    fig, ax = plt.subplots(figsize=(14, 6))

    for r in resultados:
        datas = [d.data for d in r.dias]
        ax.plot(datas, r.portfolio_values, label=r.nome, color=_cor(r),
                alpha=0.85, linewidth=1.2)

    ax.set_title("Valor do portfolio (mark-to-market)", fontsize=13, fontweight="bold")
    ax.set_ylabel("BRL")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    fig.tight_layout()
    fig.savefig(outdir / "06_portfolio_value.png")
    plt.close(fig)


def plot_aportes_diarios(resultados: list[ResultadoEstrategia], outdir: Path):
    """Aportes diários vs preço do BTC (eixo duplo)."""
    # Apenas para 2-3 estratégias mais relevantes
    selecionados = [r for r in resultados if "DCA" in r.nome or r.alpha == 0.25][:3]

    fig, ax1 = plt.subplots(figsize=(14, 6))
    ax2 = ax1.twinx()

    # Preço no fundo
    datas = [d.data for d in selecionados[0].dias]
    precos = [d.preco for d in selecionados[0].dias]
    ax2.fill_between(datas, precos, alpha=0.08, color="#58a6ff")
    ax2.plot(datas, precos, color="#58a6ff", alpha=0.3, linewidth=0.8)
    ax2.set_ylabel("Preço BTC (BRL)", color="#58a6ff")

    for r in selecionados:
        datas_r = [d.data for d in r.dias]
        aportes_r = [d.aporte_brl for d in r.dias]
        # Média móvel de 7 dias para suavizar
        aportes_ma = pd.Series(aportes_r).rolling(7, min_periods=1).mean()
        ax1.plot(datas_r, aportes_ma, label=f"{r.nome} (7d MA)", color=_cor(r),
                 alpha=0.85, linewidth=1)

    ax1.set_title("Aportes diários vs preço BTC", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Aporte BRL (média 7d)")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(outdir / "07_aportes_diarios.png")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# RELATÓRIO
# ═══════════════════════════════════════════════════════════════════════

def _fmt_brl(v: float) -> str:
    s = f"{v:,.2f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def gerar_tabela_metricas(metricas_list: list[Metricas]) -> str:
    """Gera tabela markdown comparativa."""
    linhas = []

    # Header
    linhas.append("| Estratégia | Capital (BRL) | BTC | Sats | Custo médio | Vantagem vs DCA | BTC/1000 BRL | MDD | Sharpe |")
    linhas.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    # DCA como baseline
    dca = next((m for m in metricas_list if m.alpha == 0), None)
    custo_dca = dca.custo_medio if dca else 1

    for m in metricas_list:
        vant = (custo_dca / m.custo_medio - 1) * 100 if m.custo_medio > 0 and custo_dca > 0 else 0
        linhas.append(
            f"| {m.nome} "
            f"| {_fmt_brl(m.capital_investido)} "
            f"| {m.btc_acumulado:.6f} "
            f"| {m.sats:,} "
            f"| {_fmt_brl(m.custo_medio)} "
            f"| {vant:+.2f}% "
            f"| {m.btc_por_1000brl:.6f} "
            f"| {m.max_drawdown_portfolio:.1%} "
            f"| {m.sharpe:.2f} |"
        )

    return "\n".join(linhas)


def gerar_tabela_regimes(resultados: list[ResultadoEstrategia], regimes: pd.Series) -> str:
    """Tabela de alocação e custo médio por regime."""
    linhas = []
    linhas.append("| Estratégia | Bear (% cap) | Bear custo | Lateral (% cap) | Lateral custo | Bull (% cap) | Bull custo |")
    linhas.append("|---|---:|---:|---:|---:|---:|---:|")

    for r in resultados:
        dr = metricas_por_regime(r, regimes)
        linhas.append(
            f"| {r.nome} "
            f"| {dr['bear']['pct_capital']:.1f}% | {_fmt_brl(dr['bear']['custo_medio'])} "
            f"| {dr['lateral']['pct_capital']:.1f}% | {_fmt_brl(dr['lateral']['custo_medio'])} "
            f"| {dr['bull']['pct_capital']:.1f}% | {_fmt_brl(dr['bull']['custo_medio'])} |"
        )

    return "\n".join(linhas)


def gerar_relatorio_markdown(
    metricas_list: list[Metricas],
    resultados: list[ResultadoEstrategia],
    regimes: pd.Series,
    bootstraps: dict,
    periodo: str,
    outdir: Path,
) -> str:
    """Gera relatório markdown completo para o paper."""

    md = []
    md.append(f"# Validação Empírica — Stacker v3\n")
    md.append(f"**Período:** {periodo}")
    md.append(f"**Dias de simulação:** {metricas_list[0].num_dias}")
    md.append(f"**Preço final:** R$ {_fmt_brl(metricas_list[0].preco_final)}\n")

    md.append("## 1. Baseline: DCA puro vs Stacker\n")
    md.append(gerar_tabela_metricas(metricas_list))
    md.append("")
    md.append("![Custo médio](01_custo_medio_evolucao.png)")
    md.append("![BTC acumulado](02_btc_acumulado.png)")
    md.append("![Portfolio](06_portfolio_value.png)\n")

    md.append("## 2. Distribuição dos multiplicadores\n")
    md.append("![Multiplicadores](03_multiplicadores.png)\n")

    for m in metricas_list:
        if m.alpha > 0:
            md.append(f"**{m.nome}:** média={m.mult_media:.2f}, mediana={m.mult_mediana:.2f}, "
                      f"P5={m.mult_p5:.2f}, P95={m.mult_p95:.2f}")
    md.append("")

    md.append("## 3. Análise por regime de mercado\n")
    md.append(gerar_tabela_regimes(resultados, regimes))
    md.append("")
    md.append("![Capital por regime](04_capital_por_regime.png)\n")

    md.append("## 4. Sensibilidade ao alpha\n")
    md.append("![Heatmap alpha](05_alpha_heatmap.png)\n")

    md.append("## 5. Aportes vs preço\n")
    md.append("![Aportes diários](07_aportes_diarios.png)\n")

    md.append("## 6. Significância estatística (bootstrap)\n")
    md.append("Intervalos de confiança 95% para o custo médio (block bootstrap, blocos de 30 dias):\n")
    md.append("| Estratégia | IC inferior | Mediana | IC superior |")
    md.append("|---|---:|---:|---:|")
    for nome, (lo, med, hi) in bootstraps.items():
        md.append(f"| {nome} | {_fmt_brl(lo)} | {_fmt_brl(med)} | {_fmt_brl(hi)} |")
    md.append("")

    md.append("## 7. Diagnósticos\n")
    for m in metricas_list:
        md.append(f"**{m.nome}:** z_média={m.z_media:+.2f}, z_std={m.z_std:.2f}, "
                  f"dias_caixa_zero={m.dias_caixa_zero}, "
                  f"aporte_max=R$ {_fmt_brl(m.aporte_max)}")
    md.append("")

    texto = "\n".join(md)
    (outdir / "BACKTEST_REPORT.md").write_text(texto, encoding="utf-8")
    return texto


# ═══════════════════════════════════════════════════════════════════════
# MAIN — ORQUESTRAÇÃO
# ═══════════════════════════════════════════════════════════════════════

def rodar_backtest(
    precos: pd.DataFrame,
    orcamento_mensal: float = 1500.0,
    custo_trade: float = 0.0025,
    janela: int = 200,
    outdir: str = "results",
):
    """Roda suite completa de backtests."""

    outdir = Path(outdir)
    outdir.mkdir(exist_ok=True)

    print("=" * 60)
    print("STACKER v3 — BACKTEST ENGINE")
    print("=" * 60)
    print(f"Período:  {precos.index[0].date()} → {precos.index[-1].date()}")
    print(f"Dias:     {len(precos)}")
    print(f"Orçamento mensal: R$ {orcamento_mensal:,.0f}")
    print(f"Custo/trade: {custo_trade:.2%}")
    print(f"Janela MM: {janela} dias")
    print()

    # ── Teste 1: Baseline ──────────────────────────────────────────
    print("[1/6] Baseline DCA vs Stacker (α = 0.15, 0.25, 0.40)...")

    estrategias = []

    # DCA puro (alpha=0)
    r_dca = simular_estrategia(
        precos, alpha=0, orcamento_mensal=orcamento_mensal,
        janela=janela, custo_trade=custo_trade, nome="DCA puro"
    )
    estrategias.append(r_dca)

    for alpha in [0.15, 0.25, 0.40]:
        r = simular_estrategia(
            precos, alpha=alpha, orcamento_mensal=orcamento_mensal,
            janela=janela, custo_trade=custo_trade,
            nome=f"Stacker α={alpha:.2f}"
        )
        estrategias.append(r)

    # ── Teste 2: Log-prices ────────────────────────────────────────
    print("[2/6] Log-prices vs absoluto (α = 0.25)...")

    r_log = simular_estrategia(
        precos, alpha=0.25, orcamento_mensal=orcamento_mensal,
        janela=janela, custo_trade=custo_trade,
        modo_z="log", nome="Stacker α=0.25 log"
    )
    estrategias.append(r_log)

    # ── Teste 3: Base dinâmico vs fixo ─────────────────────────────
    print("[3/6] Base dinâmico vs fixo (α = 0.25)...")

    r_fixo = simular_estrategia(
        precos, alpha=0.25, orcamento_mensal=orcamento_mensal,
        janela=janela, custo_trade=custo_trade,
        base_tipo="fixo", nome="Stacker α=0.25 fixo"
    )
    estrategias.append(r_fixo)

    # ── Métricas ───────────────────────────────────────────────────
    print("[4/6] Calculando métricas...")

    metricas = [calcular_metricas(r) for r in estrategias]

    # Print resumo rápido
    print()
    print(f"{'Estratégia':<30} {'Capital':>12} {'BTC':>12} {'Custo médio':>14} {'vs DCA':>8}")
    print("─" * 80)
    custo_dca = metricas[0].custo_medio
    for m in metricas:
        vant = (custo_dca / m.custo_medio - 1) * 100 if m.custo_medio > 0 else 0
        print(f"{m.nome:<30} {_fmt_brl(m.capital_investido):>12} {m.btc_acumulado:>12.6f} "
              f"{_fmt_brl(m.custo_medio):>14} {vant:>+7.2f}%")
    print()

    # ── Regimes ────────────────────────────────────────────────────
    print("[5/6] Análise por regime...")
    regimes = classificar_regimes(precos)
    contagem = regimes.value_counts()
    for regime, count in contagem.items():
        print(f"  {regime}: {count} dias ({count/len(regimes)*100:.0f}%)")
    print()

    # ── Bootstrap ──────────────────────────────────────────────────
    print("[6/6] Bootstrap (pode demorar ~30s)...")
    bootstraps = {}
    for r in estrategias:
        lo, med, hi = bootstrap_custo_medio(r, n_boot=3000)
        bootstraps[r.nome] = (lo, med, hi)
        print(f"  {r.nome}: [{_fmt_brl(lo)}, {_fmt_brl(med)}, {_fmt_brl(hi)}]")
    print()

    # ── Gráficos ───────────────────────────────────────────────────
    print("Gerando gráficos...")
    plot_custo_medio_evolucao(estrategias, outdir)
    plot_btc_acumulado(estrategias, outdir)
    plot_multiplicadores(estrategias, outdir)
    plot_capital_por_regime(estrategias, regimes, outdir)
    plot_portfolio_value(estrategias, outdir)
    plot_aportes_diarios(estrategias, outdir)

    print("Gerando heatmap alpha (grid fino — ~2min)...")
    plot_alpha_heatmap(precos, orcamento_mensal, custo_trade, outdir)

    # ── Relatório ──────────────────────────────────────────────────
    periodo = f"{precos.index[0].date()} → {precos.index[-1].date()}"
    relatorio = gerar_relatorio_markdown(metricas, estrategias, regimes, bootstraps, periodo, outdir)

    # CSV com métricas
    pd.DataFrame([m.__dict__ for m in metricas]).to_csv(outdir / "metricas.csv", index=False)

    print(f"\nResultados salvos em {outdir}/")
    print(f"  BACKTEST_REPORT.md  — relatório para o paper")
    print(f"  metricas.csv        — dados tabulares")
    print(f"  *.png               — 7 gráficos")
    print()

    return metricas, estrategias, regimes


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Stacker v3 — Backtest Engine")
    parser.add_argument("csv", nargs="?", help="CSV com colunas date,close")
    parser.add_argument("--orcamento", type=float, default=1500, help="Orçamento mensal (BRL)")
    parser.add_argument("--custo", type=float, default=0.0025, help="Custo por trade (0.0025 = 0.25%%)")
    parser.add_argument("--janela", type=int, default=200, help="Janela da média móvel")
    parser.add_argument("--sintetico", action="store_true", help="Usar dados sintéticos (GBM + jumps)")
    parser.add_argument("--outdir", default="results", help="Diretório de saída")
    args = parser.parse_args()

    if args.sintetico:
        print("Usando dados sintéticos (GBM + volatilidade variável + jumps)\n")
        precos = gerar_dados_sinteticos(dias=2500)
    elif args.csv:
        precos = carregar_dados(args.csv)
    else:
        print("Uso: python backtest.py dados.csv")
        print("      python backtest.py --sintetico")
        print()
        print("CSV esperado: date,close (YYYY-MM-DD, preço fechamento)")
        print()
        print("Para gerar dados BTC/BRL a partir de fontes públicas:")
        print("  python fetch_data.py  (script auxiliar, se disponível)")
        sys.exit(1)

    rodar_backtest(
        precos,
        orcamento_mensal=args.orcamento,
        custo_trade=args.custo,
        janela=args.janela,
        outdir=args.outdir,
    )


if __name__ == "__main__":
    main()
