"""
Backtest — Janelas Temporais Consolidadas
═══════════════════════════════════════════════════════════════════════

Testa se a vantagem do modelo sobrevive quando o z-score é calculado
sobre janelas temporais consolidadas em vez de closes diários puros.

Variantes:
  1. Diário (baseline)      — z do close diário, janela 200d
  2. SMA-5 (suavizado 5d)   — z da média móvel 5d, janela 200 pontos
  3. SMA-7 (suavizado 7d)   — z da média móvel 7d, janela 200 pontos
  4. Semanal (close sexta)   — z atualiza 1x/semana, janela 40 semanas (~200d)
  5. Híbrido                 — close diário vs referência semanal (MM40w/sigma40w)

Protocolo: sem carry-over, sem dip, mesmos 3 alphas (0.15, 0.25, 0.40).
Métrica primária: BTC por R$1.000 investidos + custo médio + Δ vs DCA.

Uso:
    python backtest_janelas.py dados_btcbrl.csv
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


# ═══════════════════════════════════════════════════════════════════════
# MODELO
# ═══════════════════════════════════════════════════════════════════════

def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))

def mult_cdf(z: float, alpha: float = 0.25) -> float:
    tail = phi(z) if z <= 0 else 1 - phi(z)
    tail = max(tail, 0.001)
    raridade = (0.5 / tail) ** alpha
    return raridade if z <= 0 else 1 / raridade


# ═══════════════════════════════════════════════════════════════════════
# DADOS
# ═══════════════════════════════════════════════════════════════════════

def carregar_dados(caminho: str) -> pd.DataFrame:
    df = pd.read_csv(caminho, parse_dates=["date"])
    df = df.sort_values("date").drop_duplicates(subset="date")
    df = df.set_index("date")
    df = df[["close"]].dropna()
    return df


# ═══════════════════════════════════════════════════════════════════════
# PRÉ-PROCESSAMENTO DE SÉRIES CONSOLIDADAS
# ═══════════════════════════════════════════════════════════════════════

def preparar_series_z(precos: pd.DataFrame, janela_mm: int = 200) -> dict:
    """
    Prepara as séries de z-score para cada variante de janela.
    Retorna dict[variante] = Series de z-scores indexada por data.
    Cada série tem NaN nos dias de warmup.
    """
    closes = precos["close"]
    datas = precos.index
    n = len(closes)

    series = {}

    # 1. Diário (baseline)
    z_diario = pd.Series(np.nan, index=datas)
    vals = closes.values
    for i in range(janela_mm, n):
        window = vals[i - janela_mm:i]
        mm = np.mean(window)
        sigma = np.std(window, ddof=1)
        if sigma > 0:
            z_diario.iloc[i] = (vals[i] - mm) / sigma
        else:
            z_diario.iloc[i] = 0.0
    series["Diário (baseline)"] = z_diario

    # 2. SMA-5 (suavizado 5 dias)
    sma5 = closes.rolling(5, min_periods=5).mean()
    z_sma5 = pd.Series(np.nan, index=datas)
    sma5_vals = sma5.values
    for i in range(janela_mm, n):
        if np.isnan(sma5_vals[i]):
            continue
        # janela de 200 pontos do SMA5
        window = sma5_vals[max(0, i - janela_mm):i]
        window = window[~np.isnan(window)]
        if len(window) < 50:
            continue
        mm = np.mean(window)
        sigma = np.std(window, ddof=1)
        if sigma > 0:
            z_sma5.iloc[i] = (sma5_vals[i] - mm) / sigma
        else:
            z_sma5.iloc[i] = 0.0
    series["SMA-5"] = z_sma5

    # 3. SMA-7 (suavizado 7 dias)
    sma7 = closes.rolling(7, min_periods=7).mean()
    z_sma7 = pd.Series(np.nan, index=datas)
    sma7_vals = sma7.values
    for i in range(janela_mm, n):
        if np.isnan(sma7_vals[i]):
            continue
        window = sma7_vals[max(0, i - janela_mm):i]
        window = window[~np.isnan(window)]
        if len(window) < 50:
            continue
        mm = np.mean(window)
        sigma = np.std(window, ddof=1)
        if sigma > 0:
            z_sma7.iloc[i] = (sma7_vals[i] - mm) / sigma
        else:
            z_sma7.iloc[i] = 0.0
    series["SMA-7"] = z_sma7

    # 4. Semanal (close de sexta → z atualiza 1x/semana)
    # Resample semanal, pega close da última sessão da semana
    weekly = closes.resample("W-FRI").last().dropna()
    janela_w = janela_mm // 5  # ~40 semanas
    z_weekly_raw = pd.Series(np.nan, index=weekly.index)
    w_vals = weekly.values
    for i in range(janela_w, len(w_vals)):
        window = w_vals[i - janela_w:i]
        mm = np.mean(window)
        sigma = np.std(window, ddof=1)
        if sigma > 0:
            z_weekly_raw.iloc[i] = (w_vals[i] - mm) / sigma
        else:
            z_weekly_raw.iloc[i] = 0.0

    # Forward-fill para dias úteis (z atualiza na sexta, vale até próxima)
    z_semanal = z_weekly_raw.reindex(datas, method="ffill")
    series["Semanal (sexta)"] = z_semanal

    # 5. Híbrido: close diário vs referência semanal
    # MM e sigma calculados sobre closes semanais, mas comparados com close diário
    z_hibrido = pd.Series(np.nan, index=datas)
    weekly_dates = weekly.index
    for i in range(janela_mm, n):
        dt = datas[i]
        # Acha a janela de semanas disponíveis até esta data
        mask = weekly_dates <= dt
        available = weekly.loc[mask]
        if len(available) < janela_w:
            continue
        window = available.values[-janela_w:]
        mm = np.mean(window)
        sigma = np.std(window, ddof=1)
        if sigma > 0:
            z_hibrido.iloc[i] = (vals[i] - mm) / sigma
        else:
            z_hibrido.iloc[i] = 0.0
    series["Híbrido (diário vs semanal)"] = z_hibrido

    return series


# ═══════════════════════════════════════════════════════════════════════
# SIMULAÇÃO
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class DiaResultado:
    data: object
    preco: float
    aporte_brl: float
    btc_comprado: float
    z_score: float
    multiplicador: float
    saldo_caixa_pos: float

@dataclass
class Resultado:
    nome: str
    alpha: float
    janela_tipo: str
    dias: list = field(default_factory=list)
    total_brl: float = 0.0
    total_btc: float = 0.0
    custo_medio: float = 0.0


def simular(
    precos: pd.DataFrame,
    z_series: pd.Series,
    alpha: float,
    orcamento_mensal: float = 1500.0,
    custo_trade: float = 0.0025,
    janela_warmup: int = 200,
    nome: str = "",
    janela_tipo: str = "",
) -> Resultado:
    """
    Simula estratégia usando z-scores pré-calculados.
    Sem carry-over (reset mensal), sem dip check.
    """
    closes = precos["close"]
    datas = precos.index
    n = len(closes)

    res = Resultado(nome=nome, alpha=alpha, janela_tipo=janela_tipo)

    total_brl = 0.0
    total_btc = 0.0
    saldo_caixa = orcamento_mensal
    gasto_mes = 0.0
    mes_atual = datas[janela_warmup].month
    ano_atual = datas[janela_warmup].year

    for i in range(janela_warmup, n):
        dt = datas[i]
        preco = closes.iloc[i]
        dia = dt.day
        mes = dt.month
        ano = dt.year

        # Reset mensal (sem carry-over)
        if mes != mes_atual or ano != ano_atual:
            saldo_caixa = min(saldo_caixa + orcamento_mensal, orcamento_mensal)
            gasto_mes = 0.0
            mes_atual = mes
            ano_atual = ano

        # Base dinâmico
        dias_no_mes = calendar.monthrange(ano, mes)[1]
        dias_restantes = dias_no_mes - dia + 1
        saldo_orc = max(0.0, orcamento_mensal - gasto_mes)
        base = saldo_orc / dias_restantes if dias_restantes > 0 else 0

        # Z-score da série pré-calculada
        z = z_series.iloc[i] if not np.isnan(z_series.iloc[i]) else 0.0

        # Multiplicador
        mult = 1.0 if alpha == 0 else mult_cdf(z, alpha)

        # Aporte
        aporte = min(base * mult, saldo_caixa)
        aporte = max(0.0, aporte)

        # Execução
        btc = aporte * (1 - custo_trade) / preco if preco > 0 else 0

        total_brl += aporte
        total_btc += btc
        gasto_mes += aporte
        saldo_caixa -= aporte

        res.dias.append(DiaResultado(
            data=dt, preco=preco, aporte_brl=aporte,
            btc_comprado=btc, z_score=z, multiplicador=mult,
            saldo_caixa_pos=saldo_caixa,
        ))

    res.total_brl = total_brl
    res.total_btc = total_btc
    res.custo_medio = total_brl / total_btc if total_btc > 0 else 0

    return res


# ═══════════════════════════════════════════════════════════════════════
# MÉTRICAS E COMPARAÇÃO
# ═══════════════════════════════════════════════════════════════════════

def metricas_resumo(res: Resultado, custo_dca: float = None) -> dict:
    """Extrai métricas chave para comparação."""
    aportes = [d.aporte_brl for d in res.dias]
    mults = [d.multiplicador for d in res.dias if res.alpha > 0]
    zs = [d.z_score for d in res.dias]
    dias_zero = sum(1 for d in res.dias if d.saldo_caixa_pos < 1.0)

    delta = ((custo_dca / res.custo_medio) - 1) * 100 if custo_dca and res.custo_medio > 0 else 0.0
    btc_1k = (res.total_btc / res.total_brl * 1000) if res.total_brl > 0 else 0

    return {
        "nome": res.nome,
        "janela": res.janela_tipo,
        "alpha": res.alpha,
        "capital_brl": res.total_brl,
        "btc": res.total_btc,
        "custo_medio": res.custo_medio,
        "delta_vs_dca": delta,
        "btc_por_1000": btc_1k,
        "z_media": np.mean(zs),
        "z_std": np.std(zs),
        "mult_media": np.mean(mults) if mults else 1.0,
        "mult_mediana": np.median(mults) if mults else 1.0,
        "dias_caixa_zero": dias_zero,
        "num_dias": len(res.dias),
    }


# ═══════════════════════════════════════════════════════════════════════
# VISUALIZAÇÕES
# ═══════════════════════════════════════════════════════════════════════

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

CORES_JANELA = {
    "Diário (baseline)":          "#3fb950",
    "SMA-5":                      "#58a6ff",
    "SMA-7":                      "#bc8cff",
    "Semanal (sexta)":            "#f0883e",
    "Híbrido (diário vs semanal)":"#f778ba",
}


def plot_comparativo_custo_medio(todos_resultados: dict, outdir: Path):
    """
    Gráfico comparativo: delta vs DCA por janela e alpha.
    todos_resultados: dict[janela_tipo] = list[Resultado] (com DCA + 3 alphas)
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    alphas = [0.15, 0.25, 0.40]

    for idx, alpha in enumerate(alphas):
        ax = axes[idx]
        janelas = []
        deltas = []
        cores = []

        for janela_tipo, resultados in todos_resultados.items():
            # Acha DCA e alpha específico
            dca = [r for r in resultados if r.alpha == 0][0]
            stacker = [r for r in resultados if r.alpha == alpha][0]
            delta = ((dca.custo_medio / stacker.custo_medio) - 1) * 100

            janelas.append(janela_tipo)
            deltas.append(delta)
            cores.append(CORES_JANELA.get(janela_tipo, "#c9d1d9"))

        bars = ax.barh(janelas, deltas, color=cores, alpha=0.85, height=0.6)
        ax.set_title(f"α = {alpha}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Δ vs DCA (%)")
        ax.axvline(0, color="#f85149", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.grid(True, axis="x", alpha=0.3)

        # Labels nos bars
        for bar, delta in zip(bars, deltas):
            ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                    f"{delta:+.2f}%", va="center", fontsize=9,
                    color="#3fb950" if delta > 0 else "#f85149")

    fig.suptitle("Vantagem vs DCA por granularidade de z-score",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(outdir / "janelas_01_delta_comparativo.png", bbox_inches="tight")
    plt.close(fig)


def plot_evolucao_z(series_z: dict, outdir: Path):
    """Compara evolução dos z-scores entre variantes."""
    fig, ax = plt.subplots(figsize=(16, 5))

    for nome, zs in series_z.items():
        valid = zs.dropna()
        ax.plot(valid.index, valid.values, label=nome,
                color=CORES_JANELA.get(nome, "#c9d1d9"),
                alpha=0.6, linewidth=0.8)

    ax.axhline(0, color="#484f58", linewidth=0.8, linestyle="-")
    ax.axhline(-2, color="#f85149", linewidth=0.5, linestyle="--", alpha=0.5)
    ax.axhline(2, color="#f85149", linewidth=0.5, linestyle="--", alpha=0.5)
    ax.set_title("Z-scores por granularidade temporal", fontsize=13, fontweight="bold")
    ax.set_ylabel("Z-score (σ)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-4, 4)

    fig.tight_layout()
    fig.savefig(outdir / "janelas_02_zscore_evolucao.png")
    plt.close(fig)


def plot_correlacao_z(series_z: dict, outdir: Path):
    """Scatter matrix: correlação entre z-scores das variantes vs baseline."""
    variantes = [k for k in series_z.keys() if k != "Diário (baseline)"]
    n_var = len(variantes)

    fig, axes = plt.subplots(1, n_var, figsize=(5 * n_var, 5))
    if n_var == 1:
        axes = [axes]

    baseline = series_z["Diário (baseline)"]

    for idx, var in enumerate(variantes):
        ax = axes[idx]
        zvar = series_z[var]

        # Alinha por data
        df = pd.DataFrame({"baseline": baseline, "var": zvar}).dropna()

        ax.scatter(df["baseline"], df["var"], alpha=0.1, s=3,
                   color=CORES_JANELA.get(var, "#c9d1d9"))

        # Correlação
        corr = df["baseline"].corr(df["var"])
        ax.set_title(f"{var}\nρ = {corr:.3f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Z diário")
        ax.set_ylabel(f"Z {var}")

        # Linha 45°
        lims = [-4, 4]
        ax.plot(lims, lims, color="#f85149", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal")

    fig.suptitle("Correlação z-score: variantes vs baseline diário",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(outdir / "janelas_03_correlacao_z.png", bbox_inches="tight")
    plt.close(fig)


def plot_custo_medio_evolucao(todos_resultados: dict, outdir: Path):
    """Evolução do custo médio ao longo do tempo — α=0.25 por janela."""
    fig, ax = plt.subplots(figsize=(16, 6))

    # DCA de referência (do baseline diário)
    dca = [r for r in todos_resultados["Diário (baseline)"] if r.alpha == 0][0]
    custos_dca = []
    brl_acc, btc_acc = 0.0, 0.0
    datas_dca = []
    for d in dca.dias:
        brl_acc += d.aporte_brl
        btc_acc += d.btc_comprado
        custos_dca.append(brl_acc / btc_acc if btc_acc > 0 else 0)
        datas_dca.append(d.data)
    ax.plot(datas_dca, custos_dca, label="DCA puro", color="#8b949e",
            alpha=0.85, linewidth=1.5, linestyle="--")

    # Stacker α=0.25 para cada janela
    for janela_tipo, resultados in todos_resultados.items():
        stacker = [r for r in resultados if r.alpha == 0.25][0]
        custos = []
        brl_acc, btc_acc = 0.0, 0.0
        datas = []
        for d in stacker.dias:
            brl_acc += d.aporte_brl
            btc_acc += d.btc_comprado
            custos.append(brl_acc / btc_acc if btc_acc > 0 else 0)
            datas.append(d.data)
        ax.plot(datas, custos, label=f"α=0.25 {janela_tipo}",
                color=CORES_JANELA.get(janela_tipo, "#c9d1d9"),
                alpha=0.85, linewidth=1.2)

    ax.set_title("Evolução do custo médio — α=0.25 por granularidade",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("BRL / BTC")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    fig.tight_layout()
    fig.savefig(outdir / "janelas_04_custo_medio_evolucao.png")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    if len(sys.argv) < 2:
        print("Uso: python backtest_janelas.py dados_btcbrl.csv")
        sys.exit(1)

    caminho = sys.argv[1]
    precos = carregar_dados(caminho)

    outdir = Path("results_janelas")
    outdir.mkdir(exist_ok=True)

    print("=" * 70)
    print("BACKTEST — JANELAS TEMPORAIS CONSOLIDADAS")
    print("=" * 70)
    print(f"Período:  {precos.index[0].date()} → {precos.index[-1].date()}")
    print(f"Dias:     {len(precos)}")
    print(f"Orçamento: R$ 1.500/mês | Custo: 0,25% | Janela MM: 200d")
    print(f"Protocolo: sem carry-over, sem dip check")
    print()

    # ── Pré-calcula z-scores ──────────────────────────────────────────
    print("[1/3] Calculando z-scores para todas as variantes...")
    series_z = preparar_series_z(precos, janela_mm=200)

    for nome, zs in series_z.items():
        valid = zs.dropna()
        print(f"  {nome:<35} dias válidos: {len(valid):>5}  "
              f"z_mean={valid.mean():+.3f}  z_std={valid.std():.3f}")
    print()

    # ── Simula todas as combinações ───────────────────────────────────
    print("[2/3] Simulando estratégias...")
    alphas = [0, 0.15, 0.25, 0.40]
    todos_resultados = {}  # janela_tipo → list[Resultado]
    todas_metricas = []

    for janela_tipo, z_series in series_z.items():
        resultados = []
        custo_dca = None

        for alpha in alphas:
            label = "DCA puro" if alpha == 0 else f"Stacker α={alpha:.2f}"
            nome = f"{label} [{janela_tipo}]"

            r = simular(
                precos, z_series, alpha=alpha,
                nome=nome, janela_tipo=janela_tipo,
            )
            resultados.append(r)

            if alpha == 0:
                custo_dca = r.custo_medio

        todos_resultados[janela_tipo] = resultados

        # Métricas
        for r in resultados:
            m = metricas_resumo(r, custo_dca)
            todas_metricas.append(m)

    # ── Tabela comparativa ────────────────────────────────────────────
    print()
    print("═" * 100)
    print("RESULTADOS — COMPARAÇÃO POR JANELA")
    print("═" * 100)
    print()

    # Header
    hdr = f"{'Janela':<35} {'Alpha':>6} {'Capital':>12} {'BTC':>12} {'Custo médio':>14} {'Δ DCA':>8} {'BTC/1k':>10}"
    print(hdr)
    print("─" * 100)

    current_janela = None
    for m in todas_metricas:
        if m["janela"] != current_janela:
            if current_janela is not None:
                print()
            current_janela = m["janela"]

        alpha_str = "DCA" if m["alpha"] == 0 else f"{m['alpha']:.2f}"
        print(f"{m['janela']:<35} {alpha_str:>6} "
              f"{m['capital_brl']:>12,.0f} {m['btc']:>12.6f} "
              f"{m['custo_medio']:>14,.0f} {m['delta_vs_dca']:>+7.2f}% "
              f"{m['btc_por_1000']:>10.5f}")

    # ── Tabela resumo (só deltas) ─────────────────────────────────────
    print()
    print("═" * 70)
    print("RESUMO — Δ vs DCA (%) por granularidade")
    print("═" * 70)
    print()
    print(f"{'Janela':<35} {'α=0.15':>10} {'α=0.25':>10} {'α=0.40':>10}")
    print("─" * 70)

    for janela_tipo in series_z.keys():
        deltas = {}
        for m in todas_metricas:
            if m["janela"] == janela_tipo and m["alpha"] > 0:
                deltas[m["alpha"]] = m["delta_vs_dca"]
        print(f"{janela_tipo:<35} "
              f"{deltas.get(0.15, 0):>+9.2f}% "
              f"{deltas.get(0.25, 0):>+9.2f}% "
              f"{deltas.get(0.40, 0):>+9.2f}%")

    # ── Estatísticas dos z-scores ─────────────────────────────────────
    print()
    print("═" * 70)
    print("CORRELAÇÃO Z-SCORES (vs baseline diário)")
    print("═" * 70)
    print()

    baseline = series_z["Diário (baseline)"]
    for nome, zs in series_z.items():
        if nome == "Diário (baseline)":
            continue
        df = pd.DataFrame({"baseline": baseline, "var": zs}).dropna()
        corr = df["baseline"].corr(df["var"])
        print(f"  {nome:<35} ρ = {corr:.4f}  (n={len(df)})")

    # ── Gráficos ──────────────────────────────────────────────────────
    print()
    print("[3/3] Gerando gráficos...")
    plot_comparativo_custo_medio(todos_resultados, outdir)
    plot_evolucao_z(series_z, outdir)
    plot_correlacao_z(series_z, outdir)
    plot_custo_medio_evolucao(todos_resultados, outdir)

    # ── Salva CSV ─────────────────────────────────────────────────────
    df_metricas = pd.DataFrame(todas_metricas)
    df_metricas.to_csv(outdir / "janelas_metricas.csv", index=False)

    print()
    print(f"Resultados salvos em {outdir}/")
    print(f"  janelas_metricas.csv                — dados tabulares")
    print(f"  janelas_01_delta_comparativo.png     — barras delta por janela")
    print(f"  janelas_02_zscore_evolucao.png       — z-scores ao longo do tempo")
    print(f"  janelas_03_correlacao_z.png           — scatter z variante vs baseline")
    print(f"  janelas_04_custo_medio_evolucao.png  — evolução custo médio α=0.25")
    print()


if __name__ == "__main__":
    main()
