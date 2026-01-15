#!/usr/bin/env python3
"""
Backtest: alpha_de_vol — degrau vs rampa única vs âncora 1.0
Usa precos_btc do stacker.db (mesmo dado do paper v7).

Saída: tabela comparativa + CSV com série diária + gráfico PNG.

Uso:
    python backtest_alpha_curva.py --db dados_btcbrl.csv                    # default alpha=0.25
    python backtest_alpha_curva.py --db dados_btcbrl.csv --alpha 0.15 0.25 0.40   # varrer alphas
    python backtest_alpha_curva.py --db /caminho/stacker.db                 # banco SQLite
"""
import argparse
import csv
import math
import os
import sqlite3
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ─── Funções do core (copiadas para ser autocontido) ─────────────────────────

def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))

def mult_cdf(z: float, alpha: float = 0.25) -> float:
    tail = phi(z) if z <= 0 else 1 - phi(z)
    tail = max(tail, 0.001)
    raridade = (0.5 / tail) ** alpha
    return raridade if z <= 0 else 1 / raridade

# ─── Três variantes de alpha_de_vol ──────────────────────────────────────────

def alpha_degrau(vol_ratio: float, alpha_normal: float,
                 lim_baixo: float = 0.95, lim_alto: float = 1.60,
                 boost: float = 0.15, reducao: float = 0.10) -> float:
    """Atual: step function com descontinuidades."""
    if vol_ratio <= 0:
        return alpha_normal
    if vol_ratio > lim_alto:
        ajuste = -reducao
    elif vol_ratio < lim_baixo:
        ajuste = boost
    else:
        ajuste = 0.0
    return max(0.05, min(0.60, round(alpha_normal + ajuste, 4)))


def alpha_rampa_unica(vol_ratio: float, alpha_normal: float,
                      lim_baixo: float = 0.95, lim_alto: float = 1.60,
                      boost: float = 0.15, reducao: float = 0.10) -> float:
    """Opção A: reta única de lim_baixo a lim_alto. Zero em ~1.19, não em 1.0."""
    if vol_ratio <= 0:
        return alpha_normal
    if vol_ratio <= lim_baixo:
        ajuste = boost
    elif vol_ratio >= lim_alto:
        ajuste = -reducao
    else:
        t = (vol_ratio - lim_baixo) / (lim_alto - lim_baixo)
        ajuste = boost - (boost + reducao) * t
    return max(0.05, min(0.60, round(alpha_normal + ajuste, 4)))


def alpha_ancora_1(vol_ratio: float, alpha_normal: float,
                   lim_baixo: float = 0.95, lim_alto: float = 1.60,
                   boost: float = 0.15, reducao: float = 0.10) -> float:
    """Opção B: duas rampas com âncora em 1.0. Ajuste = 0 exato quando σ_curta = σ_longa."""
    if vol_ratio <= 0:
        return alpha_normal
    if vol_ratio <= lim_baixo:
        ajuste = boost
    elif vol_ratio < 1.0:
        t = (vol_ratio - lim_baixo) / (1.0 - lim_baixo)
        ajuste = boost * (1 - t)
    elif vol_ratio <= lim_alto:
        t = (vol_ratio - 1.0) / (lim_alto - 1.0)
        ajuste = -reducao * t
    else:
        ajuste = -reducao
    return max(0.05, min(0.60, round(alpha_normal + ajuste, 4)))


VARIANTES = {
    "degrau":      alpha_degrau,
    "rampa_unica": alpha_rampa_unica,
    "ancora_1.0":  alpha_ancora_1,
    "dca_puro":    None,  # baseline: mult fixo = 1.0
}

# ─── Dados ────────────────────────────────────────────────────────────────────

def carregar_precos(path: str) -> list[tuple[str, float]]:
    """Retorna [(data, fechamento)] em ordem cronológica. Aceita .csv ou .db."""
    if path.endswith(".csv"):
        with open(path) as f:
            reader = csv.reader(f)
            next(reader)  # header (date,close)
            rows = [(r[0], float(r[1])) for r in reader]
        if not rows:
            print(f"ERRO: CSV vazio: {path}")
            sys.exit(1)
        return sorted(rows, key=lambda x: x[0])
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT data, fechamento FROM precos_btc ORDER BY data ASC"
    ).fetchall()
    conn.close()
    if not rows:
        print(f"ERRO: tabela precos_btc vazia em {path}")
        sys.exit(1)
    return [(r["data"], float(r["fechamento"])) for r in rows]


def calcular_vol_ratio_local(fechamentos: list[float],
                              janela_longa: int = 200,
                              janela_curta: int = 30) -> float:
    """Mesmo cálculo de mm200.calcular_vol_ratio(), mas sobre array local."""
    if len(fechamentos) < janela_longa + 1:
        return 1.0
    log_ret = [
        math.log(fechamentos[i + 1] / fechamentos[i])
        for i in range(len(fechamentos) - 1)
    ]
    sigma_long = statistics.stdev(log_ret)
    sigma_short = statistics.stdev(log_ret[-janela_curta:])
    return sigma_short / sigma_long if sigma_long > 0 else 1.0

# ─── Simulação ────────────────────────────────────────────────────────────────

@dataclass
class Estado:
    btc: float = 0.0
    gasto: float = 0.0
    dias: int = 0

@dataclass
class DiaSerie:
    data: str
    preco: float
    z: float
    vol_ratio: float
    # alpha efetivo por variante
    alpha_degrau: float = 0.0
    alpha_rampa: float = 0.0
    alpha_ancora: float = 0.0
    # mult por variante
    mult_degrau: float = 0.0
    mult_rampa: float = 0.0
    mult_ancora: float = 0.0
    mult_dca: float = 1.0


def rodar_backtest(precos: list[tuple[str, float]],
                   alpha_usuario: float,
                   orcamento_mensal: float = 1500.0,
                   warmup: int = 200) -> tuple[dict[str, Estado], list[DiaSerie]]:
    """
    Simula DCA diário com as 4 estratégias.
    base_diario fixo = orcamento_mensal / 30 (simplificação: ignora carry-over
    e dias variáveis pra isolar o efeito de alpha_de_vol).
    """
    base_diario = orcamento_mensal / 30.0
    fechamentos = [p[1] for p in precos]
    estados = {nome: Estado() for nome in VARIANTES}
    serie = []

    for i in range(warmup, len(precos)):
        data_str, preco = precos[i]
        janela = fechamentos[max(0, i - 199):i + 1]  # até 200 fechamentos

        if len(janela) < 50:
            continue

        mm200 = sum(janela) / len(janela)
        sigma = statistics.stdev(janela)
        z = (preco - mm200) / sigma if sigma > 0 else 0.0

        # vol_ratio: precisa de pelo menos 201 preços pra ter 200 log-retornos
        hist_vol = fechamentos[max(0, i - 200):i + 1]
        vol_ratio = calcular_vol_ratio_local(hist_vol)

        dia = DiaSerie(data=data_str, preco=preco, z=z, vol_ratio=vol_ratio)

        for nome, fn in VARIANTES.items():
            if fn is None:
                # DCA puro
                alpha_ef = alpha_usuario
                mult = 1.0
            else:
                alpha_ef = fn(vol_ratio, alpha_usuario)
                mult = mult_cdf(z, alpha_ef)

            aporte = base_diario * mult
            btc_comprado = aporte / preco

            estados[nome].btc += btc_comprado
            estados[nome].gasto += aporte
            estados[nome].dias += 1

            # Gravar na série
            if nome == "degrau":
                dia.alpha_degrau = alpha_ef
                dia.mult_degrau = mult
            elif nome == "rampa_unica":
                dia.alpha_rampa = alpha_ef
                dia.mult_rampa = mult
            elif nome == "ancora_1.0":
                dia.alpha_ancora = alpha_ef
                dia.mult_ancora = mult

        serie.append(dia)

    return estados, serie

# ─── Relatório ────────────────────────────────────────────────────────────────

def imprimir_resultado(alpha_usuario: float, estados: dict[str, Estado],
                       preco_final: float):
    dca = estados["dca_puro"]
    btc_dca = dca.btc
    gasto_dca = dca.gasto
    pm_dca = gasto_dca / btc_dca if btc_dca > 0 else 0

    print(f"\n{'='*72}")
    print(f"  Alpha usuário: {alpha_usuario}")
    print(f"  Dias simulados: {dca.dias} | Preço final: R$ {preco_final:,.0f}")
    print(f"{'='*72}")
    print(f"  {'Variante':<16} {'BTC':>12} {'Gasto (R$)':>14} {'PM (R$)':>12} "
          f"{'vs DCA':>8} {'vs Degrau':>10}")
    print(f"  {'-'*16} {'-'*12} {'-'*14} {'-'*12} {'-'*8} {'-'*10}")

    pm_degrau = None
    for nome in ["dca_puro", "degrau", "rampa_unica", "ancora_1.0"]:
        e = estados[nome]
        pm = e.gasto / e.btc if e.btc > 0 else 0

        if nome == "degrau":
            pm_degrau = pm

        # Vantagem vs DCA: preço médio menor = melhor
        vant_dca = ((pm_dca - pm) / pm_dca * 100) if pm_dca > 0 else 0
        vant_deg = ""
        if pm_degrau and nome not in ("dca_puro", "degrau"):
            v = (pm_degrau - pm) / pm_degrau * 100
            vant_deg = f"{v:+.3f}%"

        vant_str = f"{vant_dca:+.3f}%" if nome != "dca_puro" else "---"
        label = nome.replace("_", " ")

        print(f"  {label:<16} {e.btc:>12.8f} {e.gasto:>14,.2f} {pm:>12,.2f} "
              f"{vant_str:>8} {vant_deg:>10}")
    print()


def salvar_csv(serie: list[DiaSerie], alpha_usuario: float, outdir: str):
    fname = os.path.join(outdir, f"serie_alpha_{alpha_usuario:.2f}.csv")
    with open(fname, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "data", "preco", "z_score", "vol_ratio",
            "alpha_degrau", "alpha_rampa", "alpha_ancora",
            "mult_degrau", "mult_rampa", "mult_ancora", "mult_dca",
        ])
        for d in serie:
            w.writerow([
                d.data, f"{d.preco:.2f}", f"{d.z:.4f}", f"{d.vol_ratio:.4f}",
                f"{d.alpha_degrau:.4f}", f"{d.alpha_rampa:.4f}", f"{d.alpha_ancora:.4f}",
                f"{d.mult_degrau:.4f}", f"{d.mult_rampa:.4f}", f"{d.mult_ancora:.4f}",
                f"{d.mult_dca:.4f}",
            ])
    print(f"  CSV: {fname}")


def gerar_grafico(serie: list[DiaSerie], alpha_usuario: float, outdir: str):
    """Gera PNG com 3 subplots: alpha efetivo, multiplicador, e vol_ratio ao longo do tempo."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as mdates
        from datetime import datetime
    except ImportError:
        print("  [matplotlib não disponível — pulando gráfico]")
        return

    datas = [datetime.strptime(d.data, "%Y-%m-%d") for d in serie]
    vol_ratios = [d.vol_ratio for d in serie]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(f"Alpha adaptativo — degrau vs rampa vs âncora  |  α_usr = {alpha_usuario}",
                 fontsize=13, fontweight="bold")

    # --- Painel 1: alpha efetivo ---
    ax = axes[0]
    ax.plot(datas, [d.alpha_degrau for d in serie], label="degrau (atual)",
            linewidth=0.8, alpha=0.85)
    ax.plot(datas, [d.alpha_rampa for d in serie], label="rampa única (A)",
            linewidth=0.8, alpha=0.85)
    ax.plot(datas, [d.alpha_ancora for d in serie], label="âncora 1.0 (B)",
            linewidth=0.8, alpha=0.85)
    ax.axhline(alpha_usuario, color="gray", linestyle="--", linewidth=0.5, label="α base")
    ax.set_ylabel("alpha efetivo")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Painel 2: multiplicador ---
    ax = axes[1]
    ax.plot(datas, [d.mult_degrau for d in serie], label="degrau",
            linewidth=0.6, alpha=0.8)
    ax.plot(datas, [d.mult_rampa for d in serie], label="rampa única",
            linewidth=0.6, alpha=0.8)
    ax.plot(datas, [d.mult_ancora for d in serie], label="âncora 1.0",
            linewidth=0.6, alpha=0.8)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.5)
    ax.set_ylabel("mult_cdf")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Painel 3: vol_ratio com limiares ---
    ax = axes[2]
    ax.plot(datas, vol_ratios, color="purple", linewidth=0.6, alpha=0.8, label="vol_ratio")
    ax.axhline(0.95, color="green", linestyle="--", linewidth=0.5, label="lim_baixo (0.95)")
    ax.axhline(1.60, color="red", linestyle="--", linewidth=0.5, label="lim_alto (1.60)")
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=0.5)
    ax.set_ylabel("vol_ratio")
    ax.set_xlabel("Data")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=45)
    plt.tight_layout()

    fname = os.path.join(outdir, f"backtest_alpha_curva_{alpha_usuario:.2f}.png")
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  PNG: {fname}")

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Backtest alpha_de_vol: degrau vs rampa vs âncora")
    parser.add_argument("--db", default="stacker.db",
                        help="Caminho do banco SQLite ou CSV (date,close)")
    parser.add_argument("--alpha", nargs="+", type=float, default=[0.25],
                        help="Alpha(s) do usuário para testar (ex: 0.15 0.25 0.40)")
    parser.add_argument("--orcamento", type=float, default=1500.0,
                        help="Orçamento mensal (default: 1500)")
    parser.add_argument("--outdir", default=".", help="Diretório de saída para CSV e PNG")
    args = parser.parse_args()

    db_path = Path(args.db).resolve()
    if not db_path.exists():
        print(f"ERRO: banco não encontrado: {db_path}")
        sys.exit(1)

    print(f"Banco: {db_path}")
    precos = carregar_precos(str(db_path))
    print(f"Preços carregados: {len(precos)} dias ({precos[0][0]} → {precos[-1][0]})")

    preco_final = precos[-1][1]

    for alpha in args.alpha:
        estados, serie = rodar_backtest(precos, alpha, args.orcamento)
        imprimir_resultado(alpha, estados, preco_final)
        salvar_csv(serie, alpha, args.outdir)
        gerar_grafico(serie, alpha, args.outdir)

    # --- Resumo comparativo se múltiplos alphas ---
    if len(args.alpha) > 1:
        print(f"\n{'='*72}")
        print(f"  RESUMO: vantagem da âncora 1.0 (B) vs degrau atual")
        print(f"{'='*72}")
        print(f"  {'Alpha':>8} {'PM degrau':>14} {'PM âncora':>14} {'Delta':>10}")
        print(f"  {'-'*8} {'-'*14} {'-'*14} {'-'*10}")
        for alpha in args.alpha:
            estados, _ = rodar_backtest(precos, alpha, args.orcamento)
            e_deg = estados["degrau"]
            e_anc = estados["ancora_1.0"]
            pm_deg = e_deg.gasto / e_deg.btc if e_deg.btc > 0 else 0
            pm_anc = e_anc.gasto / e_anc.btc if e_anc.btc > 0 else 0
            delta = (pm_deg - pm_anc) / pm_deg * 100 if pm_deg > 0 else 0
            print(f"  {alpha:>8.2f} {pm_deg:>14,.2f} {pm_anc:>14,.2f} {delta:>+9.3f}%")
        print()


if __name__ == "__main__":
    main()
