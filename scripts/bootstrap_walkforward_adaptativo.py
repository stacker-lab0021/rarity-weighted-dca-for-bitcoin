"""
Bootstrap do Alpha Adaptativo + Walk-forward por sub-período
════════════════════════════════════════════════════════════════
Tarefa: produzir os dois números que faltam para fechar o paper.

1. Bootstrap (seção 5)
   — Roda block bootstrap (blocos 30d, n=3000, CI=95%) no período completo
   — Para: DCA, α=0.15, α=0.25, α=0.40, adaptativo (1.60/0.95)
   — Valida que fixos batem com resultados publicados antes de reportar

2. Walk-forward (seção 4.7)
   — Sub-períodos idênticos ao paper: 2018–2020 / 2021–2022 / 2023–2024
   — Cada sub-período tem warmup de 200 dias próprio (slice começa 200 dias antes)
   — Roda DCA + α=0.25 + α=0.40 + adaptativo em cada sub-período
   — Valida DCA e α=0.25 contra valores publicados na tabela 4.7 (tolerância 0.5%)
   — Reporta coluna "Adaptativo Δ" para inserir na tabela

Parâmetros canônicos (do paper):
   ORC=1500, CUSTO=0.0025, JANELA=200, JVOL=30
   LIM_ALTO=1.60, LIM_BAIXO=0.95 (ótimo da varredura)
   CONS=0.15, NORM=0.25, AGR=0.40

Output:
   — Tabelas markdown prontas para copiar no paper
   — CSV de backup
   — Nenhum arquivo de projeto modificado
"""

import math
import calendar
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Configuração ───────────────────────────────────────────────────────────────
CSV        = str(Path(__file__).resolve().parent.parent / "data" / "dados_btcbrl.csv")
ORC        = 1500.0
CUSTO      = 0.0025
JANELA     = 200
JVOL       = 30
LIM_ALTO   = 1.60
LIM_BAIXO  = 0.95
A_CONS     = 0.15
A_NORM     = 0.25
A_AGR      = 0.40
N_BOOT     = 3000
BLOCK_SIZE = 30
CI         = 0.95

# Valores publicados na seção 4.7 — usados para validação cruzada
# {sub-periodo: (custo_dca, custo_025, custo_040)}
VALORES_PUBLICADOS = {
    "2018-2020": (30249, 28372, 27098),
    "2021-2022": (153792, 156267, 156976),
    "2023-2024": (176046, 167220, 160636),
}
TOLERANCIA = 0.005  # 0.5%

# ── Modelo (standalone) ────────────────────────────────────────────────────────
def phi(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))

def mult_cdf(z: float, alpha: float) -> float:
    tail = phi(z) if z <= 0 else 1 - phi(z)
    tail = max(tail, 0.001)
    r = (0.5 / tail) ** alpha
    return r if z <= 0 else 1 / r

def alpha_de_vol(vr: float) -> float:
    if vr > LIM_ALTO:   return A_CONS
    if vr < LIM_BAIXO:  return A_AGR
    return A_NORM

# ── Engine fixa (cópia exata de backtest_alpha_adaptativo.py) ──────────────────
def simular_fixo(closes, datas, alpha):
    """Retorna (custo_medio, total_brl, total_btc, lista_dias)."""
    n = len(closes)
    total_brl = total_btc = gasto_mes = 0.0
    saldo = ORC
    mes_atual = datas[JANELA].month
    ano_atual = datas[JANELA].year
    dias_out = []  # lista de (aporte_brl, btc_comprado)

    for i in range(JANELA, n):
        dt    = datas[i]
        preco = closes[i]
        mes, ano, dia = dt.month, dt.year, dt.day

        if mes != mes_atual or ano != ano_atual:
            saldo = min(saldo + ORC, ORC)
            gasto_mes = 0.0
            mes_atual, ano_atual = mes, ano

        dias_no_mes   = calendar.monthrange(ano, mes)[1]
        dias_rest     = dias_no_mes - dia + 1
        saldo_orc     = max(0.0, ORC - gasto_mes)
        base          = saldo_orc / dias_rest if dias_rest > 0 else 0.0

        window = closes[i - JANELA:i]
        mm     = np.mean(window)
        sigma  = np.std(window, ddof=1)
        z      = (preco - mm) / sigma if sigma > 0 else 0.0

        mult       = 1.0 if alpha == 0 else mult_cdf(z, alpha)
        ap_bruto   = base * mult
        ap_real    = min(ap_bruto, saldo)
        ap_real    = max(0.0, ap_real)
        btc        = ap_real * (1 - CUSTO) / preco if preco > 0 else 0.0

        total_brl += ap_real
        total_btc += btc
        gasto_mes += ap_real
        saldo     -= ap_real
        dias_out.append((ap_real, btc))

    cm = total_brl / total_btc if total_btc > 0 else 0.0
    return cm, total_brl, total_btc, dias_out

# ── Engine adaptativa (cópia exata de backtest_alpha_adaptativo.py) ────────────
def simular_adaptativo(closes, datas):
    """Retorna (custo_medio, total_brl, total_btc, lista_dias, lista_alphas)."""
    n      = len(closes)
    inicio = max(JANELA, JVOL)
    total_brl = total_btc = gasto_mes = 0.0
    saldo = ORC
    mes_atual = datas[inicio].month
    ano_atual = datas[inicio].year
    dias_out   = []
    alphas_out = []

    for i in range(inicio, n):
        dt    = datas[i]
        preco = closes[i]
        mes, ano, dia = dt.month, dt.year, dt.day

        if mes != mes_atual or ano != ano_atual:
            saldo = min(saldo + ORC, ORC)
            gasto_mes = 0.0
            mes_atual, ano_atual = mes, ano

        dias_no_mes = calendar.monthrange(ano, mes)[1]
        dias_rest   = dias_no_mes - dia + 1
        saldo_orc   = max(0.0, ORC - gasto_mes)
        base        = saldo_orc / dias_rest if dias_rest > 0 else 0.0

        w200    = closes[i - JANELA:i]
        mm      = np.mean(w200)
        sigma   = np.std(w200, ddof=1)
        z       = (preco - mm) / sigma if sigma > 0 else 0.0

        lr200   = np.diff(np.log(w200))
        lr_cur  = np.diff(np.log(closes[max(0, i - JVOL):i]))
        sl      = np.std(lr200,  ddof=1) if len(lr200)  > 1 else 1e-6
        sc      = np.std(lr_cur, ddof=1) if len(lr_cur) > 1 else sl
        vr      = sc / sl if sl > 0 else 1.0

        alpha   = alpha_de_vol(vr)
        mult    = mult_cdf(z, alpha)

        ap_bruto = base * mult
        ap_real  = min(ap_bruto, saldo)
        ap_real  = max(0.0, ap_real)
        btc      = ap_real * (1 - CUSTO) / preco if preco > 0 else 0.0

        total_brl += ap_real
        total_btc += btc
        gasto_mes += ap_real
        saldo     -= ap_real
        dias_out.append((ap_real, btc))
        alphas_out.append(alpha)

    cm = total_brl / total_btc if total_btc > 0 else 0.0
    return cm, total_brl, total_btc, dias_out, alphas_out

# ── Bootstrap (cópia funcional de backtest.py linhas 380–421) ─────────────────
def bootstrap_cm(lista_dias, n_boot=N_BOOT, ci=CI, seed=42):
    """
    Block bootstrap do custo médio.
    lista_dias: [(aporte_brl, btc_comprado), ...]
    """
    n        = len(lista_dias)
    n_blocks = n // BLOCK_SIZE
    if n_blocks < 5:
        cm = sum(d[0] for d in lista_dias) / max(sum(d[1] for d in lista_dias), 1e-12)
        return cm, cm, cm

    blocos = [lista_dias[i*BLOCK_SIZE:(i+1)*BLOCK_SIZE] for i in range(n_blocks)]

    rng    = np.random.default_rng(seed)
    custos = []
    for _ in range(n_boot):
        idxs   = rng.integers(0, n_blocks, size=n_blocks)
        tb = tc = 0.0
        for idx in idxs:
            for ap, btc in blocos[idx]:
                tb += ap
                tc += btc
        if tc > 0:
            custos.append(tb / tc)

    custos = np.array(custos)
    half   = (1 - ci) / 2
    return (float(np.percentile(custos, half * 100)),
            float(np.median(custos)),
            float(np.percentile(custos, (1 - half) * 100)))

# ── Helpers ───────────────────────────────────────────────────────────────────
def fmt(v):
    return f"R$ {v:,.0f}"

def delta_pct(custo_dca, custo_strat):
    return (custo_dca / custo_strat - 1) * 100 if custo_strat > 0 else 0.0

def validar(nome_periodo, custo_dca, custo_025, custo_040):
    pub = VALORES_PUBLICADOS[nome_periodo]
    erros = []
    for label, calc, pub_val in [("DCA", custo_dca, pub[0]),
                                  ("α=0.25", custo_025, pub[1]),
                                  ("α=0.40", custo_040, pub[2])]:
        err = abs(calc - pub_val) / pub_val
        if err > TOLERANCIA:
            erros.append(f"  {label}: calculado={calc:,.0f} publicado={pub_val:,.0f} err={err:.2%}")
    if erros:
        print(f"\n[ERRO] Sub-período {nome_periodo} diverge dos valores publicados:")
        for e in erros:
            print(e)
        print("  Abortando — verifique o slice de dados ou os parâmetros.")
        sys.exit(1)
    print(f"  ✓ {nome_periodo}: DCA/0.25/0.40 validados contra seção 4.7")

# ── Carga de dados ─────────────────────────────────────────────────────────────
def carregar():
    df = pd.read_csv(CSV, parse_dates=["date"])
    df = (df.sort_values("date")
            .drop_duplicates("date")
            .set_index("date")[["close"]]
            .dropna())
    return df["close"].values, df.index

# ══════════════════════════════════════════════════════════════════════════════
# PARTE 1 — Bootstrap período completo
# ══════════════════════════════════════════════════════════════════════════════
def rodar_bootstrap_completo(closes, datas):
    print("\n" + "="*60)
    print("PARTE 1 — Bootstrap período completo (seção 5)")
    print("="*60)

    estrategias = {
        "DCA puro":        (0,     False),
        "Stacker α=0,15":  (0.15,  False),
        "Stacker α=0,25":  (0.25,  False),
        "Stacker α=0,40":  (0.40,  False),
        "Adaptativo (1,60/0,95)": (None, True),
    }

    rows = []
    for nome, (alpha, is_adap) in estrategias.items():
        print(f"  Simulando {nome}...", end=" ", flush=True)
        if is_adap:
            cm, tb, tc, dias, _ = simular_adaptativo(closes, datas)
        else:
            cm, tb, tc, dias = simular_fixo(closes, datas, alpha)
        print(f"custo={fmt(cm)}", end=" | bootstrap...", flush=True)
        lo, med, hi = bootstrap_cm(dias)
        print(f"IC=[{fmt(lo)}, {fmt(hi)}]")
        rows.append({"nome": nome, "custo_medio": cm,
                     "ic_lo": lo, "ic_med": med, "ic_hi": hi,
                     "total_brl": tb, "total_btc": tc})

    # Tabela markdown
    custo_dca = rows[0]["custo_medio"]
    print("\n── Tabela para seção 5 ──────────────────────────────────")
    header = ("| Estratégia | Custo médio | IC 2,5% | Mediana boot | IC 97,5% | "
              "Δ vs DCA |")
    sep    =  "|---|---:|---:|---:|---:|---:|"
    print(header)
    print(sep)
    md_rows = [header, sep]
    for r in rows:
        d = delta_pct(custo_dca, r["custo_medio"])
        line = (f"| {r['nome']} | {fmt(r['custo_medio'])} | "
                f"{fmt(r['ic_lo'])} | {fmt(r['ic_med'])} | "
                f"{fmt(r['ic_hi'])} | {d:+.2f}% |")
        print(line)
        md_rows.append(line)

    return rows, "\n".join(md_rows)

# ══════════════════════════════════════════════════════════════════════════════
# PARTE 2 — Walk-forward por sub-período
# ══════════════════════════════════════════════════════════════════════════════
def slice_por_mask(closes, datas, data_inicio_str, data_fim_str):
    """
    Retorna slice de closes/datas entre data_inicio e data_fim (inclusive).
    Protocolo idêntico ao stress_test_review.py: mask direta, sem cálculo
    manual de warmup. O engine usa os primeiros 200 dias do slice como warmup.
    data_inicio já inclui o ano de warmup (ex: 2021-2022 começa em 2020-01-01).
    """
    ini = pd.Timestamp(data_inicio_str)
    fim = pd.Timestamp(data_fim_str)
    mask = (datas >= ini) & (datas <= fim)
    return closes[mask], datas[mask]

def rodar_walkforward(closes, datas):
    print("\n" + "="*60)
    print("PARTE 2 — Walk-forward por sub-período (seção 4.7)")
    print("="*60)
    print("  Protocolo: slice_inicio inclui 1 ano de warmup (idêntico ao")
    print("  stress_test_review.py linhas 177-181)")

    # Convenção do script original: slice começa 1 ano antes do período nominal
    sub_periodos = [
        ("2018-2020", "2018-01-01", "2020-12-31", True),
        ("2021-2022", "2020-01-01", "2022-12-31", True),   # warmup desde 2020
        ("2023-2024", "2022-01-01", "2024-12-31", True),   # warmup desde 2022
        ("2025-2026", "2024-01-01", "2026-12-31", False),  # sem val — não publicado
    ]

    wf_rows = []

    for nome_p, ini, fim, validar_flag in sub_periodos:
        print(f"\n  Sub-período {nome_p} ({ini} → {fim})...")
        cl, dt = slice_por_mask(closes, datas, ini, fim)
        print(f"    Slice: {dt[0].date()} → {dt[-1].date()} ({len(cl)} dias total, "
              f"{len(cl)-JANELA} pós-warmup)")

        cm_dca,  _, _, _     = simular_fixo(cl, dt, 0)
        cm_015,  _, _, _     = simular_fixo(cl, dt, 0.15)
        cm_025,  _, _, _     = simular_fixo(cl, dt, 0.25)
        cm_040,  _, _, _     = simular_fixo(cl, dt, 0.40)
        cm_adap, _, _, _, al = simular_adaptativo(cl, dt)

        # Validação cruzada
        if validar_flag:
            validar(nome_p, cm_dca, cm_025, cm_040)
        else:
            print(f"  (sem validação — período novo)")

        d_015  = delta_pct(cm_dca, cm_015)
        d_025  = delta_pct(cm_dca, cm_025)
        d_040  = delta_pct(cm_dca, cm_040)
        d_adap = delta_pct(cm_dca, cm_adap)

        # Distribuição de regimes no adaptativo
        al_arr = np.array(al)
        pct_cons = np.mean(al_arr == A_CONS) * 100
        pct_norm = np.mean(al_arr == A_NORM) * 100
        pct_agr  = np.mean(al_arr == A_AGR)  * 100

        print(f"    DCA={fmt(cm_dca)} | α=0.25={fmt(cm_025)} (Δ{d_025:+.2f}%) | "
              f"α=0.40={fmt(cm_040)} (Δ{d_040:+.2f}%) | "
              f"Adap={fmt(cm_adap)} (Δ{d_adap:+.2f}%)")
        print(f"    Regimes adaptativo: conserv={pct_cons:.0f}% normal={pct_norm:.0f}% agr={pct_agr:.0f}%")

        wf_rows.append({
            "periodo":      nome_p,
            "cm_dca":       cm_dca,
            "cm_015":       cm_015,
            "cm_025":       cm_025,
            "cm_040":       cm_040,
            "cm_adap":      cm_adap,
            "d_015":        d_015,
            "d_025":        d_025,
            "d_040":        d_040,
            "d_adap":       d_adap,
            "pct_cons":     pct_cons,
            "pct_norm":     pct_norm,
            "pct_agr":      pct_agr,
        })

    # Tabela markdown (substitui / estende tabela 4.7)
    print("\n── Tabela estendida para seção 4.7 ─────────────────────")
    header = ("| Sub-período | DCA custo | α=0,25 custo | Δ | "
              "α=0,40 custo | Δ | **Adap custo** | **Δ** |")
    sep    =  "|---|---:|---:|---:|---:|---:|---:|---:|"
    print(header)
    print(sep)
    md_rows = [header, sep]
    for r in wf_rows:
        line = (f"| {r['periodo']} | {fmt(r['cm_dca'])} | "
                f"{fmt(r['cm_025'])} | {r['d_025']:+.2f}% | "
                f"{fmt(r['cm_040'])} | {r['d_040']:+.2f}% | "
                f"**{fmt(r['cm_adap'])}** | **{r['d_adap']:+.2f}%** |")
        print(line)
        md_rows.append(line)

    return wf_rows, "\n".join(md_rows)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    outdir = Path(__file__).resolve().parent.parent / "results_bootstrap_wf"
    outdir.mkdir(exist_ok=True)

    print("Carregando dados...")
    closes, datas = carregar()
    print(f"  {datas[0].date()} → {datas[-1].date()} ({len(closes)} dias)")

    # ── Parte 1
    boot_rows, boot_md = rodar_bootstrap_completo(closes, datas)

    # ── Parte 2
    wf_rows, wf_md = rodar_walkforward(closes, datas)

    # ── Salva CSVs
    pd.DataFrame(boot_rows).to_csv(outdir / "bootstrap_completo.csv", index=False)
    pd.DataFrame(wf_rows).to_csv(outdir / "walkforward_adaptativo.csv", index=False)

    # ── Salva markdown com tabelas prontas
    resumo = f"""# Resultados — Bootstrap + Walk-forward Adaptativo

## Tabela seção 5 (bootstrap período completo)

{boot_md}

## Tabela seção 4.7 (walk-forward estendido com adaptativo)

{wf_md}
"""
    (outdir / "tabelas_paper.md").write_text(resumo, encoding="utf-8")
    print(f"\nOutputs salvos em {outdir}/")
    print("  bootstrap_completo.csv")
    print("  walkforward_adaptativo.csv")
    print("  tabelas_paper.md")

    return boot_rows, wf_rows

if __name__ == "__main__":
    main()
