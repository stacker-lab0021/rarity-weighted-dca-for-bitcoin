"""
Fetch de dados históricos BTC/BRL para backtest.
Requer internet para baixar dados públicos.

Estratégia:
  1. BTC/USD diário via CoinGecko (free, sem API key)
  2. USD/BRL diário via BCB (Banco Central)
  3. Multiplica → BTC/BRL

Saída: dados_btcbrl.csv (date,close)

Uso:
    python fetch_data.py                    # padrão: 2018-01-01 até hoje
    python fetch_data.py --inicio 2016-01-01
    python fetch_data.py --btcusd           # salva só BTC/USD (sem câmbio)
"""
import argparse
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests
import pandas as pd


def fetch_btcusd_coingecko(inicio: str, fim: str) -> pd.DataFrame:
    """
    BTC/USD diário via CoinGecko (API pública, sem key).
    Limite: 365 dias por request → faz múltiplas chamadas.
    """
    dt_inicio = datetime.strptime(inicio, "%Y-%m-%d")
    dt_fim = datetime.strptime(fim, "%Y-%m-%d")

    todos = []
    cursor = dt_inicio

    while cursor < dt_fim:
        chunk_end = min(cursor + timedelta(days=360), dt_fim)
        ts_from = int(cursor.timestamp())
        ts_to = int(chunk_end.timestamp())

        url = (
            f"https://api.coingecko.com/api/v3/coins/bitcoin/market_chart/range"
            f"?vs_currency=usd&from={ts_from}&to={ts_to}"
        )
        print(f"  CoinGecko: {cursor.date()} → {chunk_end.date()}...", end=" ")

        r = requests.get(url, timeout=30)
        if r.status_code == 429:
            print("rate limit, aguardando 60s...")
            time.sleep(60)
            continue
        r.raise_for_status()

        prices = r.json().get("prices", [])
        for ts_ms, price in prices:
            d = datetime.utcfromtimestamp(ts_ms / 1000).strftime("%Y-%m-%d")
            todos.append({"date": d, "btcusd": price})

        print(f"{len(prices)} pontos")
        cursor = chunk_end + timedelta(days=1)
        time.sleep(6)  # rate limit CoinGecko free: 10-30 req/min

    df = pd.DataFrame(todos)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset="date").sort_values("date").set_index("date")
    return df


def fetch_usdbrl_bcb(inicio: str, fim: str) -> pd.DataFrame:
    """USD/BRL diário via Banco Central do Brasil (PTAX)."""
    url = (
        "https://olinda.bcb.gov.br/olinda/servico/PTAX/versao/v1/odata/"
        "CotacaoDolarPeriodo(dataInicial=@di,dataFinalCotacao=@df)"
        f"?@di='{inicio}'&@df='{fim}'"
        "&$format=json&$select=cotacaoCompra,cotacaoVenda,dataHoraCotacao"
    )
    # BCB espera MM-DD-YYYY
    di = datetime.strptime(inicio, "%Y-%m-%d").strftime("%m-%d-%Y")
    df_str = datetime.strptime(fim, "%Y-%m-%d").strftime("%m-%d-%Y")
    url = (
        "https://olinda.bcb.gov.br/olinda/servico/PTAX/versao/v1/odata/"
        f"CotacaoDolarPeriodo(dataInicial=@di,dataFinalCotacao=@df)"
        f"?@di='{di}'&@df='{df_str}'"
        "&$format=json&$select=cotacaoCompra,cotacaoVenda,dataHoraCotacao"
    )
    print(f"  BCB PTAX: {inicio} → {fim}...", end=" ")
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    valores = r.json().get("value", [])
    print(f"{len(valores)} cotações")

    por_dia = {}
    for v in valores:
        d = v["dataHoraCotacao"][:10]
        media = (float(v["cotacaoCompra"]) + float(v["cotacaoVenda"])) / 2
        por_dia[d] = media

    df = pd.DataFrame([
        {"date": k, "usdbrl": v} for k, v in por_dia.items()
    ])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    return df


def main():
    parser = argparse.ArgumentParser(description="Fetch BTC/BRL histórico para backtest")
    parser.add_argument("--inicio", default="2018-01-01", help="Data início (YYYY-MM-DD)")
    parser.add_argument("--fim", default=date.today().isoformat(), help="Data fim")
    parser.add_argument("--btcusd", action="store_true", help="Salvar só BTC/USD (sem câmbio)")
    parser.add_argument("--output", default="dados_btcbrl.csv", help="Arquivo de saída")
    args = parser.parse_args()

    print(f"Período: {args.inicio} → {args.fim}\n")

    # BTC/USD
    print("Buscando BTC/USD (CoinGecko)...")
    btcusd = fetch_btcusd_coingecko(args.inicio, args.fim)
    print(f"  Total: {len(btcusd)} dias\n")

    if args.btcusd:
        out = btcusd.reset_index().rename(columns={"btcusd": "close"})
        out[["date", "close"]].to_csv(args.output, index=False)
        print(f"Salvo: {args.output} (BTC/USD)")
        return

    # USD/BRL
    print("Buscando USD/BRL (BCB PTAX)...")
    usdbrl = fetch_usdbrl_bcb(args.inicio, args.fim)
    print(f"  Total: {len(usdbrl)} dias\n")

    # Merge
    merged = btcusd.join(usdbrl, how="inner")
    merged["close"] = merged["btcusd"] * merged["usdbrl"]
    merged = merged.dropna(subset=["close"])

    print(f"Merge: {len(merged)} dias com ambos os dados")
    print(f"  Primeiro: {merged.index[0].date()} — BTC/BRL R$ {merged['close'].iloc[0]:,.0f}")
    print(f"  Último:   {merged.index[-1].date()} — BTC/BRL R$ {merged['close'].iloc[-1]:,.0f}")

    out = merged.reset_index()[["date", "close"]]
    out.to_csv(args.output, index=False)
    print(f"\nSalvo: {args.output}")

    # Salvar componentes também
    btcusd.reset_index().to_csv("dados_btcusd.csv", index=False)
    usdbrl.reset_index().to_csv("dados_usdbrl.csv", index=False)
    print("  + dados_btcusd.csv, dados_usdbrl.csv")


if __name__ == "__main__":
    main()
