# Rarity-Weighted Dollar-Cost Averaging

Technical documentation and empirical validation of an adaptive DCA model for Bitcoin accumulation that weights contributions by the inverse of the price's tail probability relative to its moving average.

**[Read the paper (English)](docs/stacker_paper_english.pdf)** · **[Ler o paper (Português)](docs/stacker_paper_portugues.pdf)**

## Abstract

Dollar-cost averaging (DCA) treats every day as equal, ignoring that some represent statistically rare events. This document describes an adaptive DCA model that weights contributions by the inverse of the price's tail probability relative to its moving average, compressed by an adjustment exponent (α). The formula has two terms and one parameter, with properties derived from the normal distribution CDF.

Backtest over 2,061 days of real BTC/BRL data (2018–2026) shows a **+1.9% to +6.8%** improvement in average cost efficiency vs pure DCA. On BTC/USD with an identical protocol, the advantage is **+3.6% to +6.5%** — suggesting the edge reflects the asset's structure, not the denomination pair.

The choice of normal CDF is validated by elimination against t-Student, logistic sigmoid, and empirical CDF. A central insight: the normal is not the correct distribution for Bitcoin returns (which are leptokurtic), but that is precisely why it works — it systematically overestimates the rarity of extreme events, generating the allocation bias that produces the edge.

All code and data are available for reproduction.

## Repository structure

```
├── docs/
│   ├── stacker_paper_english.pdf     # Full paper (EN)
│   └── stacker_paper_portugues.pdf   # Full paper (PT-BR)
├── stacker_paper_v8_en.md            # Source markdown (EN)
├── stacker_paper_v8_pt.md            # Source markdown (PT-BR)
├── scripts/                          # Backtest and analysis code
│   ├── backtest.py                   # Core engine
│   ├── fetch_data.py                 # Data fetcher (CoinGecko + BCB PTAX)
│   ├── analise_estendida.py          # Extended analysis
│   ├── backtest_janelas.py           # Window sensitivity
│   ├── backtest_7d.py                # 7-day series comparison
│   ├── backtest_alpha_adaptativo.py  # Adaptive alpha by volatility
│   ├── backtest_alpha_curva.py       # Alpha curve analysis
│   ├── sweep_limiares.py             # Threshold sweep
│   ├── bootstrap_walkforward_adaptativo.py  # Bootstrap + walk-forward
│   ├── paper_v2_tests.py             # Carry-over and dip check tests
│   ├── stress_test_review.py         # Reviewer stress tests
│   ├── analise_onchain.py            # On-chain correlation (MVRV, Puell)
│   ├── test_ecdf.py                  # ECDF comparison test
│   └── test_sigmoid.py               # Sigmoid comparison test
├── data/                             # Public market data
│   ├── dados_btcbrl.csv              # BTC/BRL daily (2018–2026)
│   ├── dados_btcbrl_7d.csv           # BTC/BRL 7-day series
│   └── btcusd_raw.csv                # BTC/USD OHLCV
├── graficos/                         # Generated charts (22 PNGs)
└── build_docs.py                     # Markdown → DOCX converter
```

## Reproducing

```bash
# Install dependencies
pip install pandas numpy scipy matplotlib

# Run the core backtest
python scripts/backtest.py

# Fetch fresh data (optional — CSVs included)
pip install requests
python scripts/fetch_data.py
```

## License

- **Paper, charts, and documentation:** [CC BY 4.0](LICENSE)
- **Code (scripts):** [MIT](LICENSE-CODE)
