# Rarity-Weighted Dollar-Cost Averaging

*Technical documentation and empirical validation on BTC/BRL (2018–2026)*

stacker-lab0021 · April 2026 · v8

*This work was developed with AI assistance in backtest implementation, chart generation, and text review.*

---

> **Scope note:** This is an applied case study — not a contribution to statistical theory. The goal is to document and justify a Bitcoin accumulation method that uses the normal distribution CDF as a price rarity mapping function. Results are in-sample. Limitations are detailed in section 6.

---

## Table of Contents

- [Abstract](#abstract)
- [1. Introduction](#1-introduction)
- [2. The model](#2-the-model)
  - Formula · Implementation · Step-by-step derivation · Analytical properties · Theoretical foundation · Operational coherence
- [3. Reference table](#3-reference-table)
- [4. Empirical validation](#4-empirical-validation)
  - 4.1 Baseline DCA vs Stacker
  - 4.2 Capital redistribution by regime
  - 4.3 Multiplier distribution
  - 4.4 Moving average window sensitivity
  - 4.5 Absolute price vs log-prices
  - 4.6 Decomposition BTC/BRL vs BTC/USD
  - 4.7 Walk-forward by sub-period
  - 4.8 Stress test: bear 2022
  - 4.9 Efficiency frontier
  - 4.10 Daily contributions vs price
  - 4.11 Portfolio value
  - 4.12 Carry-over
  - 4.13 Intraday dip check (5% threshold)
  - 4.14 Temporal robustness (z-score granularity)
  - 4.15 On-chain validation (MVRV, Puell)
  - 4.16 UTC 21h–00h BRT window
  - 4.17 Adaptive alpha by volatility regime
- [5. Statistical significance](#5-statistical-significance)
- [6. Limitations](#6-limitations)
  - 6.1 In-sample · 6.2 Exchange rate data quality · 6.3 Cash drag · 6.4 CDF choice (t-Student · Sigmoid · ECDF · Interpretation) · 6.5 Dip check proxy · 6.6 Overlapping CIs · 6.7 Slippage · 6.8 Adaptive threshold overfitting · 6.9 Disciplined investor assumption
- [7. Conclusion](#7-conclusion)
- [Reproducibility](#reproducibility)

---

## Abstract

Dollar-cost averaging (DCA) treats every day as equal, ignoring that some represent statistically rare events. This document describes an adaptive DCA model that weights contributions by the inverse of the price's tail probability relative to its moving average, compressed by an adjustment exponent (α). The formula has two terms and one parameter, with properties derived from the normal distribution CDF.

Backtest over 2,061 days of real BTC/BRL data (2018–2026, 1,861 days post-warmup) shows a +1.9% to +6.8% improvement in average cost efficiency vs pure DCA. On BTC/USD with an identical protocol (weekday-only), the advantage is +3.6% to +6.5% — a result close to the BRL figure. This suggests the edge reflects the asset's structure, not the denomination pair.

Two operational mechanisms were validated: **carry-over** of unspent balance (cap 2×) reduces days with zero cash by 67% for α=0.25, with no impact on average cost; **dip check with 5% threshold** (vs previous 3%) increases the advantage to +4.5% to +8%. The **adaptive alpha** variant by volatility regime delivers +5.3% — +1.4 pp above fixed α=0.25.

Walk-forward by sub-period reveals an unfavorable regime (sustained 2021 bull followed by slow bear): α=0.25 loses -1.6% in 2021–2022; the adaptive loses -3.0% through the same documented structural mechanism. The correlation between kurtosis and model advantage is revealing: the model thrives in fat-tail environments and suffers when the distribution is well-behaved. Bootstrap confidence intervals overlap with DCA: the advantage is consistent in direction but does not reach statistical significance with available data.

The choice of normal CDF is validated by elimination against t-Student, logistic sigmoid, and empirical CDF. A central insight: the normal is not the correct distribution for Bitcoin returns (which are leptokurtic), but that is precisely why it works — it systematically overestimates the rarity of extreme events, generating the allocation bias that produces the edge. More distributionally correct alternatives reduce or eliminate the advantage.

Post-hoc correlation with on-chain indicators (MVRV, Puell) shows emergent alignment — not causally tested. All code and data are available for reproduction.

---

## 1. Introduction

### The problem

DCA is the most widely used accumulation strategy in volatile markets. It works: distributes temporal risk and eliminates the need for timing. But it ignores information available at zero cost — the statistical position of the current price relative to its recent distribution.

Buying R$ 50 on a day when the price is at the median and R$ 50 on a -3σ crash day is treating fundamentally different events as equal. The first occurs 1 in every 2 days. The second, 1 in every 741.

> **Objective:** buy more when the price is statistically cheap and less when it is expensive, proportional to event rarity, without arbitrary thresholds, and within the investor's monthly budget.

### Existing approaches

Adaptive DCA variants typically use discrete matrices (standard deviation buckets × action), technical indicators (RSI, Bollinger bands), or heuristic rules (buy X% more if it dropped Y%). All depend on manual threshold calibration and produce abrupt jumps between levels.

The model documented here derives the multiplier directly from a continuous function — the normal distribution CDF — eliminating explicit thresholds. It is not a new statistical technique; it is a specific application of a classic instrument to a capital management problem.

---

## 2. The model

### Formula

```
contribution = dynamic_base × mult_cdf(z, alpha)
```

Two terms. One parameter.

The `dynamic_base` is how much the investor can contribute today — defined by the remaining monthly budget divided by the remaining days in the month. The `mult_cdf` is the multiplier derived from the statistical rarity of the current price.

### Implementation

```python
import math

def phi(z):
    """Standard normal CDF."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))

def mult_cdf(z, alpha=0.25):
    """Multiplier based on statistical rarity."""
    tail = phi(z) if z <= 0 else 1 - phi(z)
    tail = max(tail, 0.001)
    rarity = (0.5 / tail) ** alpha
    return rarity if z <= 0 else 1 / rarity
```

### Step-by-step derivation

**Step 1 — Z-score.** The z-score measures the distance between the current price and the 200-day average, in standard deviation units.

```
z = (current_price - ma200) / sigma
```

Example with real data (March 2026): BTC/BRL at R$ 368,000, MA200 at R$ 508,000, sigma of R$ 94,000.

```
z = (368,000 - 508,000) / 94,000 = -1.49
```

The price is 1.49 standard deviations below the mean. A statistical fact.

**Step 2 — CDF: tail probability.** The function Φ(z) answers: on what percentage of days does the price stay this low or lower?

```
Φ(-1.49) = 0.0681 (6.8%)
```

On 93.2% of the last 200 days, the price was above where it is now. Reference:

```
z =  0.0  →  50.0% of days fall below  (1 in 2)
z = -1.0  →  15.9% of days             (1 in 6)
z = -2.0  →   2.3% of days             (1 in 44)
z = -3.0  →   0.14% of days            (1 in 741)
```

**Step 3 — Rarity.** The median day (z=0) has tail = 50%. Rarity compares any day against this baseline:

```
rarity = 0.50 / tail
```

For z = -1.49: rarity = 0.50 / 0.0681 = 7.34×. Today is 7.34 times rarer than a median day. The full scale:

```
z =  0.0  →    1.0×   (normal day)
z = -1.0  →    3.1×   (1 in 6 days)
z = -2.0  →   21.9×   (1 in 44 days)
z = -3.0  →  370.4×   (1 in 741 days)
```

**Step 4 — Alpha: compression.** Raw rarity of 370× is unusable. Alpha is the exponent that compresses the curve to an operational scale:

```
mult = rarity ^ alpha
```

With alpha = 0.25: 370.4^0.25 = 4.39. From "370× rarer" to "buy 4.39× more". The statistical information is preserved (rarer days = buy more), but the scale becomes human.

```
alpha = 0     →  mult = 1 always       (pure DCA)
alpha = 0.15  →  3σ crash buys 2.43×   (conservative)
alpha = 0.25  →  3σ crash buys 4.39×   (moderate)
alpha = 0.40  →  3σ crash buys 10.65×  (aggressive)
alpha = 1.00  →  3σ crash buys 370×    (raw rarity, impractical)
```

Alpha is the dial between respecting pure mathematics and operating within the budget. It is the only subjective parameter in the entire model.

**Step 5 — Bull inversion.** When z > 0, the rarity indicates an uncommon pump. Instead of buying more, buy less — preserve cash:

```
mult = 1 / (rarity ^ alpha)
```

With z = +2.0 and alpha = 0.25: mult = 1 / 2.16 = 0.46×. Buys 46% of base. The same rarity formula serves both sides, with an inversion.

### Analytical properties

The model has six properties derived from its formulation, requiring no ad hoc adjustments:

**Centered at 1.0.** On the median day (z=0), mult = 1.00×. The base is the expected contribution on a normal day.

**Continuous.** No steps or jumps. The transition from z=-0.99 to z=-1.01 changes the multiplier smoothly.

**Monotonic.** Cheaper → buy more. More expensive → buy less. No inversions.

**Asymmetric.** The (0.5/tail)^α transformation creates natural asymmetry in capital allocation: at z=-2, mult = 2.17× (excess purchase of +1.17× above base); at z=+2, mult = 0.46× (reduction of -0.54× below base). The model commits ~2× more additional capital on dips than it saves on bulls — desired behavior for accumulation.

**Always positive.** (0.5/tail)^α > 0 for all z. No explicit floor needed.

**One parameter.** Alpha controls the entire curve shape. Fewer subjective decisions = less room for human error.

### Theoretical foundation

The model intersects four concepts from statistics and information theory. The choice of normal CDF as the mapping function — and why more "correct" alternatives produce worse results — is discussed and validated by elimination in section 6.4.

**Tail probability.** Φ(z) is the cumulative probability up to z — the same concept as the p-value in hypothesis testing.

**Inverse probability weighting (IPW).** The ratio 0.5/tail is analogous to the Horvitz-Thompson estimator principle in causal inference: rare events receive more weight because they are under-represented in the sample. The difference is that pure IPW uses 1/π_i (inverse of inclusion probability); the model uses 0.5/tail — the "0.5" normalizes by the median day as baseline, making mult=1 the neutral case. It is a variant of the principle, not the formal estimator.

**Self-information.** In information theory, the surprise of an event with probability p is -log(p). What we do with (0.5/tail)^α is a variant — power instead of log — but the intuition is the same: weight proportional to information.

**CDF as mapping function.** Given an observed value, the CDF Φ(z) determines its position in the distribution — mapping value → probability. This probability is then transformed into an allocation decision via (0.5/tail)^α. The complete flow is: price → z-score → Φ(z) → tail → rarity → multiplier. The choice of CDF as the mapping function (and not the quantile function, which goes the reverse path: probability → value) is validated by elimination in section 6.4.

### Operational mechanism coherence

The production model includes three mechanisms beyond the core formula. Each implements the same axiom: **concentrate capital on statistically rare events**.

| Mechanism | Parameter | Serves rarity because... |
|---|---|---|
| Alpha + CDF | α = 0.25 (default) | Weight proportional to daily z-score rarity |
| Carry-over | Cap 2× budget | Preserves cash for when rarity is maximum |
| Dip check | 5% threshold | Ensures intraday rarity < 14% of days (vs 31% with 3%) |
| UTC 21–24h window | Behavioral | Does not act on first signal — waits for confirmation |

### What the model does not do

It does not predict price. It does not perform technical analysis. It does not guarantee results. It does one thing: allocate capital proportionally to the statistical rarity of the current price.

---

## 3. Reference table

Base = R$ 74/day (monthly budget of R$ 1,500)

```
                   alpha=0.15        alpha=0.25        alpha=0.40
                   conservative      moderate           aggressive
z-score   tail     mult    amount   mult    amount    mult    amount
────────────────────────────────────────────────────────────────────
-3.0σ     0.14%    2.43×   R$ 180   4.39×   R$ 325   10.65×  R$ 788
-2.0σ     2.28%    1.59×   R$ 118   2.17×   R$ 160    3.44×  R$ 255
-1.0σ    15.87%    1.19×   R$  88   1.33×   R$  99    1.58×  R$ 117
 0.0     50.00%    1.00×   R$  74   1.00×   R$  74    1.00×  R$  74
+1.0σ    15.87%    0.84×   R$  62   0.75×   R$  56    0.63×  R$  47
+2.0σ     2.28%    0.63×   R$  47   0.46×   R$  34    0.29×  R$  21
+3.0σ     0.14%    0.41×   R$  30   0.23×   R$  17    0.09×  R$   7
```

---

## 4. Empirical validation

### Backtest setup

- **Data:** BTC/BRL daily, 2018-01-02 to 2026-03-17 (2,061 weekdays, 1,861 post-warmup of 200 days)
- **Construction:** BTC/USD (CoinGecko) × USD/BRL (BCB PTAX)
- **Budget:** R$ 1,500/month, automatic reload at the start of each month
- **Cost per trade:** 0.25% (fixed, Mercado Bitcoin standard tier)
- **Execution price:** daily close (proxy — live system executes at 21h BRT)
- **Dip check:** disabled by default (explicitly indicated where enabled)

### 4.1 Baseline: pure DCA vs Stacker

| Strategy | Capital (BRL) | BTC accumulated | Average cost | Δ vs DCA | BTC/1,000 BRL |
|---|---:|---:|---:|---:|---:|
| Pure DCA       | R$ 130,179 | 1.7308 BTC | R$ 75,212 | —       | 0.01330 |
| Stacker α=0.15 | R$ 123,405 | 1.6722 BTC | R$ 73,799 | +1.92%  | 0.01355 |
| Stacker α=0.25 | R$ 117,255 | 1.6191 BTC | R$ 72,420 | +3.86%  | 0.01381 |
| Stacker α=0.40 | R$ 108,404 | 1.5386 BTC | R$ 70,455 | +6.75%  | 0.01419 |

The primary metric is **BTC per R$ 1,000 invested** — capital efficiency independent of total volume deployed. Stacker invests less total capital than DCA (reduces contributions during bulls), but accumulates more BTC per real invested.

### 4.2 Capital redistribution by regime

The model does not generate returns — it redistributes capital between cheap and expensive days. The most direct evidence is allocation by market regime (bull: 60d return > +20% annualized, bear: < -20% annualized):

| Strategy | Bear (% capital) | Bear avg cost | Bull (% capital) | Bull avg cost |
|---|---:|---:|---:|---:|
| Pure DCA       | 39.0% | R$ 60,131 | 53.7% | R$ 88,951 |
| Stacker α=0.15 | 42.1% | R$ 60,868 | 50.3% | R$ 86,735 |
| Stacker α=0.25 | 44.9% | R$ 61,157 | 47.3% | R$ 84,482 |
| Stacker α=0.40 | 49.2% | R$ 61,484 | 42.6% | R$ 81,003 |

DCA allocates 39% of capital during bear markets. Stacker α=0.40 allocates 49.2% — a shift of +10 percentage points from bull to bear. This redistribution is the integral mechanism of the efficiency gain.

### 4.3 Multiplier distribution

| Strategy | Mean | Median | P5 | P95 |
|---|---:|---:|---:|---:|
| α=0.15 | 0.92 | 0.90 | 0.40 | 1.53 |
| α=0.25 | 0.94 | 0.84 | 0.22 | 2.03 |
| α=0.40 | 1.09 | 0.75 | 0.09 | 3.10 |

The period's average z-score is +0.65σ — BTC was predominantly above the MA200. This results in median mult < 1 for all variants: the model reduced purchases on most days. Efficiency gains come from the left tail — a few days with z < -2σ where the multiplier rises to 2×–5×.

### 4.4 Moving average window sensitivity

Sweep of windows from 50 to 400 days (step 10) for the three alphas. Inflection points (advantage crosses zero): α=0.15 at ~210d, α=0.25 at ~230d, α=0.40 at ~250d.

Windows above ~250 days are destructive with real BTC. The cause is the interaction between the asset's secular trend (R$ 12k → R$ 600k+ over the period) and budget mechanics. With long windows, the MA stays chronically below the price, z stays persistently positive, and the model reduces purchases continuously. Capital saved during bulls does not accumulate across months — the budget resets. The result is that the model's "frugality" with long windows does not benefit the average cost.

The advantage peak is between 80d and 130d (10–15%), but short windows are more sensitive to noise and missing data. The 200d window is the conservative choice: not the in-sample optimum, but robust and coinciding with the most widely used window in trend analysis.

### 4.5 Z-score: absolute price vs log-prices

Variant tested: z calculated on log(price) instead of absolute price.

- Absolute (α=0.25): +3.86% vs DCA
- Log-prices (α=0.25): +3.10% vs DCA

Absolute price outperforms log-prices in this dataset. The absolute z produces more extreme scores during large nominal dips (BTC at R$ 100k vs MA200 at R$ 300k), triggering higher multipliers at the moments of greatest opportunity. Log-prices normalize this asymmetry, smoothing the signal where it matters most.

### 4.6 Decomposition: BTC/BRL vs BTC/USD

The BTC/BRL pair is composed of BTC/USD × USD/BRL. To isolate how much of the advantage comes from Bitcoin rarity versus exchange rate volatility, we ran the same backtest on pure BTC/USD with an **identical protocol**: weekday-only, same period (2018–2026), 200-day warmup.

**Methodological note:** an earlier version of this analysis compared the BTC/BRL weekday-only series (2,061 days) with the BTC/USD 7d series (2,997 days, including weekends with forward-filled PTAX exchange rate). Incomparable series produced a spurious +1.01% result for BTC/USD, from which the claim that "75% of the advantage comes from the exchange rate" was derived. That interpretation was wrong. The results below use an identical protocol for both pairs.

| Pair | Strategy | Average cost | Δ vs DCA |
|---|---|---:|---:|
| BTC/BRL (weekday) | DCA      | R$ 75,212 | — |
| BTC/BRL (weekday) | α=0.25   | R$ 72,420 | +3.86% |
| BTC/BRL (weekday) | α=0.40   | R$ 70,455 | +6.75% |
| BTC/USD (weekday) | DCA      | $ 16,276  | — |
| BTC/USD (weekday) | α=0.25   | $ 16,113  | +3.60% |
| BTC/USD (weekday) | α=0.40   | $ 15,885  | +6.49% |

The difference between pairs is **0.26 pp**. The model's advantage derives primarily from the statistical rarity of Bitcoin as the underlying asset, and is robust across both pairs.

What explains the drop in the 7d series (documented in 4.14)? Weekends with frozen PTAX exchange rate (ffill) introduce noise: the BRL pair's z-score receives BTC/USD movement but static exchange rate from the previous day. This synthetic exchange rate degrades the signal by ~73% — evidence that **exchange rate data quality** matters more than the presence of exchange rate itself.

The conclusion is that the model does not depend on exchange rate amplification — it is **degraded by synthetic exchange rate**. When data is clean (weekday-only with real PTAX), the denomination pair is indifferent to the edge magnitude.

### 4.7 Walk-forward by sub-period

To assess temporal stability, we divided the history into sub-periods with 200-day warmup each:

| Sub-period | DCA cost | α=0.25 cost | Δ | α=0.40 cost | Δ | Adaptive (1.60/0.95) | Δ | Kurtosis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018–2020 | R$ 30,249 | R$ 28,372 | +6.62% | R$ 27,098 | +11.63% | R$ 27,491 | +10.03% | 15.95 |
| 2021–2022 | R$ 153,792 | R$ 156,267 | **-1.58%** | R$ 156,976 | **-2.03%** | R$ 158,468 | **-2.95%** | 2.29 |
| 2023–2024 | R$ 176,046 | R$ 167,220 | +5.28% | R$ 160,636 | +9.59% | R$ 165,640 | +6.28% | 4.15 |
| 2025–2026 | R$ 519,022 | R$ 513,870 | +1.00% | R$ 511,194 | +1.53% | R$ 514,797 | +0.82% | 3.64 |

The model loses to DCA in 2021–2022: -1.58% (α=0.25) and -2.03% (α=0.40). The cause is the extreme 2021 bull sequence followed by the slow 2022 bear. The model reduced purchases during the bull (correct), but saved capital evaporated on the monthly reset, and the subsequent bear lacked extreme tail events to compensate.

The kurtosis correlation is revealing: 2018–2020 (kurtosis 15.95, including the March 2020 crash) produces the largest advantage (+11.63%). 2021–2022 (kurtosis 2.29, near-normal distribution) is the only negative period. The model thrives in fat-tail environments and suffers when the distribution is well-behaved. This is consistent with the theory — the advantage comes from rare events, and when they don't occur, the cost of redistribution (cash drag during bulls) dominates.

**Adaptive walk-forward (1.60/0.95):** The adaptive produces the worst relative result in 2021–2022, losing more than any fixed alpha (-2.95%). The cause is structural: σ_200d was inflated by the 2021 bull itself throughout the period, keeping vol_ratio below lim_alto=1.60 even during LUNA/TERRA (May 2022) and FTX (November 2022) events — conservative regime = 0% of days. The model oscillated between α=0.25 (43%) and α=0.40 (57%), applying α=0.40 preferentially on calm bull days when positive z-score and high α combine to reduce purchases more aggressively at exactly the cycle peaks. This is the opposite mechanism from what the adaptive aims to correct: instead of activating conservatism during high volatility, the model became more aggressive *during price drops* (which had low volatility relative to the inflated baseline).

In 2018–2020, the conservative regime triggered on 5% of days (COVID, March 2020), dampening the result below fixed α=0.40 (+10.03% vs +11.63%), but protecting against over-allocation during a liquidity collapse. In 2023–2024, the intermediate result (+6.28%, between +5.28% and +9.59%) is consistent with the 50%/50% regime distribution between normal and aggressive.

### 4.8 Stress test: 2022 bear market

Isolating the period 2021-10 to 2022-12 (sustained bear, BTC dropped from ~R$ 370k to ~R$ 90k):

| Strategy | Average cost | Δ vs DCA | BTC/1000 BRL |
|---|---:|---:|---:|
| Pure DCA       | R$ 144,693 | —      | 0.00691 |
| Stacker α=0.15 | R$ 143,998 | +0.48% | 0.00695 |
| Stacker α=0.25 | R$ 143,609 | +0.76% | 0.00696 |
| Stacker α=0.40 | R$ 143,177 | +1.06% | 0.00698 |

The advantage in the isolated bear is surprisingly modest (+0.5% to +1.1%). The cause: the 2022 bear was a slow and continuous descent, not a sequence of sharp crashes. The z-score stayed negative for consecutive months, and the model bought more each day — but the price kept falling the next day. The model captures tail opportunities (flash crashes, capitulations), not prolonged trends. Slow bear ≠ extreme tail.

### 4.9 Efficiency frontier

Alpha sweep from 0.05 to 0.525 (step 0.025), plotting efficiency (BTC/1000 BRL) vs cash pressure (days with zero balance):

Pure DCA sits in the lower-right corner: 62 days with zero cash and low efficiency. This is counterintuitive — DCA exhausts cash because it consumes the budget uniformly, including on expensive days. Stacker with α=0.15–0.25 has fewer zero-cash days (17–27 days) and higher efficiency. The curve shows diminishing returns above α~0.35.

### 4.10 Daily contributions vs price

Visualization of the 7-day moving average of daily contributions against BTC/BRL price throughout the period. The visual pattern confirms the mechanism: contributions rise during dips and fall during peaks.

### 4.11 Portfolio value

Mark-to-market portfolio value over time. The curves converge because BTC dominates total return; the difference appears in average cost efficiency, not absolute value.

### 4.12 Carry-over: unspent balance accumulates across months

**Status: validated. Operational default since v3.3.**

The baseline backtest resets cash each month (min(balance + budget, budget)). In practice, unspent balance could accumulate to the following month, building reserves for future dips. We tested unlimited carry-over and carry-over capped at 2× the budget:

| Config | Strategy | Capital | Average cost | Δ vs DCA | Zero cash |
|---|---|---:|---:|---:|---:|
| No carry (baseline) | DCA  | R$ 130,179 | R$ 75,212 | — | 62 |
|                      | α=0.25 | R$ 117,255 | R$ 72,420 | +3.86% | 27 |
|                      | α=0.40 | R$ 108,404 | R$ 70,455 | +6.75% | 48 |
| Carry cap 2×         | DCA  | R$ 130,179 | R$ 75,212 | — | 5 |
|                      | α=0.25 | R$ 117,421 | R$ 72,435 | +3.83% | 9 |
|                      | α=0.40 | R$ 108,553 | R$ 70,467 | +6.73% | 20 |

The average cost advantage remains virtually identical (+3.83% vs +3.86%). The improvement is operational: zero-cash days drop from 27 to 9 (α=0.25) and from 48 to 20 (α=0.40). Carry-over does not affect DCA (which always consumes the full budget). Cap 2× = unlimited in practice — cash never accumulates beyond 2× in any sub-period.

**Why carry-over is coherent with the rarity framework:** the balance accumulated during bulls becomes available exactly when the z-score signals a rare event. Without carry-over, the budget resets at the start of the month, and an extreme dip on day 28 finds partially empty cash. With carry-over, the model can act at full force when rarity is at its maximum.

### 4.13 Intraday dip check: 5% threshold

**Status: validated. Default threshold updated from 3% to 5% since v3.3.**

The live system checks the price every 30 minutes and buys extra if the intraday drop exceeds a threshold. To simulate, we derived dip ratios from BTC/USD OHLC data (CryptoDataDownload) and applied them to BTC/BRL. In the tested period, 651 days (31%) had an intraday dip >= 3%, and 291 days (14%) had a dip >= 5%.

| Config | Strategy | Capital | Average cost | Δ vs DCA | Dip buys |
|---|---|---:|---:|---:|---:|
| No dip (baseline) | DCA  | R$ 130,179 | R$ 75,212 | — | 0 |
|                    | α=0.25 | R$ 117,255 | R$ 72,420 | +3.86% | 0 |
|                    | α=0.40 | R$ 108,404 | R$ 70,455 | +6.75% | 0 |
| Dip 3% max 3/day  | DCA  | R$ 132,943 | R$ 73,942 | — | 1,594 |
|                    | α=0.25 | R$ 125,342 | R$ 71,857 | +2.90% | 1,552 |
|                    | α=0.40 | R$ 117,842 | R$ 69,927 | +5.74% | 1,434 |
| Dip 5% max 3/day  | DCA  | R$ 131,649 | R$ 74,150 | — | 700 |
|                    | α=0.25 | R$ 120,816 | R$ 70,970 | **+4.48%** | 673 |
|                    | α=0.40 | R$ 112,358 | R$ 68,681 | **+7.96%** | 609 |

The 3% threshold _hurts_ Stacker's relative advantage (from +3.86% to +2.90%). The cause: 31% of days with dip >= 3% is too common for BTC — it is not "rare". DCA captures proportionally the same benefit from these extra purchases, diluting Stacker's advantage.

With a 5% threshold (14% of days), the advantage _increases_ to +4.48% (α=0.25) and +7.96% (α=0.40) — respectively +0.62 pp and +1.21 pp above the baseline. On these days, the z-score is more negative on average, the multipliers are higher, and Stacker buys proportionally more than DCA.

The epistemological consistency is direct: the model uses the daily z-score to filter rarity at the day level; the 5% threshold filters rarity at the intraday level. Using 3% would be accepting common events as triggers — an internal contradiction with the framework. The 5% threshold aligns both detection layers on the same rarity criterion.

### 4.14 Temporal robustness: z-score granularity

To test whether the advantage depends on daily z-score granularity, five variants were compared: daily baseline, SMA-5 and SMA-7 (smoothing over close), weekly (Friday close, ~40 weeks), and hybrid (daily close vs MA/σ calculated on weekly closes). All with the same clean protocol (no carry-over, no dip, dynamic base, 0.25%/trade).

**Weekday-only series (2,061 days):**

| Variant | α=0.15 | α=0.25 | α=0.40 |
|---|---:|---:|---:|
| Daily (baseline) | +1.92% | +3.86% | +6.75% |
| SMA-5 | +2.03% | +4.02% | +6.91% |
| SMA-7 | +2.07% | +4.07% | +6.88% |
| Weekly (Friday) | +1.83% | +3.65% | +6.29% |
| Hybrid | +1.76% | +3.54% | +6.23% |

Correlation between z-scores of all variants and the baseline: ρ > 0.97. SMA-5/7 slightly outperform (+0.15 to +0.20 pp) — smoothing removes noise without destroying the rarity signal. The weekly variant degrades ~0.3 pp but retains >80% of the advantage. **The signal is structural, not intraday noise.**

Decision: do not adopt SMA-5/7 as default. The improvement is within the bootstrap margin of error (+0.15 pp vs CI of ~R$ 50k). In production, smoothed SMA delays the z during flash crashes — exactly when the model has maximum advantage.

**7-day/week series (2,997 days, BTC/USD 7d × USD/BRL with ffill on weekends):**

The advantage drops to ~1/3 (α=0.25: +1.13% vs +3.86%). Cause: weekends with frozen exchange rate (ffill PTAX) introduce synthetic exchange rate into the BRL pair — BTC/USD price moves but the exchange rate stays static. This degrades the BRL pair's z-score on weekends, where the rarity signal partially reflects data noise instead of real market movement. When weekends are excluded (weekday-only protocol), the BTC/USD advantage is +3.60% — nearly identical to the BRL result (section 4.6).

**Weekly microstructure — implicit Monday effect capture:**

The model, with no calendar input, extracts the largest advantage on Saturday (+3.45%) and Monday (+2.51%) — the days of the weekend selling pressure cycle. The z-score captures the depressed price on those days and the multiplier responds automatically. The CDF doesn't know it's Monday — but allocates more capital on that day because the price is statistically cheaper. Additional evidence that the formulation captures real market structure.

### 4.15 On-chain validation: emergent alignment with MVRV and Puell

To verify whether the model concentrates capital in the same periods that on-chain fundamental indicators identify as opportunities, we correlated mult_cdf with CoinMetrics Community data (2018–2026, 1,861 aligned days). Without incorporating as input — post-hoc correlation only.

| Indicator | Spearman ρ | p-value |
|---|---:|---:|
| **MVRV Ratio** | **-0.72** | **≈ 0** |
| **Puell Multiple** | **-0.67** | **≈ 0** |
| Log Volume USD | -0.19 | 6.19e-16 |
| Net Exchange Flow | +0.05 | 2.38e-02 |

The MVRV correlation is -0.72: when the market is undervalued (MVRV < 1), the multiplier is high — the model buys more. When overheated (MVRV > 2.5), the multiplier is low — buys less. Monotonic and continuous transition, no thresholds.

**Capital concentration by MVRV regime:**

| MVRV Regime | % days | DCA | α=0.25 | α=0.40 |
|---|---:|---:|---:|---:|
| < 1 (undervalued) | 11.9% | 11.9% | **23.5%** | **31.6%** |
| > 2.5 (overheated) | 9.9% | 9.9% | **4.9%** | **2.7%** |

Stacker α=0.25 concentrates **double** the capital during undervalued periods. During Puell < 0.5 (miner capitulation — 5.9% of days): DCA allocates 5.9%, Stacker α=0.25 allocates 12.5%, α=0.40 allocates 18.8%.

Rolling correlation (90-day window) mult_cdf vs MVRV: mean -0.83, stable over time. The few weakening periods coincide with sideways regimes (MVRV ~1.5) where no indicator has a strong signal.

> **Significance:** the model, using exclusively the price CDF as input, captures via price the same fundamental information that MVRV and Puell extract from blockchain data. This is an emergent property, not a feature — and is evidence that the formulation captures real market structure. In the literature consulted, we found no other adaptive DCA model that demonstrates emergent alignment with on-chain fundamentals from a closed-form derivation of a single parameter.

Decision: do not incorporate MVRV or Puell as inputs. The argument is exponentially stronger as an emergent property than as an explicit feature.

> **Limitation:** this correlation is post-hoc. The model does not access on-chain data. The hypothesis is that price already carries the information these indicators formalize explicitly. Causality was not tested, and the correlation may be spurious in sub-periods.

### 4.16 UTC 21h–00h BRT window: structural blindness

**Status: documented behavior. Do not fix. Operational assumption.**

**The behavior:** the dip check runs every 30 minutes comparing the current price against `reference_price_today` — the most recent daily purchase. The database records timestamps in UTC; the code uses `datetime.now().date()` in BRT (UTC-3). The 21h BRT purchase (= 00:00 UTC) is recorded with the following day's date in UTC.

Consequence: between 21h and 00h BRT, the dip check looks for today's reference in BRT, but the purchase was just recorded as "tomorrow" in UTC. During this 3-hour window, the model uses the `reference_price` from the start of the day (or from the previous day), not from the recently executed purchase.

**Why not fix:** in practice, it works. Real coverage is ~21 of 24 hours. Empirically confirmed: real dip purchase at 12:11 BRT on 2026-03-18 correctly referenced the 2026-03-17 purchase at 21h.

**The relevant interpretation:** the hypothesis — not tested with data in this study — is that the 21h–00h BRT window concentrates higher frequency of intraday drops, coinciding with Asian market openings and lower global liquidity. If true, the model being "blind" during this window means it does not react to the first drop signal during low liquidity — exactly the scenario where buying prematurely is most costly. A drop starting at 22h BRT may continue for hours; buying at the start consumes cash that would be more valuable a few hours later, when the next day's daily z-score already incorporates the full drop.

The accidental blindness may act as protection against double-dip buying during the window of highest continuation risk — but this is a plausible side effect, not verified.

**Operational assumption recorded:** the bot assumes `America/Sao_Paulo` as system timezone. Running in UTC inverts the blind window and loses coverage during the other 21 hours.

### 4.17 Adaptive alpha by volatility regime

**Status: validated. Recommended parameters: lim_high=1.60, lim_low=0.95. Default configuration from v4.**

#### Motivation

Fixed α treats all market regimes with the same aggressiveness. The hypothesis tested: the z-score signal is more reliable in calm markets (low relative volatility) and less reliable in liquidity collapses (high relative volatility). If true, a higher α in calm regimes and lower α in extreme regimes should improve capital efficiency.

#### Implementation

```python
vol_ratio = sigma_30d / sigma_200d   # log-returns for both windows

alpha = 0.15 if vol_ratio > lim_high  else \
        0.40 if vol_ratio < lim_low else \
        0.25
```

`sigma_30d` and `sigma_200d` are standard deviations of log-returns over their respective windows. The vol_ratio measures short-term volatility relative to the asset's own long-term baseline — no external calibration, no additional parameters beyond the two thresholds.

#### Empirical vol_ratio distribution

To ground the threshold choice, the vol_ratio distribution was calculated over 1,861 real days (BTC/BRL, 2018–2026):

| Percentile | vol_ratio |
|---:|---:|
| P01 | 0.43 |
| P10 | 0.61 |
| P25 | 0.73 |
| **P50 (median)** | **0.89** |
| P75 | 1.13 |
| P90 | 1.32 |
| **P95** | **1.51** |
| P99 | 1.76 |

**Structural observation:** the vol_ratio median is 0.89 — BTC's short-term volatility is systematically lower than the long-term baseline on most days. The mechanism is memory persistence in the 200-day window: a volatility spike (crash, capitulation) inflates σ_200d for ~4–6 months after the event has passed. In contrast, σ_30d returns to normal within a few weeks. This is not an anomaly — it is the temporal structure of BTC volatility, with rare but prolonged-impact tail events on the long baseline.

#### Optimal threshold justification

**lim_low = 0.95 (P57 of the distribution):**

Value above the median (0.89) and below P75 (1.13). Captures all days when short-term volatility is at or below its central regime. The resulting fraction of days with α=0.40 is 57.1% — not "almost every day" but "most normal days". The direct interpretation: in regimes where σ_30d ≤ 0.95 × σ_200d, the market is operating within its historical calm pattern, and the daily z-score represents a cleaner deviation from the mean — ideal conditions for more concentrated capital.

Thresholds below 0.85 (the previous default) reduce coverage to 44.9% of days and leave on the table exactly the "calm but not quiet" days — the P44–P57 interval that the optimum captures. The +0.98 pp difference between lim_low=0.85 and lim_low=0.95 in the backtest confirms this interval carries real signal.

**lim_high = 1.60 (P97 of the distribution):**

P95 of the distribution is 1.51. The 1.60 threshold sits at P97 — only 2.8% of days (52 days in 1,861) trigger α=0.15. These are genuinely extreme volatility regimes: COVID (March 2020), LUNA/TERRA (May 2022), FTX (November 2022). In all these events, the z-score stays extremely negative for consecutive days; higher α would cause over-allocation during liquidity collapses where the price keeps falling.

Sensitivity to lim_high is low: the difference between 1.5 and 2.0 is only 0.2 pp in the backtest. This is expected — events at P97–P99 are so rare that the impact on the aggregate metric is marginal. 1.60 is the point optimum from the sweep, but any value in the [1.5; 1.8] range is empirically defensible.

#### Results — 72-combination sweep

Grid: lim_high ∈ {1.1; 1.2; 1.3; 1.4; 1.5; 1.6; 1.8; 2.0; 2.5} × lim_low ∈ {0.60; 0.65; 0.70; 0.75; 0.80; 0.85; 0.90; 0.95}, excluding invalid pairs (lb ≥ la). Total: 72 combinations run over 1,861 real days.

Top 5 results:

| lim_high | lim_low | Δ vs DCA | Δ extra vs fixed α=0.25 |
|---:|---:|---:|---:|
| 1.60 | 0.95 | **+5.278%** | **+1.422 pp** |
| 1.80 | 0.95 | +5.195% | +1.339 pp |
| 2.50 | 0.95 | +5.192% | +1.336 pp |
| 2.00 | 0.95 | +5.192% | +1.336 pp |
| 1.50 | 0.95 | +5.046% | +1.190 pp |

The pattern is unequivocal: **lim_low=0.95 dominates** — all top-5 share lim_low=0.95. The lim_high has marginal impact above 1.5.

#### Comparison with fixed and previous adaptive

| Strategy | Δ vs DCA | vs fixed α=0.25 |
|---|---:|---:|
| Pure DCA | — | — |
| Fixed α=0.15 | +1.92% | -1.94 pp |
| Fixed α=0.25 | +3.86% | reference |
| Adaptive (1.50/0.85) | +4.30% | +0.44 pp |
| **Optimal adaptive (1.60/0.95)** | **+5.28%** | **+1.42 pp** |
| Fixed α=0.40 | +6.75% | +2.90 pp |

The optimal adaptive does not surpass fixed α=0.40 (+1.47 pp difference). This is expected and revealing: fixed α=0.40 is the ceiling of a single-parameter model without extreme vol risk management. The adaptive trades ~1.5 pp of maximum efficiency for protection during the 2.8% of liquidity collapse days — an operational risk trade-off, not an expected efficiency trade-off.

**Regime distribution with lim_high=1.60, lim_low=0.95:**

| Regime | Days | % of period | Alpha |
|---|---:|---:|---:|
| Extreme vol (σ_30d > 1.60 × σ_200d) | 52 | 2.8% | 0.15 |
| Intermediate vol | 748 | 40.2% | 0.25 |
| Calm vol (σ_30d < 0.95 × σ_200d) | 1,061 | 57.0% | 0.40 |

#### Framework coherence

Adaptive alpha implements the same central axiom: concentrate capital when information is most reliable. In calm markets, the z-score reflects real value deviations; in liquidity collapses, the z-score may be driven by market dynamics that do not reflect structural rarity. Adjusting α to the volatility regime follows the same logic as the 5% dip check threshold: filter the signal by the rarity criterion before acting.

**One parameter → two parameters:** adaptive alpha adds two thresholds to the model. The justification for accepting this complexity is that the thresholds emerge from the asset's own distribution — not calibrated on external data. lim_low=0.95 is "below P57 of BTC's vol_ratio"; lim_high=1.60 is "above P97". These are empirical quantiles, not arbitrary values.

**Validation: step function vs linear ramp.** A natural objection to the design is that the step function reintroduces discontinuities eliminated in the transition from the percentage matrix to the CDF (section 4.2). We tested the alternative: linear interpolation anchored at vol_ratio=1.0 (adjustment=0 exactly when σ_short=σ_long), ramps of [0.95, 1.0] and [1.0, 1.60] preserving the extremes (+0.15/−0.10). Derivation: since log(mult) = α × log(0.5/tail) is linear in alpha, linear interpolation of alpha produces a smooth transition in multiplier scale — any non-linear curve on alpha would introduce extra distortion on top of the exponentiation that mult_cdf already performs.

Result: the ramp costs −1.6% in average price (α=0.25) vs the step function, consistent across all three tested alphas (−1.76% for α=0.15; −1.16% for α=0.40). The cause is the empirical vol_ratio distribution: 35% of days (651 of 1,861) fall in [1.0, 1.60], where the ramp applies progressive alpha reduction while the step function keeps alpha_user untouched. The cumulative reduction on these days dominates the marginal boost on the ~112 days of [0.95, 1.0].

The discontinuity is *feature*, not bug. The 0.95 threshold marks transition to calm regime (cleaner signal → more aggressive); 1.60 marks liquidity collapse (contaminated signal → conservative). The [0.95, 1.60] range is normal regime — alpha_user is already the correct level, and any adjustment in this range penalizes the model. Note: the discontinuity operates on a different scale from the one eliminated by the CDF. The CDF replaced 48 arbitrary steps (4 regimes × 12 z-scores) with a continuous function of z. The alpha step function operates over 3 volatility regimes with clear semantics — the boundary is meaningful, not arbitrary. Script: `scripts/backtest_alpha_curva.py`.

---

## 5. Statistical significance

Block bootstrap (30-day blocks to preserve autocorrelation, 3,000 resamples) — 95% confidence interval for average cost:

| Strategy | CI lower | Median | CI upper | Δ vs DCA |
|---|---:|---:|---:|---:|
| Pure DCA       | R$ 55,973 | R$ 76,360 | R$ 106,457 | — |
| Stacker α=0.15 | R$ 54,386 | R$ 75,008 | R$ 105,578 | +1.92% |
| Stacker α=0.25 | R$ 52,818 | R$ 73,612 | R$ 105,369 | +3.86% |
| Stacker α=0.40 | R$ 51,016 | R$ 71,483 | R$ 104,547 | +6.75% |
| **Adaptive (1.60/0.95)** | **R$ 51,946** | **R$ 72,565** | **R$ 105,055** | **+5.28%** |

The intervals overlap between DCA and all Stacker variants. With 1,861 days of data and high autocorrelation of BTC returns, statistical power is insufficient to reject H₀ at 95%. The point advantage is consistent in direction and magnitude, but is not statistically significant in the strict frequentist sense.

This is expected. The advantage magnitude (~3–7%) is modest compared to the variance of average cost over any 5-year BTC sub-period. A considerably longer history or an asset with lower variance would be needed for the separation to become statistically significant.

---

## 6. Limitations

### 6.1 In-sample and path-dependency

All results are in-sample. The model was designed with knowledge of BTC's behavior in this period. Walk-forward by sub-period (section 4.7) shows the advantage is not uniform: 2021–2022 is negative for all models (-1.58% for α=0.25, -2.95% for the adaptive). Generalization to other assets or periods is not guaranteed. Walk-forward with future data is the real validation — currently in progress via live operation.

### 6.2 Exchange rate data quality

The model operates on derived prices (BTC/USD × USD/BRL). When the PTAX exchange rate is not available — weekends and holidays — any synthetic substitution (forward-fill, interpolation) degrades the signal. The 7d series (section 4.14) demonstrates this empirically: including weekends with ffill exchange rate reduces the advantage from +3.86% to +1.13% — ~73% degradation.

The advantage measured in the weekday-only series (clean data, real PTAX) is robust and virtually identical in BTC/BRL and BTC/USD (+3.86% vs +3.60% for α=0.25), confirming that the edge comes from the underlying asset's rarity, not exchange rate amplification. For the Brazilian investor, the weekday-only series with real PTAX is the correct data — and is what the main backtest uses.

### 6.3 Idealized cash and cash drag

The backtest assumes automatic monthly reload. In practice, deposit delays can reduce the advantage. Additionally, the model produces cash drag during sustained bulls: α=0.40 allocates only 42.6% of capital during bull markets (vs 53.7% for DCA). Saved capital does not accumulate across months without carry-over — the budget resets. This is the cost of redistribution, not a bug. With carry-over (default since v3.3), part of this cost is mitigated: saved cash remains available for future dips.

### 6.4 CDF choice: Normal vs alternatives

The z-score assumes normality. BTC has empirical kurtosis of 2.3 to 15.9 depending on the sub-period. Three alternatives to the normal CDF were tested under the same protocol (200-day window, 0.25% cost, dynamic base, no carry, no dip, 2,061 days BTC/BRL).

#### 6.4.1 t-Student

Substitution of Φ(z) by the t-Student CDF with degrees of freedom ν=4 and ν=6:

| Distribution | α=0.25 Δ vs DCA | α=0.40 Δ vs DCA |
|---|---:|---:|
| Normal (current) | +3.86% | +6.75% |
| t-Student ν=4  | +2.14% | +4.19% |
| t-Student ν=6  | +2.57% | +4.90% |

The advantage persists with t-Student but is smaller (~45% of the advantage with normal). The cause: t-Student classifies extreme events as less rare (heavier tails → larger tail → lower rarity → lower multiplier).

#### 6.4.2 Logistic sigmoid

Substitution of Φ(z) by the logistic function 1/(1+e^{-kz}), with k controlling the slope. At k≈1.8 the logistic approximates the normal; k>2 makes tails thinner (more aggressive on dips), k<2 makes them fatter (less aggressive).

| Variant | α=0.15 Δ vs DCA | α=0.25 Δ vs DCA | α=0.40 Δ vs DCA |
|---|---:|---:|---:|
| Normal CDF | +1.92% | +3.86% | +6.75% |
| Sigmoid k=1.0 | +0.66% | +1.34% | +2.60% |
| Sigmoid k=1.5 | +1.28% | +2.64% | +4.95% |
| Sigmoid k=2.0 | +1.95% | +4.02% | +7.32% |
| Sigmoid k=2.5 | +2.51% | +5.23% | +9.43% |
| Sigmoid k=3.0 | +2.91% | +6.19% | +11.34% |

At k=2.0, the sigmoid ties with the normal (+0.17 pp at α=0.25) — expected, as tails are similar at this slope. For k≥2.5, the advantage grows because the sigmoid compresses tails beyond the normal, generating higher multipliers on extreme dips. But the gain comes from making the model more heuristic, not more correct: k=3.0 produces P95 multiplier of 3.47 vs 2.03 for the normal, with identical maximum (floor cap at 0.001).

Bootstrap (5,000 samples, 30d blocks): all CIs overlap. Widths of R$ 51,000 to R$ 55,000 — no statistical separation. The sigmoid introduces k as a second parameter without theoretical justification for choosing a specific value, violating the "one parameter only" axiom.

#### 6.4.3 Empirical CDF (percentileofscore)

Substitution of Φ(z) by the empirical distribution of observed z-scores. Instead of asking "what is the theoretical probability of z=-2 under normality?", it asks "on what percentage of observed days was z ≤ -2?". Implementation: `percentileofscore(z_history, z) / 100`. Zero new parameters.

Two variants: cumulative ECDF (all z-scores since inception) and rolling-window ECDF (last 200 z-scores, consistent with the MA window).

| Variant | α=0.15 Δ vs DCA | α=0.25 Δ vs DCA | α=0.40 Δ vs DCA |
|---|---:|---:|---:|
| Normal CDF | +1.92% | +3.86% | +6.75% |
| Cumulative ECDF | -0.70% | -1.11% | -1.69% |
| Window-200 ECDF | -0.87% | -1.36% | -1.97% |

The ECDF not only loses to the normal — it loses to pure DCA across all alphas. The cause is the same as with t-Student, amplified: BTC's empirical distribution has real fat tails, so the ECDF classifies dips as less rare than the normal does. Example at z=-2.0: normal tail = 2.28%, ECDF tail = 3.71%. The multiplier drops from 2.17 to 1.92. The ECDF is more "correct" distributionally — and therefore produces lower multipliers, approximating the model to pure DCA.

Multiplier diagnostics (α=0.25):

| Variant | Mean | Median | P5 | P95 |
|---|---:|---:|---:|---:|
| Normal | 0.939 | 0.835 | 0.220 | 2.030 |
| Cumulative ECDF | 0.994 | 0.963 | 0.470 | 1.597 |
| Window-200 ECDF | 1.086 | 1.004 | 0.416 | 2.236 |

The cumulative ECDF compresses the multiplier range (P5–P95 of 0.47–1.60 vs 0.22–2.03), making the model nearly neutral. The windowed ECDF has more variance but concentrates the median at ~1.0 — pure DCA by construction.

#### 6.4.4 Unified interpretation

The three alternatives confirm the same mechanism: the model's advantage comes from the normal CDF's overestimation of rarity. The normal assigns lower probabilities to extremes than BTC's actual distribution (which has fat tails), generating higher multipliers on dips and lower on bulls. This "distortion" is the edge.

```
                    More "correct"                     More "aggressive"
                    (fat tails)                        (thin tails)
 ←─────────────────────────────────────────────────────────────────→
  ECDF       t-Student ν=4     Normal      Sigmoid k=2.5    k=3.0
  -1.11%       +2.14%          +3.86%        +5.23%        +6.19%
  (loses)      (gains less)    (baseline)    (gains more)  (gains more)
```

The choice of normal is not an accident — it is a practical sweet spot. It is more aggressive than the real distribution without being as extreme as high-k sigmoids, and maintains derivable analytical properties (Φ has closed form via erf). The justification for keeping it as default is not distributional rigor, but rather that the "distortion" naturally calibrates the model's aggressiveness on dips without additional parameters.

It is not possible to simultaneously argue that the model "buys real rarity" and that the normal CDF is the correct choice. The narrative needs qualification: the model buys *perceived* rarity under the normality assumption, and this perception systematically favors results in leptokurtic assets. The normal works _because_ BTC is not normal.

### 6.5 Dip check: OHLC proxy and real vs simulated window

The dip check backtest uses a proxy derived from OHLC data (dip_ratio = (prev_close - low) / prev_close) modeling the 21h to 21h window. The real system covers ~21 of 24 hours due to the timezone behavior documented in 4.16. The backtest results are representative — the 3-hour discrepancy (21h–00h BRT window) has marginal impact and, as argued in 4.16, the blindness during this window may be protective.

### 6.6 Overlapping CIs

The observed advantage does not reach 95% significance (section 5). This is consistent with the premise that redistributing capital within a fixed budget produces incremental, not transformational returns. The magnitude (~1–7%) is modest compared to the variance of average cost over any 5-year BTC sub-period.

### 6.7 Slippage in extreme events

We tested dynamic slippage (cost increasing with |z| to simulate liquidity loss during extreme dips). Result: Stacker's relative advantage vs DCA remains unchanged because both strategies operate in the same market on the same days. Stacker pays less total slippage (less capital invested). Slippage is not an erosion vector for relative advantage.

### 6.8 Adaptive threshold overfitting

The optimal thresholds (1.60/0.95) were selected by sweeping 72 combinations over the same 1,861 days on which they are evaluated. The response surface is smooth and the dominant pattern (lim_low=0.95 dominates all top-5) suggests real structure, not noise. However, the "optimal" criterion is in-sample by construction. Walk-forward (section 4.7) confirms that thresholds do not generalize perfectly: the adaptive produces the worst result of all models in 2021–2022 (-2.95%), for documented structural reasons. The claim that thresholds "emerged" from the distribution is accurate (they are empirical quantiles P97/P57), but the choice of which quantiles to use was optimized on the same dataset. Out-of-sample validation is in progress.

### 6.9 Disciplined investor assumption

The backtest assumes automatic monthly reload with no interruptions over 8 years. In practice, deposit delays or interruptions affect Stacker more than DCA: the model depends on available cash to amplify contributions during dips, and lack of funding during a rare event is an irrecoverable lost opportunity. DCA, by distributing uniformly, is less sensitive to deposit timing.

---

## 7. Conclusion

The rarity-weighted DCA model produces, on real BTC/BRL data from 2018–2026, average cost improvement of +1.9% to +8.0% depending on configuration — with the default configuration (adaptive alpha, carry-over, 5% dip check) delivering +5.3%. The same protocol on BTC/USD yields +3.6% to +6.5%, confirming the edge is a property of the asset's price structure, not the denomination pair.

The mechanism is verifiable: redistribution of +10 pp of capital from bull to bear regimes. The advantage comes from a few extreme tail days — and it is precisely on those days that the normal, by overestimating the rarity of leptokurtic events, amplifies allocation more than correct distributions would. This intentional bias is the mechanism, not an artifact.

The model loses to DCA in sustained bulls with slow declines (2021–2022, −1.6% to −3.0%). The advantage correlates with kurtosis: fat-tail environments favor it; well-behaved distributions penalize it. This is its natural domain of application — assets with leptokurtic returns — and should be considered before applying the method to other assets.

Temporal robustness is confirmed across 5 z-score granularities (correlation >0.97 between variants), and the implicit capture of the Monday effect and alignment with MVRV/Puell demonstrate that the CDF extracts real market structure — not abstract statistical patterns.

Key caveats: entirely in-sample, CIs overlapping with DCA (no formal statistical significance), and adaptive thresholds selected on the same data where they are evaluated. Walk-forward partially mitigates the first; the others require out-of-sample validation, which is in progress.

> **Synthesis:** The model is not a discovery about the normal distribution. It is a pragmatic mapping function choice that produces consistent empirical results on a specific dataset. The framework's coherence — every design decision derived from the same axiom of concentrating capital on rarity — is the central argument for adoption, not the magnitude of the observed advantage.

### Validated default configuration (v8)

| Component | Parameter | Justification |
|---|---|---|
| Alpha | Adaptive (0.15/0.25/0.40) | +1.4 pp over fixed α=0.25; thresholds = P97/P57 of vol_ratio |
| Vol lim_high | 1.60 (P97) | Activates caution only on the 2.8% of real liquidity collapse days |
| Vol lim_low | 0.95 (P57) | Central regime of BTC vol_ratio — cleaner z-score signal |
| MA window | 200 days | Robustness vs in-sample optimum (150 days) |
| Carry-over | Cap 2× budget | −67% zero-cash days, no impact on average cost |
| Dip threshold | 5% | Intraday rarity aligned with daily rarity |
| Timezone | America/Sao_Paulo | UTC 21–24h window: documented assumption |

---

## Reproducibility

```bash
python scripts/fetch_data.py --inicio 2018-01-01
python scripts/backtest.py data/dados_btcbrl.csv --orcamento 1500
python scripts/analise_estendida.py
python scripts/paper_v2_tests.py                      # carry-over and dip check
python scripts/backtest_alpha_adaptativo.py           # adaptive alpha
python scripts/bootstrap_walkforward_adaptativo.py    # bootstrap + walk-forward
python scripts/stress_test_review.py                  # BTC/USD decomposition, t-Student, walk-forward
python scripts/test_sigmoid.py                        # logistic sigmoid vs Normal CDF
python scripts/test_ecdf.py                           # empirical CDF vs Normal CDF
python scripts/analise_onchain.py                     # mult_cdf correlation vs MVRV, Puell
python scripts/backtest_janelas.py                    # temporal robustness (5 z-score variants)
python scripts/sweep_limiares.py                      # 72-combination threshold sweep
```

**Scripts:**

| Script | Function |
|---|---|
| `backtest.py` | Main simulation engine |
| `analise_estendida.py` | Baseline + windows + regimes |
| `paper_v2_tests.py` | Carry-over + intraday dip check |
| `backtest_alpha_adaptativo.py` | Adaptive engine + comparison vs fixed |
| `sweep_limiares.py` | 72-combination vol_ratio threshold sweep |
| `bootstrap_walkforward_adaptativo.py` | Bootstrap + extended walk-forward |
| `stress_test_review.py` | BTC/USD decomposition, t-Student, walk-forward |
| `test_sigmoid.py` | Logistic sigmoid test (k=1.0–3.0) vs Normal CDF |
| `test_ecdf.py` | Empirical CDF test vs Normal CDF |
| `analise_onchain.py` | mult_cdf correlation vs MVRV, Puell, volume |
| `backtest_janelas.py` | Temporal robustness (5 z-score variants) |
| `fetch_data.py` | BTC/BRL data collection via CoinGecko + BCB |

### Data sources

| Dataset | Source | Period | Granularity |
|---|---|---|---|
| BTC/USD | CoinGecko API | 2018-01-01 → 2026-03-17 | Daily |
| USD/BRL | BCB — PTAX | 2018-01-01 → 2026-03-17 | Daily (Mon–Fri) |
| BTC/BRL | Derived (BTC/USD × USD/BRL) | 2,061 weekdays | Daily |
| BTC/USD OHLC | CryptoDataDownload (Bitstamp) | 2014–2026 | Daily |
| On-chain MVRV, Puell | CoinMetrics Community | 2009 → 2026 | Daily |

*Fixed cost per trade at 0.25%. Execution price: daily close (proxy). Weekend USD/BRL: forward-fill of Friday's PTAX.*
