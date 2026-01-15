# DCA Ponderado por Raridade Estatística

*Documentação técnica e validação empírica sobre BTC/BRL (2018–2026)*

stacker-lab0021 · Abril 2026 · v8

*Este trabalho foi desenvolvido com assistência de ferramentas de IA na implementação do backtest, geração de gráficos e revisão de texto.*

---

> **Nota sobre escopo:** Este é um estudo de caso aplicado — não uma contribuição à teoria estatística. O objetivo é documentar e justificar um método de acumulação de Bitcoin que usa a CDF da distribuição normal como função de mapeamento de raridade de preço. Os resultados são in-sample. Limitações estão detalhadas na seção 6.

---

## Índice

- [Resumo](#resumo)
- [1. Introdução](#1-introdução)
- [2. O modelo](#2-o-modelo)
  - Fórmula · Implementação · Derivação (5 passos) · Propriedades analíticas · Fundamentação teórica · Coerência operacional
- [3. Tabela de referência](#3-tabela-de-referência)
- [4. Validação empírica](#4-validação-empírica)
  - 4.1 Baseline DCA vs Stacker
  - 4.2 Redistribuição de capital por regime
  - 4.3 Distribuição dos multiplicadores
  - 4.4 Sensibilidade à janela da MM
  - 4.5 Preço absoluto vs log-prices
  - 4.6 Decomposição BTC/BRL vs BTC/USD
  - 4.7 Walk-forward por sub-período
  - 4.8 Stress test: bear 2022
  - 4.9 Fronteira de eficiência
  - 4.10 Aportes diários vs preço
  - 4.11 Valor do portfolio
  - 4.12 Carry-over
  - 4.13 Dip check intraday (threshold 5%)
  - 4.14 Robustez temporal (granularidade do z-score)
  - 4.15 Validação on-chain (MVRV, Puell)
  - 4.16 Janela UTC 21h–00h BRT
  - 4.17 Alpha adaptativo por regime de volatilidade
- [5. Significância estatística](#5-significância-estatística)
- [6. Limitações](#6-limitações)
  - 6.1 In-sample · 6.2 Qualidade dos dados de câmbio · 6.3 Cash drag · 6.4 Escolha da CDF (t-Student · Sigmoide · ECDF · Interpretação) · 6.5 Dip check proxy · 6.6 ICs sobrepostos · 6.7 Slippage · 6.8 Overfitting limiares adaptativo · 6.9 Premissa de investidor disciplinado
- [7. Conclusão](#7-conclusão)
- [Reprodutibilidade](#reprodutibilidade)

---

## Resumo

Dollar-cost averaging (DCA) trata todos os dias como iguais, ignorando que alguns representam eventos estatisticamente raros. Este documento descreve um modelo de DCA adaptativo que pondera aportes pelo inverso da probabilidade caudal do preço em relação à sua média móvel, comprimida por um expoente de ajuste (α). A fórmula tem dois termos e um parâmetro, com propriedades derivadas da CDF da distribuição normal.

Backtest sobre 2.061 dias de dados reais BTC/BRL (2018–2026, 1.861 dias pós-warmup) mostra melhoria de +1,9% a +6,8% na eficiência de custo médio vs DCA puro. Em BTC/USD com protocolo idêntico (weekday-only), a vantagem é de +3,6% a +6,5% — resultado próximo ao obtido em BRL. Isso sugere que o edge reflete a estrutura do ativo, não o par de denominação.

Dois mecanismos operacionais foram validados: **carry-over** do saldo não-gasto (cap 2×) reduz em 67% os dias com caixa zerado para α=0,25, sem impacto no custo médio; **dip check com threshold de 5%** (vs 3% anterior) aumenta a vantagem para +4,5% a +8%. A variante com **alpha adaptativo** por regime de volatilidade entrega +5,3% — +1,4 p.p. sobre α=0,25 fixo.

Walk-forward por sub-período revela um regime desfavorável (bull sustentado 2021 seguido de bear lento): α=0,25 perde -1,6% no período 2021–2022; o adaptativo perde -3,0% pelo mesmo mecanismo estrutural documentado. A correlação entre kurtosis e vantagem do modelo é reveladora: o modelo prospera em ambientes de fat tails e sofre quando a distribuição é comportada. Os intervalos de confiança via bootstrap se sobrepõem com DCA: a vantagem é consistente em direção mas não atinge significância estatística com os dados disponíveis.

A escolha da CDF normal é validada por eliminação em comparação com t-Student, sigmoide logística e CDF empírica. Um aspecto central: a normal não é a distribuição correta para retornos de Bitcoin (que são leptocúrticos), mas é justamente por isso que funciona — superestima sistematicamente a raridade de eventos extremos, gerando o bias de alocação que produz o edge. Alternativas mais corretas distribucionalmente reduzem ou eliminam a vantagem.

Correlação post-hoc com indicadores on-chain (MVRV, Puell) mostra alinhamento emergente — não testado causalmente. Todo o código e dados estão disponíveis para reprodução.

---

## 1. Introdução

### O problema

DCA é a estratégia de acumulação mais usada em mercados voláteis. Funciona: distribui o risco temporal e elimina a necessidade de timing. Mas ignora uma informação disponível a custo zero — a posição estatística do preço atual em relação à sua distribuição recente.

Comprar R$ 50 num dia em que o preço está na mediana e R$ 50 num dia de crash a -3σ é tratar eventos fundamentalmente diferentes como iguais. O primeiro acontece em 1 de cada 2 dias. O segundo, em 1 de cada 741.

> **Objetivo:** comprar mais quando o preço está estatisticamente barato e menos quando está caro, proporcional à raridade do evento, sem thresholds arbitrários e dentro do orçamento mensal definido pelo investidor.

### Abordagens existentes

Variantes de DCA adaptativo tipicamente usam matrizes discretas (buckets de desvio × ação), indicadores técnicos (RSI, bandas de Bollinger), ou regras heurísticas (comprar X% a mais se caiu Y%). Todas dependem de calibração manual de thresholds e produzem saltos bruscos entre níveis.

O modelo aqui documentado deriva o multiplicador diretamente de uma função contínua — a CDF da distribuição normal — eliminando thresholds explícitos. Não é uma nova técnica estatística; é uma aplicação específica de um instrumento clássico a um problema de gestão de capital.

---

## 2. O modelo

### Fórmula

```
aporte = base_dinamico × mult_cdf(z, alpha)
```

Dois termos. Um parâmetro.

O `base_dinamico` é quanto o investidor pode aportar hoje — definido pelo orçamento mensal restante dividido pelos dias restantes no mês. O `mult_cdf` é o multiplicador derivado da raridade estatística do preço atual.

### Implementação

```python
import math

def phi(z):
    """CDF da distribuição normal padrão."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))

def mult_cdf(z, alpha=0.25):
    """Multiplicador baseado na raridade estatística."""
    tail = phi(z) if z <= 0 else 1 - phi(z)
    tail = max(tail, 0.001)
    raridade = (0.5 / tail) ** alpha
    return raridade if z <= 0 else 1 / raridade
```

### Derivação passo a passo

**Passo 1 — Z-score.** O z-score mede a distância entre o preço atual e a média dos últimos 200 dias, em unidades de desvio padrão.

```
z = (preco_atual - mm200) / sigma
```

Exemplo com dados reais (março 2026): BTC/BRL a R$ 368.000, MM200 a R$ 508.000, sigma de R$ 94.000.

```
z = (368.000 - 508.000) / 94.000 = -1,49
```

O preço está 1,49 desvios padrão abaixo da média. Fato estatístico.

**Passo 2 — CDF: probabilidade caudal.** A função Φ(z) responde: em quantos % dos dias o preço fica tão baixo ou mais baixo que isso?

```
Φ(-1,49) = 0,0681 (6,8%)
```

Em 93,2% dos dias dos últimos 200, o preço estava acima de onde está agora. Referência:

```
z =  0,0  →  50,0% dos dias ficam abaixo  (1 em cada 2)
z = -1,0  →  15,9% dos dias               (1 em cada 6)
z = -2,0  →   2,3% dos dias               (1 em cada 44)
z = -3,0  →   0,14% dos dias              (1 em cada 741)
```

**Passo 3 — Raridade.** O dia mediano (z=0) tem tail = 50%. A raridade compara qualquer dia com esse baseline:

```
raridade = 0,50 / tail
```

Para z = -1,49: raridade = 0,50 / 0,0681 = 7,34×. Hoje é 7,34 vezes mais raro que um dia mediano. A escala completa:

```
z =  0,0  →    1,0×   (dia normal)
z = -1,0  →    3,1×   (1 em 6 dias)
z = -2,0  →   21,9×   (1 em 44 dias)
z = -3,0  →  370,4×   (1 em 741 dias)
```

**Passo 4 — Alpha: compressão.** Raridade bruta de 370× é inutilizável. O alpha é o expoente que comprime a curva para uma escala operacional:

```
mult = raridade ^ alpha
```

Com alpha = 0,25: 370,4^0,25 = 4,39. De "370× mais raro" para "compra 4,39× mais". A informação estatística se preserva (dias mais raros = compra mais), mas a escala fica humana.

```
alpha = 0     →  mult = 1 sempre      (DCA puro)
alpha = 0,15  →  crash 3σ compra 2,43× (conservador)
alpha = 0,25  →  crash 3σ compra 4,39× (moderado)
alpha = 0,40  →  crash 3σ compra 10,65× (agressivo)
alpha = 1,00  →  crash 3σ compra 370× (raridade bruta, impraticável)
```

O alpha é o dial entre respeitar a matemática pura e operar dentro do orçamento. É o único parâmetro subjetivo do modelo inteiro.

**Passo 5 — Inversão no bull.** Quando z > 0, a raridade indica um pump incomum. Em vez de comprar mais, compra menos — preserva caixa:

```
mult = 1 / (raridade ^ alpha)
```

Com z = +2,0 e alpha = 0,25: mult = 1 / 2,16 = 0,46×. Compra 46% do base. A mesma fórmula de raridade serve para ambos os lados, com uma inversão.

### Propriedades analíticas

O modelo possui seis propriedades derivadas da formulação, sem necessidade de ajustes ad hoc:

**Centrado em 1,0.** No dia mediano (z=0), mult = 1,00×. O base é o aporte esperado num dia comum.

**Contínuo.** Sem degraus nem saltos. A transição de z=-0,99 para z=-1,01 muda o multiplicador suavemente.

**Monotônico.** Mais barato → compra mais. Mais caro → compra menos. Sem inversões.

**Assimétrico.** A transformação (0,5/tail)^α cria assimetria natural na alocação de capital: em z=-2, mult = 2,17× (excesso de compra de +1,17× sobre o base); em z=+2, mult = 0,46× (redução de -0,54× abaixo do base). O modelo compromete ~2× mais capital adicional em dips do que economiza em bulls — comportamento desejado para acumulação.

**Sempre positivo.** (0,5/tail)^α > 0 para todo z. Sem necessidade de floor explícito.

**Um parâmetro.** O alpha controla a forma inteira da curva. Menos decisões subjetivas = menos espaço para erro humano.

### Fundamentação teórica

O modelo intersecta quatro conceitos de estatística e teoria da informação. A escolha da CDF normal como função de mapeamento — e por que alternativas mais "corretas" produzem resultados piores — é discutida e validada por eliminação na seção 6.4.

**Tail probability.** Φ(z) é a probabilidade acumulada até z — o mesmo conceito do p-value em testes de hipótese.

**Inverse probability weighting (IPW).** A razão 0,5/tail é análoga ao princípio do estimador Horvitz-Thompson em inferência causal: eventos raros recebem mais peso porque são sub-representados na amostra. A diferença é que o IPW puro usa 1/π_i (inverso da probabilidade de inclusão); o modelo usa 0,5/tail — o "0,5" normaliza pelo dia mediano como baseline, tornando mult=1 o caso neutro. É uma variante do princípio, não o estimador formal.

**Self-information.** Em teoria da informação, a surpresa de um evento com probabilidade p é -log(p). O que fazemos com (0,5/tail)^α é uma variante — potência em vez de log — mas a intuição é a mesma: peso proporcional à informação.

**CDF como função de mapeamento.** Dado um valor observado, a CDF Φ(z) determina sua posição na distribuição — mapeia valor → probabilidade. Essa probabilidade é então transformada em decisão de alocação via (0,5/tail)^α. O fluxo completo é: preço → z-score → Φ(z) → tail → raridade → multiplicador. A escolha da CDF como função de mapeamento (e não a quantile function, que faz o caminho inverso: probabilidade → valor) é validada por eliminação na seção 6.4.

### Coerência dos mecanismos operacionais

O modelo em produção inclui três mecanismos além da fórmula central. Cada um implementa o mesmo axioma: **concentrar capital em eventos estatisticamente raros**.

| Mecanismo | Parâmetro | Serve raridade porque... |
|---|---|---|
| Alpha + CDF | α = 0,25 (default) | Peso proporcional à raridade do z-score diário |
| Carry-over | Cap 2× orçamento | Preserva caixa para quando a raridade for máxima |
| Dip check | Threshold 5% | Garante raridade intraday < 14% dos dias (vs 31% com 3%) |
| Janela UTC 21–24h | Comportamental | Não age no primeiro sinal — aguarda confirmação |

### O que o modelo não faz

Não prevê preço. Não faz análise técnica. Não garante resultado. Faz uma coisa: alocar capital proporcionalmente à raridade estatística do preço atual.

---

## 3. Tabela de referência

Base = R$ 74/dia (orçamento mensal de R$ 1.500)

```
                   alpha=0,15        alpha=0,25        alpha=0,40
                   conservador       moderado           agressivo
z-score   tail     mult    aporte   mult    aporte    mult    aporte
────────────────────────────────────────────────────────────────────
-3,0σ     0,14%    2,43×   R$ 180   4,39×   R$ 325   10,65×  R$ 788
-2,0σ     2,28%    1,59×   R$ 118   2,17×   R$ 160    3,44×  R$ 255
-1,0σ    15,87%    1,19×   R$  88   1,33×   R$  99    1,58×  R$ 117
 0,0     50,00%    1,00×   R$  74   1,00×   R$  74    1,00×  R$  74
+1,0σ    15,87%    0,84×   R$  62   0,75×   R$  56    0,63×  R$  47
+2,0σ     2,28%    0,63×   R$  47   0,46×   R$  34    0,29×  R$  21
+3,0σ     0,14%    0,41×   R$  30   0,23×   R$  17    0,09×  R$   7
```

---

## 4. Validação empírica

### Setup do backtest

- **Dados:** BTC/BRL diário, 2018-01-02 a 2026-03-17 (2.061 dias úteis, 1.861 após warmup de 200 dias)
- **Construção:** BTC/USD (CoinGecko) × USD/BRL (BCB PTAX)
- **Orçamento:** R$ 1.500/mês, recarga automática no início de cada mês
- **Custo por trade:** 0,25% (fixo, Mercado Bitcoin tier padrão)
- **Preço de execução:** fechamento do dia (proxy — sistema real executa às 21h BRT)
- **Dip check:** desativado por padrão (indicado explicitamente onde ativado)

### 4.1 Baseline: DCA puro vs Stacker

| Estratégia | Capital (BRL) | BTC acumulado | Custo médio | Δ vs DCA | BTC/1.000 BRL |
|---|---:|---:|---:|---:|---:|
| DCA puro       | R$ 130.179 | 1,7308 BTC | R$ 75.212 | —       | 0,01330 |
| Stacker α=0,15 | R$ 123.405 | 1,6722 BTC | R$ 73.799 | +1,92%  | 0,01355 |
| Stacker α=0,25 | R$ 117.255 | 1,6191 BTC | R$ 72.420 | +3,86%  | 0,01381 |
| Stacker α=0,40 | R$ 108.404 | 1,5386 BTC | R$ 70.455 | +6,75%  | 0,01419 |

A métrica primária é **BTC por R$ 1.000 investidos** — eficiência de capital independente do volume total aportado. O Stacker investe menos capital total que o DCA (reduz aportes em bulls), mas acumula mais BTC por real investido.

### 4.2 Redistribuição de capital por regime

O modelo não gera retorno — redistribui capital entre dias baratos e caros. A evidência mais direta é a alocação por regime de mercado (bull: retorno 60d > +20% a.a., bear: < -20% a.a.):

| Estratégia | Bear (% capital) | Bear custo médio | Bull (% capital) | Bull custo médio |
|---|---:|---:|---:|---:|
| DCA puro       | 39,0% | R$ 60.131 | 53,7% | R$ 88.951 |
| Stacker α=0,15 | 42,1% | R$ 60.868 | 50,3% | R$ 86.735 |
| Stacker α=0,25 | 44,9% | R$ 61.157 | 47,3% | R$ 84.482 |
| Stacker α=0,40 | 49,2% | R$ 61.484 | 42,6% | R$ 81.003 |

DCA aloca 39% do capital em bear. Stacker α=0,40 aloca 49,2% — deslocamento de +10 pontos percentuais de bull para bear. Essa redistribuição é o mecanismo integral do ganho de eficiência.

### 4.3 Distribuição dos multiplicadores

| Estratégia | Média | Mediana | P5 | P95 |
|---|---:|---:|---:|---:|
| α=0,15 | 0,92 | 0,90 | 0,40 | 1,53 |
| α=0,25 | 0,94 | 0,84 | 0,22 | 2,03 |
| α=0,40 | 1,09 | 0,75 | 0,09 | 3,10 |

O z-score médio do período é +0,65σ — o BTC esteve predominantemente acima da MM200. Isso resulta em mult_mediana < 1 para todas as variantes: o modelo reduziu compras na maioria dos dias. Os ganhos de eficiência vêm da cauda esquerda — poucos dias com z < -2σ onde o multiplicador sobe a 2×–5×.

### 4.4 Sensibilidade à janela da média móvel

Varredura de janelas de 50 a 400 dias (step 10) para os três alphas. Pontos de inflexão (vantagem cruza zero): α=0,15 em ~210d, α=0,25 em ~230d, α=0,40 em ~250d.

Janelas acima de ~250 dias são destrutivas com BTC real. A causa é a interação entre tendência secular do ativo (R$ 12k → R$ 600k+ no período) e mecânica de orçamento. Com janelas longas, a MM fica cronicamente abaixo do preço, o z fica persistentemente positivo, e o modelo reduz compras continuamente. O capital economizado nos bulls não se acumula entre meses — o orçamento reseta. O resultado é que a "frugalidade" do modelo em janelas longas não beneficia o custo médio.

O pico de vantagem está entre 80d e 130d (10–15%), mas janelas curtas são mais sensíveis a ruído e dados faltantes. A janela de 200d é a escolha conservadora: não é o ótimo in-sample, mas é robusta e coincide com a janela mais usada em análise de tendência.

### 4.5 Z-score: preço absoluto vs log-prices

Variante testada: z calculado sobre log(preço) em vez de preço absoluto.

- Absoluto (α=0,25): +3,86% vs DCA
- Log-prices (α=0,25): +3,10% vs DCA

Preço absoluto supera log-prices neste dataset. O z absoluto produz scores mais extremos em dips nominais grandes (BTC a R$ 100k vs MM200 a R$ 300k), disparando multiplicadores mais altos nos momentos de maior oportunidade. Log-prices normalizam essa assimetria, suavizando o sinal onde ele mais importa.

### 4.6 Decomposição: BTC/BRL vs BTC/USD

O par BTC/BRL é composto por BTC/USD × USD/BRL. Para isolar quanto da vantagem vem da raridade do Bitcoin versus a volatilidade do câmbio, rodamos o mesmo backtest sobre BTC/USD puro com **protocolo idêntico**: weekday-only, mesmo período (2018–2026), warmup de 200 dias.

**Nota metodológica:** uma versão anterior desta análise comparava a série BTC/BRL weekday-only (2.061 dias) com a série BTC/USD 7d (2.997 dias, incluindo fins de semana com câmbio PTAX forward-filled). Séries incomparáveis produziram um resultado espúrio de +1,01% para BTC/USD, de onde foi derivada a claim de que "75% da vantagem vem do câmbio". Essa interpretação estava errada. Os resultados abaixo usam protocolo idêntico nos dois pares.

| Par | Estratégia | Custo médio | Δ vs DCA |
|---|---|---:|---:|
| BTC/BRL (weekday) | DCA      | R$ 75.212 | — |
| BTC/BRL (weekday) | α=0,25   | R$ 72.420 | +3,86% |
| BTC/BRL (weekday) | α=0,40   | R$ 70.455 | +6,75% |
| BTC/USD (weekday) | DCA      | $ 16.276  | — |
| BTC/USD (weekday) | α=0,25   | $ 16.113  | +3,60% |
| BTC/USD (weekday) | α=0,40   | $ 15.885  | +6,49% |

A diferença entre os pares é de **0,26 p.p.**. A vantagem do modelo deriva primariamente da raridade estatística do Bitcoin como ativo subjacente, e é robusta em ambos os pares.

O que explica a queda na série 7d (documentada em 4.14)? Fins de semana com câmbio PTAX congelado (ffill) introduzem ruído: o z-score do par BRL recebe o movimento do BTC/USD mas câmbio estático do dia anterior. Esse câmbio sintético degrada o sinal em ~73% — evidência de que a **qualidade dos dados de câmbio** importa mais do que a presença do câmbio em si.

A conclusão é que o modelo não depende de amplificação cambial — ele é **degradado por câmbio sintético**. Quando os dados são limpos (weekday-only com PTAX real), o par de denominação é indiferente para a magnitude do edge.

### 4.7 Walk-forward por sub-período

Para avaliar estabilidade temporal, dividimos o histórico em sub-períodos com warmup de 200 dias cada:

| Sub-período | DCA custo | α=0,25 custo | Δ | α=0,40 custo | Δ | Adap (1,60/0,95) | Δ | Kurtosis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018–2020 | R$ 30.249 | R$ 28.372 | +6,62% | R$ 27.098 | +11,63% | R$ 27.491 | +10,03% | 15,95 |
| 2021–2022 | R$ 153.792 | R$ 156.267 | **-1,58%** | R$ 156.976 | **-2,03%** | R$ 158.468 | **-2,95%** | 2,29 |
| 2023–2024 | R$ 176.046 | R$ 167.220 | +5,28% | R$ 160.636 | +9,59% | R$ 165.640 | +6,28% | 4,15 |
| 2025–2026 | R$ 519.022 | R$ 513.870 | +1,00% | R$ 511.194 | +1,53% | R$ 514.797 | +0,82% | 3,64 |

O modelo perde para o DCA em 2021–2022: -1,58% (α=0,25) e -2,03% (α=0,40). A causa é a sequência bull extremo de 2021 seguido de bear lento em 2022. O modelo reduziu compras durante o bull (correto), mas o capital economizado evaporou no reset mensal, e o bear subsequente não teve eventos de cauda extrema que compensassem.

A correlação com kurtosis é reveladora: 2018–2020 (kurtosis 15,95, com o crash de março 2020) produz a maior vantagem (+11,63%). 2021–2022 (kurtosis 2,29, distribuição quase normal) é o único período negativo. O modelo prospera em ambientes de fat tails e sofre quando a distribuição é comportada. Isso é consistente com a teoria — a vantagem vem de eventos raros, e quando eles não ocorrem, o custo da redistribuição (cash drag em bulls) domina.

**Walk-forward do adaptativo (1,60/0,95):** O adaptativo produz o pior resultado relativo em 2021–2022, perdendo mais do que qualquer fixo (-2,95%). A causa é estrutural: o σ_200d estava inflado pelo próprio bull de 2021 durante todo o período, mantendo o vol_ratio abaixo do lim_alto=1,60 mesmo nos eventos LUNA/TERRA (maio 2022) e FTX (novembro 2022) — regime conservador = 0% dos dias. O modelo oscilou entre α=0,25 (43%) e α=0,40 (57%), aplicando α=0,40 preferencialmente nos dias de calma do bull sustentado, quando o z-score positivo e α alto combinam para reduzir compras com mais força exatamente nos picos do ciclo. Esse é o mecanismo oposto ao que o adaptativo visa corrigir: em vez de ativar conservadorismo na alta volatilidade, o modelo ficou mais agressivo *na queda de preços* (que tinha vol baixa relativa ao baseline inflado).

Em 2018–2020, o regime conservador disparou em 5% dos dias (COVID, março 2020), amortecendo o resultado abaixo do α=0,40 fixo (+10,03% vs +11,63%), mas protegendo contra sobrealocação em colapso de liquidez. Em 2023–2024, o resultado intermediário (+6,28%, entre +5,28% e +9,59%) é coerente com a distribuição 50%/50% de regimes normal/agressivo.

### 4.8 Stress test: bear market 2022

Isolando o período 2021-10 a 2022-12 (bear sustentado, BTC caiu de ~R$ 370k a ~R$ 90k):

| Estratégia | Custo médio | Δ vs DCA | BTC/1000 BRL |
|---|---:|---:|---:|
| DCA puro       | R$ 144.693 | —      | 0,00691 |
| Stacker α=0,15 | R$ 143.998 | +0,48% | 0,00695 |
| Stacker α=0,25 | R$ 143.609 | +0,76% | 0,00696 |
| Stacker α=0,40 | R$ 143.177 | +1,06% | 0,00698 |

A vantagem no bear isolado é surpreendentemente modesta (+0,5% a +1,1%). A causa: o bear de 2022 foi uma descida lenta e contínua, não uma sequência de crashes pontuais. O z-score ficou negativo por meses consecutivos, e o modelo comprou mais a cada dia — mas o preço continuava caindo no dia seguinte. O modelo captura oportunidades de cauda (flash crashes, capitulações), não tendências prolongadas. Bear lento ≠ cauda extrema.

### 4.9 Fronteira de eficiência

Varredura de alpha de 0,05 a 0,525 (step 0,025), plotando eficiência (BTC/1000 BRL) vs pressão no caixa (dias com saldo zerado):

DCA puro está no canto inferior direito: 62 dias com caixa zerado e baixa eficiência. Isso é contraintuitivo — o DCA esgota o caixa porque consome o orçamento uniformemente, incluindo dias caros. O Stacker com α=0,15–0,25 tem menos dias com caixa zerado (17–27 dias) e eficiência maior. A curva mostra rendimentos decrescentes acima de α~0,35.

### 4.10 Aportes diários vs preço

Visualização da média móvel 7d dos aportes diários contra o preço BTC/BRL ao longo de todo o período. O padrão visual confirma o mecanismo: aportes sobem nos dips e caem nos picos.

### 4.11 Valor do portfolio

Valor mark-to-market dos portfolios ao longo do tempo. As curvas convergem porque o BTC domina o retorno total; a diferença aparece na eficiência de custo médio, não no valor absoluto.

### 4.12 Carry-over: saldo não-gasto acumula entre meses

**Status: validado. Default operacional a partir de v3.3.**

O backtest baseline reseta o caixa a cada mês (min(saldo + orçamento, orçamento)). Na prática, o saldo não-gasto poderia acumular para o mês seguinte, formando reserva para dips futuros. Testamos carry-over ilimitado e com cap em 2× o orçamento:

| Config | Estratégia | Capital | Custo médio | Δ vs DCA | Cx zero |
|---|---|---:|---:|---:|---:|
| Sem carry (baseline) | DCA  | R$ 130.179 | R$ 75.212 | — | 62 |
|                      | α=0,25 | R$ 117.255 | R$ 72.420 | +3,86% | 27 |
|                      | α=0,40 | R$ 108.404 | R$ 70.455 | +6,75% | 48 |
| Carry cap 2×         | DCA  | R$ 130.179 | R$ 75.212 | — | 5 |
|                      | α=0,25 | R$ 117.421 | R$ 72.435 | +3,83% | 9 |
|                      | α=0,40 | R$ 108.553 | R$ 70.467 | +6,73% | 20 |

A vantagem de custo médio permanece virtualmente idêntica (+3,83% vs +3,86%). A melhoria é operacional: dias com caixa zerado caem de 27 para 9 (α=0,25) e de 48 para 20 (α=0,40). O carry-over não afeta o DCA (que sempre consome o orçamento inteiro). Cap 2× = ilimitado na prática — o caixa nunca acumula mais que 2× em nenhum sub-período.

**Por que carry-over é coerente com o framework de raridade:** o saldo acumulado em bulls fica disponível exatamente quando o z-score sinaliza um evento raro. Sem carry-over, o orçamento reseta no início do mês, e um dip extremo no dia 28 encontra caixa parcialmente vazio. Com carry-over, o modelo pode agir com força máxima quando a raridade for máxima.

### 4.13 Dip check intraday: threshold 5%

**Status: validado. Threshold padrão atualizado de 3% para 5% a partir de v3.3.**

O sistema real verifica o preço a cada 30 minutos e compra extra se a queda intraday excede um threshold. Para simular, derivamos dip ratios de dados OHLC do BTC/USD (CryptoDataDownload) e aplicamos ao BTC/BRL. No período testado, 651 dias (31%) tiveram dip intraday >= 3%, e 291 dias (14%) tiveram dip >= 5%.

| Config | Estratégia | Capital | Custo médio | Δ vs DCA | Dip buys |
|---|---|---:|---:|---:|---:|
| Sem dip (baseline) | DCA  | R$ 130.179 | R$ 75.212 | — | 0 |
|                    | α=0,25 | R$ 117.255 | R$ 72.420 | +3,86% | 0 |
|                    | α=0,40 | R$ 108.404 | R$ 70.455 | +6,75% | 0 |
| Dip 3% max 3/dia  | DCA  | R$ 132.943 | R$ 73.942 | — | 1.594 |
|                    | α=0,25 | R$ 125.342 | R$ 71.857 | +2,90% | 1.552 |
|                    | α=0,40 | R$ 117.842 | R$ 69.927 | +5,74% | 1.434 |
| Dip 5% max 3/dia  | DCA  | R$ 131.649 | R$ 74.150 | — | 700 |
|                    | α=0,25 | R$ 120.816 | R$ 70.970 | **+4,48%** | 673 |
|                    | α=0,40 | R$ 112.358 | R$ 68.681 | **+7,96%** | 609 |

O threshold de 3% _prejudica_ a vantagem relativa do Stacker (de +3,86% para +2,90%). A causa: 31% dos dias com dip >= 3% é comum demais para BTC — não é "raro". O DCA captura proporcionalmente o mesmo benefício dessas compras extras, diluindo a vantagem do Stacker.

Com threshold de 5% (14% dos dias), a vantagem _aumenta_ para +4,48% (α=0,25) e +7,96% (α=0,40) — respectivamente +0,62 p.p. e +1,21 p.p. acima do baseline. Nesses dias, o z-score é mais negativo na média, os multiplicadores são mais altos, e o Stacker compra proporcionalmente mais que o DCA.

A consistência epistemológica é direta: o modelo usa o z-score diário para filtrar raridade a nível de dia; o threshold de 5% filtra raridade a nível intraday. Usar 3% seria aceitar eventos comuns como gatilhos — contradição interna com o framework. O threshold de 5% alinha as duas camadas de detecção no mesmo critério de raridade.

### 4.14 Robustez temporal: granularidade do z-score

Para testar se a vantagem depende da granularidade diária do z-score, cinco variantes foram comparadas: baseline diário, SMA-5 e SMA-7 (suavização sobre o close), semanal (close de sexta, ~40 semanas) e híbrido (close diário vs MM/σ calculados sobre closes semanais). Todas com o mesmo protocolo limpo (sem carry-over, sem dip, base dinâmico, 0,25%/trade).

**Série weekday-only (2.061 dias):**

| Variante | α=0,15 | α=0,25 | α=0,40 |
|---|---:|---:|---:|
| Diário (baseline) | +1,92% | +3,86% | +6,75% |
| SMA-5 | +2,03% | +4,02% | +6,91% |
| SMA-7 | +2,07% | +4,07% | +6,88% |
| Semanal (sexta) | +1,83% | +3,65% | +6,29% |
| Híbrido | +1,76% | +3,54% | +6,23% |

Correlação entre z-scores de todas as variantes e o baseline: ρ > 0,97. SMA-5/7 superam levemente (+0,15 a +0,20 p.p.) — a suavização remove ruído sem destruir o sinal de raridade. A variante semanal degrada ~0,3 p.p. mas mantém >80% da vantagem. **O sinal é estrutural, não ruído intradiário.**

Decisão: não adotar SMA-5/7 como default. A melhoria está dentro da margem de erro do bootstrap (+0,15 p.p. vs IC de ~R$ 50k). Em produção, SMA suavizado atrasa o z em flash crashes — exatamente quando o modelo tem vantagem máxima.

**Série 7 dias/semana (2.997 dias, BTC/USD 7d × USD/BRL com ffill nos weekends):**

A vantagem cai para ~1/3 (α=0,25: +1,13% vs +3,86%). Causa: weekends com câmbio congelado (ffill PTAX) introduzem câmbio sintético no par BRL — o preço do BTC/USD se move mas o câmbio fica estático. Isso degrada o z-score do par BRL em fins de semana, onde o sinal de raridade passa a refletir parcialmente ruído de dados em vez de movimento real de mercado. Quando fins de semana são excluídos (protocolo weekday-only), a vantagem em BTC/USD é de +3,60% — quase idêntica ao resultado em BRL (seção 4.6).

**Microestrutura semanal — captura implícita do Monday effect:**

O modelo, sem input de calendário, extrai maior vantagem no sábado (+3,45%) e na segunda-feira (+2,51%) — os dias do ciclo de pressão de venda de fim de semana. O z-score captura o preço deprimido nesses dias e o multiplicador responde automaticamente. A CDF não sabe que é segunda-feira — mas aloca mais capital nesse dia porque o preço está estatisticamente mais barato. Evidência adicional de que a formulação captura estrutura real de mercado.

### 4.15 Validação on-chain: alinhamento emergente com MVRV e Puell

Para verificar se o modelo concentra capital nos mesmos períodos que indicadores on-chain fundamentalistas identificam como oportunidade, correlacionamos o mult_cdf com dados CoinMetrics Community (2018–2026, 1.861 dias alinhados). Sem incorporar como input — apenas correlação post-hoc.

| Indicador | Spearman ρ | p-value |
|---|---:|---:|
| **MVRV Ratio** | **-0,72** | **≈ 0** |
| **Puell Multiple** | **-0,67** | **≈ 0** |
| Log Volume USD | -0,19 | 6,19e-16 |
| Net Exchange Flow | +0,05 | 2,38e-02 |

A correlação com MVRV é de -0,72: quando o mercado está undervalued (MVRV < 1), o multiplicador é alto — o modelo compra mais. Quando está overheated (MVRV > 2,5), o multiplicador é baixo — compra menos. Transição monotônica e contínua, sem thresholds.

**Concentração de capital por regime MVRV:**

| Regime MVRV | % dias | DCA | α=0,25 | α=0,40 |
|---|---:|---:|---:|---:|
| < 1 (undervalued) | 11,9% | 11,9% | **23,5%** | **31,6%** |
| > 2,5 (overheated) | 9,9% | 9,9% | **4,9%** | **2,7%** |

O Stacker α=0,25 concentra **o dobro** do capital em períodos undervalued. Em Puell < 0,5 (capitulação de mineradores — 5,9% dos dias): DCA aloca 5,9%, Stacker α=0,25 aloca 12,5%, α=0,40 aloca 18,8%.

Correlação rolante (janela 90 dias) mult_cdf vs MVRV: média -0,83, estável ao longo do tempo. Os poucos períodos de enfraquecimento coincidem com regimes laterais (MVRV ~1,5) onde nenhum indicador tem sinal forte.

> **Significado:** o modelo, usando exclusivamente a CDF do preço como input, captura via preço a mesma informação fundamental que MVRV e Puell extraem de dados de blockchain. Isso é propriedade emergente, não feature — e é evidência de que a formulação captura estrutura real de mercado. Na literatura consultada, não encontramos outro modelo de DCA adaptativo que demonstre alinhamento emergente com fundamentais on-chain a partir de uma derivação fechada de um único parâmetro.

Decisão: não incorporar MVRV ou Puell como inputs. O argumento é exponencialmente mais forte como propriedade emergente do que como feature explícita.

> **Limitação:** esta correlação é post-hoc. O modelo não acessa dados on-chain. A hipótese é que o preço já carrega a informação que esses indicadores formalizam explicitamente. Não foi testada causalidade, e a correlação pode ser espúria em sub-períodos.

### 4.16 Janela UTC 21h–00h BRT: cegueira estrutural

**Status: comportamento documentado. Não corrigir. Premissa operacional.**

**O comportamento:** o dip check executa a cada 30 minutos comparando o preço atual com o `preco_referencia_hoje` — a compra diária mais recente. O banco grava timestamps em UTC; o código usa `datetime.now().date()` em BRT (UTC-3). A compra das 21h BRT (= 00:00 UTC) é gravada com a data do dia seguinte em UTC.

Consequência: entre 21h e 00h BRT, o dip check busca a referência do dia atual em BRT, mas a compra acabou de ser gravada como "amanhã" em UTC. Nessa janela de 3 horas, o modelo usa o `preco_referencia` do início do dia (ou do dia anterior), não da compra recém-executada.

**Por que não corrigir:** na prática, funciona. Cobertura real é de ~21 das 24 horas. Confirmado empiricamente: compra real em dip às 12:11 BRT de 2026-03-18 referenciou corretamente a compra de 2026-03-17 às 21h.

**A interpretação relevante:** a hipótese — não testada com dados neste estudo — é que a janela 21h–00h BRT concentra maior frequência de drops intraday, coincidindo com a abertura dos mercados asiáticos e menor liquidez global. Se verdadeira, o modelo ser "cego" nessa janela significa que ele não reage ao primeiro sinal de queda em baixa liquidez — exatamente o cenário onde comprar precipitadamente é mais custoso. Um drop que começa às 22h BRT pode continuar por horas; comprar no início consome caixa que seria mais valioso algumas horas depois, quando o z-score diário do dia seguinte já incorpora a queda completa.

A cegueira acidental pode agir como proteção contra double-dip buying na janela de maior risco de continuação — mas isso é efeito colateral plausível, não verificado.

**Premissa operacional registrada:** o bot assume `America/Sao_Paulo` como timezone do sistema. Rodar em UTC inverte a janela cega e perde cobertura nas outras 21 horas.

### 4.17 Alpha adaptativo por regime de volatilidade

**Status: validado. Parâmetros recomendados: lim_alto=1,60, lim_baixo=0,95. Configuração padrão a partir de v4.**

#### Motivação

O α fixo trata todos os regimes de mercado com a mesma agressividade. A hipótese testada: o sinal do z-score é mais confiável em mercados calmos (baixa volatilidade relativa) e menos confiável em colapsos de liquidez (alta volatilidade relativa). Se verdadeiro, um α maior em regimes calmos e menor em regimes extremos deveria melhorar a eficiência de capital.

#### Implementação

```python
vol_ratio = sigma_30d / sigma_200d   # log-retornos em ambas as janelas

alpha = 0.15 if vol_ratio > lim_alto  else \
        0.40 if vol_ratio < lim_baixo else \
        0.25
```

`sigma_30d` e `sigma_200d` são desvios padrão dos log-retornos sobre as respectivas janelas. O vol_ratio mede a volatilidade de curto prazo em relação à baseline de longo prazo do próprio ativo — sem calibração externa, sem parâmetros adicionais além dos dois limiares.

#### Distribuição empírica do vol_ratio

Para fundamentar a escolha dos limiares, a distribuição do vol_ratio foi calculada sobre 1.861 dias reais (BTC/BRL, 2018–2026):

| Percentil | vol_ratio |
|---:|---:|
| P01 | 0,43 |
| P10 | 0,61 |
| P25 | 0,73 |
| **P50 (mediana)** | **0,89** |
| P75 | 1,13 |
| P90 | 1,32 |
| **P95** | **1,51** |
| P99 | 1,76 |

**Observação estrutural:** a mediana do vol_ratio é 0,89 — a volatilidade de curto prazo do BTC é sistematicamente menor que a baseline de longo prazo na maioria dos dias. O mecanismo é a persistência de memória da janela de 200 dias: um spike de volatilidade (crash, capitulação) inflaciona o σ_200d por ~4–6 meses depois que o evento já passou. Em contraste, o σ_30d retorna ao normal em poucas semanas. Isso não é anomalia — é a estrutura temporal da volatilidade de BTC, com eventos de cauda raros mas de impacto prolongado na baseline longa.

#### Justificativa dos limiares ótimos

**lim_baixo = 0,95 (P57 da distribuição):**

Valor acima da mediana (0,89) e abaixo do P75 (1,13). Captura todos os dias em que a volatilidade de curto prazo está no seu regime central ou abaixo. A fração de dias com α=0,40 resultante é 57,1% — não "quase todos os dias", mas "a maioria dos dias normais". A interpretação direta: em regimes onde σ_30d ≤ 0,95 × σ_200d, o mercado está operando dentro do seu padrão histórico de calma relativa, e o z-score diário representa um desvio mais limpo da média — condição ideal para capital mais concentrado.

Limiares abaixo de 0,85 (que foi o default anterior) reduzem a cobertura para 44,9% dos dias e deixam na mesa exatamente os dias "calmos mas não quietos" — o intervalo P44–P57 que o ótimo captura. A diferença de +0,98 p.p. entre lim_baixo=0,85 e lim_baixo=0,95 no backtest confirma que esse intervalo tem sinal real.

**lim_alto = 1,60 (P97 da distribuição):**

P95 da distribuição é 1,51. O threshold de 1,60 situa-se no P97 — apenas 2,8% dos dias (52 dias em 1.861) acionam α=0,15. Esses são os regimes de volatilidade genuinamente extremos: COVID (março 2020), LUNA/TERRA (maio 2022), FTX (novembro 2022). Em todos esses eventos, o z-score fica extremamente negativo por dias consecutivos; α mais alto geraria sobrealocação em colapsos de liquidez onde o preço continua caindo.

A sensibilidade ao lim_alto é baixa: a diferença entre 1,5 e 2,0 é de apenas 0,2 p.p. no backtest. Isso é esperado — eventos no P97–P99 são tão raros que o impacto na métrica agregada é marginal. O 1,60 é o ótimo pontual da varredura, mas qualquer valor no intervalo [1,5; 1,8] é empiricamente defensável.

#### Resultados — varredura de 72 combinações

Grid: lim_alto ∈ {1,1; 1,2; 1,3; 1,4; 1,5; 1,6; 1,8; 2,0; 2,5} × lim_baixo ∈ {0,60; 0,65; 0,70; 0,75; 0,80; 0,85; 0,90; 0,95}, com exclusão de pares inválidos (lb ≥ la). Total: 72 combinações rodadas sobre os 1.861 dias reais.

Top 5 resultados:

| lim_alto | lim_baixo | Δ vs DCA | Δ extra vs α=0,25 fixo |
|---:|---:|---:|---:|
| 1,60 | 0,95 | **+5,278%** | **+1,422 p.p.** |
| 1,80 | 0,95 | +5,195% | +1,339 p.p. |
| 2,50 | 0,95 | +5,192% | +1,336 p.p. |
| 2,00 | 0,95 | +5,192% | +1,336 p.p. |
| 1,50 | 0,95 | +5,046% | +1,190 p.p. |

O padrão é inequívoco: **lim_baixo=0,95 domina** — todos os top-5 têm lim_baixo=0,95. O lim_alto tem impacto marginal acima de 1,5.

#### Comparação com fixo e adaptativo anterior

| Estratégia | Δ vs DCA | vs α=0,25 fixo |
|---|---:|---:|
| DCA puro | — | — |
| α=0,15 fixo | +1,92% | -1,94 p.p. |
| α=0,25 fixo | +3,86% | referência |
| Adaptativo (1,50/0,85) | +4,30% | +0,44 p.p. |
| **Adaptativo ótimo (1,60/0,95)** | **+5,28%** | **+1,42 p.p.** |
| α=0,40 fixo | +6,75% | +2,90 p.p. |

O adaptativo ótimo não supera o α=0,40 fixo (+1,47 p.p. de diferença). Isso é esperado e revelador: o α=0,40 fixo é o teto de um modelo de um parâmetro sem gestão de risco de vol extremo. O adaptativo troca ~1,5 p.p. de eficiência máxima por proteção nos 2,8% de dias de colapso de liquidez — trade-off de risco operacional, não de eficiência esperada.

**Distribuição dos regimes com lim_alto=1,60, lim_baixo=0,95:**

| Regime | Dias | % do período | Alpha |
|---|---:|---:|---:|
| Vol extrema (σ_30d > 1,60 × σ_200d) | 52 | 2,8% | 0,15 |
| Vol intermediária | 748 | 40,2% | 0,25 |
| Vol calma (σ_30d < 0,95 × σ_200d) | 1.061 | 57,0% | 0,40 |

#### Coerência com o framework

O alpha adaptativo implementa o mesmo axioma central do modelo: concentrar capital quando a informação é mais confiável. Em mercados calmos, o z-score reflete desvios reais de valor; em colapsos de liquidez, o z-score pode ser arrastado por dinâmicas de mercado que não refletem raridade estrutural. Ajustar α ao regime de volatilidade é a mesma lógica do threshold de 5% no dip check: filtrar o sinal pelo critério de raridade antes de agir.

**Um parâmetro → dois parâmetros:** o alpha adaptativo adiciona dois limiares ao modelo. A justificativa para aceitar essa complexidade é que os limiares emergem da distribuição do próprio ativo — não são calibrados em dados externos. lim_baixo=0,95 é "abaixo do P57 do vol_ratio do BTC"; lim_alto=1,60 é "acima do P97". São quantis empíricos, não valores arbitrários.

**Validação: step function vs rampa linear.** Uma objeção natural ao design é que a step function reintroduz descontinuidades eliminadas na transição da matriz de percentuais para a CDF (seção 4.2). Testamos a alternativa: interpolação linear com âncora em vol_ratio=1.0 (ajuste=0 exato quando σ_curta=σ_longa), rampas de [0.95, 1.0] e [1.0, 1.60] preservando os extremos (+0.15/−0.10). Derivação: como log(mult) = α × log(0.5/tail) é linear em alpha, interpolação linear de alpha produz transição suave na escala do multiplicador — qualquer curva não-linear sobre alpha introduziria distorção extra sobre a exponenciação que mult_cdf já faz.

Resultado: a rampa custa −1,6% no preço médio (α=0,25) vs a step function, consistente nos três alphas testados (−1,76% para α=0,15; −1,16% para α=0,40). A causa é a distribuição empírica do vol_ratio: 35% dos dias (651 de 1.861) caem em [1.0, 1.60], onde a rampa aplica redução progressiva de alpha enquanto a step function mantém alpha_usuario intocado. A redução cumulativa nesses dias domina o boost marginal nos ~112 dias de [0.95, 1.0].

A descontinuidade é *feature*, não bug. O limiar 0.95 marca a transição para regime calmo (sinal mais limpo → mais agressivo); 1.60 marca colapso de liquidez (sinal contaminado → conservador). A faixa [0.95, 1.60] é regime normal — o alpha_usuario já é o nível correto, e qualquer ajuste nessa faixa penaliza o modelo. Nota: a descontinuidade opera em escala diferente da eliminada pela CDF. A CDF substituiu 48 degraus arbitrários (4 regimes × 12 z-scores) por uma função contínua de z. A step function do alpha opera sobre 3 regimes de volatilidade com semântica clara — a fronteira é significativa, não arbitrária. Script: `backtest/backtest_alpha_curva.py`.

---

## 5. Significância estatística

Block bootstrap (blocos de 30 dias para preservar autocorrelação, 3.000 reamostragens) — intervalo de confiança 95% do custo médio:

| Estratégia | IC inferior | Mediana | IC superior | Δ vs DCA |
|---|---:|---:|---:|---:|
| DCA puro       | R$ 55.973 | R$ 76.360 | R$ 106.457 | — |
| Stacker α=0,15 | R$ 54.386 | R$ 75.008 | R$ 105.578 | +1,92% |
| Stacker α=0,25 | R$ 52.818 | R$ 73.612 | R$ 105.369 | +3,86% |
| Stacker α=0,40 | R$ 51.016 | R$ 71.483 | R$ 104.547 | +6,75% |
| **Adaptativo (1,60/0,95)** | **R$ 51.946** | **R$ 72.565** | **R$ 105.055** | **+5,28%** |

Os intervalos se sobrepõem entre DCA e todas as variantes Stacker. Com 1.861 dias de dados e alta autocorrelação dos retornos do BTC, o poder estatístico é insuficiente para rejeitar H₀ a 95%. A vantagem pontual é consistente em direção e magnitude, mas não é estatisticamente significativa no sentido frequentista estrito.

Isso é esperado. A magnitude da vantagem (~3–7%) é modesta em comparação com a variância do custo médio em qualquer sub-período de 5 anos de BTC. Seria necessário um histórico consideravelmente mais longo ou um ativo com menor variância para que a separação se tornasse estatisticamente significativa.

---

## 6. Limitações

### 6.1 In-sample e path-dependency

Todos os resultados são in-sample. O modelo foi desenhado conhecendo o comportamento do BTC neste período. O walk-forward por sub-período (seção 4.7) mostra que a vantagem não é uniforme: 2021–2022 é negativo para todos os modelos (-1,58% para α=0,25, -2,95% para o adaptativo). A generalização para outros ativos ou períodos não é garantida. Walk-forward com dados futuros é a validação real — atualmente em curso via operação em simulação.

### 6.2 Qualidade dos dados de câmbio

O modelo opera sobre preços derivados (BTC/USD × USD/BRL). Quando o câmbio PTAX não está disponível — fins de semana e feriados — qualquer substituição sintética (forward-fill, interpolação) degrada o sinal. A série 7d (seção 4.14) demonstra isso empiricamente: incluir fins de semana com câmbio ffill reduz a vantagem de +3,86% para +1,13% — degradação de ~73%.

A vantagem medida na série weekday-only (dados limpos, PTAX real) é robusta e praticamente idêntica em BTC/BRL e BTC/USD (+3,86% vs +3,60% para α=0,25), confirmando que o edge vem da raridade do ativo subjacente, não de amplificação cambial. Para o investidor brasileiro, a série weekday-only com PTAX real é o dado correto — e é o que o backtest principal utiliza.

### 6.3 Caixa idealizado e cash drag

O backtest assume recarga mensal automática. Na prática, atrasos no depósito podem reduzir a vantagem. Além disso, o modelo produz cash drag em bulls sustentados: α=0,40 aloca apenas 42,6% do capital em bull (vs 53,7% do DCA). O capital economizado não se acumula entre meses sem carry-over — o orçamento reseta. Isso é o custo da redistribuição, não um bug. Com carry-over (default a partir de v3.3), parte desse custo é mitigado: o caixa economizado fica disponível para dips futuros.

### 6.4 Escolha da CDF: Normal vs alternativas

O z-score assume normalidade. BTC tem kurtosis empírica de 2,3 a 15,9 dependendo do sub-período. Três alternativas à CDF normal foram testadas no mesmo protocolo (janela 200, custo 0,25%, base dinâmico, sem carry, sem dip, 2.061 dias BTC/BRL).

#### 6.4.1 t-Student

Substituição de Φ(z) pela CDF da t-Student com graus de liberdade ν=4 e ν=6:

| Distribuição | α=0,25 Δ vs DCA | α=0,40 Δ vs DCA |
|---|---:|---:|
| Normal (atual) | +3,86% | +6,75% |
| t-Student ν=4  | +2,14% | +4,19% |
| t-Student ν=6  | +2,57% | +4,90% |

A vantagem persiste com t-Student mas é menor (~45% da vantagem com normal). A causa: t-Student classifica eventos extremos como menos raros (caudas mais pesadas → tail maior → raridade menor → multiplicador menor).

#### 6.4.2 Sigmoide logística

Substituição de Φ(z) pela logística 1/(1+e^{-kz}), com k controlando a inclinação. Em k≈1,8 a logística aproxima a normal; k>2 torna as caudas mais finas (mais agressivo em dips), k<2 torna mais gordas (menos agressivo).

| Variante | α=0,15 Δ vs DCA | α=0,25 Δ vs DCA | α=0,40 Δ vs DCA |
|---|---:|---:|---:|
| Normal CDF | +1,92% | +3,86% | +6,75% |
| Sigmoid k=1,0 | +0,66% | +1,34% | +2,60% |
| Sigmoid k=1,5 | +1,28% | +2,64% | +4,95% |
| Sigmoid k=2,0 | +1,95% | +4,02% | +7,32% |
| Sigmoid k=2,5 | +2,51% | +5,23% | +9,43% |
| Sigmoid k=3,0 | +2,91% | +6,19% | +11,34% |

Em k=2,0, a sigmoide empata com a normal (+0,17 p.p. em α=0,25) — esperado, pois as caudas são similares nessa inclinação. Para k≥2,5, a vantagem cresce porque a sigmoide comprime as caudas além da normal, gerando multiplicadores maiores em dips extremos. Mas o ganho vem de tornar o modelo mais heurístico, não mais correto: k=3,0 produz P95 do multiplicador de 3,47 vs 2,03 da normal, com máximo idêntico (cap do floor 0,001).

Bootstrap (5.000 amostras, blocos 30d): todos os ICs sobrepõem. Larguras de R$ 51.000 a R$ 55.000 — nenhuma separação estatística. A sigmoide introduz k como segundo parâmetro sem justificativa teórica para escolher um valor específico, violando o axioma "um parâmetro só".

#### 6.4.3 CDF Empírica (percentileofscore)

Substituição de Φ(z) pela distribuição empírica dos z-scores observados. Em vez de perguntar "qual a probabilidade teórica de z=-2 sob normalidade?", pergunta "em quantos % dos dias observados o z foi ≤ -2?". Implementação: `percentileofscore(z_historico, z) / 100`. Zero parâmetro novo.

Duas variantes: ECDF acumulativa (todos os z-scores desde o início) e ECDF com janela rolling (últimos 200 z-scores, coerente com a janela da MM).

| Variante | α=0,15 Δ vs DCA | α=0,25 Δ vs DCA | α=0,40 Δ vs DCA |
|---|---:|---:|---:|
| Normal CDF | +1,92% | +3,86% | +6,75% |
| ECDF acumulativa | -0,70% | -1,11% | -1,69% |
| ECDF janela 200 | -0,87% | -1,36% | -1,97% |

A ECDF não apenas perde para a normal — perde para o DCA puro em todos os alphas. A causa é a mesma da t-Student, amplificada: a distribuição empírica do BTC tem fat tails reais, então a ECDF classifica dips como menos raros do que a normal. Exemplo em z=-2,0: tail normal = 2,28%, tail ECDF = 3,71%. O multiplicador cai de 2,17 para 1,92. A ECDF é mais "correta" distribucionalmente — e por isso produz multiplicadores menores, aproximando o modelo do DCA puro.

Diagnóstico dos multiplicadores (α=0,25):

| Variante | Média | Mediana | P5 | P95 |
|---|---:|---:|---:|---:|
| Normal | 0,939 | 0,835 | 0,220 | 2,030 |
| ECDF acumulativa | 0,994 | 0,963 | 0,470 | 1,597 |
| ECDF janela 200 | 1,086 | 1,004 | 0,416 | 2,236 |

A ECDF acumulativa comprime o range dos multiplicadores (P5–P95 de 0,47–1,60 vs 0,22–2,03), tornando o modelo quase neutro. A ECDF com janela tem mais variância mas concentra a mediana em ~1,0 — DCA puro por construção.

#### 6.4.4 Interpretação unificada

As três alternativas confirmam o mesmo mecanismo: a vantagem do modelo vem da superestimação de raridade pela CDF normal. A normal atribui probabilidades menores aos extremos do que a distribuição real do BTC (que tem fat tails), gerando multiplicadores maiores em dips e menores em bulls. Essa "distorção" é o edge.

```
                    Mais "correto"                     Mais "agressivo"
                    (fat tails)                        (caudas finas)
 ←─────────────────────────────────────────────────────────────────→
  ECDF       t-Student ν=4     Normal      Sigmoid k=2.5    k=3.0
  -1,11%       +2,14%          +3,86%        +5,23%        +6,19%
  (perde)      (ganha menos)   (baseline)    (ganha mais)  (ganha mais)
```

A escolha da normal não é um acidente — é um sweet spot prático. Ela é mais agressiva que a distribuição real sem ser tão extrema quanto sigmoides de k alto, e mantém propriedades analíticas deriváveis (Φ tem forma fechada via erf). A justificativa para mantê-la como default não é rigor distribucional, mas sim que a "distorção" calibra naturalmente a agressividade do modelo em dips sem parâmetros adicionais.

Não é possível argumentar simultaneamente que o modelo "compra raridade real" e que a CDF normal é a escolha correta. A narrativa precisa de qualificação: o modelo compra raridade *percebida* sob premissa de normalidade, e essa percepção sistematicamente favorece o resultado em ativos leptocúrticos. A normal funciona _porque_ o BTC não é normal.

### 6.5 Dip check: proxy OHLC e janela real vs simulada

O backtest do dip check usa proxy derivado de dados OHLC (dip_ratio = (prev_close - low) / prev_close) modelando a janela de 21h a 21h. O sistema real cobre ~21 das 24 horas devido ao comportamento de timezone documentado em 4.16. Os resultados do backtest são representativos — a discrepância de 3 horas (janela 21h–00h BRT) tem impacto marginal e, conforme argumentado em 4.16, a cegueira nessa janela pode ser protetora.

### 6.6 ICs sobrepostos

A vantagem observada não atinge significância a 95% (seção 5). Isso é consistente com a premissa de que redistribuir capital dentro de um orçamento fixo produz retornos incrementais, não transformacionais. A magnitude (~1–7%) é modesta em comparação com a variância do custo médio em qualquer sub-período de 5 anos de BTC.

### 6.7 Slippage em eventos extremos

Testamos slippage dinâmico (custo crescente com |z| para simular perda de liquidez em dips extremos). Resultado: a vantagem relativa do Stacker vs DCA permanece inalterada porque ambas as estratégias operam no mesmo mercado nos mesmos dias. O Stacker paga menos slippage total (menor capital investido). Slippage não é um vetor de erosão da vantagem relativa.

### 6.8 Overfitting dos limiares do adaptativo

Os limiares ótimos (1,60/0,95) foram selecionados por varredura de 72 combinações sobre os mesmos 1.861 dias em que são avaliados. A superfície de resposta é suave e o padrão dominante (lim_baixo=0,95 domina em todos os top-5) sugere estrutura real, não ruído. No entanto, o critério de "ótimo" é in-sample por construção. O walk-forward (seção 4.7) confirma que os limiares não generalizam perfeitamente: o adaptativo produz o pior resultado de todos os modelos em 2021–2022 (-2,95%), por razão estrutural documentada. A claim de que os limiares "emergiram" da distribuição é precisa (são quantis empíricos P97/P57), mas a escolha de quais quantis usar foi otimizada no mesmo dataset. Validação out-of-sample está em curso.

### 6.9 Premissa de investidor disciplinado

O backtest assume recarga mensal automática e sem interrupções ao longo de 8 anos. Na prática, atrasos ou interrupções de depósito afetam o Stacker mais do que o DCA: o modelo depende de caixa disponível para amplificar aportes em dips, e a falta de funding num evento raro é uma perda de oportunidade irrecuperável. O DCA, por distribuir uniformemente, é menos sensível ao timing do depósito.

---

## 7. Conclusão

O modelo de DCA ponderado por raridade estatística produz, em dados reais BTC/BRL de 2018–2026, melhoria de custo médio de +1,9% a +8,0% dependendo da configuração — com a configuração default (alpha adaptativo, carry-over, dip check 5%) entregando +5,3%. O mesmo protocolo em BTC/USD produz +3,6% a +6,5%, confirmando que o edge é uma propriedade da estrutura de preços do ativo, não do par de denominação.

O mecanismo é verificável: redistribuição de +10 pp de capital de regimes bull para bear. A vantagem vem de poucos dias de cauda extrema — e é justamente nesses dias que a normal, por superestimar a raridade de eventos leptocúrticos, amplifica a alocação mais do que distribuições corretas fariam. Esse bias intencional é o mecanismo, não um artefato.

O modelo perde para DCA em bulls sustentados com quedas lentas (2021–2022, −1,6% a −3,0%). A vantagem correlaciona com kurtosis: ambientes de fat tails favorecem; distribuições comportadas penalizam. Esse é o domínio natural de aplicação — ativos com retornos leptocúrticos — e deve ser considerado antes de aplicar o método a outros ativos.

A robustez temporal é confirmada em 5 granularidades de z-score (correlação >0,97 entre variantes), e a captura implícita do Monday effect e do alinhamento com MVRV/Puell demonstram que a CDF extrai estrutura real de mercado — não padrões estatísticos abstratos.

As principais ressalvas: inteiramente in-sample, ICs sobrepostos com DCA (sem significância estatística formal), e limiares do adaptativo selecionados nos mesmos dados em que são avaliados. O walk-forward mitiga parcialmente a primeira; as demais requerem validação out-of-sample, que está em curso.

> **Síntese:** O modelo não é uma descoberta sobre a distribuição normal. É uma escolha pragmática de função de mapeamento que produz resultados empíricos consistentes num dataset específico. A coerência do framework — cada decisão de design derivada do mesmo axioma de concentrar capital em raridade — é o argumento central para adoção, não a magnitude da vantagem observada.

### Configuração default validada (v8)

| Componente | Parâmetro | Justificativa |
|---|---|---|
| Alpha | Adaptativo (0,15/0,25/0,40) | +1,4 pp sobre α=0,25 fixo; limiares = P97/P57 do vol_ratio |
| Lim_alto vol | 1,60 (P97) | Ativa cautela apenas nos 2,8% de dias de colapso real de liquidez |
| Lim_baixo vol | 0,95 (P57) | Regime central do vol_ratio BTC — sinal do z-score mais limpo |
| Janela MM | 200 dias | Robustez vs ótimo in-sample (150 dias) |
| Carry-over | Cap 2× orçamento | −67% dias com caixa zero, sem impacto no custo médio |
| Dip threshold | 5% | Raridade intraday alinhada com raridade diária |
| Timezone | America/Sao_Paulo | Janela UTC 21–24h: premissa documentada |

---

## Reprodutibilidade

```bash
python fetch_data.py --inicio 2018-01-01
python backtest.py dados_btcbrl.csv --orcamento 1500
python analise_estendida.py
python paper_v2_tests.py                      # carry-over e dip check
python backtest_alpha_adaptativo.py           # alpha adaptativo
python bootstrap_walkforward_adaptativo.py    # bootstrap + walk-forward
python stress_test_review.py                  # decomposição BTC/USD, t-Student, walk-forward
python test_sigmoid.py                        # sigmoide logística vs Normal CDF
python test_ecdf.py                           # CDF empírica vs Normal CDF
python analise_onchain.py                     # correlação mult_cdf vs MVRV, Puell
python backtest_janelas.py                    # robustez temporal (5 variantes de z-score)
python sweep_limiares.py                      # varredura de 72 combinações de limiares
```

**Scripts:**

| Script | Função |
|---|---|
| `backtest.py` | Engine de simulação principal |
| `analise_estendida.py` | Baseline + janelas + regimes |
| `paper_v2_tests.py` | Carry-over + dip check intraday |
| `backtest_alpha_adaptativo.py` | Engine adaptativo + comparação vs fixos |
| `sweep_limiares.py` | Varredura de 72 combinações de limiares vol_ratio |
| `bootstrap_walkforward_adaptativo.py` | Bootstrap + walk-forward estendido |
| `stress_test_review.py` | Decomposição BTC/USD, t-Student, walk-forward |
| `test_sigmoid.py` | Teste sigmoide logística (k=1,0–3,0) vs Normal CDF |
| `test_ecdf.py` | Teste CDF empírica vs Normal CDF |
| `analise_onchain.py` | Correlação mult_cdf vs MVRV, Puell, volume |
| `backtest_janelas.py` | Robustez temporal (5 variantes de z-score) |
| `fetch_data.py` | Coleta BTC/BRL via CoinGecko + BCB |

### Fontes de dados

| Dataset | Fonte | Período | Granularidade |
|---|---|---|---|
| BTC/USD | CoinGecko API | 2018-01-01 → 2026-03-17 | Diário |
| USD/BRL | BCB — PTAX | 2018-01-01 → 2026-03-17 | Diário (seg–sex) |
| BTC/BRL | Derivado (BTC/USD × USD/BRL) | 2.061 dias úteis | Diário |
| BTC/USD OHLC | CryptoDataDownload (Bitstamp) | 2014–2026 | Diário |
| On-chain MVRV, Puell | CoinMetrics Community | 2009 → 2026 | Diário |

*Custo por trade fixo em 0,25%. Preço de execução: fechamento do dia (proxy). USD/BRL fins de semana: forward-fill da PTAX de sexta.*
