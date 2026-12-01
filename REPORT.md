# Group Assignment Report: Madrid Pump Pricing Assistant

- **Team**: `Group 4: Marco Celati, Vittorio Fialdini, Marcela Funabashi, João Paulo Prado, Niccolo Pragliola, Daniel Teixidor`
- **Section**: `BBADBA 5A`
- **App URL** (on Render): https://madrid-pump-pricing.onrender.com
- **Final commit** (tag `final`): the commit tagged `final` in this repository

## Business case

Our user manages one Gasolina 95 station (or a small chain) inside Madrid's M-30. Every evening they set tomorrow's pump price and decide whether it goes out automatically or they check it first. Today someone checks nearby stations by hand and the manager follows a simple rule, our baseline: match the cheapest nearby station if it is cheaper, otherwise keep today's price. We also report a second baseline, keeping today's price. The goal is to maximise the station's profit.

Component A (a trained model) predicts whether the 5 nearest competitors' mean price will go up, stay flat or go down (±0.5 cent). It learns from past prices and the Brent trend, and we measure how often it is right on past days it never saw. Component B (an LLM) turns that forecast into the most profitable price within the station's rules. Our first version followed the competitors' move instead ("What we changed and why").

Measuring profit needs the volume a station sells at each price, which is not made public. So we test the solution under three demand scenarios that differ in how elastic demand is, meaning how much volume a station gains or loses when it changes its price.

| Scenario | Drivers... | Effect of 1 cent | Elasticity |
|---|---|---|---|
| **Main model** (used to choose prices and to score them) | split a cluster's 5,000 litres a day by price; the cheaper a station is than the other 5, the bigger its share | about −3 % of customers per cent above the others | moderate, both ways |
| **G1** | compare a station with the average price nearby | −3 % per cent above the average, +3 % per cent below | equally elastic both ways |
| **G2** | look for the cheapest station nearby | −5 % per cent above the cheapest, only +1 % per cent below | elastic above the cheapest, much less elastic below |

In G1 a price change has the same effect up or down. In G2, raising costs a lot and cutting gains little, so undercutting gives away margin and wins few customers. The solution never uses G1 or G2 to choose prices; they check what happens if drivers behave differently from what it assumes.

Success metrics: (1) Component A beats the naive forecasts on macro F1 on test months it never saw; (2) the solution's price earns more simulated daily gross profit than the baseline's on real past days, also under G1 and G2; (3) the share of cases sent to the manager stays manageable.

Simulated value = margin gain per day × 365, per station. Because volumes are not public, the profit model (`components/economics.py`) is deliberately simple and the same for every station:

| Part | Assumption |
|---|---|
| Cost | €0.618/l before tax for all stations and days: mean Brent Jan-Sep 2026 (€0.506/l) + €0.112/l operating cost. The operating cost makes the pre-tax margin **€0.29/l**, the typical monthly gross margin on Gasolina 95 reported by the CNMC for 2025 (27-31 c€/l, Península y Baleares). |
| Operating profit | pump price / 1.21 (VAT) − fuel tax (€0.47269/l) − €0.618 |
| Volume, main model | a station and its 5 nearest competitors (a cluster) share 5,000 litres a day: share = exp(−3.4 × price) / the same sum over the 6 stations. Equal prices give 1/6 each. 3.4 per euro makes a €0.29/l margin profit-maximising for 6 identical stations (1 / (1.21 × 0.29 × 5/6)). |
| Volume, G1 and G2 | 5,000 / 6 litres at the reference price (average nearby for G1, cheapest for G2), then up or down as in the scenario table, at most 1.5 times |

On 26 real days under the main model, the solution earned +€2.73 per station per day more than the baseline (+€996 a year). Under G1 it still earns more (+€2.34 a day). Under G2 it earns less (−€6.42 a day). Whether it beats the baseline depends on how Madrid drivers really choose a station, and only real sales data can show that.

## Architecture

```mermaid
flowchart LR
    I["Input: station id + date<br/>(JSON adds what-if shocks)"] --> D["Data context<br/>prices up to today, Brent up to yesterday"]
    D --> A["A · Tabular ML<br/>random forest: competitors' mean price<br/>tomorrow up / flat / down + probability"]
    A -->|forecast + probabilities| B["B · LLM agent (Gemini 3.5 Flash-Lite)<br/>tools: get_competitor_prices,<br/>get_brent_trend, get_best_price,<br/>check_rules → submit_recommendation"]
    D --> B
    B --> G["Guardrails<br/>price forced inside the rules;<br/>review rule"]
    G --> O["Tomorrow's price · auto / send_to_manager · explanation"]
    O --> L["Log (Postgres on Render)"] --> M["Monitoring: quality, drift, alerts, bandit"]
    L -->|👍/👎| R["RL bandit: explanation style"] --> B
```

1. The manager picks a station and a date (`4500 2026-11-12`). `components/data.py` builds the context: prices up to that day, Brent up to the day before (its close is not known in the morning).
2. Component A (`components/forecaster.py`) computes 31 features and predicts the competitors' move with probabilities for up, flat and down.
3. Component B (`components/agent.py`), a Gemini 3.5 Flash-Lite agent, gets the forecast and calls tools for the station's and competitors' prices (`get_competitor_prices`), the Brent trend (`get_brent_trend`) and the most profitable price within the rules (`get_best_price`). It recommends that price unless the facts give a clear reason not to, in which case it says why and sends the case to the manager. It checks the price with `check_rules` (cost floor, at most ±5 cents a day) and returns price, routing and explanation through `submit_recommendation`. Every step is a tool call, so the output always has the same structure.
4. Guardrails (`pipeline.py`) move any price that breaks a rule to the nearest allowed one and apply the review rule (Decision). Every request is logged.

Component A is a random forest, the best learned model on validation (Evaluation). The LLM judge is Gemini 3.1 Flash-Lite, so it does not grade its own model's writing. No code was reused from previous assignments.

## Data

| Data | Source | Licence | Size |
|---|---|---|---|
| Daily Gasolina 95 E5 price of every station in Madrid city, 1 Jan 2024 - 29 Nov 2026 | Ministerio para la Transición Ecológica, [historical prices API](https://sedeaplicaciones.minetur.gob.es/ServiciosRESTCarburantes/PreciosCarburantes/help) (`EstacionesTerrestresHist/FiltroMunicipioProducto`) | Spanish public sector open data (reuse allowed with attribution) | 240,912 station-days, 237 stations, 1,062 days (the API returned nothing for 21-22 May 2025) |
| Brent crude (USD/bbl), USD/EUR | FRED [`DCOILBRENTEU`](https://fred.stlouisfed.org/series/DCOILBRENTEU), [`DEXUSEU`](https://fred.stlouisfed.org/series/DEXUSEU) | public domain (EIA / Federal Reserve) | ~775 trading days each |
| Spanish and Madrid holidays | `holidays` Python package | MIT | |

We use 20 stations inside the M-30 with an almost complete history since 1 Nov 2025 (`scripts/fetch_data.py` → `scripts/build_dataset.py`). Each row is one station on one day: its recent price changes, its competitors' moves and the Brent trend, labelled with whether the competitors' average price went up, down or stayed flat the next day.

Of about 20,960 station-days (Jan 2024 to Nov 2026) we dropped 3,012: the first 14 days, which features need as history, and rows where a price was carried forward more than 3 days (`data/stale_days.csv`). Five stations were closed for up to 182 days before Nov 2025, and a missing day keeps the last price, which would teach the model fake "flat" days. The remaining 17,948 rows are split by date: 16,768 up to 30 Sep 2026 for training, 1,180 (20 stations × 59 days, Oct-Nov 2026) for testing, so the test, like real use, predicts days the model never saw.

**No personal data.** Inputs are a public station id and a date. Logs hold station ids, dates, public prices, model outputs, versions, latency, cost and 👍/👎. Station addresses are business addresses published by the ministry. No user identifiers are logged.

## What we changed and why

Version 1 (prompt v1) followed the market: cut if competitors were expected to fall, raise if they were expected to rise, keep the station's usual gap. It did that well but earned less simulated profit than the baseline, because the market's direction ignores where the station already stands. In `c11` the station was 6 cents above its cheapest neighbour; competitors stayed flat and v1 kept its price, while the baseline cut 5 cents and made €6.95 more that day. In `c19` the low-cost station was already the cheapest; competitors fell and v1 cut 1.2 cents, which only gave away margin. Since a manager cares about profit, we changed the following, in order:

| # | Change | Why |
|---|---|---|
| 1 | **Simpler, sourced profit model** (`components/economics.py`): one fixed cost calibrated to the CNMC margin; the cluster shares 5,000 litres by price | Before, cost followed Brent daily plus a guessed €0.12/l, and volume fell 3 % per cent above the competitors' *mean* from an assumed 5,000 litres per station. With that curve the best margin is the same whatever competitors charge, so no forecast could ever add value. |
| 2 | **Daily limit ±5 c, for the baseline too** (was 3 c for the product, none for the baseline) | About 99 % of our stations' real daily moves since 2024 are within 5 c (1.1 % of station-days moved more than 3 c). The baseline could cut 8.5 c in a day while the product could not. |
| 3 | **Profit tool for the agent** (`get_best_price`, prompt v2) | Rules that close the gap to the neighbours only matched the baseline (€270.2-270.3 a day vs €270.6 on 26 real days). The most profitable price given the forecast earned €273.3 (+€2.73 a day). The live Gemini run gave the same €273.31: the agent submitted the tool's price every time. |
| 4 | **Grading with G1 and G2**, fixed before we looked at their results | The tool picks prices with the model that scores them, which is marking its own homework. Results: G1 **+€2.34 a day** (better on 69 % of days), G2 **−€6.42** (better on 23 %), with and without Gemini. |
| 5 | **"Correct" now means profit**: a normal or hard case is correct if its price earns at least as much as the baseline's that day, at competitors' real next-day prices | The tool often moves against the trend on purpose (an expensive station cuts while rivals are flat; a cheap one rises while they fall). Its direction score is 31 %, with or without Gemini, vs 62 % for v1. |

Component A, the review rule, the guardrails, the monitoring and the drift demo did not change.

## Evaluation

### Components

**Component A: competitor-move forecaster** (`forecaster-random-forest-v2`). Target: the move of the 5 nearest competitors' mean price from today to tomorrow (up > +0.5 c, down < −0.5 c, else flat). We chose the model by rolling-origin validation (for each of Jun-Sep 2026, train on everything before, validate on that month, average macro F1), refit it up to 30 Sep and tested it once on 1 Oct - 28 Nov 2026 (1,180 station-days: 516 down, 579 flat, 85 up). The test spans two months because November alone has no "up" day. Source: `eval/model_comparison.csv`, `eval/model_metrics.json`.

| Model | Validation macro F1 (mean of 4 months) | Test macro F1 | Test accuracy |
|---|---|---|---|
| Baseline: tomorrow = today (always flat) | 0.245 | 0.219 | 0.491 |
| Baseline: competitors repeat today's move | 0.478 | **0.468** | 0.527 |
| Logistic regression (linear) | 0.401 | 0.364 | 0.481 |
| Gradient boosting (non-linear) | 0.418 | 0.340 | 0.446 |
| **Random forest (non-linear), chosen** | **0.478** | 0.459 | **0.550** |

The random forest only ties the naive rule on macro F1 and is slightly more accurate. By month: October macro F1 0.44 (accuracy 50 %), November 0.44 (61 %).

| Test, rows = truth | down | flat | up |
|---|---|---|---|
| **down** (516) | **284** | 134 | 98 |
| **flat** (579) | 118 | **341** | 120 |
| **up** (85) | 1 | 60 | **24** |

It catches 55 % of drops and 28 % of rises, but 218 of its 242 "up" calls are wrong. Accuracy rises with confidence, though not steadily:

| Confidence | < 0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 | 0.7-0.8 |
|---|---|---|---|---|---|
| Test rows | 167 | 591 | 264 | 126 | 32 |
| Accuracy | 45 % | 47 % | 61 % | 91 % | 66 % |

Top features: Brent changes over 1, 3, 7 and 14 days, day of week, the area's price change today, and how far the competitors' spread over Brent is from its 28-day mean.

**How we got to v2** (`scripts/experiments.py` → `eval/experiments.csv`, `scripts/compare_test.py`). v1 (data from Nov 2025, `min_samples_leaf=10`, tested on November only) scored macro F1 0.587. However, we realized November had no rises and v1 never predicted one; on October's 85 rises it caught 3 %. We tried six changes on the Jun-Sep validation months (mean of 5 seeds where shown; seeds alone move the score by about ±0.015):

| Change (validation, Jun-Sep 2026) | Macro F1 | Kept? |
|---|---|---|
| v1 recipe (Nov 2025 on, 20 stations) | 0.48 (5 seeds) | |
| + price history since Jan 2024 (2.5× the rows, more periods of rising prices) | **0.52** (5 seeds) | yes |
| + the 18 other stations inside the M-30 as extra training rows | 0.52 (5 seeds) | no: no gain over the history alone |
| + delayed Brent (Brent change 7-14 and 14-21 days ago, since competitors last moved) | 0.50 (5 seeds) | no |
| Decision cut-offs for "down"/"up" (tuned on the other validation months) | 0.49 | no: the best cut-off differs month to month |
| Probability calibration (sigmoid) | 0.40 (log loss 0.78 vs 0.88) | no: honest probabilities, but it almost stops predicting drops |
| Random-forest settings (`min_samples_leaf` 5-40, `max_features` sqrt / 0.5) | 0.42-0.53 | `min_samples_leaf=20`, see below |

| Oct-Nov test, trained up to 30 Sep (5 seeds) | Macro F1 | Drops caught | Rises caught |
|---|---|---|---|
| v1 recipe | 0.39 | 40 % | 3 % |
| History since 2024, leaf 10 | 0.43 | 42 % | 21 % |
| History since 2024, leaf 20 | **0.46** | 55 % | 31 % |
| Naive "repeat today's move" | 0.47 | 56 % | 32 % |

**Disclosure:** on validation, leaf 20 scores slightly below leaf 10 (0.49 vs 0.51) but catches far more drops (recall 0.62 vs 0.47), the model's known weakness. We had already seen the test results when we chose leaf 20, and November was looked at while building v1, so for that choice the test is not fully untouched.

**Component B: pricing agent** (29 in-scope cases, `eval/summary.json → component_b`):

| Structured output | Called all 3 fact tools | Called `get_best_price` | Mean function calls (incl. submission) | Price broke a rule (guardrail needed) | Asked for review itself |
|---|---|---|---|---|---|
| 100 % | 100 % | 100 % | 5.0 | 0 % | 0 % |

### End to end

`eval/cases.csv` holds 33 cases built by `scripts/make_eval_sets.py` from real November 2026 days (inside the test period), chosen only from the data, never from the product's outputs:

| Kind | Cases | What |
|---|---|---|
| normal | 16 | random station-days without a Brent shock |
| hard | 7 | the month's biggest synchronised drops, a day Brent rose while competitors kept falling, a split day, the only low-cost station |
| review | 6 | the three real Brent shocks of 3-5 Nov; simulated Brent +25 %, all prices +12 c, a crash |
| out_of_scope | 4 | a station outside our 20, a date without data, Diesel, a non-pricing question |

Examples: `c13`, normal, `4352 2026-11-19`, expected `profit >= baseline; routing=auto` (competitors fell 1.5 c next day), baseline → 1.679. `c28`, review, `{"station": "4527", "date": "2026-11-24", "price_bump": 0.12}`, expected `routing=send_to_manager`.

Correct means: out_of_scope → refused; review → sent to the manager; normal and hard → the price earns at least as much SIMULATED profit as the baseline's that day, and normal cases are not sent to review. The check is repeated under G1 and G2.

| Kind | Cases | Sent to review | Correct (main model) | Correct (G1) | Correct (G2) |
|---|---|---|---|---|---|
| normal | 16 | 63 % | 38 % (6/16) | 31 % (5/16) | 19 % (3/16) |
| hard | 7 | 71 % | 100 % (7/7) | 71 % (5/7) | 57 % (4/7) |
| review | 6 | 100 % | 100 % | 100 % | 100 % |
| out_of_scope | 4 | 0 % (refused) | 100 % | 100 % | 100 % |
| **all** | 33 | | **70 %** (23/33) | 61 % (20/33) | 52 % (17/33) |

v1 scored 55 % on the same cases under the old definition (price moved the way competitors did).

**Against the baseline** (26 real days; shocked inputs have no real "tomorrow"). SIMULATED gross profit per station per day, in €, with both product and baseline held to the cost floor and ±5 c a day:

| Demand model used to grade | Product v2 (maximise profit) | Product v1 (follow the market) | Baseline: match cheapest if cheaper | Keep today's price |
|---|---|---|---|---|
| Main (logit pool; the model the tool uses) | **273.31** | 269.11 | 270.58 | 268.30 |
| G1: drivers compare with the average | **275.39** | 271.05 | 273.05 | 269.96 |
| G2: drivers look for the cheapest | 232.01 | 229.87 | **238.42** | 227.13 |
| Price moved the way competitors did | 31 % | **62 %** | 42 % | n/a |

| v2 vs baseline, per station per day | Difference | Days product earns more | Days it earns less |
|---|---|---|---|
| Main model | **+€2.73** (+€996 a year) | 85 % | 0 % |
| G1 | +€2.34 | 69 % | 15 % |
| G2 | −€6.42 | 23 % | 62 % |
| v1, main model | −€1.47 (−€537 a year) | | |

The main model figure validates the product, since the tool optimises that model. G1 and G2 are the fairer test, and they disagree. The gain holds if drivers compare a station with the area's average (G1). If they head for the cheapest pump (G2), the tool's price rises lose more customers than they earn and "match the cheapest" wins. The €996 a year is an upper estimate under our own assumptions, small next to a station's turnover, and the product's value hinges on a question our data cannot answer.

**LLM judge.** Rubric (`components/judge.py`): good only if it matches the final price and routing, every number is in the facts the agent had, it gives at least one real reason, and a manager can act on it in seconds.

| Check | Result |
|---|---|
| First run (judge without tool outputs) | **17/29** good (v1: 28/29) |
| After giving it the agent's tool outputs (`evaluate.py`) | **27/29** good (93 %) |
| Planted contradictory, invented sentence | caught **10/10** |
| Agreement with our 29 labels (`eval/human_labels.csv`) | **72 %** (21/29), Cohen's kappa **0.10** |

The first run's "bad" labels were mostly the judge's fault. Without the `get_best_price` output and the rules, it called tool numbers invented (c05, c06, c09, c14, c20, c26), deliberate rises in a falling market contradictions (c10, c17), and read the forecast as about our own price (c13, c18, c22, c23).

Against our labels it is too lenient: of the 8 we rated bad, it called 7 good (c07, c13, c17, c18, c19, c21, c24); the opposite case is c01. It misses subtle errors: "we set the price" when the case went to the manager (c07, c24), a down forecast given as the reason for a 5-cent raise instead of the real driver, being far below competitors (c17, c21), and an invented "expected profit" (c18). With kappa 0.10, barely above chance, 93 % is an upper bound; our own count is 72 %.

### Cost and latency

We used a free Gemini API key, so the real cost was €0. At paid-tier prices a request would use about 4,342 tokens and cost €0.0015 (€0.87 a month for all 20 stations). A request takes about 2 s for the agent and 2.6 s end to end on Render (~25 s for the first request after the app wakes up).

## Operations

**Logged per request** (`logbook.py`): input summary (station, date, shocks), the 5 drift features, both components' outputs (forecast and probabilities; agent price, final price, routing, review reasons, explanation, tools called, tokens, agent latency, model), versions (`forecaster-random-forest-v2`, `gemini-3.5-flash-lite|prompt-v2|style-<style>`), review flag, latency, tokens, cost, and the bandit's choice and draws. 👍/👎 go in a separate table.

**Quality signals** (Monitoring tab, per hour): share sent to the manager, share 👎 of rated requests, mean forecast confidence, and a table of review reasons.

**Drift check.** PSI of 5 features (Brent change over 3 days, the area's price change today, the station's own change today, its gap to the competitors' mean, forecast confidence) against `monitoring/reference_features.csv`: 40 calm, normal November station-days, none of them test cases, from a month the forecaster never trained on (days from its training months inflate confidence, so normal traffic looks like drift). Prices move in whole cents, so unseen values now go to the nearest reference value's bin, not the template's "other" bin, which had made −0.8 c look like drift.

**Alert rule.** A feature alerts when its PSI is above 0.25 and above 3× the PSI expected by chance for the sample sizes. With the template's 2×, Brent and area changes (identical for every station on a day, so samples come in clumps) fired on about a quarter of normal windows. False alarms on 300 random windows of normal November traffic (460 station-days not in the reference, `eval/summary.json → drift_false_alarms`):

| Window | False-alarm rate |
|---|---|
| 16 random requests | 64 % |
| 16 requests on 16 different days (like the drift demo) | 40 % |
| **50 requests (the live minimum)** | **10.7 %** |
| 100 requests | 3.3 % |

With v1 the 50-request rate was 3.7 %; v2's confidence varies more between requests. We keep the minimum at 50 requests (about 1 false alarm in 9 windows). 100 would cut that to 1 in 30, but the alert would react later. A 👎 alert fires when more than 40 % of the last rated requests (at least 50) are 👎.

**Drift demo** (`main.py drift-demo`): 12 simulated oil-shock days (Brent +18-30 % in 3 days, all pump prices +6-15 c). The alert stays quiet on the normal cases and fires on 4 of 5 features for the shifted ones.

| Feature | PSI, 16 normal cases | PSI, 12 shifted | Threshold (normal / shifted) |
|---|---|---|---|
| brent_chg_3d | 0.27 | **7.37** | 1.05 / 1.30 |
| area_chg_1d | 0.16 | **7.37** | |
| own_chg_1d | 0.11 | **4.60** | |
| gap_comp_mean | 0.06 | 0.12 | |
| confidence | 0.22 | **5.75** | |

## Failures

A failure is a normal or hard case where the product earned less than the baseline (main model), or a normal case sent to review. 10 of 33 failed, all normal, all for one cause:

| Cause | Where | Cases |
|---|---|---|
| The forecast's confidence was below 0.5, so a normal case went to the manager. In all 10 the price itself earned at least as much as the baseline (more in 9, the same in c16). | review rule on A's confidence | 10: c01, c03, c04, c06, c07, c08, c09, c10, c12, c16 |
| The agent departed from `get_best_price` | B | none: in all 29 in-scope cases the agent submitted the tool's price |
| The product earned less than the baseline (main model) | | none of the 23 normal and hard cases (more on 20, the same on c11, c14, c16) |
| Wrong forecast: "flat" when competitors fell (c03, c04, c09, c19), "down" when flat (c06), "up" when flat (c07, c22) or falling (c13, c20, c23) | A | 10, none losing money: the tool shifts expected competitor prices by 1.5 c × (P(up) − P(down)), under 1.5 c. Five (c03, c04, c06, c07, c09) are also review failures above. |
| Lost to the baseline under G1 | | 4: c08, c15, c18, c21 |
| Lost to the baseline under G2 | | 15: c01-c10, c12, c15, c20, c22, c23. In 8 (c03, c04, c07, c09, c10, c20, c22, c23) the product raised its price while the baseline kept or cut it, and G2 punishes any price above the cheapest. |

**What we would fix first: the review rule.** It causes all 10 failures, and in every one the price was at least as good as the baseline's. It judges the forecast's confidence, but the price comes from the profit tool, where a low-confidence forecast barely moves the result. We would instead send a case to review when the best price changes a lot across the likely forecasts. Second, the explanations: our labels show they often skip the real reason for a move (the gap to the neighbours), so the prompt should require it.

## Decision

**Go with conditions:** a pilot at one or two of our 20 stations.

| Condition | Detail |
|---|---|
| Keep the review rule for the pilot | below 0.5 confidence or Brent > 10 % in 3 days goes to the manager: about 0.7 cases a day per station |
| Record real daily litres | shows whether drivers behave like G1 or G2 and measures their price sensitivity directly |
| Stop, or switch back to "match the cheapest" | if sales fall sharply after price rises (G2-like) or real profit trails the baseline over the pilot |
| Fix the explanation gaps first | before managers rely on the text |

Evidence:
- Review rule (unchanged with v2): confidence < 0.5, Brent moved > 10 % in 3 days, the agent's price broke a rule, the agent asked, or the agent was unavailable. On all 560 November station-days the deterministic part flags 71 % (61 % low confidence, 11 % Brent shock): about 0.7 cases a day for one station, 14 for all 20 (v1: 40 %).
- Review load by threshold on the Oct-Nov test (computed after the threshold was set, which was not changed because of it):

  | Confidence threshold | Sent to review | Per day, 20 stations | Accuracy, sent automatically | Accuracy, sent to review |
  |---|---|---|---|---|
  | 0.40 | 26 % | 5.2 | 59 % | 45 % |
  | 0.45 | 55 % | 11.0 | 64 % | 48 % |
  | **0.50 (used)** | **71 %** | **14.2** | **74 %** | 47 % |
  | 0.55 | 78 % | 15.7 | 79 % | 48 % |

- The rule sorts cases well: forecasts sent to the manager are right about as often as a coin flip (45-48 %), those sent automatically 74 %. One manager reviews under one case a day, less work than today's evening check of nearby prices.
- Component A ties the naive rule (macro F1 0.46 vs 0.47).
- SIMULATED profit v2 vs baseline: +€2.73 a day (main), +€2.34 (G1), −€6.42 (G2), the same with or without Gemini; v1 −€1.47.
- All 6 review and all 4 out-of-scope cases were handled correctly.

## Bonus: reinforcement learning

**The loop.** For every request, `components/bandit.py` picks the explanation style from three arms (`plain`, `numbers_first`, `action_first`; prompts in `components/agent.py → STYLES`) by Thompson sampling and logs it in `versions.component_b`. A 👍 (reward 1) or 👎 (reward 0) in the App tab goes to the feedback log. The bandit re-reads the logs right after a click (otherwise every 30 s), updates each arm's Beta posterior and draws the next style from it, so the explanation the manager sees changes. The Monitoring tab shows each arm's simulated and real evidence, posterior mean and requests served.

**Reward.** 👍/👎 on the whole recommendation, read as "was the explanation useful". It arrives seconds after the answer, or never; unrated requests give no reward. It can reward the wrong thing: a manager may 👍 the *price*, crediting a style for a decision it did not make; short, confident text can feel more useful than careful text that admits uncertainty; and `numbers_first` may win for numbers that look impressive rather than correct. The judge's "every number from the facts" check guards against the last one only in evaluation, not live.

**Exploration.** Thompson sampling explores in proportion to each arm's remaining uncertainty, needs no tuning parameter (unlike ε) and works with little feedback. Exploring changes only the explanation, never the price or routing. Its cost is small: a manager sometimes gets the currently worse style, which may take a few seconds longer to read or put the main reason later, and this shrinks as weaker arms are drawn less.

**Simulated vs real.** SIMULATED warm-up (`scripts/bandit_warmup.py`, `monitoring/bandit_prior.json`): the agent explained 6 reference cases in each style and the LLM judge labelled them (plain 6/6 good, numbers_first 5/6, action_first 6/6); each verdict counts as half a real vote. It ran with the first version (forecaster v1, prompt v1, and the judge before it saw the agent's tool outputs); the styles only change wording, so we kept it. REAL: every 👍/👎 in the app's logs. Exported from the live app on 1 Dec (`main.py export-logs`): 94 requests, 67 of them rated (71 %), all rated ones with prompt v2. The ratings come from our own team using the live app on 1 Dec, not from real station managers.

| Style | Simulated good / bad | Real 👍 / 👎 | Posterior mean | Requests served |
|---|---|---|---|---|
| plain | 6 / 0 | 19 / 8 | **0.72** | 34 |
| action_first | 6 / 0 | 19 / 11 | 0.66 | 44 |
| numbers_first | 5 / 1 | 6 / 4 | 0.63 | 16 |

Real votes (67) now outweigh the simulated warm-up (8.5 pseudo-votes). `plain` leads but is not settled (best in 56 % of posterior draws). The loop shows in the logs: `plain` was served in 10 of the first 32 requests and 15 of the last 31, while `action_first` went from 16 to 10.

**Risks.**

| Risk | What could go wrong |
|---|---|
| Feedback loop | the style shown most collects the most votes; if early votes favour one arm by chance, the others get few chances to recover |
| Who gives feedback | few requests are rated, mostly by our team while testing, not real managers; people rate when surprised or annoyed, so ratings are skewed, and unrated requests teach nothing |
| Calibration | the prior counts judge verdicts at half weight, but the judge agreed with us on only 72 % (kappa 0.10) and was more lenient; its warm-up rates all styles almost equal (5-6 of 6), so early real votes matter more than the prior suggests, and posterior means are not calibrated probabilities that a manager finds the text useful |

## How to run it

See SETUP.md, section "This project". Only `GEMINI_API_KEY` is needed; nothing needs downloading. `uv run python check.py` takes about a minute (the drift demo's agent answers are cached in `cache/agent_cache.json`; the test request calls Gemini live).

## AI use

We used Claude (Anthropic), through Claude Code, as a coding assistant. Claude wrote all of the code in this repository: the data scripts, Component A's training and experiments, the Gemini agent and its tools, the guardrails, the evaluation harness, the monitoring and drift check, the bandit and the app. It also suggested the random forest for Component A, which we kept after comparing it with the other models on the validation months. 

The business case is ours: the user, the decision, the baselines, the success metrics and the values. So are the decisions we took throughout the project: moving from following the market to maximising profit, the demand scenarios used to check the results, the daily price limit, the review rule, the drift threshold, the test cases, our own labels for the LLM judge, and the analysis and final decision in this report. We reviewed what Claude produced and checked the numbers against the evaluation outputs.
