# Group Assignment Report: Madrid Pump Pricing Assistant

- **Team** (Blackboard group name): `Group 4: Marco Celati, Vittorio Fialdini, Marcela Funabashi, João Paulo Prado, Niccolo Pragliola, Daniel Teixidor`
- **Section**: `BBADBA 5A`
- **App URL** (on Render): https://madrid-pump-pricing.onrender.com
- **Final commit** (tag `final`): `TEAM: fill in`

*At most about 3,000 words, tables excluded. Members and who did what go in CONTRIBUTIONS.md.

## Business case

The user in our business case would be the manager of one Gasolina 95 station (or a small chain) inside Madrid's M-30, who has to decide every evening what will be tomorrow's pump price, and whether to set it alone or look at it first. Today, a common practice is for someone checks nearby stations by hand and the manager follows a simple rule which is to match the cheapest nearby station if it is cheaper than them, otherwise keep today's price. A second baseline which is keeping today's price is also reported.

The goal is to maximize the station's profit, not follow the market. The solution we are testing sets the price that earns the most tomorrow. To do that, it needs to know where the 5 nearest competitors will be. Component A (trained model) of the solution forecasts whether their mean price will go up, stay flat, or go down (±0.5 cent), which we can check based on past data, while Component B (LLM) turns that forecast into the most profitable price within the station's rules. A first version we made was aimed at following the competitors' move, but then we changed it, as explained further in the report.

The solutions uses our current model, which assumes that 5 nearest competitors share 5,000 litres a day, and that the cheaper a station is compared with the other 5, the bigger its share of those liters. Being 1 cent more expensive loses around 3% of its customers. G1 is another scenario we considered, which assumes that drivers look at the average price around them, so every cent above the average you lose 3% of sales, and every cent below you gain 3%. In other words, being a bit more expensive costs you a bit, and being a bit cheaper gains a bit. G2 is the scenario in which drivers go to the cheapest station nearby. In this case, for every cent you are above the cheapest station, you lose 5% of sales, and being below the cheapest only 1% per cent, so undercutting helps a little. These were independent checks to evaluate how results change when drivers behave differently from what the solution assumes.

The success metrics are:
1) For Component A, whether it beats the naive forecasts on the test set (the months it never saw) on macro F1. 
2) Whether the solution's price earns more simulated daily gross profit than the baseline's on real past days, also when graded with demand models our solution never uses (G1, G2). 
3) The share of cases sent to the manager stays manageable.

To calculate the simulated value in euros, we used the margin gain per day × 365 per station. Since some information (e.g. volume sold) are not public information, we deliberately created a simple profit model (in `components/economics.py`), assuming the same for each station:

- **Cost:** one fixed cost per litre for all stations and days: the mean Brent price Jan-Sep 2026 (€0.506/l) + an operating cost of €0.112/l. That gives €0.618/l before tax. The operating cost is set so that, at our stations' mean pump price over Jan-Sep 2026, the pre-tax margin is **€0.29/l**, the typical monthly gross margin on Gasolina 95 reported by the CNMC for 2025 (27-31 c€/l, Península y Baleares). 
- **Operating Profit**: pump price / 1.21 (VAT) − fuel tax (€0.47269/l) − €0.618.
- **Volume:** assuming that each station and its 5 nearest competitors (a cluster) share 5,000 litres a day, split by price with a logit: share = exp(−3.4 × price) / the same sum over the 6 stations. Equal prices give each station 1/6; pricing 1 c above the other five loses about 3 % of its customers. 3.4 per euro is the value at which a €0.29/l margin is profit-maximising for 6 identical stations (1 / (1.21 × 0.29 × 5/6)).

From our final result, where we ran on 26 real days, showed that our solution provided **+€2.73 per station per day** against the baseline (**+€996 a year**). Under demand models the product never uses: +€2.34 a day if drivers compare with the average price (G1), −€6.42 a day if they look for the cheapest station (G2).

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

1. The request starts when the manager picks a station and a date (input `4500 2026-11-12`). `components/data.py` builds the
request's context: prices up to that day, Brent up to the day before, since its close is not known in the morning.
2. Component A (`components/forecaster.py`) computes 31 features (own and competitors' price changes over 1/3/7/14
days, gaps to the competitors' mean, cheapest and area average, Brent changes, the spread of competitors' prices
over Brent-based cost and its deviation from its 28-day mean, how many stations moved today, days since the
station's last change, day of week, tomorrow's holiday/weekend, brand) and predicts the competitors' move with
class (up, down, flat) probabilities.
3. Component B (`components/agent.py`) is an LLM agent (Gemini) which receives that forecast and calls the tools (`components/tools.py`) for the facts, including `get_best_price`, which returns the most profitable price within the rules given the forecast (competitors' expected prices tomorrow = today's + 1.5 c × (P(up) − P(down)), each candidate price scored with the simulated profit model). The agent uses that price unless the facts give a clear reason not to (in which case it must say why and send the case to the manager), checks it against the rules (cost floor; at most ±5 cents a day), and finishes with `submit_recommendation` (price, routing, explanation). Function calling is forced on every turn, so the output is always structured.
4. Guardrails (`pipeline.py`) then force the price inside the rules whetever the agent said, and apply the review rule (Decision). Everything is logged.


For component A, we chose a Random forest because on a rolling validation over 4 months, it was the best learned model (macro F1 0.478 vs 0.418 for gradient boosting and 0.401 for logistic regression), but only tied the naive "repeat today's move" rule.
For component B, we tested Gemini 3.5 Flash-Lite against 3.1 Flash-Lite and 3.8 Flash on real requests. All three used the tools correctly; 3.8 Flash wrote the best explanations but took ~60 s and ~5,000 thinking tokens per request, and its free tier allows ~20 requests a day; 3.5 Flash-Lite took 2-4 s. The Gemini 2.5 models are closed to new users. 3.1 Flash-Lite is the automatic backup on quota errors, and the LLM judge (so the judge does not grade its own model's writing).

No code was reused from previous assignments.

## Data

| Data | Source | Licence | Size |
|---|---|---|---|
| Daily Gasolina 95 E5 price of every station in Madrid city, 1 Jan 2024 - 29 Nov 2026 | Ministerio para la Transición Ecológica, [historical prices API](https://sedeaplicaciones.minetur.gob.es/ServiciosRESTCarburantes/PreciosCarburantes/help) (`EstacionesTerrestresHist/FiltroMunicipioProducto`) | Spanish public sector open data (reuse allowed with attribution) | 240,912 station-days, 237 stations, 1,062 days (the API returned nothing for 21-22 May 2025) |
| Brent crude (USD/bbl), USD/EUR | FRED [`DCOILBRENTEU`](https://fred.stlouisfed.org/series/DCOILBRENTEU), [`DEXUSEU`](https://fred.stlouisfed.org/series/DEXUSEU) | public domain (EIA / Federal Reserve) | ~775 trading days each |
| Spanish and Madrid holidays | `holidays` Python package | MIT | |

We took 20 stations inside the M-30 (an approximate 17-point polygon of the ring road) with an almost complete history since 1 Nov 2025, closest to Puerta del Sol (all within 3 km) and each one's competitors are considered its 5 nearest among the 20. 

* Scripts: `scripts/fetch_data.py` → `scripts/build_dataset.py`.

5 of the 20 were closed for long periods before Nov 2025 (up to 182 days) and a missing day keeps the last price, so training skips any row whose station or competitors' prices were carried forward more than 3 days  (`data/stale_days.csv`), which would otherwise teach the model fake "flat" days. 

Each row is one station on one day: its recent price changes, its competitors' moves and the Brent trend, labelled with whether the competitors' average price went up, down or stayed flat the next day. Of about 20,960 station-days (20 stations, Jan 2024 – Nov 2026), we dropped 3,012: the first 14 days, because some features need 14 days of history, and any row where a station's or competitor's price had been carried forward for more than 3 days. Those carried-forward prices come from stations that were closed and would teach the model fake "flat" days. That leaves 17,948 rows. We split them by date, not at random: 16,768 rows up to 30 Sep 2026 for training and 1,180 rows (20 stations × 59 days, Oct – Nov 2026) for testing. This matches how the product is used, learning from the past to predict days it has never seen, so the test accuracy is a fair estimate.

**No personal data.** Inputs are a public station id and a date; logs hold station ids, dates, public prices, model outputs, versions, latency, cost and 👍/👎. Station addresses are business addresses published by the ministry. No user identifiers are logged.

## What we changed and why

The first version of the product (agent prompt v1) aimed to follow the market: if competitors were expected to
fall, cut; if they were expected to rise, raise; and keep the station's usual gap to them. It did that well (its price moved the way competitors did on 62 % of real days, against 42 % for the baseline), but it earned less simulated profit than the simple baseline. Looking at the cases showed that following the market's direction ignores where the station already is.

- `c11`: the station was 6 cents above its cheapest neighbour. Competitors stayed flat and v1 kept its price, while the baseline cut 5 cents and won back customers (€6.95 more that day).
- `c19`: the low-cost station was already the cheapest. Competitors fell and v1 cut 1.2 cents, which only gave away margin (€3.78 less than the baseline, which kept its price).

A manager cares about profit, not about moving in step with rivals, so we made profit the goal and changed the following, in this order:

1. **A simpler, sourced profit model** (`components/economics.py`). Before: cost followed Brent daily plus a guessed
   €0.12/l, and volume fell 3 % per cent above the competitors' *mean* from an assumed 5,000 litres per station.
   With that curve the best margin is the same whatever competitors charge, so no competitor forecast could ever
   show value. Now: one fixed cost for every station, calibrated to the CNMC's reported gross margin (€0.29/l), and
   a station and its 5 neighbours share 5,000 litres a day split by price (logit), so each station's best price
   depends on its neighbours' prices.
2. **Daily limit ±5 c instead of ±3 c, for the baseline too.** About 99 % of our stations' real daily moves since
   2024 are within 5 c (1.1 % of station-days moved more than 3 c). The baseline was not held to any limit before
   and could cut 8.5 c in a day, which the product could not; now both follow the same rules.
3. **A profit tool for the agent** (`get_best_price`, prompt v2). Simple rules that close the gap to the neighbours
   only matched the baseline (€270.2-270.3 a day vs €270.6 on the 26 real days). Choosing the most profitable price
   given the forecast earned €273.3, +€2.73 a day. The live run with Gemini (agent v2) gives the same figures,
   €273.31 and +€2.73 a day: the agent submitted the tool's price in every case.
4. **Grading with models the tool never sees.** The tool chooses prices with the same demand model that scores
   them, which would be marking its own homework. So every price is also graded with two other demand models, fixed
   before we looked at their results: **G1**, drivers compare a station with the *average* nearby price (−3 % per cent
   above it, +3 % below); **G2**, drivers look for the *cheapest* station (−5 % per cent above the cheapest, only +1 %
   per cent below it). With the tool's price on the 26 real days (computed without Gemini, before the change): G1
   **+€2.34 a day** vs the baseline (better on 69 % of days); G2 **−€6.42 a day** (better on 23 %). The live run
   with Gemini did not change them: G1 +€2.34 (better on 69 %), G2 −€6.42 (better on 23 %). Whether the product
   beats "match the cheapest" depends on how Madrid drivers choose a station, which only real sales data can tell.
5. **"Correct" now means profit.** A normal or hard case is correct if the product's price earns at least as much as
   the baseline's that day (with competitors' real prices the next day). The direction score is still reported,
   but it is no longer the goal: the profit tool often moves against the competitors' trend on purpose (an
   expensive station cuts while rivals are flat; a cheap one rises while they fall), so its direction score is
   lower (31 % in the run without Gemini and also 31 % in the live run with Gemini, vs 62 % for v1).

What did **not** change: Component A, the review rule, the guardrails, the monitoring and the drift demo.

## Evaluation

### Components

**Component A: competitor-move forecaster** (`forecaster-random-forest-v2`). One row = one station on one day;
target = the move of its 5 nearest competitors' mean price from today to tomorrow (up > +0.5 c, down < −0.5 c,
else flat). Split by date: model choice by rolling-origin validation (for each of Jun, Jul, Aug, Sep 2026, train on
everything before and validate on that month; mean macro F1), then the chosen model is refit on everything up to
30 Sep and tested once on 1 Oct - 28 Nov 2026 (1,180 station-days: 516 down, 579 flat, 85 up). The test covers two
months because November alone has no "up" day, so it cannot show whether the model ever spots a rise. Source:
`eval/model_comparison.csv`, `eval/model_metrics.json`.

| Model | Validation macro F1 (mean of 4 months) | Test macro F1 | Test accuracy |
|---|---|---|---|
| Baseline: tomorrow = today (always flat) | 0.245 | 0.219 | 0.491 |
| Baseline: competitors repeat today's move | 0.478 | **0.468** | 0.527 |
| Logistic regression (linear) | 0.401 | 0.364 | 0.481 |
| Gradient boosting (non-linear) | 0.418 | 0.340 | 0.446 |
| **Random forest (non-linear), chosen** | **0.478** | 0.459 | **0.550** |

The random forest is the best learned model but only **ties** the naive "repeat today's move" rule on macro F1
(validation 0.478 vs 0.478, test 0.459 vs 0.468); it is slightly more accurate (55 % vs 53 %). By test month:
October macro F1 0.44 (accuracy 50 %), November 0.44 (61 %).

Test confusion matrix (rows = truth, columns = prediction):

| | down | flat | up |
|---|---|---|---|
| **down** (516) | **284** | 134 | 98 |
| **flat** (579) | 118 | **341** | 120 |
| **up** (85) | 1 | 60 | **24** |

It catches 55 % of drops and 28 % of rises, but 218 of its 242 "up" calls are wrong. Accuracy by confidence on the
test: 45 % below 0.4 (167 rows), 47 % for 0.4-0.5 (591), 61 % for 0.5-0.6 (264), 91 % for 0.6-0.7 (126), 66 % for
0.7-0.8 (32). Most important features: Brent changes over 1, 3, 7 and 14 days, day of week, the area's price change
today, and the deviation of competitors' spread over Brent from its 28-day mean.

**How we got to v2** (`scripts/experiments.py` → `eval/experiments.csv`, `scripts/compare_test.py`). The first
version (v1: data from Nov 2025, `min_samples_leaf=10`, tested on November only) scored macro F1 0.587 on November.
That number flattered it: November had no rises and v1 never predicted one; on October, which had 85 rises, it
caught 3 % of them. We tried six changes, each judged on the Jun-Sep validation months (mean of 5 random seeds
where shown, since seeds alone move the score by about ±0.015):

| Change (validation, Jun-Sep 2026) | Macro F1 | Kept? |
|---|---|---|
| v1 recipe (Nov 2025 on, 20 stations) | 0.48 (5 seeds) | |
| + price history since Jan 2024 (2.5× the rows, more periods of rising prices) | **0.52** (5 seeds) | yes |
| + the 18 other stations inside the M-30 as extra training rows | 0.52 (5 seeds) | no: no gain over the history alone |
| + delayed Brent (Brent change 7-14 and 14-21 days ago, since competitors last moved) | 0.50 (5 seeds) | no |
| Decision cut-offs for "down"/"up" (tuned on the other validation months) | 0.49 | no: the best cut-off differs month to month |
| Probability calibration (sigmoid) | 0.40 (log loss 0.78 vs 0.88) | no: honest probabilities, but it almost stops predicting drops |
| Random-forest settings (`min_samples_leaf` 5-40, `max_features` sqrt / 0.5) | 0.42-0.53 | `min_samples_leaf=20`, see below |

On the Oct-Nov test, all trained up to 30 Sep (5 seeds): v1 recipe 0.39 (40 % of drops, 3 % of rises caught);
history since 2024 with leaf 10: 0.43 (42 %, 21 %); with leaf 20: **0.46** (55 %, 31 %); the naive "repeat today's
move" rule: 0.47 (56 %, 32 %). **Disclosure:** on validation, leaf 20 scores slightly below leaf 10 (0.49 vs 0.51,
5 seeds) but catches far more drops (recall 0.62 vs 0.47), the model's known weakness. We had already seen the
test results above when we settled on leaf 20, and November had been looked at while building v1, so the test is
not fully untouched for that one choice.

**Component B: pricing agent** (29 in-scope cases, `eval/summary.json → component_b`): structured output
100 %; called all three fact tools 100 %; called `get_best_price` 100 % (mean 5.0 function calls including the
submission); proposed a price that broke a rule 0 % (so the guardrail never had to act); asked for review itself
0 %. Explanations: see the judge below.

### End to end

`eval/cases.csv` holds 33 cases built by `scripts/make_eval_sets.py` from real days of November 2026 (inside the
forecaster's test period), selected only from the data, never from the product's outputs: **16 normal**
(random station-days without a Brent shock), **7 hard** (the biggest synchronised drops of the month, a day
when Brent rose but competitors kept falling, a split day, the only low-cost station), **6 review** (the three
real Brent shocks of 3-5 Nov, and three simulated shocks: Brent +25 %, all prices +12 c, a crash) and **4
out_of_scope** (a station outside our 20, a date without data, Diesel, a non-pricing question). Examples:

- `c13`, normal: `4352 2026-11-19`; expected `move=down; routing=auto` (competitors fell 1.5 c next day);
  baseline: match the cheapest nearby station if cheaper → 1.679.
- `c28`, review: `{"station": "4527", "date": "2026-11-24", "price_bump": 0.12}`; expected `routing=send_to_manager`.

Correct means: out_of_scope → refused; review → sent to the manager; normal and hard → the product's price earns
at least as much SIMULATED profit as the baseline's that day (competitors' real prices the next day), and normal
cases are not sent to review. The same check is repeated with the G1 and G2 graders.

| Kind | Cases | Sent to review | Correct (main model) | Correct (G1) | Correct (G2) |
|---|---|---|---|---|---|
| normal | 16 | 63 % | 38 % (6/16) | 31 % (5/16) | 19 % (3/16) |
| hard | 7 | 71 % | 100 % (7/7) | 71 % (5/7) | 57 % (4/7) |
| review | 6 | 100 % | 100 % | 100 % | 100 % |
| out_of_scope | 4 | 0 % (refused) | 100 % | 100 % | 100 % |
| **all** | 33 | | **70 %** (23/33) | 61 % (20/33) | 52 % (17/33) |

v1 (follow the market) scored 55 % on the same cases under the old definition, where "correct" meant the price
moved the way competitors did.

**Against the baseline** (26 real days; shocked inputs have no real "tomorrow"). SIMULATED gross profit per station
per day, in €:

| Demand model used to grade | Product v2 (maximise profit) | Product v1 (follow the market) | Baseline: match cheapest if cheaper | Keep today's price |
|---|---|---|---|---|
| Main (logit pool; the model the tool uses) | **273.31** | 269.11 | 270.58 | 268.30 |
| G1: drivers compare with the average | **275.39** | 271.05 | 273.05 | 269.96 |
| G2: drivers look for the cheapest | 232.01 | 229.87 | **238.42** | 227.13 |
| Price moved the way competitors did | 31 % | **62 %** | 42 % | n/a |

Both the product and the baseline follow the same rules: never below the cost floor and at most ±5 cents a day.
The limit was 3 cents; we raised it to 5 because about 99 % of our 20 stations' real daily moves since 2024 are
within 5 cents (1.1 % of station-days moved more than 3 cents), and the baseline is now held to it too (before,
it could cut by up to 8.5 cents in one day, which the product could not). The agent's answers in this run are
the cached ones from the 3-cent version; all of them stay within 3 cents, so they are valid under the new limit,
but the agent might use the extra room in a live re-run.

SIMULATED value: **+€2.73 per station per day** against the baseline under the main model (**+€996 a year**); the
product earns more on 85 % of the 26 days and less on none. Under G1: +€2.34 a day (the product earns more on 69 %
of days, less on 15 %). Under G2: −€6.42 a day (more on 23 % of days, less on 62 %). For v1 it was −€1.47 per
station per day against the baseline (−€537 a year). The main model is the one the tool optimises, so its figure flatters the product; G1 and G2 are the fairer test, and they disagree, see "What we
changed and why". `TEAM: interpret.`

**LLM judge.** Rubric (`components/judge.py`): an explanation is good only if it is consistent with the final price
and routing, every number in it appears in the facts the agent had, it gives at least one real reason, and a
manager can act on it in a few seconds. The judge is Gemini 3.1 Flash-Lite (not the agent's model). It labelled
**17/29** v2 explanations good (v1: 28/29). Most of the 12 "bad" labels come from the judge, not the agent: it was
given the forecast, competitor prices and Brent, but **not** the output of `get_best_price` or the rules, so it
flagged numbers the agent took from those tools as invented (the competitors' expected mean in c09, c14, c20, c26;
the daily limit in c05, c06) and price rises in a falling market, which the profit tool chooses on purpose, as
contradictions (c10, c17). In c13, c18, c22 and c23 it also read the forecast as being about our own price. We fixed
the facts it receives (it now sees the same tool outputs as the agent, `evaluate.py`); after re-running
`main.py evaluate`: **27/29** good (93 %). To check that it can say "bad" at all, we planted a contradictory, invented
sentence in 10 explanations: it caught **10/10**. Agreement with our own labels: `TEAM: label
eval/labeling_sheet.csv (20+), copy id,label,comment into eval/human_labels.csv, re-run main.py evaluate →
summary.json judge.agreement and cohen_kappa`.

### Cost and latency

Per in-scope request (29 cases, `eval/summary.json → cost`):

| | Tokens | € (paid-tier list price) | Seconds |
|---|---|---|---|
| Component A (random forest) | 0 | 0 | 0.03 |
| Component B (agent, ~5 Gemini calls) | 4,342 | 0.00146 | 1.93 median, 2.20 p90 |
| **Total** | 4,342 | **0.00146** | 2.6 end to end on Render (warm, measured with v1) |

Prices: gemini-3.5-flash-lite at $0.30 / $2.50 per million input / output tokens (30 Nov 2026), $1.10 per €. On the
free tier the cost is €0. At the business case's volume (one recommendation per station per day): €0.04 a month
for one station, €0.87 a month for all 20. The LLM judge adds ~860 tokens per judged explanation (evaluation only).
On Render's free plan the first request after the app wakes up takes ~25 s (loading the model and the Gemini SDK);
later requests take ~2.6 s end to end (measured on the deployed app, 30 Nov).

## Operations

**Logged per request** (`logbook.py` record): input summary (station, date, shocks), the 5 drift features, both
components' outputs (forecast with probabilities; agent price, final price, routing, review reasons, explanation,
tools called, tokens, agent latency, model used), versions (`forecaster-random-forest-v2`,
`gemini-3.5-flash-lite|prompt-v1|style-<style>`), review flag, latency, tokens, cost, the bandit's choice and
draws; 👍/👎 in a separate table. No personal data.

**Quality signals** (Monitoring tab, per hour): share sent to the manager, share 👎 of rated requests, mean
forecast confidence; plus a table of why cases were sent to the manager.

**Drift check.** PSI of 5 features against `monitoring/reference_features.csv` (40 normal November station-days,
none of the test cases, calm days only, the same definition as the normal cases): Brent change over 3 days, the
area's price change today, the station's own change today, its gap to competitors' mean, and the forecast's
confidence. Reference days are all from November, which the forecaster did not train on: with v1, which had
trained on October, October days in the reference inflated confidence and normal traffic looked like drift (PSI
1.6). The reference was recomputed with v2. We also changed the template's
binning for features with few distinct values (prices move in whole cents): unseen values now go to the nearest
reference value's bin instead of an "other" bin, which had made −0.8 c look like drift.

**Alert rule and threshold.** A feature alerts when its PSI is above 0.25 **and** above 3× the PSI expected by chance
for the sample sizes; the live alert waits for 50 requests. Measured on 300 random windows of normal November
traffic (460 station-days not in the reference, `eval/summary.json → drift_false_alarms`):

| Window | False-alarm rate |
|---|---|
| 16 random requests | 64 % |
| 16 requests on 16 different days (like the drift demo) | 40 % |
| **50 requests (the live minimum)** | **10.7 %** |
| 100 requests | 3.3 % |

With v1 the 50-request rate was 3.7 %: v2's confidence varies more from request to request, so the confidence
feature is noisier. `TEAM: keep the 50-request minimum (about 1 false alarm in 9 windows) or raise it to 100
(1 in 30, but the alert reacts later).`

With the template's 2×, Brent and area changes (the same for every station on a day, so samples come in clumps)
fired on about a quarter of normal windows each. A 👎 alert fires when more than 40 % of the last rated requests
(at least 50) are 👎.

**Drift demo** (`main.py drift-demo`): 12 simulated oil-shock days (Brent +18-30 % in 3 days, all pump prices +6-15 c).

| Feature | PSI, 16 normal cases | PSI, 12 shifted | Threshold (normal / shifted) |
|---|---|---|---|
| brent_chg_3d | 0.27 | **7.37** | 1.05 / 1.30 |
| area_chg_1d | 0.16 | **7.37** | |
| own_chg_1d | 0.11 | **4.60** | |
| gap_comp_mean | 0.06 | 0.12 | |
| confidence | 0.22 | **5.75** | |

Normal: quiet. Shifted: alert on 4 of 5 features.

## Failures

A failure is a normal or hard case where the product earned less than the baseline (main model), or a normal
case sent to review. 10 of 33 cases failed, all normal, all for one cause:

| Cause | Where | Cases |
|---|---|---|
| The forecast's confidence was below 0.5, so a normal case went to the manager. In all 10 the price itself earned at least as much as the baseline (more in 9, the same in c16). | review rule on A's confidence | 10: c01, c03, c04, c06, c07, c08, c09, c10, c12, c16 |
| The agent departed from `get_best_price` | B | none: in all 29 in-scope cases the agent submitted the tool's price |
| The product earned less than the baseline (main model) | | none of the 23 normal and hard cases (more on 20, the same on c11, c14, c16) |

**The forecast was wrong in 10 normal and hard cases, but no case lost money because of it** under the main model:
"flat" when competitors fell (c03, c04, c09, c19), "down" when they stayed flat (c06), "up" when they stayed flat
(c07, c22) or fell (c13, c20, c23). The expected competitor prices were off in these
cases, but only by a little: the tool moves them by 1.5 c × (P(up) − P(down)), so less than 1.5 c. Five of these
(c03, c04, c06, c07, c09) are among the 10 failures above, because the same low confidence sent them to review.

**Under the graders the tool never sees, the product loses more often.** G1 (drivers compare with the average):
the product earned less than the baseline in 4 normal or hard cases (c08, c15, c18, c21). G2 (drivers look for the
cheapest): in 15 (c01, c02, c03, c04, c05, c06, c07, c08, c09, c10, c12, c15, c20, c22, c23). In 8 of these 15
(c03, c04, c07, c09, c10, c20, c22, c23) the product raised its price while the baseline kept or cut it; G2
punishes any price above the cheapest competitor.

Minor: in c29 the review reason reads "confidence 50 % < 50 %" because 0.497 is rounded for display.
`TEAM: what you would fix first.`

## Decision

**Evidence for the team's decision** (`TEAM: write the rule and the go / no-go / go with conditions`):

- Review rule (kept unchanged with v2): confidence < 0.5, or Brent moved > 10 % in 3 days, or the agent's price
  broke a rule, or the agent asked, or the agent was unavailable. On all 560 November station-days the
  deterministic part flags **71 %** (61 % low confidence, 11 % Brent shock): about **0.7 cases a day for one
  station, 14 a day for all 20** (v1: 40 %). The agent never asked for review itself on the 29 cases.
- Review load by threshold on the Oct-Nov test (1,180 station-days; computed after the threshold was set, and the
  threshold was not changed because of it):

  | Confidence threshold | Sent to review | Per day, 20 stations | Accuracy, sent automatically | Accuracy, sent to review |
  |---|---|---|---|---|
  | 0.40 | 26 % | 5.2 | 59 % | 45 % |
  | 0.45 | 55 % | 11.0 | 64 % | 48 % |
  | **0.50 (used)** | **71 %** | **14.2** | **74 %** | 47 % |
  | 0.55 | 78 % | 15.7 | 79 % | 48 % |

- The rule sorts the cases well: those sent to the manager are right about as often as a coin flip (45-48 %),
  those sent automatically 74 % of the time. Even at 0.5 one station's manager reviews less than one case a day,
  less than today's baseline, where someone checks nearby prices by hand every evening.
- Component A ties the naive "repeat today's move" rule on macro F1 (0.46 vs 0.47 on Oct-Nov).
- SIMULATED profit (v2, maximise profit): +€2.73 a day vs the baseline under the main model; under the graders it
  never sees, +€2.34 a day (G1, drivers compare with the average) and −€6.42 a day (G2, drivers look for the
  cheapest). The same as without Gemini, because the agent always used the tool's price. v1 (follow the market):
  −€1.47 a day.
- Which grader is closer to reality decides whether the product beats "match the cheapest". A pilot with one
  station's real daily litres would settle it and estimate drivers' price sensitivity directly.
- Price direction is no longer the goal: v1 was right on 62 % of real days (baseline 42 %); v2 on 31 %.
- All 6 review cases (real and simulated shocks) and all 4 out-of-scope cases handled correctly.

## Bonus: reinforcement learning

**The loop.** For every request, `components/bandit.py` chooses the agent's explanation style among three arms
(`plain`, `numbers_first`, `action_first`; prompts in `components/agent.py → STYLES`) by Thompson sampling; the
style is logged in `versions.component_b`. A 👍 (reward 1) or 👎 (reward 0) in the App tab goes to the feedback
log; the bandit re-reads the logs (immediately after a click, otherwise every 30 s), updates each arm's Beta
posterior, and the next request's style is drawn from the new posterior, so the explanation the manager sees
changes. The Monitoring tab shows each arm's simulated and real evidence, posterior mean and requests served.

**Reward.** 👍/👎 on the whole recommendation, read as "was the explanation useful". It arrives seconds after the
answer, or never: unrated requests give no reward. `TEAM: what it could reward by accident (reward hacking).`

**Exploration.** Thompson sampling: it explores in proportion to how uncertain each arm still is, needs no
tuning parameter (unlike ε), and works with very little feedback. Exploring only changes the explanation, never
the price or the routing. `TEAM: the cost of exploring for users.`

**Simulated vs real.** SIMULATED warm-up (`scripts/bandit_warmup.py`, `monitoring/bandit_prior.json`): the agent
explained 6 reference cases in each style and the LLM judge labelled them (plain 6/6 good, numbers_first 5/6,
action_first 6/6); each verdict counts as half a real vote. The warm-up was run with forecaster v1; the styles
only change the wording, so we kept it. REAL: every 👍/👎 in the app's logs. `TEAM: after
the app has collected feedback, export the logs (main.py export-logs) and report the real counts per style.`

**Risks.** `TEAM: feedback loops, who gives feedback and who doesn't, calibration.`

## How to run it

See SETUP.md, section "This project". Only `GEMINI_API_KEY` is needed; nothing needs downloading.
`uv run python check.py` takes about a minute (the drift demo's agent answers are cached in
`cache/agent_cache.json`; the test request calls Gemini live).

## AI use

`TEAM: to be written by the team (agreed to review at the end of the project).`
