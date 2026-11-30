# Group Assignment Report: Madrid Pump Pricing Assistant

- **Team** (Blackboard group name): `TEAM: fill in`
- **Section**: `TEAM: BBADBA 5A | BBADBA 5B | PPLEDBA 5A`
- **App URL** (on Render): https://madrid-pump-pricing.onrender.com
- **Final commit** (tag `final`): `TEAM: fill in`

*At most about 3,000 words, tables excluded. Members and who did what go in CONTRIBUTIONS.md.*

> Sections marked **TEAM** hold the team's own analysis and decisions. Numbers come from `eval/summary.json`,
> `eval/model_metrics.json` and `eval/results.csv`, produced by `uv run python main.py evaluate`.

## Business case

**User.** The manager of one Gasolina 95 station (or a small chain) inside Madrid's M-30.

**Decision.** Every evening: tomorrow's pump price, and whether to set it alone or look at it first.

**Today (baseline).** Someone checks the nearby stations by hand and the manager follows a simple rule: *match
the cheapest nearby station if it is cheaper than us, otherwise keep today's price*. A second baseline, *keep
today's price*, is also reported.

**Why predict competitors.** We cannot change real prices, so the product predicts something we can check on past
data: whether the station's 5 nearest competitors will move their mean price tomorrow (up / flat / down, ±0.5
cent). That makes the evaluation honest.

**Success metrics.** (1) Component A beats the naive forecasts on a month it never saw (macro F1). (2) The product's
price beats the baseline's on SIMULATED daily gross profit without losing volume, on real past days. (3) The
share of cases sent to the manager stays manageable.

**Value in euros (SIMULATED).** Margin gain per day × 365 per station. Volumes are not public, so demand is
simulated (`components/economics.py`): 5,000 litres/day at the competitors' mean price, −3 % volume per cent
above it (+3 % per cent below, capped at 1.5×). Cost per litre = Brent in EUR/litre + €0.12 (refining,
blending, logistics), plus fuel tax (€0.47269/l) and VAT (21 %). The 3 %/cent elasticity is the value at which
the competitors' observed mean margin (~€0.29/l) is profit-maximising, i.e. we assume the local market is
roughly in equilibrium. `TEAM: value figure from eval/summary.json → end_to_end.simulated_profit`.

`TEAM: refine the business case in your own words.`

## Architecture

```mermaid
flowchart LR
    I["Input: station id + date<br/>(JSON adds what-if shocks)"] --> D["Data context<br/>prices up to today, Brent up to yesterday"]
    D --> A["A · Tabular ML<br/>random forest: competitors' mean price<br/>tomorrow up / flat / down + probability"]
    A -->|forecast + probabilities| B["B · LLM agent (Gemini 3.5 Flash-Lite)<br/>tools: get_competitor_prices,<br/>get_brent_trend, check_rules<br/>→ submit_recommendation"]
    D --> B
    B --> G["Guardrails<br/>price forced inside the rules;<br/>review rule"]
    G --> O["Tomorrow's price · auto / send_to_manager · explanation"]
    O --> L["Log (Postgres on Render)"] --> M["Monitoring: quality, drift, alerts, bandit"]
    L -->|👍/👎| R["RL bandit: explanation style"] --> B
```

**One request.** The manager picks a station and a date (input `4500 2026-11-12`). `components/data.py` builds the
request's context: prices up to that day, Brent up to the day before (its close is not known in the morning).
**Component A** (`components/forecaster.py`) computes 31 features (own and competitors' price changes over 1/3/7/14
days, gaps to the competitors' mean, cheapest and area average, Brent changes, the spread of competitors' prices
over Brent-based cost and its deviation from its 28-day mean, how many stations moved today, days since the
station's last change, day of week, tomorrow's holiday/weekend, brand) and predicts the competitors' move with
class probabilities. **Component B** (`components/agent.py`) receives that forecast. Gemini must call the tools
(`components/tools.py`) for the facts, propose a price, check it against the rules (cost floor; at most ±3 cents a
day), and finish with `submit_recommendation` (price, routing, explanation). Function calling is forced on every
turn, so the output is always structured. **Guardrails** (`pipeline.py`) then force the price inside the rules
whatever the agent said, and apply the review rule (Decision). Everything is logged.

**Why these models.** Random forest: on rolling validation over four months it beat logistic regression
(linear) and gradient boosting (non-linear), see Evaluation; small (~3 MB) and fast on Render's 512 MB.
Gemini 3.5 Flash-Lite: tested on 30 Nov against 3.1 Flash-Lite and 3.8 Flash on real requests. All three used the
tools correctly; 3.8 Flash wrote the best explanations but took ~60 s and ~5,000 thinking tokens per request, and
its free tier allows ~20 requests a day; 3.5 Flash-Lite took 2-4 s. The Gemini 2.5 models are closed to new
users. 3.1 Flash-Lite is the automatic backup on quota errors, and the LLM judge (so the judge does not grade its
own model's writing).

**Reuse from assignments 1-3.** `TEAM: say whose code and where, or "none"`.

## Data

| Data | Source | Licence | Size |
|---|---|---|---|
| Daily Gasolina 95 E5 price of every station in Madrid city, 1 Nov 2025 - 29 Nov 2026 | Ministerio para la Transición Ecológica, [historical prices API](https://sedeaplicaciones.minetur.gob.es/ServiciosRESTCarburantes/PreciosCarburantes/help) (`EstacionesTerrestresHist/FiltroMunicipioProducto`) | Spanish public sector open data (reuse allowed with attribution) | 90,124 station-days, 234 stations, 394 days |
| Brent crude (USD/bbl), USD/EUR | FRED [`DCOILBRENTEU`](https://fred.stlouisfed.org/series/DCOILBRENTEU), [`DEXUSEU`](https://fred.stlouisfed.org/series/DEXUSEU) | public domain (EIA / Federal Reserve) | ~300 trading days each |
| Spanish and Madrid holidays | `holidays` Python package | MIT | |

The 20 stations are those inside the M-30 (an approximate 17-point polygon of the ring road) with an almost
complete history, closest to Puerta del Sol (all within 3 km); each one's competitors are its 5 nearest among the
20. Scripts: `scripts/fetch_data.py` → `scripts/build_dataset.py`. Training rows: one station on one day, 7,560
rows after the 14-day warm-up.

**No personal data.** Inputs are a public station id and a date; logs hold station ids, dates, public prices,
model outputs, versions, latency, cost and 👍/👎. Station addresses are business addresses published by the
ministry. No user identifiers are logged.

## Evaluation

### Components

**Component A: competitor-move forecaster.** One row = one station on one day; target = the move of its 5
nearest competitors' mean price from today to tomorrow (up > +0.5 c, down < −0.5 c, else flat). Split by date:
model choice by rolling-origin validation (for each of Jul, Aug, Sep, Oct 2026, train on everything before and
validate on that month; mean macro F1), then the chosen model is refit on everything up to 31 Oct and tested once
on 1-28 Nov 2026 (560 station-days, never used for any choice). Source: `eval/model_comparison.csv`,
`eval/model_metrics.json`.

| Model | Validation macro F1 (mean of 4 months) | Test macro F1 | Test accuracy |
|---|---|---|---|
| Baseline: tomorrow = today (always flat) | 0.246 | 0.268 | 0.366 |
| Baseline: competitors repeat today's move | 0.468 | 0.387 | 0.607 |
| Logistic regression (linear) | 0.327 | 0.441 | 0.636 |
| Gradient boosting (non-linear) | 0.436 | 0.363 | 0.545 |
| **Random forest (non-linear), chosen** | **0.513** | **0.587** | 0.588 |

Test confusion matrix (rows = truth, columns = prediction; November had no "up" days):

| | down | flat | up |
|---|---|---|---|
| **down** (355) | 154 | 201 | 0 |
| **flat** (205) | 30 | 175 | 0 |

Accuracy by confidence on the test month: 40 % for 0.4-0.5 (165 rows), 58 % for 0.5-0.6 (242), 81 % for 0.6-0.7
(119), 67 % for 0.7-0.8 (24), 100 % above 0.8 (10). Most important features: Brent changes over 1, 3, 7 and 14
days, the area's price change today, and the deviation of competitors' spread over Brent from its 28-day mean.

**Component B: pricing agent** (29 in-scope cases, `eval/summary.json → component_b`): structured output
100 %; called all three tools 100 % (mean 4.07 function calls including the submission); proposed a price that
broke a rule 0 % (so the guardrail never had to act); asked for review itself 0 %. Explanations: see the judge
below.

### End to end

`eval/cases.csv` holds 33 cases built by `scripts/make_eval_sets.py` from real days of November 2026 (the
forecaster's unseen month), selected only from the data, never from the product's outputs: **16 normal**
(random station-days without a Brent shock), **7 hard** (the biggest synchronised drops of the month, a day
when Brent rose but competitors kept falling, a split day, the only low-cost station), **6 review** (the three
real Brent shocks of 3-5 Nov, and three simulated shocks: Brent +25 %, all prices +12 c, a crash) and **4
out_of_scope** (a station outside our 20, a date without data, Diesel, a non-pricing question). Examples:

- `c13`, normal: `4352 2026-11-19`; expected `move=down; routing=auto` (competitors fell 1.5 c next day);
  baseline: match the cheapest nearby station if cheaper → 1.679.
- `c28`, review: `{"station": "4527", "date": "2026-11-24", "price_bump": 0.12}`; expected `routing=send_to_manager`.

Correct means: out_of_scope → refused; review → sent to the manager; normal and hard → the price moves the way
competitors actually moved (up → raise, down → lower, flat → within 1 c), and normal cases are not sent to review.

| Kind | Cases | Sent to review | Correct |
|---|---|---|---|
| normal | 16 | 25 % | 50 % |
| hard | 7 | 43 % | 57 % |
| review | 6 | 100 % | 100 % |
| out_of_scope | 4 | 0 % (refused) | 100 % |
| **all** | 33 | | 67 % |

**Against the baseline** (26 real days; shocked inputs have no real "tomorrow"):

| | Product | Baseline: match cheapest if cheaper | Keep today's price |
|---|---|---|---|
| Price moved the way competitors did | **62 %** | 42 % | n/a |
| SIMULATED gross profit per day (€) | 1,410.54 | **1,412.54** | 1,407.24 |
| Days the product beats the baseline | 27 % | | |

SIMULATED value: −€2.00 per station per day against the baseline (−€730 a year), +€3.30 per day against keeping
today's price. `TEAM: interpret.`

**LLM judge.** Rubric (`components/judge.py`): an explanation is good only if it is consistent with the final price
and routing, every number in it appears in the facts the agent had, it gives at least one real reason, and a
manager can act on it in a few seconds. The judge is Gemini 3.1 Flash-Lite (not the agent's model). It labelled
29/29 real explanations good. To check that it can say "bad" at all, we planted a contradictory, invented
sentence in 10 explanations: it caught **10/10**. Agreement with our own labels: `TEAM: label
eval/labeling_sheet.csv (20+), copy id,label,comment into eval/human_labels.csv, re-run main.py evaluate →
summary.json judge.agreement and cohen_kappa`.

### Cost and latency

Per in-scope request (29 cases, `eval/summary.json → cost`):

| | Tokens | € (paid-tier list price) | Seconds |
|---|---|---|---|
| Component A (random forest) | 0 | 0 | 0.03 |
| Component B (agent, ~4 Gemini calls) | 3,823 (≈3,690 in, 130 out) | 0.00132 | 1.78 median, 2.23 p90 |
| **Total** | 3,823 | **0.00132** | 2.6 end to end on Render (warm) |

Prices: gemini-3.5-flash-lite at $0.30 / $2.50 per million input / output tokens (30 Nov 2026), $1.10 per €. On the
free tier the cost is €0. At the business case's volume (one recommendation per station per day): €0.04 a month
for one station, €0.79 a month for all 20. The LLM judge adds ~860 tokens per judged explanation (evaluation only).
On Render's free plan the first request after the app wakes up takes ~25 s (loading the model and the Gemini SDK);
later requests take ~2.6 s end to end (measured on the deployed app, 30 Nov).

## Operations

**Logged per request** (`logbook.py` record): input summary (station, date, shocks), the 5 drift features, both
components' outputs (forecast with probabilities; agent price, final price, routing, review reasons, explanation,
tools called, tokens, agent latency, model used), versions (`forecaster-random-forest-v1`,
`gemini-3.5-flash-lite|prompt-v1|style-<style>`), review flag, latency, tokens, cost, the bandit's choice and
draws; 👍/👎 in a separate table. No personal data.

**Quality signals** (Monitoring tab, per hour): share sent to the manager, share 👎 of rated requests, mean
forecast confidence; plus a table of why cases were sent to the manager.

**Drift check.** PSI of 5 features against `monitoring/reference_features.csv` (40 normal November station-days,
none of the test cases, calm days only, the same definition as the normal cases): Brent change over 3 days, the
area's price change today, the station's own change today, its gap to competitors' mean, and the forecast's
confidence. Reference days are all from the month the forecaster did not train on: with October days in the
reference, confidence was inflated and normal traffic looked like drift (PSI 1.6). We also changed the template's
binning for features with few distinct values (prices move in whole cents): unseen values now go to the nearest
reference value's bin instead of an "other" bin, which had made −0.8 c look like drift.

**Alert rule and threshold.** A feature alerts when its PSI is above 0.25 **and** above 3× the PSI expected by chance
for the sample sizes; the live alert waits for 50 requests. Measured on 300 random windows of normal November
traffic (460 station-days not in the reference, `eval/summary.json → drift_false_alarms`):

| Window | False-alarm rate |
|---|---|
| 16 random requests | 62 % |
| 16 requests on 16 different days (like the drift demo) | 33 % |
| **50 requests (the live minimum)** | **3.7 %** |
| 100 requests | 0.3 % |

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
| confidence | 0.12 | **4.33** | |

Normal: quiet. Shifted: alert on 4 of 5 features.

## Failures

11 of 33 cases failed, all normal or hard:

| Cause | Where | Cases |
|---|---|---|
| Component A predicted flat, competitors fell; the agent followed the forecast and kept the price | A (passed on faithfully by the hand-off) | 5: c03, c04, c09, c19, c23 |
| Forecast confidence below 0.5, so a normal case went to the manager (in c16 the price direction was right) | review rule on A's confidence | 5: c01, c08, c10, c16, c21 |
| A predicted down (59 %), competitors fell, but the agent kept the price | B (did not act on a correct forecast) | 1: c02 |

Component A leans towards "flat" (the most common class in training): in November it caught 154 of 355 drops.
`TEAM: what you would fix first.`

## Decision

**Evidence for the team's decision** (`TEAM: write the rule and the go / no-go / go with conditions`):

- Review rule now: confidence < 0.5, or Brent moved > 10 % in 3 days, or the agent's price broke a rule, or the
  agent asked, or the agent was unavailable. On all 560 November station-days the deterministic part flags
  **40 %** (29 % low confidence, 11 % Brent shock): about **0.4 cases a day for one station, 8 a day for all 20**.
  The agent never asked for review itself on the 29 cases.
- Accuracy below confidence 0.5 is 40 % vs 58-81 % above (test month).
- SIMULATED profit: −€2.00/day vs the baseline, +€3.30/day vs keeping today's price.
- Price direction: right on 62 % of real days vs 42 % for the baseline.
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
action_first 6/6); each verdict counts as half a real vote. REAL: every 👍/👎 in the app's logs. `TEAM: after
the app has collected feedback, export the logs (main.py export-logs) and report the real counts per style.`

**Risks.** `TEAM: feedback loops, who gives feedback and who doesn't, calibration.`

## How to run it

See SETUP.md, section "This project". Only `GEMINI_API_KEY` is needed; nothing needs downloading.
`uv run python check.py` takes about a minute (the drift demo's agent answers are cached in
`cache/agent_cache.json`; the test request calls Gemini live).

## AI use

`TEAM: to be written by the team (agreed to review at the end of the project).`
