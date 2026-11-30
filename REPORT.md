# Group Assignment Report: Madrid Pump Pricing Assistant

- **Team** (Blackboard group name): `TEAM: fill in`
- **Section**: `TEAM: BBADBA 5A | BBADBA 5B | PPLEDBA 5A`
- **App URL** (on Render): `TEAM: https://madrid-pump-pricing.onrender.com (check the exact address on Render)`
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

`FILLED IN AFTER THE EVALUATION RUN`

### End to end

`FILLED IN AFTER THE EVALUATION RUN`

### Cost and latency

`FILLED IN AFTER THE EVALUATION RUN`

## Operations

`FILLED IN AFTER THE EVALUATION RUN`

## Failures

`FILLED IN AFTER THE EVALUATION RUN`

## Decision

`TEAM`

## Bonus: reinforcement learning

`FILLED IN AFTER THE WARM-UP`

## How to run it

See SETUP.md, section "This project". Only `GEMINI_API_KEY` is needed; nothing needs downloading.
`uv run python check.py` takes about a minute (the drift demo's agent answers are cached in
`cache/agent_cache.json`; the test request calls Gemini live).

## AI use

`TEAM: to be written by the team (agreed to review at the end of the project).`
