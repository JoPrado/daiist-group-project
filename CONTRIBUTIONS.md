# Contributions

*Fill this in as you go, not on the last day. It is checked against the commits and against the peer assessment. A first name and a GitHub username are enough: this repo is public.*

## Members

| First name | GitHub username | Main areas |
|---|---|---|
| João Paulo | JoPrado | First full build (data pipeline, forecaster, Gemini agent and tools, bandit, monitoring, evaluation, Render deploy); report sections on evaluation, operations, failures and RL |
| Marcela | marcelafunabashi | Forecaster v2 and experiments; team labels for the judge; report sections on business case, architecture, data and experiments |
| Vittorio | VittorioFialdini | Simulated profit economics and daily price limit; agent v2 (`get_best_price`) and profit-based evaluation; judge improvements; "My station" page in the app; report formatting and cost section |
| Daniel | daniteixidor | Feedback on the live app for the RL bandit; report: Component B and guardrails descriptions |
| Marco | MarcoCelati | Slides for the in-person presentation |
| Niccolò | nicopragliola | Feedback on the live app for the RL bandit |

## Log

*One line per piece of work: the date, who did it (more than one name is fine), and what. Code done in pair programming counts for both, even if only one of you committed it.*

| Date | Who | What |
|---|---|---|
| 2026-11-27 | Vittorio | Edited the AI use section of the README (`dd3d609`, later restored in `d6adc93`) |
| 2026-11-30 | João Paulo | Gas station pricing assistant: data fetching and dataset build, forecaster training, Gemini agent and tools, bandit warm-up, monitoring, evaluation sets and harness, app and pipeline, Render config (`412a4e4`) |
| 2026-11-30 | João Paulo | Report: evaluation, operations, failures and RL sections with the evaluation numbers (`d8fb4c5`) |
| 2026-11-30 | João Paulo | Restored the original AI use section of the README (`d6adc93`) |
| 2026-11-30 | João Paulo | Report: app URL and latency measured on Render (`98ef629`) |
| 2026-11-30 | Marcela | Forecaster v2: history since Jan 2024, `min_samples_leaf=20`, test on Oct-Nov 2026, experiments script and results (`c49d78f`) |
| 2026-11-30 | Marcela | Evaluation re-run with forecaster v2, monitoring reference features updated (`b396352`) |
| 2026-11-30 | Marcela | Report and setup: forecaster v2 results, experiments, review load by threshold (`f96effc`) |
| 2026-11-30 | Vittorio | Simpler simulated profit: fixed cost, CNMC margin, 5,000-litre cluster pool (`5633160`) |
| 2026-11-30 | Vittorio | Daily price limit of 5 cents, applied to the baseline too (`8118a66`) |
| 2026-12-01 | Vittorio | Agent v2: `get_best_price` tool, robustness graders in the evaluation (`9facb93`) |
| 2026-12-01 | Vittorio | Goal is profit: profit-based correctness, report explains the change (`f7cbc9d`) |
| 2026-11-30 | Vittorio | Evaluation re-run with agent v2 (maximise profit) (`00590db`) |
| 2026-11-30 | Vittorio | Judge sees the agent's tool outputs; cached the v2 agent answers (`e236238`) |
| 2026-12-01 | Marcela | Team labels for the judge (29 cases), fact columns in the labeling sheet, agreement in `summary.json` (`6018c2d`) |
| 2026-12-01 | Marcela | Report: business case, architecture and data sections edited, training data explained (`7ac59e1`) |
| 2026-12-01 | João Paulo | Report: tightened wording; team table and contributions log (`111d6bd`, `b84fc57`) |
| 2026-12-01 | Vittorio | Report: business case explains the three demand scenarios (`ffa63e6`) |
| 2026-12-01 | Daniel | Report: revised Component B and guardrails descriptions (`c5f721f`) |
| 2026-12-01 | Vittorio | Report: formatting made consistent across sections; shorter cost and latency section (`d727816`, `41771b3`) |
| 2026-12-01 | Vittorio | App: "My station" page (sign-in screen, competitor map, recent recommendations, profit line, teal theme) (`1d651dc`, `ab6c6d8`) |
| 2026-12-01 | João Paulo | Report: AI use section and wording edits; profit-based `expected` labels in the cases; review reason shown with one decimal (`2d8109b`) |
| 2026-12-01 | Daniel, Niccolò | Used the live app and gave most of the 👍/👎 feedback the bandit learned from (67 rated requests) |
| 2026-12-01 | Marco | Slides for the in-person presentation |
| 2026-12-01 | João Paulo | Exported the live logs; real feedback counts per style in the RL section; this log updated |
