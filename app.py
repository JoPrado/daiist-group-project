"""
The app: an App tab and a Monitoring tab. `uv run python app.py`

Keep the logic in pipeline.py (or your own modules); this file only wires it to
the interface and the logs. Keep `serve()` and the `/run` endpoint: check.py
calls `serve()` locally and `/run` on your deployed app, with one input from
eval/cases.csv (text, or a file path).
"""

import html
import json
import os
import time

import gradio as gr
import pandas as pd

import env
import logbook
import monitor
import pipeline
from components import bandit, data, tools

env.load_env()
LOG_TARGET = logbook.start()

TITLE = "Madrid Pump Pricing Assistant"
DESCRIPTION = (
    "For the manager of a Gasolina 95 station in central Madrid (inside the M-30). Goal: the most profitable "
    "price for tomorrow. A model forecasts whether nearby competitors will move their price; an AI agent uses "
    "that forecast to find the price that earns the most within the rules (at most ±5 c a day, never below cost), "
    "checks the facts and recommends it, or sends the case to you. Profit figures are SIMULATED: real sales "
    "volumes are not public."
)


def serve(raw_input: str) -> dict:
    """Run one request through the pipeline, log it, and return the logged record."""
    started = time.perf_counter()
    style, draws = bandit.choose()  # RL bonus: the explanation style, by Thompson sampling on 👍/👎
    result = pipeline.run(raw_input, live=True, style=style)
    return logbook.log_request(result | {"latency_s": round(time.perf_counter() - started, 3),
                                         "bandit": {"style": style, "draws": draws}})


# --- App tab -----------------------------------------------------------------

STATIONS = data.stations()
STATION_CHOICES = [(f"{sid} · {r.brand} · {r.address}", sid) for sid, r in STATIONS.iterrows()]
LAST_DATE = data.prices().index.max()
DEFAULT_DATE = f"{LAST_DATE - pd.Timedelta(days=1):%Y-%m-%d}"


def build_input(station, day, brent_shock, price_bump):
    """The text input the pipeline (and /run) receives, from the helper widgets."""
    if not station or not day:
        return ""
    if brent_shock or price_bump:
        obj = {"station": station, "date": str(day)[:10]}
        if brent_shock:
            obj["brent_shock"] = round(brent_shock / 100, 3)
        if price_bump:
            obj["price_bump"] = round(price_bump / 100, 3)
        return json.dumps(obj)
    return f"{station} {str(day)[:10]}"


def profit_lines(raw_input: str, probabilities: dict) -> list[str]:
    """SIMULATED profit at the most profitable price vs keeping today's price (the get_best_price tool)."""
    try:
        best = tools.get_best_price(data.context(raw_input), probabilities)
    except Exception:  # noqa: BLE001  (out of scope or bad input: no profit line)
        return []
    b, u = best["best_price"], best["if_price_unchanged"]
    return [f"**Simulated profit tomorrow:** €{b['profit_eur']:.0f} at {b['price']:.3f} €/l (~{b['litres']} litres, "
            f"margin {b['margin_eur_l'] * 100:.1f} c/l) vs €{u['profit_eur']:.0f} if the price stays at "
            f"{u['price']:.3f}. Competitors expected at {best['expected_competitor_mean_tomorrow']:.3f} on average."]


def recommendation_card(record: dict, raw_input: str = "") -> str:
    a, b = record["outputs"]["component_a"], record["outputs"]["component_b"]
    if b.get("status") == "refused":
        return f"### ⛔ Out of scope\n{b['explanation']}"
    arrow = {"up": "⬆️", "down": "⬇️", "flat": "➡️"}[a["prediction"]]
    change = b["price_change_cents"]
    lines = [
        f"## Tomorrow: **{b['final_price']:.3f} €/l**  ({change:+.1f} c vs today's {b['today_price']:.3f})",
        f"**Competitors tomorrow (forecast):** {arrow} {a['prediction']} · confidence {a['confidence']:.0%}",
    ]
    if raw_input:
        lines += profit_lines(raw_input, a["probabilities"])
    if record["review"]:
        lines.append("### ⚠️ Sent to the manager for review\n" + "\n".join(f"- {r}" for r in b["review_reasons"]))
    else:
        lines.append("### ✅ Applied automatically")
    if b["final_price"] != b["recommended_price"]:
        lines.append(f"_The agent proposed {b['recommended_price']:.3f}; the rules forced {b['final_price']:.3f}._")
    return "\n\n".join(lines)


def on_run(raw_input):
    if raw_input is None or not str(raw_input).strip():
        raise gr.Error("Give me an input first.")
    record = serve(raw_input)
    outputs = record["outputs"]
    b = outputs["component_b"]
    tools_line = " → ".join(b.get("tools_called", [])) or "none"
    status = (f"Latency {record['latency_s']} s · {record['tokens']} tokens · cost €{record['cost_eur']:.5f} · "
              f"tools: {tools_line} · explanation style (chosen by the bandit): **{record['bandit']['style']}** · "
              f"{record['versions']['component_a']} · {record['versions']['component_b']}")
    return (
        recommendation_card(record, raw_input),
        outputs["component_a"],
        b.get("explanation", ""),
        status,
        record["id"],
    )


# --- My station tab: the app as the manager would use it (one station, theirs) -------

MY_STATION = os.environ.get("MY_STATION", "4500")
if MY_STATION not in STATIONS.index:
    MY_STATION = STATIONS.index[0]
MY_INFO = STATIONS.loc[MY_STATION]

CSS = """
.ps {font-family: inherit; color: #0f172a;}
.ps * {box-sizing: border-box;}
.ps-hero {display:flex; align-items:center; gap:16px; padding:20px 22px; border-radius:18px;
  background:linear-gradient(135deg,#0f766e 0%,#115e59 55%,#134e4a 100%); color:#fff;}
.ps-logo {width:54px; height:54px; border-radius:14px; background:rgba(255,255,255,.16); display:flex;
  align-items:center; justify-content:center; font-size:28px;}
.ps-hero h2 {margin:0; font-size:22px; color:#fff;}
.ps-hero p {margin:2px 0 0; opacity:.85; font-size:14px; color:#fff;}
.ps-hero .ps-date {margin-left:auto; text-align:right; font-size:13px; opacity:.9;}
.ps-hero .ps-date b {display:block; font-size:16px;}
.ps-hero, .ps-hero * {color:#fff !important;}
.ps-kpis {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin-top:14px;}
.ps-kpi {background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:14px 16px;}
.ps-kpi span {display:block; font-size:12px; color:#64748b; text-transform:uppercase; letter-spacing:.04em;}
.ps-kpi b {display:block; font-size:22px; margin-top:4px; color:#0f172a;}
.ps-kpi small {color:#64748b;}
.ps-card {background:#fff; border:1px solid #e2e8f0; border-radius:16px; padding:18px 20px; margin-top:14px;}
.ps-card h3 {margin:0 0 10px; font-size:15px; color:#334155;}
.ps-row {display:flex; align-items:center; gap:10px; padding:8px 0; border-top:1px solid #f1f5f9; font-size:14px;}
.ps-row:first-of-type {border-top:none;}
.ps-row .ps-name {flex:1; color:#0f172a;}
.ps-row .ps-name small {display:block; color:#94a3b8;}
.ps-row .ps-price {font-weight:600; width:70px; text-align:right; color:#0f172a;}
.ps-row.ps-me {background:#f0fdfa; border-radius:10px; padding:8px 10px; margin:2px -10px;}
.ps-diff {font-size:12px; width:78px; text-align:right;}
.ps-up {color:#b91c1c;} .ps-down {color:#15803d;} .ps-flat {color:#64748b;}
.ps-result {border-radius:18px; padding:22px; margin-top:4px; background:#fff; border:1px solid #e2e8f0;}
.ps-top {display:flex; align-items:flex-end; gap:18px; flex-wrap:wrap;}
.ps-big {font-size:46px; font-weight:700; line-height:1; color:#0f172a;}
.ps-big small {font-size:18px; font-weight:500; color:#64748b;}
.ps-chip {display:inline-block; padding:5px 12px; border-radius:999px; font-size:13px; font-weight:600;}
.ps-chip {background:#e0f2fe; color:#075985;}
.ps-gain {color:#15803d;} .ps-loss {color:#b91c1c;}
.ps-status {margin-top:16px; padding:12px 14px; border-radius:12px; font-size:14px;}
.ps-status.ok {background:#ecfdf5; color:#065f46; border:1px solid #a7f3d0;}
.ps-status.review {background:#fffbeb; color:#92400e; border:1px solid #fde68a;}
.ps-status ul {margin:6px 0 0 18px; padding:0;}
.ps-grid {display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:16px;}
.ps-box {background:#f8fafc; border-radius:12px; padding:12px 14px; font-size:14px; color:#334155;}
.ps-box span {display:block; font-size:12px; color:#64748b; text-transform:uppercase; letter-spacing:.04em; margin-bottom:6px;}
.ps-bar {display:flex; height:8px; border-radius:999px; overflow:hidden; margin:8px 0 4px; background:#e2e8f0;}
.ps-why {margin-top:16px; font-size:15px; line-height:1.5; color:#1e293b;}
.ps-why span {display:block; font-size:12px; color:#64748b; text-transform:uppercase; letter-spacing:.04em; margin-bottom:4px;}
.ps-note {font-size:12px; color:#94a3b8; margin-top:12px;}
.ps-empty {text-align:center; color:#64748b; padding:26px; border:2px dashed #e2e8f0; border-radius:16px; font-size:15px;}
@media (max-width: 700px) {.ps-kpis {grid-template-columns:repeat(2,1fr);} .ps-grid {grid-template-columns:1fr;}}
"""


def _cents(x: float) -> str:
    return f"{x * 100:+.1f} c"


def _cls(x: float) -> str:
    return "ps-up" if x > 0.0005 else "ps-down" if x < -0.0005 else "ps-flat"


def _station_label(sid: str) -> tuple[str, str]:
    if sid in STATIONS.index:
        r = STATIONS.loc[sid]
        return str(r.brand).title(), str(r.address).title()
    return "Station", sid


def my_overview(day: str) -> str:
    """Header, today's numbers and the competitors list for the manager's own station (no AI call)."""
    try:
        ctx = data.context(f"{MY_STATION} {day}")
    except Exception as error:  # noqa: BLE001
        return f"<div class='ps'><div class='ps-empty'>No data for {html.escape(str(day))}: {html.escape(str(error))}</div></div>"
    comp, brent = tools.get_competitor_prices(ctx), tools.get_brent_trend(ctx)
    me = comp["own_station"]
    brand, address = _station_label(MY_STATION)
    rows = sorted([{**c, "me": False} for c in comp["competitors"]]
                  + [{"station_id": MY_STATION, "brand": me["brand"], "price_today": me["price_today"],
                      "change_1d": me["change_1d"], "me": True}], key=lambda c: c["price_today"])
    rows_html = ""
    for c in rows:
        name, addr = _station_label(c["station_id"])
        diff = c["price_today"] - me["price_today"]
        rows_html += (f"<div class='ps-row{' ps-me' if c['me'] else ''}'>"
                      f"<div class='ps-name'>{'⭐ You' if c['me'] else html.escape(name)}"
                      f"<small>{html.escape(addr)}</small></div>"
                      f"<div class='ps-diff {_cls(c['change_1d'])}'>{_cents(c['change_1d'])} today</div>"
                      f"<div class='ps-diff {_cls(-diff)}'>{'' if c['me'] else _cents(diff) + ' vs you'}</div>"
                      f"<div class='ps-price'>{c['price_today']:.3f}</div></div>")
    gap = me["price_today"] - comp["competitor_mean_today"]
    return f"""<div class='ps'>
  <div class='ps-hero'><div class='ps-logo'>⛽</div>
    <div><h2>{html.escape(brand)} · {html.escape(address)}</h2><p>Gasolina 95 · Madrid, inside the M-30</p></div>
    <div class='ps-date'>Today<b>{pd.Timestamp(ctx.date):%a %d %b %Y}</b></div></div>
  <div class='ps-kpis'>
    <div class='ps-kpi'><span>Your price</span><b>{me['price_today']:.3f} €</b><small class='{_cls(me['change_1d'])}'>{_cents(me['change_1d'])} since yesterday</small></div>
    <div class='ps-kpi'><span>Nearby average</span><b>{comp['competitor_mean_today']:.3f} €</b><small>you are {_cents(gap)}</small></div>
    <div class='ps-kpi'><span>Cheapest nearby</span><b>{comp['competitor_min_today']:.3f} €</b><small>you are {_cents(me['price_today'] - comp['competitor_min_today'])}</small></div>
    <div class='ps-kpi'><span>Brent crude</span><b>${brent['brent_usd_per_barrel']:.1f}</b><small class='{_cls(brent['change_3d_pct'] / 100)}'>{brent['change_3d_pct']:+.1f} % in 3 days</small></div>
  </div>
  <div class='ps-card'><h3>Your 5 nearest competitors, cheapest first</h3>{rows_html}</div>
</div>"""


def my_history(day: str) -> pd.DataFrame:
    """Your price vs the nearby average over the last 30 days, for the line chart."""
    try:
        ctx = data.context(f"{MY_STATION} {day}")
    except Exception:  # noqa: BLE001
        return pd.DataFrame({"date": [], "price": [], "series": []})
    window = ctx.prices.loc[:ctx.date].tail(30)
    frame = pd.DataFrame({"Your price": window[MY_STATION], "Nearby average": window[ctx.competitors].mean(axis=1)})
    frame.index.name = "date"
    return frame.reset_index().melt(id_vars="date", var_name="series", value_name="price")


def my_result(record: dict, raw_input: str) -> str:
    a, b = record["outputs"]["component_a"], record["outputs"]["component_b"]
    if b.get("status") == "refused":
        return f"<div class='ps'><div class='ps-empty'>⛔ {html.escape(b['explanation'])}</div></div>"
    price, today, change = b["final_price"], b["today_price"], b["price_change_cents"] / 100
    verb = "Raise" if change > 0.0005 else "Cut" if change < -0.0005 else "Keep"
    if record["review"]:
        reasons = "".join(f"<li>{html.escape(r)}</li>" for r in b["review_reasons"])
        status = (f"<div class='ps-status review'><b>⚠️ Please check before it goes live.</b> "
                  f"This one needs your decision because:<ul>{reasons}</ul></div>")
    else:
        status = "<div class='ps-status ok'><b>✅ Ready to apply.</b> The assistant is confident; no review needed.</div>"
    probs = a["probabilities"]
    bar = "".join(f"<div style='width:{probs.get(k, 0) * 100:.0f}%;background:{c}'></div>"
                  for k, c in (("down", "#22c55e"), ("flat", "#94a3b8"), ("up", "#ef4444")))
    arrow = {"up": "rise ⬆️", "down": "fall ⬇️", "flat": "stay flat ➡️"}[a["prediction"]]
    profit = ""
    try:
        best = tools.get_best_price(data.context(raw_input), probs)
        u, bp = best["if_price_unchanged"], best["best_price"]
        profit = (f"<div class='ps-box'><span>Expected profit tomorrow (simulated)</span>"
                  f"<b style='font-size:20px'>€{bp['profit_eur']:.0f}</b> at {bp['price']:.3f} · ~{bp['litres']} litres<br>"
                  f"<small>€{u['profit_eur']:.0f} if you keep {u['price']:.3f} "
                  f"(<b class='{"ps-gain" if bp["profit_eur"] >= u["profit_eur"] else "ps-loss"}'>{bp['profit_eur'] - u['profit_eur']:+.0f} €</b>)</small></div>")
    except Exception:  # noqa: BLE001
        pass
    forced = (f"<div class='ps-note'>The assistant proposed {b['recommended_price']:.3f}; the price rules set it to {price:.3f}.</div>"
              if b["final_price"] != b["recommended_price"] else "")
    return f"""<div class='ps'><div class='ps-result'>
  <div style='font-size:13px;color:#64748b;text-transform:uppercase;letter-spacing:.04em'>Tomorrow's price</div>
  <div class='ps-top'><div class='ps-big'>{price:.3f} <small>€/l</small></div>
    <div><span class='ps-chip'>{verb} {_cents(change)}</span>
    <div style='font-size:13px;color:#64748b;margin-top:6px'>today {today:.3f} €/l</div></div></div>
  {status}
  <div class='ps-grid'>
    <div class='ps-box'><span>Competitors tomorrow</span>Most likely to <b>{arrow}</b> ({a['confidence']:.0%} sure)
      <div class='ps-bar'>{bar}</div><small>fall {probs.get('down', 0):.0%} · flat {probs.get('flat', 0):.0%} · rise {probs.get('up', 0):.0%}</small></div>
    {profit}
  </div>
  <div class='ps-why'><span>Why</span>{html.escape(b.get('explanation', ''))}</div>
  {forced}
  <div class='ps-note'>Profit figures are simulated: real sales volumes are not public.</div>
</div></div>"""


def on_my_run(day):
    raw = f"{MY_STATION} {str(day).strip()[:10]}"
    record = serve(raw)
    return my_result(record, raw), record["id"], gr.update(visible=True)


EMPTY_RESULT = ("<div class='ps'><div class='ps-empty'>Press <b>Get tomorrow's price</b> and the assistant will "
                "check your competitors and the oil market for you.</div></div>")


def on_feedback(request_id, value):
    if not request_id:
        gr.Warning("Run a request first.")
        return
    logbook.log_feedback(request_id, value)
    bandit.invalidate()  # the next request's style already uses this feedback
    gr.Info("Thanks for the feedback.")


# --- Monitoring tab ----------------------------------------------------------

def on_refresh():
    logs = logbook.load()
    reference = monitor.load_reference()
    fired = monitor.alerts(logs, reference) if not logs.empty else []
    if reference is None:
        alert_text = "No reference set yet: run `uv run python main.py reference` and commit `monitoring/`."
    elif fired:
        alert_text = "### 🚨 Alerts\n" + "\n".join(f"- {message}" for message in fired)
    else:
        alert_text = "### ✅ No alerts"
    if reference is not None and len(logs) >= monitor.MIN_WINDOW:
        drift_table = monitor.drift(reference, monitor.live_features(logs))
    else:
        drift_table = monitor.drift(reference, reference.head(0)) if reference is not None else None
    return (alert_text, monitor.summary(logs), monitor.quality(logs), drift_table, monitor.routing_breakdown(logs),
            bandit.posterior(logs))


with gr.Blocks(title=TITLE) as demo:
    gr.Markdown(f"# ⛽ {TITLE}\n{DESCRIPTION}")
    if missing := env.missing():
        gr.Markdown(f"⚠️ **Missing environment variables:** {', '.join(missing)}. See SETUP.md.")

    with gr.Tab("My station"):
        my_request_id = gr.State("")
        overview = gr.HTML(my_overview(DEFAULT_DATE))
        with gr.Row(equal_height=True):
            with gr.Column(scale=3):
                my_run = gr.Button("⛽ Get tomorrow's price", variant="primary", size="lg")
            with gr.Column(scale=1, min_width=160):
                with gr.Accordion("Demo: change today's date", open=False):
                    my_day = gr.Textbox(value=DEFAULT_DATE, show_label=False, placeholder="YYYY-MM-DD")
        my_card = gr.HTML(EMPTY_RESULT)
        with gr.Row(visible=False) as my_feedback:
            gr.Markdown("**Was this recommendation helpful?**")
            my_up = gr.Button("👍 Yes", size="sm")
            my_down = gr.Button("👎 No", size="sm")
        my_chart = gr.LinePlot(my_history(DEFAULT_DATE), x="date", y="price", color="series",
                               label="Last 30 days: your price vs the nearby average (€/l)", height=260)
        my_day.submit(lambda d: (my_overview(d), my_history(d), EMPTY_RESULT, gr.update(visible=False)),
                      my_day, [overview, my_chart, my_card, my_feedback], api_name=False)
        my_run.click(on_my_run, my_day, [my_card, my_request_id, my_feedback], api_name=False)
        my_up.click(lambda rid: on_feedback(rid, +1), my_request_id, None, api_name=False)
        my_down.click(lambda rid: on_feedback(rid, -1), my_request_id, None, api_name=False)

    with gr.Tab("App (all stations)"):
        request_id = gr.State("")
        with gr.Row():
            station = gr.Dropdown(STATION_CHOICES, value=STATION_CHOICES[0][1], label="Your station")
            day = gr.Textbox(value=DEFAULT_DATE, label="Today's date (YYYY-MM-DD)",
                             info=f"Any day from {data.prices().index.min() + pd.Timedelta(days=data.MIN_HISTORY_DAYS):%Y-%m-%d} to {LAST_DATE:%Y-%m-%d}")
        with gr.Accordion("What-if: simulate a shock (optional)", open=False):
            brent_shock = gr.Slider(-30, 30, value=0, step=1, label="Brent change over the last 3 days (%)")
            price_bump = gr.Slider(-15, 15, value=0, step=1, label="All stations' prices jump today (cents)")
        raw_input = gr.Textbox(label="Request (built from the fields above; you can also type `station date`)",
                               value=build_input(STATION_CHOICES[0][1], DEFAULT_DATE, 0, 0))
        run_button = gr.Button("Recommend tomorrow's price", variant="primary")
        card = gr.Markdown()
        explanation = gr.Textbox(label="Agent's explanation", lines=3)
        with gr.Accordion("Component A: competitor-move forecast (raw output)", open=False):
            out_a = gr.JSON(label="Component A")
        status = gr.Markdown()
        with gr.Row():
            up = gr.Button("👍 Good recommendation")
            down = gr.Button("👎 Bad recommendation")
        for widget in (station, day, brent_shock, price_bump):
            widget.change(build_input, [station, day, brent_shock, price_bump], raw_input, api_name=False)
        run_button.click(on_run, raw_input, [card, out_a, explanation, status, request_id], api_name="run")
        up.click(lambda rid: on_feedback(rid, +1), request_id, None, api_name=False)
        down.click(lambda rid: on_feedback(rid, -1), request_id, None, api_name=False)

    with gr.Tab("Monitoring"):
        refresh = gr.Button("Refresh")
        alert_box = gr.Markdown()
        summary_table = gr.Dataframe(label="Summary", interactive=False)
        quality_plot = gr.LinePlot(x="time", y="value", color="signal", label="Quality over time", height=300)
        drift_table = gr.Dataframe(label=f"Drift: PSI of the last {monitor.WINDOW} requests against the reference set", interactive=False)
        routing_table = gr.Dataframe(label="Why cases were sent to the manager", interactive=False)
        bandit_table = gr.Dataframe(label="RL: explanation-style bandit (Thompson sampling). Simulated = LLM-judge warm-up "
                                          "(counts x0.5); real = 👍/👎 from this app's logs", interactive=False)
        gr.Markdown(f"<small>{LOG_TARGET}</small>")
        outputs = [alert_box, summary_table, quality_plot, drift_table, routing_table, bandit_table]
        refresh.click(on_refresh, None, outputs, api_name=False)
        demo.load(on_refresh, None, outputs, api_name=False)


if __name__ == "__main__":
    # Render gives the port in $PORT; locally it is 7860.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), css=CSS)
