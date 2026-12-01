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
import station_app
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


# --- My station tab: the app as one manager would use it (signs in, sees only their station) ---

def my_views(sid, day):
    """Everything on the station page that needs no AI call."""
    return (station_app.topbar(sid), station_app.overview(sid, day), station_app.map_html(sid, day),
            station_app.competitors(sid, day), station_app.history(sid, day), station_app.recent(sid, logbook.load()))


def on_login(station_id, pin, day):
    sid = station_app.check_login(station_id, pin)
    if sid is None:
        raise gr.Error("Wrong station code or PIN.")
    return (sid, gr.update(visible=False), gr.update(visible=True), *my_views(sid, day),
            station_app.EMPTY_RESULT, gr.update(visible=False))


def on_logout():
    return "", gr.update(visible=True), gr.update(visible=False), ""


def on_my_day(sid, day):
    return (*my_views(sid, day)[1:], station_app.EMPTY_RESULT, gr.update(visible=False))


def on_my_run(sid, day):
    if not sid:
        raise gr.Error("Please sign in first.")
    raw = f"{sid} {str(day).strip()[:10]}"
    record = serve(raw)
    return (station_app.result(record, raw), record["id"], gr.update(visible=True),
            station_app.recent(sid, logbook.load()))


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
    if missing := env.missing():
        gr.Markdown(f"⚠️ **Missing environment variables:** {', '.join(missing)}. See SETUP.md.")

    with gr.Tab("My station"):
        my_sid = gr.State("")
        my_request_id = gr.State("")
        with gr.Column(visible=True) as login_view:
            with gr.Column(elem_id="ps-login"):
                gr.HTML(station_app.LOGIN_HEAD)
                login_station = gr.Dropdown(station_app.STATION_CHOICES, value=station_app.DEMO_STATION,
                                            label="Station")
                login_pin = gr.Textbox(label="PIN", type="password", placeholder="4 digits")
                login_button = gr.Button("Sign in", variant="primary")
                gr.HTML(station_app.LOGIN_FOOT)
        with gr.Column(visible=False) as app_view:
            with gr.Row(equal_height=True):
                with gr.Column(scale=6):
                    my_topbar = gr.HTML()
                with gr.Column(scale=1, min_width=110):
                    logout_button = gr.Button("Sign out", size="sm", variant="secondary")
            my_overview = gr.HTML()
            with gr.Row(equal_height=True):
                with gr.Column(scale=3):
                    my_map = gr.HTML()
                with gr.Column(scale=2):
                    my_competitors = gr.HTML()
            with gr.Row(equal_height=True):
                with gr.Column(scale=3):
                    my_run = gr.Button("⛽ Get tomorrow's price", variant="primary", size="lg")
                with gr.Column(scale=1, min_width=170):
                    with gr.Accordion("Demo: change today's date", open=False):
                        my_day = gr.Textbox(value=DEFAULT_DATE, show_label=False, placeholder="YYYY-MM-DD")
            my_card = gr.HTML(station_app.EMPTY_RESULT)
            with gr.Row(visible=False) as my_feedback:
                gr.Markdown("**Was this recommendation helpful?**")
                my_up = gr.Button("👍 Yes", size="sm")
                my_down = gr.Button("👎 No", size="sm")
            with gr.Row(equal_height=True):
                with gr.Column(scale=3):
                    my_chart = gr.LinePlot(x="date", y="price", color="series", height=280,
                                           label="Last 30 days: your price vs the nearby average (€/l)")
                with gr.Column(scale=2):
                    my_recent = gr.HTML()
        views = [my_topbar, my_overview, my_map, my_competitors, my_chart, my_recent]
        for trigger in (login_button.click, login_pin.submit):
            trigger(on_login, [login_station, login_pin, my_day],
                    [my_sid, login_view, app_view, *views, my_card, my_feedback], api_name=False)
        logout_button.click(on_logout, None, [my_sid, login_view, app_view, login_pin], api_name=False)
        my_day.submit(on_my_day, [my_sid, my_day], [*views[1:], my_card, my_feedback], api_name=False)
        my_run.click(on_my_run, [my_sid, my_day], [my_card, my_request_id, my_feedback, my_recent], api_name=False)
        my_up.click(lambda rid: on_feedback(rid, +1), my_request_id, None, api_name=False)
        my_down.click(lambda rid: on_feedback(rid, -1), my_request_id, None, api_name=False)

    with gr.Tab("App (all stations)"):
        gr.Markdown(f"# ⛽ {TITLE}\n{DESCRIPTION}")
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
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), css=station_app.CSS,
                theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"))
