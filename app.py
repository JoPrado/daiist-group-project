"""
The app: an App tab and a Monitoring tab. `uv run python app.py`

Keep the logic in pipeline.py (or your own modules); this file only wires it to
the interface and the logs. Keep `serve()` and the `/run` endpoint: check.py
calls `serve()` locally and `/run` on your deployed app, with one input from
eval/cases.csv (text, or a file path).
"""

import json
import os
import time

import gradio as gr
import pandas as pd

import env
import logbook
import monitor
import pipeline
from components import bandit, data

env.load_env()
LOG_TARGET = logbook.start()

TITLE = "Madrid Pump Pricing Assistant"
DESCRIPTION = (
    "For the manager of a Gasolina 95 station in central Madrid (inside the M-30): a model forecasts whether "
    "nearby competitors will move their price tomorrow, and an AI agent checks the facts and recommends "
    "tomorrow's price, or sends the case to you."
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


def recommendation_card(record: dict) -> str:
    a, b = record["outputs"]["component_a"], record["outputs"]["component_b"]
    if b.get("status") == "refused":
        return f"### ⛔ Out of scope\n{b['explanation']}"
    arrow = {"up": "⬆️", "down": "⬇️", "flat": "➡️"}[a["prediction"]]
    change = b["price_change_cents"]
    lines = [
        f"## Tomorrow: **{b['final_price']:.3f} €/l**  ({change:+.1f} c vs today's {b['today_price']:.3f})",
        f"**Competitors tomorrow (forecast):** {arrow} {a['prediction']} · confidence {a['confidence']:.0%}",
    ]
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
        recommendation_card(record),
        outputs["component_a"],
        b.get("explanation", ""),
        status,
        record["id"],
    )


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

    with gr.Tab("App"):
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
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
