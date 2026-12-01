"""
Component B (agentic LLM): turns component A's forecast into tomorrow's price, a routing and an explanation.

Gemini with function calling. The agent must check facts with tools (competitor prices, Brent, the
pricing rules, the most profitable price given the forecast) and finish by calling `submit_recommendation`, so its output is always structured.
Every function call is forced (mode ANY), and the loop stops after MAX_TURNS.

Model: gemini-3.5-flash-lite (chosen on 30 Nov 2026 over 3.1 Flash-Lite and 3.8 Flash: equally correct tool
use as 3.1, 2-3 s per request, while 3.8 Flash took 60 s and ~5k thinking tokens; the 2.5 models are closed
to new users). If it fails with a quota or availability error, BACKUP_MODEL answers instead, and
`model_used` records which one did. Batch runs wait and retry on rate limits (429).

If Gemini is still unavailable (no key, quota, network) the request gets an answer anyway: a deterministic
fallback price, always sent to the manager, marked `status: "fallback"`.

Batch runs (evaluation, reference set, drift demo) reuse earlier answers from cache/agent_cache.json,
keyed by input, prompt version, model and forecaster version, so they are reproducible and do not
spend the free quota again. The live app never reads the cache.
"""

import hashlib
import json
import os
import threading
import time
from pathlib import Path

from components import data, tools

ROOT = Path(__file__).resolve().parents[1]
CACHE_FILE = ROOT / "cache" / "agent_cache.json"

PROMPT_VERSION = "v2"  # v2: get_best_price tool, aims at the most profitable price
DEFAULT_MODEL = "gemini-3.5-flash-lite"
BACKUP_MODEL = "gemini-3.1-flash-lite"
MAX_TURNS = 8
TEMPERATURE = 0.2

# Paid-tier list prices (USD per million tokens) of gemini-3.5-flash-lite on 30 Nov 2026, used to report
# what a request would cost outside the free tier (the free tier costs 0). Thinking tokens are billed as
# output. The backup (3.1 Flash-Lite, $0.25 input) is costed at the same rates: a slight overestimate.
USD_PER_M_INPUT = 0.30
USD_PER_M_OUTPUT = 2.50
USD_PER_EUR = 1.10

# Explanation styles (the RL bonus chooses among them; "plain" is the default).
STYLES = {
    "plain": "Write the explanation as 2-3 short plain sentences.",
    "numbers_first": "Start the explanation with the key numbers (forecast and its probability, competitor mean, Brent change), then the action, in at most 3 short sentences.",
    "action_first": "Start the explanation with the action in imperative form (e.g. 'Raise to 1.749.'), then the two strongest reasons, in at most 3 short sentences.",
}

SYSTEM_PROMPT = """You are a pricing assistant for the manager of one Gasolina 95 station in central Madrid (inside the M-30).
Every evening you recommend tomorrow's pump price in euros per litre, tax included, with 3 decimals.

You receive a forecast from a machine-learning model: whether the mean price of the station's 5 nearest
competitors will go UP (more than +0.5 cent), stay FLAT, or go DOWN (more than -0.5 cent) tomorrow,
with the model's probability for each class.

Steps:
1. Call get_competitor_prices, get_brent_trend and get_best_price.
2. Decide a price. get_best_price returns the most profitable price within the rules, given where the
   competitors are expected to be tomorrow: cheaper sells more litres, dearer earns more per litre, and it
   balances the two. Use its best_price as your price unless the facts give a clear reason not to (for
   example Brent moved sharply, or competitor prices look wrong); if you depart from it, say why and send
   the case to the manager. Brent reaches pump prices with a lag of days to weeks.
3. Call check_rules with your price. If it is not ok, change the price and check again.
4. Call submit_recommendation exactly once. Choose routing "send_to_manager" when you are unsure, when the
   data look unusual (Brent moved sharply, prices jumped, the forecast contradicts the facts), or when no
   price meets the rules; otherwise choose "auto".

The explanation is for the manager, in English. {style} Use only numbers returned by the tools or the
forecast; never invent data."""

FUNCTIONS = [
    {"name": "get_competitor_prices",
     "description": "Today's price of the station and of its 5 nearest competitors, their changes over 1 and 7 days, "
                    "the competitors' mean and minimum, and the station's usual gap to the competitors' mean.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "get_brent_trend",
     "description": "Latest Brent crude price (USD/bbl and EUR/litre), its change over 3, 7 and 30 days, the unit cost it "
                    "implies and the lowest allowed pump price.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "get_best_price",
     "description": "The most profitable price for tomorrow within the rules, given the forecast: competitors' expected "
                    "prices tomorrow, and the expected litres, margin and profit at the best price and at today's price.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "check_rules",
     "description": "Checks a proposed price for tomorrow against the rules: not below the cost floor, and at most "
                    "5 cents above or below today's price. Returns violations and the allowed range.",
     "parameters": {"type": "object", "properties": {
         "proposed_price": {"type": "number", "description": "Proposed pump price for tomorrow, EUR/litre, tax included."}},
         "required": ["proposed_price"]}},
    {"name": "submit_recommendation",
     "description": "Submit the final recommendation. Call exactly once, at the end.",
     "parameters": {"type": "object", "properties": {
         "recommended_price": {"type": "number", "description": "Tomorrow's pump price, EUR/litre, tax included, 3 decimals."},
         "routing": {"type": "string", "enum": ["auto", "send_to_manager"]},
         "explanation": {"type": "string", "description": "2-3 sentences for the manager."}},
         "required": ["recommended_price", "routing", "explanation"]}},
]

_lock = threading.Lock()
_cache: dict | None = None


def model_name() -> str:
    return os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_MODEL


def version(style: str = "plain") -> str:
    return f"{model_name()}|prompt-{PROMPT_VERSION}|style-{style}"


# --- Cache (batch runs only) ------------------------------------------------------------

def _load_cache() -> dict:
    global _cache
    if _cache is None:
        _cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.is_file() else {}
    return _cache


def _key(raw_input: str, forecast: dict, style: str, forecaster_version: str) -> str:
    blob = json.dumps([str(raw_input).strip(), PROMPT_VERSION, style, model_name(), forecaster_version,
                       forecast["prediction"], forecast["confidence"]], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def _save(key: str, value: dict) -> None:
    with _lock:
        cache = _load_cache()
        cache[key] = value
        CACHE_FILE.parent.mkdir(exist_ok=True)
        CACHE_FILE.write_text(json.dumps(cache, indent=1, sort_keys=True), encoding="utf-8")


# --- The agent ---------------------------------------------------------------------------

def _execute(ctx: data.Context, name: str, args: dict, forecast: dict) -> dict:
    if name == "get_competitor_prices":
        return tools.get_competitor_prices(ctx)
    if name == "get_brent_trend":
        return tools.get_brent_trend(ctx)
    if name == "get_best_price":
        return tools.get_best_price(ctx, forecast["probabilities"])
    if name == "check_rules":
        return tools.check_rules(ctx, float(args.get("proposed_price", 0)))
    return {"error": f"unknown tool {name}"}


def _user_message(ctx: data.Context, forecast: dict) -> str:
    p = forecast["probabilities"]
    return (
        f"Station {ctx.station_id} ({ctx.brand}). Today is {ctx.date:%A %Y-%m-%d}; recommend the price for tomorrow.\n"
        f"Forecast for the competitors' mean price tomorrow: {forecast['prediction'].upper()} "
        f"(probabilities: up {p.get('up', 0):.0%}, flat {p.get('flat', 0):.0%}, down {p.get('down', 0):.0%})."
    )


def _retryable(error: Exception) -> bool:
    text = str(error)
    return any(code in text for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "404", "NOT_FOUND"))


def _generate(client, model: str, contents, config, patient: bool):
    """One Gemini call. Batch runs (patient) wait out per-minute rate limits; the live app does not."""
    for attempt in range(6 if patient else 1):
        try:
            return client.models.generate_content(model=model, contents=contents, config=config)
        except Exception as error:  # noqa: BLE001
            if not (patient and ("429" in str(error) or "RESOURCE_EXHAUSTED" in str(error))) or attempt == 5:
                raise
            time.sleep(15 * (attempt + 1))


def _call_gemini(ctx: data.Context, forecast: dict, style: str, model: str, patient: bool = False) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT.format(style=STYLES[style]),
        temperature=TEMPERATURE,
        tools=[types.Tool(function_declarations=[
            types.FunctionDeclaration(name=f["name"], description=f["description"], parameters_json_schema=f["parameters"])
            for f in FUNCTIONS])],
        tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="ANY")),
    )
    contents = [types.Content(role="user", parts=[types.Part(text=_user_message(ctx, forecast))])]
    tools_called: list[str] = []
    usage = {"input": 0, "output": 0}
    for _ in range(MAX_TURNS):
        response = _generate(client, model, contents, config, patient)
        meta = response.usage_metadata
        if meta:
            usage["input"] += meta.prompt_token_count or 0
            usage["output"] += (meta.candidates_token_count or 0) + (getattr(meta, "thoughts_token_count", 0) or 0)
        calls = response.function_calls or []
        if not calls:
            raise RuntimeError("the model answered without calling a function")
        contents.append(response.candidates[0].content)
        replies = []
        for call in calls:
            args = dict(call.args or {})
            tools_called.append(call.name)
            if call.name == "submit_recommendation":
                return {"submission": args, "tools_called": tools_called, "usage": usage, "model": model}
            replies.append(types.Part.from_function_response(name=call.name, response=_execute(ctx, call.name, args, forecast)))
        contents.append(types.Content(role="user", parts=replies))
    raise RuntimeError(f"no recommendation after {MAX_TURNS} turns")


def fallback_price(ctx: data.Context, forecast: dict) -> float:
    """Deterministic price: the most profitable price within the rules given the forecast (get_best_price)."""
    return tools.clip_to_rules(ctx, tools.get_best_price(ctx, forecast["probabilities"])["best_price"]["price"])


def recommend(ctx: data.Context, forecast: dict, raw_input: str, *, style: str = "plain",
              use_cache: bool = False, forecaster_version: str = "") -> dict:
    """Component B's output for one request."""
    key = _key(raw_input, forecast, style, forecaster_version)
    if use_cache and key in _load_cache():
        return _load_cache()[key] | {"cached": True}

    started = time.perf_counter()
    try:
        if not os.environ.get("GEMINI_API_KEY", "").strip():
            raise RuntimeError("GEMINI_API_KEY is not set")
        try:
            result = _call_gemini(ctx, forecast, style, model_name(), patient=use_cache)
        except Exception as error:  # noqa: BLE001
            if not _retryable(error) or model_name() == BACKUP_MODEL:
                raise
            result = _call_gemini(ctx, forecast, style, BACKUP_MODEL, patient=use_cache)
        sub = result["submission"]
        price = round(float(sub["recommended_price"]), 3)
        out = {
            "status": "ok",
            "model_used": result["model"],
            "recommended_price": price,
            "agent_routing": "send_to_manager" if sub.get("routing") == "send_to_manager" else "auto",
            "explanation": str(sub.get("explanation", "")).strip(),
            "tools_called": result["tools_called"],
            "input_tokens": result["usage"]["input"],
            "output_tokens": result["usage"]["output"],
        }
    except Exception as error:  # noqa: BLE001 - any failure falls back, and says why
        out = {
            "status": "fallback",
            "model_used": None,
            "recommended_price": fallback_price(ctx, forecast),
            "agent_routing": "send_to_manager",
            "explanation": f"The AI assistant was unavailable ({type(error).__name__}: {str(error)[:120]}). "
                           "This is the most profitable price within the rules given the forecast (get_best_price); please check it.",
            "tools_called": [],
            "input_tokens": 0,
            "output_tokens": 0,
        }
    out["tokens"] = out["input_tokens"] + out["output_tokens"]
    out["cost_eur"] = round((out["input_tokens"] * USD_PER_M_INPUT + out["output_tokens"] * USD_PER_M_OUTPUT) / 1e6 / USD_PER_EUR, 6)
    out["agent_latency_s"] = round(time.perf_counter() - started, 3)
    out["style"] = style
    out["cached"] = False
    if use_cache and out["status"] == "ok":
        _save(key, out)
    return out
