"""
LLM judge for component B's free-text explanation. Checked against the team's own labels
(eval/human_labels.csv) in evaluate.py.

The judge sees the facts the agent had (forecast, competitor prices, Brent, rules), the final price
and routing, and the explanation, and labels it "good" or "bad" with the rubric below. Its answers
are cached in eval/judge_cache.json so the evaluation is reproducible and cheap to re-run.
"""

import hashlib
import json
import os
from pathlib import Path

from components import agent

ROOT = Path(__file__).resolve().parents[1]
CACHE_FILE = ROOT / "eval" / "judge_cache.json"
JUDGE_VERSION = "judge-v1"
# A different model from the agent's, so the judge does not grade its own writing.
JUDGE_MODEL = "gemini-3.1-flash-lite"

RUBRIC = """You are checking an explanation written by an AI pricing assistant for a petrol station manager.

An explanation is GOOD only if ALL of these hold:
1. Consistent: it matches the final price and the routing (it does not argue for a different action).
2. Grounded: every number it cites appears in the FACTS (small rounding is fine); nothing is invented.
3. Justified: it gives at least one real reason from the facts (the forecast, competitor prices or Brent).
4. Useful: a manager can act on it in a few seconds (at most about 3 sentences, no filler).
Otherwise it is BAD.

Answer with JSON only: {"label": "good" or "bad", "reason": "<one short sentence>"}"""


def _cache() -> dict:
    return json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.is_file() else {}


def judge(case_id: str, facts: dict, final_price: float, routing: str, explanation: str) -> dict:
    payload = json.dumps({"FACTS": facts, "FINAL_PRICE": final_price, "ROUTING": routing, "EXPLANATION": explanation},
                         ensure_ascii=False, sort_keys=True)
    key = hashlib.sha256((JUDGE_VERSION + JUDGE_MODEL + payload).encode()).hexdigest()[:24]
    cache = _cache()
    if key in cache:
        return cache[key]
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    response = agent._generate(
        client, JUDGE_MODEL, payload,
        types.GenerateContentConfig(system_instruction=RUBRIC, temperature=0, response_mime_type="application/json"),
        patient=True)
    try:
        out = json.loads(response.text)
        label = "good" if str(out.get("label", "")).lower().strip() == "good" else "bad"
        result = {"id": case_id, "label": label, "reason": str(out.get("reason", ""))[:300]}
    except (json.JSONDecodeError, AttributeError, TypeError):
        result = {"id": case_id, "label": "bad", "reason": f"unparseable judge answer: {response.text[:100]!r}"}
    meta = response.usage_metadata
    result["tokens"] = int((meta.total_token_count or 0) if meta else 0)
    cache[key] = result
    CACHE_FILE.write_text(json.dumps(cache, indent=1, sort_keys=True), encoding="utf-8")
    return result
