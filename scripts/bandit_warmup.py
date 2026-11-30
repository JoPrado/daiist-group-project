"""
SIMULATED warm-up of the explanation-style bandit. `uv run python scripts/bandit_warmup.py [--n 8]`

For the first N reference inputs, the agent answers in each of the 3 styles; the LLM judge labels each
explanation good/bad, and the counts per style go to monitoring/bandit_prior.json. The bandit counts
each of these simulated verdicts as half a real vote (components/bandit.py), and real 👍/👎 from the
app's logs come on top. Agent and judge answers are cached, so re-running is free.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import env  # noqa: E402
import pipeline  # noqa: E402
from components import bandit, data, judge, tools  # noqa: E402
from components.agent import STYLES  # noqa: E402


def main(n: int) -> None:
    env.load_env()
    with (ROOT / "eval" / "reference.csv").open(newline="", encoding="utf-8") as f:
        inputs = [r["input"] for r in csv.DictReader(f)][:n]
    counts = {s: {"good": 0, "bad": 0} for s in STYLES}
    detail = []
    for i, raw in enumerate(inputs, 1):
        ctx = data.context(raw)
        for style in STYLES:
            result = pipeline.run(raw, style=style)
            a, b = result["outputs"]["component_a"], result["outputs"]["component_b"]
            if b["status"] != "ok":
                print(f"skip {raw} {style}: agent unavailable")
                continue
            facts = {"forecast": f"{a['prediction']} ({a['confidence']:.0%})", "competitors": tools.get_competitor_prices(ctx),
                     "brent": tools.get_brent_trend(ctx), "today_price": b["today_price"]}
            verdict = judge.judge(f"warmup-{i}-{style}", facts, b["final_price"], b["routing"], b["explanation"])
            counts[style][verdict["label"]] += 1
            detail.append({"input": raw, "style": style, "label": verdict["label"], "reason": verdict["reason"],
                           "explanation": b["explanation"]})
            print(f"{i}/{len(inputs)} {style:14s} {verdict['label']}")
    bandit.PRIOR_FILE.parent.mkdir(exist_ok=True)
    bandit.PRIOR_FILE.write_text(json.dumps(counts, indent=2), encoding="utf-8")
    (ROOT / "eval" / "bandit_warmup_detail.json").write_text(json.dumps(detail, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=8)
    main(parser.parse_args().n)
