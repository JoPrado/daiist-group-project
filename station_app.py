"""
The "My station" page: the product as one station manager would use it.

Only rendering lives here (HTML, CSS, the map and the chart data). app.py wires it to the
pipeline, the logs and the bandit, exactly like the other tabs.
"""

import html
import json
import os

import pandas as pd

from components import data, economics, tools

STATIONS = data.stations()
DEMO_PIN = os.environ.get("STATION_PIN", "1234")  # demo sign-in only: no accounts, nothing personal stored
DEMO_STATION = os.environ.get("MY_STATION", "4500")
if DEMO_STATION not in STATIONS.index:
    DEMO_STATION = STATIONS.index[0]

CSS = """
.ps {font-family: inherit; color: #0f172a;}
.ps * {box-sizing: border-box;}
.ps-hero {display:flex; align-items:center; gap:16px; padding:20px 22px; border-radius:18px;
  background:linear-gradient(135deg,#0f766e 0%,#115e59 55%,#134e4a 100%);}
.ps-hero, .ps-hero * {color:#fff !important;}
.ps-logo {width:54px; height:54px; border-radius:14px; background:rgba(255,255,255,.16); display:flex;
  align-items:center; justify-content:center; font-size:28px; flex-shrink:0;}
.ps-hero h2 {margin:0; font-size:22px;}
.ps-hero p {margin:2px 0 0; opacity:.85; font-size:14px;}
.ps-hero .ps-date {margin-left:auto; text-align:right; font-size:13px; opacity:.9;}
.ps-hero .ps-date b {display:block; font-size:16px;}
.ps-kpis {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin-top:14px;}
.ps-kpi {background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:14px 16px;}
.ps-kpi span, .ps-label {display:block; font-size:12px; color:#64748b; text-transform:uppercase; letter-spacing:.04em;}
.ps-kpi b {display:block; font-size:22px; margin-top:4px; color:#0f172a;}
.ps-kpi small {color:#64748b;}
.ps-card {background:#fff; border:1px solid #e2e8f0; border-radius:16px; padding:18px 20px; height:100%;}
.ps-card h3 {margin:0 0 10px; font-size:15px; color:#334155;}
.ps-row {display:flex; align-items:center; gap:10px; padding:8px 0; border-top:1px solid #f1f5f9; font-size:14px;}
.ps-row:first-of-type {border-top:none;}
.ps-row .ps-name {flex:1; color:#0f172a; min-width:0;}
.ps-row .ps-name small {display:block; color:#94a3b8; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.ps-row .ps-price {font-weight:600; width:64px; text-align:right; color:#0f172a;}
.ps-row.ps-me {background:#f0fdfa; border-radius:10px; padding:8px 10px; margin:2px -10px;}
.ps-diff {font-size:12px; width:86px; text-align:right; white-space:nowrap;}
.ps-up {color:#b91c1c;} .ps-down {color:#15803d;} .ps-flat {color:#64748b;}
.ps-gain {color:#15803d;} .ps-loss {color:#b91c1c;}
.ps-result {border-radius:18px; padding:22px; background:#fff; border:1px solid #e2e8f0;}
.ps-top {display:flex; align-items:flex-end; gap:18px; flex-wrap:wrap;}
.ps-big {font-size:46px; font-weight:700; line-height:1; color:#0f172a;}
.ps-big small {font-size:18px; font-weight:500; color:#64748b;}
.ps-chip {display:inline-block; padding:5px 12px; border-radius:999px; font-size:13px; font-weight:600;
  background:#e0f2fe; color:#075985;}
.ps-status {margin-top:16px; padding:12px 14px; border-radius:12px; font-size:14px;}
.ps-status.ok {background:#ecfdf5; color:#065f46; border:1px solid #a7f3d0;}
.ps-status.review {background:#fffbeb; color:#92400e; border:1px solid #fde68a;}
.ps-status ul {margin:6px 0 0 18px; padding:0;}
.ps-grid {display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:16px;}
.ps-box {background:#f8fafc; border-radius:12px; padding:12px 14px; font-size:14px; color:#334155;}
.ps-box .ps-label {margin-bottom:6px;}
.ps-bar {display:flex; height:8px; border-radius:999px; overflow:hidden; margin:8px 0 4px; background:#e2e8f0;}
.ps-why {margin-top:16px; font-size:15px; line-height:1.5; color:#1e293b;}
.ps-note {font-size:12px; color:#94a3b8; margin-top:12px;}
.ps-empty {text-align:center; color:#64748b; padding:26px; border:2px dashed #e2e8f0; border-radius:16px; font-size:15px;}
.ps-map {width:100%; height:390px; border:0; border-radius:16px; display:block;}
.ps-mapcard {background:#fff; border:1px solid #e2e8f0; border-radius:16px; padding:6px; height:100%;}
.ps-topbar {display:flex; align-items:center; gap:12px; padding:10px 4px;}
.ps-brand {display:flex; align-items:center; gap:10px; font-weight:700; font-size:18px; color:#0f172a;}
.ps-brand i {font-style:normal; width:36px; height:36px; border-radius:10px; background:#0f766e; display:flex;
  align-items:center; justify-content:center; font-size:19px;}
.ps-brand small {display:block; font-weight:500; font-size:12px; color:#64748b;}
.ps-user {margin-left:auto; display:flex; align-items:center; gap:10px; font-size:13px; color:#334155; text-align:right;}
.ps-user small {display:block; color:#94a3b8;}
.ps-avatar {width:36px; height:36px; border-radius:50%; background:#ccfbf1; color:#0f766e; font-weight:700;
  display:flex; align-items:center; justify-content:center;}
.ps-hist {display:flex; align-items:center; gap:10px; padding:9px 0; border-top:1px solid #f1f5f9; font-size:14px; color:#0f172a;}
.ps-hist:first-of-type {border-top:none;}
.ps-hist .ps-when {flex:1; color:#334155;} .ps-hist .ps-when small {display:block; color:#94a3b8;}
.ps-tag {font-size:11px; font-weight:600; padding:3px 8px; border-radius:999px;}
.ps-tag.ok {background:#dcfce7; color:#166534;} .ps-tag.review {background:#fef3c7; color:#92400e;}
#ps-login {max-width:420px; margin:48px auto 24px; background:#fff; border:1px solid #e2e8f0; border-radius:22px;
  padding:30px 30px 22px; box-shadow:0 20px 50px -20px rgba(15,23,42,.25);}
.ps-login-head {text-align:center; margin-bottom:6px;}
.ps-login-head .ps-logo {background:linear-gradient(135deg,#0f766e,#134e4a); margin:0 auto 12px; width:64px; height:64px;
  border-radius:18px; font-size:32px;}
.ps-login-head h2 {margin:0; font-size:22px; color:#0f172a;}
.ps-login-head p {margin:6px 0 0; color:#64748b; font-size:14px;}
.ps-login-foot {text-align:center; font-size:12px; color:#94a3b8; margin-top:4px;}
#ps-signout {max-width:110px; margin-left:auto;}
@media (max-width: 760px) {.ps-kpis {grid-template-columns:repeat(2,1fr);} .ps-grid {grid-template-columns:1fr;}}
"""

LOGIN_HEAD = """<div class='ps'><div class='ps-login-head'><div class='ps-logo'>⛽</div>
<h2>Pump Pricing Assistant</h2><p>Sign in to see tomorrow's price for your station.</p></div></div>"""
LOGIN_FOOT = (f"<div class='ps ps-login-foot'>Demo sign-in: any of our 20 station codes (e.g. {DEMO_STATION}), "
              f"PIN {DEMO_PIN}. No accounts or personal data are stored.</div>")
EMPTY_RESULT = ("<div class='ps'><div class='ps-empty'>Press <b>Get tomorrow's price</b> and the assistant will "
                "check your competitors and the oil market for you.</div></div>")
STATION_CHOICES = [(f"{sid} · {str(r.brand).title()} · {str(r.address).title()}", sid) for sid, r in STATIONS.iterrows()]


def check_login(station_id: str, pin: str) -> str | None:
    """The station id if the demo credentials are right, else None."""
    sid = str(station_id or "").strip()
    return sid if sid in STATIONS.index and str(pin or "").strip() == DEMO_PIN else None


def _cents(x: float) -> str:
    return f"{x * 100:+.1f} c"


def _cls(x: float) -> str:
    return "ps-up" if x > 0.0005 else "ps-down" if x < -0.0005 else "ps-flat"


def _label(sid: str) -> tuple[str, str]:
    if sid in STATIONS.index:
        r = STATIONS.loc[sid]
        return str(r.brand).title(), str(r.address).title()
    return "Station", sid


def topbar(sid: str) -> str:
    brand, address = _label(sid)
    return f"""<div class='ps'><div class='ps-topbar'>
  <div class='ps-brand'><i>⛽</i><div>Pump Pricing Assistant<small>Gasolina 95 · Madrid</small></div></div>
  <div class='ps-user'><div>Station manager<small>{html.escape(brand)} · {html.escape(address)}</small></div>
  <div class='ps-avatar'>{html.escape(brand[:1])}</div></div></div></div>"""


def _context(sid: str, day: str):
    return data.context(f"{sid} {str(day).strip()[:10]}")


def overview(sid: str, day: str) -> str:
    """Header and today's key numbers (no AI call)."""
    try:
        ctx = _context(sid, day)
    except Exception as error:  # noqa: BLE001
        return f"<div class='ps'><div class='ps-empty'>No data for {html.escape(str(day))}: {html.escape(str(error))}</div></div>"
    comp, brent = tools.get_competitor_prices(ctx), tools.get_brent_trend(ctx)
    me = comp["own_station"]
    brand, address = _label(sid)
    gap = me["price_today"] - comp["competitor_mean_today"]
    return f"""<div class='ps'>
  <div class='ps-hero'><div class='ps-logo'>⛽</div>
    <div><h2>{html.escape(brand)} · {html.escape(address)}</h2><p>Gasolina 95 · Madrid, inside the M-30 · station {html.escape(sid)}</p></div>
    <div class='ps-date'>Today<b>{pd.Timestamp(ctx.date):%a %d %b %Y}</b></div></div>
  <div class='ps-kpis'>
    <div class='ps-kpi'><span>Your price</span><b>{me['price_today']:.3f} €</b><small class='{_cls(me['change_1d'])}'>{_cents(me['change_1d'])} since yesterday</small></div>
    <div class='ps-kpi'><span>Nearby average</span><b>{comp['competitor_mean_today']:.3f} €</b><small>you are {_cents(gap)}</small></div>
    <div class='ps-kpi'><span>Cheapest nearby</span><b>{comp['competitor_min_today']:.3f} €</b><small>you are {_cents(me['price_today'] - comp['competitor_min_today'])}</small></div>
    <div class='ps-kpi'><span>Brent crude</span><b>${brent['brent_usd_per_barrel']:.1f}</b><small class='{_cls(brent['change_3d_pct'] / 100)}'>{brent['change_3d_pct']:+.1f} % in 3 days</small></div>
  </div></div>"""


def _rows(sid: str, day: str) -> list[dict]:
    ctx = _context(sid, day)
    comp = tools.get_competitor_prices(ctx)
    me = comp["own_station"]
    rows = [{**c, "me": False} for c in comp["competitors"]]
    rows.append({"station_id": sid, "price_today": me["price_today"], "change_1d": me["change_1d"], "me": True})
    for r in rows:
        r["brand"], r["address"] = _label(r["station_id"])
        r["diff"] = r["price_today"] - me["price_today"]
        if r["station_id"] in STATIONS.index:
            r["lat"], r["lon"] = float(STATIONS.loc[r["station_id"], "lat"]), float(STATIONS.loc[r["station_id"], "lon"])
    return sorted(rows, key=lambda r: r["price_today"])


def competitors(sid: str, day: str) -> str:
    try:
        rows = _rows(sid, day)
    except Exception:  # noqa: BLE001
        return ""
    body = "".join(
        f"<div class='ps-row{' ps-me' if r['me'] else ''}'>"
        f"<div class='ps-name'>{'⭐ You' if r['me'] else html.escape(r['brand'])}<small>{html.escape(r['address'])}</small></div>"
        f"<div class='ps-diff {_cls(r['change_1d'])}'>{_cents(r['change_1d'])} today</div>"
        f"<div class='ps-diff {_cls(-r['diff'])}'>{'' if r['me'] else _cents(r['diff']) + ' vs you'}</div>"
        f"<div class='ps-price'>{r['price_today']:.3f}</div></div>" for r in rows)
    return f"<div class='ps'><div class='ps-card'><h3>Your 5 nearest competitors, cheapest first</h3>{body}</div></div>"


def map_html(sid: str, day: str) -> str:
    """A Leaflet map in an iframe (Gradio does not run scripts inside gr.HTML), one price pin per station."""
    try:
        rows = [r for r in _rows(sid, day) if "lat" in r]
    except Exception:  # noqa: BLE001
        return ""
    pins = [{"lat": r["lat"], "lon": r["lon"], "me": r["me"], "price": f"{r['price_today']:.3f}",
             "title": f"{'You · ' if r['me'] else ''}{r['brand']} · {r['address']}",
             "cheaper": (not r["me"]) and r["diff"] < -0.0005, "shift": 0} for r in rows]
    for i, p in enumerate(pins):  # stations a few metres apart: stack their labels instead of overlapping
        p["shift"] = 26 * sum(abs(p["lat"] - q["lat"]) < 0.0008 and abs(p["lon"] - q["lon"]) < 0.0012 for q in pins[:i])
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#m{{height:100%;margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}}
.pin{{background:#fff;border:2px solid #334155;border-radius:999px;padding:3px 9px;font-size:12px;font-weight:700;
color:#0f172a;white-space:nowrap;box-shadow:0 4px 10px rgba(0,0,0,.18);transform:translate(-50%,-50%);display:inline-block}}
.pin.me{{background:#0f766e;border-color:#0f766e;color:#fff;font-size:13px}}
.pin.cheaper{{border-color:#dc2626;color:#b91c1c}}
.legend{{background:#fff;padding:6px 10px;border-radius:10px;font-size:12px;color:#334155;box-shadow:0 2px 8px rgba(0,0,0,.15)}}
.legend b{{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 4px -1px 8px}}</style></head>
<body><div id="m"></div><script>
const pins = {json.dumps(pins)};
const map = L.map('m', {{zoomControl: true, scrollWheelZoom: false}});
const esri = 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/';
L.tileLayer(esri + 'World_Light_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}',
  {{attribution: 'Tiles &copy; Esri, HERE, Garmin, &copy; OpenStreetMap contributors', maxZoom: 16}}).addTo(map);
L.tileLayer(esri + 'World_Light_Gray_Reference/MapServer/tile/{{z}}/{{y}}/{{x}}', {{maxZoom: 16}}).addTo(map);
const pts = [];
pins.forEach(p => {{
  const cls = 'pin' + (p.me ? ' me' : '') + (p.cheaper ? ' cheaper' : '');
  const icon = L.divIcon({{className: '', html: `<div class="${{cls}}" style="margin-top:${{p.shift}}px">${{p.me ? '⭐ ' : ''}}${{p.price}}</div>`}});
  L.marker([p.lat, p.lon], {{icon, zIndexOffset: p.me ? 1000 : 0}}).addTo(map).bindTooltip(p.title);
  pts.push([p.lat, p.lon]);
}});
map.fitBounds(pts, {{padding: [45, 45], maxZoom: 16}});
const legend = L.control({{position: 'bottomleft'}});
legend.onAdd = () => {{ const d = L.DomUtil.create('div', 'legend');
  d.innerHTML = '<b style="background:#0f766e"></b>You<b style="background:#dc2626"></b>Cheaper than you<b style="background:#334155"></b>Dearer';
  return d; }};
legend.addTo(map);
</script></body></html>"""
    return f"<div class='ps'><div class='ps-mapcard'><iframe class='ps-map' srcdoc=\"{html.escape(page, quote=True)}\"></iframe></div></div>"


def history(sid: str, day: str) -> pd.DataFrame:
    """Your price vs the nearby average over the last 30 days, for the line chart."""
    try:
        ctx = _context(sid, day)
    except Exception:  # noqa: BLE001
        return pd.DataFrame({"date": [], "price": [], "series": []})
    window = ctx.prices.loc[:ctx.date].tail(30)
    frame = pd.DataFrame({"Your price": window[sid], "Nearby average": window[ctx.competitors].mean(axis=1)})
    frame.index.name = "date"
    return frame.reset_index().melt(id_vars="date", var_name="series", value_name="price")


def recent(sid: str, logs: pd.DataFrame) -> str:
    """The station's last recommendations from the app's own logs."""
    items = ""
    if logs is not None and not logs.empty and "input_summary" in logs:
        mine = logs[logs["input_summary"].astype(str).str.startswith(f"station {sid} ")].tail(6).iloc[::-1]
        for _, r in mine.iterrows():
            b = (r["outputs"] or {}).get("component_b", {}) if isinstance(r["outputs"], dict) else {}
            if "final_price" not in b:
                continue
            day = str(r["input_summary"]).split(",")[-1].strip()
            tag = "<span class='ps-tag review'>Reviewed</span>" if r["review"] else "<span class='ps-tag ok'>Auto</span>"
            fb = {1: " 👍", -1: " 👎"}.get(int(r["feedback"]) if pd.notna(r.get("feedback")) else 0, "")
            items += (f"<div class='ps-hist'><div class='ps-when'>For the day after {html.escape(day)}"
                      f"<small>asked {pd.Timestamp(r['timestamp']):%d %b, %H:%M}{fb}</small></div>{tag}"
                      f"<div class='ps-price' style='font-weight:600'>{b['final_price']:.3f}</div></div>")
    if not items:
        items = "<div class='ps-note'>No recommendations yet for your station.</div>"
    return f"<div class='ps'><div class='ps-card'><h3>Recent recommendations</h3>{items}</div></div>"


def result(record: dict, raw_input: str) -> str:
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
        u = best["if_price_unchanged"]
        comp = [best["expected_competitor_mean_tomorrow"]]  # only for the label below
        p_new = next((x for x in (best["best_price"],) if abs(x["price"] - price) < 0.0005), None)
        if p_new is None:  # the final price is not the tool's: score it with the same simulated model
            ctx = data.context(raw_input)
            move = best["expected_competitor_move_eur"]
            expected = [float(x) + move for x in ctx.prices.loc[ctx.date, ctx.competitors]]
            p_new = {"profit_eur": economics.simulated_profit(price, expected),
                     "litres": round(economics.simulated_litres(price, expected))}
        delta = p_new["profit_eur"] - u["profit_eur"]
        profit = (f"<div class='ps-box'><span class='ps-label'>Expected profit tomorrow (simulated)</span>"
                  f"<b style='font-size:20px'>€{p_new['profit_eur']:.0f}</b> · ~{p_new['litres']} litres<br>"
                  f"<small>€{u['profit_eur']:.0f} if you keep {u['price']:.3f} "
                  f"(<b class='{'ps-gain' if delta >= 0 else 'ps-loss'}'>{delta:+.0f} €</b>) · nearby average "
                  f"expected at {comp[0]:.3f}</small></div>")
    except Exception:  # noqa: BLE001
        pass
    forced = (f"<div class='ps-note'>The assistant proposed {b['recommended_price']:.3f}; the price rules set it to {price:.3f}.</div>"
              if b["final_price"] != b["recommended_price"] else "")
    return f"""<div class='ps'><div class='ps-result'>
  <span class='ps-label'>Tomorrow's price</span>
  <div class='ps-top'><div class='ps-big'>{price:.3f} <small>€/l</small></div>
    <div><span class='ps-chip'>{verb} {_cents(change)}</span>
    <div style='font-size:13px;color:#64748b;margin-top:6px'>today {today:.3f} €/l</div></div></div>
  {status}
  <div class='ps-grid'>
    <div class='ps-box'><span class='ps-label'>Competitors tomorrow</span>Most likely to <b>{arrow}</b> ({a['confidence']:.0%} sure)
      <div class='ps-bar'>{bar}</div><small>fall {probs.get('down', 0):.0%} · flat {probs.get('flat', 0):.0%} · rise {probs.get('up', 0):.0%}</small></div>
    {profit}
  </div>
  <div class='ps-why'><span class='ps-label'>Why</span>{html.escape(b.get('explanation', ''))}</div>
  {forced}
  <div class='ps-note'>Profit figures are simulated: real sales volumes are not public.</div>
</div></div>"""
