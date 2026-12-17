"""Build the static scoreboard site (site/index.html) from the reports and the
paper-trading logs. Plain HTML + Chart.js; GitHub Pages serves it as-is."""

from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from . import marketcall, models, news, trackers
from .config import ROOT
from .evaluate import REPORTS

SITE_DIR = ROOT / "site"
WEB = Path(__file__).resolve().parent / "web"
REPO_URL = "https://github.com/leon14026/Stock-tracker"
# 20-session daily-return volatility. Fixed bands, not a safety promise.
RISK_BANDS = (
    (0.01, 1, "Very low"),
    (0.015, 2, "Low"),
    (0.02, 3, "Moderate"),
    (0.03, 4, "High"),
)
RISK_NOTE = (
    "Risk uses 20-session daily-return volatility and these fixed bands: "
    "under 1% very low, under 1.5% low, under 2% moderate, under 3% high, "
    "otherwise very high. A lower band is not a promise of safety, and the "
    "score beside it is a rank, not a probability of profit."
)


def _read(name: str):
    p = REPORTS / name
    return json.loads(p.read_text()) if p.exists() else None


def _json(path: Path, default):
    if not path.exists():
        return default
    data = json.loads(path.read_text())
    if isinstance(data, dict) and data.get("synthetic"):
        raise ValueError(f"{path.name} is a synthetic example and cannot be published")
    if isinstance(data, list) and any(isinstance(row, dict) and row.get("synthetic") for row in data):
        raise ValueError(f"{path.name} contains a synthetic example and cannot be published")
    return data


def risk_band(vol) -> dict | None:
    if vol is None:
        return None
    vol = float(vol)
    for limit, level, label in RISK_BANDS:
        if vol < limit:
            return {"level": level, "label": label, "volatility": vol}
    return {"level": 5, "label": "Very high", "volatility": vol}


def score_out_of_100(percentile) -> int | None:
    if percentile is None:
        return None
    return int(round(float(percentile) * 100))


def briefing(payload: dict) -> list[str]:
    """Sentences built only from the published files. No invented market story."""
    status = payload.get("status") or {}
    accounts = (payload.get("portfolio") or {}).get("accounts") or {}
    consensus = accounts.get("consensus") or {}
    xiu = accounts.get("XIU") or {}
    history = payload.get("history") or []
    latest = payload.get("latest")
    lines = []
    state = status.get("status")
    equity = consensus.get("equity")
    cash = consensus.get("cash")
    if state == "waiting":
        lines.append("The simulated account is waiting for the next scheduled close.")
    elif state == "stale":
        lines.append(status.get("reason") or "The latest close is not in the price files, so no new card was stored.")
    elif state == "error":
        lines.append(status.get("reason") or "The last recommendation run failed before the book could be marked.")
    elif latest and latest.get("recommended"):
        names = ", ".join(row.get("ticker") for row in latest["recommended"] if row.get("ticker"))
        lines.append(
            f"The latest recorded basket is {latest.get('signal_date')}, naming {names}. "
            "A name on that list is a recommendation, not a purchase, until the simulated account records a fill."
        )
    else:
        lines.append("There is no recorded recommendation basket.")
    if equity is not None and cash is not None:
        lines.append(
            f"The simulated consensus account is at {equity:,.2f} CAD, of which {cash:,.2f} is cash."
        )
    if consensus.get("positions"):
        held = ", ".join(row.get("ticker") for row in consensus["positions"] if row.get("ticker"))
        lines.append(f"Open consensus positions: {held}.")
    elif equity is not None:
        lines.append("The consensus account has no open stock position.")
    if not history:
        lines.append("Prospective performance has not started, so this page does not compare the account with XIU yet.")
    elif xiu.get("equity") is not None and equity is not None and xiu.get("bought"):
        gap = float(equity) - float(xiu["equity"])
        lines.append(
            f"Against XIU buy-and-hold, the consensus account differs by {gap:.2f} CAD. "
            "That gap uses the two simulated accounts only."
        )
    picks = (latest or {}).get("recommended") or []
    if picks:
        agreed = sum(1 for row in picks if (row.get("top_five_agreement") or 0) == 3)
        lines.append(f"{agreed} of the {len(picks)} recommended names were in the top five of all three components.")
    return lines


def schedule_payload() -> dict:
    from . import recommend
    return {
        "timezone": "America/Toronto",
        "close": f"{recommend.CLOSE_HOUR:02d}:00",
        "early_closes": {day: f"{hour:02d}:{minute:02d}" for day, (hour, minute) in recommend.EARLY_CLOSES.items()},
        "holidays": sorted(recommend.HOLIDAYS),
    }


def historical_simulation() -> dict | None:
    path = ROOT / "reports" / "replay" / "consensus" / "daily.csv"
    if not path.exists():
        return None
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < 2:
        return None
    step = max(1, len(rows) // 80)
    picked = rows[::step]
    if picked[-1]["date"] != rows[-1]["date"]:
        picked.append(rows[-1])
    note = ""
    bias = ROOT / "reports" / "replay" / "robustness" / "recommendation.json"
    if bias.exists():
        note = (json.loads(bias.read_text()).get("survivorship") or {}).get("bias") or ""
    return {
        "label": "Historical simulation",
        "kind": "funded-account backtest",
        "start": rows[0]["date"],
        "end": rows[-1]["date"],
        "cost": "10 bps round trip on entry notional",
        "survivorship": note,
        "equity": [{"date": row["date"], "equity": round(float(row["equity"]), 2)} for row in picked],
    }


def live_payload(directory: Path | None = None) -> dict:
    directory = directory or (ROOT / "recommendations")
    status = _json(directory / "status.json", {})
    metadata = _json(directory / "model_metadata.json", {})
    portfolio = _json(directory / "portfolio.json", {"accounts": {}})
    performance = _json(directory / "performance.json", {"accounts": {}})
    history = _json(directory / "recommendation_history.json", [])
    latest_path = directory / "latest_recommendations.json"
    latest = _json(latest_path, None) if latest_path.exists() else None
    transactions = _json(directory / "transactions.json", [])
    payload = {
        "mode": "live",
        "status": status,
        "metadata": metadata,
        "portfolio": portfolio,
        "performance": performance,
        "history": history,
        "latest": latest,
        "transactions": transactions,
        "risk_bands": [{"below": limit, "level": level, "label": label} for limit, level, label in RISK_BANDS],
        "risk_note": RISK_NOTE,
        "schedule": schedule_payload(),
        "historical": historical_simulation(),
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    payload["briefing"] = briefing(payload)
    payload["adaptive"] = adaptive_view()
    return payload


def adaptive_view() -> dict | None:
    """Prospective Adaptive files and the historical report, kept apart."""
    directory = ROOT / "recommendations" / "adaptive"
    report = ROOT / "reports" / "replay" / "adaptive" / "comparison.json"
    prospective = None
    if (directory / "status.json").exists():
        latest_path = directory / "latest_recommendations.json"
        prospective = {
            "status": _json(directory / "status.json", {}),
            "portfolio": _json(directory / "portfolio.json", {"accounts": {}}),
            "performance": _json(directory / "performance.json", {"accounts": {}}),
            "history": _json(directory / "recommendation_history.json", []),
            "latest": _json(latest_path, None) if latest_path.exists() else None,
            "metadata": _json(directory / "model_metadata.json", {}),
        }
    historical = None
    if report.exists():
        full = json.loads(report.read_text())
        historical = {
            "label": "Historical simulation",
            "separate_from_prospective": True,
            "model_version": full.get("model_version"),
            "promoted": False,
            "evaluation_dates": full.get("evaluation_dates"),
            "accounts": full.get("accounts"),
            "paired": full.get("paired"),
            "rolling_52": full.get("rolling_52"),
            "folds": {key: (full.get("folds") or {}).get(key)
                      for key in ("count", "window", "step", "first_test", "last_test")},
            "gap": full.get("gap"),
        }
    if prospective is None and historical is None:
        return None
    return {"prospective": prospective, "historical": historical}


def _write_shell(out_dir: Path, name: str, payload: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = out_dir / "assets"
    assets.mkdir(exist_ok=True)
    for filename in ("echo.css", "echo.js", "echo_logic.js"):
        shutil.copy(WEB / filename, assets / filename)
    shutil.copy(WEB / "favicon.svg", out_dir / "favicon.svg")
    html = (WEB / "index.html").read_text().replace(
        "__ECHO_DATA__", json.dumps(payload).replace("</", "<\\/"))
    path = out_dir / name
    path.write_text(html)
    return path


def write_echo(out_dir: Path, payload: dict | None = None) -> Path:
    return _write_shell(out_dir, "index.html", payload if payload is not None else live_payload())


def write_preview(out_dir: Path) -> Path:
    payload = json.loads((WEB / "preview.json").read_text())
    if not payload.get("synthetic"):
        raise ValueError("the preview fixture must be marked synthetic")
    payload["mode"] = "preview"
    payload["schedule"] = schedule_payload()
    payload["briefing"] = [
        "Synthetic preview for layout review. These names, prices and results are not recommendations and are not the live account.",
    ]
    return _write_shell(out_dir, "preview.html", payload)


def build(settings: dict, paper_summary: dict, out_dir: Path = SITE_DIR) -> Path:
    payload = {
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "holdout_start": str(settings["holdout_start"].date()),
        "cost_pct": settings["cost"] * 100,
        "featured": settings["featured_model"],
        "models": settings["models"],
        "fm": settings.get("foundation_models", []),
        "nm": settings.get("news_models", []),
        "news": news.status(),
        "hn_base": settings.get("hn", {}).get("base_model", "logreg"),
        "rules": ["momentum", "reversal", "random"],
        "trackers": settings.get("trackers", {}),
        "ai_funds": trackers.summary(settings),
        "graveyard": trackers.GRAVEYARD,
        "marketcall": marketcall.score(),
        "descriptions": models.DESCRIPTIONS,
        "ml": sorted(models.ML_MODELS),
        "styles": {k: v.describe() for k, v in settings["styles"].items()},
        "leaderboard": _read("leaderboard.json"),
        "final": _read("final_test.json"),
        "echo": _read("echo_experiment.json"),
        "paper": paper_summary,
        "repo": REPO_URL,
    }
    out_dir.mkdir(exist_ok=True)
    html = TEMPLATE.replace("__DATA__", json.dumps(payload).replace("</", "<\\/"))
    (out_dir / "lab.html").write_text(html)
    (out_dir / ".nojekyll").write_text("")
    return write_echo(out_dir)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TSX Model Lab: can machine learning beat the index?</title>
<meta name="description" content="An open, self-updating scoreboard of ML models versus simple rules versus just holding the TSX 60.">
<style>
  :root {
    color-scheme: light;
    --bg: #f6f5f1; --surface-1: #ffffff; --line: #e4e2db;
    --text-primary: #191919; --text-secondary: #5f5f5f; --text-faint: #8a8a8a;
    --accent: #1d3b6f;
    --series-1: #257de0; --series-2: #f47230; --series-3: #00b894;
    --series-4: #f2a600; --series-5: #ee7fac; --series-6: #008a17; --series-7: #6a4ce2; --series-8: #ec4647;
    --good: #0b7a28; --bad: #c22f30;
    --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    --sans: "Inter", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text-primary); font: 16px/1.55 var(--sans); }
  .wrap { max-width: 1080px; margin: 0 auto; padding: 0 20px; }
  header { padding: 56px 0 28px; border-bottom: 1px solid var(--line); }
  .eyebrow { font: 600 12px/1 var(--mono); letter-spacing: .12em; text-transform: uppercase; color: var(--accent); }
  h1 { font-size: clamp(30px, 5vw, 48px); line-height: 1.08; letter-spacing: -.02em; margin: 14px 0 14px; max-width: 18ch; }
  .lede { font-size: 18px; color: var(--text-secondary); max-width: 62ch; margin: 0; }
  .meta { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 22px; }
  .chip { font: 12px/1 var(--mono); padding: 7px 10px; border: 1px solid var(--line); border-radius: 999px; background: var(--surface-1); color: var(--text-secondary); }
  nav.styles { position: sticky; top: 0; z-index: 5; background: color-mix(in srgb, var(--bg) 92%, transparent); backdrop-filter: blur(6px); border-bottom: 1px solid var(--line); }
  nav.styles .wrap { display: flex; gap: 6px; padding-top: 10px; padding-bottom: 10px; overflow-x: auto; align-items: center; }
  nav.styles span { font: 12px var(--mono); color: var(--text-faint); margin-right: 6px; white-space: nowrap; }
  .tab { font: 600 14px var(--sans); padding: 8px 14px; border-radius: 8px; border: 1px solid var(--line); background: var(--surface-1); color: var(--text-secondary); cursor: pointer; white-space: nowrap; }
  .tab[aria-selected="true"] { background: var(--text-primary); color: #fff; border-color: var(--text-primary); }
  section { padding: 44px 0 8px; }
  h2 { font-size: 24px; letter-spacing: -.01em; margin: 0 0 6px; }
  .sub { color: var(--text-secondary); margin: 0 0 20px; max-width: 70ch; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 18px; }
  .card { background: var(--surface-1); border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px; }
  .card .k { font: 12px var(--mono); color: var(--text-faint); text-transform: uppercase; letter-spacing: .06em; }
  .card .v { font: 600 30px/1.1 var(--sans); margin-top: 8px; font-variant-numeric: tabular-nums; }
  .card .n { color: var(--text-secondary); font-size: 14px; margin-top: 4px; }
  .panel { background: var(--surface-1); border: 1px solid var(--line); border-radius: 12px; padding: 18px; margin-bottom: 14px; }
  .chart-box { position: relative; height: 340px; }
  .toggles { display: flex; flex-wrap: wrap; gap: 6px; margin: 0 0 10px; }
  .tgl { font: 12px/1 var(--mono); padding: 6px 9px; border: 1px solid var(--line); border-radius: 999px; background: var(--surface-1); color: var(--text-secondary); cursor: pointer; display: inline-flex; gap: 6px; align-items: center; }
  .tgl[aria-pressed="false"] { opacity: .4; text-decoration: line-through; }
  .tgl.ctl { background: transparent; font-weight: 600; }
  .chart-title { font-weight: 600; margin: 0 0 2px; }
  .chart-note { color: var(--text-faint); font-size: 13px; margin: 0 0 12px; }
  table { width: 100%; border-collapse: collapse; font-size: 14px; font-variant-numeric: tabular-nums; }
  th, td { text-align: right; padding: 9px 8px; border-bottom: 1px solid var(--line); white-space: nowrap; }
  th:first-child, td:first-child, th.l, td.l { text-align: left; }
  th { font: 600 11px var(--mono); text-transform: uppercase; letter-spacing: .06em; color: var(--text-faint); }
  tr.base td { color: var(--text-secondary); font-style: italic; }
  .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 8px; vertical-align: 0; }
  .desc { color: var(--text-faint); font-size: 12px; margin-left: 6px; }
  .pos { color: var(--good); } .neg { color: var(--bad); }
  .scroll { overflow-x: auto; }
  .empty { color: var(--text-secondary); padding: 26px; text-align: center; border: 1px dashed var(--line); border-radius: 12px; background: var(--surface-1); }
  .picks { display: flex; flex-wrap: wrap; gap: 8px; }
  .pick { font: 600 14px var(--mono); padding: 8px 12px; border-radius: 8px; background: var(--bg); border: 1px solid var(--line); }
  .pick small { font-weight: 400; color: var(--text-secondary); margin-left: 6px; }
  .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }
  .glossary dt { font-weight: 600; margin-top: 12px; } .glossary dd { margin: 2px 0 0; color: var(--text-secondary); }
  footer { margin-top: 48px; padding: 28px 0 60px; border-top: 1px solid var(--line); color: var(--text-secondary); font-size: 14px; }
  a { color: var(--accent); }
  .warn { border-left: 3px solid var(--series-4); padding: 10px 14px; background: var(--surface-1); border-radius: 0 8px 8px 0; color: var(--text-secondary); font-size: 14px; }
</style>
</head>
<body>
<header>
  <div class="wrap">
    <div class="eyebrow">TSX Model Lab · open scoreboard</div>
    <h1>Can machine learning beat the Toronto Stock Exchange?</h1>
    <p class="lede">Three ML models trained here, two open-source AI models downloaded as-is, and three
      no-brain rules pick TSX stocks under the same rules and costs. They're measured against buying every
      stock, holding the TSX 60 index fund (XIU), real AI-run funds, and the experts on BNN's Market Call.
      Paper money only, updated automatically after each close.</p>
    <div class="meta" id="meta"></div>
  </div>
</header>

<nav class="styles" aria-label="Trading style"><div class="wrap" id="tabs"><span>STYLE</span></div></nav>

<main class="wrap">
  <section id="live">
    <h2>Live paper trading</h2>
    <p class="sub">Fake-money trades logged every day since this went live. None of these days existed
      when the models were built, so this is the most honest test on the page.</p>
    <div id="live-body"></div>
  </section>

  <section id="backtest">
    <h2>Backtest leaderboard</h2>
    <p class="sub" id="bt-sub"></p>
    <div id="bt-body"></div>
  </section>

  <section id="hn">
    <h2>Harbinger Northwire: does the news help?</h2>
    <p class="sub">Our own experiment. HN reads Canadian companies' press releases every weekday, scores the headlines
      with our own word list, and adds that to our best model. The real question is whether it beats the
      same model run without news, on the very same days.</p>
    <div id="hn-body"></div>
  </section>

  <section id="echo">
    <h2>ECHO experiment: do peers or a better target help?</h2>
    <p class="sub">Two ideas tested against the plain gbm, with the rules written down before any result.
      One: predict how big a trade's return will be, or where it ranks that day, instead of just yes or no.
      Two: tell the model how the stock's industry peers (other banks, other gold miners) moved.
      Research only: none of these models trades live unless a comparison passes.</p>
    <div id="echo-body"></div>
  </section>

  <section id="final">
    <h2>Locked final test</h2>
    <div id="final-body"></div>
  </section>

  <section id="pros">
    <h2>The pros, real AI funds, and the graveyard</h2>
    <p class="sub">Outside scorekeepers. Same question: does picking stocks beat just holding the index?</p>
    <div id="pros-body"></div>
  </section>

  <section id="how">
    <h2>How to read this</h2>
    <div class="grid2">
      <div class="panel"><dl class="glossary" id="model-list"></dl></div>
      <div class="panel"><dl class="glossary">
        <dt>Edge vs buy-all</dt><dd>Average profit per trade minus what you'd get buying every stock the same way. Below zero = the model's picks are worse than no picking at all.</dd>
        <dt>Win rate</dt><dd>Share of trades that made money after costs.</dd>
        <dt>AUC</dt><dd>Ranking skill. 0.50 is a coin flip; anything steadily above 0.52 on daily stock data is unusual.</dd>
        <dt>Max drawdown</dt><dd>Worst fall from a peak. Could you sit through it with real money?</dd>
        <dt>(same days)</dt><dd>On the live panel, XIU, AIEQ and ARTI.TO bought and sold at the same times as our paper trades, to compare fairly day by day. No costs are charged to them.</dd>
        <dt>XIU (hold)</dt><dd>Buy the TSX 60 index fund once and do nothing. The bar most active strategies fail to clear.</dd>
        <dt>Costs</dt><dd id="cost-note"></dd>
      </dl></div>
    </div>
  </section>
</main>

<footer><div class="wrap" id="foot"></div></footer>

<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<script>
const D = __DATA__;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const COLORS = { gbm: css('--series-1'), rf: css('--series-2'), logreg: css('--series-3'),
  momentum: css('--series-4'), reversal: css('--series-5'), random: css('--series-7'),
  kronos: css('--series-6'), chronos: css('--series-8'), hn: css('--series-3'), hn_sun: '#a05195',
  'buy-all': css('--text-faint'), 'XIU (hold)': css('--text-primary') };
Object.keys(D.trackers || {}).forEach((t, i) => COLORS[`${t} (hold)`] = ['#7a7a7a', '#3d3d3d'][i % 2]);
// ECHO lines: brown = predicts the return, cyan = predicts the rank; the darker pair adds peer information.
const ECHO_CONTROL = 'gbm (never skips)';
const ECHO_VARIANTS = ['gbm_r', 'gbm_r_peer', 'gbm_rank', 'gbm_rank_peer'];
const ECHO_LINES = [ECHO_CONTROL, ...ECHO_VARIANTS];
Object.assign(COLORS, { [ECHO_CONTROL]: css('--series-1'), gbm_r: '#b5835a', gbm_r_peer: '#7a4a2a',
  gbm_rank: '#3cc3d6', gbm_rank_peer: '#0a7284' });
COLORS['XIU (same days)'] = css('--text-primary');
Object.keys(D.trackers || {}).forEach((t, i) => COLORS[`${t} (same days)`] = ['#7a7a7a', '#3d3d3d'][i % 2]);
const ALL = [...D.models, ...(D.fm || []), ...(D.nm || [])];
const NM = m => (D.nm || []).includes(m);
const BENCH = ['buy-all', 'XIU (hold)', ...Object.keys(D.trackers || {}).map(t => `${t} (hold)`)];
const RULE = m => (D.rules || []).includes(m);
const FM = m => (D.fm || []).includes(m);
const kind = m => D.ml.includes(m) ? 'machine learning, trained here' : NM(m) ? 'our news model, trained here' : FM(m) ? 'open-source, pretrained elsewhere' : 'fixed rule, no learning';
const name = (m, cov) => `${sw(m)}${m}${FM(m) ? '<sup title="Pretrained on public data that may include these years">†</sup>' : ''}` +
  `<span class="desc">${D.descriptions[m] || ''}${cov != null && cov < 0.999 ? ` · ${(cov * 100).toFixed(0)}% of days so far` : ''}</span>`;
const pct = (v, d = 2) => v == null ? '–' : (v > 0 ? '+' : '') + v.toFixed(d) + '%';
const cls = v => v == null ? '' : v > 0 ? 'pos' : v < 0 ? 'neg' : '';
const sw = m => `<span class="swatch" style="background:${COLORS[m] || '#999'}"></span>`;
let style = Object.keys(D.styles).includes('weekly-swing') ? 'weekly-swing' : Object.keys(D.styles)[0];
const charts = {};

function meta() {
  const nTrades = Object.values(D.paper || {}).reduce((a, s) =>
    a + Object.values(s.models || {}).reduce((b, m) => b + m.trades, 0), 0);
  document.getElementById('meta').innerHTML = [
    `Updated ${D.updated}`, `${ALL.length} strategies`, `${nTrades} paper trades scored`,
    `Holdout locked from ${D.holdout_start}`].map(t => `<span class="chip">${t}</span>`).join('');
  document.getElementById('cost-note').textContent =
    `Every trade pays ${D.cost_pct.toFixed(2)}% round trip for spread, slippage and fees.`;
  document.getElementById('model-list').innerHTML = ALL.map(m =>
    `<dt>${sw(m)}${m}</dt><dd>${D.descriptions[m]} (${kind(m)})</dd>`).join('') +
    `<dt>hn_sun (Harbinger Northwire, Sunday timing)</dt><dd>The same model as hn, tested a second way: headlines from Friday 4 pm to Sunday noon count, and it picks Sunday evening instead of right after Friday's close. Both versions run side by side so we can see which timing is better.</dd>` +
    `<dt>hn (Harbinger Northwire)</dt><dd>Reads Canadian companies' press releases every weekday (from the news sitemaps Newswire.ca and GlobeNewswire publish for crawlers, about 9 polite requests a day), scores the headlines with our own word list, and adds news volume, mood, change in mood and earnings mentions to ${D.hn_base}. Long-dashed line in ${D.hn_base}'s colour.</dd>` +
    `<dt>† Pretrained models</dt><dd>Kronos and Chronos learned from huge public datasets that may include the years tested here, so their backtests can be flattered. Their live paper trades are the clean test.</dd>`;
  document.getElementById('foot').innerHTML =
    `Educational project, not financial advice. Paper trades only; nothing here is a recommendation to buy or sell. ` +
    `Code, method and every number: <a href="${D.repo}">${D.repo.replace('https://', '')}</a>`;
}

function tabs() {
  const el = document.getElementById('tabs');
  Object.entries(D.styles).forEach(([k, desc]) => {
    const b = document.createElement('button');
    b.className = 'tab'; b.textContent = k; b.title = desc; b.setAttribute('role', 'tab');
    b.onclick = () => { style = k; render(); };
    el.appendChild(b);
  });
}

// Lines the viewer has switched off, per chart; kept when the style tab changes.
const hid = {};
function drawToggles(id) {
  const box = document.getElementById('tg-' + id), ch = charts[id];
  if (!box || !ch) return;
  const off = hid[id], ds = ch.data.datasets;
  const line = d => `<svg width="22" height="8" aria-hidden="true"><line x1="0" y1="4" x2="22" y2="4" stroke="${d.borderColor}" stroke-width="2.5" stroke-dasharray="${(d.borderDash || []).join(' ')}"/></svg>`;
  box.innerHTML = ds.map((d, i) => `<button class="tgl" data-i="${i}" aria-pressed="${!off.has(d.label)}" title="Click to show or hide this line">${line(d)}${d.label}</button>`).join('') +
    `<button class="tgl ctl" data-do="all">All</button><button class="tgl ctl" data-do="none">None</button>` +
    (ds.some(d => ECHO_LINES.includes(d.label)) ? `<button class="tgl ctl" data-do="echo">ECHO only</button>` : '');
  box.onclick = e => {
    const b = e.target.closest && e.target.closest('button');
    if (!b) return;
    const show = (i, v) => { ch.setDatasetVisibility(i, v); v ? off.delete(ds[i].label) : off.add(ds[i].label); };
    if (b.dataset.i != null) show(+b.dataset.i, off.has(ds[+b.dataset.i].label));
    else ds.forEach((d, i) => show(i, b.dataset.do === 'all' || (b.dataset.do === 'echo' && ECHO_LINES.includes(d.label))));
    ch.update();
    drawToggles(id);
  };
}

function lineChart(id, dates, series, order) {
  if (charts[id]) charts[id].destroy();
  const off = hid[id] || (hid[id] = new Set());
  const ds = order.filter(k => series[k]).map(k => ({
    label: k, hidden: off.has(k), data: series[k], borderColor: COLORS[k] || '#999', backgroundColor: COLORS[k] || '#999',
    borderWidth: k === 'XIU (hold)' || k === 'XIU (same days)' || k === D.featured ? 2.5 : 2,
    borderDash: k === ECHO_CONTROL ? [3, 3] : k.endsWith('_peer') ? [6, 2] : NM(k) ? [12, 4] : RULE(k) ? [5, 4] : k === 'buy-all' ? [2, 3] : (k.endsWith(' (hold)') && k !== 'XIU (hold)') || (k.endsWith(' (same days)') && k !== 'XIU (same days)') ? [8, 3, 2, 3] : [],
    spanGaps: false,
    pointRadius: 0, pointHoverRadius: 5, tension: 0 }));
  charts[id] = new Chart(document.getElementById(id), {
    type: 'line', data: { labels: dates, datasets: ds },
    options: { responsive: true, maintainAspectRatio: false, animation: false,
      interaction: { mode: 'index', intersect: false },
      scales: { x: { ticks: { maxTicksLimit: 7, color: css('--text-faint') }, grid: { display: false } },
                y: { ticks: { color: css('--text-faint'), callback: v => pct((v - 1) * 100, 0) },
                     grid: { color: css('--line') } } },
      plugins: { legend: { display: false },
        tooltip: { itemSort: (a, b) => b.raw - a.raw,
          callbacks: { label: c => ` ${c.dataset.label}: ${pct((c.raw - 1) * 100)}` } } } } });
  drawToggles(id);
}

const card = (k, v, n) => `<div class="card"><div class="k">${k}</div><div class="v ${cls(v.raw)}">${v.text}</div><div class="n">${n}</div></div>`;
const val = (raw, d = 1) => ({ raw, text: pct(raw, d) });
function cards(best, base, xiu, label, bestEdge) {
  const out = [card(`Best ${label}`, val(best ? best.total : null), best ? sw(best.model) + best.model + ' total return' : 'no data yet')];
  if (base !== undefined) out.push(card('Buy every stock', val(base), 'same days, same costs'));
  out.push(card('Just hold XIU', val(xiu), 'TSX 60 index fund'));
  if (bestEdge) out.push(card('Best ML edge per trade', val(bestEdge.edge, 3), sw(bestEdge.model) + bestEdge.model + ' vs buying every stock'));
  return `<div class="cards">${out.join('')}</div>`;
}

function renderLive() {
  const el = document.getElementById('live-body');
  const s = (D.paper || {})[style];
  if (!s) { el.innerHTML = `<div class="empty">No paper trades for <b>${style}</b> yet. The first picks appear after the next run.</div>`; return; }
  const picks = (s.latest_picks || []).map(p => `<span class="pick">${p.ticker.replace('.TO', '')}<small>${(p.prob * 100).toFixed(0)}%</small></span>`).join('') || '<span class="chart-note">No stock cleared the bar: sitting out.</span>';
  let html = `<div class="panel"><p class="chart-title">Latest picks · ${D.featured} · signal ${s.latest_signal}</p>
    <p class="chart-note">${D.styles[style]}. ${s.open_trades} trades still open. Paper only.</p><div class="picks">${picks}</div></div>`;
  const ms = Object.entries(s.models || {});
  const bn = Object.keys(s.benchmarks || {});
  if (!ms.length) { el.innerHTML = html + `<div class="empty">Trades are open; results appear once the first ones close.</div>`; return; }
  const rows = ms.map(([m, r]) => ({ model: m, ...r })).sort((a, b) => b.avg_net_pct - a.avg_net_pct);
  const best = rows.filter(r => D.ml.includes(r.model)).sort((a, b) => b.total_pct - a.total_pct)[0];
  html += cards(best && { model: best.model, total: best.total_pct }, undefined, s.xiu_total_pct, 'ML model (live)');
  html += `<div class="panel"><p class="chart-title">Growth of $1, paper trades</p>
    <p class="chart-note">${s.start} to ${s.end} · after costs · hover for values</p><div class="toggles" id="tg-c-live"></div><div class="chart-box"><canvas id="c-live"></canvas></div></div>`;
  html += `<div class="panel scroll"><table><thead><tr><th>Strategy</th><th>Trades</th><th>Win rate</th><th>Avg / trade</th><th>Total</th></tr></thead><tbody>
    ${rows.map(r => `<tr><td>${name(r.model, r.coverage)}</td><td>${r.trades}</td>
      <td>${(r.win_rate * 100).toFixed(1)}%</td><td class="${cls(r.avg_net_pct)}">${pct(r.avg_net_pct, 3)}</td><td class="${cls(r.total_pct)}">${pct(r.total_pct)}</td></tr>`).join('')}
    <tr class="base"><td>XIU (hold)</td><td>–</td><td>–</td><td>–</td><td class="${cls(s.xiu_total_pct)}">${pct(s.xiu_total_pct)}</td></tr>
    ${bn.map(b => `<tr class="base"><td>${b} (same days)</td><td>–</td><td>–</td><td>–</td><td class="${cls(s.benchmarks[b].total_pct)}">${pct(s.benchmarks[b].total_pct)}</td></tr>`).join('')}
    </tbody></table></div>`;
  html += dayTable(s, rows, bn);
  html += `<p class="chart-note">"Same days" lines buy and sell the index or AI fund at the same times as the models' trades: the open on the buy day, the close on the sell day, no costs. A fund that was shut on a buy day sits in cash for that trade.</p>`;
  if (rows[0].trades < 100) html += `<p class="warn">Under 100 finished trades per strategy: far too few to separate skill from luck.</p>`;
  el.innerHTML = html;
  const series = Object.fromEntries(ms.map(([m, r]) => [m, r.equity]));
  bn.forEach(b => series[`${b} (same days)`] = s.benchmarks[b].equity);
  lineChart('c-live', s.dates, series, [...ALL, ...bn.map(b => `${b} (same days)`)]);
}

function dayTable(s, rows, bn) {
  const days = s.recent || [];
  if (!days.length) return '';
  const cell = v => v == null ? '<td>–</td>' : `<td class="${cls(v)}">${pct(v, 2)}</td>`;
  const head = days.map(d => `<th>${d.entry.slice(5)}</th>`).join('');
  const body = rows.map(r => `<tr><td>${name(r.model, r.coverage)}</td>${days.map(d => cell(d.models[r.model] ?? null)).join('')}</tr>`).join('');
  const base = bn.map(b => `<tr class="base"><td>${b} (same days)</td>${days.map(d => cell(d.bench[b] ?? null)).join('')}</tr>`).join('');
  return `<div class="panel scroll"><p class="chart-title">Day by day</p>
    <p class="chart-note">Average result per trade, by the day the trades were bought (month-day). ${style === 'daily' ? 'Each was sold the same day.' : 'Each was sold at the close of the last day of its hold.'}</p>
    <table><thead><tr><th>Strategy</th>${head}</tr></thead><tbody>${body}${base}</tbody></table></div>`;
}

// Lines for the ECHO experiment on the main backtest chart, lined up with its dates.
function echoSeries(dates) {
  const st = D.echo && D.echo.styles[style];
  if (!st || !st.curves) return null;
  const at = Object.fromEntries(st.curves.dates.map((d, i) => [d, i]));
  const out = {};
  Object.entries(st.curves.series).forEach(([m, v]) =>
    out[m === 'gbm' ? ECHO_CONTROL : m] = dates.map(d => at[d] == null ? null : v[at[d]]));
  return out;
}

function echoNote() {
  if (!echoSeries([])) return '';
  return `<p class="chart-note">ECHO lines: brown models predict the size of the return, cyan models predict the rank, and the darker, dashed ones also see industry peers. They come from the ECHO stock-picking test (always the top picks, equal money, never skips), so compare them with <b>${ECHO_CONTROL}</b>, plain gbm judged the same way. The solid gbm line skips weeks when nothing clears its 0.5 bar, so it is not like for like. Results: see the ECHO section below.</p>`;
}

// ECHO rows for the table under the chart. Same columns as the other rows, but a different test, so they sit in their own block.
function echoRows() {
  const st = D.echo && D.echo.styles[style];
  if (!st) return '';
  const per = style === 'daily' ? 'day' : 'week';
  const row = m => {
    const r = st.selection[m];
    if (!r) return '';
    const label = m === 'gbm' ? ECHO_CONTROL : m;
    const avg = r.avg_net_pct ?? r.mean_period_pct, edge = avg - st.buy_all.mean_period_pct;
    const who = m === 'gbm' ? `${sw(label)}${label}<span class="desc">Plain gbm, judged the ECHO way: always takes the top picks (the control)</span>` : name(m);
    return `<tr><td>${who}</td><td>${r.trades ?? '–'}</td>
      <td>${r.win_rate == null ? '–' : (r.win_rate * 100).toFixed(1) + '%'}</td><td class="${cls(avg)}">${pct(avg, 3)}</td>
      <td class="${cls(edge)}">${pct(edge, 3)}</td><td class="${cls(r.total_pct)}">${pct(r.total_pct, 1)}</td>
      <td>${pct(r.max_dd_pct, 1)}</td><td>${r.auc == null ? '–' : r.auc.toFixed(3)}</td></tr>`;
  };
  return `<tr class="base"><td colspan="8"><b>ECHO experiment</b> · always the top picks, equal money, never skips a ${per}. Compare these with ${ECHO_CONTROL}, not with the rows above.</td></tr>` +
    ECHO_LINES.map(m => row(m === ECHO_CONTROL ? 'gbm' : m)).join('');
}

function boardHTML(res, id, label) {
  const base = res.baselines[style];
  const rows = res.rows.filter(r => r.style === style).sort((a, b) => b.avg_net_pct - a.avg_net_pct);
  const ml = rows.filter(r => D.ml.includes(r.model));
  const best = [...ml].sort((a, b) => b.total_pct - a.total_pct)[0];
  const bestEdge = [...ml].sort((a, b) => b.edge_vs_buy_all - a.edge_vs_buy_all)[0];
  let html = cards(best && { model: best.model, total: best.total_pct }, base.buy_all_total_pct,
                   base.xiu_total_pct, label, bestEdge && { model: bestEdge.model, edge: bestEdge.edge_vs_buy_all });
  html += `<div class="panel"><p class="chart-title">Growth of $1 · ${style}</p>
    <p class="chart-note">${base.start} to ${base.end} · ${base.description} · out-of-sample, after costs · dashed = rules and baselines</p>
    ${id === 'c-bt' ? echoNote() : ''}
    <div class="toggles" id="tg-${id}"></div>
    <div class="chart-box"><canvas id="${id}"></canvas></div></div>`;
  html += `<div class="panel scroll"><table><thead><tr><th>Strategy</th><th>Trades</th><th>Win rate</th><th>Avg / trade</th><th>Edge vs buy-all</th><th>Total</th><th>Max DD</th><th>AUC</th></tr></thead><tbody>
    ${rows.map(r => `<tr><td>${name(r.model, r.coverage)}</td><td>${r.trades}</td>
      <td>${r.win_rate == null ? '–' : (r.win_rate * 100).toFixed(1) + '%'}</td><td class="${cls(r.avg_net_pct)}">${pct(r.avg_net_pct, 3)}</td>
      <td class="${cls(r.edge_vs_buy_all)}">${pct(r.edge_vs_buy_all, 3)}</td><td class="${cls(r.total_pct)}">${pct(r.total_pct, 1)}</td>
      <td>${pct(r.max_dd_pct, 1)}</td><td>${r.auc == null ? '–' : r.auc.toFixed(3)}</td></tr>`).join('')}
    ${id === 'c-bt' ? echoRows() : ''}
    <tr class="base"><td>buy-all</td><td>–</td><td>–</td><td class="${cls(base.buy_all_avg_net_pct)}">${pct(base.buy_all_avg_net_pct, 3)}</td><td>–</td><td class="${cls(base.buy_all_total_pct)}">${pct(base.buy_all_total_pct, 1)}</td><td>–</td><td>–</td></tr>
    <tr class="base"><td>XIU (hold)</td><td>–</td><td>–</td><td>–</td><td>–</td><td class="${cls(base.xiu_total_pct)}">${pct(base.xiu_total_pct, 1)}</td><td>–</td><td>–</td></tr>
    ${Object.entries(base.trackers_total_pct || {}).map(([t, v]) => `<tr class="base"><td>${sw(t + ' (hold)')}${t} (hold)<span class="desc">real AI-run fund</span></td><td>–</td><td>–</td><td>–</td><td>–</td><td class="${cls(v)}">${pct(v, 1)}</td><td>–</td><td>–</td></tr>`).join('')}
    </tbody></table></div>`;
  return html;
}

function renderBoard() {
  const el = document.getElementById('bt-body');
  const lb = D.leaderboard;
  document.getElementById('bt-sub').textContent = lb
    ? `Walk-forward test on history before ${D.holdout_start}: each model trains only on the past, is tested on the next quarter, then retrains. Generated ${lb.generated.slice(0, 10)}. ${lb.data && lb.data.source === 'frozen' ? `Prices: frozen research set (checksum ${lb.data.manifest_sha256.slice(0, 10)}, through ${lb.data.last_date}).` : 'Prices: live download (not frozen yet).'}`
    : '';
  if (!lb || !lb.baselines[style]) { el.innerHTML = `<div class="empty">Leaderboard not built yet.</div>`; return; }
  el.innerHTML = boardHTML(lb, 'c-bt', 'ML model (backtest)');
  const c = lb.curves[style];
  const es = echoSeries(c.dates);
  lineChart('c-bt', c.dates, es ? { ...c.series, ...es } : c.series, [...ALL, ...(es ? ECHO_LINES : []), ...BENCH]);
}

function renderFinal() {
  const el = document.getElementById('final-body');
  if (!D.final) {
    el.innerHTML = `<p class="sub">Everything from <b>${D.holdout_start}</b> onward is locked away. The models are
      tuned without ever seeing it, then tested on it exactly once. Tune, peek, tune again, and a holdout stops being a test.</p>
      <div class="empty">🔒 Not opened yet.</div>`;
    return;
  }
  el.innerHTML = `<p class="sub">Run once on the locked period from ${D.final.holdout_start}. These numbers can't be improved by tuning; that's the point.</p>` +
    overfitHTML() +
    (D.final.baselines[style] ? boardHTML(D.final, 'c-final', 'ML model (holdout)') : '<div class="empty">No result for this style.</div>');
  const c = D.final.curves[style];
  if (c) lineChart('c-final', c.dates, c.series, [...ALL, ...BENCH]);
}

function overfitHTML() {
  if (!D.leaderboard) return '';
  const get = (res, m) => res.rows.find(r => r.style === style && r.model === m);
  const rows = ALL.map(m => ({ m, bt: get(D.leaderboard, m), ho: get(D.final, m) })).filter(r => r.bt && r.ho)
    .sort((a, b) => b.bt.edge_vs_buy_all - a.bt.edge_vs_buy_all);
  const rank = key => Object.fromEntries([...rows].sort((a, b) => b[key].edge_vs_buy_all - a[key].edge_vs_buy_all).map((r, i) => [r.m, i + 1]));
  const rb = rank('bt'), rh = rank('ho');
  return `<div class="panel scroll"><p class="chart-title">Did the backtest winners hold up?</p>
    <p class="chart-note">Edge per trade vs buying every stock, before and after the lock. A model that drops sharply was fitting the past, not learning a pattern ("overfitting").</p>
    <table><thead><tr><th>Strategy</th><th>Backtest edge</th><th>Rank</th><th>Holdout edge</th><th>Rank</th></tr></thead><tbody>
    ${rows.map(r => `<tr><td>${sw(r.m)}${r.m}${FM(r.m) ? '†' : ''}</td><td class="${cls(r.bt.edge_vs_buy_all)}">${pct(r.bt.edge_vs_buy_all, 3)}</td><td>#${rb[r.m]}</td>
      <td class="${cls(r.ho.edge_vs_buy_all)}">${pct(r.ho.edge_vs_buy_all, 3)}</td><td>#${rh[r.m]}</td></tr>`).join('')}
    </tbody></table></div>`;
}

function renderPros() {
  const el = document.getElementById('pros-body');
  const mc = D.marketcall || {}, sm = mc.summary, st = mc.state || {};
  let html = `<div class="panel"><p class="chart-title">BNN Bloomberg Market Call: experts' Top Picks</p>
    <p class="chart-note">Canada's closest thing to Jim Cramer. Each pick is bought at the next open after the show and held up to a year,
    compared with holding XIU over the same days. "Inverse" bets against every pick, like the old Inverse Cramer ETF.
    Collection: ${st.status === 'ok' ? 'automatic, daily' : st.status === 'blocked' ? 'paused (BNN declined automated reads); picks added by hand' : (st.status || 'not started')}.</p>`;
  if (sm) {
    html += `<div class="cards">
      ${card('Average pick', val(sm.avg_pick_pct), `${sm.picks} picks from ${sm.experts} experts`)}
      ${card('XIU, same days', val(sm.avg_xiu_pct), 'just holding the index')}
      ${card('Inverse (bet against)', val(sm.avg_inverse_pct), 'short every pick')}
      ${card('Picks beating XIU', { raw: sm.beat_xiu_rate - 0.5, text: (sm.beat_xiu_rate * 100).toFixed(0) + '%' }, `avg ${sm.avg_days_held} days held so far`)}
    </div>`;
    const rows = (mc.picks || []).filter(r => r.ret_pct != null).slice(0, 15);
    html += `<div class="scroll"><table><thead><tr><th>Date</th><th class="l">Expert</th><th class="l">Pick</th><th>Return</th><th>XIU</th></tr></thead><tbody>
      ${rows.map(r => `<tr><td>${r.date}</td><td class="l">${r.expert}</td><td class="l">${r.company}<span class="desc">${r.ticker}</span></td>
        <td class="${cls(r.ret_pct)}">${pct(r.ret_pct, 1)}</td><td class="${cls(r.xiu_pct)}">${pct(r.xiu_pct, 1)}</td></tr>`).join('')}
    </tbody></table></div>`;
    if (sm.avg_days_held < 120) html += `<p class="warn">Most picks are only weeks old. Experts make 12-month calls, so judge this after a year.</p>`;
  } else {
    html += `<div class="empty">No scored picks yet.</div>`;
  }
  html += `</div>`;
  const funds = D.ai_funds || [];
  if (funds.length) {
    const periods = ['1 year', '3 years', 'since launch'];
    html += `<div class="panel scroll"><p class="chart-title">Real AI-run funds vs XIU</p>
      <p class="chart-note">Actual ETFs whose stock picking is done by AI, from their market prices. AIEQ trades in US dollars.</p>
      <table><thead><tr><th>Fund</th>${periods.map(p => `<th>${p}</th><th>XIU</th>`).join('')}</tr></thead><tbody>
      ${funds.map(f => `<tr><td>${sw(f.ticker + ' (hold)')}${f.ticker}<span class="desc">${f.description}</span></td>
        ${periods.map(p => { const x = f.periods[p]; return x ? `<td class="${cls(x.fund)}">${pct(x.fund, 1)}</td><td>${pct(x.xiu, 1)}</td>` : '<td>–</td><td>–</td>'; }).join('')}</tr>`).join('')}
      </tbody></table></div>`;
  }
  html += `<div class="grid2">${(D.graveyard || []).map(g => `<div class="panel"><p class="chart-title">🪦 ${g.name}</p>
    <p class="chart-note">${g.what}</p><p style="margin:0">${g.fate} <a href="${g.source}">Source</a></p></div>`).join('')}</div>`;
  el.innerHTML = html;
}

function renderHN() {
  const el = document.getElementById('hn-body');
  if (!(D.nm || []).length) { el.closest('section').style.display = 'none'; return; }
  const n = D.news || {};
  let html = `<div class="meta" style="margin-bottom:12px">${[
    n.history_first ? `GDELT history ${n.history_first} to ${n.history_last}` : (n.first_day ? `Collecting since ${n.first_day} (${n.days_collected} days)` : 'Collection starts with the next weekday run'),
    n.last_run ? `Last read ${n.last_run.replace('T', ' ')} UTC` : 'Not run yet',
    n.status ? `Status: ${n.status}` : ''].filter(Boolean).map(t => `<span class="chip">${t}</span>`).join('')}</div>`;
  if (!D.styles[style] || !style.startsWith('weekly')) {
    el.innerHTML = html + `<div class="empty">HN reads the news once a week, so it only trades the weekly styles. Pick a weekly tab above.</div>`;
    return;
  }
  const lb = D.leaderboard;
  const rs = lb ? lb.rows.filter(x => x.style === style && NM(x.model)) : [];
  if (!rs.length || rs.every(r => r.twin_avg_net_pct == null)) {
    html += `<div class="empty">HN only has news from the day collection started, so it needs at least 4 weeks of collected releases before its first test, and months before the result means much.</div>`;
  }
  const label = { hn: 'HN, Friday timing (news up to Friday close, picks Friday evening)',
                  hn_sun: 'HN, Sunday timing (weekend news counts, picks Sunday evening)' };
  rs.filter(r => r.twin_avg_net_pct != null).forEach(r => {
    const lift = r.avg_net_pct - r.twin_avg_net_pct;
    html += `<h3 style="margin:18px 0 8px;font-size:15px">${label[r.model] || r.model}</h3><div class="cards">
      ${card('HN, with news', val(r.avg_net_pct, 3), 'avg per trade · AUC ' + (r.auc == null ? '–' : r.auc.toFixed(3)))}
      ${card(`${r.twin}, no news`, val(r.twin_avg_net_pct, 3), 'same days and training rows · AUC ' + (r.twin_auc == null ? '–' : r.twin_auc.toFixed(3)))}
      ${card('What the news added', val(lift, 3), 'per trade, HN minus its twin')}
      ${card('Days with news so far', { raw: null, text: ((r.coverage || 0) * 100).toFixed(0) + '%' }, 'of the backtest period')}
    </div>
    <p class="chart-note">${Math.abs(lift) < 0.05 ? 'A difference this small is well within luck.' : lift > 0 ? 'News helped in this backtest. Watch whether it holds up in live paper trades.' : 'News hurt in this backtest: the headlines added noise, not signal.'}</p>`;
  });
  const a = rs.find(r => r.model === 'hn'), b = rs.find(r => r.model === 'hn_sun');
  if (a && b && a.twin_avg_net_pct != null && b.twin_avg_net_pct != null) {
    const d = (b.avg_net_pct - a.avg_net_pct);
    html += `<p class="chart-note"><b>Timing comparison:</b> Sunday timing minus Friday timing is ${val(d, 3).text || d.toFixed(3)} per trade. ${Math.abs(d) < 0.05 ? 'Too close to call.' : d > 0 ? 'Sunday timing looks better in the backtest.' : 'Friday timing looks better in the backtest.'}</p>`;
  }
  el.innerHTML = html;
}

function renderEcho() {
  const el = document.getElementById('echo-body');
  const e = D.echo, st = e && e.styles[style];
  if (!st) { el.innerHTML = `<div class="empty">The first ECHO result appears after the next Friday run.</div>`; return; }
  const per = style === 'daily' ? 'day' : 'week';
  const chip = t => `<span class="chip">${t}</span>`;
  const label = { pass: 'PASS', worse: 'WORSE', "can't tell": "can't tell", exploratory: 'exploratory' };
  let html = `<div class="meta" style="margin-bottom:12px">${chip(st.primary ? 'Main test' : 'Exploratory only')}${chip(`${st.start} to ${st.end}`)}${chip(`${e.ci_level_pct}% intervals`)}</div>`;
  html += `<div class="panel scroll"><p class="chart-title">The four comparisons, decided in advance</p>
    <p class="chart-note">Average difference in net return per ${per}, with a bootstrap interval (resampled in ${e.block_periods}-${per} blocks, widened because there are four comparisons). PASS needs the whole interval above zero and a positive difference in both halves of the period. Only weekly-swing gets a verdict; "can't tell" is the expected answer for small gaps.</p>
    <table><thead><tr><th>Question</th><th>Gap per ${per}</th><th>Interval</th><th>1st / 2nd half</th><th>Verdict</th></tr></thead><tbody>
    ${st.comparisons.map(c => `<tr><td>${c.question}<span class="desc">${c.a} minus ${c.b}</span></td>
      <td class="${cls(c.mean_diff_pct)}">${pct(c.mean_diff_pct, 3)}</td>
      <td>${pct(c.ci_lo_pct, 3)} to ${pct(c.ci_hi_pct, 3)}</td>
      <td>${pct(c.first_half_pct, 3)} / ${pct(c.second_half_pct, 3)}</td>
      <td><b>${label[c.verdict] || c.verdict}</b></td></tr>`).join('')}</tbody></table></div>`;
  const row = (m, r, extra) => `<tr><td>${name(m)}</td>${extra || ''}<td class="${cls(r.mean_period_pct)}">${pct(r.mean_period_pct, 3)}</td>
    <td class="${cls(r.total_pct)}">${pct(r.total_pct, 1)}</td><td>${r.sharpe == null ? '–' : r.sharpe.toFixed(2)}</td>
    <td>${pct(r.max_dd_pct, 1)}</td><td>${r.turnover == null ? '–' : (r.turnover * 100).toFixed(0) + '%'}</td></tr>`;
  html += `<div class="panel scroll"><p class="chart-title">Stock-picking test: always the top picks, equal money, never skips</p>
    <p class="chart-note">Isolates how well each model chooses. Average net return per ${per}; turnover is the share of the picks replaced each ${per}.</p>
    <table><thead><tr><th>Model</th><th>Per ${per}</th><th>Total</th><th>Sharpe</th><th>Worst fall</th><th>Turnover</th></tr></thead><tbody>
    ${Object.entries(st.selection).map(([m, r]) => row(m, r)).join('')}
    <tr class="base"><td>Buy every stock, same ${per}s</td><td class="${cls(st.buy_all.mean_period_pct)}">${pct(st.buy_all.mean_period_pct, 3)}</td><td>${pct(st.buy_all.total_pct, 1)}</td><td>–</td><td>–</td><td>–</td></tr>
    </tbody></table></div>`;
  const tr = Object.entries(st.trading || {});
  if (tr.length) {
    html += `<div class="panel scroll"><p class="chart-title">Trading test: may skip, 20% cap, the rest stays cash</p>
      <p class="chart-note">A model trades only when it clears its bar (gbm: 0.5 chance of beating costs; return models: predicted return above the ${D.cost_pct.toFixed(2)}% cost). Rank models have no natural bar.</p>
      <table><thead><tr><th>Model</th><th>Bar</th><th>Per ${per}</th><th>Total</th><th>Sharpe</th><th>Worst fall</th><th>Turnover</th></tr></thead><tbody>
      ${tr.map(([m, r]) => row(m, r, `<td>${r.bar}</td>`)).join('')}</tbody></table></div>`;
  }
  html += `<p class="warn">About ${(Object.values(st.selection)[0] || {}).periods || '?'} test ${per}s: small gaps can't be told apart from luck. The locked holdout is untouched.</p>`;
  el.innerHTML = html;
}

function render() {
  document.querySelectorAll('.tab').forEach(b => b.setAttribute('aria-selected', b.textContent === style));
  renderLive(); renderBoard(); renderHN(); renderEcho(); renderFinal(); renderPros();
}

meta(); tabs(); render();
</script>
</body>
</html>
"""
