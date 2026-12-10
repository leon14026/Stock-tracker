"""Build the static scoreboard site (site/index.html) from the reports and the
paper-trading logs. Plain HTML + Chart.js; GitHub Pages serves it as-is."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from . import models
from .config import ROOT
from .evaluate import REPORTS

SITE_DIR = ROOT / "site"
REPO_URL = "https://github.com/leon14026/Stock-tracker"


def _read(name: str):
    p = REPORTS / name
    return json.loads(p.read_text()) if p.exists() else None


def build(settings: dict, paper_summary: dict, out_dir: Path = SITE_DIR) -> Path:
    payload = {
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "holdout_start": str(settings["holdout_start"].date()),
        "cost_pct": settings["cost"] * 100,
        "featured": settings["featured_model"],
        "models": settings["models"],
        "descriptions": models.DESCRIPTIONS,
        "ml": sorted(models.ML_MODELS),
        "styles": {k: v.describe() for k, v in settings["styles"].items()},
        "leaderboard": _read("leaderboard.json"),
        "final": _read("final_test.json"),
        "paper": paper_summary,
        "repo": REPO_URL,
    }
    out_dir.mkdir(exist_ok=True)
    html = TEMPLATE.replace("__DATA__", json.dumps(payload).replace("</", "<\\/"))
    path = out_dir / "index.html"
    path.write_text(html)
    (out_dir / ".nojekyll").write_text("")
    return path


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
    --series-4: #f2a600; --series-5: #ee7fac; --series-7: #6a4ce2;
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
  .chart-title { font-weight: 600; margin: 0 0 2px; }
  .chart-note { color: var(--text-faint); font-size: 13px; margin: 0 0 12px; }
  table { width: 100%; border-collapse: collapse; font-size: 14px; font-variant-numeric: tabular-nums; }
  th, td { text-align: right; padding: 9px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
  th:first-child, td:first-child { text-align: left; }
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
    <p class="lede">Three common ML models and three no-brain rules pick TSX stocks under the same
      rules, with the same costs. Every one is measured against buying every stock and against simply
      holding the TSX 60 index fund (XIU). Paper money only, updated automatically after each close.</p>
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

  <section id="final">
    <h2>Locked final test</h2>
    <div id="final-body"></div>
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
  'buy-all': css('--text-faint'), 'XIU (hold)': css('--text-primary') };
const RULE = m => !D.ml.includes(m) && m in D.descriptions;
const pct = (v, d = 2) => v == null ? '–' : (v > 0 ? '+' : '') + v.toFixed(d) + '%';
const cls = v => v == null ? '' : v > 0 ? 'pos' : v < 0 ? 'neg' : '';
const sw = m => `<span class="swatch" style="background:${COLORS[m] || '#999'}"></span>`;
let style = Object.keys(D.styles).includes('weekly-swing') ? 'weekly-swing' : Object.keys(D.styles)[0];
const charts = {};

function meta() {
  const nTrades = Object.values(D.paper || {}).reduce((a, s) =>
    a + Object.values(s.models || {}).reduce((b, m) => b + m.trades, 0), 0);
  document.getElementById('meta').innerHTML = [
    `Updated ${D.updated}`, `${D.models.length} strategies`, `${nTrades} paper trades scored`,
    `Holdout locked from ${D.holdout_start}`].map(t => `<span class="chip">${t}</span>`).join('');
  document.getElementById('cost-note').textContent =
    `Every trade pays ${D.cost_pct.toFixed(2)}% round trip for spread, slippage and fees.`;
  document.getElementById('model-list').innerHTML = D.models.map(m =>
    `<dt>${sw(m)}${m}</dt><dd>${D.descriptions[m]}${D.ml.includes(m) ? ' (machine learning)' : ' (fixed rule, no learning)'}</dd>`).join('');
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

function lineChart(id, dates, series, order) {
  if (charts[id]) charts[id].destroy();
  const ds = order.filter(k => series[k]).map(k => ({
    label: k, data: series[k], borderColor: COLORS[k] || '#999', backgroundColor: COLORS[k] || '#999',
    borderWidth: k === 'XIU (hold)' || k === D.featured ? 2.5 : 2,
    borderDash: RULE(k) ? [5, 4] : k === 'buy-all' ? [2, 3] : [],
    pointRadius: 0, pointHoverRadius: 5, tension: 0 }));
  charts[id] = new Chart(document.getElementById(id), {
    type: 'line', data: { labels: dates, datasets: ds },
    options: { responsive: true, maintainAspectRatio: false, animation: false,
      interaction: { mode: 'index', intersect: false },
      scales: { x: { ticks: { maxTicksLimit: 7, color: css('--text-faint') }, grid: { display: false } },
                y: { ticks: { color: css('--text-faint'), callback: v => pct((v - 1) * 100, 0) },
                     grid: { color: css('--line') } } },
      plugins: { legend: { position: 'bottom', labels: { boxWidth: 12, boxHeight: 2, color: css('--text-secondary') } },
        tooltip: { itemSort: (a, b) => b.raw - a.raw,
          callbacks: { label: c => ` ${c.dataset.label}: ${pct((c.raw - 1) * 100)}` } } } } });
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
  if (!ms.length) { el.innerHTML = html + `<div class="empty">Trades are open; results appear once the first ones close.</div>`; return; }
  const rows = ms.map(([m, r]) => ({ model: m, ...r })).sort((a, b) => b.avg_net_pct - a.avg_net_pct);
  const best = rows.filter(r => D.ml.includes(r.model)).sort((a, b) => b.total_pct - a.total_pct)[0];
  html += cards(best && { model: best.model, total: best.total_pct }, undefined, s.xiu_total_pct, 'ML model (live)');
  html += `<div class="panel"><p class="chart-title">Growth of $1, paper trades</p>
    <p class="chart-note">${s.start} to ${s.end} · after costs · hover for values</p><div class="chart-box"><canvas id="c-live"></canvas></div></div>`;
  html += `<div class="panel scroll"><table><thead><tr><th>Strategy</th><th>Trades</th><th>Win rate</th><th>Avg / trade</th><th>Total</th></tr></thead><tbody>
    ${rows.map(r => `<tr><td>${sw(r.model)}${r.model}<span class="desc">${D.descriptions[r.model]}</span></td><td>${r.trades}</td>
      <td>${(r.win_rate * 100).toFixed(1)}%</td><td class="${cls(r.avg_net_pct)}">${pct(r.avg_net_pct, 3)}</td><td class="${cls(r.total_pct)}">${pct(r.total_pct)}</td></tr>`).join('')}
    <tr class="base"><td>XIU (hold)</td><td>–</td><td>–</td><td>–</td><td class="${cls(s.xiu_total_pct)}">${pct(s.xiu_total_pct)}</td></tr>
    </tbody></table></div>`;
  if (rows[0].trades < 100) html += `<p class="warn">Under 100 finished trades per strategy: far too few to separate skill from luck.</p>`;
  el.innerHTML = html;
  const series = Object.fromEntries(ms.map(([m, r]) => [m, r.equity]));
  lineChart('c-live', s.dates, series, D.models);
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
    <div class="chart-box"><canvas id="${id}"></canvas></div></div>`;
  html += `<div class="panel scroll"><table><thead><tr><th>Strategy</th><th>Trades</th><th>Win rate</th><th>Avg / trade</th><th>Edge vs buy-all</th><th>Total</th><th>Max DD</th><th>AUC</th></tr></thead><tbody>
    ${rows.map(r => `<tr><td>${sw(r.model)}${r.model}<span class="desc">${D.descriptions[r.model]}</span></td><td>${r.trades}</td>
      <td>${r.win_rate == null ? '–' : (r.win_rate * 100).toFixed(1) + '%'}</td><td class="${cls(r.avg_net_pct)}">${pct(r.avg_net_pct, 3)}</td>
      <td class="${cls(r.edge_vs_buy_all)}">${pct(r.edge_vs_buy_all, 3)}</td><td class="${cls(r.total_pct)}">${pct(r.total_pct, 1)}</td>
      <td>${pct(r.max_dd_pct, 1)}</td><td>${r.auc == null ? '–' : r.auc.toFixed(3)}</td></tr>`).join('')}
    <tr class="base"><td>buy-all</td><td>–</td><td>–</td><td class="${cls(base.buy_all_avg_net_pct)}">${pct(base.buy_all_avg_net_pct, 3)}</td><td>–</td><td class="${cls(base.buy_all_total_pct)}">${pct(base.buy_all_total_pct, 1)}</td><td>–</td><td>–</td></tr>
    <tr class="base"><td>XIU (hold)</td><td>–</td><td>–</td><td>–</td><td>–</td><td class="${cls(base.xiu_total_pct)}">${pct(base.xiu_total_pct, 1)}</td><td>–</td><td>–</td></tr>
    </tbody></table></div>`;
  return html;
}

function renderBoard() {
  const el = document.getElementById('bt-body');
  const lb = D.leaderboard;
  document.getElementById('bt-sub').textContent = lb
    ? `Walk-forward test on history before ${D.holdout_start}: each model trains only on the past, is tested on the next quarter, then retrains. Generated ${lb.generated.slice(0, 10)}.`
    : '';
  if (!lb || !lb.baselines[style]) { el.innerHTML = `<div class="empty">Leaderboard not built yet.</div>`; return; }
  el.innerHTML = boardHTML(lb, 'c-bt', 'ML model (backtest)');
  const c = lb.curves[style];
  lineChart('c-bt', c.dates, c.series, [...D.models, 'buy-all', 'XIU (hold)']);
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
  if (c) lineChart('c-final', c.dates, c.series, [...D.models, 'buy-all', 'XIU (hold)']);
}

function overfitHTML() {
  if (!D.leaderboard) return '';
  const get = (res, m) => res.rows.find(r => r.style === style && r.model === m);
  const rows = D.models.map(m => ({ m, bt: get(D.leaderboard, m), ho: get(D.final, m) })).filter(r => r.bt && r.ho)
    .sort((a, b) => b.bt.edge_vs_buy_all - a.bt.edge_vs_buy_all);
  const rank = key => Object.fromEntries([...rows].sort((a, b) => b[key].edge_vs_buy_all - a[key].edge_vs_buy_all).map((r, i) => [r.m, i + 1]));
  const rb = rank('bt'), rh = rank('ho');
  return `<div class="panel scroll"><p class="chart-title">Did the backtest winners hold up?</p>
    <p class="chart-note">Edge per trade vs buying every stock, before and after the lock. A model that drops sharply was fitting the past, not learning a pattern ("overfitting").</p>
    <table><thead><tr><th>Strategy</th><th>Backtest edge</th><th>Rank</th><th>Holdout edge</th><th>Rank</th></tr></thead><tbody>
    ${rows.map(r => `<tr><td>${sw(r.m)}${r.m}</td><td class="${cls(r.bt.edge_vs_buy_all)}">${pct(r.bt.edge_vs_buy_all, 3)}</td><td>#${rb[r.m]}</td>
      <td class="${cls(r.ho.edge_vs_buy_all)}">${pct(r.ho.edge_vs_buy_all, 3)}</td><td>#${rh[r.m]}</td></tr>`).join('')}
    </tbody></table></div>`;
}

function render() {
  document.querySelectorAll('.tab').forEach(b => b.setAttribute('aria-selected', b.textContent === style));
  renderLive(); renderBoard(); renderFinal();
}

meta(); tabs(); render();
</script>
</body>
</html>
"""
