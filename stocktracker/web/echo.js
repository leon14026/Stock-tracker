(function () {
  const data = JSON.parse(document.getElementById("echo-data").textContent);
  const main = document.getElementById("main");
  const money = new Intl.NumberFormat("en-CA", { style: "currency", currency: "CAD" });
  const SERIES = [
    ["consensus", "ECHO Consensus v1", true],
    ["XIU", "XIU Buy & Hold", true],
    ["gbm_r", "ECHO-R", false],
    ["gbm_rank", "ECHO-Rank", false],
    ["reversal", "Reversal", false],
    ["XIU_matched", "XIU Matched Timing", false],
  ];
  if (data.adaptive && data.adaptive.prospective) {
    SERIES.push(["adaptive", "ECHO Adaptive 2Y", false]);
  }
  const RANGES = ["1W", "1M", "3M", "6M", "YTD", "1Y", "All"];
  let chart;
  let startClock = null;
  let range = "All";
  let dollars = true;
  let marks = false;
  let tableMode = false;
  const shown = Object.fromEntries(SERIES.map(([id, , on]) => [id, on]));

  function applyAppearance(pref, persist) {
    const systemDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    const dark = pref === "dark" || (pref === "system" && systemDark);
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    document.documentElement.dataset.appearance = pref;
    document.querySelectorAll("[data-appearance]").forEach((button) => {
      button.setAttribute("aria-checked", String(button.dataset.appearance === pref));
    });
    if (persist) localStorage.setItem("echo-appearance", pref);
    if (chart) paint();
  }

  function bootAppearance() {
    const query = new URLSearchParams(location.search).get("appearance");
    const stored = localStorage.getItem("echo-appearance");
    applyAppearance(query || stored || "light", false);
  }

  function account(name) {
    return ((data.portfolio || {}).accounts || {})[name] || {};
  }

  function curve(name) {
    if (name === "adaptive") {
      const book = ((((data.adaptive || {}).prospective || {}).performance || {}).accounts || {}).adaptive;
      return (book && book.equity_curve) || [];
    }
    const fromPerf = (((data.performance || {}).accounts || {})[name] || {}).equity_curve;
    return fromPerf || account(name).equity_curve || [];
  }

  function fmtMoney(value) {
    if (value == null || Number.isNaN(Number(value))) return "—";
    return money.format(Number(value));
  }

  function fmtPct(value) {
    if (value == null || Number.isNaN(Number(value))) return "—";
    const n = Number(value) * 100;
    const sign = n > 0 ? "+" : "";
    return sign + n.toFixed(2) + "%";
  }

  function cls(value) {
    const n = Number(value);
    if (!n) return "";
    return n > 0 ? "up" : "down";
  }

  function riskFor(vol) {
    if (vol == null) return null;
    const bands = data.risk_bands || [];
    for (const band of bands) {
      if (Number(vol) < band.below) return band;
    }
    return { level: 5, label: "Very high" };
  }

  function score(row) {
    if (row.consensus_percentile == null) return null;
    return Math.round(Number(row.consensus_percentile) * 100);
  }

  function el(tag, attrs, text) {
    const node = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([key, value]) => {
      if (key === "class") node.className = value;
      else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
      else if (value != null) node.setAttribute(key, value);
    });
    if (text != null) node.textContent = text;
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function banner() {
    if (data.mode !== "preview") return null;
    return el("div", { class: "banner" },
      "Synthetic preview. These figures are not recommendations, not prices, and not the live account.");
  }

  function stat(label, text, className) {
    const wrap = el("div");
    wrap.append(el("span", { class: "k" }, label), el("span", { class: "n " + (className || "") }, text));
    return wrap;
  }

  function portfolioBlock() {
    const book = account("consensus");
    const xiu = account("XIU");
    const equity = Number(book.equity ?? book.capital ?? 100000);
    const capital = Number(book.capital ?? 100000);
    const gain = equity - capital;
    const ret = capital ? gain / capital : 0;
    const xiuEq = xiu.equity;
    const rel = xiu.bought && xiuEq != null ? equity - Number(xiuEq) : null;
    const panel = el("section", { class: "panel" });
    panel.append(el("p", { class: "kicker" }, "Simulated portfolio"));
    const title = el("h1");
    title.append(document.createTextNode(fmtMoney(equity).replace("CA$", "").trim()));
    title.append(el("span", { class: "unit" }, "CAD"));
    panel.append(title);
    panel.append(el("p", { class: "return-lg " + cls(ret) }, fmtPct(ret) + " since inception"));
    const stats = el("div", { class: "stats" });
    stats.append(
      stat("Gain", fmtMoney(gain), cls(gain)),
      stat("Versus XIU", rel == null ? "Not started" : fmtMoney(rel), rel == null ? "" : cls(rel)),
      stat("Cash", fmtMoney(book.cash)),
      stat("Drawdown", fmtPct(book.drawdown || 0), cls(book.drawdown)),
      stat("Open positions", String((book.positions || []).length))
    );
    panel.append(stats);
    return panel;
  }

  function countdown(signal) {
    if (data.mode === "preview") return "Preview date. Not a live close.";
    if (!signal || !window.EchoLogic) return "No close is scheduled.";
    const close = window.EchoLogic.sessionCloseMs(signal, data.schedule || {});
    const diff = close - Date.now();
    const when = window.EchoLogic.formatLong(signal);
    const clock = window.EchoLogic.sessionClock(signal, data.schedule || {});
    if (diff <= 0) return when + " has closed.";
    const days = Math.floor(diff / 86400000);
    const hours = Math.floor((diff % 86400000) / 3600000);
    return days + "d " + hours + "h to " + when + ", " + clock + " Toronto";
  }

  function basketView() {
    if (data.mode === "preview") {
      return { role: "current", headline: "Sample basket", notice: null, signal: (data.latest || {}).signal_date };
    }
    return window.EchoLogic.classifyBasket(data.latest, data.status, Date.now(), data.schedule || {});
  }

  function launchBlock() {
    const status = data.status || {};
    const signal = status.signal || (data.metadata || {}).next_scheduled_signal;
    const panel = el("section", { class: "panel launch" });
    panel.append(el("p", { class: "kicker" }, "Next close"));
    panel.append(el("h2", {}, signal && window.EchoLogic ? window.EchoLogic.formatLong(signal) : (signal || "Unscheduled")));
    panel.append(el("p", { class: "countdown", id: "count" }, countdown(signal)));
    return panel;
  }

  function briefingBlock() {
    const lines = data.briefing || [];
    const details = el("details", { class: "panel briefing span" });
    const summary = el("summary");
    summary.append(el("strong", {}, "Weekly briefing"));
    summary.append(el("span", { class: "hint" }, lines[0] || "No briefing"));
    details.append(summary);
    const body = el("div", { class: "body" });
    lines.slice(1).forEach((line) => body.append(el("p", {}, line)));
    if (data.risk_note) body.append(el("p", { class: "note" }, data.risk_note));
    details.append(body);
    return details;
  }

  function rangeStart(key, last) {
    const day = new Date(last + "T00:00:00");
    const copy = new Date(day);
    if (key === "1W") copy.setDate(copy.getDate() - 7);
    else if (key === "1M") copy.setMonth(copy.getMonth() - 1);
    else if (key === "3M") copy.setMonth(copy.getMonth() - 3);
    else if (key === "6M") copy.setMonth(copy.getMonth() - 6);
    else if (key === "YTD") return last.slice(0, 4) + "-01-01";
    else if (key === "1Y") copy.setFullYear(copy.getFullYear() - 1);
    else return "0000-01-01";
    return copy.toISOString().slice(0, 10);
  }

  function visibleCurves() {
    const curves = {};
    SERIES.filter(([id]) => shown[id]).forEach(([id]) => {
      const rows = curve(id);
      if (rows.length) curves[id] = rows;
    });
    return curves;
  }

  function paint() {
    const canvas = document.getElementById("chart");
    if (!canvas || !window.Chart || !window.EchoLogic) return;
    window.Chart.defaults.font.family = "IBM Plex Mono, ui-monospace, monospace";
    const aligned = window.EchoLogic.alignSeries(visibleCurves());
    const last = aligned.dates[aligned.dates.length - 1];
    const start = last ? rangeStart(range, last) : "0000-01-01";
    const keep = aligned.dates.map((date, index) => date >= start ? index : -1).filter((index) => index >= 0);
    const labels = keep.map((index) => aligned.dates[index]);
    if (labels.length < 2) return;
    const capital = Number(account("consensus").capital || 100000);
    const events = new Set(window.EchoLogic.eventDates(data.transactions));
    const ink = getComputedStyle(document.documentElement).getPropertyValue("--muted").trim() || "#637168";
    const colors = {
      consensus: getComputedStyle(document.documentElement).getPropertyValue("--primary").trim(),
      XIU: ink, gbm_r: "#147D52", gbm_rank: "#8A6A2F", reversal: "#B54747", XIU_matched: "#3E6B8A",
      adaptive: "#1F6B4A",
    };
    const sets = Object.entries(aligned.series).map(([id, values]) => {
      const sliced = keep.map((index) => values[index]);
      const display = dollars ? sliced : window.EchoLogic.toPercent(sliced, capital);
      return {
        label: SERIES.find((row) => row[0] === id)[1],
        data: display,
        borderColor: colors[id] || ink,
        backgroundColor: "transparent",
        borderWidth: id === "consensus" ? 2.25 : 1.5,
        borderDash: id === "adaptive" ? [2, 3] : (id === "XIU" || id === "XIU_matched" ? [5, 4] : undefined),
        pointRadius: window.EchoLogic.markerRadii(labels, [...events], id, marks),
        pointHoverRadius: 4,
        spanGaps: false,
        tension: 0.12,
      };
    });
    if (chart) chart.destroy();
    chart = new window.Chart(canvas, {
      type: "line",
      data: { labels, datasets: sets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? false : { duration: 280 },
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              title: (items) => items[0] ? items[0].label : "",
              label: (item) => {
                const raw = item.parsed.y;
                if (raw == null || Number.isNaN(raw)) return item.dataset.label + " —";
                return item.dataset.label + " " + (dollars ? fmtMoney(raw) : raw.toFixed(2) + "%");
              },
            },
          },
        },
        scales: {
          x: { ticks: { maxTicksLimit: 6, color: ink, font: { family: "IBM Plex Mono", size: 11 } }, grid: { display: false } },
          y: {
            afterFit: (scale) => { scale.width = Math.max(scale.width, 72); },
            ticks: {
              color: ink,
              font: { family: "IBM Plex Mono", size: 11 },
              callback: (value) => dollars ? Number(value).toLocaleString("en-CA") : Number(value).toFixed(1) + "%",
            },
            grid: { color: "rgba(127,127,127,0.28)" },
          },
        },
      },
    });
  }

  function chartBlock() {
    const panel = el("section", { class: "panel span" });
    const longest = Math.max(0, ...SERIES.map(([id]) => curve(id).length));
    const head = el("div", { class: "chart-head" });
    const titles = el("div");
    titles.append(el("p", { class: "kicker" }, "Prospective performance"));
    head.append(titles);
    if (longest >= 2) {
      const modes = el("div", { class: "ranges" });
      ["CAD", "%"].forEach((label) => {
        const button = el("button", { type: "button", "aria-pressed": String((label === "CAD") === dollars) }, label);
        button.addEventListener("click", () => { dollars = label === "CAD"; route(); });
        modes.append(button);
      });
      head.append(modes);
    }
    panel.append(head);
    if (longest < 2) {
      panel.append(el("p", { class: "note" }, "Prospective tracking starts after the first filled week. No paper curve is available yet."));
      panel.append(historicalBlock());
      return panel;
    }
    const primary = el("div", { class: "toggles" });
    SERIES.filter((row) => row[2]).forEach(([id, label]) => primary.append(seriesButton(id, label)));
    panel.append(primary);
    const extra = el("details");
    extra.append(el("summary", { class: "note" }, "Add comparison"));
    const more = el("div", { class: "toggles" });
    SERIES.filter((row) => !row[2]).forEach(([id, label]) => more.append(seriesButton(id, label)));
    extra.append(more);
    panel.append(extra);
    const ranges = el("div", { class: "ranges" });
    RANGES.forEach((key) => {
      const button = el("button", { type: "button", "aria-pressed": String(range === key) }, key);
      button.addEventListener("click", () => { range = key; route(); });
      ranges.append(button);
    });
    panel.append(ranges);
    const events = window.EchoLogic.eventDates(data.transactions);
    if (events.length) {
      const marker = el("button", { class: "text-btn", type: "button", "aria-pressed": String(marks) }, "Fills");
      marker.addEventListener("click", () => { marks = !marks; route(); });
      panel.append(marker);
    }
    const box = el("div", { class: "chart-box" });
    box.append(el("canvas", { id: "chart", "aria-label": "Prospective equity" }));
    panel.append(box);
    panel.append(el("p", { class: "note" }, "Percentage view uses each account's starting capital. A missing session is a gap. This chart is not the historical backtest."));
    return panel;
  }

  function seriesButton(id, label) {
    const button = el("button", { type: "button", "aria-pressed": String(!!shown[id]) }, label);
    if (id === "consensus" || id === "XIU" || id === "adaptive") {
      const style = id === "XIU" ? " dashed" : (id === "adaptive" ? " dotted" : "");
      button.prepend(el("i", { class: "swatch" + style, "aria-hidden": "true" }));
    }
    if (curve(id).length < 2) button.disabled = true;
    button.addEventListener("click", () => { shown[id] = !shown[id]; route(); });
    return button;
  }

  function historicalBlock() {
    const hist = data.historical;
    if (!hist || !(hist.equity || []).length) return el("p", { class: "note" }, "No historical simulation file is available.");
    const details = el("details", { class: "historical" });
    details.append(el("summary", {}, hist.label + " · " + hist.start + " to " + hist.end));
    const body = el("div");
    body.append(el("p", { class: "note" }, hist.kind + ". Cost: " + hist.cost + ". This curve is not the prospective paper account."));
    if (hist.survivorship) body.append(el("p", { class: "note" }, hist.survivorship));
    const box = el("div", { class: "chart-box" });
    box.append(el("canvas", { id: "hist-chart", "aria-label": "Historical simulation equity" }));
    body.append(box);
    details.append(body);
    details.addEventListener("toggle", () => { if (details.open) paintHistorical(); });
    return details;
  }

  function paintHistorical() {
    const canvas = document.getElementById("hist-chart");
    const hist = data.historical;
    if (!canvas || !window.Chart || !hist) return;
    const ink = getComputedStyle(document.documentElement).getPropertyValue("--primary").trim();
    new window.Chart(canvas, {
      type: "line",
      data: {
        labels: hist.equity.map((row) => row.date),
        datasets: [{ data: hist.equity.map((row) => row.equity), borderColor: ink, pointRadius: 0, borderWidth: 1.75, tension: 0.1 }],
      },
      options: {
        responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } },
        scales: { x: { ticks: { maxTicksLimit: 6 } }, y: { ticks: { callback: (value) => Number(value).toLocaleString("en-CA") } } },
      },
    });
  }

  function card(row, index) {
    const article = el("article", { class: "panel card", id: index === 4 ? "last-card" : null });
    const top = el("div", { class: "card-top" });
    top.append(el("span", { class: "rank" }, String(index + 1).padStart(2, "0")));
    const ticker = row.ticker || "—";
    top.append(el("span", { class: "initials", "aria-hidden": "true" }, ticker.replace(".TO", "").slice(0, 2)));
    article.append(top);
    if (row.display_name) article.append(el("p", { class: "name" }, row.display_name));
    article.append(el("p", { class: "ticker" }, ticker));
    article.append(el("p", { class: "sector" }, row.sector || "Sector not recorded"));
    if (row.close != null) {
      const price = el("p", { class: "price" }, fmtMoney(row.close));
      if (row.close_date) price.append(el("span", { class: "note" }, "  " + row.close_date));
      article.append(price);
      if (row.daily_change != null) article.append(el("p", { class: cls(row.daily_change) }, fmtPct(row.daily_change)));
    }
    const line = el("div", { class: "scoreline" });
    const value = score(row);
    line.append(el("span", {}, value == null ? "—" : String(value) + " / 100"));
    line.append(el("span", {}, (row.top_five_agreement || 0) + "/3 models"));
    article.append(line);
    const band = riskFor(row.volatility_20d);
    const risk = el("p", { class: "risk" });
    if (band) {
      const segs = el("span", { class: "segments", "aria-hidden": "true" });
      for (let i = 1; i <= 5; i += 1) segs.append(el("i", { class: i <= band.level ? "on" : "" }));
      risk.append(segs, document.createTextNode("Risk " + band.level + " · " + band.label));
    }
    article.append(risk);
    article.append(el("p", { class: "why" }, row.rationale || ""));
    return article;
  }

  function recommendationsBlock() {
    const wrap = el("section", { class: "span", id: "week" });
    const view = basketView();
    const head = el("div", { class: "row-head" });
    head.append(el("h2", {}, view.headline || "This week"));
    const picks = view.role === "none" ? [] : ((data.latest && data.latest.recommended) || []);
    if (picks.length) {
      const toggle = el("div", { class: "seg", role: "group", "aria-label": "Recommendation layout" });
      ["Cards", "Table"].forEach((label) => {
        const on = (label === "Table") === tableMode;
        const button = el("button", { type: "button", "aria-pressed": String(on) }, label);
        button.addEventListener("click", () => { tableMode = label === "Table"; route(); });
        toggle.append(button);
      });
      head.append(toggle);
    }
    wrap.append(head);
    if (view.notice) wrap.append(el("p", { class: "note", id: "basket-notice" }, view.notice));
    if (!picks.length) {
      wrap.append(el("p", { class: "note" }, "No current basket."));
      return wrap;
    }
    const latest = data.latest || {};
    wrap.append(el("p", { class: "shared" },
      "Signal " + (latest.signal_date || "—") + " · Entry " + (latest.entry_date || "—") + " · Exit " + (latest.exit_date || "—")
      + " · " + (latest.deployment || "status not recorded")
      + ". Proposed allocation is 20% each. The score is rank strength, not a probability of profit."));
    if (!tableMode) {
      const grid = el("div", { class: "cards" });
      picks.forEach((row, index) => grid.append(card(row, index)));
      wrap.append(grid);
    } else {
      const table = el("table");
      const headRow = el("tr");
      ["Rank", "Name", "Ticker", "Score", "Agreement", "Risk"].forEach((name) => headRow.append(el("th", {}, name)));
      const thead = el("thead");
      thead.append(headRow);
      table.append(thead);
      const body = el("tbody");
      picks.forEach((row, index) => {
        const tr = el("tr");
        const band = riskFor(row.volatility_20d);
        [String(index + 1), row.display_name || "—", row.ticker, score(row) == null ? "—" : String(score(row)),
          (row.top_five_agreement || 0) + "/3", band ? band.label : "—"].forEach((text) => tr.append(el("td", {}, text)));
        body.append(tr);
      });
      table.append(body);
      const scroller = el("div", { class: "table-wrap panel" });
      scroller.append(table);
      wrap.append(scroller);
    }
    return wrap;
  }

  function overview() {
    const grid = el("div", { class: "overview" });
    grid.append(portfolioBlock(), launchBlock(), briefingBlock(), chartBlock(), recommendationsBlock());
    return grid;
  }

  function historyCard(row) {
    const panel = el("article", { class: "panel" });
    panel.append(el("h2", {}, row.signal_date || "Undated"));
    panel.append(el("p", { class: "note" }, "Entry " + (row.entry_date || "—") + " · Exit " + (row.exit_date || "—") + " · " + (row.deployment || "status not recorded")));
    (row.recommended || []).forEach((pick) => panel.append(el("p", { class: "ticker" }, pick.ticker)));
    return panel;
  }

  function recommendationsPage() {
    const page = el("div");
    page.append(el("p", { class: "kicker" }, "Recommendations"));
    page.append(el("h1", {}, "Recorded baskets"));
    page.append(el("p", { class: "note" }, "History lists recommendations. A purchase exists only when the simulated account shows a fill."));
    const history = data.history || [];
    if (!history.length) page.append(el("p", {}, "The consensus history is empty. " + ((data.status || {}).reason || "")));
    history.forEach((row) => page.append(historyCard(row)));
    const adaptive = el("section");
    adaptive.append(el("h2", {}, "ECHO Adaptive 2Y"));
    adaptive.append(el("p", { class: "note" }, "A separate experimental book. These cards are not the consensus history."));
    const rows = (((data.adaptive || {}).prospective || {}).history) || [];
    if (!rows.length) adaptive.append(el("p", {}, "Adaptive has not recorded a basket."));
    rows.forEach((row) => adaptive.append(historyCard(row)));
    page.append(adaptive);
    return page;
  }

  function portfolioPage() {
    const page = el("div");
    page.append(el("p", { class: "kicker" }, "Simulated accounts"));
    page.append(el("h1", {}, "Portfolio"));
    page.append(el("p", { class: "note" }, "Each account starts at 100,000 CAD. Adaptive is a separate book. No brokerage is connected."));
    const table = el("table");
    const hr = el("tr");
    ["Account", "Equity", "Cash", "Drawdown", "Positions"].forEach((name) => hr.append(el("th", {}, name)));
    table.append(hr);
    const books = Object.entries((data.portfolio || {}).accounts || {});
    const extra = ((((data.adaptive || {}).prospective || {}).portfolio || {}).accounts) || {};
    Object.entries(extra).forEach(([name, book]) => books.push([name, book]));
    books.forEach(([name, book]) => {
      const tr = el("tr");
      [book.role || name, fmtMoney(book.equity), fmtMoney(book.cash), fmtPct(book.drawdown || 0), String((book.positions || []).length)]
        .forEach((text) => tr.append(el("td", {}, text)));
      table.append(tr);
    });
    const scroller = el("div", { class: "table-wrap panel" });
    scroller.append(table);
    page.append(scroller);
    page.append(el("p", { class: "note" }, "Holdings detail, the allocation calculator and manual tracking come in the next release."));
    return page;
  }

  function explorePage() {
    const page = el("div");
    page.append(el("p", { class: "kicker" }, "Universe"));
    page.append(el("h1", {}, "Explore"));
    page.append(el("p", { class: "note" }, "Search and sector ranking of the Canadian universe arrive in the next release. No watchlist in this version."));
    const latest = (data.latest && data.latest.ranking) || [];
    if (!latest.length) {
      page.append(el("p", {}, "No ranked universe is stored yet."));
      return page;
    }
    const list = el("ul", { class: "universe" });
    latest.forEach((row) => list.append(el("li", {}, row.ticker)));
    page.append(list);
    return page;
  }

  function labPage() {
    const page = el("div");
    page.append(el("p", { class: "kicker" }, "Research"));
    page.append(el("h1", {}, "Research Lab"));
    page.append(el("p", { class: "note" }, "The existing scoreboard is unchanged. It is a historical overlapping-account backtest, separate from the prospective paper accounts on Overview."));
    const link = el("a", { href: "lab.html" }, "Open the scoreboard");
    page.append(link);
    const study = (data.adaptive || {}).historical;
    const panel = el("section", { class: "panel" });
    panel.append(el("h2", {}, "ECHO Adaptive 2Y, historical"));
    panel.append(el("p", { class: "note" }, "Development-period simulation. It is not the prospective Adaptive account and it is not the live consensus account."));
    if (!study) {
      panel.append(el("p", {}, "The historical comparison has not been published."));
    } else {
      const table = el("table");
      const head = el("tr");
      ["Account", "Total return", "Sharpe", "Max drawdown", "Win rate"].forEach((label) => head.append(el("th", {}, label)));
      table.append(head);
      Object.entries(study.accounts || {}).forEach(([name, row]) => {
        const tr = el("tr");
        [name, fmtPct(row.total_return), row.sharpe_daily == null ? "—" : String(row.sharpe_daily),
          fmtPct(row.max_drawdown), row.win_rate == null ? "—" : fmtPct(row.win_rate)]
          .forEach((text) => tr.append(el("td", {}, text)));
        table.append(tr);
      });
      panel.append(table);
      const paired = (study.paired || {}).adaptive_minus_expanding;
      if (paired) {
        panel.append(el("p", { class: "note" },
          "Adaptive minus expanding consensus, mean weekly difference " + fmtPct(paired.mean_diff)
          + " , interval " + fmtPct(paired.ci_lo) + " to " + fmtPct(paired.ci_hi) + "."));
      }
    }
    page.append(panel);
    return page;
  }

  function route() {
    const name = (location.hash || "#/overview").replace("#/", "") || "overview";
    const pages = { overview, recommendations: recommendationsPage, portfolio: portfolioPage, explore: explorePage, lab: labPage };
    clear(main);
    const bar = banner();
    if (bar) main.append(bar);
    main.append((pages[name] || overview)());
    document.querySelectorAll("[data-route]").forEach((link) => {
      const on = link.dataset.route === name;
      if (on) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
    if (name === "overview") paint();
    main.focus();
  }

  const stamp = ((data.status || {}).as_of || data.generated || "undated").replace("T", " ").slice(0, 16);
  document.getElementById("fresh").textContent = "As of " + stamp;
  document.getElementById("collapse").addEventListener("click", () => {
    const collapsed = document.body.classList.toggle("side-collapsed");
    const button = document.getElementById("collapse");
    button.setAttribute("aria-expanded", String(!collapsed));
    button.setAttribute("aria-label", collapsed ? "Expand sidebar" : "Collapse sidebar");
  });
  document.querySelectorAll("[data-appearance]").forEach((button) => {
    button.addEventListener("click", () => applyAppearance(button.dataset.appearance, true));
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    if ((document.documentElement.dataset.appearance || "light") === "system") applyAppearance("system", false);
  });
  window.addEventListener("hashchange", route);
  bootAppearance();
  if (!location.hash) location.hash = "#/overview";
  route();
  document.body.classList.remove("is-booting");
  if (window.EchoLogic) {
    const refresh = () => {
      const y = window.scrollY;
      const signal = (data.status || {}).signal || (data.metadata || {}).next_scheduled_signal;
      const count = document.getElementById("count");
      if (count) count.textContent = countdown(signal);
      const view = basketView();
      const title = document.querySelector("#week h2");
      if (title && view.headline && title.textContent !== view.headline) title.textContent = view.headline;
      let note = document.getElementById("basket-notice");
      if (view.notice) {
        if (!note && title) {
          note = el("p", { class: "note", id: "basket-notice" }, view.notice);
          title.after(note);
        } else if (note) note.textContent = view.notice;
      } else if (note) note.remove();
      window.scrollTo(0, y);
    };
    startClock = window.EchoLogic.startStatusClock(startClock, refresh);
  }
  if (new URLSearchParams(location.search).get("measure") === "1") {
    const nav = document.querySelector(".tabbar");
    const last = document.getElementById("last-card") || document.getElementById("week");
    window.scrollTo(0, document.documentElement.scrollHeight);
    const pre = document.createElement("pre");
    pre.id = "layout-metrics";
    pre.textContent = JSON.stringify({
      scrollWidth: document.documentElement.scrollWidth,
      clientWidth: document.documentElement.clientWidth,
      lastBottom: last ? last.getBoundingClientRect().bottom : null,
      navTop: nav ? nav.getBoundingClientRect().top : null,
    });
    document.body.append(pre);
  }
})();
