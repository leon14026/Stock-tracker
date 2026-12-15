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
  const RANGES = ["1W", "1M", "3M", "6M", "YTD", "1Y", "All"];
  let chart;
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
    const stats = el("div", { class: "stats" });
    stats.append(
      stat("Gain", fmtMoney(gain), cls(gain)),
      stat("Return", fmtPct(ret), cls(ret)),
      stat("Versus XIU", rel == null ? "Not started" : fmtMoney(rel), rel == null ? "" : cls(rel)),
      stat("Cash", fmtMoney(book.cash)),
      stat("Drawdown", fmtPct(book.drawdown || 0), cls(book.drawdown)),
      stat("Open positions", String((book.positions || []).length))
    );
    panel.append(stats);
    return panel;
  }

  function countdown(signal) {
    if (!signal) return "No close is scheduled.";
    const hour = signal === "2026-12-24" ? "13:00" : "16:00";
    const close = new Date(signal + "T" + hour + ":00-05:00");
    const diff = close.getTime() - Date.now();
    if (Number.isNaN(close.getTime())) return signal;
    if (data.mode === "preview") return "Preview date. Not a live close.";
    if (diff <= 0) return "The " + signal + " close is due. A card appears only after prices for that session are in.";
    const days = Math.floor(diff / 86400000);
    const hours = Math.floor((diff % 86400000) / 3600000);
    return days + "d " + hours + "h until the " + signal + " " + hour + " Toronto close";
  }

  function launchBlock() {
    const status = data.status || {};
    const signal = status.signal || (data.metadata || {}).next_scheduled_signal;
    const panel = el("section", { class: "panel launch" });
    panel.append(el("p", { class: "kicker" }, "Next recommendation"));
    panel.append(el("h2", {}, signal || "Unscheduled"));
    panel.append(el("p", { class: "countdown", id: "count" }, countdown(signal)));
    panel.append(el("p", { class: "note" }, status.reason || "The engine has not recorded a basket."));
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

  function seriesPoints(id) {
    const rows = curve(id);
    if (!rows.length) return [];
    const last = rows[rows.length - 1].date;
    const start = rangeStart(range, last);
    const sliced = rows.filter((row) => row.date >= start);
    return sliced.length >= 2 ? sliced : rows.length >= 2 && range === "All" ? rows : sliced;
  }

  function paint() {
    const canvas = document.getElementById("chart");
    if (!canvas || !window.Chart) return;
    window.Chart.defaults.font.family = "IBM Plex Mono, ui-monospace, monospace";
    const colors = {
      consensus: getComputedStyle(document.documentElement).getPropertyValue("--primary").trim(),
      XIU: "#637168",
      gbm_r: "#147D52",
      gbm_rank: "#8A6A2F",
      reversal: "#B54747",
      XIU_matched: "#3E6B8A",
    };
    const sets = SERIES.filter(([id]) => shown[id]).map(([id, label]) => {
      const points = seriesPoints(id);
      const base = points[0] ? Number(points[0].equity) : 1;
      return {
        label: label,
        data: points.map((row) => dollars ? Number(row.equity) : (Number(row.equity) / base - 1) * 100),
        borderColor: colors[id],
        backgroundColor: "transparent",
        borderWidth: id === "consensus" ? 2 : 1.25,
        pointRadius: marks ? 2 : 0,
        tension: 0.15,
        dates: points.map((row) => row.date),
      };
    }).filter((set) => set.data.length >= 2);
    if (chart) chart.destroy();
    if (!sets.length) return;
    chart = new window.Chart(canvas, {
      type: "line",
      data: { labels: sets[0].dates, datasets: sets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? false : { duration: 280 },
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { display: false }, tooltip: {
          callbacks: {
            label: (item) => dollars ? item.dataset.label + " " + fmtMoney(item.parsed.y) : item.dataset.label + " " + item.parsed.y.toFixed(2) + "%",
          },
        } },
        scales: {
          x: { ticks: { maxTicksLimit: 6, font: { family: "IBM Plex Mono", size: 11 } }, grid: { display: false } },
          y: {
            afterFit: (scale) => { scale.width = Math.max(scale.width, 72); },
            ticks: {
              font: { family: "IBM Plex Mono", size: 11 },
              callback: (value) => dollars ? Number(value).toLocaleString("en-CA") : Number(value).toFixed(1),
            },
            grid: { color: "rgba(127,127,127,0.15)" },
          },
        },
      },
    });
  }

  function chartBlock() {
    const panel = el("section", { class: "panel span" });
    const head = el("div", { class: "chart-head" });
    const titles = el("div");
    titles.append(el("p", { class: "kicker" }, "Prospective performance"));
    titles.append(el("p", { class: "note" }, "Paper accounts only. Historical backtests stay in the Research Lab and are not drawn here."));
    head.append(titles);
    const modes = el("div", { class: "ranges" });
    ["CAD", "%"].forEach((label, index) => {
      const button = el("button", { type: "button", "aria-pressed": String(index === 0 ? dollars : !dollars) }, label);
      button.addEventListener("click", () => { dollars = label === "CAD"; paint(); route(); });
      modes.append(button);
    });
    head.append(modes);
    panel.append(head);
    const toggles = el("div", { class: "toggles" });
    SERIES.forEach(([id, label]) => {
      const button = el("button", { type: "button", "aria-pressed": String(!!shown[id]) }, label);
      const ready = curve(id).length >= 2;
      if (!ready) button.disabled = true;
      button.addEventListener("click", () => { shown[id] = !shown[id]; route(); });
      toggles.append(button);
    });
    panel.append(toggles);
    const ranges = el("div", { class: "ranges" });
    const longest = Math.max(0, ...SERIES.map(([id]) => curve(id).length));
    RANGES.forEach((key) => {
      const button = el("button", { type: "button", "aria-pressed": String(range === key) }, key);
      if (longest < 2) button.disabled = true;
      button.addEventListener("click", () => { range = key; route(); });
      ranges.append(button);
    });
    panel.append(ranges);
    if (longest < 2) {
      panel.append(el("div", { class: "empty-chart" }, "No prospective marks yet. The chart starts after the first filled week."));
    } else {
      const box = el("div", { class: "chart-box" });
      box.append(el("canvas", { id: "chart" }));
      panel.append(box);
    }
    return panel;
  }

  function card(row, index) {
    const article = el("article", { class: "panel" });
    const top = el("div", { class: "card-top" });
    top.append(el("span", { class: "rank" }, String(index + 1).padStart(2, "0")));
    const ticker = row.ticker || "—";
    top.append(el("span", { class: "initials", "aria-hidden": "true" }, ticker.slice(0, 2)));
    article.append(top);
    article.append(el("p", { class: "ticker" }, ticker));
    article.append(el("p", { class: "sector" }, row.sector || "Sector not recorded"));
    const line = el("div", { class: "scoreline" });
    const value = score(row);
    line.append(el("span", {}, value == null ? "—" : String(value) + " / 100"));
    const pips = el("span", { class: "pips", "aria-label": (row.top_five_agreement || 0) + " of 3 models" });
    for (let i = 0; i < 3; i += 1) {
      pips.append(el("i", { class: "pip" + (i < (row.top_five_agreement || 0) ? " on" : "") }));
    }
    line.append(pips);
    article.append(line);
    const band = riskFor(row.volatility_20d);
    article.append(el("p", { class: "risk" }, band ? "Risk " + band.level + " · " + band.label : "Risk not recorded"));
    article.append(el("p", { class: "note" }, "Proposed allocation 20%. Rank strength, not a probability."));
    article.append(el("p", { class: "note" }, "Entry " + (row.entry || data.latest && data.latest.entry_date || "—") + " · Exit " + (row.exit || data.latest && data.latest.exit_date || "—")));
    article.append(el("div", { class: "mini" }, "No price series in the recommendation record."));
    article.append(el("p", { class: "why" }, row.rationale || "No rationale recorded."));
    return article;
  }

  function recommendationsBlock() {
    const wrap = el("section", { class: "span" });
    const head = el("div", { class: "row-head" });
    head.append(el("h2", {}, "This week"));
    const picks = (data.latest && data.latest.recommended) || [];
    if (picks.length) {
      const toggle = el("button", { class: "text-btn", type: "button", "aria-pressed": String(tableMode) }, tableMode ? "Cards" : "Table");
      toggle.addEventListener("click", () => { tableMode = !tableMode; route(); });
      head.append(toggle);
    }
    wrap.append(head);
    if (!picks.length) {
      wrap.append(el("p", { class: "note" }, "No basket is on file. Cards appear after a close is scored. Nothing on this page is a sample portfolio."));
      return wrap;
    }
    if (!tableMode) {
      const grid = el("div", { class: "cards" });
      picks.forEach((row, index) => grid.append(card(row, index)));
      wrap.append(grid);
    } else {
      const table = el("table");
      const headRow = el("tr");
      ["Rank", "Ticker", "Sector", "Score", "Agreement", "Risk"].forEach((name) => headRow.append(el("th", {}, name)));
      const thead = el("thead");
      thead.append(headRow);
      table.append(thead);
      const body = el("tbody");
      picks.forEach((row, index) => {
        const tr = el("tr");
        const band = riskFor(row.volatility_20d);
        [String(index + 1), row.ticker, row.sector || "—", score(row) == null ? "—" : String(score(row)),
          String(row.top_five_agreement || 0) + "/3", band ? band.label : "—"].forEach((text) => tr.append(el("td", {}, text)));
        body.append(tr);
      });
      table.append(body);
      const scroller = el("div", { class: "table-wrap panel" });
      scroller.append(table);
      wrap.append(scroller);
    }
    wrap.append(el("p", { class: "note" }, "A card is a recommendation. The simulated account buys only if it records a fill at the next open."));
    return wrap;
  }

  function overview() {
    const grid = el("div", { class: "overview" });
    grid.append(portfolioBlock(), launchBlock(), briefingBlock(), chartBlock(), recommendationsBlock());
    return grid;
  }

  function recommendationsPage() {
    const page = el("div");
    page.append(el("p", { class: "kicker" }, "Recommendations"));
    page.append(el("h1", {}, "Recorded baskets"));
    page.append(el("p", { class: "note" }, "History lists recommendations. A purchase exists only when the simulated account shows a fill."));
    const history = data.history || [];
    if (!history.length) {
      page.append(el("p", {}, "The history is empty. " + ((data.status || {}).reason || "")));
      return page;
    }
    history.forEach((row) => {
      const panel = el("article", { class: "panel" });
      panel.append(el("h2", {}, row.signal_date || "Undated"));
      panel.append(el("p", { class: "note" }, "Entry " + (row.entry_date || "—") + " · Exit " + (row.exit_date || "—") + " · " + (row.deployment || "status not recorded")));
      (row.recommended || []).forEach((pick) => panel.append(el("p", { class: "ticker" }, pick.ticker)));
      page.append(panel);
    });
    return page;
  }

  function portfolioPage() {
    const page = el("div");
    page.append(el("p", { class: "kicker" }, "Six simulated accounts"));
    page.append(el("h1", {}, "Portfolio"));
    page.append(el("p", { class: "note" }, "Each account starts at 100,000 CAD. No brokerage is connected."));
    const table = el("table");
    const hr = el("tr");
    ["Account", "Equity", "Cash", "Drawdown", "Positions"].forEach((name) => hr.append(el("th", {}, name)));
    table.append(hr);
    Object.entries((data.portfolio || {}).accounts || {}).forEach(([name, book]) => {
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
    document.getElementById("collapse").setAttribute("aria-expanded", String(!collapsed));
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
})();
