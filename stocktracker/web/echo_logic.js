/* Shared date, freshness and chart rules. No DOM. */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  root.EchoLogic = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  function pad(n) { return String(n).padStart(2, "0"); }

  function parseISODate(iso) {
    const [y, m, d] = iso.split("-").map(Number);
    return { y, m, d };
  }

  function isoDate(y, m, d) {
    return y + "-" + pad(m) + "-" + pad(d);
  }

  function addDays(iso, days) {
    const { y, m, d } = parseISODate(iso);
    const dt = new Date(Date.UTC(y, m - 1, d + days));
    return isoDate(dt.getUTCFullYear(), dt.getUTCMonth() + 1, dt.getUTCDate());
  }

  function weekday(iso) {
    const { y, m, d } = parseISODate(iso);
    return new Date(Date.UTC(y, m - 1, d)).getUTCDay();
  }

  function isTradingDay(iso, schedule) {
    const dow = weekday(iso);
    if (dow === 0 || dow === 6) return false;
    return !(schedule.holidays || []).includes(iso);
  }

  function weekSignal(iso, schedule) {
    const dow = weekday(iso);
    let friday = dow >= 5 ? addDays(iso, dow === 6 ? -1 : -2) : addDays(iso, (5 - dow) % 7 - 0);
    /* Sunday is 0. Saturday is 6. Friday is 5.
       Mon=1 -> +4, Tue=2 -> +3, Wed=3 -> +2, Thu=4 -> +1, Fri=5 -> 0.
       Sat=6 belongs to the week that ended: Friday is -1.
       Sun=0 belongs to the week that ended: Friday is -2. */
    if (dow === 6) friday = addDays(iso, -1);
    else if (dow === 0) friday = addDays(iso, -2);
    else friday = addDays(iso, 5 - dow);
    while (!isTradingDay(friday, schedule)) friday = addDays(friday, -1);
    return friday;
  }

  function torontoParts(ms) {
    const fmt = new Intl.DateTimeFormat("en-US", {
      timeZone: "America/Toronto",
      hourCycle: "h23",
      year: "numeric", month: "2-digit", day: "2-digit",
      hour: "2-digit", minute: "2-digit", second: "2-digit",
    });
    const parts = Object.fromEntries(fmt.formatToParts(new Date(ms)).map((p) => [p.type, p.value]));
    const hour = parts.hour === "24" ? "00" : parts.hour;
    return { date: parts.year + "-" + parts.month + "-" + parts.day, hour, minute: parts.minute };
  }

  function sessionClock(iso, schedule) {
    const early = (schedule.early_closes || {})[iso];
    return early || schedule.close || "16:00";
  }

  function torontoInstant(iso, hhmm) {
    const [hour, minute] = hhmm.split(":").map(Number);
    const { y, m, d } = parseISODate(iso);
    const utcGuess = Date.UTC(y, m - 1, d, hour, minute, 0);
    const got = torontoParts(utcGuess);
    const asIf = Date.UTC(
      Number(got.date.slice(0, 4)), Number(got.date.slice(5, 7)) - 1, Number(got.date.slice(8, 10)),
      Number(got.hour), Number(got.minute), 0);
    return utcGuess - (asIf - utcGuess);
  }

  function sessionCloseMs(iso, schedule) {
    return torontoInstant(iso, sessionClock(iso, schedule));
  }

  function formatLong(iso) {
    const { y, m, d } = parseISODate(iso);
    const names = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    return names[weekday(iso)] + ", " + months[m - 1] + " " + d + ", " + y;
  }

  function classifyBasket(latest, status, nowMs, schedule) {
    const state = (status && status.status) || "";
    const saved = latest && latest.signal_date;
    const today = torontoParts(nowMs).date;
    const active = weekSignal(today, schedule);
    const closeMs = sessionCloseMs(active, schedule);
    const closePassed = nowMs >= closeMs;
    const publishedForActive = state === "published" && saved === active;
    if (!closePassed && (!saved || saved < active)) {
      return {
        role: saved ? "previous" : "none",
        signal: saved || null,
        headline: saved ? "Previous recommendation" : "This week",
        notice: null,
        active,
        closePassed,
        pending: false,
      };
    }
    if (publishedForActive) {
      return { role: "current", signal: saved, headline: "This week", notice: null, active, closePassed, pending: false };
    }
    const pending = closePassed && !publishedForActive;
    let notice = "The " + formatLong(active) + " close has passed. The new recommendation is pending.";
    if (status && status.reason && state !== "waiting") notice += " " + status.reason;
    return {
      role: saved ? "previous" : "none",
      signal: saved || null,
      headline: saved ? "Previous recommendation" : "This week",
      notice: pending ? notice : ((status && status.reason) || notice),
      active,
      closePassed,
      pending,
    };
  }

  function alignSeries(curves) {
    const dates = [];
    const seen = new Set();
    Object.values(curves).forEach((rows) => {
      (rows || []).forEach((row) => {
        if (!seen.has(row.date)) {
          seen.add(row.date);
          dates.push(row.date);
        }
      });
    });
    dates.sort();
    const series = {};
    Object.entries(curves).forEach(([id, rows]) => {
      const map = new Map((rows || []).map((row) => [row.date, Number(row.equity)]));
      series[id] = dates.map((date) => (map.has(date) ? map.get(date) : null));
    });
    return { dates, series };
  }

  function toPercent(values, capital) {
    const base = Number(capital);
    return values.map((value) => (value == null ? null : (value / base - 1) * 100));
  }

  function eventDates(transactions) {
    return (transactions || [])
      .filter((row) => row.kind === "filled" && row.entry)
      .map((row) => row.entry);
  }

  function markerRadii(dates, events, seriesId, enabled) {
    if (!enabled || seriesId !== "consensus") return (dates || []).map(() => 0);
    const marks = new Set(events || []);
    return dates.map((date) => (marks.has(date) ? 4 : 0));
  }

  function startStatusClock(state, onTick, timers) {
    if (state && state.started) return state;
    const clock = timers || {
      setInterval: (fn, ms) => setInterval(fn, ms),
      addEventListener: (type, fn) => document.addEventListener(type, fn),
      visibility: () => document.visibilityState,
    };
    const next = { started: true };
    const run = () => {
      if (clock.visibility && clock.visibility() === "hidden") return;
      onTick();
    };
    next.timer = clock.setInterval(run, 30000);
    clock.addEventListener("visibilitychange", () => {
      if (!clock.visibility || clock.visibility() === "visible") run();
    });
    return next;
  }

  return {
    isTradingDay, weekSignal, torontoParts, sessionClock, sessionCloseMs, formatLong,
    classifyBasket, alignSeries, toPercent, eventDates, markerRadii, startStatusClock,
  };
});
