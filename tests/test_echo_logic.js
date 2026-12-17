const test = require("node:test");
const assert = require("node:assert/strict");
const logic = require("../stocktracker/web/echo_logic.js");

const schedule = {
  timezone: "America/Toronto",
  close: "16:00",
  early_closes: { "2026-12-24": "13:00" },
  holidays: ["2026-12-25", "2026-12-28", "2026-07-01"],
};

test("a late benchmark stays on its own dates and a missing session is a gap", () => {
  const aligned = logic.alignSeries({
    consensus: [
      { date: "2026-03-09", equity: 100000 },
      { date: "2026-03-10", equity: 100200 },
      { date: "2026-03-11", equity: 100100 },
    ],
    XIU: [
      { date: "2026-03-09", equity: 100000 },
      { date: "2026-03-11", equity: 100400 },
    ],
  });
  assert.deepEqual(aligned.dates, ["2026-03-09", "2026-03-10", "2026-03-11"]);
  assert.deepEqual(aligned.series.XIU, [100000, null, 100400]);
  assert.deepEqual(aligned.series.consensus[1], 100200);
});

test("percentage uses starting capital, so a late series is not rebased to zero", () => {
  const aligned = logic.alignSeries({
    consensus: [{ date: "2026-03-09", equity: 100000 }, { date: "2026-03-16", equity: 101000 }],
    XIU: [{ date: "2026-03-16", equity: 102000 }],
  });
  const xiu = logic.toPercent(aligned.series.XIU, 100000);
  const echo = logic.toPercent(aligned.series.consensus, 100000);
  assert.equal(xiu[0], null);
  assert.ok(Math.abs(xiu[1] - 2) < 1e-9);
  assert.ok(Math.abs(echo[0]) < 1e-9);
  assert.ok(Math.abs(echo[1] - 1) < 1e-9);
});

test("a stale Friday after the close is a previous basket, not this week", () => {
  const now = logic.sessionCloseMs("2026-12-18", schedule) + 60 * 60 * 1000;
  const view = logic.classifyBasket(
    { signal_date: "2026-12-11", recommended: [{ ticker: "RY.TO" }] },
    { status: "stale", signal: "2026-12-18", reason: "prices do not include the 2026-12-18 close" },
    now,
    schedule,
  );
  assert.equal(view.role, "previous");
  assert.equal(view.active, "2026-12-18");
  assert.match(view.notice, /2026-12-18/);
});

test("Christmas Eve uses the 13:00 Toronto close", () => {
  const close = logic.sessionCloseMs("2026-12-24", schedule);
  const before = close - 60 * 1000;
  const after = close + 60 * 1000;
  assert.equal(logic.sessionClock("2026-12-24", schedule), "13:00");
  assert.equal(logic.classifyBasket(null, { status: "waiting", signal: "2026-12-24" }, before, schedule).closePassed, false);
  assert.equal(logic.classifyBasket(null, { status: "stale", signal: "2026-12-24", reason: "missing" }, after, schedule).closePassed, true);
});

test("a July Friday close follows daylight time, not a fixed winter offset", () => {
  const close = logic.sessionCloseMs("2026-07-17", schedule);
  const parts = logic.torontoParts(close);
  assert.equal(parts.date, "2026-07-17");
  assert.equal(parts.hour, "16");
  const halfPast = close + 30 * 60 * 1000;
  const halfBefore = close - 30 * 60 * 1000;
  assert.equal(logic.torontoParts(halfBefore).hour, "15");
  assert.equal(logic.classifyBasket(null, { status: "waiting", signal: "2026-07-17" }, halfBefore, schedule).closePassed, false);
  assert.equal(logic.classifyBasket(null, { status: "waiting", signal: "2026-07-17" }, halfPast, schedule).closePassed, true);
  assert.equal(logic.weekSignal("2026-07-17", schedule), "2026-07-17");
});

test("markers come from fills, not from every equity point", () => {
  assert.deepEqual(logic.eventDates([
    { kind: "mark", date: "2026-03-10" },
    { kind: "filled", entry: "2026-03-09" },
  ]), ["2026-03-09"]);
});

test("fill dots stay on ECHO Consensus and disappear when only XIU is shown", () => {
  const dates = ["2026-03-09", "2026-03-10"];
  const events = ["2026-03-09"];
  assert.deepEqual(logic.markerRadii(dates, events, "consensus", true), [4, 0]);
  assert.deepEqual(logic.markerRadii(dates, events, "XIU", true), [0, 0]);
  assert.deepEqual(logic.markerRadii(dates, events, "consensus", false), [0, 0]);
});

test("crossing an early close without a new card marks the recommendation pending", () => {
  const close = logic.sessionCloseMs("2026-12-24", schedule);
  const saved = { signal_date: "2026-12-18", recommended: [{ ticker: "RY.TO" }] };
  const status = { status: "waiting", signal: "2026-12-24" };
  const before = logic.classifyBasket(saved, status, close - 60 * 1000, schedule);
  const after = logic.classifyBasket(saved, status, close + 60 * 1000, schedule);
  assert.equal(before.pending, false);
  assert.equal(after.pending, true);
  assert.equal(after.role, "previous");
  assert.match(after.notice, /pending/);
});

test("the status clock is started once", () => {
  let intervals = 0;
  let listeners = 0;
  const fake = {
    setInterval: () => { intervals += 1; return 7; },
    addEventListener: () => { listeners += 1; },
    visibility: () => "visible",
  };
  const first = logic.startStatusClock(null, () => {}, fake);
  const second = logic.startStatusClock(first, () => {}, fake);
  assert.equal(second, first);
  assert.equal(intervals, 1);
  assert.equal(listeners, 1);
});
