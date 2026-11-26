// Trajectory viewer. Python computes every number in the bundle; this script only lays
// it out. The state is {day, decisionsOnly, timer}; each state change calls render(), which rebuilds
// the strip and the day panels from the bundle. No framework, no HTML parsing (text nodes only), no animation state.
(() => {
  "use strict";

  const B = JSON.parse(document.getElementById("bundle").textContent);
  const days = B.days || [];
  const state = { day: 0, decisionsOnly: false, timer: null };
  const PLAY_MS = 1500;
  const MAX_FIGURES = 12;
  const RESULT_LINES = 6;
  const POOR_CONDITION = 0.6; // display threshold for the "poor condition" window shade
  const HIDDEN_WHEN_DECISIONS_ONLY = new Set(["lookup", "runner", "skipped"]);
  const SVG_NS = "http://www.w3.org/2000/svg";

  // ------------------------------------------------------------------ DOM helpers

  function build(node, attrs, kids) {
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : String(v));
    }
    for (const kid of kids.flat()) {
      if (kid !== null && kid !== undefined && kid !== false && kid !== "") node.append(kid);
    }
    return node;
  }
  const el = (tag, attrs, ...kids) => build(document.createElement(tag), attrs, kids);
  const svg = (tag, attrs, ...kids) => build(document.createElementNS(SVG_NS, tag), attrs, kids);

  // ------------------------------------------------------------------ formatting only

  // Indian digit grouping (₹1,23,456), done by hand so it does not depend on the browser's locale data.
  function groupIndian(n) {
    const s = String(n);
    if (s.length <= 3) return s;
    let head = s.slice(0, -3);
    const parts = [s.slice(-3)];
    while (head.length > 2) {
      parts.unshift(head.slice(-2));
      head = head.slice(0, -2);
    }
    parts.unshift(head);
    return parts.join(",");
  }
  function money(v) {
    const r = Math.round(v);
    return (r < 0 ? "−₹" : "₹") + groupIndian(Math.abs(r));
  }
  function signed(v, digits) {
    const s = Math.abs(v).toFixed(digits);
    if (Number(s) === 0) return "±" + s;
    return (v > 0 ? "+" : "−") + s;
  }
  const label = (key) => key.replace(/_/g, " ");

  // ------------------------------------------------------------------ header

  function renderHeader() {
    const r = B.run;
    const facts = [
      ["model", r.model],
      ["source", r.source],
      ["backend", r.backend],
      ["tool cap", r.tool_cap],
      ["version", r.version],
    ].filter(([, v]) => v !== null && v !== undefined);
    const header = document.getElementById("header");
    header.replaceChildren(
      el(
        "div",
        { class: "head-main" },
        el("h1", {}, `${r.scenario} · seed ${r.seed}`),
        el(
          "p",
          { class: "badges" },
          el("span", { class: "badge" }, r.mode === "replay" ? "replay, verified" : "log-only"),
          r.aborted && el("span", { class: "badge bad" }, "aborted"),
          !r.complete && !r.aborted && el("span", { class: "badge warn" }, "unfinished"),
        ),
        el(
          "p",
          { class: "facts" },
          facts.map(([k, v]) => el("span", {}, el("span", { class: "k" }, k + " "), String(v))),
        ),
      ),
      renderScore(),
    );
    if (r.aborted) {
      header.append(
        el("p", { class: "banner bad" }, "Run aborted" + (r.abort_reason ? ": " + r.abort_reason : ".")),
      );
    }
    if (r.warning) header.append(el("p", { class: "banner", role: "note" }, r.warning));
  }

  function renderScore() {
    const s = B.score;
    const box = el("section", { class: "score", "aria-label": "Final score" });
    if (!s) {
      const why = B.run.aborted ? "the run was aborted" : "the episode did not finish";
      box.append(el("p", { class: "muted" }, `No final score: ${why}.`));
      return box;
    }
    box.append(
      el("p", {}, el("span", { class: "big" }, money(s.raw)), el("span", { class: "muted" }, "raw score")),
      el(
        "p",
        { class: "muted" },
        `profit ${money(s.profit)} + terminal reputation value ${money(s.terminal_value)}`,
      ),
    );
    if (typeof s.normalised === "number") {
      const clipped = s.normalised_clipped !== s.normalised && typeof s.normalised_clipped === "number";
      box.append(
        el(
          "p",
          {},
          `Normalised ${s.normalised.toFixed(3)}`,
          clipped && el("span", { class: "muted" }, ` (clipped ${s.normalised_clipped.toFixed(3)})`),
        ),
      );
    }
    if (s.score_error) box.append(el("p", { class: "banner bad" }, s.score_error));
    if (s.baselines) box.append(renderScale(s));
    return box;
  }

  // One row per policy on a shared axis: names never collide, values stay readable.
  function renderScale(s) {
    const rows = [
      ["Do nothing", s.baselines.do_nothing, false],
      ["Heuristic", s.baselines.heuristic, false],
      ["Oracle", s.baselines.oracle, false],
      ["This run", s.raw, true],
    ].filter(([, v]) => typeof v === "number");
    const values = rows.map((r) => r[1]);
    const lo = Math.min(...values);
    const span = Math.max(...values) - lo || 1;
    return el(
      "div",
      { class: "scale", "aria-label": "Raw score against the baselines" },
      rows.map(([name, v, me]) =>
        el(
          "div",
          { class: me ? "scale-row me" : "scale-row" },
          el("span", {}, name),
          el(
            "span",
            { class: "scale-track" },
            el("span", { class: "scale-dot", style: `left:${((100 * (v - lo)) / span).toFixed(2)}%` }),
          ),
          el("span", { class: "scale-val" }, money(v)),
        ),
      ),
    );
  }

  // ------------------------------------------------------------------ season strip

  // Two small charts on one shared day axis (profit bars above, rating line below): two measures,
  // two y-scales, never one dual-axis chart.
  function renderStrip() {
    const host = document.getElementById("season");
    if (!days.length) {
      host.replaceChildren(el("p", { class: "muted" }, "This trajectory has no recorded days."));
      return;
    }
    const W = Math.max(host.clientWidth - 24, 260);
    const G = 58; // left gutter for the scale labels
    const PH = 84; // profit chart height
    const RT = PH + 16; // rating chart top
    const RH = 40;
    const H = RT + RH + 20;
    const n = days.length;
    const cw = (W - G) / n;
    const x = (i) => G + i * cw;
    const profit = days.map((d) => (d.day_end ? d.day_end.profit : null));
    const rating = days.map((d) => (d.day_end ? d.day_end.rating : null));
    const pv = profit.filter((v) => v !== null);
    const rv = rating.filter((v) => v !== null);

    const pMax = Math.max(0, ...pv);
    const pMin = Math.min(0, ...pv);
    const py = (v) => 6 + ((PH - 12) * (pMax - v)) / (pMax - pMin || 1);
    let rMin = rv.length ? Math.min(...rv) : 0;
    let rMax = rv.length ? Math.max(...rv) : 1;
    if (rMax - rMin < 0.1) [rMin, rMax] = [(rMin + rMax) / 2 - 0.05, (rMin + rMax) / 2 + 0.05];
    const ry = (v) => RT + 4 + ((RH - 8) * (rMax - v)) / (rMax - rMin);

    const chart = svg("svg", {
      class: "strip",
      width: W,
      height: H,
      viewBox: `0 0 ${W} ${H}`,
      role: "img",
      "aria-label": `Daily profit and rating over ${n} days; click a day to select it`,
    });
    const sel = state.day;
    chart.append(svg("rect", { class: "sel", x: x(sel), y: 0, width: cw, height: H - 16 }));

    // Profit: signed bars from the zero line, 4px rounded at the data end, >=2px gaps.
    const bw = Math.min(24, Math.max(1, cw - 2));
    profit.forEach((v, i) => {
      if (v === null) return;
      chart.append(svg("path", { class: v < 0 ? "bar neg" : "bar pos", d: barPath(x(i) + (cw - bw) / 2, bw, py(0), py(v)) }));
    });
    chart.append(svg("line", { class: "axis", x1: G, x2: W, y1: py(0), y2: py(0) }));
    gutterLabels(chart, G, [[py(pMax), money(pMax)], [py(pMin), money(pMin)], [py(0), "₹0"]]);

    // Rating: one line through the closed days, a marker on the selected day.
    let d = "";
    rating.forEach((v, i) => {
      if (v === null) return;
      d += `${d && rating[i - 1] !== null ? "L" : "M"}${(x(i) + cw / 2).toFixed(1)} ${ry(v).toFixed(1)}`;
    });
    chart.append(svg("line", { class: "axis", x1: G, x2: W, y1: RT + RH, y2: RT + RH }));
    if (d) chart.append(svg("path", { class: "rating", d }));
    if (rating[sel] !== null) chart.append(svg("circle", { class: "marker", cx: x(sel) + cw / 2, cy: ry(rating[sel]), r: 4 }));
    if (rv.length) gutterLabels(chart, G, [[ry(rMax), rMax.toFixed(2)], [ry(rMin), rMin.toFixed(2)]]);

    // Day numbers, thinned so they never touch.
    const every = Math.ceil(26 / cw);
    days.forEach((day, i) => {
      if (i % every === 0) chart.append(svg("text", { x: x(i) + cw / 2, y: H - 4, "text-anchor": "middle" }, String(day.day)));
    });

    // Hit targets: one full-height cell per day, with a native tooltip.
    days.forEach((day, i) => {
      const tip = day.day_end
        ? `Day ${day.day}: profit ${money(day.day_end.profit)}, rating ${day.day_end.rating.toFixed(2)}`
        : `Day ${day.day}: not closed in the recording`;
      chart.append(svg("rect", { class: "hit", x: x(i), y: 0, width: cw, height: H, onclick: () => go(i) }, svg("title", {}, tip)));
    });

    host.replaceChildren(
      el(
        "div",
        { class: "season-head" },
        el("span", {}, el("b", {}, "Daily profit"), " (bars; below the line is a loss)"),
        el("span", {}, el("b", {}, "Rating"), " after each night (line)"),
        el("span", {}, "Click a day, or use ← →"),
      ),
      chart,
    );
  }

  // A bar from yBase to yEnd, square at the baseline and rounded (r <= 4) at the data end.
  function barPath(x0, w, yBase, yEnd) {
    const h = Math.abs(yEnd - yBase);
    const r = Math.min(4, w / 2, h);
    const s = yEnd < yBase ? 1 : -1;
    const f = (v) => v.toFixed(1);
    return `M${f(x0)} ${f(yBase)}V${f(yEnd + s * r)}Q${f(x0)} ${f(yEnd)} ${f(x0 + r)} ${f(yEnd)}` +
      `H${f(x0 + w - r)}Q${f(x0 + w)} ${f(yEnd)} ${f(x0 + w)} ${f(yEnd + s * r)}V${f(yBase)}Z`;
  }

  // Right-aligned labels in the gutter, skipping any that would overlap one already placed.
  function gutterLabels(chart, G, items) {
    const placed = [];
    for (const [y, text] of items) {
      if (placed.some((p) => Math.abs(p - y) < 12)) continue;
      placed.push(y);
      chart.append(svg("text", { x: G - 8, y: y + 4, "text-anchor": "end" }, text));
    }
  }

  // ------------------------------------------------------------------ controls

  const controls = {};

  function buildControls() {
    controls.prev = el("button", { type: "button", onclick: () => go(state.day - 1) }, "← Prev");
    controls.label = el("span", { class: "daylabel", "aria-live": "polite" });
    controls.next = el("button", { type: "button", onclick: () => go(state.day + 1) }, "Next →");
    controls.play = el("button", { type: "button", id: "play", onclick: togglePlay }, "Play");
    controls.filter = el("input", {
      type: "checkbox",
      onchange: (e) => {
        state.decisionsOnly = e.target.checked;
        render();
      },
    });
    document.getElementById("controls").replaceChildren(
      controls.prev,
      controls.label,
      controls.next,
      controls.play,
      el("label", { class: "toggle" }, controls.filter, "Decisions only"),
    );
  }

  // Updated in place, so a focused button keeps its focus.
  function renderControls() {
    const d = days[state.day];
    controls.prev.disabled = !d || state.day === 0;
    controls.next.disabled = !d || state.day === days.length - 1;
    controls.play.disabled = days.length < 2;
    controls.play.textContent = state.timer ? "Pause" : "Play";
    controls.play.setAttribute("aria-pressed", state.timer ? "true" : "false");
    controls.filter.checked = state.decisionsOnly;
    controls.label.replaceChildren(
      d ? `Day ${d.day}` : "No days",
      d && d.weekday ? el("span", { class: "muted" }, ` · ${d.weekday}`) : "",
    );
  }

  function go(i) {
    const next = Math.max(0, Math.min(days.length - 1, i));
    if (next === state.day) return;
    state.day = next;
    render();
  }

  function togglePlay() {
    if (state.timer) return stopPlay();
    if (state.day >= days.length - 1) state.day = 0;
    state.timer = setInterval(() => {
      go(state.day + 1);
      if (state.day >= days.length - 1) stopPlay();
    }, PLAY_MS);
    render();
  }

  // Only the controls show the timer, so stopping redraws just them: rebuilding the panels under
  // a pointer that is mid-click would swallow the click.
  function stopPlay() {
    if (!state.timer) return;
    clearInterval(state.timer);
    state.timer = null;
    renderControls();
  }

  // ------------------------------------------------------------------ day panels

  function panel(title, sub) {
    return el("section", { class: "panel" }, el("h2", {}, title, sub && el("span", { class: "sub" }, sub)));
  }

  function renderDay() {
    const host = document.getElementById("day");
    const d = days[state.day];
    host.replaceChildren(...(d ? [renderHotel(d), renderContext(d), renderSteps(d)] : []));
  }

  function renderHotel(d) {
    const p = panel("The hotel", "simulation record, not the agent's view");
    if (!B.hotel) {
      p.append(el("p", { class: "muted" }, "Log-only view: there is no room or guest data."));
      if (d.day_end) p.append(numbers([["Profit", money(d.day_end.profit)], ["Rating", d.day_end.rating.toFixed(2)]]));
      return p;
    }
    if (!d.night) {
      p.append(el("p", { class: "muted" }, "This day did not close in the recording, so there is no night to show."));
      return p;
    }
    p.append(renderBuilding(d.night), renderStreet(d.night), renderNight(d.night, d.day_end));
    return p;
  }

  function renderBuilding(night) {
    const types = [...B.hotel.room_types].sort((a, b) => b.base_price - a.base_price);
    const byType = {};
    B.hotel.rooms.forEach((room, i) => (byType[room.type] ||= []).push(night.rooms[i]));
    const floors = types.map((t) =>
      el(
        "div",
        { class: "floor" },
        el("div", { class: "floor-label" }, el("span", {}, t.name), el("span", {}, `${night.occupied[t.name] ?? 0} of ${t.count} occupied`)),
        el("div", { class: "windows" }, (byType[t.name] || []).map(roomWindow)),
      ),
    );
    const swatch = (cls) => el("span", { class: `win ${cls}`, "aria-hidden": "true" });
    return el(
      "div",
      {},
      el("div", { class: "building" }, el("div", { class: "roof" }), floors, el("div", { class: "ground" }, el("div", { class: "door" }))),
      el(
        "div",
        { class: "legend" },
        el("span", {}, swatch("lit"), "occupied"),
        el("span", {}, swatch(""), "vacant"),
        el("span", {}, swatch("ooo"), "out of order"),
        el("span", {}, swatch("poor"), `condition below ${POOR_CONDITION}`),
      ),
      el(
        "p",
        { class: "legend-note" },
        "Lit windows show how many rooms of each type were occupied that night, not which room a guest had. Room status and condition are as of the next morning.",
      ),
    );
  }

  function roomWindow(room) {
    const ooo = room.status !== "in_service";
    const cls = ["win", room.lit && "lit", ooo && "ooo", room.condition < POOR_CONDITION && "poor"].filter(Boolean).join(" ");
    const text = `${room.id}: ${ooo ? "out of order" : "in service"}, condition ${room.condition.toFixed(2)}`;
    return el("span", { class: cls, title: text, role: "img", "aria-label": text });
  }

  function renderStreet(night) {
    const group = (name, count, cls) =>
      el(
        "div",
        { class: `guests ${cls}` },
        el("span", { class: "guests-label" }, `${name} ${count}`),
        el(
          "span",
          { class: "figures", "aria-hidden": "true" },
          Array.from({ length: Math.min(count, MAX_FIGURES) }, (_, i) => guestFigure(i)),
          count > MAX_FIGURES && el("span", { class: "more" }, `+${count - MAX_FIGURES}`),
        ),
      );
    return el(
      "div",
      { class: "street" },
      group("Arrived", night.arrivals, "in"),
      group("Departed", night.departures, "out"),
      group("Walked", night.walked, "walked"),
    );
  }

  function guestFigure(i) {
    return svg(
      "svg",
      { class: "guest", width: 10, height: 20, viewBox: "0 0 10 20", style: `animation-delay:${i * 30}ms` },
      svg("circle", { cx: 5, cy: 4, r: 3 }),
      svg("path", { d: "M1.5 19V11.5Q1.5 8 5 8Q8.5 8 8.5 11.5V19Z" }),
    );
  }

  function numbers(pairs) {
    return el(
      "dl",
      { class: "numbers" },
      pairs.map(([k, v, cls]) => el("div", {}, el("dt", {}, k), el("dd", cls ? { class: cls } : {}, v))),
    );
  }

  function renderNight(n, dayEnd) {
    const sv = n.survey;
    const staff = Object.entries(n.staffing);
    return el(
      "div",
      {},
      numbers([
        ["Occupancy", `${n.occupancy_pct.toFixed(1)}% (${n.occupied_total} rooms)`],
        ["ADR / RevPAR", `${money(n.adr)} / ${money(n.revpar)}`],
        ["BAR / Comp rate", `${money(n.bar)} / ${money(n.comp_rate)} (comp occupancy ${n.comp_occupancy_pct.toFixed(1)}%)`],
        ["Profit", money(n.profit), n.profit < 0 && "neg-text"],
        ["Revenue / costs", `${money(n.revenue)} / ${money(n.costs)}`],
        ["Public rating", dayEnd ? dayEnd.rating.toFixed(2) : "not recorded"],
        ["Survey", sv ? `n=${sv.n}: clean ${sv.clean.toFixed(2)}, condition ${sv.condition.toFixed(2)}, service ${sv.service.toFixed(2)}, value ${sv.value.toFixed(2)}` : "no responses"],
        ["Walked", String(n.walked), n.walked > 0 && "neg-text"],
        ["Upgraded / no-shows", `${n.upgraded} / ${n.no_shows}`],
        ["Bookings / cancellations", `${n.bookings} / ${n.cancellations}`],
        ["Out of order / PM overdue", `${n.out_of_order} / ${n.pm_overdue} (breakdowns ${n.breakdowns})`, n.out_of_order > 0 && "neg-text"],
      ]),
      el(
        "details",
        { open: "" },
        el("summary", {}, "Staffing"),
        el(
          "table",
          { class: "ledger" },
          el("thead", {}, el("tr", {}, ["Department", "Approved / filled", "Work h", "Capacity h", "Premium h"].map((h) => el("th", {}, h)))),
          el(
            "tbody",
            {},
            staff.map(([k, v]) =>
              el("tr", {}, el("td", {}, label(k)), el("td", {}, `${v.approved} / ${v.filled}`), el("td", {}, v.work.toFixed(1)), el("td", {}, v.capacity.toFixed(1)), el("td", v.premium_hours > 0 ? { class: "neg-text" } : {}, v.premium_hours.toFixed(1))),
            ),
          ),
        ),
      ),
      el(
        "details",
        {},
        el("summary", {}, "Ledger"),
        el("table", { class: "ledger" }, el("tbody", {}, Object.entries(n.ledger).map(([k, v]) => el("tr", {}, el("td", {}, label(k)), el("td", {}, money(v)))))),
      ),
    );
  }

  function renderContext(d) {
    const logOnly = B.run.mode === "log_only";
    const sub = logOnly ? "the recorded briefing only, not the full message" : "the morning context, as delivered";
    const p = panel("What the agent saw", sub);
    const c = d.context;
    if (!c) {
      p.append(el("p", { class: "muted" }, "No context was recorded for this day."));
      return p;
    }
    p.append(el("p", { class: "ctx-label" }, c.label));
    if (c.truncated) p.append(el("div", { class: "flags" }, el("span", { class: "badge warn" }, "briefing cut at 2000 characters")));
    if (c.system) p.append(el("details", {}, el("summary", {}, "System message"), el("pre", {}, c.system)));
    if (c.user) p.append(el("pre", { class: "ctx" }, c.user));
    if (state.day === days.length - 1 && B.notes_final && B.notes_final.length) {
      p.append(el("details", {}, el("summary", {}, `Notes held at the end (${B.notes_final.length})`), el("pre", {}, B.notes_final.join("\n"))));
    }
    return p;
  }

  function renderSteps(d) {
    const shown = d.steps.filter((s) => !state.decisionsOnly || !HIDDEN_WHEN_DECISIONS_ONLY.has(s.kind));
    const count = shown.length === d.steps.length ? `${d.steps.length} steps` : `${shown.length} of ${d.steps.length} steps`;
    const p = panel("What the agent did", count);
    p.append(shown.length ? el("ol", { class: "steps" }, shown.map(stepCard)) : el("p", { class: "muted" }, "No steps match the filter."));
    return p;
  }

  function argsText(args) {
    if (args === null || args === undefined) return "";
    if (typeof args !== "object") return String(args);
    return Object.entries(args).map(([k, v]) => `${k}: ${JSON.stringify(v)}`).join(", ");
  }

  function stepCard(s) {
    const text = s.text || "";
    const lines = text.split("\n").length;
    const long = lines > RESULT_LINES || text.length > RESULT_LINES * 70;
    const result = el("pre", { class: long ? "result clamped" : "result" }, text);
    const flag = (cls, t) => el("span", { class: `badge ${cls}` }, t);
    const flags = [
      s.invalid && flag("bad", "invalid"),
      s.auto_end && flag("warn", "tool-call cap reached: day ended"),
      s.truncated && flag("warn", "result cut at 2000 characters"),
      s.text_parsed && flag("", "parsed from text"),
    ].filter(Boolean);
    const args = argsText(s.args);
    return el(
      "li",
      { class: `card kind-${s.kind}${s.invalid ? " invalid" : ""}` },
      el(
        "div",
        { class: "card-head" },
        el("span", { class: `kind kind-${s.kind}` }, s.kind),
        el("code", { class: "tool" }, s.tool ?? (s.kind === "runner" ? "runner event" : "(no tool named)")),
        el("span", { class: "idx muted" }, `#${s.i}`),
      ),
      args && el("code", { class: "args" }, args),
      flags.length > 0 && el("div", { class: "flags" }, flags),
      s.content && el("div", { class: "said" }, el("span", { class: "muted" }, "Said: "), s.content),
      text && s.text_source === "viewer" && el("p", { class: "viewer-label" }, s.text_label || "viewer summary"),
      text && result,
      long &&
        el(
          "button",
          {
            type: "button",
            class: "linkish",
            onclick: (e) => {
              const clamped = result.classList.toggle("clamped");
              e.currentTarget.textContent = clamped ? "Show all" : "Show less";
            },
          },
          "Show all",
        ),
      s.reasoning && el("details", {}, el("summary", {}, "Reasoning"), el("pre", { class: "reasoning" }, s.reasoning)),
    );
  }

  // ------------------------------------------------------------------ wiring

  function render() {
    renderControls();
    renderStrip();
    renderDay();
    try {
      if (days.length) history.replaceState(null, "", `#day=${days[state.day].day}`);
    } catch {
      // some sandboxed or file:// contexts refuse history changes; the link is only a convenience
    }
  }

  // Any click or keypress stops playback, except the Play button's own activation (a click, or
  // Enter/Space while it has focus), which toggles it.
  const onPlay = (e) => e.target instanceof Element && e.target.closest("#play");
  const activatesPlay = (e) => onPlay(e) && (e.key === "Enter" || e.key === " ");
  document.addEventListener("pointerdown", (e) => onPlay(e) || stopPlay(), true);
  document.addEventListener("keydown", (e) => {
    if (!activatesPlay(e)) stopPlay();
    if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
    if (e.key === "ArrowLeft") go(state.day - 1);
    else if (e.key === "ArrowRight") go(state.day + 1);
    else return;
    e.preventDefault();
  });
  let resizeQueued = false;
  window.addEventListener("resize", () => {
    if (resizeQueued) return;
    resizeQueued = true;
    requestAnimationFrame(() => {
      resizeQueued = false;
      renderStrip();
    });
  });

  // A link to "#day=N" opens on day N.
  const linked = /^#day=(\d+)$/.exec(location.hash);
  if (linked) state.day = Math.max(0, days.findIndex((d) => d.day === Number(linked[1])));
  renderHeader();
  buildControls();
  render();
})();
