// timeseries: stacked curve panels under the scatter; the picked row is highlighted in every panel.
// features.timeseries = {
//   series:   {series_id: {channel: {t: [...], v: [...]}}},       // one entry per measured object (a well, a cell, ...)
//   channels: {channel: {label: "OD630, background subtracted", scale: "log"}},
//   time_label: "Time since inoculation (h)",
//   panels: [{name: "Regrowth well", series_col: "well_regrowth",          // row column holding the series id
//             events: {"transfer": "t_transfer_h"},                         // row columns holding event times (same clock as t)
//             channels: ["OD", "A560"], x: "transfer", scale: "log", channel: "OD"}],  // offered channels and defaults
//   show: [0, 1, 2],   // panels shown at first (indices into panels), each a separate subplot
//   max_panels: 6,
// }
// Observables (core "Add observable" box): this module gives expressions their curves (OBS.curves). A curve result becomes a
//   channel offered in every panel. An expression over curves only is computed once per series; one that also reads row
//   columns (e.g. OD / OD_max) is computed per row, and its panel then draws one curve per row.
const TS = { cfg: null, choice: [], n: 0, fade: true };
const TSC = () => (S.features || {}).timeseries || {};  // the same object as TS.cfg, usable before init
TS.def = k => TSC().panels[k];
TS.channelsOf = def => { const all = Object.keys(TSC().channels || {}), base = def.channels && def.channels.length ? def.channels : all;
  return [...base, ...all.filter(k => TSC().channels[k].derived && !base.includes(k))]; };
TS.defaultChoice = k => { const d = TS.def(k), ch = TS.channelsOf(d);
  return { panel: k, channel: d.channel && ch.includes(d.channel) ? d.channel : ch[0], x: d.x || "absolute", scale: d.scale || ((TSC().channels || {})[d.channel || ch[0]] || {}).scale || "linear" }; };
TS.store = () => STORE + ":timeseries";
TS.save = () => { try { localStorage.setItem(TS.store(), JSON.stringify({ choice: TS.choice, n: TS.n, fade: TS.fade })); } catch (e) {} };

TS.init = cfg => {
  TS.cfg = cfg; const P = cfg.panels || [];
  if (!P.length) { document.getElementById("ts-card").hidden = true; return; }
  const max = Math.max(1, Math.min(cfg.max_panels || 6, 8));
  const show = (cfg.show && cfg.show.length ? cfg.show : P.map((_, k) => k)).filter(k => P[k]).slice(0, max);
  TS.choice = Array.from({ length: max }, (_, i) => TS.defaultChoice(show[i] ?? i % P.length));
  TS.n = show.length;
  try { const s = JSON.parse(localStorage.getItem(TS.store()) || "null");
    if (s && Array.isArray(s.choice)) { s.choice.forEach((c, i) => { if (i < max && P[c.panel]) TS.choice[i] = TS.channelsOf(P[c.panel]).includes(c.channel) ? { ...TS.defaultChoice(c.panel), ...c } : TS.defaultChoice(c.panel); }); TS.n = Math.max(1, Math.min(max, s.n | 0 || TS.n)); TS.fade = s.fade !== false; } } catch (e) {}
  const nsel = document.getElementById("ts-n");
  nsel.innerHTML = Array.from({ length: max }, (_, i) => `<option value="${i + 1}">${i + 1}</option>`).join("");
  nsel.onchange = () => { TS.n = +nsel.value; TS.save(); TS.controls(); TS.draw(); };
  const fade = document.getElementById("ts-fade"); fade.onchange = () => { TS.fade = fade.checked; TS.save(); TS.draw(); };
  document.getElementById("ts-clear").onclick = () => showPick(null);
  TS.controls(); TS.draw();
  document.getElementById("ts-plot").on("plotly_click", ev => { const p = ev.points && ev.points[0]; if (p && p.data && p.data.meta != null) showPick(ROWS[p.data.meta]); });
};

TS.controls = () => {
  document.getElementById("ts-n").value = String(TS.n); document.getElementById("ts-fade").checked = TS.fade;
  const box = document.getElementById("ts-controls"); box.replaceChildren();
  for (let i = 0; i < TS.n; i++) {
    const c = TS.choice[i], d = TS.def(c.panel), row = document.createElement("div"); row.className = "ts-row";
    const num = document.createElement("span"); num.className = "num"; num.textContent = i + 1;
    const mk = (opts, val, aria, on) => { const s = document.createElement("select"); s.setAttribute("aria-label", aria);
      opts.forEach(([v, t]) => { const o = document.createElement("option"); o.value = v; o.textContent = t; s.append(o); }); s.value = val; s.onchange = () => on(s.value); return s; };
    const ps = mk(TS.cfg.panels.map((p, k) => [String(k), p.name]), String(c.panel), `Panel ${i + 1} curves`, v => { TS.choice[i] = TS.defaultChoice(+v); TS.save(); TS.controls(); TS.draw(); });
    const chs = TS.channelsOf(d);
    const cs = mk(chs.map(k => [k, (TS.cfg.channels[k] || {}).label || k]), c.channel, `Panel ${i + 1} measurement`, v => { c.channel = v; c.scale = (TS.cfg.channels[v] || {}).scale || c.scale; TS.save(); TS.controls(); TS.draw(); });
    const xs = mk([["absolute", TS.cfg.time_label || "Time (h)"], ...Object.keys(d.events || {}).map(e => [e, `Hours since ${e}`])], c.x, `Panel ${i + 1} time axis`, v => { c.x = v; TS.save(); TS.draw(); });
    const seg = document.createElement("div"); seg.className = "seg"; seg.setAttribute("role", "group"); seg.setAttribute("aria-label", `Panel ${i + 1} y scale`);
    for (const [v, t] of [["linear", "Linear"], ["log", "Log"]]) { const b = document.createElement("button"); b.type = "button"; b.textContent = t; b.setAttribute("aria-pressed", String(c.scale === v));
      b.onclick = () => { c.scale = v; TS.save(); TS.controls(); TS.draw(); }; seg.append(b); }
    row.append(num, ps, cs, xs, seg); box.append(row);
  }
};

TS.draw = () => {
  if (!TS.cfg || !(TS.cfg.panels || []).length || !window.Plotly) return;
  const ink = css("--ink"), muted = css("--muted"), line = css("--line"), accent = css("--accent");
  const rows = ROWS.filter(r => passFilters(r) && !state.excluded.has(r._id));
  // Prefer the selected row when several rows really share the same trace.
  const selected = rows.includes(picked) ? picked : null;
  if (selected) rows.unshift(rows.splice(rows.indexOf(selected), 1)[0]);
  const n = TS.n, gap = .06, h = (1 - gap * (n - 1)) / n;
  const traces = [], shapes = [], annotations = [];
  const layout = { height: 70 + 230 * n, margin: { l: 64, r: 12, t: 26, b: 46 }, showlegend: false, hovermode: "closest",
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { family: css("--sans"), color: ink, size: 12 }, shapes, annotations };
  for (let i = 0; i < n; i++) {
    const c = TS.choice[i], d = TS.def(c.panel), ax = i ? String(i + 1) : "", top = 1 - i * (h + gap);
    const xLabel = c.x === "absolute" ? (TS.cfg.time_label || "Time (h)") : `Hours since ${c.x}`;
    layout["xaxis" + ax] = { domain: [0, 1], anchor: "y" + ax, title: { text: xLabel, font: { size: 11.5 }, standoff: 4 }, gridcolor: line, linecolor: muted, showline: true, zeroline: false, ticks: "outside", tickcolor: muted };
    layout["yaxis" + ax] = { domain: [top - h, top], anchor: "x" + ax, type: c.scale === "log" ? "log" : "linear", title: { text: (TS.cfg.channels[c.channel] || {}).label || c.channel, font: { size: 11.5 } },
      gridcolor: line, linecolor: muted, showline: true, zeroline: false, ticks: "outside", tickcolor: muted, exponentformat: "power" };
    annotations.push({ xref: "paper", yref: "paper", x: 0, y: top, yanchor: "bottom", xanchor: "left", showarrow: false, text: `<b>${i + 1}. ${d.name}</b>`, font: { size: 12, color: ink } });
    const seen = new Set(), mine = [], perRow = !!TS.cfg.channels?.[c.channel]?.perRow;
    const origin = r => c.x === "absolute" ? 0 : r[d.events?.[c.x]];
    const active = selected && ok(origin(selected)) && TS.seriesOf(selected, c.channel, d) ? selected : null;
    for (const r of rows) {
      const sid = r[d.series_col], off = origin(r);
      if (sid == null || !ok(off)) continue;
      const key = perRow ? r._i : JSON.stringify([sid, off]);
      if (seen.has(key)) continue;
      const s = TS.seriesOf(r, c.channel, d);
      if (!s) continue;
      seen.add(key);
      const isP = r === active, faded = active && TS.fade && !isP;
      const col = styleOf(groupKey(r), r).color;
      const tr = { type: "scattergl", mode: "lines", xaxis: "x" + ax, yaxis: "y" + ax, x: s.t.map(t => t - off), y: s.v, meta: r._i,
        line: { color: faded ? hexA(col, .16) : col, width: isP ? 3.2 : 1.2 }, opacity: faded ? 1 : (isP ? 1 : .8),
        hovertemplate: `<b>${label(r)}</b><br>${sid}<br>%{x:.2f} h, %{y:.4g}<extra></extra>` };
      (isP ? mine : traces).push(tr);
    }
    traces.push(...mine);  // the picked curve on top
    if (active) for (const [e, col] of Object.entries(d.events || {})) {
      const t = active[col], off = origin(active); if (!ok(t)) continue;
      shapes.push({ type: "line", xref: "x" + ax, x0: t - off, x1: t - off, yref: "paper", y0: top - h, y1: top, line: { color: accent, width: 1.2, dash: "dash" } });
      annotations.push({ xref: "x" + ax, x: t - off, yref: "paper", y: top, yanchor: "top", xanchor: "left", showarrow: false, text: " " + e, font: { size: 10.5, color: accent } });
    }
  }
  const hint = document.getElementById("ts-hint");
  hint.dataset.base = hint.dataset.base || hint.textContent;
  hint.textContent = (selected && traces.some(t => t.meta === selected._i) ? `Highlighted: ${label(selected)}. ` : "") + hint.dataset.base;
  Plotly.react("ts-plot", traces, layout, { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"], toImageButtonOptions: { format: "svg", filename: "curves" } });
};

// ---------------------------------------------------------------- observables: curves for expressions
// Series hold {t, v} arrays with null for a missing read; expressions get Expr.Curve views of them (built once, then cached).
TS.views = new WeakMap();
TS.asCurve = s => { if (!s) return null; let c = TS.views.get(s);
  if (!c) { c = new Expr.Curve(Float64Array.from(s.t, x => x ?? NaN), Float64Array.from(s.v, x => x ?? NaN)); TS.views.set(s, c); } return c; };
TS.plain = c => ({ t: Array.from(c.t), v: Array.from(c.v, x => Number.isFinite(x) ? x : null) });
// A row may refer to different series in different panels. Keep those curves separate.
TS.rowCurves = {};
TS.rowKey = (r, sid) => JSON.stringify([r._i, sid]);
TS.seriesOf = (r, ch, panel) => {
  const cfg = TSC(), sid = r[panel.series_col];
  if (cfg.channels?.[ch]?.perRow) return TS.rowCurves[ch]?.get(TS.rowKey(r, sid)) || null;
  return cfg.series?.[sid]?.[ch] || null;
};
TS.panelsFor = names => (TSC().panels || []).filter(p => names.every(n => COLS[n] || TS.channelsOf(p).includes(n)));
OBS.curves = {
  names: () => Object.entries(TSC().channels || {}).map(([name, m]) => ({ name, label: m.label || name })),
  has: n => !!(TSC().channels || {})[n],
  // A scalar needs one unambiguous source for every channel in the expression.
  scalarSource(names, index) {
    const panels = TS.panelsFor(names);
    if (index != null) {
      const p = TS.def(index);
      if (!panels.includes(p)) throw new Error("Choose a panel offering all channels in this expression");
      return p;
    }
    if (new Set(panels.map(p => p.series_col)).size !== 1)
      throw new Error("Choose a single source with panel (zero-based index) for this expression");
    return panels[0];
  },
  get: (r, n, panel) => TS.asCurve(TS.seriesOf(r, n, panel)),
  // {n, sample, bySeries | byRow}: computed per series when the expression reads only curves, else per row.
  compute(c, pure) {
    const cfg = TSC(), out = new Map(); let sample = null;
    const keep = (key, id, v) => { if (!v || !v.t.length) return; out.set(key, v); if (!sample) sample = { id, reads: v.t.length, t0: v.t[0], t1: v.t[v.t.length - 1] }; };
    if (pure && !c.names.some(n => cfg.channels[n]?.perRow)) {
      for (const [sid, s] of Object.entries(cfg.series || {})) keep(sid, sid, c.eval(n => TS.asCurve(s[n])));
      return { n: out.size, sample, bySeries: out };
    }
    for (const p of TS.panelsFor(c.names)) for (const r of ROWS) {
      const sid = r[p.series_col], key = TS.rowKey(r, sid);
      if (sid == null || out.has(key)) continue;
      keep(key, sid, c.eval(n => COLS[n] ? (ok(r[n]) ? +r[n] : NaN) : TS.asCurve(TS.seriesOf(r, n, p))));
    }
    return { n: out.size, sample, byRow: out };
  },
  put(def, res) {
    const cfg = TSC(), chans = cfg.channels || (cfg.channels = {});
    if (res.bySeries) for (const [sid, v] of res.bySeries) cfg.series[sid][def.name] = TS.plain(v);
    else { const m = new Map(); for (const [i, v] of res.byRow) m.set(i, TS.plain(v)); TS.rowCurves[def.name] = m; }
    chans[def.name] = { label: def.label, scale: def.scale === "log" ? "log" : "linear", derived: true, perRow: !res.bySeries };
  },
  drop(name) {
    const cfg = TSC(); for (const s of Object.values(cfg.series || {})) delete s[name]; delete TS.rowCurves[name]; delete (cfg.channels || {})[name];
    TS.choice.forEach((c, i) => { if (c.channel === name) TS.choice[i] = TS.defaultChoice(c.panel); }); TS.save();
  },
  after(def) { if (!TS.cfg || !TS.n) return; const c = TS.choice[TS.n - 1]; c.channel = def.name; c.scale = def.scale === "log" ? "log" : "linear"; TS.save(); TS.controls(); },
  event: d => ((TSC().panels || [])[+(d.panel ?? 0)]?.events || {})[d.x] || null,
};

viewerModule("timeseries", {
  init(cfg) { TS.init(cfg); },
  drawn() { TS.draw(); },
  derivedChanged() { if (TS.cfg && (TS.cfg.panels || []).length) { TS.choice.forEach((c, i) => { if (!TS.channelsOf(TS.def(c.panel)).includes(c.channel)) TS.choice[i] = TS.defaultChoice(c.panel); }); TS.controls(); } },
});
