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
// Observables (core "Add observable" box) from this module:
//   kind "channel": {name, expr, scale}: a new curve channel, an expression over channels evaluated point by point on every
//     series that has all of them (other channels interpolated onto the first one's times). Offered in every panel.
//   kind "metric": {name, panel, channel, stat, t, threshold, t0, t1, x}: one number per row from its curve in that panel
//     (value at T, max, min, mean, time of max, first rise to / fall to a threshold, optionally in a window [t0, t1]),
//     added as a numeric column so it can go on the scatter axes and into the statistics.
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
  const rows = ROWS.filter(r => passFilters(r) && !state.excluded.has(r.id));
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
    const seen = new Set(), pickedSid = picked ? picked[d.series_col] : null, mine = [];
    for (const r of rows) {
      const sid = r[d.series_col]; if (sid == null || seen.has(sid)) continue; seen.add(sid);
      const s = ((TS.cfg.series || {})[sid] || {})[c.channel]; if (!s) continue;
      const off = c.x === "absolute" ? 0 : r[(d.events || {})[c.x]]; if (off == null) continue;
      const isP = pickedSid != null && sid === pickedSid, faded = picked && TS.fade && !isP;
      const col = styleOf(groupKey(r), r).color;
      const tr = { type: "scattergl", mode: "lines", xaxis: "x" + ax, yaxis: "y" + ax, x: s.t.map(t => t - off), y: s.v, meta: (isP ? picked : r).i,
        line: { color: faded ? hexA(col, .16) : col, width: isP ? 3.2 : 1.2 }, opacity: faded ? 1 : (isP ? 1 : .8),
        hovertemplate: `<b>${label(isP ? picked : r)}</b><br>${sid}<br>%{x:.2f} h, %{y:.4g}<extra></extra>` };
      (isP ? mine : traces).push(tr);
    }
    traces.push(...mine);  // the picked curve on top
    if (picked) for (const [e, col] of Object.entries(d.events || {})) {
      const t = picked[col]; if (t == null) continue; const off = c.x === "absolute" ? 0 : picked[(d.events || {})[c.x]]; if (off == null) continue;
      shapes.push({ type: "line", xref: "x" + ax, x0: t - off, x1: t - off, yref: "paper", y0: top - h, y1: top, line: { color: accent, width: 1.2, dash: "dash" } });
      annotations.push({ xref: "x" + ax, x: t - off, yref: "paper", y: top, yanchor: "top", xanchor: "left", showarrow: false, text: " " + e, font: { size: 10.5, color: accent } });
    }
  }
  const hint = document.getElementById("ts-hint");
  hint.dataset.base = hint.dataset.base || hint.textContent;
  hint.textContent = (picked ? `Highlighted: ${label(picked)}. ` : "") + hint.dataset.base;
  Plotly.react("ts-plot", traces, layout, { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"], toImageButtonOptions: { format: "svg", filename: "curves" } });
};

// ---------------------------------------------------------------- observables
// Values of series s on the times t: s.v itself when the times are the same, otherwise linear interpolation (null outside s).
TS.alignTo = (s, t) => {
  if (s.t === t || (s.t.length === t.length && s.t.every((x, j) => x === t[j]))) return s.v;
  const st = s.t, last = st.length - 1;
  return t.map(x => { if (!(x >= st[0] && x <= st[last])) return null; let lo = 0, hi = last;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (st[m] <= x) lo = m; else hi = m; }
    const a = s.v[lo], b = s.v[hi]; if (a == null || b == null) return null; const dt = st[hi] - st[lo]; return dt ? a + (b - a) * (x - st[lo]) / dt : a; });
};
// One number from a curve (t already shifted to the chosen time axis). Reads with no value are skipped.
TS.STATS = { at: "value at T", max: "maximum", min: "minimum", mean: "mean", t_max: "time of the maximum",
  cross_up: "first time rising to the threshold", cross_down: "first time falling to the threshold" };
TS.metric = (t, v, d) => {
  const good = j => v[j] != null && isFinite(v[j]);
  if (d.stat === "at") { for (let j = 1; j < t.length; j++) if (t[j - 1] <= d.t && d.t <= t[j]) {
      if (!good(j - 1) || !good(j)) return good(j - 1) ? v[j - 1] : good(j) ? v[j] : null;
      return t[j] === t[j - 1] ? v[j] : v[j - 1] + (v[j] - v[j - 1]) * (d.t - t[j - 1]) / (t[j] - t[j - 1]); }
    return null; }
  const lo = d.t0 != null && isFinite(d.t0) ? d.t0 : -Infinity, hi = d.t1 != null && isFinite(d.t1) ? d.t1 : Infinity, idx = [];
  for (let j = 0; j < t.length; j++) if (t[j] >= lo && t[j] <= hi && good(j)) idx.push(j);
  if (!idx.length) return null;
  if (d.stat === "max" || d.stat === "t_max") { let b = idx[0]; for (const j of idx) if (v[j] > v[b]) b = j; return d.stat === "max" ? v[b] : t[b]; }
  if (d.stat === "min") { let b = idx[0]; for (const j of idx) if (v[j] < v[b]) b = j; return v[b]; }
  if (d.stat === "mean") return mean(idx.map(j => v[j]));
  // cross_up / cross_down: the first read at or past the threshold, interpolated with the read before it.
  // A curve already past the threshold at its first read in the window gets no value (the crossing happened before).
  const up = d.stat === "cross_up", th = d.threshold;
  for (let k = 0; k < idx.length; k++) { const j = idx[k]; if (up ? v[j] < th : v[j] > th) continue;
    if (k === 0) return null; const i0 = idx[k - 1]; return v[j] === v[i0] ? t[j] : t[i0] + (th - v[i0]) * (t[j] - t[i0]) / (v[j] - v[i0]); }
  return null;
};
const tsPanelOpts = () => (TSC().panels || []).map((p, k) => [String(k), p.name]);
const tsPanelOf = d => (TSC().panels || [])[+(d.panel ?? 0)] || null;
derivedKind("channel", { label: "Curve channel from an expression",
  fields: [{ key: "expr", label: "Expression", type: "text", placeholder: "e.g. red / green" },
           { key: "scale", label: "Y scale at first", type: "select", options: [["linear", "Linear"], ["log", "Log"]] }],
  names: () => Object.keys(TSC().channels || {}),
  taken: n => !!(TSC().channels || {})[n],
  apply(def) {
    const cfg = TSC(), chans = cfg.channels || {}, c = compileExpr(def.expr);
    if (!c.vars.length) throw new Error("Use at least one channel");
    for (const v of c.vars) if (!chans[v]) throw new Error(`Unknown channel ${v}; channels: ${Object.keys(chans).join(", ")}`);
    let made = 0;
    for (const s of Object.values(cfg.series || {})) {
      if (!c.vars.every(v => s[v])) continue;
      const t = s[c.vars[0]].t, cols = Object.fromEntries(c.vars.map(v => [v, TS.alignTo(s[v], t)]));
      s[def.name] = { t, v: t.map((_, j) => c.eval(n => { const a = cols[n][j]; return a == null || !isFinite(a) ? null : a; })) }; made++;
    }
    if (!made) throw new Error("No curve has all of these channels");
    chans[def.name] = { label: def.label || `${def.name} = ${def.expr}`, scale: def.scale === "log" ? "log" : "linear", derived: true }; cfg.channels = chans;
  },
  remove(def) {
    const cfg = TSC(); for (const s of Object.values(cfg.series || {})) delete s[def.name]; delete (cfg.channels || {})[def.name];
    TS.choice.forEach((c, i) => { if (c.channel === def.name) TS.choice[i] = TS.defaultChoice(c.panel); }); TS.save();
  },
  after(def) { if (!TS.cfg || !TS.n) return; const c = TS.choice[TS.n - 1]; c.channel = def.name; c.scale = def.scale === "log" ? "log" : "linear"; TS.save(); TS.controls(); },
  describe: d => `${d.name} = ${d.expr} (curve channel)` });
derivedKind("metric", { label: "Number from a curve (one per row)",
  fields: [
    { key: "panel", label: "Curves", type: "select", options: tsPanelOpts },
    { key: "channel", label: "Measurement", type: "select", options: d => { const p = tsPanelOf(d); return p ? TS.channelsOf(p).map(k => [k, (TSC().channels[k] || {}).label || k]) : []; } },
    { key: "stat", label: "Number", type: "select", options: Object.entries(TS.STATS).map(([k, v]) => [k, v[0].toUpperCase() + v.slice(1)]) },
    { key: "t", label: "T (h)", type: "number", show: d => (d.stat || "at") === "at" },
    { key: "threshold", label: "Threshold", type: "number", show: d => /^cross/.test(d.stat || "") },
    { key: "t0", label: "From (h; blank: first read)", type: "number", placeholder: "first read", show: d => (d.stat || "at") !== "at" },
    { key: "t1", label: "To (h; blank: last read)", type: "number", placeholder: "last read", show: d => (d.stat || "at") !== "at" },
    { key: "x", label: "Time axis", type: "select", options: d => { const p = tsPanelOf(d) || {};
      return [["absolute", TSC().time_label || "Time (h)"], ...Object.keys(p.events || {}).map(e => [e, `Hours since ${e}`])]; } } ],
  apply(def) {
    const cfg = TSC(), p = tsPanelOf(def); if (!p) throw new Error("No such curve panel");
    if (!(cfg.channels || {})[def.channel]) throw new Error(`Unknown channel ${def.channel}`);
    if (!TS.STATS[def.stat]) throw new Error(`stat must be one of ${Object.keys(TS.STATS).join(", ")}`);
    if (def.stat === "at" && !ok(def.t)) throw new Error("Give the time T");
    if (/^cross/.test(def.stat) && !ok(def.threshold)) throw new Error("Give the threshold");
    const ev = def.x && def.x !== "absolute" ? (p.events || {})[def.x] : null;
    if (def.x && def.x !== "absolute" && !ev) throw new Error(`Unknown event ${def.x}`);
    const vals = ROWS.map(r => { const s = ((cfg.series || {})[r[p.series_col]] || {})[def.channel]; if (!s) return null;
      const off = ev ? r[ev] : 0; if (!ok(off)) return null; const v = TS.metric(s.t.map(x => x - off), s.v, def); return ok(v) ? v : null; });
    if (!vals.some(ok)) throw new Error("No row gets a value; check the time, threshold or window");
    const timeLike = def.stat === "t_max" || /^cross/.test(def.stat);
    addNumberColumn(def.name, vals, { label: def.label || `${def.name}: ${TS.describeMetric(def)}`, short: def.name, description: `Defined in the viewer: ${TS.describeMetric(def)}`,
      missing: /^cross/.test(def.stat) ? "already past the threshold at the first read, or never reaches it (in the window)" : "no curve, or no reads at that time / in the window",
      ...(timeLike ? {} : { scale: (cfg.channels[def.channel] || {}).scale }) });
  },
  remove(def) { dropColumn(def.name); },
  after(def) { applyView({ y: def.name }); },
  describe: d => `${d.name}: ${TS.describeMetric(d)}` });
TS.describeMetric = d => { const ch = (TSC().channels[d.channel] || {}).label || d.channel, unit = d.x && d.x !== "absolute" ? ` h since ${d.x}` : " h";
  const win = d.t0 != null || d.t1 != null ? ` between ${d.t0 ?? "start"} and ${d.t1 ?? "end"}${unit}` : "";
  return d.stat === "at" ? `${ch} at ${d.t}${unit}` : /^cross/.test(d.stat) ? `${TS.STATS[d.stat]} ${d.threshold} of ${ch}${win} (${unit.trim()})` : `${TS.STATS[d.stat]} of ${ch}${win}`; };

viewerModule("timeseries", {
  init(cfg) { TS.init(cfg); },
  drawn() { TS.draw(); },
  derivedChanged() { if (TS.cfg && (TS.cfg.panels || []).length) { TS.choice.forEach((c, i) => { if (!TS.channelsOf(TS.def(c.panel)).includes(c.channel)) TS.choice[i] = TS.defaultChoice(c.panel); }); TS.controls(); } },
});
