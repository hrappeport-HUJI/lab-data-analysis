// One independent observation per physical plate. Never infer a count from the timed rows.
const CFU = {
  el: key => document.getElementById("cfu-" + key),
  active: () => document.body.classList.contains("show-cfu"),
  init(cfg) {
    const tabs = document.createElement("div");
    tabs.id = "cfu-tabs"; tabs.className = "seg";
    tabs.setAttribute("role", "group"); tabs.setAttribute("aria-label", "Analysis unit");
    document.querySelector("header").before(tabs);
    for (const [label, plateMode] of [["Colonies", false], ["Plate CFU", true]]) {
      const b = document.createElement("button");
      b.textContent = label; b.setAttribute("aria-pressed", String(!plateMode));
      b.onclick = () => {
        if (plateMode === CFU.active()) return;
        document.body.classList.toggle("show-cfu", plateMode);
        for (const t of tabs.children) t.setAttribute("aria-pressed", String(t === b));
        if (plateMode) {
          buildFilters(cfg.plates, cfg.fields, () => CFU.draw(cfg));
          CFU.draw(cfg);
        } else { buildFilters(); draw(); }
      };
      tabs.append(b);
    }
    const unit = CFU.el("unit");
    if (!cfg.plates.some(p => ok(p.factor))) { unit.value = "plate"; unit.options[0].disabled = true; }
    for (const k of ["color", "shade", "shape"]) {
      const el = CFU.el(k);
      el.add(new Option("(none)", ""));
      cfg.fields.forEach(c => el.add(new Option(L(c), c)));
      el.value = cfg[k] || "";
    }
    CFU.axes(cfg);
    document.querySelectorAll("#cfu-card select, #cfu-card input").forEach(e => e.onchange = () => CFU.draw(cfg));
  },
  axes(cfg) {
    const x = CFU.el("x"), previous = x.value;
    x.replaceChildren(...cfg.fields.map(c => new Option(L(c), c)),
      ...NUM.map(c => new Option("Median · " + L(c), "median:" + c)));
    x.value = previous || cfg.x;
    if (!x.value) x.value = cfg.x;
  },
  draw(cfg) {
    syncFilters();
    const el = CFU.el, x = el("x").value, ml = el("unit").value === "ml", unit = ml ? "CFU/mL" : "CFU/plate";
    const [color, shade, shape] = ["color", "shade", "shape"].map(k => el(k).value);
    const rows = cfg.plates.filter(p => cfg.fields.every(c => state.filters[c].has(p[c])));
    const warnings = [], values = new Map(), metric = x.startsWith("median:") ? x.slice(7) : null;
    if (metric) {
      for (const r of ROWS) if (ok(r[metric])) {
        if (!values.has(r.plate_id)) values.set(r.plate_id, []);
        values.get(r.plate_id).push(r[metric]);
      }
    }
    const points = [], groups = new Map(), labels = new Set();
    const dimensions = [...new Set([color, shade, shape].filter(Boolean))];
    rows.sort((a, b) => {
      for (const c of dimensions) {
        const diff = COLS[c].order.indexOf(a[c]) - COLS[c].order.indexOf(b[c]);
        if (diff) return diff;
      }
      return a.plate_id.localeCompare(b.plate_id);
    });
    let missingX = 0, missingFactor = 0;
    for (const p of rows) {
      const v = metric ? median(values.get(p.plate_id) || []) : p[x];
      if (ml && !ok(p.factor)) { missingFactor++; continue; }
      if (metric && !ok(v)) { missingX++; continue; }
      const factor = ml ? p.factor : 1, key = [...new Set([color, shade].filter(Boolean))].map(c => p[c]).join(SEP) || "All plates";
      const point = { p, v, y: p.count * factor, lo: p.low * factor, hi: p.high * factor };
      labels.add(v); points.push(point);
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(point);
    }
    el("n").textContent = points.length + " of " + rows.length + " selected plates";
    if (cfg.missing_runs) warnings.push(cfg.missing_runs + " runs lack whole-plate summaries.");
    if (cfg.missing) warnings.push(cfg.missing + " mapped plates lack valid counts.");
    if (el("unit").options[0].disabled) warnings.push("CFU/mL needs a conversion factor in the plate map.");
    if (missingFactor) warnings.push(missingFactor + " plates lack a factor. Choose CFU/plate to include them.");
    if (missingX) warnings.push(missingX + " plates lack an X value.");
    if (!points.length) warnings.push("No plates to show.");
    el("warning").textContent = warnings.join(" ");
    // Numeric fields keep their spacing. Recognise time labels while preserving their exact text.
    const numeric = v => Number(String(v).replace(/^T_w\s*=?\s*([-+.\d]+)\s*h$/i, "$1"));
    const continuous = [...labels].every(v => ok(numeric(v)));
    const levels = [...labels].sort((a, b) => continuous ? numeric(a) - numeric(b) : String(a).localeCompare(String(b), undefined, {numeric:true}));
    const coords = levels.map((v, i) => continuous ? numeric(v) : i);
    const step = Math.min(...coords.slice(1).map((v, i) => v - coords[i]).filter(d => d > 0));
    const byX = new Map(levels.map(v => [v, []]));
    for (const pt of points) byX.get(pt.v).push(pt);
    levels.forEach((v, i) => {
      const pts = byX.get(v);
      pts.forEach((pt, j) => {
        const offset = el("spread").checked && pts.length > 1 ? (j / (pts.length - 1) - .5) * .32 : 0;
        pt.x = coords[i] + offset * (ok(step) ? step : 1);
      });
    });
    const minFactor = Math.min(...points.map(t => ml ? t.p.factor : 1));
    const T = axisTransform(el("log").checked ? "log" : "linear", ok(minFactor) ? minFactor : 1);
    const ci = el("ci").checked, traces = [];
    const index = (k, p) => COLS[k].order.indexOf(p[k]);
    for (const [key, pts] of groups) {
      const p = pts[0].p, base = color ? colorOf(color, p[color]) : PALETTE[0];
      const tint = shade ? index(shade, p) / Math.max(1, COLS[shade].order.length - 1) : 0;
      const ink = mix(base, (darkPage() ? .55 : -.48) * tint);
      traces.push({type:"scatter", mode:"markers", name: key + " (" + pts.length + ")", x:pts.map(t => t.x), y:pts.map(t => T.f(t.y)),
        marker:{size:10, color:ink, line:{color:css("--panel"), width:1},
          symbol:pts.map(t => shape ? SYMBOLS[index(shape, t.p) % SYMBOLS.length] : "circle")},
        error_y:{type:"data", visible:ci, symmetric:false, thickness:1, width:3, color:ink,
          array:pts.map(t => T.f(t.hi)-T.f(t.y)), arrayminus:pts.map(t => T.f(t.y)-T.f(t.lo))},
        customdata:pts.map(t => t.p.plate_id), hoverinfo:"text",
        text:pts.map(t => [t.p.plate_id, ...new Set(cfg.fields.filter(c => c !== "plate_id").map(c => L(c) + ": " + t.p[c])),
          el("x").selectedOptions[0].text + ": " + t.v, unit + ": " + fmtN(t.y), "95% CI: " + fmtN(t.lo) + " – " + fmtN(t.hi)].map(esc).join("<br>"))});
    }
    if (shape) {
      const seen = new Set(points.map(t => t.p[shape]));
      COLS[shape].order.forEach((v, i) => {
        if (seen.has(v)) traces.push({type:"scatter", mode:"markers", x:[null], y:[null],
          marker:{symbol:SYMBOLS[i % SYMBOLS.length], size:9, color:css("--ink")},
          name:v, hoverinfo:"skip"});
      });
    }
    const ymax = Math.max(.1, ...points.map(t => T.f(ci ? t.hi : t.y))) * 1.08;
    const axis = {gridcolor:css("--line"), zeroline:false, automargin:true};
    const ticks = !continuous || !metric && levels.length <= 15 ? {tickmode:"array", tickvals:coords, ticktext:levels.map(String)} : {};
    Plotly.react("cfu-plot", traces, {
      margin:{l:62,r:16,t:15,b:55}, hovermode:"closest", showlegend:true, legend:{orientation:"h",y:-.2,itemclick:false,itemdoubleclick:false},
      paper_bgcolor:"rgba(0,0,0,0)", plot_bgcolor:"rgba(0,0,0,0)", font:{family:css("--sans"),color:css("--ink")},
      xaxis:{...axis,...ticks,title:{text:el("x").selectedOptions[0].text}},
      yaxis:{...axis,...(T.ticks ? T.ticks(0,ymax) : {}), range:[-.05*ymax,ymax], title:{text:unit}}
    }, {responsive:true, displaylogo:false, toImageButtonOptions:{format:"svg",filename:"plate_cfu"}});
    el("values").innerHTML = "<thead><tr>" + ["Plate", "Condition", el("x").selectedOptions[0].text, "CFU/plate", "Factor", unit, "95% CI"].map(s => "<th>"+esc(s)+"</th>").join("") +
      "</tr></thead><tbody>" + points.map(t => "<tr>" + [t.p.plate_id, t.p.condition ?? "–", t.v, t.p.count, t.p.factor ?? "–", t.y, fmtN(t.lo)+" – "+fmtN(t.hi)]
        .map(s => "<td>"+esc(s)+"</td>").join("") + "</tr>").join("") + "</tbody>";
  }
};
viewerModule("cfu", {
  init(cfg) { CFU.init(cfg); },
  drawn(cfg) { if (CFU.active()) CFU.draw(cfg); },
  derivedChanged(cfg) { CFU.axes(cfg); }
});
