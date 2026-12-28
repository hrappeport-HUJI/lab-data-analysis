"use strict";
const $ = (id) => document.getElementById(id);
const BASE_PREFIX = (window.location.pathname.match(/^(\/exp\/[^/]+)/) || ["", ""])[1];
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const palettes = ["grey", "red", "green", "fire", "HiLo"];
let channels = [];
const tones = { division: "#69e9ae", "probably dead (PI)": "#ff4d8d", loss: "#ffa257", exclusion: "#b0a2f3" };
const fates = { division: tones.division, "probably dead (PI)": tones["probably dead (PI)"], loss: tones.loss, "no division": "#7db8ff", exclusion: tones.exclusion, "not assessed": "#bccbd1" };
const outcomes = {
  divided: "division",
  division: "division",
  lost: "loss",
  loss: "loss",
  ghost_lysis: "loss",
  no_division: "no division",
  "no division": "no division",
  not_assessed: "not assessed",
  unresolved: "loss",
  excluded: "exclusion",
  exclude: "exclusion",
  exclusion: "exclusion",
  not_grown: "no division",
  pi_positive_death: "probably dead (PI)",
};
const STORAGE_BC = "pv2_channels_v1";
const STORAGE_OVERLAY = "pv2_overlay_v1";
const maxFrame = () => (meta ? (meta.times.length ?? Object.keys(meta.times).length) - 1 : 0);
const configs = Object.create(null),
  positions = new Map(),
  cache = new Map();
const overlayPrefs = { lineWidth: 2.0, labelSize: 12 };
const DEFAULT_FAILURE_TAGS = [
  "over_seg",
  "under_seg",
  "drift_slip",
  "premature_contact",
  "false_division",
  "missed_division",
  "focus_blur",
  "pi_artifact",
  "wrong_founder_init",
];
const DEFAULT_PI_CHOICES = ["positive", "negative", "ambiguous", "missing"];
const FETCH_TIMEOUT_MS = 25000;
let pos,
  meta,
  f = 0,
  width = 2048,
  height = 2048,
  cx = width / 2,
  cy = height / 2,
  factor = 1,
  chosen = null,
  editing = false,
  reviewConflict = null,
  reviewSaving = false,
  bc = null;
let epoch = 0,
  playing = false,
  overviewSlow = false,
  loopId = 0,
  scene = null,
  pointer = null,
  drag = null,
  renderAbort = null,
  prefetchAbort = null,
  prefetchTimer = 0;

// Histogram interactive slider state
const HIST_PAD_L = 42,
  HIST_PAD_R = 14,
  HIST_TOP = 20,
  HIST_BOT = 112;
let histState = { min: 0, max: 65535, dragMode: null, startX: 0, startLo: 0, startHi: 0, lockedDomain: null };
let channelPrefs = Object.create(null);

function loadSavedPrefs() {
  try {
    const rawOv = localStorage.getItem(STORAGE_OVERLAY);
    if (rawOv) {
      const ov = JSON.parse(rawOv);
      if (typeof ov.lineWidth === "number") overlayPrefs.lineWidth = clamp(ov.lineWidth, 0.5, 4.5);
      if (typeof ov.labelSize === "number") overlayPrefs.labelSize = clamp(Math.round(ov.labelSize), 8, 24);
    }
  } catch (_) {}
  try {
    const rawBc = localStorage.getItem(STORAGE_BC);
    if (rawBc) channelPrefs = Object.assign(Object.create(null), JSON.parse(rawBc));
  } catch (_) {}
}
function saveChannelPrefs() {
  try {
    for (const ch of channels) {
      const s = configs[ch];
      if (!s) continue;
      channelPrefs[ch] = {
        on: Boolean(s.on),
        lut: s.lut,
        lo: s.lo,
        hi: s.hi,
        auto: Boolean(s.auto),
        pinned: Boolean(s.pinned),
      };
    }
    localStorage.setItem(STORAGE_BC, JSON.stringify(channelPrefs));
  } catch (_) {}
}
function saveOverlayPrefs() {
  try {
    localStorage.setItem(STORAGE_OVERLAY, JSON.stringify(overlayPrefs));
  } catch (_) {}
}

const svgNS = "http://www.w3.org/2000/svg";
function svg(tag, attrs, parent) {
  const el = document.createElementNS(svgNS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  parent.append(el);
  return el;
}
function button(label, fn, parent) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = label;
  b.onclick = fn;
  parent.append(b);
  return b;
}
function options(select, values) {
  for (const v of values) select.add(new Option(v, v));
}
function isAbortError(e) {
  return Boolean(e && (e.name === "AbortError" || e.code === 20));
}
function abortPendingFetches() {
  if (prefetchTimer) {
    clearTimeout(prefetchTimer);
    prefetchTimer = 0;
  }
  if (prefetchAbort) {
    prefetchAbort.abort();
    prefetchAbort = null;
  }
  if (renderAbort) {
    renderAbort.abort();
    renderAbort = null;
  }
}
function failure(e) {
  if (isAbortError(e)) return;
  stop();
  const st = $("status");
  st.replaceChildren(document.createTextNode("Load failed · " + (e?.message || String(e))));
  const retry = document.createElement("button");
  retry.type = "button";
  retry.className = "retry-btn";
  retry.textContent = "Retry";
  retry.onclick = () => {
    if (meta) redraw();
    else selectPosition().catch(failure);
  };
  st.append(retry);
}
async function fetchWithTimeout(url, options = {}, timeoutMs = FETCH_TIMEOUT_MS) {
  const ctrl = new AbortController();
  let timedOut = false;
  const external = options.signal;
  const onExternalAbort = () => ctrl.abort();
  if (external) {
    if (external.aborted) ctrl.abort();
    else external.addEventListener("abort", onExternalAbort, { once: true });
  }
  const timer = setTimeout(() => {
    timedOut = true;
    ctrl.abort();
  }, timeoutMs);
  try {
    return await fetch(url, { ...options, signal: ctrl.signal });
  } catch (err) {
    if (timedOut) {
      throw new Error("request timed out after " + Math.round(timeoutMs / 1000) + "s");
    }
    throw err;
  } finally {
    clearTimeout(timer);
    if (external) external.removeEventListener("abort", onExternalAbort);
  }
}
async function get(route, args = {}, binary = false, opts = {}) {
  const url =
    BASE_PREFIX + "/position-data/" + route + "?" + new URLSearchParams({ pos, ...args });
  if (!opts.bypassCache && cache.has(url)) {
    const hit = cache.get(url);
    cache.delete(url);
    cache.set(url, hit);
    return hit;
  }
  const r = await fetchWithTimeout(url, { signal: opts.signal }, opts.timeoutMs || FETCH_TIMEOUT_MS);
  if (!r.ok) throw Error(route + " returned " + r.status);
  const value = binary ? await r.arrayBuffer() : await r.json();
  if (!opts.bypassCache) {
    cache.set(url, value);
    if (cache.size > 250) cache.delete(cache.keys().next().value);
  }
  return value;
}
async function postReview(payload) {
  const r = await fetchWithTimeout(
    BASE_PREFIX + "/position-data/review",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
    FETCH_TIMEOUT_MS,
  );
  const body = await r.json().catch(() => ({}));
  return { status: r.status, ok: r.ok, body };
}
function stillSize() {
  return 1024;
}
function geometry() {
  const n = clamp(Math.round($("zoom").clientWidth / factor), 1, Math.min(1024, width, height));
  const x = clamp(Math.round(cx - n / 2), 0, width - n),
    y = clamp(Math.round(cy - n / 2), 0, height - n);
  return { x, y, n };
}
function overviewSize(level) {
  const longest = Math.max(width, height);
  return [width, height].map((side) => Math.max(1, Math.round(side * Math.min(level, longest) / longest)));
}
function level(hist, pct) {
  if (!hist) return [0, 65535];
  const [v, c] = hist,
    tail = (c.reduce((s, n) => s + n, 0) * pct) / 200;
  let a = 0,
    b = c.length - 1,
    sum = 0;
  while (a < b && sum + c[a] <= tail) sum += c[a++];
  sum = 0;
  while (b > a && sum + c[b] <= tail) sum += c[b--];
  return [Math.min(65534, v[a]), Math.max(v[b], Math.min(65534, v[a]) + 1)];
}
const _IS_LE = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
function makeLut(s) {
  const key = [s.lo, s.hi, s.lut].join("-");
  if (s.key === key) return;
  s.key = key;
  if (!s.table) s.table = new Uint8Array(65536);
  if (!s.u32) s.u32 = new Uint32Array(65536);
  if (!s.rgb) s.rgb = [new Uint8Array(256), new Uint8Array(256), new Uint8Array(256)];
  const [R, G, B] = s.rgb;
  const u32_256 = new Uint32Array(256);
  for (let v = 0; v < 256; v++) {
    let r = v, g = v, b = v;
    if (s.lut === "red") { g = 0; b = 0; }
    else if (s.lut === "green") { r = 0; b = 0; }
    else if (s.lut === "fire") { r = 3 * v; g = 3 * v - 255; b = 3 * v - 510; }
    else if (s.lut === "HiLo") {
      if (v === 0) { r = 0; g = 70; b = 255; }
      else if (v === 255) { r = 255; g = 0; b = 0; }
    }
    r = clamp(r, 0, 255); g = clamp(g, 0, 255); b = clamp(b, 0, 255);
    R[v] = r; G[v] = g; B[v] = b;
    u32_256[v] = _IS_LE
      ? ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0
      : ((r << 24) | (g << 16) | (b << 8) | 255) >>> 0;
  }
  const lo = s.lo, span = Math.max(1, s.hi - lo), scale = 255 / span;
  const tbl = s.table, u32 = s.u32;
  for (let i = 0; i < 65536; i++) {
    const v = i <= lo ? 0 : i >= s.hi ? 255 : ((i - lo) * scale + 0.5) | 0;
    tbl[i] = v;
    u32[i] = u32_256[v];
  }
}
function unpack(buffer, w, h, acquired, mask) {
  const planes = Object.create(null),
    len = w * h;
  acquired.forEach(
    (ch, i) => (planes[ch] = new Uint16Array(buffer, 2 * len * i, len)),
  );
  return {
    planes,
    mask: mask ? new Uint8Array(buffer, 2 * len * acquired.length, len) : null,
    w, h,
  };
}
function paint(id, tile) {
  const { w, h } = tile;
  const c = $(id).querySelector("canvas");
  if (c.width !== w || c.height !== h) {
    c.width = w;
    c.height = h;
    c._img = null;
  }
  c.classList.toggle(
    "shrunk",
    w > $(id).clientWidth * (window.devicePixelRatio || 1),
  );
  const ctx = c._ctx || (c._ctx = c.getContext("2d", { alpha: false }));
  if (!c._img) {
    c._img = ctx.createImageData(w, h);
    c._u32 = new Uint32Array(c._img.data.buffer);
  }
  const img = c._img, data = img.data, u32 = c._u32, len = w * h;
  let first = true;
  for (const ch of channels) {
    const s = configs[ch], raw = tile.planes[ch];
    if (!s.on || !raw) continue;
    makeLut(s);
    if (first) {
      const lut = s.u32;
      for (let i = 0; i < len; i++) u32[i] = lut[raw[i]];
      first = false;
    } else {
      const tbl = s.table, [r, g, b] = s.rgb;
      for (let i = 0, j = 0; i < len; i++, j += 4) {
        const v = tbl[raw[i]];
        data[j] += r[v];
        data[j + 1] += g[v];
        data[j + 2] += b[v];
      }
    }
  }
  if (first) u32.fill(_IS_LE ? 0xff000000 : 0x000000ff);
  const m = tile.mask;
  if (m) {
    const lastRow = len - w;
    for (let i = 0, j = 0; i < len; i++, j += 4) {
      if (!m[i]) continue;
      const col = i % w,
        edge =
          (col > 0 && !m[i - 1]) ||
          (col < w - 1 && !m[i + 1]) ||
          (i >= w && !m[i - w]) ||
          (i < lastRow && !m[i + w]);
      if (edge) {
        data[j] = 255;
        data[j + 1] = 230;
        data[j + 2] = 0;
      } else {
        data[j] = data[j] * 0.65 + 89;
        data[j + 1] = data[j + 1] * 0.65 + 77;
        data[j + 2] *= 0.65;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
}
const record = (i) => meta.records[i];
const reviewDecisions = {
  division: "division", loss: "lost", exclusion: "exclude", "no division": "no_division",
};
function outcome(r) {
  return Object.hasOwn(outcomes, r.decision) ? outcomes[r.decision] : "not assessed";
}
function kind(r) {
  const label = outcome(r);
  if (Object.hasOwn(r, "first_kink_frame")) return label;
  return label === "no division" && r.pi_status === "probably_dead" ? "probably dead (PI)" : label;
}
function when(r) {
  return { division: r.division_frame, "probably dead (PI)": r.pi_surge_frame ?? r.pi_high_frame ?? r.event_frame ?? r.last_valid_frame, loss: r.last_valid_frame, exclusion: r.baseline_frame ?? 0 }[
    kind(r)
  ];
}
function eventRows() {
  return meta.records
    .map((r, i) => ({ r, i, t: when(r) }))
    .filter((e) => e.t != null)
    .sort((a, b) => a.t - b.t || a.i - b.i);
}
function anchor(i, assigned) {
  const p = assigned[i]?.[0];
  if (!p?.length) return meta.anchors[f][i];
  return [0, 1].map((k) => p.reduce((sum, pt) => sum + pt[k], 0) / p.length);
}
function overlays(id, assigned, unassigned, box) {
  const el = $(id).querySelector("svg"),
    whole = id === "overview";
  const { x, y, n } = whole ? { x: 0, y: 0, n: width } : box;
  const unit = n / Math.max(1, $(id).clientWidth);
  const lw = overlayPrefs.lineWidth;
  const fs = overlayPrefs.labelSize;
  el.replaceChildren();
  el.setAttribute("viewBox", [x, y, n, whole ? height : n].join(" "));
  el.setAttribute("preserveAspectRatio", "none");
  function polygon(p, color, width, dashed = false) {
    if (
      !whole &&
      !p.some(
        ([a, b]) =>
          a >= x - 32 && a <= x + n + 32 && b >= y - 32 && b <= y + n + 32,
      )
    )
      return;
    const attrs = {
      points: p.map((pt) => pt.join(",")).join(" "),
      fill: "none",
      stroke: color,
      "stroke-width": width * unit,
      "stroke-linejoin": "round",
    };
    if (dashed) attrs["stroke-dasharray"] = (4 * unit) + " " + (3 * unit);
    svg("polygon", attrs, el);
  }
  if ($("master").checked) {
    if (!whole && $("outlines").checked && unassigned.length) {
      const parts = [];
      for (const p of unassigned) {
        if (
          !p.length ||
          !p.some(
            ([a, b]) =>
              a >= x - 32 && a <= x + n + 32 && b >= y - 32 && b <= y + n + 32,
          )
        )
          continue;
        let seg = "M" + p[0][0] + "," + p[0][1];
        for (let k = 1; k < p.length; k++) seg += "L" + p[k][0] + "," + p[k][1];
        parts.push(seg + "Z");
      }
      if (parts.length)
        svg(
          "path",
          {
            d: parts.join(" "),
            fill: "none",
            stroke: "#bccbd166",
            "stroke-width": Math.max(0.7, lw * 0.55) * unit,
            "stroke-linejoin": "round",
          },
          el,
        );
    }
    let chosenOverlay = null;
    for (const [idx, polys] of Object.entries(assigned)) {
      const i = Number(idx),
        r = record(i),
        color =
          $("colourby").value === "fate"
            ? fates[kind(r)]
            : r.decision === "excluded"
              ? tones.exclusion
              : `hsl(${(i * 137.508) % 360},83%,67%)`;
      if ($("outlines").checked) {
        if (i === chosen) {
          chosenOverlay = { polys, color, excluded: r.decision === "excluded" };
        } else {
          for (const p of polys)
            polygon(p, color, lw, r.decision === "excluded");
        }
      }
      if ($("ids").checked) {
        const [a, b] = anchor(i, assigned);
        svg(
          "text",
          {
            x: a + 4 * unit,
            y: b - 3 * unit,
            fill: color,
            "font-size": fs * unit,
            "font-weight": "600",
            stroke: "#101517",
            "stroke-width": Math.max(2, fs * 0.22) * unit,
            "paint-order": "stroke",
          },
          el,
        ).textContent = r.founder_id;
      }
    }
    if (chosenOverlay) {
      for (const p of chosenOverlay.polys) {
        polygon(p, "#ffffff", lw + 2.8, false);
        polygon(p, chosenOverlay.color, lw + 0.4, chosenOverlay.excluded);
      }
    }
    if ($("events").checked)
      for (const { r, i, t } of eventRows())
        if (t === f) {
          const [a, b] = anchor(i, assigned);
          svg(
            "circle",
            {
              cx: a,
              cy: b,
              r: (9 + lw * 1.5) * unit,
              fill: "none",
              stroke: tones[kind(r)],
              "stroke-width": (lw + 0.8) * unit,
              class: "pulse",
            },
            el,
          );
        }
  }
  if (whole)
    svg(
      "rect",
      {
        x: box.x,
        y: box.y,
        width: box.n,
        height: box.n,
        fill: "transparent",
        stroke: "#fff",
        "stroke-width": 1.6 * unit,
        "stroke-dasharray": 6 * unit + " " + 3 * unit,
      },
      el,
    );
}
function status() {
  if (!scene) return;
  const g = scene.box,
    texts = [];
  if (pointer) {
    const [id, px, py] = pointer,
      whole = id === "overview",
      tile = scene[id];
    const a = clamp(Math.floor(px * tile.w), 0, tile.w - 1),
      b = clamp(Math.floor(py * tile.h), 0, tile.h - 1);
    const x = whole ? Math.floor(px * width) : g.x + a,
      y = whole ? Math.floor(py * height) : g.y + b;
    texts.push(
      "x " + clamp(x, 0, width - 1) + "  y " + clamp(y, 0, height - 1),
      whole && (tile.w < width || tile.h < height)
        ? "downsampled mean · ADU"
        : "native ADU",
    );
    for (const ch of channels)
      texts.push(
        ch + " " + (tile.planes[ch]?.[b * tile.w + a] ?? (meta.channels[ch].includes(f) ? "off" : "not acquired")),
      );
    const i = hit(x, y);
    texts.push(i == null ? "Founder —" : "Founder " + record(i).founder_id);
  } else {
    texts.push("Move over either image for raw ADU");
    for (const ch of channels)
      if (!meta.channels[ch].includes(f)) texts.push(ch + " not acquired");
  }
  $("status").textContent = texts.join("  ·  ");
  $("transform").textContent =
    channels
      .filter((ch) => configs[ch].on)
      .map((ch) => {
        const s = configs[ch];
        return (
          ch +
          ": linear " +
          s.lo.toLocaleString() +
          "–" +
          s.hi.toLocaleString() +
          " ADU, " +
          (s.auto ? "auto every frame" : s.pinned ? "locked across pos" : "fixed over frames")
        );
      })
      .join("  |  ") +
      (document.body.classList.contains("smooth") ? "  |  Smoothed display" : "") ||
    "All channels off";
}
function hit(x, y, tolerance = 0) {
  if (!scene) return null;
  for (const [i, polys] of Object.entries(scene.assigned))
    for (const p of polys) {
      let inside = false;
      for (let a = 0, b = p.length - 1; a < p.length; b = a++) {
        const [ax, ay] = p[a],
          [bx, by] = p[b];
        if (tolerance) {
          const dx = bx - ax,
            dy = by - ay,
            t = clamp(
              ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1),
              0,
              1,
            );
          if (Math.hypot(x - ax - t * dx, y - ay - t * dy) <= tolerance)
            return Number(i);
        }
        if (ay > y !== by > y && x < ((bx - ax) * (y - ay)) / (by - ay) + ax)
          inside = !inside;
      }
      if (inside) return Number(i);
    }
  return null;
}
async function render() {
  if (!meta) return;
  abortPendingFetches();
  const ctrl = new AbortController();
  renderAbort = ctrl;
  const token = ++epoch,
    box = geometry(),
    args = { f, mask: Number($("master").checked && $("mask").checked) },
    ovN = playing ? (overviewSlow ? 512 : 1024) : stillSize(),
    started = performance.now();
  const acquired = channels.filter((ch) => meta.channels[ch].includes(f));
  const wanted = acquired.filter((ch) => configs[ch].on);
  const chArg = wanted.join(",");
  let ov, zm, assigned, other, hists;
  try {
    [ov, zm, assigned, other, hists] = await Promise.all([
      get("overview", { ...args, s: ovN, ch: chArg }, true, { signal: ctrl.signal }),
      get("zoom", { ...args, ...box, ch: chArg }, true, { signal: ctrl.signal }),
      get("a", { f }, false, { signal: ctrl.signal }),
      $("master").checked && $("outlines").checked
        ? get("u", { f }, false, { signal: ctrl.signal })
        : [],
      Promise.all(
        channels.map((ch) =>
          (bc === ch || configs[ch].auto || !configs[ch].initialized) &&
          acquired.includes(ch)
            ? get("hist", { f, ch }, false, { signal: ctrl.signal })
            : null,
        ),
      ),
    ]);
  } catch (err) {
    if (isAbortError(err) || token !== epoch) return;
    throw err;
  } finally {
    if (renderAbort === ctrl) renderAbort = null;
  }
  if (token !== epoch) return;
  overviewSlow =
    performance.now() - started >
    700 / clamp(Number($("fps").value) || 5, 1, 30);
  channels.forEach((ch, i) => {
    const s = configs[ch];
    s.hist = hists[i];
    if (s.hist && (s.auto || (!s.initialized && !s.pinned))) {
      [s.lo, s.hi] = level(s.hist, s.pct);
      s.initialized = true;
    } else if (s.pinned) {
      s.initialized = true;
    }
  });
  scene = {
    overview: unpack(ov, ...overviewSize(ovN), wanted, args.mask),
    ovN,
    zoom: unpack(zm, box.n, box.n, wanted, args.mask),
    assigned,
    other,
    box,
  };
  paint("overview", scene.overview);
  paint("zoom", scene.zoom);
  overlays("overview", assigned, [], box);
  overlays("zoom", assigned, other, box);
  $("focus-badge").hidden = !meta?.defocused_frames?.includes(f);
  $("time").textContent = "Frame " + f + "/" + maxFrame();
  if (Number.isFinite(meta.times[f]) && Number.isFinite(meta.times[0])) {
    const mins = Math.round((meta.times[f] - meta.times[0]) / 60);
    $("time").textContent += " · " + Math.floor(mins / 60) + ":" + String(mins % 60).padStart(2, "0");
  }
  $("scale").textContent = box.n + " px";
  $("frame").value = f;
  document
    .querySelectorAll("#zooms button")
    .forEach((b) => b.classList.toggle("active", b.value == factor));
  status();
  if (bc) histogram();
  if (!document.body.dataset.ready) performance.mark("position-first-frame");
  document.body.dataset.ready = pos + "-" + f;
  prefetchAround(f, box, ovN, args.mask, token);
}
function prefetchAround(curF, box, ovN, maskFlag, token) {
  if (!meta) return;
  if (prefetchTimer) {
    clearTimeout(prefetchTimer);
    prefetchTimer = 0;
  }
  if (prefetchAbort) {
    prefetchAbort.abort();
    prefetchAbort = null;
  }
  const mf = maxFrame(), curPos = pos;
  const nf = curF + 1;
  if (nf < 0 || nf > mf) return;
  prefetchTimer = setTimeout(() => {
    prefetchTimer = 0;
    if (token !== epoch || pos !== curPos || !meta) return;
    const ctrl = new AbortController();
    prefetchAbort = ctrl;
    const needU = $("master").checked && $("outlines").checked;
    const acq = channels.filter((ch) => meta.channels[ch].includes(nf));
    const chArg = acq.filter((ch) => configs[ch].on).join(",");
    const opts = { signal: ctrl.signal };
    get("overview", { f: nf, mask: maskFlag, s: ovN, ch: chArg }, true, opts).catch(() => {});
    get("zoom", { f: nf, mask: maskFlag, ...box, ch: chArg }, true, opts).catch(() => {});
    get("a", { f: nf }, false, opts).catch(() => {});
    if (needU) get("u", { f: nf }, false, opts).catch(() => {});
  }, playing ? 25 : 80);
}
function repaintOverlaysOnly() {
  if (!scene) return;
  overlays("overview", scene.assigned, [], scene.box);
  overlays("zoom", scene.assigned, scene.other || [], scene.box);
}
let pixelRaf = 0;
function repaintPixelsOnly() {
  if (!scene || pixelRaf) return;
  pixelRaf = requestAnimationFrame(() => {
    pixelRaf = 0;
    if (!scene) return;
    paint("zoom", scene.zoom);
    paint("overview", scene.overview);
    status();
    if (bc) histogram();
  });
}
const redraw = () => render().catch(failure);
function stop() {
  playing = false;
  loopId++;
  $("play").textContent = "Play";
  if (scene && scene.ovN !== stillSize()) redraw();
}
async function jump(e) {
  stop();
  const m = meta;
  chosen = e.i;
  editing = false;
  reviewConflict = null;
  f = e.t;
  const cachedPt = meta?.anchors?.[f]?.[e.i];
  if (cachedPt) {
    [cx, cy] = cachedPt;
  } else {
    const id = ++epoch,
      assigned = await get("a", { f });
    if (meta !== m || id !== epoch) return;
    [cx, cy] = anchor(e.i, assigned);
  }
  card();
  highlightSelectedEvent(true);
  notifyExplorerSelection();
  await render();
}
async function advance(target, check = false) {
  target = clamp(target, 0, maxFrame());
  if (check && $("review").checked && $("stop").value !== "none") {
    const e = eventRows().find(
      (e) =>
        e.t === target && ($("stop").value === "every event" || !e.r.reviewed),
    );
    if (e) return jump(e);
  }
  f = target;
  await render();
}
async function play() {
  if (playing) {
    stop();
    return;
  }
  if (!meta) return;
  playing = true;
  const id = ++loopId;
  $("play").textContent = "Pause";
  while (playing && id === loopId) {
    const start = performance.now();
    const remaining =
      $("review").checked &&
      $("stop").value !== "none" &&
      chosen != null &&
      when(record(chosen)) === f &&
      eventRows().find(
        (e) =>
          e.t === f &&
          e.i > chosen &&
          ($("stop").value === "every event" || !e.r.reviewed),
      );
    if (remaining) {
      await jump(remaining);
      break;
    }
    await advance(f === maxFrame() ? 0 : f + 1, true);
    if (id !== loopId) break;
    if (f === maxFrame() || !playing) {
      stop();
      break;
    }
    await new Promise((done) =>
      setTimeout(
        done,
        Math.max(
          0,
          1000 / clamp(Number($("fps").value) || 5, 1, 30) -
            (performance.now() - start),
        ),
      ),
    );
  }
}
function navigate(dir) {
  const rows = eventRows();
  const here = rows.findIndex((e) => e.t === f && e.i === chosen);
  const next =
    here >= 0
      ? rows[here + dir]
      : dir > 0
        ? rows.find((e) => e.t > f)
        : rows
            .slice()
            .reverse()
            .find((e) => e.t < f);
  if (next) jump(next).catch(failure);
}
function fateKey() {
  const key = $("fatekey");
  key.hidden = $("colourby").value !== "fate";
  key.replaceChildren(
    ...Object.entries(fates).map(([name, c]) => {
      const s = document.createElement("span");
      s.className = "fate";
      s.style.setProperty("--tone", c);
      s.textContent = name;
      return s;
    }),
  );
}
function sidebar() {
  const list = $("list"),
    ticks = $("ticks");
  list.replaceChildren();
  ticks.replaceChildren();
  for (const frame of meta?.defocused_frames || []) {
    svg("rect", {x: frame, y: 0, width: 1, height: 10, fill: "#ffab61", opacity: 0.7}, ticks);
  }
  const rows = eventRows();
  for (const e of rows) {
    const { r, i, t } = e,
      type = kind(r),
      color = tones[type],
      y = { division: 2, "probably dead (PI)": 4, loss: 6, exclusion: 8.5 }[type] ?? 5;
    svg(
      "rect",
      {
        x: t + 0.12,
        y: y - 1.6,
        width: 0.8,
        height: 3.2,
        fill: r.reviewed ? color : "none",
        stroke: color,
        "stroke-width": 0.24,
      },
      ticks,
    );
    if (
      ($("type").selectedIndex && $("type").value !== type) ||
      ($("checked").selectedIndex &&
        ($("checked").value === "reviewed") !== r.reviewed)
    )
      continue;
    const b = button("", () => jump(e).catch(failure), list);
    b.className = "event";
    b.dataset.rec = String(i);
    if (i === chosen) b.classList.add("selected");
    const dot = document.createElement("i");
    dot.className = "dot";
    dot.style.setProperty("--tone", color);
    dot.style.setProperty("--fill", r.reviewed ? color : "transparent");
    const end = document.createElement("span");
    end.textContent = (r.reviewed ? "Reviewed" : "Unreviewed") + " · f " + t;
    b.title = r.reviewed ? "Reviewed" : "Unreviewed";
    const tag = r.is_doublet
      ? " [doublet]"
      : type === "exclusion" && (r.excluded_reason || r.exclude_reason)
        ? " (" + (r.excluded_reason || r.exclude_reason) + ")"
        : "";
    b.append(dot, type + " · #" + r.founder_id + tag, end);
  }
  $("count").textContent = list.children.length + " / " + rows.length;
  card();
}
function updateReviewHint() {
  const hubActive = Boolean(BASE_PREFIX || meta?.hub_enabled);
  const hubLink = $("hub-link");
  if (hubLink) {
    hubLink.hidden = !hubActive;
  }
  const fbBtn = $("feedback-btn");
  if (fbBtn) {
    fbBtn.hidden = !hubActive;
  }
  const csvBtn = $("export-csv-btn");
  if (csvBtn) {
    csvBtn.href = BASE_PREFIX + "/position-data/export.csv?mode=adjudicated";
  }
  const titleEl = $("viewer-title");
  if (titleEl && meta?.experiment_name) {
    titleEl.textContent = meta.experiment_name;
    document.title = meta.experiment_name + " — Position viewer";
  }
  const hint = $("review-mode-hint");
  const badge = $("fork-source");
  if (badge) badge.textContent = meta?.code_source ? "Fork: " + meta.code_source.label + " (" + meta.code_source.branch + ")" : "";
  if (!hint) return;
  if (meta?.review_locked_owner) {
    hint.replaceChildren();
    const link = document.createElement("a");
    link.href = "/hub#folder=" + encodeURIComponent(meta.review_locked_owner);
    link.textContent = "Read-only. " + meta.review_locked_reason;
    hint.append(link);
    $("review").checked = false;
    $("review").disabled = true;
    return;
  }
  $("review").disabled = false;
  if (meta?.review_enabled) {
    hint.textContent = "Saved to SQLite · rev " + (meta.review_revision ?? 0);
    hint.title = "Reviews save to SQLite and persist across restarts";
  } else {
    hint.textContent = "Review edits are temporary";
    hint.title = "Start viewer with --reviews-db or --project-dir to persist reviews to SQLite";
  }
}
function notifyExplorerReviewUpdated(revision) {
  const frame = $("explorer-frame");
  if (!frame || !frame.contentWindow) return;
  frame.contentWindow.postMessage(
    { type: "viewer:review-updated", revision: revision ?? meta?.review_revision ?? 0 },
    window.location.origin,
  );
}
function nextUnreviewedEvent() {
  const rows = eventRows();
  if (!rows.length) return null;
  const idx = rows.findIndex((e) => e.i === chosen);
  for (let offset = 1; offset <= rows.length; offset++) {
    const candidate = rows[(Math.max(0, idx) + offset) % rows.length];
    if (!candidate.r.reviewed && candidate.i !== chosen) return candidate;
  }
  return null;
}
function applyServerFounderUpdate(updated, newRevision, targetPos = pos, targetFounderId = null) {
  const targetMeta = targetPos === pos ? meta : positions.get(targetPos);
  if (targetMeta && Number.isInteger(newRevision)) {
    targetMeta.review_revision = newRevision;
  }
  if (targetMeta && updated && Array.isArray(targetMeta.records)) {
    const fid = targetFounderId != null ? String(targetFounderId) : (updated.founder_id != null ? String(updated.founder_id) : null);
    const index = targetMeta.records.findIndex((r) => String(r.founder_id) === fid);
    if (index >= 0) targetMeta.records[index] = updated;
    if (positions.has(targetPos)) positions.set(targetPos, targetMeta);
  }
  if (targetPos === pos) {
    updateReviewHint();
  }
  notifyExplorerReviewUpdated(newRevision);
}
async function reloadPositionMeta() {
  const targetPos = pos;
  const fresh = await get("meta", { pos: targetPos }, false, { bypassCache: true });
  positions.set(targetPos, fresh);
  if (pos !== targetPos) return;
  meta = fresh;
  reviewConflict = null;
  updateReviewHint();
  sidebar();
  redraw();
}
function defaultIntervalFor(r, canonical) {
  const mf = maxFrame();
  const base = Number.isInteger(r.baseline_frame) ? r.baseline_frame : 0;
  if (canonical === "division") {
    const up = clamp(r.division_frame ?? f, Math.min(mf, base + 1), mf);
    const lo = clamp(r.last_single_frame ?? up - 1, base, Math.max(base, up - 1));
    return [lo, up];
  }
  const lv = r.last_valid_frame ?? f;
  let lo = clamp(lv, base, Math.max(base, mf - 1));
  let up = r.event_frame != null && r.event_frame > lo ? clamp(r.event_frame, lo + 1, mf) : Math.min(mf, lo + 1);
  if (lo >= up && mf > base) {
    up = mf;
    lo = Math.max(base, mf - 1);
  }
  return [lo, up];
}
function defaultEventFrameFor(r, outcomeLabel) {
  const mf = maxFrame();
  const base = Number.isInteger(r.baseline_frame) ? r.baseline_frame : 0;
  if (outcomeLabel === "division") {
    return clamp(r.division_frame ?? f, Math.min(mf, base + 1), mf);
  }
  return clamp(r.last_valid_frame ?? f, base, Math.max(base, mf - 1));
}
async function submitReviewPayload(payload, { advanceNext = false } = {}) {
  if (!meta?.review_enabled || reviewSaving) return false;
  const reqPos = pos;
  const reqFounderId = payload.founder_id != null
    ? String(payload.founder_id)
    : (chosen != null && meta.records?.[chosen] ? String(meta.records[chosen].founder_id) : null);
  let committed = false;
  reviewSaving = true;
  reviewConflict = null;
  card();
  try {
    const res = await postReview({
      pos: reqPos,
      expected_revision: meta.review_revision ?? 0,
      ...payload,
    });
    const stillSamePos = pos === reqPos;
    const stillSameFounder = stillSamePos && chosen != null && meta?.records?.[chosen] && String(meta.records[chosen].founder_id) === reqFounderId;
    if (res.status === 409) {
      if (stillSamePos) {
        reviewConflict = {
          message: res.body?.error || "Another reviewer saved a newer revision.",
          current_revision: res.body?.current_revision,
          founder: res.body?.founder,
        };
        card();
      }
      return false;
    }
    if (!res.ok) {
      if (stillSamePos) {
        reviewConflict = { message: res.body?.error || "Save failed (" + res.status + ")" };
        card();
      }
      return false;
    }
    committed = true;
    applyServerFounderUpdate(res.body.founder, res.body.revision, reqPos, reqFounderId);
    if (stillSamePos) {
      if (stillSameFounder) editing = false;
      sidebar();
      redraw();
      if (advanceNext && stillSameFounder) {
        const nxt = nextUnreviewedEvent();
        if (nxt) await jump(nxt);
      }
    }
    return true;
  } catch (err) {
    if (pos === reqPos) {
      reviewConflict = {
        message: (committed ? "Saved. Reload to refresh the display. " : "Save status unknown. Reload before retrying. ") +
          (err?.message || String(err)),
        reload: true,
      };
      card();
    }
    return false;
  } finally {
    reviewSaving = false;
    card();
  }
}
function card() {
  const el = $("card");
  el.replaceChildren();
  if (chosen == null) {
    el.textContent = "Select a founder or event to review.";
    return;
  }
  const r = record(chosen),
    type = kind(r),
    persisted = Boolean(meta?.review_enabled),
    reason =
      r.reason ??
      (type === "exclusion"
        ? r.exclude_reason || r.excluded_reason
        : type === "loss"
          ? r.tracking_end_reason
          : "");
  function line(tag, text, parent = el) {
    const p = document.createElement(tag);
    p.textContent = text;
    parent.append(p);
    return p;
  }

  const headRow = document.createElement("div");
  headRow.className = "card-head";
  line("strong", "Founder " + r.founder_id + (r.is_doublet ? " (doublet)" : ""), headRow);
  const pill = document.createElement("span");
  pill.className = "review-pill" + (persisted ? " persisted" : "");
  pill.textContent = persisted ? "SQLite" : "temp";
  headRow.append(pill);
  const closeBtn = button(
    "×",
    () => {
      chosen = null;
      editing = false;
      reviewConflict = null;
      card();
      highlightSelectedEvent();
      notifyExplorerSelection();
      repaintOverlaysOnly();
    },
    headRow,
  );
  closeBtn.className = "card-close";
  closeBtn.title = "Close review card";
  closeBtn.ariaLabel = "Close review card";
  el.append(headRow);

  line(
    "p",
    type +
      (when(r) != null ? " · f " + when(r) : "") +
      " · " +
      (r.reviewed ? "reviewed" : "unreviewed"),
  );
  if (r.raw_decision && r.raw_decision !== r.decision) {
    line("p", "Auto: " + (outcomes[r.raw_decision] || r.raw_decision));
  }
  if (!editing && Object.hasOwn(r, "first_kink_frame")) {
    const markers = document.createElement("div");
    markers.className = "card-actions";
    for (const [label, title, frame] of [
      ["K", "First kink", r.first_kink_frame],
      ["S", "Visible septum", r.visible_septum_frame],
      ["P", "Physical separation", r.physical_separation_frame],
      ["Consensus", "Automatic division estimate", r.raw_division_frame],
      ["Confirmed", "Confirming observation", r.confirmation_frame],
    ]) {
      if (!Number.isInteger(frame) || frame < 0 || frame > maxFrame()) continue;
      const marker = button(label + " · f " + frame, () => jump({ i: chosen, t: frame }).catch(failure), markers);
      marker.title = title + " · frame " + frame;
      marker.ariaLabel = marker.title;
    }
    if (markers.children.length) el.append(markers);
    const flags = (r.flags || []).filter(flag => ["edge_centroid", "small_f0"].includes(flag));
    if (flags.length) line("p", "Review flags · " + flags.join(", "));
  }
  if (r.note) line("p", "Comment: " + r.note);
  if (Array.isArray(r.failure_tags) && r.failure_tags.length) {
    line("p", "Tags: " + r.failure_tags.map((t) => (t === r.primary_tag ? "★ " + t : t)).join(", "));
  }
  if (r.pi_override) {
    line("p", "PI: " + r.pi_override + " (human)");
  }
  if (reason) line("p", "Reason: " + reason);
  if (r.flags?.includes("division_backdated"))
    line("p", "Check: division was dated back to the first frame with two daughters");

  if (reviewConflict) {
    const box = document.createElement("div");
    box.className = "review-banner";
    box.textContent = reviewConflict.message;
    if (reviewConflict.current_revision != null) {
      box.textContent += " (server rev " + reviewConflict.current_revision + ")";
    }
    if (reviewConflict.reload || reviewConflict.current_revision != null) {
      const reloadBtn = button("Reload latest", () => reloadPositionMeta().catch(failure), box);
      reloadBtn.style.marginLeft = "6px";
    }
    el.append(box);
  }

  if (!editing) {
    const actions = document.createElement("div");
    actions.className = "card-actions";
    const okBtn = button(reviewSaving ? "Saving…" : "Agree ✓", agree, actions);
    okBtn.className = "primary";
    okBtn.disabled = reviewSaving || !reviewDecisions[outcome(r)];
    if (okBtn.disabled && !reviewSaving) okBtn.title = "Choose an outcome with Edit";
    const editBtn = button(
      "Edit",
      () => {
        reviewConflict = null;
        editing = true;
        card();
      },
      actions,
    );
    editBtn.disabled = reviewSaving;
    if (persisted && r.reviewed) {
      const revBtn = button("Revert", revertReview, actions);
      revBtn.className = "danger";
      revBtn.disabled = reviewSaving;
    }
    el.append(actions);
    return;
  }

  const choices = Object.keys(reviewDecisions);
  if (!persisted) choices.push("probably dead (PI)");
  const select = document.createElement("select");
  select.add(new Option("Choose an outcome…", ""));
  options(select, choices);
  select.value = choices.includes(outcome(r)) ? outcome(r) : "";
  function field(label, input, parent = el) {
    const l = document.createElement("label");
    l.append(label + " ", input);
    parent.append(l);
    return l;
  }
  field("Outcome", select);
  const verified = document.createElement("input");
  verified.type = "checkbox";
  const verifyLabel = field("I verified identity throughout the recording", verified);

  let frameTouched = false;
  const evWrap = document.createElement("div");
  evWrap.className = "frame-row";
  const evIn = document.createElement("input");
  evIn.type = "number";
  evIn.min = String(r.baseline_frame ?? 0);
  evIn.max = String(maxFrame());
  evIn.value = String(defaultEventFrameFor(r, select.value));
  evIn.oninput = () => {
    frameTouched = true;
  };
  const evHere = button(
    "Here",
    () => {
      evIn.value = String(f);
      frameTouched = true;
    },
    evWrap,
  );
  evHere.title = "Set event frame to current viewer frame";
  evWrap.prepend(evIn);
  const evLabel = field("Event frame", evWrap);

  const noteBox = document.createElement("textarea");
  noteBox.rows = 2;
  noteBox.value = r.note || "";
  noteBox.placeholder = "Optional comment…";
  field("Comment", noteBox);

  // Optional advanced fields tucked inside a collapsed <details>
  const more = document.createElement("details");
  more.className = "review-more";
  const summary = document.createElement("summary");
  const advCount =
    (Array.isArray(r.failure_tags) ? r.failure_tags.length : 0) +
    (r.doublet_override != null ? 1 : 0) +
    (r.pi_override ? 1 : 0);
  summary.textContent =
    "More (tags, doublet, PI)" + (advCount ? " · " + advCount + " set" : "");
  more.append(summary);

  const selectedTags = [...(Array.isArray(r.failure_tags) ? r.failure_tags : [])];
  let primaryTag = r.primary_tag || selectedTags[0] || null;
  const tagTitle = document.createElement("label");
  tagTitle.textContent = "Failure-mode tags (first = ★ primary)";
  more.append(tagTitle);
  const chipBox = document.createElement("div");
  chipBox.className = "tag-chips";
  const renderChips = () => {
    chipBox.replaceChildren();
    for (const tag of meta?.failure_tag_choices || DEFAULT_FAILURE_TAGS) {
      const active = selectedTags.includes(tag);
      const isPrimary = active && primaryTag === tag;
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "tag-chip" + (isPrimary ? " primary" : active ? " active" : "");
      chip.textContent = (isPrimary ? "★ " : "") + tag.replace(/_/g, " ");
      chip.onclick = () => {
        const i = selectedTags.indexOf(tag);
        if (i >= 0) {
          selectedTags.splice(i, 1);
          if (primaryTag === tag) primaryTag = selectedTags[0] || null;
        } else {
          selectedTags.push(tag);
          if (!primaryTag) primaryTag = tag;
        }
        renderChips();
      };
      chipBox.append(chip);
    }
  };
  renderChips();
  more.append(chipBox);

  const doubletSel = document.createElement("select");
  doubletSel.add(new Option("Auto (" + (r.is_doublet ? "doublet" : "singlet") + ")", "auto"));
  doubletSel.add(new Option("Singlet (override)", "singlet"));
  doubletSel.add(new Option("Doublet (override)", "doublet"));
  doubletSel.value =
    r.doublet_override === true ? "doublet" : r.doublet_override === false ? "singlet" : "auto";
  field("Founder type", doubletSel, more);

  const piSel = document.createElement("select");
  piSel.add(new Option("Auto (" + (r.raw_pi_status || r.pi_status || "none") + ")", "auto"));
  for (const choice of meta?.pi_override_choices || DEFAULT_PI_CHOICES) {
    piSel.add(new Option(choice, choice));
  }
  piSel.value = r.pi_override || "auto";
  field("PI signal", piSel, more);

  const reasonBox = document.createElement("input");
  reasonBox.type = "text";
  reasonBox.value = reason || "";
  field("Exclusion / reason", reasonBox, more);
  el.append(more);

  const syncOutcomeFields = () => {
    const v = select.value;
    const needFrame = v === "division" || v === "loss";
    evLabel.hidden = !needFrame;
    verifyLabel.hidden = v !== "no division";
    if (verifyLabel.hidden) verified.checked = false;
    saveBtn.disabled = nextBtn.disabled = reviewSaving || !v || (!verifyLabel.hidden && !verified.checked);
    if (needFrame && !frameTouched) {
      evIn.value = String(defaultEventFrameFor(r, v));
    }
  };
  select.onchange = verified.onchange = syncOutcomeFields;

  const applyEdit = async (advanceNext) => {
    const v = select.value;
    const mf = maxFrame();
    const base = Number.isInteger(r.baseline_frame) ? r.baseline_frame : 0;
    const rawEv = Number(evIn.value);
    const ev = Number.isFinite(rawEv) ? Math.round(rawEv) : f;
    if (!v || (v === "no division" && !verified.checked)) return;
    let lo, up;
    if (!frameTouched && v === outcome(r) && (v === "division" || v === "loss")) {
      [lo, up] = defaultIntervalFor(r, reviewDecisions[v]);
    } else if (v === "division") {
      up = clamp(ev, Math.min(mf, base + 1), mf);
      lo = Math.max(base, up - 1);
    } else if (v === "loss") {
      lo = clamp(ev, base, Math.max(base, mf - 1));
      up = Math.min(mf, lo + 1);
    }
    const doubletOverride =
      doubletSel.value === "doublet" ? true : doubletSel.value === "singlet" ? false : null;
    const piOverride = piSel.value === "auto" ? null : piSel.value;
    if (persisted) {
      const payload = {
        action: "set_event",
        founder_id: String(r.founder_id),
        decision: reviewDecisions[v],
        confidence: r.confidence,
        failure_tags: selectedTags,
        primary_tag: primaryTag,
        doublet_override: doubletOverride,
        pi_override: piOverride,
        exclude_reason: reasonBox.value.trim() || undefined,
        note: noteBox.value.trim() || undefined,
      };
      if (v === "division" || v === "loss") {
        payload.lower_frame_idx = lo;
        payload.upper_frame_idx = up;
      } else if (v === "no division") {
        payload.full_window_verified = verified.checked;
      }
      await submitReviewPayload(payload, { advanceNext });
      return;
    }
    r.decision = Object.keys(outcomes).find((k) => outcomes[k] === v);
    if (v === "division") {
      r.division_frame = up;
      r.last_single_frame = lo;
    } else {
      r.division_frame = r.last_single_frame = null;
    }
    if (v === "loss") r.last_valid_frame = lo;
    if (doubletOverride !== null) r.is_doublet = doubletOverride;
    if (piOverride !== null) r.pi_override = piOverride;
    r.failure_tags = [...selectedTags];
    r.primary_tag = primaryTag;
    r.reason = reasonBox.value.trim();
    r.note = noteBox.value.trim();
    r.reviewed = true;
    editing = false;
    sidebar();
    redraw();
    if (advanceNext) {
      const nxt = nextUnreviewedEvent();
      if (nxt) jump(nxt).catch(failure);
    }
  };

  const actions = document.createElement("div");
  actions.className = "card-actions";
  const saveBtn = button(reviewSaving ? "Saving…" : "Save", () => applyEdit(false), actions);
  saveBtn.className = "primary";
  const nextBtn = button("Save & next", () => applyEdit(true), actions);
  syncOutcomeFields();
  button(
    "Cancel",
    () => {
      reviewConflict = null;
      editing = false;
      card();
    },
    actions,
  );
  el.append(actions);
}
async function agree() {
  if (!$("review").checked || chosen == null) return;
  const r = record(chosen);
  const canonical = reviewDecisions[outcome(r)];
  if (!canonical || canonical === "no_division") {
    editing = true;
    card();
    return;
  }
  if (meta?.review_enabled) {
    const payload = {
      action: "set_event",
      founder_id: String(r.founder_id),
      decision: canonical,
    };
    for (const key of ["note", "confidence", "failure_tags", "primary_tag", "doublet_override", "pi_override", "exclude_reason"]) {
      if (r[key] != null) payload[key] = r[key];
    }
    if (canonical === "division" || canonical === "lost") {
      const [lo, up] = defaultIntervalFor(r, canonical);
      payload.lower_frame_idx = lo;
      payload.upper_frame_idx = up;
    } else if (canonical === "exclude") {
      payload.exclude_reason = r.exclude_reason || r.excluded_reason || "confirmed";
    }
    await submitReviewPayload(payload);
    return;
  }
  r.reviewed = true;
  editing = false;
  sidebar();
  redraw();
}
async function revertReview() {
  if (chosen == null || !meta?.review_enabled) return;
  const r = record(chosen);
  await submitReviewPayload({
    action: "clear_event",
    founder_id: String(r.founder_id),
  });
}

function histX(val, min, max, width) {
  const plotW = width - HIST_PAD_L - HIST_PAD_R;
  return HIST_PAD_L + ((val - min) / Math.max(1, max - min)) * plotW;
}
function histVal(px, min, max, width) {
  const plotW = width - HIST_PAD_L - HIST_PAD_R;
  const frac = clamp((px - HIST_PAD_L) / plotW, 0, 1);
  return Math.round(min + frac * (max - min));
}

function histogram() {
  const s = configs[bc],
    h = s.hist,
    c = $("hist"),
    ctx = c.getContext("2d");
  const W = c.width,
    H = c.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#bfccd3";
  ctx.font = "11px sans-serif";
  $("bcname").textContent = bc + " · Brightness & Contrast";
  $("perframe").checked = s.auto;
  $("bclock").textContent = s.auto ? "auto/frame" : s.pinned ? "locked across pos" : "auto init";
  for (const key of ["lo", "hi"]) {
    $(key + "num").value = s[key];
  }
  if (!h) {
    ctx.fillText("Not acquired at this frame", 12, 74);
    return;
  }
  const [v, counts] = h;
  const min = histState.lockedDomain ? histState.lockedDomain[0] : Math.min(s.lo, v[0]);
  const max = histState.lockedDomain ? histState.lockedDomain[1] : Math.max(s.hi, v[v.length - 1]);
  histState.min = min;
  histState.max = max;

  const plotW = W - HIST_PAD_L - HIST_PAD_R;
  const plotH = HIST_BOT - HIST_TOP;
  const nBins = 220;
  const bins = new Float64Array(nBins);
  v.forEach(
    (a, i) =>
      (bins[clamp(Math.floor(((a - min) / Math.max(1, max - min)) * (nBins - 1)), 0, nBins - 1)] +=
        counts[i]),
  );
  const peak = Math.max(1, ...bins);

  const xLo = clamp(histX(s.lo, min, max, W), HIST_PAD_L, W - HIST_PAD_R);
  const xHi = clamp(histX(s.hi, min, max, W), HIST_PAD_L, W - HIST_PAD_R);

  // Shaded active window between lo and hi
  ctx.fillStyle = "rgba(137, 222, 203, 0.14)";
  ctx.fillRect(xLo, HIST_TOP, Math.max(1, xHi - xLo), plotH);

  // Histogram bars
  ctx.fillStyle = "#8aa0ab";
  for (let i = 0; i < nBins; i++) {
    const bh = (plotH - 4) * (bins[i] / peak);
    ctx.fillRect(HIST_PAD_L + (i * plotW) / nBins, HIST_BOT - bh, plotW / nBins + 0.4, bh);
  }

  // LUT transfer curve
  ctx.strokeStyle = "#8ce8cf";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(HIST_PAD_L, HIST_BOT);
  ctx.lineTo(xLo, HIST_BOT);
  ctx.lineTo(xHi, HIST_TOP);
  ctx.lineTo(W - HIST_PAD_R, HIST_TOP);
  ctx.stroke();

  // Interactive Min & Max handle lines + grabber thumbs on histogram
  function drawHandle(x, color, label, isLo) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x, HIST_TOP - 4);
    ctx.lineTo(x, HIST_BOT + 4);
    ctx.stroke();

    // Top thumb pill
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(x - 6, HIST_TOP - 14, 12, 12, 3);
    ctx.fill();
    ctx.fillStyle = "#10151a";
    ctx.fillRect(x - 1, HIST_TOP - 11, 2, 6);

    // Bottom handle triangle
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(x, HIST_BOT + 2);
    ctx.lineTo(x - 5, HIST_BOT + 10);
    ctx.lineTo(x + 5, HIST_BOT + 10);
    ctx.closePath();
    ctx.fill();

    // Handle value readout
    ctx.fillStyle = color;
    ctx.font = "bold 10px ui-monospace, Consolas, monospace";
    ctx.textAlign = isLo ? (x < HIST_PAD_L + 36 ? "left" : "right") : (x > W - HIST_PAD_R - 36 ? "right" : "left");
    ctx.fillText(label, isLo ? (x < HIST_PAD_L + 36 ? x + 4 : x - 4) : (x > W - HIST_PAD_R - 36 ? x - 4 : x + 4), HIST_BOT + 24);
  }
  drawHandle(xLo, "#38bdf8", String(s.lo), true);
  drawHandle(xHi, "#f59e0b", String(s.hi), false);

  // Axis labels
  ctx.fillStyle = "#9ab0bc";
  ctx.font = "10.5px sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("Pixels", 3, 14);
  ctx.fillText(peak.toLocaleString(), 3, 28);
  ctx.fillText(min.toLocaleString(), HIST_PAD_L, H - 5);
  ctx.textAlign = "center";
  ctx.fillText(Math.round((min + max) / 2).toLocaleString() + " ADU", HIST_PAD_L + plotW / 2, H - 5);
  ctx.textAlign = "right";
  ctx.fillText(max.toLocaleString(), W - HIST_PAD_R, H - 5);
  ctx.textAlign = "left";
}

function setupHistogramInteractions() {
  const c = $("hist");
  const getCanvasX = (e) => {
    const r = c.getBoundingClientRect();
    return ((e.clientX - r.left) / r.width) * c.width;
  };
  const pickMode = (px) => {
    const s = configs[bc];
    if (!s || !s.hist) return null;
    const xLo = histX(s.lo, histState.min, histState.max, c.width);
    const xHi = histX(s.hi, histState.min, histState.max, c.width);
    const dLo = Math.abs(px - xLo);
    const dHi = Math.abs(px - xHi);
    if (dLo <= 10 && dLo <= dHi) return "lo";
    if (dHi <= 10) return "hi";
    if (px > xLo && px < xHi) return "mid";
    return dLo < dHi ? "lo" : "hi";
  };
  c.onpointerdown = (e) => {
    if (!bc || !configs[bc]?.hist) return;
    const px = getCanvasX(e);
    const mode = pickMode(px);
    if (!mode) return;
    c.setPointerCapture(e.pointerId);
    const s = configs[bc];
    histState.dragMode = mode;
    histState.startX = px;
    histState.startLo = s.lo;
    histState.startHi = s.hi;
    histState.lockedDomain = [histState.min, histState.max];
    if (mode === "lo" || mode === "hi") {
      const val = histVal(px, histState.min, histState.max, c.width);
      if (mode === "lo") manual(clamp(val, 0, s.hi - 1), s.hi, true);
      else manual(s.lo, clamp(val, s.lo + 1, 65535), true);
    }
  };
  c.onpointermove = (e) => {
    if (!bc || !configs[bc]?.hist) return;
    const px = getCanvasX(e);
    if (!histState.dragMode) {
      const m = pickMode(px);
      c.style.cursor = m === "mid" ? "grab" : "ew-resize";
      return;
    }
    c.style.cursor = histState.dragMode === "mid" ? "grabbing" : "ew-resize";
    const s = configs[bc];
    const [dMin, dMax] = histState.lockedDomain;
    if (histState.dragMode === "lo") {
      const val = histVal(px, dMin, dMax, c.width);
      manual(clamp(val, 0, s.hi - 1), s.hi, true);
    } else if (histState.dragMode === "hi") {
      const val = histVal(px, dMin, dMax, c.width);
      manual(s.lo, clamp(val, s.lo + 1, 65535), true);
    } else if (histState.dragMode === "mid") {
      const plotW = c.width - HIST_PAD_L - HIST_PAD_R;
      const dVal = Math.round(((px - histState.startX) / plotW) * (dMax - dMin));
      const span = histState.startHi - histState.startLo;
      const newLo = clamp(histState.startLo + dVal, 0, 65535 - span);
      manual(newLo, newLo + span, true);
    }
  };
  const endDrag = () => {
    if (!histState.dragMode) return;
    histState.dragMode = null;
    histState.lockedDomain = null;
    saveChannelPrefs();
    histogram();
  };
  c.onpointerup = endDrag;
  c.onpointercancel = endDrag;
}

function manual(lo, hi, fast = false) {
  lo = Math.round(lo);
  hi = Math.round(hi);
  if (
    !Number.isInteger(lo) ||
    !Number.isInteger(hi) ||
    lo < 0 ||
    hi > 65535 ||
    lo >= hi
  )
    return;
  Object.assign(configs[bc], {
    lo,
    hi,
    auto: false,
    pinned: true,
    pct: 0.35,
    initialized: true,
  });
  if (fast && scene) {
    repaintPixelsOnly();
  } else {
    saveChannelPrefs();
    redraw();
  }
}

function channelControls() {
  $("channels").replaceChildren();
  channels.forEach((ch, i) => {
    const sv = channelPrefs[ch] || {};
    const s = (configs[ch] = {
      on: sv.on !== undefined ? Boolean(sv.on) : i === 0,
      lut: palettes.includes(sv.lut) ? sv.lut : palettes[i % palettes.length],
      lo: Number.isInteger(sv.lo) ? clamp(sv.lo, 0, 65534) : 0,
      hi: Number.isInteger(sv.hi) ? clamp(sv.hi, 1, 65535) : 65535,
      pct: 0.35,
      auto: Boolean(sv.auto),
      pinned: Boolean(sv.pinned) && Number.isInteger(sv.lo) && Number.isInteger(sv.hi) && sv.lo < sv.hi,
      initialized: Boolean(sv.pinned),
    });
    const group = document.createElement("fieldset"),
      toggle = document.createElement("input"),
      sel = document.createElement("select"),
      label = document.createElement("label");
    toggle.type = "checkbox";
    toggle.checked = s.on;
    toggle.onchange = () => {
      s.on = toggle.checked;
      saveChannelPrefs();
      if (!s.on || (scene && scene.overview.planes[ch] && scene.zoom.planes[ch]))
        repaintPixelsOnly();
      else redraw();
    };
    label.append(toggle, ch + " ");
    group.append(label);
    sel.ariaLabel = ch + " LUT";
    options(sel, palettes);
    sel.value = s.lut;
    sel.onchange = () => {
      s.lut = sel.value;
      saveChannelPrefs();
      if (scene) repaintPixelsOnly();
      else redraw();
    };
    group.append(sel);
    button(
      "B&C",
      () => {
        bc = ch;
        $("bc").hidden = false;
        redraw();
      },
      group,
    );
    $("channels").append(group);
  });
}

function controls() {
  loadSavedPrefs();
  // Compact Min / Max numeric inputs under histogram (synced with on-histogram sliders)
  for (const key of ["lo", "hi"]) {
    const label = document.createElement("label");
    label.append(key === "lo" ? "Min" : "Max");
    const input = document.createElement("input");
    input.type = "number";
    input.min = 0;
    input.max = 65535;
    input.id = key + "num";
    input.onchange = () => manual(Number($("lonum").value), Number($("hinum").value));
    label.append(input);
    $("ranges").append(label);
  }
  setupHistogramInteractions();

  $("auto").onclick = () => {
    const s = configs[bc];
    if (!s.hist) return;
    const pct = s.nextPct || 0.35;
    const [lo, hi] = level(s.hist, pct);
    s.nextPct = Math.min(80, pct * 2);
    s.pct = pct;
    manual(lo, hi);
  };
  $("reset").onclick = () => {
    const s = configs[bc];
    if (!s.hist) return;
    s.nextPct = 0.35;
    manual(...level(s.hist, 0));
  };
  $("set").onclick = () =>
    manual(Number($("lonum").value), Number($("hinum").value));
  $("close").onclick = () => {
    bc = null;
    $("bc").hidden = true;
  };
  $("perframe").onchange = (e) => {
    configs[bc].auto = e.target.checked;
    if (e.target.checked) configs[bc].pinned = false;
    saveChannelPrefs();
    redraw();
  };

  // Outline width & label size controls
  $("lineWidth").value = overlayPrefs.lineWidth;
  $("lineWidthVal").textContent = overlayPrefs.lineWidth.toFixed(1);
  $("lineWidth").oninput = () => {
    overlayPrefs.lineWidth = Number($("lineWidth").value);
    $("lineWidthVal").textContent = overlayPrefs.lineWidth.toFixed(1);
    saveOverlayPrefs();
    repaintOverlaysOnly();
  };
  $("labelSize").value = overlayPrefs.labelSize;
  $("labelSizeVal").textContent = String(overlayPrefs.labelSize);
  $("labelSize").oninput = () => {
    overlayPrefs.labelSize = Number($("labelSize").value);
    $("labelSizeVal").textContent = String(overlayPrefs.labelSize);
    saveOverlayPrefs();
    repaintOverlaysOnly();
  };

  for (const n of [1, 2, 4, 8])
    button(n + "×", () => zoom(n), $("zooms")).value = n;
  $("review").onchange = () => {
    document.body.classList.toggle("raw", !$("review").checked);
    if (!$("review").checked) {
      chosen = null;
      editing = false;
      card();
      highlightSelectedEvent();
      notifyExplorerSelection();
    }
    resize();
  };
  $("smooth").onchange = (e) => {
    document.body.classList.toggle("smooth", e.target.checked);
    status();
  };
  for (const id of ["master", "outlines", "ids", "events", "mask"])
    $(id).onchange = redraw;
  $("colourby").onchange = () => {
    fateKey();
    redraw();
  };
  fateKey();
  for (const id of ["type", "checked"]) $(id).onchange = sidebar;
  $("play").onclick = () => play().catch(failure);
  $("prev").onclick = () => {
    stop();
    advance(f - 1).catch(failure);
  };
  $("next").onclick = () => {
    stop();
    advance(f + 1).catch(failure);
  };
  $("frame").oninput = () => {
    stop();
    advance(Number($("frame").value)).catch(failure);
  };
  document.onkeydown = (e) => {
    if (e.target.matches("input,select,textarea") || e.metaKey || e.ctrlKey)
      return;
    const actions = {
      " ": () => play().catch(failure),
      ArrowLeft: () => {
        stop();
        advance(f - 1).catch(failure);
      },
      ArrowRight: () => {
        stop();
        advance(f + 1).catch(failure);
      },
      "[": () => navigate(-1),
      "]": () => navigate(1),
      "+": () => zoom(factor * 2),
      "=": () => zoom(factor * 2),
      "-": () => zoom(factor / 2),
      a: agree,
      A: agree,
      o: () => {
        $("master").checked = !$("master").checked;
        redraw();
      },
      O: () => {
        $("master").checked = !$("master").checked;
        redraw();
      },
      s: () => {
        $("smooth").checked = !$("smooth").checked;
        document.body.classList.toggle("smooth", $("smooth").checked);
        status();
      },
      S: () => {
        $("smooth").checked = !$("smooth").checked;
        document.body.classList.toggle("smooth", $("smooth").checked);
        status();
      },
      Escape: () => {
        bc = null;
        $("bc").hidden = true;
        if ($("fb-backdrop")) $("fb-backdrop").hidden = true;
      },
    };
    if (actions[e.key]) {
      e.preventDefault();
      actions[e.key]();
    }
  };
}
function zoom(next) {
  factor = clamp(next, 1, 8);
  redraw();
}
function interactions(id) {
  const el = $(id),
    whole = id === "overview";
  const coords = (e) => {
    const r = el.getBoundingClientRect();
    return [
      clamp((e.clientX - r.left) / r.width, 0, 1),
      clamp((e.clientY - r.top) / r.height, 0, 1),
    ];
  };
  el.onpointerdown = (e) => {
    if (!scene || e.button) return;
    el.setPointerCapture(e.pointerId);
    const [u, v] = coords(e),
      g = scene.box;
    const within =
      u * width >= g.x &&
      u * width <= g.x + g.n &&
      v * height >= g.y &&
      v * height <= g.y + g.n;
    drag = { u, v, x: g.x + g.n / 2, y: g.y + g.n / 2, n: g.n, moved: false };
    if (whole && !within) {
      drag.x = cx = u * width;
      drag.y = cy = v * height;
      redraw();
    }
  };
  el.onpointermove = (e) => {
    const [u, v] = coords(e);
    pointer = [id, u, v];
    if (drag) {
      const dx = u - drag.u,
        dy = v - drag.v;
      if ((Math.abs(dx) + Math.abs(dy)) * el.clientWidth > 2) drag.moved = true;
      if (drag.moved) {
        cx = clamp(drag.x + dx * (whole ? width : -drag.n), drag.n / 2, width - drag.n / 2);
        cy = clamp(drag.y + dy * (whole ? height : -drag.n), drag.n / 2, height - drag.n / 2);
        redraw();
      }
    }
    status();
  };
  el.onpointerup = (e) => {
    if (drag && !drag.moved) {
      const [u, v] = coords(e);
      if (whole) {
        cx = u * width;
        cy = v * height;
        redraw();
      } else if ($("review").checked && $("master").checked) {
        const g = scene.box,
          i = hit(g.x + u * g.n, g.y + v * g.n, 2 / factor);
        if (i != null) {
          chosen = i;
          editing = false;
          reviewConflict = null;
          card();
          highlightSelectedEvent(true);
          notifyExplorerSelection();
          repaintOverlaysOnly();
        }
      }
    }
    drag = null;
  };
  el.onpointercancel = () => {
    drag = null;
  };
  el.onpointerleave = () => {
    pointer = null;
    status();
  };
  if (!whole)
    el.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        zoom(factor * (e.deltaY < 0 ? 2 : 0.5));
      },
      { passive: false },
    );
}
function sizeFields() {
  for (const id of ["overview", "zoom"]) {
    const el = $(id),
      parent = el.parentElement;
    const aspect = id === "overview" ? width / height : 1;
    const paneWidth = Math.min(parent.clientHeight * aspect, parent.clientWidth);
    el.style.width = Math.max(1, Math.floor(paneWidth)) + "px";
    el.style.height = Math.max(1, Math.floor(paneWidth / aspect)) + "px";
  }
}
function resize() {
  sizeFields();
  redraw();
}
function highlightSelectedEvent(scrollList = false) {
  const list = $("list");
  if (!list) return;
  let active = null;
  for (const btn of list.children) {
    const match = chosen != null && btn.dataset.rec === String(chosen);
    btn.classList.toggle("selected", match);
    if (match) active = btn;
  }
  if (scrollList && active) {
    active.scrollIntoView({ block: "center" });
  }
}
function notifyExplorerSelection() {
  const frame = $("explorer-frame");
  if (!frame || !frame.contentWindow) return;
  const rowId = chosen != null && pos != null ? `${pos}:${chosen}` : null;
  frame.contentWindow.postMessage({ type: "viewer:selected", rowId }, window.location.origin);
}
async function selectPosition(opts = {}) {
  stop();
  abortPendingFetches();
  epoch++;
  pos = $("pos").value;
  const requested = pos;
  meta = null;
  scene = null;
  chosen = null;
  editing = false;
  reviewConflict = null;
  pointer = null;
  $("status").textContent = "Loading Pos" + pos + "…";
  const cached = positions.get(pos);
  const needFresh = !cached || Boolean(cached.review_enabled) || Boolean(opts.freshMeta);
  const m = needFresh ? await get("meta", {}, false, { bypassCache: true }) : cached;
  if (pos !== requested) return;
  positions.set(pos, m);
  meta = m;
  updateReviewHint();
  width = meta.width ?? 2048;
  height = meta.height ?? 2048;
  $("dimensions").textContent = width + " × " + height;
  const names = Object.keys(meta.channels);
  const structure = meta.structure_channel ?? names.find((ch) => ch.toLowerCase() === "phase");
  channels = names.includes(structure) ? [structure, ...names.filter((ch) => ch !== structure)] : names;
  bc = null;
  $("bc").hidden = true;
  for (const ch of Object.keys(configs)) delete configs[ch];
  channelControls();
  f = 0;
  const mf = maxFrame();
  $("frame").max = mf;
  $("ticks").setAttribute("viewBox", `0 0 ${mf + 1} 10`);
  cx = width / 2;
  cy = height / 2;
  factor = 1;
  sizeFields();
  sidebar();
  if (!opts.skipInitialRender) {
    notifyExplorerSelection();
    await render();
  }
}
let focusSeq = 0;
async function focusFounder(req) {
  if (!req || req.pos == null) return;
  const mySeq = ++focusSeq;
  const targetPos = String(req.pos);
  const posSelect = $("pos");
  const hasOption = Array.from(posSelect.options).some((opt) => opt.value === targetPos);
  if (!hasOption) return;
  if (req.scroll !== false) {
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
  if (!$("review").checked) {
    $("review").checked = true;
    document.body.classList.remove("raw");
    sizeFields();
  }
  if (pos !== targetPos || !meta) {
    posSelect.value = targetPos;
    await selectPosition({ skipInitialRender: true });
    if (mySeq !== focusSeq || !meta || pos !== targetPos) return;
  }
  let idx = Number.isInteger(req.recordIndex) ? req.recordIndex : -1;
  if (
    idx < 0 ||
    idx >= meta.records.length ||
    (req.founderId && String(meta.records[idx].founder_id) !== String(req.founderId))
  ) {
    idx = meta.records.findIndex((r) => String(r.founder_id) === String(req.founderId));
  }
  if (idx < 0 || idx >= meta.records.length) return;
  stop();
  const r = record(idx);
  const rawFrame = (req.preferFrame && Number.isFinite(req.eventFrame))
    ? req.eventFrame
    : (when(r) ?? (Number.isFinite(req.eventFrame) ? req.eventFrame : 0));
  f = clamp(Math.round(rawFrame ?? 0), 0, maxFrame());
  chosen = idx;
  editing = false;
  reviewConflict = null;
  factor = Math.max(factor, 4);
  const cachedPt = meta?.anchors?.[f]?.[idx];
  if (cachedPt) {
    [cx, cy] = cachedPt;
  } else {
    const m = meta;
    const id = ++epoch;
    const assigned = await get("a", { f });
    if (mySeq !== focusSeq || meta !== m || id !== epoch) return;
    const pt = anchor(idx, assigned);
    if (pt) [cx, cy] = pt;
  }
  card();
  highlightSelectedEvent(true);
  notifyExplorerSelection();
  await render();
}
function setupExplorerBridge() {
  const jumpBtn = $("to-explorer");
  if (jumpBtn) {
    jumpBtn.onclick = () => {
      $("data-explorer")?.scrollIntoView({ behavior: "smooth", block: "start" });
    };
  }
  window.addEventListener("message", (ev) => {
    const frame = $("explorer-frame");
    if (ev.origin !== window.location.origin || !frame || ev.source !== frame.contentWindow) return;
    const msg = ev.data;
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "explorer:height" && Number.isFinite(msg.height)) {
      frame.style.height = Math.max(700, Math.ceil(msg.height) + 16) + "px";
    } else if (msg.type === "explorer:scroll-top") {
      window.scrollTo({ top: 0, behavior: "smooth" });
    } else if (msg.type === "explorer:focus") {
      focusFounder(msg).catch(failure);
    }
  });
}
function setupFeedbackModal() {
  const btn = $("feedback-btn");
  const backdrop = $("fb-backdrop");
  const form = $("fb-form");
  if (!btn || !backdrop || !form) return;

  const currentExpId = () => {
    const m = BASE_PREFIX.match(/^\/exp\/([^/]+)$/);
    return m ? decodeURIComponent(m[1]) : "";
  };
  const currentFounderId = () => {
    if (chosen != null && meta?.records?.[chosen]?.founder_id != null) {
      return String(meta.records[chosen].founder_id);
    }
    return "";
  };
  const openModal = () => {
    try {
      const saved = localStorage.getItem("nqb_author") || "";
      if (saved && !$("fb-author").value) $("fb-author").value = saved;
    } catch (_) {}
    const parts = [];
    if (meta?.experiment_name) parts.push(meta.experiment_name);
    if (pos != null) parts.push("Pos " + pos);
    parts.push("Frame " + f);
    const fid = currentFounderId();
    if (fid) parts.push("Founder #" + fid);
    $("fb-ctx").textContent = "Context: " + (parts.join(" · ") || "Position viewer");
    $("fb-status").textContent = "";
    $("fb-submit").disabled = false;
    backdrop.hidden = false;
    $("fb-msg").focus();
  };
  const closeModal = () => {
    backdrop.hidden = true;
  };
  btn.onclick = openModal;
  $("fb-close").onclick = closeModal;
  $("fb-cancel").onclick = closeModal;
  backdrop.onclick = (e) => {
    if (e.target === backdrop) closeModal();
  };
  form.onsubmit = async (e) => {
    e.preventDefault();
    const msg = $("fb-msg").value.trim();
    if (!msg) return;
    const author = $("fb-author").value.trim();
    try {
      if (author) localStorage.setItem("nqb_author", author);
    } catch (_) {}
    $("fb-submit").disabled = true;
    $("fb-status").textContent = "Sending…";
    try {
      const fid = currentFounderId();
      const ctx = { pos: pos != null ? String(pos) : "", frame: String(f), page: "position" };
      if (fid) ctx.founder_id = fid;
      const r = await fetch("/hub-api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          author,
          category: $("fb-cat").value,
          message: msg,
          exp_id: currentExpId(),
          exp_name: meta?.experiment_name || "",
          context: ctx,
        }),
      });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw Error(data.error || "HTTP " + r.status);
      $("fb-msg").value = "";
      $("fb-status").textContent = "Sent to Lab Inbox (#" + data.id + ")";
      setTimeout(() => closeModal(), 700);
    } catch (err) {
      $("fb-status").textContent = "Error: " + err.message;
      $("fb-submit").disabled = false;
    }
  };
}
async function init() {
  controls();
  interactions("overview");
  interactions("zoom");
  setupExplorerBridge();
  setupFeedbackModal();
  resize();
  const observer = new ResizeObserver(resize);
  observer.observe($("zoom").parentElement);
  const list = await get("list");
  for (const p of list) {
    const parts = (p.label || ("Pos " + p.pos)).split(" · ");
    for (const value of [p.condition, p.strain]) if (value && !parts.includes(value)) parts.push(value);
    $("pos").add(new Option(parts.join(" · "), p.pos));
  }
  if (!list.length) throw Error("position cache unavailable");
  const qs = new URLSearchParams(window.location.search);
  const urlPos = qs.get("pos");
  const urlFrameRaw = qs.get("f");
  const urlFounder = qs.get("founder");
  const urlFrame = urlFrameRaw != null && urlFrameRaw !== "" && Number.isFinite(Number(urlFrameRaw))
    ? Math.round(Number(urlFrameRaw))
    : null;
  if (urlPos && Array.from($("pos").options).some((opt) => opt.value === urlPos)) {
    $("pos").value = urlPos;
  }
  $("pos").onchange = () => selectPosition().catch(failure);
  if (urlFounder) {
    await focusFounder({
      pos: $("pos").value,
      founderId: urlFounder,
      eventFrame: urlFrame,
      preferFrame: urlFrame != null,
      scroll: false,
    });
  } else {
    await selectPosition({ skipInitialRender: urlFrame != null });
    if (urlFrame != null) {
      f = clamp(urlFrame, 0, maxFrame());
      notifyExplorerSelection();
      await render();
    }
  }
}
init().catch(failure);
