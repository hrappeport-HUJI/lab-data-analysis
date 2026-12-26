// Observable expressions: numpy-like math over numbers and curves, evaluated once per row.
//
// Two kinds of value, decided before anything is computed:
//   number  one value per row (a numeric column, or a reduction such as max(OD)); NaN = missing
//   curve   values with their own times (a curve channel); slicing, masking and math keep each value's time
// Curves combine by time, not by position: two curves read at nearly the same times are paired read by read,
// otherwise the right one is interpolated onto the left one's times (missing outside its range).
// Missing reads are NaN and are skipped by reductions (as numpy's nan-functions do).
// The same file runs in the page and under node (tests): nothing here touches the DOM.
const Expr = (() => {
  class Curve { constructor(t, v, bool = false) { this.t = t; this.v = v; this.bool = bool; } }
  const isC = x => x instanceof Curve;
  const F = n => new Float64Array(n);

  // ---------------------------------------------------------------- curves
  // b's values on a's times: b itself when the times match read by read (within half a read spacing), else interpolated.
  function onTimesOf(a, b) {
    if (a.t === b.t) return b.v;
    const n = a.t.length;
    if (b.t.length === n) {
      let gap = Infinity; for (let j = 1; j < n; j++) gap = Math.min(gap, Math.abs(a.t[j] - a.t[j - 1]) || Infinity);
      const tol = isFinite(gap) ? gap / 2 : 0; let same = true;
      for (let j = 0; j < n && same; j++) same = Math.abs(a.t[j] - b.t[j]) <= tol;
      if (same) return b.v;
    }
    const out = F(n); for (let j = 0; j < n; j++) out[j] = interp1(a.t[j], b.t, b.v); return out;
  }
  // Interpolate on either monotone ordering. Exact samples need no neighbours.
  function interp1(x, xs, ys) {
    const last = xs.length - 1, asc = xs[0] <= xs[last];
    if (!(x >= xs[asc ? 0 : last] && x <= xs[asc ? last : 0])) return NaN;
    let lo = 0, hi = last;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (asc ? xs[m] <= x : xs[m] >= x) lo = m; else hi = m;
    }
    if (x === xs[lo]) return ys[lo];
    if (x === xs[hi]) return ys[hi];
    const a = ys[lo], b = ys[hi], dx = xs[hi] - xs[lo]; return dx ? a + (b - a) * (x - xs[lo]) / dx : a;
  }
  // Elementwise f over any mix of numbers and curves; the first curve sets the times.
  function each(args, f, bool = false) {
    const lead = args.find(isC); if (!lead) return f(...args);
    const cols = args.map(a => isC(a) ? onTimesOf(lead, a) : a), n = lead.t.length, out = F(n), xs = new Array(args.length);
    for (let j = 0; j < n; j++) { for (let k = 0; k < cols.length; k++) xs[k] = typeof cols[k] === "number" ? cols[k] : cols[k][j]; out[j] = f(...xs); }
    return new Curve(lead.t, out, bool);
  }
  const good = c => { const v = []; for (const x of c.v) if (!Number.isNaN(x)) v.push(x); return v; };
  const reduce = g => x => { if (!isC(x)) return g([x].filter(v => !Number.isNaN(v))); return g(good(x)); };
  const sum = v => v.reduce((a, b) => a + b, 0), avg = v => v.length ? sum(v) / v.length : NaN;
  const vmax = v => v.length ? v.reduce((a, b) => (b > a ? b : a)) : NaN, vmin = v => v.length ? v.reduce((a, b) => (b < a ? b : a)) : NaN;
  const quant = (v, q) => { if (!v.length || !(q >= 0 && q <= 1)) return NaN; const s = [...v].sort((a, b) => a - b), p = (s.length - 1) * q, i = Math.floor(p);
    return i + 1 < s.length ? s[i] + (s[i + 1] - s[i]) * (p - i) : s[i]; };
  const variance = v => { if (!v.length) return NaN; const m = avg(v); return sum(v.map(x => (x - m) ** 2)) / v.length; };
  const argIdx = better => x => { if (!isC(x)) return Number.isNaN(x) ? NaN : 0; let b = -1;
    for (let j = 0; j < x.v.length; j++) if (!Number.isNaN(x.v[j]) && (b < 0 || better(x.v[j], x.v[b]))) b = j; return b < 0 ? NaN : b; };
  const truthy = x => !Number.isNaN(x) && x !== 0;
  // Time at which x first reaches th (rising, or falling with dir "down"), interpolated between reads.
  // Already past th at its first read: missing, because the crossing happened before the curve starts.
  function cross(x, th, dir = "up") {
    if (dir !== "up" && dir !== "down") throw new Error('cross(): direction is "up" or "down"');
    const up = dir === "up", idx = []; for (let j = 0; j < x.v.length; j++) if (!Number.isNaN(x.v[j])) idx.push(j);
    for (let k = 0; k < idx.length; k++) { const j = idx[k]; if (up ? x.v[j] < th : x.v[j] > th) continue; if (k === 0) return NaN;
      const i = idx[k - 1]; return x.v[j] === x.v[i] ? x.t[j] : x.t[i] + (th - x.v[i]) * (x.t[j] - x.t[i]) / (x.v[j] - x.v[i]); }
    return NaN;
  }
  const take = (c, idx) => { const t = F(idx.length), v = F(idx.length); idx.forEach((j, k) => { t[k] = c.t[j]; v[k] = c.v[j]; }); return new Curve(t, v, c.bool); };
  // Python slice a:b:s on length n.
  function sliceIdx(n, a, b, s) {
    s = s ?? 1;
    if (!Number.isInteger(s) || s === 0) throw new Error("Slice step must be a finite nonzero integer");
    const fix = (x, d) => { if (x == null) return d; if (!Number.isInteger(x)) throw new Error("Slice bounds are whole numbers (use .loc[from:to] for times)");
      return x < 0 ? Math.max(x + n, s > 0 ? 0 : -1) : Math.min(x, s > 0 ? n : n - 1); };
    const lo = fix(a, s > 0 ? 0 : n - 1), hi = fix(b, s > 0 ? n : -1), out = [];
    for (let j = lo; s > 0 ? j < hi : j > hi; j += s) out.push(j); return out;
  }

  // ---------------------------------------------------------------- functions
  // in: what the arguments may be (N number, C curve, A either, S text); out: the result, "same" = curve if any argument is a curve.
  // Every one may be written np.name(...) as well. One with "method" can also be called as x.name(...).
  const ew = f => (...a) => each(a, f);
  const FUN = {
    abs: { in: "A", out: "same", f: ew(Math.abs), doc: "absolute value" }, absolute: { alias: "abs" },
    sign: { in: "A", out: "same", f: ew(Math.sign), doc: "−1, 0 or 1" },
    sqrt: { in: "A", out: "same", f: ew(Math.sqrt), doc: "square root" }, square: { in: "A", out: "same", f: ew(x => x * x), doc: "x²" },
    exp: { in: "A", out: "same", f: ew(Math.exp), doc: "eˣ" }, exp2: { in: "A", out: "same", f: ew(x => 2 ** x), doc: "2ˣ" },
    expm1: { in: "A", out: "same", f: ew(Math.expm1), doc: "eˣ − 1" },
    log: { in: "A", out: "same", f: ew(Math.log), doc: "natural logarithm (as numpy)" }, ln: { alias: "log" },
    log2: { in: "A", out: "same", f: ew(Math.log2), doc: "base-2 logarithm" }, log10: { in: "A", out: "same", f: ew(Math.log10), doc: "base-10 logarithm" },
    log1p: { in: "A", out: "same", f: ew(Math.log1p), doc: "log(1 + x)" },
    arcsinh: { in: "A", out: "same", f: ew(Math.asinh), doc: "inverse hyperbolic sine (log-like, defined at 0)" }, asinh: { alias: "arcsinh" },
    floor: { in: "A", out: "same", f: ew(Math.floor), doc: "round down" }, ceil: { in: "A", out: "same", f: ew(Math.ceil), doc: "round up" },
    round: { in: "A N?", out: "same", method: true, f: (x, d = 0) => each([x], v => Math.round(v * 10 ** d) / 10 ** d), doc: "round(x, decimals)" },
    isnan: { in: "A", out: "same", f: (x) => each([x], v => +Number.isNaN(v), true), doc: "1 where missing" },
    power: { in: "A A", out: "same", f: ew((a, b) => a ** b), doc: "power(a, b) = a ** b" }, pow: { alias: "power" },
    maximum: { in: "A A", out: "same", f: ew((a, b) => Number.isNaN(a) || Number.isNaN(b) ? NaN : Math.max(a, b)), doc: "elementwise larger of two" },
    minimum: { in: "A A", out: "same", f: ew((a, b) => Number.isNaN(a) || Number.isNaN(b) ? NaN : Math.min(a, b)), doc: "elementwise smaller of two" },
    clip: { in: "A A A", out: "same", method: true, f: ew((x, lo, hi) => Math.min(Math.max(x, lo), hi)), doc: "clip(x, lo, hi)" },
    where: { in: "A A A", out: "same", f: ew((c, a, b) => truthy(c) ? a : b), doc: "where(condition, a, b)" },
    max: { in: "A", out: "N", method: true, f: reduce(vmax), doc: "largest value; max(a, b) = maximum(a, b)" },
    min: { in: "A", out: "N", method: true, f: reduce(vmin), doc: "smallest value; min(a, b) = minimum(a, b)" },
    sum: { in: "A", out: "N", method: true, f: reduce(v => v.length ? sum(v) : NaN), doc: "sum of the values" },
    mean: { in: "A", out: "N", method: true, f: reduce(avg), doc: "mean of the values" },
    median: { in: "A", out: "N", method: true, f: reduce(v => quant(v, 0.5)), doc: "median of the values" },
    std: { in: "A", out: "N", method: true, f: reduce(v => Math.sqrt(variance(v))), doc: "standard deviation (ddof 0, as numpy)" },
    var: { in: "A", out: "N", method: true, f: reduce(variance), doc: "variance (ddof 0)" },
    ptp: { in: "A", out: "N", method: true, f: reduce(v => vmax(v) - vmin(v)), doc: "max − min" },
    quantile: { in: "A N", out: "N", method: true, f: (x, q) => reduce(v => quant(v, q))(x), doc: "quantile(x, q), q in [0, 1]" },
    percentile: { in: "A N", out: "N", method: true, f: (x, q) => reduce(v => quant(v, q / 100))(x), doc: "percentile(x, p), p in [0, 100]" },
    argmax: { in: "A", out: "N", method: true, f: argIdx((a, b) => a > b), doc: "read index of the largest value: OD.t[argmax(OD)] is its time" },
    argmin: { in: "A", out: "N", method: true, f: argIdx((a, b) => a < b), doc: "read index of the smallest value" },
    any: { in: "A", out: "N", method: true, f: x => isC(x) ? +x.v.some(truthy) : +truthy(x), doc: "1 if any value is true" },
    all: { in: "A", out: "N", method: true, f: x => isC(x) ? +good(x).every(truthy) : +truthy(x), doc: "1 if every value is true" },
    count_nonzero: { in: "A", out: "N", f: x => isC(x) ? x.v.filter(truthy).length : +truthy(x), doc: "number of true / non-zero values" },
    len: { in: "C", out: "N", f: x => x.v.length, doc: "number of reads" },
    diff: { in: "C", out: "C", method: true, f: x => { const n = Math.max(0, x.v.length - 1), v = F(n); for (let j = 0; j < n; j++) v[j] = x.v[j + 1] - x.v[j];
      return new Curve(x.t.slice(1), v); }, doc: "difference to the previous read (times of the later read)" },
    gradient: { in: "C", out: "C", method: true, f: x => { const { t, v } = x, n = v.length, out = F(n);
      const slope = j => (v[j + 1] - v[j]) / (t[j + 1] - t[j]);
      if (n) out[0] = n > 1 ? slope(0) : NaN;
      if (n > 1) out[n - 1] = slope(n - 2);
      for (let j = 1; j < n - 1; j++) {
        const left = t[j] - t[j - 1], right = t[j + 1] - t[j];
        out[j] = (right * slope(j - 1) + left * slope(j)) / (left + right);
      }
      return new Curve(t, out); }, doc: "derivative over time: gradient(log(OD)) is the growth rate" },
    cumsum: { in: "C", out: "C", method: true, f: x => { let s = 0; const v = x.v.map(y => Number.isNaN(y) ? s : (s += y)); return new Curve(x.t, v); }, doc: "running sum (missing reads add 0)" },
    trapezoid: { in: "C", out: "N", f: x => { let s = 0, any = false; for (let j = 1; j < x.v.length; j++) { const d = (x.v[j] + x.v[j - 1]) / 2 * (x.t[j] - x.t[j - 1]);
      if (!Number.isNaN(d)) { s += d; any = true; } } return any ? s : NaN; }, doc: "area under the curve over time" }, trapz: { alias: "trapezoid" },
    interp: { in: "A C C", out: "first", f: (x, xp, fp) => { const fv = onTimesOf(xp, fp); return each([x], v => interp1(v, xp.v, fv)); }, doc: "interp(x, xp, fp), as numpy: interp(5, OD.t, OD) is OD at 5 h" },
    cross: { in: "C N S?", out: "N", f: cross, doc: 'cross(x, level) = first time x rises to level; cross(x, level, "down") falls to it' },
  };
  for (const [k, d] of Object.entries(FUN)) if (d.alias) FUN[k] = { ...FUN[d.alias], doc: `same as ${d.alias}` };
  const ATTRS = { t: "the read times, as a curve (OD.t)", loc: "select by time: .loc[2:8] keeps reads from 2 to 8 h, .loc[5] is the value at 5 h" };

  // ---------------------------------------------------------------- tokens
  const TOK = /\s*(?:(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|`([^`]*)`|"([^"]*)"|'([^']*)'|(\*\*|\/\/|<=|>=|==|!=|[-+*\/%()[\],:.<>&|~^]))/y;
  const WORD_OPS = { and: "&", or: "|", not: "~" };
  function tokenize(src) {
    const toks = []; let pos = 0;
    while (pos < src.length) {
      TOK.lastIndex = pos; const m = TOK.exec(src);
      if (!m) { if (/^\s*$/.test(src.slice(pos))) break; const at = pos + src.slice(pos).search(/\S/); throw err(`Cannot read "${src.slice(at, at + 12)}"`, at); }
      const at = pos + m[0].search(/\S/); pos = TOK.lastIndex;
      if (m[1]) toks.push({ k: "num", v: +m[1], p: at });
      else if (m[2] && WORD_OPS[m[2]]) toks.push({ k: "op", v: WORD_OPS[m[2]], p: at });
      else if (m[2] === "True" || m[2] === "False") toks.push({ k: "num", v: +(m[2] === "True"), p: at });
      else if (m[2] || m[3] != null) toks.push({ k: "name", v: m[2] || m[3], p: at, quoted: m[3] != null });
      else if (m[4] != null || m[5] != null) toks.push({ k: "str", v: m[4] ?? m[5], p: at });
      else toks.push({ k: "op", v: m[6], p: at });
    }
    return toks;
  }
  function err(msg, pos) { const e = new Error(msg); e.pos = pos; return e; }

  // ---------------------------------------------------------------- compile
  // compile(src, typeOf): typeOf(name) is "number", "curve" or falsy for unknown names.
  // Returns {type, names, eval(get)}: get(name) gives the row's number (NaN if missing) or Curve (null if the row has none).
  // eval gives a finite number or null, or a Curve (its missing reads NaN) or null.
  function compile(src, typeOf) {
    src = String(src ?? ""); const toks = tokenize(src); if (!toks.length) throw err("Type an expression", 0);
    let i = 0; const used = new Set();
    const peek = (o = 0) => toks[i + o], at = () => (toks[i] || { p: src.length }).p;
    const isOp = (...v) => peek() && peek().k === "op" && v.includes(peek().v);
    const eat = v => { if (!isOp(v)) throw err(`Expected "${v}"${peek() ? ` before "${peek().v}"` : " at the end"}`, at()); i++; };
    const node = (type, f) => ({ type, f });
    const num = n => { if (n.type === "string") throw err("Text is only for options such as \"down\"", at()); return n; };
    // Missing curve anywhere -> missing result (signalled by returning null).
    const lift = (args, g) => env => { const v = args.map(a => a.f(env)); return v.some(x => x === null) ? null : g(...v); };
    const binType = (a, b) => (a.type === "curve" || b.type === "curve") ? "curve" : "number";
    const bin = (a, b, f, bool) => node(binType(num(a), num(b)), lift([a, b], (x, y) => each([x, y], f, bool)));

    const or = () => { let a = and(); while (isOp("|")) { i++; const b = and(); a = bin(a, b, (x, y) => +(truthy(x) || truthy(y)), true); } return a; };
    const and = () => { let a = not(); while (isOp("&")) { i++; const b = not(); a = bin(a, b, (x, y) => +(truthy(x) && truthy(y)), true); } return a; };
    const not = () => { if (isOp("~")) { i++; const a = num(not()); return node(a.type, lift([a], x => each([x], v => +!truthy(v), true))); } return cmp(); };
    const CMP = { "<": (x, y) => +(x < y), "<=": (x, y) => +(x <= y), ">": (x, y) => +(x > y), ">=": (x, y) => +(x >= y), "==": (x, y) => +(x === y), "!=": (x, y) => +(x !== y) };
    const cmp = () => {
      const first = add();
      if (!isOp(...Object.keys(CMP))) return first;
      const operands = [num(first)], tests = [];
      while (isOp(...Object.keys(CMP))) {
        tests.push(CMP[toks[i++].v]);
        operands.push(num(add()));
      }
      const type = operands.some(a => a.type === "curve") ? "curve" : "number";
      return node(type, lift(operands, (...args) =>
        each(args, (...vals) => +tests.every((test, j) => test(vals[j], vals[j + 1])), true)));
    };
    const add = () => { let a = mul(); while (isOp("+", "-")) { const o = toks[i++].v, b = mul(); a = bin(a, b, o === "+" ? (x, y) => x + y : (x, y) => x - y); } return a; };
    const MUL = { "*": (x, y) => x * y, "/": (x, y) => x / y, "//": (x, y) => Math.floor(x / y), "%": (x, y) => x - y * Math.floor(x / y) };
    const mul = () => { let a = unary(); while (isOp(...Object.keys(MUL))) { const o = toks[i++].v, b = unary(); a = bin(a, b, MUL[o]); } return a; };
    const unary = () => { if (isOp("-", "+")) { const o = toks[i++].v, a = num(unary()); return o === "+" ? a : node(a.type, lift([a], x => each([x], v => -v))); } return power(); };
    const power = () => { const a = postfix(atom()); if (isOp("^")) throw err('Use ** for powers (^ is not a power in numpy)', at());
      if (isOp("**")) { i++; return bin(a, unary(), (x, y) => x ** y); } return a; };

    const args = () => { const out = []; if (!isOp(")")) { out.push(or()); while (isOp(",")) { i++; out.push(or()); } } eat(")"); return out; };
    function call(name, list, pos) {
      const d = FUN[name]; if (!d) throw err(`Unknown function ${name}(); see the list under "Syntax"`, pos);
      if ((name === "max" || name === "min") && list.length >= 2) {  // Python's max(a, b, ...): elementwise
        const pair = name === "max" ? "maximum" : "minimum"; return list.slice(1).reduce((acc, b) => call(pair, [acc, b], pos), list[0]); }
      const spec = d.in.split(" "), need = spec.filter(s => !s.endsWith("?")).length;
      if (list.length < need || list.length > spec.length) throw err(`${name}() takes ${need === spec.length ? need : `${need} to ${spec.length}`} argument${spec.length > 1 ? "s" : ""}`, pos);
      list.forEach((a, k) => { const want = spec[k].replace("?", "");
        if (want === "S" ? a.type !== "string" : a.type === "string") throw err(`${name}(): argument ${k + 1} should be ${want === "S" ? "text in quotes" : "a number or curve"}`, pos);
        if (want === "C" && a.type !== "curve") throw err(`${name}() needs a curve${k ? ` as argument ${k + 1}` : ""}`, pos);
        if (want === "N" && a.type !== "number") throw err(`${name}(): argument ${k + 1} should be a number`, pos); });
      const type = d.out === "first" ? list[0].type : d.out === "same" ? (list.some(a => a.type === "curve") ? "curve" : "number") : d.out === "C" ? "curve" : "number";
      return node(type, lift(list, d.f));
    }
    function atom() {
      const t = toks[i++]; if (!t) throw err("The expression ends too early", src.length);
      if (t.k === "num") return node("number", () => t.v);
      if (t.k === "str") return node("string", () => t.v);
      if (t.k === "op" && t.v === "(") { const a = or(); eat(")"); return a; }
      if (t.k === "name") {
        if (!t.quoted && (t.v === "np" || t.v === "numpy") && isOp(".")) {  // np.log(...)
          i++; const f = toks[i++]; if (!f || f.k !== "name") throw err("Expected a function after np.", at()); if (!isOp("(")) throw err(`Expected "(" after np.${f.v}`, at());
          i++; return call(f.v, args(), f.p);
        }
        if (!t.quoted && isOp("(")) { i++; return call(t.v, args(), t.p); }
        const type = typeOf(t.v);
        if (!type) throw err(`Unknown name ${t.v}${t.quoted || /^[A-Za-z_]\w*$/.test(t.v) ? "" : " (a name with other characters goes in `backticks`)"}`, t.p);
        used.add(t.v); return node(type, env => { const v = env(t.v); return v === undefined ? null : v; });
      }
      throw err(`Unexpected "${t.v}"`, t.p);
    }
    // a[...], a.t, a.loc[...], a.max(...)
    function postfix(a) {
      for (;;) {
        if (isOp("[")) { const p = at(); i++; a = index(a, p); continue; }
        if (isOp(".")) {
          const p = at(); i++; const m = toks[i++]; if (!m || m.k !== "name") throw err("Expected a name after .", p);
          if (m.v === "t" && !isOp("(")) { if (a.type !== "curve") throw err(".t needs a curve", m.p); const b = a; a = node("curve", lift([b], c => new Curve(c.t, Float64Array.from(c.t)))); continue; }
          if (m.v === "loc" && !isOp("(")) { if (a.type !== "curve") throw err(".loc needs a curve", m.p); if (!isOp("[")) throw err('Expected "[" after .loc', at()); i++; a = loc(a); continue; }
          if (isOp("(")) { i++; const d = FUN[m.v]; if (!d || !d.method) throw err(`Curves have no method .${m.v}(); methods: ${Object.keys(FUN).filter(k => FUN[k].method).join(", ")}`, m.p);
            a = call(m.v, [a, ...args()], m.p); continue; }
          throw err(`Unknown attribute .${m.v}; curves have .t and .loc`, m.p);
        }
        return a;
      }
    }
    // Inside [...]: an index, a slice a:b:s, or a mask (a curve of true/false).
    function sliceParts() {
      const part = () => (isOp(":", "]") ? null : num(or()));
      const a = part(); if (!isOp(":")) { if (!a) throw err("Put an index, a slice a:b or a condition inside [ ]", at()); eat("]"); return { single: a }; }
      i++; const b = part(); let s = null; if (isOp(":")) { i++; s = part(); } eat("]"); return { a, b, s };
    }
    function index(a, p) {
      if (a.type !== "curve") throw err("Only curves can be indexed", p);
      const sp = sliceParts();
      if (sp.single) {
        const k = sp.single;
        if (k.type === "curve") return node("curve", lift([a, k], (c, m) => { if (!m.bool) throw new Error("Index a curve with a condition such as OD[OD.t > 5], or a whole number");
          const mv = onTimesOf(c, m), idx = []; for (let j = 0; j < mv.length; j++) if (mv[j] === 1) idx.push(j); return take(c, idx); }));
        return node("number", lift([a, k], (c, j) => { if (!Number.isInteger(j)) return NaN; const n = c.v.length, q = j < 0 ? j + n : j; return q >= 0 && q < n ? c.v[q] : NaN; }));
      }
      const parts = [sp.a, sp.b, sp.s];
      return node("curve", env => { const c = a.f(env); if (c === null) return null; const [x, y, s] = parts.map(q => q ? q.f(env) : null);
        if ([x, y].some(v => v !== null && Number.isNaN(v))) return null; return take(c, sliceIdx(c.v.length, x, y, s)); });
    }
    function loc(a) {
      const sp = sliceParts();
      if (sp.single) return node("number", lift([a, sp.single], (c, x) => interp1(x, c.t, c.v)));
      if (sp.s) throw err(".loc[from:to] takes no step", at());
      const lo = sp.a, hi = sp.b;
      return node("curve", env => { const c = a.f(env); if (c === null) return null; const x = lo ? lo.f(env) : -Infinity, y = hi ? hi.f(env) : Infinity;
        if (x === null || y === null || Number.isNaN(x) || Number.isNaN(y)) return null;
        const idx = []; for (let j = 0; j < c.t.length; j++) if (c.t[j] >= x && c.t[j] <= y) idx.push(j); return take(c, idx); });
    }

    const root = or(); if (i < toks.length) throw err(`Unexpected "${toks[i].v}"`, toks[i].p);
    if (root.type === "string") throw err("The result is text, not a number or curve", 0);
    return { type: root.type, names: [...used], eval(env) {
      const v = root.f(env); if (v === null) return null; if (isC(v)) return v; return Number.isFinite(v) ? v : null; } };
  }

  // ---------------------------------------------------------------- completion
  // Suggestions for the text before the caret. catalog: [{name, type: "number" | "curve", label}].
  // Returns {from, to, items: [{insert, caret, name, kind, detail}]} or null.
  const needsTicks = n => !/^[A-Za-z_][A-Za-z0-9_]*$/.test(n);
  function complete(src, caret, catalog, force = false) {
    const before = src.slice(0, caret), m = /`[^`]*$|[A-Za-z_][A-Za-z0-9_]*$/.exec(before), word = m ? m[0] : "", from = caret - word.length;
    let to = caret; const after = /^[A-Za-z0-9_]*`?/.exec(src.slice(caret))[0]; to += after.length;
    const dot = before.slice(0, from).match(/(\b[A-Za-z_][A-Za-z0-9_]*|`[^`]*`|[\])])\s*\.\s*$/);
    const q = word.replace(/^`/, "").toLowerCase();
    if (!dot && !word && !force) return null;
    if (word && !word.startsWith("`") && /[0-9.]$/.test(before.slice(0, from)) && !dot) return null;
    let items = [];
    const fnItem = k => ({ insert: k + "()", caret: k.length + 1, name: k, kind: "function", detail: FUN[k].doc });
    if (dot && /^(np|numpy)$/.test(dot[1])) items = Object.keys(FUN).map(fnItem);
    else if (dot) items = [{ insert: "t", caret: 1, name: "t", kind: "attribute", detail: ATTRS.t }, { insert: "loc[]", caret: 4, name: "loc", kind: "attribute", detail: ATTRS.loc },
      ...Object.keys(FUN).filter(k => FUN[k].method && !FUN[k].doc.startsWith("same as")).map(k => ({ ...fnItem(k), insert: k + "()" }))];
    else {
      items = catalog.map(c => ({ insert: needsTicks(c.name) ? "`" + c.name + "`" : c.name, caret: null, name: c.name, kind: c.type, detail: c.label && c.label !== c.name ? c.label : "" }));
      if (!word.startsWith("`")) items.push(...Object.keys(FUN).filter(k => !FUN[k].doc.startsWith("same as")).map(fnItem));
    }
    const score = it => { const n = it.name.toLowerCase(), d = (it.detail || "").toLowerCase();
      if (!q) return 3; if (n === q) return 0; if (n.startsWith(q)) return 1; if (n.includes(q)) return 2; if (d.includes(q)) return 4; return -1; };
    items = items.map((it, k) => ({ it, s: score(it), k })).filter(x => x.s >= 0).sort((a, b) => a.s - b.s || a.k - b.k).map(x => x.it);
    if (!items.length || (items.length === 1 && items[0].name === word && !dot)) return null;
    return { from, to, items: items.slice(0, 40) };
  }

  // ---------------------------------------------------------------- old definitions
  // Pages and browsers keep observables from the earlier three-kind box; turn each into an expression.
  function fromLegacy(d, panelEvents = () => null) {
    if (!d.kind || d.kind === "expr") return d;
    const keep = { name: d.name, ...(d.label ? { label: d.label } : {}), ...(d.scale ? { scale: d.scale } : {}) };
    if (d.kind === "column" || d.kind === "channel") return { ...keep, expr: String(d.expr ?? "").replace(/\^/g, "**") };
    if (d.kind !== "metric") throw new Error(`Unknown kind "${d.kind}"`);
    const ref = n => needsTicks(n) ? "`" + n + "`" : n, ch = ref(d.channel);
    const ev = d.x && d.x !== "absolute" ? panelEvents(d) : null; if (d.x && d.x !== "absolute" && !ev) throw new Error(`Unknown event ${d.x}`);
    const sh = ev ? ` + ${ref(ev)}` : "", back = ev ? ` - ${ref(ev)}` : "", has = v => v != null && v !== "" && Number.isFinite(+v);
    const win = has(d.t0) || has(d.t1) ? `${ch}.loc[${has(d.t0) ? `${+d.t0}${sh}` : ""}:${has(d.t1) ? `${+d.t1}${sh}` : ""}]` : ch;
    const expr = { at: `${ch}.loc[${+d.t}${sh}]`, max: `max(${win})`, min: `min(${win})`, mean: `mean(${win})`,
      t_max: `${win}.t[argmax(${win})]${back}`, cross_up: `cross(${win}, ${+d.threshold})${back}`, cross_down: `cross(${win}, ${+d.threshold}, "down")${back}` }[d.stat];
    if (!expr) throw new Error(`Unknown stat ${d.stat}`);
    return { ...keep, expr };
  }

  return { compile, complete, fromLegacy, Curve, FUN, ATTRS, interp1 };
})();
if (typeof module !== "undefined") module.exports = Expr;
