// node tests for web/expr.js (run by test_build_viewer.py, or directly: node tests/expr_test.js)
const assert = require("assert");
const E = require("../web/expr.js");
const C = (t, v) => new E.Curve(Float64Array.from(t), Float64Array.from(v));
const close = (a, b, tol = 1e-9) => assert.ok(Math.abs(a - b) <= tol, `${a} != ${b}`);
const arr = c => Array.from(c.v);

// A row: OD read at 0..9 h, GFP at nearly the same times (+30 s), mScarlet on another clock, two numbers.
const t = [...Array(10).keys()];
const row = {
  OD: C(t, t.map(x => 0.01 * Math.exp(0.5 * x))),
  GFP: C(t.map(x => x + 0.008), t.map(x => 100 + 10 * x)),
  red: C([0.5, 2.5, 4.5, 6.5], [10, 30, 50, 70]),
  OD_end: 0.9, missing: NaN, "OD, raw": C(t, t.map(x => x + 1)),
};
const types = n => (n in row ? (row[n] instanceof E.Curve ? "curve" : "number") : null);
const env = n => row[n];
const run = src => { const c = E.compile(src, types); return { type: c.type, v: c.eval(env), names: c.names }; };

// numbers
assert.deepStrictEqual(run("OD_end * 2").v, 1.8);
assert.strictEqual(run("OD_end + missing").v, null);  // missing propagates
assert.strictEqual(run("2 ** 3 ** 2").v, 512);       // right-associative
assert.strictEqual(run("-2 ** 2").v, -4);             // as Python
assert.strictEqual(run("7 // 2 + 7 % 2").v, 4);
assert.strictEqual(run("(OD_end > 0.5) & (OD_end < 1)").v, 1);
assert.strictEqual(run("OD_end > 0.5 and not OD_end > 2").v, 1);
assert.strictEqual(run("max(1, 3, 2)").v, 3);        // Python's max of several
assert.strictEqual(run("np.sqrt(16)").v, 4);

// curves keep their times
let r = run("OD[2:5] / 2");
assert.strictEqual(r.type, "curve"); assert.deepStrictEqual(Array.from(r.v.t), [2, 3, 4]);
close(r.v.v[0], 0.01 * Math.exp(1) / 2);
r = run("OD[::-3]"); assert.deepStrictEqual(Array.from(r.v.t), [9, 6, 3, 0]);
r = run("OD[-1]"); assert.strictEqual(r.type, "number"); close(r.v, 0.01 * Math.exp(4.5));
assert.strictEqual(run("OD[99]").v, null);
r = run("OD[OD.t >= 7]"); assert.deepStrictEqual(Array.from(r.v.t), [7, 8, 9]);
r = run("OD[(OD.t > 2) & (OD.t < 5)]"); assert.deepStrictEqual(Array.from(r.v.t), [3, 4]);
r = run("OD[OD.t > 2 & OD.t < 5]"); assert.deepStrictEqual(Array.from(r.v.t), [3, 4]);   // comparisons bind tighter than & (as SKILL.md says)
r = run("OD.loc[2.5:4]"); assert.deepStrictEqual(Array.from(r.v.t), [3, 4]);
close(run("OD.loc[2.5]").v, (0.01 * Math.exp(1) + 0.01 * Math.exp(1.5)) / 2);
assert.strictEqual(run("OD.loc[20]").v, null);

// curve with curve: paired read by read when the times match within half a spacing, else interpolated
r = run("OD / GFP"); assert.deepStrictEqual(Array.from(r.v.t), t);           // GFP is 30 s off: paired read by read, the left curve's times kept
close(r.v.v[0], 0.01 / 100);
r = run("red - GFP"); assert.deepStrictEqual(Array.from(r.v.t), [0.5, 2.5, 4.5, 6.5]);  // GFP interpolated onto red's times
close(r.v.v[0], 10 - (100 + 10 * (0.5 - 0.008)), 1e-6);
r = run("GFP - red"); assert.ok(Number.isNaN(r.v.v[0]) && !Number.isNaN(r.v.v[1]));  // red is missing before 0.5 h
r = run("`OD, raw` - OD"); assert.strictEqual(r.names.join(), "OD, raw,OD");

// reductions skip missing reads
assert.strictEqual(run("max(GFP - red)").v, run("(GFP - red).max()").v);
close(run("mean(OD[:3])").v, (0.01 + 0.01 * Math.exp(0.5) + 0.01 * Math.exp(1)) / 3);
assert.strictEqual(run("OD.t[argmax(OD)]").v, 9);
close(run("median(GFP)").v, 145);
close(run("std(GFP)").v, Math.sqrt(t.reduce((s, x) => s + (10 * x - 45) ** 2, 0) / 10));
close(run("percentile(GFP, 50)").v, run("quantile(GFP, 0.5)").v);

// calculus
r = run("gradient(log(OD))"); r.v.v.forEach(x => close(x, 0.5, 1e-9));
r = run("diff(GFP)"); assert.strictEqual(r.v.v.length, 9); close(r.v.v[0], 10); close(r.v.t[0], 1.008);
close(run("trapezoid(OD.t)").v, 40.5);
close(run("interp(4.5, OD.t, GFP)").v, 100 + 10 * 4.5, 0.1);
close(run("cross(OD, 0.2)").v, Math.log(20) / 0.5, 0.05);
assert.strictEqual(run("cross(OD, 0.001)").v, null);       // already past at the first read
assert.strictEqual(run('cross(OD, 0.2, "down")').v, null); // never falls to it
assert.strictEqual(run("len(OD[3:])").v, 7);
r = run("where(OD > 0.1, 1, 0)"); assert.deepStrictEqual(arr(r.v), t.map(x => +(0.01 * Math.exp(0.5 * x) > 0.1)));

// Uneven samples, missing neighbours, masks, and inferred observable kinds.
row.quad = C([0, 1, 3], [0, 1, 9]);
row.gaps = C([0, 1, 2, 3, 4], [2, NaN, 6, NaN, 10]);
assert.deepStrictEqual(arr(run("0 < quad < 3").v), [0, 1, 0]);
assert.deepStrictEqual(arr(run("quad[0 < quad <= 1]").v), [1]);
assert.strictEqual(run("2 < 1 < 3").v, 0);
assert.strictEqual(run("interp(1, quad.t, quad)").type, "number");
assert.strictEqual(run("interp(1, quad.t, quad)").v, 1);
assert.strictEqual(run("interp(quad.t, quad.t, quad)").type, "curve");
assert.deepStrictEqual(arr(run("gradient(quad)").v), [1, 2, 4]);
assert.strictEqual(run("quad[::-1].loc[1]").v, 1);
assert.strictEqual(run("quad[::-1].loc[2]").v, 5);
for (const i of [0, 2, 4]) assert.strictEqual(run(`gaps.loc[${i}]`).v, 2 + i * 2);
assert.strictEqual(run("gaps.loc[0.5]").v, null);
for (const step of ["1.5", "1e-20", "0", "1/0", "0/0"]) {
  assert.throws(() => run(`OD[::${step}]`), /finite nonzero integer/);
}

// a row without the curve gets no value
assert.strictEqual(E.compile("max(OD)", types).eval(n => (n === "OD" ? null : row[n])), null);

// errors say where
const bad = (src, re) => assert.throws(() => E.compile(src, types), e => re.test(e.message) && typeof e.pos === "number", src);
bad("OD ^ 2", /\*\*/);
bad("nope + 1", /Unknown name nope/);
bad("frob(OD)", /Unknown function frob/);
bad("OD_end[2]", /Only curves can be indexed/);
bad("diff(OD_end)", /needs a curve/);
bad("OD.foo()", /no method/);
bad("OD.t()", /no method/);
bad("(OD", /Expected "\)"/);
bad("OD[]", /inside \[ \]/);
bad("", /Type an expression/);
assert.throws(() => run("OD[GFP]"), /condition/);

// completion
const cat = [{ name: "OD", type: "curve", label: "OD, background subtracted" }, { name: "OD_raw", type: "curve", label: "OD, raw" },
  { name: "OD_end", type: "number", label: "OD at the end" }, { name: "GFP", type: "curve", label: "GFP" }, { name: "odd name", type: "number", label: "" }];
let c = E.complete("O", 1, cat); assert.deepStrictEqual(c.items.slice(0, 3).map(x => x.name), ["OD", "OD_raw", "OD_end"]); assert.strictEqual(c.from, 0);
c = E.complete("log(OD_r", 8, cat); assert.strictEqual(c.items[0].name, "OD_raw"); assert.strictEqual(c.from, 4);
c = E.complete("back", 4, cat); assert.strictEqual(c.items[0].name, "OD");          // matches the label
c = E.complete("OD.", 3, cat); assert.deepStrictEqual(c.items.slice(0, 2).map(x => x.name), ["t", "loc"]);
c = E.complete("OD.ma", 5, cat); assert.strictEqual(c.items[0].insert, "max()");
c = E.complete("np.grad", 7, cat); assert.strictEqual(c.items[0].name, "gradient");
c = E.complete("odd", 3, cat); assert.strictEqual(c.items[0].insert, "`odd name`");
assert.strictEqual(E.complete("0.5", 3, cat), null);
assert.strictEqual(E.complete("1e", 2, cat), null);
assert.strictEqual(E.complete("", 0, cat), null);
assert.ok(E.complete("", 0, cat, true).items.length > 5);

// old three-kind definitions
assert.deepStrictEqual(E.fromLegacy({ kind: "column", name: "rg", expr: "a ^ 2" }), { name: "rg", expr: "a ** 2" });
assert.deepStrictEqual(E.fromLegacy({ kind: "channel", name: "RG", expr: "red / GFP", scale: "log" }), { name: "RG", expr: "red / GFP", scale: "log" });
const m = (o, ev) => E.fromLegacy({ kind: "metric", name: "m", channel: "OD", ...o }, () => ev).expr;
assert.strictEqual(m({ stat: "at", t: 3 }), "OD.loc[3]");
assert.strictEqual(m({ stat: "max", t0: 2, t1: 5 }), "max(OD.loc[2:5])");
assert.strictEqual(m({ stat: "cross_up", threshold: 0.2, x: "transfer" }, "t_transfer"), "cross(OD, 0.2) - t_transfer");
assert.strictEqual(m({ stat: "t_max", t0: 1, x: "transfer" }, "t_transfer"), "OD.loc[1 + t_transfer:].t[argmax(OD.loc[1 + t_transfer:])] - t_transfer");
for (const o of [{ stat: "at", t: 3 }, { stat: "mean" }, { stat: "cross_down", threshold: 0.1, t1: 8 }, { stat: "t_max" }])
  assert.strictEqual(E.compile(m(o), types).type, "number");
close(run(m({ stat: "cross_up", threshold: 0.2, t0: 1 })).v, Math.log(20) / 0.5, 0.05);

console.log("expr_test: all passed");
