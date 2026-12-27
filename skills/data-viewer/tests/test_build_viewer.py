import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_viewer as bv  # noqa: E402


def toy():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"key": [f"r{i}" for i in range(40)], "grp": ["a", "b"] * 20,
                       "x": rng.normal(size=40), "y": rng.lognormal(size=40)})
    df.loc[3, "y"] = np.nan
    df.loc[5, "grp"] = "</script><!-- odd"
    spec = {"title": "Toy", "id": "key", "label": "row {key}", "color_by": "grp", "filters": ["grp"],
            "notes": "x and y are made up.", "row_meaning": "one toy record",
            "views": [{"name": "y vs x", "x": "x", "y": "y", "y_scale": "log"}],
            "columns": {"grp": {"label": "Group", "kind": "category", "order": ["a", "b"]},
                        "x": {"label": "X (u)"}, "y": {"label": "Y (u)", "scale": "log", "missing": "not measured"}}}
    return df, spec


def scripts(page):
    return [m.group(1) for m in re.finditer(r"<script>(.*?)</script>", page, re.S)]


def test_default_is_one_self_contained_file_without_chat(tmp_path):
    df, spec = toy()
    r = bv.write_viewer(df, spec, tmp_path / "v.html")
    page = (tmp_path / "v.html").read_text(encoding="utf-8")
    assert r["data_file"] is None and not (tmp_path / "v.data.js").exists()
    assert page.startswith("<!doctype html>") and '<meta charset="utf-8">' in page
    assert "AGENT GUIDE" in page and "window.viewer" in page and "y: Y (u) (number) - blank means not measured" in page
    assert "chat-card" not in page and "initChat" not in page and "claude.use" not in page
    # plotly, data, page code: the odd category value cannot close a tag (the guide comment may quote it harmlessly)
    assert re.sub(r"<!--.*?-->", "", page, count=1, flags=re.S).count("</script>") == 3
    assert "plotly" in page and "cdnjs" in page and "<title>Toy</title>" in page
    back, back_spec = bv.read_viewer_data(tmp_path / "v.html")
    assert list(back["_id"]) == list(df.key) and back.grp[5] == "</script><!-- odd"
    assert back.y.isna().sum() == 1 and np.allclose(back.x, df.x, rtol=1e-3)
    assert back_spec["columns"]["grp"]["order"][:2] == ["a", "b"]


def test_data_in_separate_file(tmp_path):
    df, spec = toy()
    r = bv.write_viewer(df, spec, tmp_path / "v.html", data="file")
    assert r["data_file"] == tmp_path / "v.data.js"
    page = (tmp_path / "v.html").read_text(encoding="utf-8")
    assert '<script src="v.data.js"></script>' in page and "viewer-data" not in page.split("<!--DATA-->")[0][-50:]
    assert (tmp_path / "v.data.js").read_text(encoding="utf-8").startswith("window.VIEWER_BUNDLE = {")
    assert len(bv.read_viewer_data(tmp_path / "v.html")[0]) == 40
    # auto switches to a file above the limit, and a later embedded build removes the stale file
    assert bv.write_viewer(df, spec, tmp_path / "w.html", embed_limit_mb=1e-4)["data_file"] is not None
    bv.write_viewer(df, spec, tmp_path / "w.html", data="embed")
    assert not (tmp_path / "w.data.js").exists()


def test_features_are_opt_in(tmp_path):
    df, spec = toy()
    spec["features"] = {"links": [{"name": "Source", "url": "http://h/?id={id}&g={grp}"}], "chat": {"placeholder": "Ask"}}
    bv.write_viewer(df, spec, tmp_path / "v.html")
    page = (tmp_path / "v.html").read_text(encoding="utf-8")
    assert 'viewerModule("links"' in page and 'viewerModule("chat"' in page and 'id="chat-card"' in page
    assert ".chat-log" in page and "Features in this page: links, chat" in page


def test_plotly_inline_from_a_local_copy(tmp_path):
    df, spec = toy()
    fake = tmp_path / "plotly.min.js"
    fake.write_text("window.Plotly={react(){},};", encoding="utf-8")
    bv.write_viewer(df, spec, tmp_path / "v.html", plotly=str(fake))
    page = (tmp_path / "v.html").read_text(encoding="utf-8")
    assert "cdnjs" not in page and "window.Plotly={react(){},};" in page


def test_spec_errors_are_reported_together():
    df, spec = toy()
    spec["filters"] = ["x"]
    spec["views"][0]["x"] = "nope"
    spec["features"] = {"teleport": {}}
    spec["columns"]["missing_col"] = {"label": "M"}
    with pytest.raises(ValueError) as e:
        bv.bundle(df, spec)
    msg = str(e.value)
    for part in ("'missing_col' is not in the table", "'x' is used as a filter", "x 'nope' is not a numeric column", "feature 'teleport'"):
        assert part in msg


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_page_code_parses(tmp_path):
    df, spec = toy()
    spec["features"] = {name: ({} if name != "links" else [{"name": "S", "url": "http://h/{id}"}]) for name in bv.available_modules()}
    df["plate_id"] = "p"
    spec["columns"]["plate_id"] = {"kind": "category", "label": "Plate"}
    spec["filters"].append("plate_id")
    spec["features"]["cfu"] = {"fields": ["plate_id"], "x": "plate_id",
                               "plates": [{"plate_id": "p", "count": 40, "low": 29, "high": 54}]}
    bv.write_viewer(df, spec, tmp_path / "v.html")
    code = scripts((tmp_path / "v.html").read_text(encoding="utf-8"))[-1]
    (tmp_path / "page.js").write_text(code, encoding="utf-8")
    subprocess.run(["node", "--check", str(tmp_path / "page.js")], check=True)


def _chrome():
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        if shutil.which(name):
            return shutil.which(name)
    for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"):
        if Path(p).exists():
            return p
    return None


PROBE = """<script>setTimeout(() => { const o = document.createElement('pre'); o.id = 'probe';
try { showPick(ROWS[0]); o.textContent = JSON.stringify({ svg: !!document.querySelector('#plot .main-svg'),
  within: document.querySelectorAll('#t-within tbody tr').length, links: [...document.querySelectorAll('#pick a')].map(a => a.href),
  groups: window.viewer.summarize({group_by: ['grp'], columns: ['x']}).length });
} catch (e) { o.textContent = 'ERROR ' + e.message; } document.body.appendChild(o); }, 2000);</script>"""


@pytest.mark.skipif(_chrome() is None, reason="no Chrome for a headless render check")
@pytest.mark.parametrize("data", ["embed", "file"])
def test_page_draws_when_opened_from_disk(tmp_path, data):
    """Open the page from file:// as a double-click would: plot, statistics, click card, agent tools."""
    import json
    df, spec = toy()
    spec["features"] = {"links": [{"name": "Source", "url": "http://h/?id={id}"}]}
    bv.write_viewer(df, spec, tmp_path / "v.html", data=data)
    page = tmp_path / "v.html"
    page.write_text(page.read_text(encoding="utf-8").replace("</body>", PROBE + "</body>"), encoding="utf-8")
    try:
        out = subprocess.run([_chrome(), "--headless=new", "--disable-gpu", "--no-sandbox", "--virtual-time-budget=10000", "--dump-dom", page.as_uri()],
                             capture_output=True, text=True, encoding="utf-8", timeout=120).stdout
    except subprocess.TimeoutExpired:
        pytest.skip("Chrome did not finish")
    m = re.search(r'<pre id="probe">(.*?)</pre>', out, re.S)
    if m is None and "did not load" in out:
        pytest.skip("Plotly could not be downloaded (offline)")
    assert m, out[:500]
    got = json.loads(m.group(1))
    assert got["svg"] and got["within"] == 3 and got["groups"] == 3  # a, b and the odd group
    assert got["links"] == ["http://h/?id=r0"]


def test_command_line_build_and_dump(tmp_path):
    df, spec = toy()
    df.to_csv(tmp_path / "t.csv", index=False)
    (tmp_path / "s.json").write_text(__import__("json").dumps(spec), encoding="utf-8")
    bv.main(["build", str(tmp_path / "t.csv"), str(tmp_path / "s.json"), str(tmp_path / "v.html")])
    bv.main(["dump", str(tmp_path / "v.html"), str(tmp_path / "back.csv")])
    assert len(pd.read_csv(tmp_path / "back.csv")) == 40


def test_timeseries_module(tmp_path):
    df, spec = toy()
    df["well"] = [f"w{i % 5}" for i in range(40)]
    df["t_event"] = 2.0
    spec["columns"]["well"] = {"label": "Well", "kind": "category"}
    spec["columns"]["t_event"] = {"label": "Event time (h)"}
    series = {f"w{k}": {"OD": {"t": [0, 1, 2, 3], "v": [0.1, 0.2, 0.4, 0.8]}} for k in range(5)}
    spec["features"] = {"timeseries": {"series": series, "channels": {"OD": {"label": "OD", "scale": "log"}},
                                       "panels": [{"name": "Well OD", "series_col": "well", "events": {"drug": "t_event"}, "x": "drug"}]}}
    bv.write_viewer(df, spec, tmp_path / "t.html")
    page = (tmp_path / "t.html").read_text(encoding="utf-8")
    assert 'id="ts-card"' in page and 'viewerModule("timeseries"' in page and ".ts-row" in page
    assert bv.read_viewer_data(tmp_path / "t.html")[1]["features"]["timeseries"]["series"]["w0"]["OD"]["v"][-1] == 0.8
    bad = copy_spec(spec)
    bad["features"]["timeseries"]["panels"][0].update(series_col="grp", events={"drug": "nope"}, x="later")
    with pytest.raises(ValueError) as e:
        bv.write_viewer(df, bad, tmp_path / "bad.html")
    msg = str(e.value)
    assert "no series for" in msg and "'nope' is not a numeric column" in msg and "neither 'absolute' nor an event" in msg


def test_cdf_module(tmp_path):
    df, spec = toy()
    spec["features"] = {"cdf": {"column": "x", "columns": ["x", "y"], "scale": "linear", "title": "X survival"}}
    bv.write_viewer(df, spec, tmp_path / "c.html")
    page = (tmp_path / "c.html").read_text(encoding="utf-8")
    assert 'id="cdf-card"' in page and 'viewerModule("cdf"' in page and "#cdf-plot" in page
    bad = copy_spec(spec)
    bad["features"]["cdf"].update(column="grp", scale="sqrt")
    with pytest.raises(ValueError) as e:
        bv.write_viewer(df, bad, tmp_path / "bad.html")
    assert "'grp' is not a numeric column" in str(e.value) and "scale must be" in str(e.value)


def _render(page):
    """Run a page in headless Chrome and return the JSON its probe script wrote."""
    import json
    try:
        out = subprocess.run([_chrome(), "--headless=new", "--disable-gpu", "--no-sandbox", "--virtual-time-budget=10000", "--dump-dom", page.as_uri()],
                             capture_output=True, text=True, encoding="utf-8", timeout=120).stdout
    except subprocess.TimeoutExpired:
        pytest.skip("Chrome did not finish")
    m = re.search(r'<pre id="probe">(.*?)</pre>', out, re.S)
    if m is None and "did not load" in out:
        pytest.skip("Plotly could not be downloaded (offline)")
    assert m, out[:500]
    import html
    text = html.unescape(m.group(1))
    assert not text.startswith("ERROR"), text
    return json.loads(text)


SPLIT_PROBE = """<script>setTimeout(() => { const o = document.createElement('pre'); o.id = 'probe';
try { const before = (document.getElementById('cdf-plot').data || []).length;
  window.viewer.set_view({split_by: 'day', split_style: 'style'});
  const tr = document.getElementById('cdf-plot').data;
  document.querySelector('[data-cdf-axis=x][data-cdf-scale=log]').click();
  o.textContent = JSON.stringify({ before, cdf: tr.map(t => t.name.split(' (')[0]), dashes: [...new Set(tr.map(t => t.line.dash))].length,
    within: document.querySelectorAll('#t-within tbody tr').length, xlog: document.getElementById('cdf-plot').layout.xaxis.type,
    view: window.viewer.describe_data().current_view.split_by });
} catch (e) { o.textContent = 'ERROR ' + e.message; } document.body.appendChild(o); }, 2000);</script>"""


@pytest.mark.skipif(_chrome() is None, reason="no Chrome for a headless render check")
def test_split_groups_and_cdf_axes_in_the_browser(tmp_path):
    df, spec = toy()
    df["day"] = ["d1"] * 20 + ["d2"] * 20
    spec["columns"]["day"] = {"label": "Day", "kind": "category", "order": ["d1", "d2"]}
    spec["features"] = {"cdf": {"column": "x"}}
    df["x"] = df["x"].abs() + 0.1
    bv.write_viewer(df, spec, tmp_path / "s.html")
    page = tmp_path / "s.html"
    page.write_text(page.read_text(encoding="utf-8").replace("</body>", SPLIT_PROBE + "</body>"), encoding="utf-8")
    got = _render(page)
    assert got["before"] == 3                      # a, b and the odd group
    # 3 groups x 2 days, minus the empty combination (the odd group's one row is on d1)
    assert len(got["cdf"]) == 5 and "a · d1" in got["cdf"] and "b · d2" in got["cdf"]
    assert got["dashes"] == 2 and got["within"] == 5 and got["xlog"] == "log" and got["view"] == "day"


def test_split_spec_is_checked(tmp_path):
    df, spec = toy()
    spec["split_by"] = "x"
    spec["split_style"] = "hue"
    spec["views"][0]["split_by"] = "nope"
    with pytest.raises(ValueError) as e:
        bv.write_viewer(df, spec, tmp_path / "bad.html")
    msg = str(e.value)
    assert "split_by 'x' is not a category column" in msg and "split_style must be one of" in msg and "split_by 'nope'" in msg


def copy_spec(spec):
    import copy
    return copy.deepcopy(spec)


def test_log_ticks_cover_narrow_ranges():
    page = (Path(bv.WEB) / "core.html").read_text(encoding="utf-8")
    # narrow log ranges fall back to 1-2-5 steps and then to even ticks, so an axis never loses its labels
    assert "for (const m of [1, 2, 5])" in page and "if (inside.length < 3) inside = niceTicks(" in page
    assert 'hook("drawn", sel)' in page and 'hook("picked", r)' in page


def ts_toy():
    """Toy table with curves: wells w0..w4, channels A (rising) and B (constant 2), an event at 1 h."""
    df, spec = toy()
    df["well"] = [f"w{i % 5}" for i in range(40)]
    df["t_event"] = 1.0
    spec["columns"]["well"] = {"label": "Well", "kind": "category"}
    spec["columns"]["t_event"] = {"label": "Event time (h)"}
    t = [0, 1, 2, 3, 4]
    series = {f"w{k}": {"A": {"t": t, "v": [k, k + 1, k + 2, k + 3, k + 4]}, "B": {"t": t, "v": [2, 2, 2, 2, 2]}} for k in range(5)}
    series["w4"]["B"] = {"t": [0, 2, 4], "v": [2, 4, 6]}  # other times: interpolated onto A's
    spec["features"] = {"timeseries": {"series": series, "channels": {"A": {"label": "A"}, "B": {"label": "B"}},
                                       "panels": [{"name": "Wells", "series_col": "well", "events": {"ev": "t_event"}, "channels": ["A", "B"]}]}}
    return df, spec


def test_expression_engine():
    """web/expr.js under node: values, times kept through slicing and math, errors, completions, old definitions."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node")
    out = subprocess.run([node, str(Path(bv.__file__).parent / "tests" / "expr_test.js")], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr + out.stdout


def test_python_knows_the_same_functions_as_the_page():
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node")
    import json
    js = ("const E = require(process.argv[1]); console.log(JSON.stringify({fun: Object.keys(E.FUN), "
          "methods: Object.keys(E.FUN).filter(k => E.FUN[k].method), attrs: Object.keys(E.ATTRS)}))")
    got = json.loads(subprocess.run([node, "-e", js, str(bv.WEB / "expr.js")], capture_output=True, text=True, timeout=60).stdout)
    assert set(got["fun"]) == bv.EXPR_FUNCTIONS and set(got["methods"]) == bv.EXPR_METHODS and set(got["attrs"]) == bv.EXPR_ATTRS


def test_derived_spec_is_checked(tmp_path):
    df, spec = ts_toy()
    spec["derived"] = [{"name": "ratio", "expr": "y / x"}, {"name": "AB", "expr": "A / B"},
                       {"name": "AB_at2", "expr": "AB.loc[2]"}, {"name": "twice", "expr": "2 * AB_at2 + np.log10(abs(ratio))"},
                       {"name": "early", "expr": "max(A[A.t < 2]) + A.mean() - cross(A, 3.5, \"up\")"},
                       {"kind": "metric", "name": "old_at2", "panel": 0, "channel": "AB", "stat": "at", "t": 2},  # old forms still pass
                       {"kind": "column", "name": "old_sq", "expr": "x ^ 2"}]
    bv.write_viewer(df, spec, tmp_path / "ok.html")
    page = (tmp_path / "ok.html").read_text(encoding="utf-8")
    assert "AB_at2 = AB.loc[2]" in page and "add_observable({name, expr})" in page and "const Expr = (() =>" in page
    bad = copy_spec(spec)
    bad["derived"] = [{"name": "x", "expr": "y"}, {"name": "c1", "expr": "grp + nope"}, {"name": "c2", "expr": "foo(y)"},
                      {"name": "c3", "expr": "A $ B"}, {"name": "c4", "expr": "A ^ 2"}, {"name": "c5", "expr": "A.bogus()"},
                      {"name": "c6", "expr": "A.v"}, {"kind": "metric", "name": "m1", "panel": 3, "channel": "A", "stat": "at", "t": 1},
                      {"kind": "metric", "name": "m2", "panel": 0, "channel": "Z", "stat": "cross_up", "x": "later"},
                      {"kind": "ratio", "name": "r"}, {"name": "2bad", "expr": "y"}]
    with pytest.raises(ValueError) as e:
        bv.write_viewer(df, bad, tmp_path / "bad.html")
    msg = str(e.value)
    for part in ("'x': name is already", "grp is a category", "nope is not a numeric column or curve channel", "unknown function foo()",
                 "cannot read '$ B'", "use ** for powers", "no method .bogus()", "unknown attribute .v", "panel 3 is not a timeseries panel",
                 "channel 'Z' is not a channel", "needs a number threshold", "x 'later' is neither", "kind, if given", "'2bad': name must be"):
        assert part in msg, part
    no_ts = copy_spec(spec)
    no_ts.pop("features")
    no_ts["derived"] = [{"kind": "channel", "name": "AB", "expr": "A / B"}]
    with pytest.raises(ValueError, match="needs the timeseries feature"):
        bv.write_viewer(df, no_ts, tmp_path / "bad2.html")
    no_ts["derived"] = [{"name": "AB", "expr": "A / B"}]
    with pytest.raises(ValueError, match="A, B are not a numeric column or curve channel"):
        bv.write_viewer(df, no_ts, tmp_path / "bad3.html")
    assert bv.expression_names("log10(`odd name`) / x ** -2 + min(x, y) + y.max() + np.sqrt(x)") == ["odd name", "x", "y"]


LEGACY_PROBE = """<script>setTimeout(() => { const o = document.createElement('pre'); o.id = 'probe';
try {
  const S2 = (S.features || {}).timeseries, v = window.viewer, out = {};
  out.specRatio = ROWS.slice(0, 3).map(r => r.ratio === null ? null : +(r.ratio / (r.y / r.x)).toFixed(6));
  out.ab4 = S2.series.w4.AB.v;                                    // A / B with B interpolated: [4/2, 5/3, 6/4, 7/5, 8/6]
  out.ab0 = S2.series.w0.AB.v;
  out.at = ROWS.filter(r => r.well === 'w1').map(r => r.AB_at2)[0]; // w1: A=3, B=2 at t=2 -> 1.5
  out.axisHasMetric = [...document.querySelectorAll('#v-y option')].some(op => op.value === 'AB_at2');
  out.panelHasAB = TS.channelsOf(TS.def(0)).includes('AB');
  v.add_observable({kind: 'metric', name: 'rise', panel: 0, channel: 'A', stat: 'cross_up', threshold: 3.5, x: 'ev'});
  out.rise = ROWS.filter(r => r.well === 'w1').map(r => r.rise)[0]; // w1: A = 1,2,3,4,5 -> crosses 3.5 at t=2.5, i.e. 1.5 h after the event
  out.riseNull = ROWS.filter(r => r.well === 'w4').map(r => r.rise)[0]; // w4 starts at 4, already past
  out.maxWin = (v.add_observable({kind: 'metric', name: 'amax', panel: 0, channel: 'A', stat: 'max', t0: 0, t1: 2}), ROWS.find(r => r.well === 'w2').amax); // 4
  out.saved = JSON.parse(localStorage.getItem(STORE + ':derived'));
  localStorage.removeItem(STORE + ':derived');
  o.textContent = JSON.stringify(out);
} catch (e) { o.textContent = 'ERROR ' + e.message + ' ' + e.stack; } document.body.appendChild(o); }, 2000);</script>"""


@pytest.mark.skipif(_chrome() is None, reason="no Chrome for a headless render check")
def test_old_observable_definitions_still_load(tmp_path):
    df, spec = ts_toy()
    spec["derived"] = [{"kind": "column", "name": "ratio", "expr": "y / x"},
                       {"kind": "channel", "name": "AB", "expr": "A / B"},
                       {"kind": "metric", "name": "AB_at2", "panel": 0, "channel": "AB", "stat": "at", "t": 2}]
    bv.write_viewer(df, spec, tmp_path / "d.html")
    page = tmp_path / "d.html"
    page.write_text(page.read_text(encoding="utf-8").replace("</body>", LEGACY_PROBE + "</body>"), encoding="utf-8")
    got = _render(page)
    assert got["specRatio"] == [1, 1, 1]
    assert got["ab4"] == pytest.approx([2, 5 / 3, 1.5, 1.4, 8 / 6]) and got["ab0"] == pytest.approx([0, .5, 1, 1.5, 2])
    assert got["at"] == pytest.approx(1.5) and got["axisHasMetric"] and got["panelHasAB"]
    assert got["rise"] == pytest.approx(1.5) and got["riseNull"] is None and got["maxWin"] == 4
    assert got["saved"] == [{"name": "rise", "expr": "cross(A, 3.5) - t_event"}, {"name": "amax", "expr": "max(A.loc[0:2])"}]  # kept in the new form


OBS_PROBE = """<script>setTimeout(async () => { const o = document.createElement('pre'); o.id = 'probe';
const sleep = ms => new Promise(r => setTimeout(r, ms)), key = (el, k, extra = {}) => el.onkeydown({ key: k, preventDefault() {}, ...extra });
try {
  const S2 = (S.features || {}).timeseries, v = window.viewer, out = {}, w = n => ROWS.find(r => r.well === n);
  v.add_observable({name: 'last', expr: 'A[-1]'}); out.last = w('w1').last;                         // 5
  v.add_observable({name: 'Aw', expr: 'A[1:3] / 2'}); out.awT = S2.series.w1.Aw.t; out.awV = S2.series.w1.Aw.v;   // times 1, 2 kept
  out.awPanel = TS.channelsOf(TS.def(0)).includes('Aw') && !TSC().channels.Aw.perRow;
  v.add_observable({name: 'Ax', expr: 'A * x'});                                                      // reads a row column: one curve per row
  const r0 = ROWS[0]; out.axPerRow = TSC().channels.Ax.perRow; out.ax = TS.seriesOf(r0, "Ax", TS.def(0)).v[2] / (r0.x * S2.series[r0.well].A.v[2]);
  v.add_observable({name: 'rise2', expr: 'cross(A, 3.5) - t_event'}); out.rise2 = w('w1').rise2;     // 1.5
  v.add_observable({name: 'growth', expr: 'gradient(A)'}); out.growth = S2.series.w2.growth.v;         // 1 everywhere
  try { v.add_observable({name: 'bad', expr: 'A ^ 2'}); out.badErr = 'none'; } catch (e) { out.badErr = e.message; }
  try { v.add_observable({name: 'x', expr: 'y'}); out.dupErr = 'none'; } catch (e) { out.dupErr = e.message; }
  // the box: completions, preview, add
  const nameEl = document.getElementById('ob-name'), ex = document.getElementById('ob-expr'), menu = document.getElementById('ob-menu'),
    prev = document.getElementById('ob-preview'), add = document.getElementById('ob-add');
  const type = async s => { ex.value = s; ex.setSelectionRange(s.length, s.length); ex.oninput(); await sleep(250); };
  await type('A'); out.menu = [...menu.querySelectorAll('.ob-n')].map(x => x.textContent).slice(0, 3); out.menuOpen = !menu.hidden;
  key(ex, 'Tab'); await type(ex.value + '.ma'); out.methodMenu = menu.querySelector('.ob-n').textContent; key(ex, 'Enter');
  out.afterAccept = ex.value; await sleep(250); out.preview = prev.textContent; out.previewOk = prev.classList.contains('good');
  nameEl.value = 'amax2'; add.click(); out.amax2 = w('w2').amax2; out.cleared = ex.value === '' && nameEl.value === ''; out.y = state.y;
  await type('A[1:4] ** 2'); out.curvePreview = prev.textContent;
  await type('A ^ 2'); out.errPreview = prev.textContent; out.errMark = prev.querySelector('mark') && prev.querySelector('mark').textContent;
  // edit an observable from its chip, then remove; one another observable uses cannot be removed
  [...document.querySelectorAll('#dv-list .ob-edit')].find(b => b.textContent === 'last').click();
  out.editing = [nameEl.value, ex.value, add.textContent];
  ex.value = 'A[0]'; add.click(); out.edited = w('w1').last;                                         // 1
  v.add_observable({name: 'dep', expr: 'last * 2'});
  try { v.remove_observable({name: 'last'}); out.depErr = 'none'; } catch (e) { out.depErr = e.message; }
  out.chips = [...document.querySelectorAll('#dv-list .ob-edit')].map(b => b.textContent);
  out.saved = JSON.parse(localStorage.getItem(STORE + ':derived')).map(d => d.name);
  out.viewCarries = (viewOf().derived || []).map(d => d.name);
  v.remove_observable({name: 'Aw'}); out.awGone = !('Aw' in S2.series.w1) && !TS.channelsOf(TS.def(0)).includes('Aw');
  TS.choice[0].channel = 'Ax'; TS.draw(); out.drawnPerRow = document.getElementById('ts-plot').data.length;
  localStorage.removeItem(STORE + ':derived');
  o.textContent = JSON.stringify(out);
} catch (e) { o.textContent = 'ERROR ' + e.message + ' ' + e.stack; } document.body.appendChild(o); }, 2000);</script>"""


@pytest.mark.skipif(_chrome() is None, reason="no Chrome for a headless render check")
def test_observables_in_the_browser(tmp_path):
    df, spec = ts_toy()
    bv.write_viewer(df, spec, tmp_path / "o.html")
    page = tmp_path / "o.html"
    page.write_text(page.read_text(encoding="utf-8").replace("</body>", OBS_PROBE + "</body>"), encoding="utf-8")
    got = _render(page)
    assert got["last"] == 5 and got["awT"] == [1, 2] and got["awV"] == [1, 1.5] and got["awPanel"]
    assert got["axPerRow"] and got["ax"] == pytest.approx(1) and got["rise2"] == pytest.approx(1.5) and got["growth"] == [1] * 5
    assert "**" in got["badErr"] and "already used" in got["dupErr"]
    assert got["menu"][0] == "A" and got["menuOpen"] and got["methodMenu"] == "max()" and got["afterAccept"] == "A.max()"
    assert got["previewOk"] and got["preview"].startswith("number per row") and "40 of 40 rows" in got["preview"]
    assert got["amax2"] == 6 and got["cleared"] and got["y"] == "amax2"
    assert got["curvePreview"].startswith("curve · 5 curves · e.g. w0: 3 reads, 1 to 3 h")
    assert "**" in got["errPreview"] and got["errMark"] == "^"
    assert got["editing"] == ["last", "A[-1]", "Update"] and got["edited"] == 1
    assert "dep uses last" in got["depErr"]
    assert got["chips"] == ["last", "Aw", "Ax", "rise2", "growth", "amax2", "dep"]
    assert got["saved"] == got["chips"] and got["viewCarries"] == got["chips"]
    assert got["awGone"] and got["drawnPerRow"] == 40


def test_a_blank_category_is_a_value_of_its_own(tmp_path):
    # A row with no value in a filtered or colour column passed no filter, so it vanished from every plot.
    df, spec = toy()
    df.loc[[7, 8], "grp"] = None
    b = bv.bundle(df, spec)
    assert b["data"]["grp"][7] == bv.NO_VALUE
    assert b["spec"]["columns"]["grp"]["order"][-1] == bv.NO_VALUE
    bv.write_viewer(df, spec, tmp_path / "v.html")
    back, _ = bv.read_viewer_data(tmp_path / "v.html")
    assert back.grp[[7, 8]].isna().all() and back.grp[0] == "a"


# Capture the exact traces sent to Plotly and run its registered callbacks offline.
PLOT_STUB = """
window.Plotly = {react(id, data, layout) {
  const el = document.getElementById(id);
  el.data = data; el.layout = layout;
  el.on = (name, handler) => { el[name] = handler; };
}};
"""


def _probe_page(page, code):
    probe = """<script>
const output = document.createElement('pre'); output.id = 'probe';
try { output.textContent = JSON.stringify((() => {
""" + code + """
})()); } catch(e) { output.textContent = 'ERROR ' + e.stack; }
document.body.appendChild(output);
</script>"""
    page.write_text(page.read_text(encoding="utf-8").replace("</body>", probe + "</body>"), encoding="utf-8")
    return _render(page)


@pytest.mark.skipif(_chrome() is None, reason="no Chrome for a headless render check")
@pytest.mark.parametrize("explorer", [True, False])
def test_view_statistics_and_population_settings_round_trip(tmp_path, explorer):
    import json
    df = pd.DataFrame({"x": range(5), "y": range(5), "group": ["all"] * 5})
    spec = {"title": "Limits", "columns": {"x": {}, "y": {}, "group": {"kind": "category"}}}
    page = tmp_path / "limits.html"
    if explorer:
        template = Path(__file__).parents[3] / "microscopy/position_viewer/web/explorer.html"
        html = template.read_text(encoding="utf-8").replace("<!--PLOTLY-->", "<script>" + PLOT_STUB + "</script>")
        page.write_text(html.replace('loadExplorer("adjudicated");',
                                     "bootViewer(" + json.dumps(bv.bundle(df, spec)) + ");"), encoding="utf-8")
    else:
        stub = tmp_path / "plot.js"
        stub.write_text(PLOT_STUB)
        bv.write_viewer(df, spec, page, plotly=str(stub))
    got = _probe_page(page, """
const v=window.viewer, first=v.set_view({x_limits:[1,3],limfilter:true,fence:2});
const saved=JSON.parse(JSON.stringify(v.describe_data().current_view));
const all=v.set_view({limfilter:false,fence:4});
const restored=v.set_view(saved);
return [first.within[0].n, first.within[0].rho, all.within[0].n, restored.within[0].n,
        document.querySelector('#t-within tbody td:nth-child(2)').textContent,
        document.getElementById('limfilter').checked, document.getElementById('fence').value];
""")
    assert got == [3, None, 5, 3, "3", True, "2"]


def test_serialized_row_ids_and_nullable_numbers():
    df = pd.DataFrame({"key": [1, "1"], "x": pd.Series([1, pd.NA], dtype="Int64")})
    spec = {"id": "key", "columns": {"x": {}}}
    with pytest.raises(ValueError, match="duplicate"):
        bv.bundle(df, spec)
    df["key"] = ["a", "b"]
    assert bv.bundle(df, spec)["data"]["x"] == [1, None]


@pytest.mark.skipif(_chrome() is None, reason="no Chrome for a headless render check")
@pytest.mark.parametrize("derived", [False, True])
def test_numeric_only_with_id_and_i_columns(tmp_path, derived):
    df = pd.DataFrame({"key": list("abcde"), "x": range(5), "y": range(5),
                       "id": range(100001, 100006), "i": range(8, 13)})
    spec = {"title": "Numeric", "id": "key", "columns": {"x": {}, "y": {}},
            "features": {"links": [{"url": "https://example.org/{id}"}], "cdf": {"column": "x"}}}
    if derived:
        spec["derived"] = [{"name": "id", "expr": "100001+x"}, {"name": "i", "expr": "8+x"}]
    else:
        spec["columns"].update(id={}, i={})
    page = tmp_path / "numeric.html"
    stub = tmp_path / "plot.js"
    stub.write_text(PLOT_STUB)
    bv.write_viewer(df, spec, page, plotly=str(stub))
    got = _probe_page(page, """
const v=window.viewer, stats=v.set_view({}), plot=document.getElementById('plot');
const data=plot.data.find(t=>t.customdata && t.customdata.length);
plot.plotly_click({points:[{customdata:data.customdata[1]}]});
const link=document.querySelector('#pick a').href;
const changed=v.remove_points({ids:['b']}).changed;
const kept=v.query_rows({current_view_only:true}).rows.map(r=>r._id);
const cdf=document.getElementById('cdf-plot').data[0].name;
const restored=v.remove_points({ids:['b'],restore:true}).changed;
return [stats.within[0].group,stats.within[0].n,link,changed,kept,cdf,restored,ROWS[1].i,ROWS[1].id];
""")
    assert got == ["All", 5, "https://example.org/b", 1, list("acde"), "All (4)", 1, 9, 100002 if derived else 100000]


@pytest.mark.skipif(_chrome() is None, reason="no Chrome for a headless render check")
def test_series_origins_selection_and_panel_bound_expressions(tmp_path):
    df = pd.DataFrame({"key": list("abcd"), "source": ["s"] * 4, "target": ["t"] * 4,
                       "origin": [None, 1, 2, 2], "factor": [2] * 4, "i": [99] * 4})
    cfg = {"channels": {"OD": {"label": "Signal"}},
           "series": {sid: {"OD": {"t": [1, 2, 3], "v": values}}
                      for sid, values in [("s", [1, 2, 3]), ("t", [4, 5, 6])]},
           "panels": [{"name": col, "series_col": col, "events": {"start": "origin"}, "x": "start"}
                      for col in ("source", "target")]}
    spec = {"id": "key", "title": "Shared series", "features": {"timeseries": cfg},
            "columns": {"factor": {}, "origin": {}, "i": {},
                        "source": {"kind": "category"}, "target": {"kind": "category"}}}
    page = tmp_path / "series.html"
    stub = tmp_path / "plot.js"
    stub.write_text(PLOT_STUB)
    bv.write_viewer(df, spec, page, plotly=str(stub))
    got = _probe_page(page, """
const v=window.viewer, plot=document.getElementById('ts-plot');
const initial=plot.data.filter(t=>t.xaxis==='x').map(t=>[t.meta,t.x]);
showPick(ROWS[3]);
const selected=plot.data.find(t=>t.xaxis==='x' && t.line.width>2);
plot.plotly_click({points:[{data:selected}]});
const identity=picked._id;
v.remove_points({ids:['d']});
const cleared=plot.layout.shapes.length===0 && plot.data.every(t=>t.line.width<2 && t.meta!==3);
v.add_observable({name:'normal',expr:'OD * factor'});
TS.choice[0].channel=TS.choice[1].channel='normal'; TS.draw();
const curves=plot.data.filter(t=>t.meta===1).map(t=>t.y);
let error='';
try { v.add_observable({name:'bad',expr:'max(OD)'}); } catch(e) {error=e.message;}
v.add_observable({name:'at',expr:'interp(2, normal.t, normal)',panel:1});
document.getElementById('ob-panel').value='0';
document.getElementById('ob-name').value='fromSource';
document.getElementById('ob-expr').value='max(OD)';
document.getElementById('ob-add').click();
return [initial,selected.x,identity,cleared,curves,error.includes('panel'),ROWS[1].at,ROWS[1].fromSource];
""")
    assert got == [[[1, [0, 1, 2]], [2, [-1, 0, 1]]], [-1, 0, 1], "d", True,
                   [[2, 4, 6], [8, 10, 12]], True, 10, 3]


@pytest.mark.skipif(_chrome() is None, reason="no Chrome for a headless render check")
def test_plate_tab_and_filtered_counts(tmp_path):
    df, spec = toy()
    df["plate_id"] = ["p1", "p2"] * 20
    spec["columns"]["plate_id"] = {"kind": "category", "label": "Plate", "order": ["p1", "p2", "p3"]}
    spec["filters"].append("plate_id")
    spec["columns"]["other"] = {"kind": "category", "label": "Other"}
    df["other"] = "constant"
    spec["filters"].append("other")
    spec["features"] = {"cdf": {"column": "x"}, "cfu": {
        "fields": ["grp", "plate_id"], "color": "grp", "x": "grp",
        "plates": [{"plate_id": "p1", "grp": "a", "count": 23, "low": 14, "high": 35, "factor": 10},
                   {"plate_id": "p2", "grp": "b", "count": 12, "low": 6, "high": 21, "factor": None},
                   {"plate_id": "p3", "grp": "b", "count": 0, "low": 0, "high": 3.689, "factor": 10}]}}
    page, stub = tmp_path / "cfu.html", tmp_path / "plot.js"
    stub.write_text(PLOT_STUB)
    bv.write_viewer(df, spec, page, plotly=str(stub))
    got = _probe_page(page, """
const get = id => document.getElementById(id), tabs = get('cfu-tabs').children;
const collapsed = !document.querySelector('#filters details').open;
const counts = [get('hist-count').textContent, get('cdf-count').textContent];
const label = get('plot').layout.annotations.some(a => a.text.includes('b (18)'));
tabs[1].click();
const toggle = (id, val) => {get(id).value = val; get(id).onchange();};
get('cfu-log').click();
const points = () => get('cfu-plot').data.flatMap(t => t.y);
const ml = points();
toggle('cfu-unit', 'plate');
const raw = points();
toggle('cfu-x', 'median:x');
const medians = points();
document.querySelector('#filters input[data-val="a"]').click();
tabs[0].click();
return [collapsed,counts,label,ml,raw,medians,get('hist-count').textContent,get('cdf-count').textContent];
""")
    assert got == [True, ["39 paired points. ", "n = 40"], True, [230, 0], [23, 12, 0], [23, 12],
                   "19 paired points. ", "n = 20"]
