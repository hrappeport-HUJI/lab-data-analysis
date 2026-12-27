"""Build a data-viewer page from a table: one HTML file you can double-click on any computer.

    from build_viewer import write_viewer
    write_viewer(df, spec, "out.html")                       # defaults: data embedded, no chat, Plotly from CDN
    write_viewer(df, spec, "out.html", data="file")          # data in out.data.js next to the page
    write_viewer(df, spec, "out.html", plotly="inline")      # works offline too (+3.5 MB)

Command line (no Python code needed):
    python build_viewer.py build table.csv spec.json out.html [--data auto|embed|file] [--plotly cdn|inline]
    python build_viewer.py dump page.html table.csv          # get the table back out of a page

The spec says how to show the table; every key but `columns` is optional:

    spec = {
      "title": "Short name", "subtitle": "one line",
      "notes": "definitions shown on the page and given to agents and the chat",
      "row_meaning": "what one row is",
      "id": "key",                         # unique row id column (default: row number)
      "label": "P{pos} · founder {num}",   # hover / card label, {column} placeholders
      "color_by": "strain",                # default colour column (a category column)
      "split_by": "day",                   # optional second grouping: each colour group split by this category
      "split_style": "shade",              # how the split groups differ: shade (of the colour), style (marker/dash/pattern), color
      "filters": ["strain", "group"],      # category columns offered as checkbox filters
      "hover": ["group"],                  # extra columns in the hover text
      "hollow_when": {"column": "lag_source", "values": ["not divided"]},   # drawn as hollow markers
      "ring_when":   {"column": "lag_source", "values": ["estimated"]},     # drawn with a ring
      "views": [{"name": "...", "x": "a", "y": "b", "x_scale": "log", "color_by": "strain", "split_by": "day", "split_style": "style",
                 "filters": {"strain": ["KLY"]}}],
      "derived": [                         # observables computed in the page (SKILL.md, "Observables"); the viewer can add more
        {"name": "ratio", "expr": "a / b"},                  # a number per row: a numeric column
        {"name": "RG", "expr": "red / green"},               # a curve (needs timeseries): a curve channel
        {"name": "t02", "expr": "cross(OD, 0.2)"},           # a number read off each row's curve
      ],
      "features": {                        # optional modules, see SKILL.md; leave out for none
        "links": [{"name": "Open in review viewer", "url": "http://host:8891/?founder={id}"}],
        "chat": {"placeholder": "an example question"},
        "cdf": {"column": "a", "scale": "log", "x_scale": "linear", "title": "..."},
      },
      "columns": {
        "a":      {"label": "A (unit)", "kind": "number", "scale": "log", "zone": 10, "short": "A",
                   "description": "...", "never_outlier": False, "missing": "what a blank means"},
        "strain": {"label": "Strain", "kind": "category", "order": [...], "colors": {"KLY": "#1f6fd1"}},
      },
    }
Columns not in spec["columns"] are left out. Numbers are rounded to 4 significant digits.
"""
import argparse
import copy
import json
import math
import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
WEB = HERE / "web"
MODULES = WEB / "modules"
PLOTLY_VERSION = "2.27.0"
PLOTLY_URL = f"https://cdnjs.cloudflare.com/ajax/libs/plotly.js/{PLOTLY_VERSION}/plotly.min.js"
EMBED_LIMIT_MB = 5
SPLIT_STYLES = ("shade", "style", "color")  # how groups split by a second category differ  # data="auto": embed below this, separate .data.js file above


def available_modules():
    return sorted(p.stem for p in MODULES.glob("*.js"))


# ---------------------------------------------------------------- spec + data
def check_spec(df, spec):
    """Raise ValueError naming every problem, so a bad spec fails at build time, not in the browser."""
    cols, errs = spec.get("columns") or {}, []
    if not cols:
        errs.append("spec['columns'] is empty")
    for name, meta in cols.items():
        if name in {"_id", "_i"}:
            errs.append(f"column {name!r} is reserved for row metadata")
        if name not in df.columns:
            errs.append(f"column {name!r} is not in the table")
        if meta.get("kind", "number") not in ("number", "category"):
            errs.append(f"column {name!r}: kind must be 'number' or 'category'")
    cats = {k for k, m in cols.items() if m.get("kind") == "category"}
    nums = set(cols) - cats
    if spec.get("id") and spec["id"] not in df.columns:
        errs.append(f"id column {spec['id']!r} is not in the table")
    elif spec.get("id") and df[spec["id"]].map(str).duplicated().any():
        errs.append(f"id column {spec['id']!r} has duplicate values")
    if not nums:
        errs.append("at least one numeric column is needed for the axes")
    for k in spec.get("filters", []) + ([spec["color_by"]] if spec.get("color_by") else []):
        if k not in cats:
            errs.append(f"{k!r} is used as a filter or colour but is not a category column")
    if spec.get("split_by") and spec["split_by"] not in cats:
        errs.append(f"split_by {spec['split_by']!r} is not a category column")
    if spec.get("split_style", "shade") not in SPLIT_STYLES:
        errs.append(f"split_style must be one of {', '.join(SPLIT_STYLES)}")
    for rule in ("hollow_when", "ring_when"):
        if spec.get(rule) and spec[rule].get("column") not in cols:
            errs.append(f"{rule}: column {spec[rule].get('column')!r} is not in spec['columns']")
    for v in spec.get("views", []):
        for axis in ("x", "y"):
            if v.get(axis) and v[axis] not in nums:
                errs.append(f"view {v.get('name')!r}: {axis} {v[axis]!r} is not a numeric column")
        if v.get("color_by") and v["color_by"] not in cats:
            errs.append(f"view {v.get('name')!r}: color_by {v['color_by']!r} is not a category column")
        if v.get("split_by") and v["split_by"] not in cats:
            errs.append(f"view {v.get('name')!r}: split_by {v['split_by']!r} is not a category column")
        if v.get("split_style", "shade") not in SPLIT_STYLES:
            errs.append(f"view {v.get('name')!r}: split_style must be one of {', '.join(SPLIT_STYLES)}")
        for c in (v.get("filters") or {}):
            if c not in spec.get("filters", []):
                errs.append(f"view {v.get('name')!r}: filter {c!r} is not in spec['filters']")
    for name in (spec.get("features") or {}):
        if name not in available_modules():
            errs.append(f"feature {name!r} does not exist; available: {', '.join(available_modules())}")
    ts = (spec.get("features") or {}).get("timeseries")
    if ts is not None:
        series, channels = ts.get("series") or {}, ts.get("channels") or {}
        for k, pnl in enumerate(ts.get("panels") or []):
            name = pnl.get("name", k)
            if pnl.get("series_col") not in cats:
                errs.append(f"timeseries panel {name!r}: series_col {pnl.get('series_col')!r} is not a category column")
            elif pnl["series_col"] in df.columns:
                missing = sorted({str(v) for v in df[pnl["series_col"]].dropna()} - set(series))
                if missing:
                    errs.append(f"timeseries panel {name!r}: no series for {', '.join(missing[:5])}")
            for e, col in (pnl.get("events") or {}).items():
                if col not in nums:
                    errs.append(f"timeseries panel {name!r}: event {e!r} column {col!r} is not a numeric column")
            for ch in pnl.get("channels") or []:
                if ch not in channels:
                    errs.append(f"timeseries panel {name!r}: channel {ch!r} is not in 'channels'")
            if pnl.get("x", "absolute") not in ["absolute", *(pnl.get("events") or {})]:
                errs.append(f"timeseries panel {name!r}: x {pnl.get('x')!r} is neither 'absolute' nor an event")
        for sid, chans in series.items():
            for ch, s in chans.items():
                if len(s.get("t", [])) != len(s.get("v", [])):
                    errs.append(f"timeseries series {sid!r} channel {ch!r}: t and v differ in length")
    errs += _check_derived(spec, nums, cats, ts)
    cdf = (spec.get("features") or {}).get("cdf")
    if cdf is not None:
        for c in [cdf.get("column")] * bool(cdf.get("column")) + list(cdf.get("columns") or []):
            if c not in nums:
                errs.append(f"cdf: column {c!r} is not a numeric column")
        if cdf.get("scale", "log") not in ("log", "linear"):
            errs.append(f"cdf: scale must be 'log' or 'linear', not {cdf.get('scale')!r}")
        if cdf.get("x_scale", "linear") not in ("log", "linear"):
            errs.append(f"cdf: x_scale must be 'log' or 'linear', not {cdf.get('x_scale')!r}")
    cfu = (spec.get("features") or {}).get("cfu")
    if cfu is not None:
        fields = set(cfu.get("fields", []))
        if "plate_id" not in fields or not fields.issubset(spec.get("filters", [])):
            errs.append("cfu: fields must be filters including plate_id")
        if fields.intersection({"count", "low", "high", "factor"}):
            errs.append("cfu: count, low, high and factor are reserved plate measurements")
        if cfu.get("x") not in fields or any(cfu.get(k) and cfu[k] not in fields for k in ("color", "shade", "shape")):
            errs.append("cfu: choose x and groupings from the plate fields")
        plates = cfu.get("plates", [])
        if not plates or len({p.get("plate_id") for p in plates}) != len(plates):
            errs.append("cfu: supply one record per unique plate_id")
        if any(not (fields | {"count", "low", "high"}).issubset(p) for p in plates):
            errs.append("cfu: each plate needs its field values, count, low and high")
    if errs:
        raise ValueError("data-viewer spec problems:\n  " + "\n  ".join(errs))


# Expressions (web/expr.js): the functions, the methods a curve has (x.max()), and its attributes. tests check they match expr.js.
EXPR_FUNCTIONS = {"abs", "absolute", "sign", "sqrt", "square", "exp", "exp2", "expm1", "log", "ln", "log2", "log10", "log1p", "arcsinh", "asinh",
                  "floor", "ceil", "round", "isnan", "power", "pow", "maximum", "minimum", "clip", "where", "max", "min", "sum", "mean",
                  "median", "std", "var", "ptp", "quantile", "percentile", "argmax", "argmin", "any", "all", "count_nonzero", "len", "diff",
                  "gradient", "cumsum", "trapezoid", "trapz", "interp", "cross"}
EXPR_METHODS = {"round", "clip", "max", "min", "sum", "mean", "median", "std", "var", "ptp", "quantile", "percentile", "argmax", "argmin",
                "any", "all", "diff", "gradient", "cumsum"}
EXPR_ATTRS = {"t", "loc"}
METRIC_STATS = {"at", "max", "min", "mean", "t_max", "cross_up", "cross_down"}  # old {"kind": "metric"} definitions
_TOKEN = re.compile(r"""\s*(?:(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|`([^`]*)`|"([^"]*)"|'([^']*)'"""
                    r"""|(\*\*|//|<=|>=|==|!=|[-+*/%()\[\],:.<>&|~^]))""")
_WORDS = {"and", "or", "not", "True", "False"}


def expression_names(expr):
    """The names an expression reads (not its functions, methods or attributes), as the page's parser sees them.
    Raises ValueError on text it can't read, an unknown function, method or attribute, or ^ (numpy's power is **)."""
    expr, pos, toks = str(expr or ""), 0, []
    while pos < len(expr):
        m = _TOKEN.match(expr, pos)
        if not m:
            if expr[pos:].strip():
                raise ValueError(f"cannot read {expr[pos:].strip()[:12]!r}")
            break
        pos = m.end()
        if m.group(1):
            toks.append(("num", m.group(1)))
        elif m.group(2):
            toks.append(("name", m.group(2)))
        elif m.group(3) is not None:
            toks.append(("quoted", m.group(3)))
        elif m.group(4) is not None or m.group(5) is not None:
            toks.append(("str", m.group(4) or m.group(5)))
        else:
            toks.append(("op", m.group(6)))
    if not toks:
        raise ValueError("the expression is empty")
    names = []
    for k, (kind, v) in enumerate(toks):
        prev, prev2 = (toks[k - 1] if k else None), (toks[k - 2] if k > 1 else None)
        call = k + 1 < len(toks) and toks[k + 1] == ("op", "(")
        if (kind, v) == ("op", "^"):
            raise ValueError("use ** for powers (^ is not a power in numpy)")
        if kind != "name" and kind != "quoted":
            continue
        if kind == "name" and (v in _WORDS or (v in ("np", "numpy") and k + 1 < len(toks) and toks[k + 1] == ("op", "."))):
            continue
        if prev == ("op", "."):
            if prev2 in (("name", "np"), ("name", "numpy")):
                if v not in EXPR_FUNCTIONS:
                    raise ValueError(f"unknown function np.{v}()")
            elif call and v not in EXPR_METHODS:
                raise ValueError(f"curves have no method .{v}()")
            elif not call and v not in EXPR_ATTRS:
                raise ValueError(f"unknown attribute .{v}; curves have .t and .loc")
            continue
        if kind == "name" and call:
            if v not in EXPR_FUNCTIONS:
                raise ValueError(f"unknown function {v}()")
            continue
        if v not in names:
            names.append(v)
    return names


def _check_derived(spec, nums, cats, ts):
    """Problems with spec['derived'] (observables defined by the page; see SKILL.md): {name, expr}, or an old
    {kind: column | channel | metric} definition, which the page translates into an expression."""
    errs, nums, chans, cats = [], set(nums), set((ts or {}).get("channels") or {}), set(cats)
    panels = (ts or {}).get("panels") or []
    for d in spec.get("derived") or []:
        kind, name = d.get("kind"), d.get("name")
        where = f"derived {name!r}"
        if kind not in (None, "column", "channel", "metric"):
            errs.append(f"{where}: give {{name, expr}} (kind, if given, is one of the old 'column', 'channel', 'metric')")
            continue
        if kind in ("channel", "metric") and ts is None:
            errs.append(f"{where}: kind {kind!r} needs the timeseries feature")
            continue
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name or ""):
            errs.append(f"{where}: name must be letters, digits and _, not starting with a digit")
            continue
        if name in {"_id", "_i"} or name in nums or name in cats or name in chans:
            errs.append(f"{where}: name is already a column or channel")
            continue
        if kind == "metric":
            p = d.get("panel", 0)
            try:
                panel = panels[int(p)]
            except (ValueError, TypeError, IndexError):
                errs.append(f"{where}: panel {d.get('panel')!r} is not a timeseries panel index")
                continue
            if d.get("channel") not in chans:
                errs.append(f"{where}: channel {d.get('channel')!r} is not a channel")
            if d.get("stat") not in METRIC_STATS:
                errs.append(f"{where}: stat must be one of {', '.join(sorted(METRIC_STATS))}")
            if d.get("stat") == "at" and not isinstance(d.get("t"), (int, float)):
                errs.append(f"{where}: stat 'at' needs a number t")
            if str(d.get("stat", "")).startswith("cross") and not isinstance(d.get("threshold"), (int, float)):
                errs.append(f"{where}: stat {d.get('stat')!r} needs a number threshold")
            if d.get("x", "absolute") not in ["absolute", *(panel.get("events") or {})]:
                errs.append(f"{where}: x {d.get('x')!r} is neither 'absolute' nor an event of panel {p}")
            nums.add(name)
            continue
        expr = str(d.get("expr") or "")
        if kind:  # old column / channel: ^ was the power
            expr = expr.replace("^", "**")
        try:
            used = expression_names(expr)
        except ValueError as e:
            errs.append(f"{where}: {e}")
            continue
        in_cats = [u for u in used if u in cats]
        unknown = [u for u in used if u not in nums and u not in chans and u not in cats]
        if in_cats:
            errs.append(f"{where}: {', '.join(in_cats)} {'is a category' if len(in_cats) == 1 else 'are categories'}, not numbers")
        if unknown:
            errs.append(f"{where}: {', '.join(unknown)} {'is' if len(unknown) == 1 else 'are'} not a numeric column or curve channel")
        # Whether it gives a number or a curve is settled in the page; either way later expressions may use the name.
        (nums if kind == "column" else chans if kind == "channel" else (chans if any(u in chans for u in used) else nums)).add(name)
    return errs


def _num(v):
    if pd.isna(v) or not math.isfinite(float(v)):
        return None
    return float(f"{float(v):.4g}")


NO_VALUE = "(no value)"


def bundle(df, spec):
    """The page's data: {spec, ids, data: {column: [values]}, n}. Column-wise keeps it small and fast."""
    check_spec(df, spec)
    spec = copy.deepcopy(spec)
    data = {}
    for name, meta in spec["columns"].items():
        s = df[name]
        if meta.get("kind", "number") == "number":
            data[name] = [_num(v) for v in pd.to_numeric(s, errors="coerce")]
        else:
            # A blank category gets a value of its own: a row without one would pass no filter and join
            # no colour group, so it would silently vanish from every plot.
            data[name] = [NO_VALUE if pd.isna(v) else str(v) for v in s]
            seen = set(data[name])
            cfu = (spec.get("features") or {}).get("cfu")
            if cfu and name in cfu["fields"]:  # plates with no colony rows still need a checkbox
                seen.update(p[name] for p in cfu["plates"])
            order = [str(v) for v in meta.get("order", [])]
            meta["order"] = order + sorted(seen - set(order) - {NO_VALUE}) + ([NO_VALUE] if NO_VALUE in seen and NO_VALUE not in order else [])
    ids = [str(v) for v in df[spec["id"]]] if spec.get("id") else [str(i) for i in range(len(df))]
    return {"spec": spec, "ids": ids, "data": data, "n": len(df)}


# ---------------------------------------------------------------- agent guide
def agent_guide(b, data_note):
    """Plain-text instructions at the top of the page for an agent that opens or reads the file."""
    s, cols = b["spec"], b["spec"]["columns"]
    lines = [
        "AGENT GUIDE: interactive data viewer (built by the data-viewer skill)",
        f"Title: {s.get('title', '')}. {s.get('subtitle', '')}".strip(),
        f"Rows: {b['n']}, each one {s.get('row_meaning', 'record')}. Row id column: {s.get('id') or '(row number)'}.",
        f"Data: {data_note}",
        "  Shape: {spec, ids: [row ids], data: {column: [one value per row]}, n}. null = missing number; "
        f"a category with no value is the string {NO_VALUE!r}.",
        "  From Python: build_viewer.read_viewer_data(path) returns (DataFrame, spec).",
        "Columns:",
    ]
    for k, m in cols.items():
        desc = f" [{', '.join(m['order'])}]" if m.get("kind") == "category" else ""
        extra = "; ".join(x for x in (m.get("description"), f"blank means {m['missing']}" if m.get("missing") else None) if x)
        lines.append(f"  {k}: {m.get('label', k)} ({m.get('kind', 'number')}){desc}{' - ' + extra if extra else ''}")
    if s.get("notes"):
        lines += ["Definitions:", "  " + s["notes"]]
    if s.get("derived"):
        lines.append("Observables computed in the page (not in the data; they become columns or curve channels when the page loads):")
        for d in s["derived"]:
            what = d.get("expr") if d.get("kind") != "metric" else (
                f"{d.get('stat')} of curve channel {d.get('channel')} (panel {d.get('panel', 0)}"
                + "".join(f", {k} {d[k]}" for k in ("t", "threshold", "t0", "t1", "x") if d.get(k) is not None) + ")")
            lines.append(f"  {d.get('name')} = {what}")
    curves = "timeseries" in (s.get("features") or {})
    lines.append("The viewer can add observables in the page ('Add observable' box, or the add_observable tool): {name, expr} with a "
                 "numpy-style expression over the numeric columns" + (" and curve channels; a number per row becomes a column, a curve "
                 "a curve channel that keeps each value's time (e.g. max(OD.loc[2:8]), cross(OD, 0.2), mScarlet / GFP)" if curves else "")
                 + ". The add_observable tool's description has the full syntax.")
    if s.get("views"):
        lines.append("Preset views: " + "; ".join(f"{v['name']} ({v.get('y')} vs {v.get('x')})" for v in s["views"]))
    lines += [
        "In a browser, the page exposes window.viewer with the same tools a chat model would use:",
        "  describe_data(), query_rows({where, columns, sort_by, descending, limit}), summarize({group_by, columns}),",
        "  correlate({x, y, group_by}), compare_groups({column, group_by}), set_view({x, y, x_scale, filters, ...}),",
        "  remove_points({ids | where, restore}), add_observable({name, expr}), remove_observable({name}).",
        "  window.viewer.tools lists their input schemas.",
        "  where = [{column, op, value}], op one of == != < <= > >= in 'not in' 'is null' 'not null'.",
        f"Features in this page: {', '.join(s.get('features') or {}) or 'none'}.",
    ]
    if (s.get("features") or {}).get("cfu"):
        lines.append("Plate CFU: spec.features.cfu.plates holds one record per plate, including zeros. "
                     "count, low and high are whole-plate counts and 95% limits. Multiply by factor for CFU/mL.")
    return "<!--\n" + "\n".join(lines).replace("-->", "- ->") + "\n-->"


# ---------------------------------------------------------------- page
def _plotly_tag(plotly, cache_dir=None):
    if plotly == "cdn":
        return f'<script src="{PLOTLY_URL}"></script>'
    path = Path(plotly) if plotly not in ("inline",) else Path(cache_dir or Path.home() / ".cache" / "data-viewer") / f"plotly-{PLOTLY_VERSION}.min.js"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(PLOTLY_URL, timeout=60) as r:
            path.write_bytes(r.read())
    return "<script>" + path.read_text(encoding="utf-8").replace("</script", "<\\/script") + "</script>"


def write_viewer(df, spec, out_html, data="auto", plotly="cdn", embed_limit_mb=EMBED_LIMIT_MB, plotly_cache=None):
    """Write the viewer page (and out.data.js when the data goes in a separate file).

    data:   "embed" (one file), "file" (out.data.js beside the page) or "auto" (embed below embed_limit_mb).
    plotly: "cdn" (needs internet), "inline" (downloaded once, then cached) or a path to plotly.min.js.
    Returns {"html": path, "data_file": path or None, "html_bytes": n, "data_bytes": n}.
    """
    out_html = Path(out_html)
    b = bundle(df, spec)
    text = json.dumps(b, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if data == "auto":
        data = "embed" if len(text.encode("utf-8")) < embed_limit_mb * 2**20 else "file"
    if data not in ("embed", "file"):
        raise ValueError("data must be 'auto', 'embed' or 'file'")
    data_file = out_html.with_name(out_html.stem + ".data.js") if data == "file" else None
    if data == "embed":
        data_tag = '<script id="viewer-data" type="application/json">' + text.replace("<", "\\u003c") + "</script>"  # no "</script" or "<!--" inside
        note = 'embedded in this file as JSON, in the script element with id "viewer-data" (type application/json).'
    else:
        data_tag = f'<script src="{data_file.name}"></script>'
        note = f"in {data_file.name} next to this file, as window.VIEWER_BUNDLE = {{...}}; (keep the two files together)."
    features = list(b["spec"].get("features") or {})
    css = "".join((MODULES / f"{m}.css").read_text(encoding="utf-8") for m in features if (MODULES / f"{m}.css").exists())
    cards = "".join((MODULES / f"{m}.html").read_text(encoding="utf-8") for m in features if (MODULES / f"{m}.html").exists())
    js = "\n".join((MODULES / f"{m}.js").read_text(encoding="utf-8") for m in features)
    page = (WEB / "core.html").read_text(encoding="utf-8")
    title = re.sub(r"[<&]", "", b["spec"].get("title") or "Data viewer")
    for slot, value in (("<!--AGENT_GUIDE-->", agent_guide(b, note)), ("<title>Data Viewer</title>", f"<title>{title}</title>"),
                        ("/*MODULE_CSS*/", css), ("<!--SLOT:cards-->", cards), ("/*MODULE_JS*/", js),
                        ("/*EXPR_JS*/", (WEB / "expr.js").read_text(encoding="utf-8")),
                        ("<!--PLOTLY-->", _plotly_tag(plotly, plotly_cache)), ("<!--DATA-->", data_tag)):
        if slot not in page:
            raise RuntimeError(f"core.html lost its {slot} slot")
        page = page.replace(slot, value, 1)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")
    if data_file:
        data_file.write_text("window.VIEWER_BUNDLE = " + text + ";\n", encoding="utf-8")
    elif out_html.with_name(out_html.stem + ".data.js").exists():
        out_html.with_name(out_html.stem + ".data.js").unlink()  # stale sidecar from an earlier build
    return {"html": out_html, "data_file": data_file, "html_bytes": len(page.encode("utf-8")),
            "data_bytes": data_file.stat().st_size if data_file else 0}


# ---------------------------------------------------------------- reading a page back
def read_viewer_data(path):
    """(DataFrame, spec) from a built page or its .data.js file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".js":
        raw = text[text.index("=") + 1:].strip().rstrip(";")
    else:
        m = re.search(r'^<script id="viewer-data" type="application/json">(.*?)</script>', text, re.S | re.M)
        if m:
            raw = m.group(1)
        else:
            side = path.with_name(path.stem + ".data.js")
            if not side.exists():
                raise FileNotFoundError(f"no embedded data and no {side.name} next to {path.name}")
            return read_viewer_data(side)
    b = json.loads(raw)
    df = pd.DataFrame(b["data"])
    for name, meta in b["spec"].get("columns", {}).items():   # the page's label for a blank category is a blank again
        if meta.get("kind", "number") != "number" and name in df:
            df[name] = df[name].where(df[name] != NO_VALUE, None)
    df.insert(0, "_id", b["ids"])
    return df, b["spec"]


def main(argv=None):
    p = argparse.ArgumentParser(description="Build or read a data-viewer page.")
    sub = p.add_subparsers(dest="cmd", required=True)
    bp = sub.add_parser("build", help="table (.csv/.parquet) + spec (.json) -> page")
    bp.add_argument("table"), bp.add_argument("spec"), bp.add_argument("out")
    bp.add_argument("--data", default="auto", choices=["auto", "embed", "file"])
    bp.add_argument("--plotly", default="cdn", help="cdn, inline, or a path to plotly.min.js")
    dp = sub.add_parser("dump", help="page -> csv")
    dp.add_argument("page"), dp.add_argument("out")
    a = p.parse_args(argv)
    if a.cmd == "build":
        df = pd.read_parquet(a.table) if a.table.endswith(".parquet") else pd.read_csv(a.table)
        r = write_viewer(df, json.loads(Path(a.spec).read_text(encoding="utf-8")), a.out, data=a.data, plotly=a.plotly)
        print(f"{r['html']} ({r['html_bytes'] / 1024:.0f} KB)" + (f" + {r['data_file']} ({r['data_bytes'] / 1024:.0f} KB)" if r["data_file"] else ""))
    else:
        df, _ = read_viewer_data(a.page)
        df.to_csv(a.out, index=False)
        print(f"{len(df)} rows -> {a.out}")


if __name__ == "__main__":
    sys.exit(main())
