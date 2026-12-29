---
name: data-viewer
description: Turn a results table into an interactive viewer page (scatter with marginal histograms, filters, live statistics, saved views) that opens by double-click on any computer, can be emailed, and carries instructions for other agents. Optional modules add click-through links to the source data and a chat box. Use when someone wants to explore, share or present per-item results (cells, wells, colonies, samples) interactively instead of as static figures.
---

`build_viewer.py` turns a table plus a short spec into one HTML page. The page knows nothing about any experiment: everything specific (labels, units, colours, what a blank means, definitions, preset views) is in the spec, and travels with the data.

## Principles

These are what make a viewer worth sending. Keep them when adding plot types or modules.

1. **Generic page, specific spec.** The page is the same for every dataset. The spec gives each column a label with units, a kind, a scale, and what a blank means; it gives the definitions text, the preset views and the colours. A reader (or agent) learns what a value means from the page itself.
2. **One file that opens anywhere.** The default page carries its own data and needs nothing but Plotly from the internet, which can also go inside the file for offline use. Large tables go in a `.data.js` file beside the page, never a `.csv` or `.json` file, because a double-clicked page may not read neighbouring data files but may load neighbouring scripts.
3. **Every point leads back to its source.** Each row has a stable id, and links (the `links` module) are templates over the row, so a point can open its images, its review page or its raw file.
4. **Measured and inferred look different.** Estimated values are ringed, censored ones hollow, rows with no Y value sit in a labelled band. n is always shown. A result that depends on an assumption should be visibly marked.
5. **Statistics are live, conservative and stated.** Rank-based tests (Spearman with permutation p, Mann-Whitney, Kruskal-Wallis), Holm-corrected, recomputed on exactly what is shown, and the method is written under the tables. Outlier removal is optional, rule-based and drawn as grey crosses; points a person removes are listed and can be put back. Nothing disappears silently.
6. **Any view can be named and recreated.** Presets come from the spec; people save their own views or copy one as text to send.
7. **Small and fast.** Data are column-wise and rounded to 4 significant digits, plots use WebGL. Embedded pages stay fast to roughly 50,000 rows. Raw data (images, time series) stay behind links, not inside the page.
8. **No secrets in the page.** Pages get forwarded. Access keys and credentials stay in each viewer's browser (the review viewer remembers its key per browser), never in the spec.
9. **Agents are first-class readers.** Every page starts with an agent guide (an HTML comment: what a row is, columns, definitions, where the data sit) and exposes `window.viewer` with the same data tools a chat model uses. An agent can read the file, or open it and call the tools, without guessing.
10. **The chat is optional and a fallback.** When on, it computes only through the page's tools, shows each tool call, and can change the plot. The controls stay the main interface.

## Build a viewer

```python
import sys; sys.path.insert(0, "<repo>/skills/data-viewer")
from build_viewer import write_viewer
write_viewer(df, spec, "results/viewer.html")
```

or without Python code: `python build_viewer.py build table.csv spec.json out.html`. The spec format is in the module docstring of `build_viewer.py`; `check_spec` fails the build with every problem listed (missing columns, a filter that is not a category, a view naming an unknown column, an unknown feature).

Options of `write_viewer`:

| Option | Default | Other values |
|---|---|---|
| `data` | `"auto"`: embedded below 5 MB of data, otherwise `out.data.js` beside the page | `"embed"`, `"file"` |
| `plotly` | `"cdn"`: loaded from cdnjs (needs internet) | `"inline"` (downloaded once to `~/.cache/data-viewer`, +3.5 MB, works offline), or a path to `plotly.min.js` |

Groups: rows are grouped by the "Colour by" category, and optionally split by a second one ("Then split by"), so day × condition gives four groups. The split groups differ by shade of their colour, by style (marker, line dash, bar pattern), or by a colour each; every plot, table, module and statistic uses the combined groups. Set defaults with `split_by` and `split_style` in the spec or a view.

Writing the spec: start from the questions the person asked. Give each preset view a name that says what it answers ("Initial PI vs lag"), set `hollow_when`/`ring_when` for censored or estimated rows, write `missing` for every column that can be blank (a blank category shows as its own value, `(no value)`, in filters and colour groups, so those rows stay on the plot), and put the operational definitions in `notes`. Leave out columns nobody will plot or filter on.

Reading a page back: `read_viewer_data(path)` returns `(DataFrame, spec)`; `python build_viewer.py dump page.html out.csv` writes the table.

## Observables ("Add observable")

Every page has an **Add observable** box in the rail: a name, `=`, and an expression. Typing offers completions from the page's own names (numeric columns, curve channels, matched on their labels too), then functions, and after `.` a curve's attributes and methods; ↓ (or Ctrl+Space) lists everything. A line under the box says, as you type, what the expression gives (a number per row with its range, or a curve with an example) or where it fails. Clicking an observable in the list puts it back in the box to edit.

An observable is `{"name": "...", "expr": "..."}` (optionally `label`, `scale`). The expression decides its kind before anything is computed:

| Result | Becomes | Example |
|---|---|---|
| a number per row | a numeric column: X/Y menus, statistics, the 1 − CDF card, agent tools | `red_24h / green_24h`, `OD[-1]`, `max(OD.loc[2:8])`, `OD.t[argmax(OD)]`, `cross(OD, 0.2) - t_transfer` |
| a curve (`timeseries`) | a curve channel offered in every panel, each value at its own time | `mScarlet / GFP`, `OD[10:20] / 2`, `gradient(log(OD))`, `OD[OD.t > 5]`, `OD / OD_max` |

Syntax follows numpy (`web/expr.js`; parsed into closures, never `eval`ed):

- `+ - * / ** // %`, comparisons, `& | ~` (or `and or not`; comparisons bind tighter than `&` and `|`, so `OD.t > 2 & OD.t < 5` works); `^` is an error that points to `**`.
- Indexing a curve: `x[i]` (negative from the end) is a number; `x[a:b:s]` and `x[condition]` are curves that keep the selected reads' times. `x.t` is the read times as a curve; `x.loc[2:8]` keeps the reads from 2 to 8 h, `x.loc[5]` is the value at 5 h (interpolated).
- Functions, with or without `np.`: elementwise `abs sign sqrt square exp exp2 expm1 log log2 log10 log1p arcsinh floor ceil round isnan power maximum minimum clip where`; reductions `max min sum mean median std var ptp quantile percentile argmax argmin any all count_nonzero len`; along time `diff gradient cumsum trapezoid interp`; and `cross(x, level[, "down"])`, the first time x rises (falls) to level, missing if already past it at the first read. `max(a, b)` with two arguments is elementwise, as Python's. Reductions and `.round .clip .diff .gradient .cumsum` are also methods: `OD.max()`.
- `log` is natural (as numpy); old pages' `ln` still works. Names with other characters go in `` `backticks` ``.
- Missing values are NaN: they propagate through math, reductions skip them, and a row with no curve or no finite result gets no value.
- Two curves combine by time: read by read when their times match within half a read spacing (channels of one plate-reader cycle), otherwise the right one is interpolated onto the left one's times (missing outside its range). The left curve's times are kept.
- An expression that reads only curves is computed once per series; one that also reads row columns is computed per row, and its panel draws one curve per row.

- What the person defines is kept in their browser and travels in "Copy as text" and saved views, so a copied view recreates its observables. An observable another one uses can't be removed until that one is.
- Put observables that should always be there in `spec["derived"]` (applied in order, so a later one can use an earlier one). `check_spec` checks names, functions, methods and attributes at build time; whether each gives a number or a curve is settled in the page, and an expression that fails there is listed under the box. They are marked "page" and cannot be removed in the page.
- Old definitions (`{"kind": "column" | "channel" | "metric", ...}`) still load, in pages and in browsers, translated into expressions.
- Agents: `window.viewer.add_observable({name, expr})` and `remove_observable({name})`.
- A module with curves provides them through `OBS.curves` (see `timeseries.js`), and hears changes through the `derivedChanged` hook.

The sidebar shows up to two short filters, prioritising the default colour and split. **More filters** holds the rest and names any restricted fields while closed. Histogram labels count the pairs feeding those histograms. The 1 − CDF legend and total count all eligible observations of its selected variable, which can differ from the paired count.

## Modules (optional features)

Switch a module on by naming it in `spec["features"]`; a module not named is not put in the page.

| Module | Config | What it does |
|---|---|---|
| `links` | `[{"name": "Open in review viewer", "url": "http://host:8891/?founder={id}"}]` | Adds links to the card that opens when a point is clicked. `{column}` placeholders, `{id}` is the row id. |
| `timeseries` | `{"series": {id: {channel: {"t": [...], "v": [...]}}}, "channels": {...}, "panels": [{"name", "series_col", "events", "channels", "x", "scale"}], "show": [0, 1]}` (full format at the top of `web/modules/timeseries.js`) | Stacked curve panels under the plot, as many as the viewer chooses. Each panel picks a kind of curve (a row column naming the series, e.g. the source or the regrowth well), a measured channel, a time axis (absolute or since an event of the row) and linear or log. Clicking a point or a curve highlights that row's curves in every panel, with its events as dashed lines, and rings the point. Curves of rows that are filtered out or removed are hidden. Keep the series to what a person will look at (a few MB at most), since they are embedded in the page. |
| `cdf` | `{"column": "lag_h", "columns": ["lag_h", "growth"], "scale": "log", "x_scale": "linear", "title": "...", "y_label": "..."}` | A card under the plot with 1 − CDF ("survival") step curves of one numeric column, one per group (colour, and split if set) in the group's colour and line style, following the filters and removed points (not the automatic outlier removal or the Y band, so tails stay in). A menu picks the column among `columns` (default all numeric); x and y each switch between linear and log (`x_scale`, `scale` set the start). |
| `cfu` | `{"fields": ["condition", "plate_id"], "plates": [...], "x": "condition", "color": "condition"}` | Adds a **Plate CFU** tab. Each unique plate has string values for every listed filter, including `plate_id`, and numeric `count`, `low`, `high` (95% limits), and optional `factor` for CFU/mL. Use the plate summary so zeros are included. Optional `shade` and `shape` select other plate fields. X can also be a per-plate median of any numeric observable. |
| `chat` | `{"placeholder": "an example question"}` | A chat box answered by Claude. Works only when the page is published as a claude.ai artifact with `capabilities: {"sample": {}}`; elsewhere it says so. Uses the viewer's own Claude account. |

Without modules, clicking a point rings it and opens a card with all its values and a Remove / Put back button.

Links to files (`links` module) open only where those files are, at the same relative or absolute path: a page sent to someone else should carry what it shows (for example curves through `timeseries`) rather than link to files on the computer that built it.

Adding a module: put `web/modules/<name>.js` (and optionally `<name>.css`, and `<name>.html` for a card under the plot) in the folder. The JS calls `viewerModule("<name>", {init(cfg) {}, pickActions(cfg, row, headerElement) {}, drawn(cfg, sel) {}, picked(cfg, row) {}})` (`drawn` runs after every redraw of the main plot, `picked` when a row is picked or the pick is cleared, with `row` null); `cfg` is `spec.features[name]`. It can use the page's globals (`S` spec, `COLS`, `ROWS`, `state`, `draw()`, `TOOLS`). Add a row to the table above and a test in `tests/test_build_viewer.py`. New plot types (time series, image grids, heatmaps) should come in the same way, sharing the spec, filters, links and statistics.

## Sharing

| To | Do |
|---|---|
| Send to anyone | Email or share the `.html` (plus `.data.js` if there is one, as a zip). It opens by double-click. |
| Work offline (a talk, a flight) | Build with `plotly="inline"`. |
| Public web page | Commit the page to a public GitHub repo with Pages on. Free Pages serves only public repos, so the data become public: only for published data. |
| Use the chat | Build with `features: {"chat": {}}` and publish it as a private claude.ai artifact with the `sample` capability. |

Before sharing, check that the page holds no unpublished data the person did not mean to send, and no access keys in link templates.

## Check

`python -m pytest skills/data-viewer/tests` (and `python microscopy/tools/drive_viewer.py check` for microscopy viewers). With Chrome/Chromium installed, these checks open built pages headless and verify plots, scripts, MIME types, and interactions; run `python microscopy/tools/drive_viewer.py doctor` if browser checks report blocked.
