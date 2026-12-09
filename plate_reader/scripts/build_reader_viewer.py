#!/usr/bin/env python3
"""Build results.html, the interactive viewer of a plate-reader experiment, from its experiment_config.json.

Usage:
    python build_reader_viewer.py "DATA/YYYY-MM-DD description/experiment_config.json" [--out results.html] [--plotly inline]

The notebook's last cell calls build_viewer() with the data it already loaded, so running the notebook rebuilds the page.
Run this script directly to rebuild the page without running the notebook. It then loads the reader file and subtracts
the background with the config's settings, using the same code as the notebook.

The page (data-viewer skill, skills/data-viewer in this repo) has one row per well:
  - the well, its plate row and column, its role (sample, medium control, left out) and every plate-map trait;
  - per channel: the raw start (after the initial jump), the background subtracted, and the corrected maximum and end;
  - the background flags of the well;
  - the per-well results of the config's analyses, read from the CSV files the notebook writes (skipped if not there yet).
Its curve panels show every well's raw and background-subtracted curve for every channel. The viewer can add observables
in the page (ratios of channels, numbers read off curves), and the page defines R:G for each readthrough analysis.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PLATE_READER = HERE.parent
VIEWER_DIR = PLATE_READER.parent / "skills" / "data-viewer"
for p in (str(HERE), str(PLATE_READER), str(VIEWER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import reader_background as rb  # noqa: E402
import reader_functions as rf  # noqa: E402
from build_notebook import check_config  # noqa: E402
from build_viewer import write_viewer  # noqa: E402

END_READS = 5          # the end of a curve: median of its last reads
PER_WELL_CSV = {"threshold_time": "{name}.csv", "fraction_of_start": "{name}.csv", "max_growth_rate": "{name}.csv"}


def _sig(v, digits=4):
    return None if v is None or not np.isfinite(v) else float(f"{float(v):.{digits}g}")


def load_and_correct(config, folder, facts=None):
    """Load the reader file and subtract the background as the notebook does. Returns (exp, background, corrected)."""
    if facts is None:
        problems, facts = check_config(config, folder)
        if problems:
            raise ValueError("Config problems:\n  " + "\n  ".join(problems))
    bg = config.get("background", {})
    exp = rf.ReaderExperiment(str(folder / config["reader_file"]), str(folder / config["plate_map"]), config["measurements"],
                              reader=facts["info"]["parser"], sheet_name=config["sheet"])
    rb.trim_trailing_empty_reads(exp)
    if config.get("exclude_time_windows"):
        rb.blank_time_windows(exp, config["exclude_time_windows"])
    background = rb.compute_background(
        exp, control_wells=bg.get("control_wells", []), match_traits=bg.get("match_traits", []), od_measurement=facts["od_channel"],
        measurements=list(config["measurements"]), control_decisions=bg.get("control_decisions", {}),
        manual_background=bg.get("manual", {}), exclude_wells=bg.get("exclude_wells", []),
        accept_blank_drift=bg.get("accept_blank_drift", []), accept_own_start=bg.get("accept_own_start", []),
        segments_h=bg.get("segments_h", []))
    corrected = rb.apply_background(exp, background, offset=bg.get("offset", {}))
    return exp, background, corrected


def _traits(exp):
    return [t for t in exp.plate_map_dict if t not in ("well", "well_status")]


def _order(values):
    """Category order: by value when all values are numbers, otherwise as they first appear on the plate (rows hold wells in plate order)."""
    values = [str(v) for v in values]
    try:
        return sorted(set(values), key=float)
    except ValueError:
        return list(dict.fromkeys(values))


def _trait_value(exp, well, trait):
    v = exp.well_to_trait_value(well, trait)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        v = int(v)
    return str(v)


def _code_version():
    try:
        out = subprocess.run(["git", "-C", str(PLATE_READER), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(PLATE_READER), "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return out + (" with uncommitted changes" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def well_rows(exp, background, corrected, config):
    """One row per well with data: identity, traits, per-channel numbers and background flags."""
    bg = config.get("background", {})
    controls, left_out = set(bg.get("control_wells", [])), set(bg.get("exclude_wells", []))
    table = background.wells.set_index(["measurement", "well"])
    channels = list(config["measurements"])
    rows = []
    for well in exp.wells:
        if not any(np.isfinite(np.asarray(exp.data[(c, well)], dtype=float)).any() for c in channels):
            continue
        m = re.match(r"([A-Z]+)(\d+)$", str(well))
        row = {"well": str(well), "plate_row": m.group(1) if m else "", "plate_col": int(m.group(2)) if m else None,
               "role": "left out" if well in left_out else "medium control" if well in controls else "sample"}
        for trait in _traits(exp):
            row[trait] = _trait_value(exp, well, trait)
        flags = []
        for c in channels:
            info = table.loc[(c, well)] if (c, well) in table.index else None
            y = np.asarray(exp.data.get((corrected.get(c), well), np.full(1, np.nan)), dtype=float)
            row[f"{c}_start"] = _sig(info["start"]) if info is not None else None
            row[f"{c}_background"] = _sig(info["background"]) if info is not None else None
            good = y[np.isfinite(y)]
            row[f"{c}_max"] = _sig(good.max()) if len(good) else None
            row[f"{c}_end"] = _sig(np.median(good[-END_READS:])) if len(good) else None
            if info is not None:
                # background.wells holds flags as a list; background_table() serialises them to a string.
                found = info["flags"]
                found = found.split(";") if isinstance(found, str) else list(found) if isinstance(found, (list, tuple)) else []
                flags += [f"{c}: {f}" for f in found if f]
        row["bg_flags"] = "; ".join(flags) or "none"
        rows.append(row)
    return pd.DataFrame(rows)


def add_analysis_results(df, config, folder):
    """Merge the per-well results the notebook wrote. Returns (df, {column: meta}, notes about missing files)."""
    meta, missing = {}, []
    traits = set(df.columns)
    for a in config.get("analyses", []):
        kind, name = a["type"], a["name"]
        if kind in PER_WELL_CSV:
            path = folder / PER_WELL_CSV[kind].format(name=name)
            if not path.exists():
                missing.append(path.name)
                continue
            t = pd.read_csv(path)
            if "well" not in t.columns:
                continue
            keep = {}
            for col in t.columns:
                if col == "well" or col in traits or not pd.api.types.is_numeric_dtype(t[col]):
                    continue
                new = col if col.startswith(name) else f"{name}_{col}"
                keep[col] = new
                unit = "h" if col.endswith("_h") else "1/h" if col.endswith("_per_h") else "min" if col.endswith("_min") else ""
                meta[new] = {"label": f"{a.get('title', name.replace('_', ' '))}: {col.replace('_', ' ')}" + (f" ({unit})" if unit else ""),
                             "description": f"From analysis {name} ({kind}) in the notebook, {path.name}.",
                             "missing": "no value from this analysis (see the notebook)"}
                if col in (f"{name}_h", f"{name}_per_h"):  # the analysis's own number, as the notebook names it
                    meta[new].update(primary=True, view=a.get("title", name))
            df = df.merge(t[["well", *keep]].rename(columns=keep), on="well", how="left")
        elif kind == "readthrough":
            reps, wells = folder / f"{name}_replicates.csv", folder / f"{name}_wells.csv"
            if not reps.exists() or not wells.exists():
                missing += [p.name for p in (reps, wells) if not p.exists()]
                continue
            r = pd.read_csv(reps)[["well", "readthrough_percent"]].rename(columns={"readthrough_percent": f"{name}_percent"})
            w = pd.read_csv(wells)[["well", "ratio", "red_corrected"]].rename(columns={"ratio": f"{name}_ratio", "red_corrected": f"{name}_red_minus_auto"})
            df = df.merge(w, on="well", how="left").merge(r, on="well", how="left")
            at = f"at {a['time_h']} h"
            meta[f"{name}_percent"] = {"label": f"{a.get('title', name)}: readthrough (%) {at}", "short": f"{name} %",
                                       "description": f"Per test-reporter well, relative to the mean intact R:G of its condition ({reps.name}).",
                                       "missing": "not a test-reporter well", "primary": True, "view": f"{a.get('title', name)} (%)"}
            meta[f"{name}_ratio"] = {"label": f"{a.get('title', name)}: R:G {at}", "description": f"Red minus the autofluorescence wells' mean red, over green ({wells.name}).",
                                     "missing": "not a reporter well"}
            meta[f"{name}_red_minus_auto"] = {"label": f"{a.get('title', name)}: red minus autofluorescence {at}", "description": wells.name, "missing": "not a reporter well"}
    return df, meta, missing


def series_for(exp, corrected, config, wells):
    """{well: {channel: {t, v}}}: background subtracted under the channel's name, raw under <channel>_raw."""
    out = {}
    for well in wells:
        s = {}
        for c in config["measurements"]:
            t = np.asarray(exp.data[(c, "time")], dtype=float)
            for name, key in ((c, corrected.get(c)), (f"{c}_raw", c)):
                if key is None or (key, well) not in exp.data:
                    continue
                v = np.asarray(exp.data[(key, well)], dtype=float)
                if not np.isfinite(v).any():
                    continue
                keep = np.isfinite(t)
                s[name] = {"t": [round(float(x), 4) for x in t[keep]], "v": [_sig(x) for x in v[keep]]}
        out[well] = s
    return out


def make_spec(df, config, extra_meta, series, background, od, missing_csv):
    channels = list(config["measurements"])
    plots, traits = config.get("plots", {}), [c for c in df.columns if c in config.get("_traits", [])]
    cols = {"well": {"label": "Well", "kind": "category"},
            "plate_row": {"label": "Plate row", "kind": "category"},
            "plate_col": {"label": "Plate column", "description": "For checking position effects on the plate.", "never_outlier": True},
            "role": {"label": "Role", "kind": "category", "order": ["sample", "medium control", "left out"]},
            "bg_flags": {"label": "Background flags", "kind": "category", "description": "Flags from the background step, per channel (reader_background)."}}
    for t in traits:
        cols[t] = {"label": t.replace("_", " ").capitalize(), "kind": "category", "order": _order(df[t].dropna())}
    for c in channels:
        log = "log" if c == od else None
        cols[f"{c}_start"] = {"label": f"{c} raw start", "description": "Median of 5 reads after the initial jump, before background subtraction."}
        cols[f"{c}_background"] = {"label": f"{c} background subtracted", "missing": "no background (control not used, or left out)"}
        cols[f"{c}_max"] = {"label": f"{c} max, background subtracted", **({"scale": log} if log else {})}
        cols[f"{c}_end"] = {"label": f"{c} end, background subtracted", "description": f"Median of the last {END_READS} reads.", **({"scale": log} if log else {})}
    cols.update({k: {kk: vv for kk, vv in m.items() if kk not in ("primary", "view")} for k, m in extra_meta.items()})
    color = plots.get("color_trait") if plots.get("color_trait") in traits else (traits[0] if traits else "role")
    groups = [g for g in plots.get("group_traits", []) if g in traits and g != color]
    filters = ["role", *[t for t in traits if df[t].nunique() <= 30]]
    if df["bg_flags"].nunique() <= 30:
        filters.append("bg_flags")

    views = []
    for k, m in extra_meta.items():
        if m.get("primary"):
            views.append({"name": f"{m.get('view', k)} across the plate", "x": "plate_col", "y": k})
    if od in channels:
        views.append({"name": f"{od}: end vs start", "x": f"{od}_start", "y": f"{od}_end"})
        views += [{"name": f"{c} vs {od} at the end", "x": f"{od}_end", "y": f"{c}_end"} for c in channels if c != od]
    if not views:
        views.append({"name": f"{channels[0]} end across the plate", "x": "plate_col", "y": f"{channels[0]}_end"})

    chan_meta = {}
    for c in channels:
        log = "log" if c == od else "linear"
        chan_meta[c] = {"label": f"{c}, background subtracted", "scale": log}
        chan_meta[f"{c}_raw"] = {"label": f"{c}, raw", "scale": log}
    panels = [{"name": c, "series_col": "well", "channel": c, "scale": chan_meta[c]["scale"], "channels": list(chan_meta)} for c in channels]
    derived = []
    for a in config.get("analyses", []):
        if a["type"] == "readthrough" and a["red"] in channels and a["green"] in channels:
            derived.append({"name": f"RG_{a['name']}", "expr": f"{a['red']} / {a['green']}",
                            "label": f"R:G = {a['red']} / {a['green']}, background subtracted, without autofluorescence subtraction"})
    reader = config.get("_reader", "")
    notes = [config.get("purpose", ""), "Layout: " + config.get("layout_description", ""),
             "Background (as in the notebook): " + rb.summarize(background).replace("\n", " "),
             f"Per channel: start = median of 5 raw reads after the initial jump; max and end (median of the last {END_READS} reads) are background subtracted. "
             "Curves: each channel background subtracted under its own name, raw as <channel>_raw.",
             "Statistics on this page treat every well as independent; technical replicates of one culture are not independent samples."]
    if missing_csv:
        notes.append("Analysis results not included because the notebook has not written them yet: " + ", ".join(missing_csv) + ". Run the notebook, which rebuilds this page.")
    notes.append(f"Built by plate_reader/scripts/build_reader_viewer.py from experiment_config.json; lab-data-analysis {_code_version()}.")
    return {
        "title": config["title"], "subtitle": f"{reader} {len(df)} wells.".strip(),
        "row_meaning": "one well of the plate", "id": "well",
        "label": "{well} · " + " · ".join("{" + t + "}" for t in ([color] + groups)[:3] if t in traits) if traits else "{well}",
        "color_by": color, **({"split_by": groups[0]} if groups else {}), "filters": filters,
        "hover": [t for t in traits][:6] + ["role"], "histograms": False,
        "notes": " ".join(n for n in notes if n), "columns": cols, "views": views, "derived": derived,
        "features": {"timeseries": {"series": series, "channels": chan_meta, "time_label": "Time since the first read (h)",
                                    "panels": panels, "show": list(range(min(3, len(panels)))), "max_panels": max(4, min(6, len(panels)))}},
    }


def build_viewer(config_path, exp=None, background=None, corrected=None, out="results.html", plotly="cdn"):
    """Write the viewer page next to the config. Pass exp, background and corrected to reuse the notebook's data."""
    config_path = Path(config_path).resolve()
    folder = config_path.parent
    config = json.loads(config_path.read_text(encoding="utf-8"))
    problems, facts = check_config(config, folder)
    if problems:
        raise ValueError("Config problems:\n  " + "\n  ".join(problems))
    if exp is None:
        exp, background, corrected = load_and_correct(config, folder, facts)
    info = facts["info"]
    config["_traits"] = _traits(exp)
    config["_reader"] = f"{info['reader_name']} ({info.get('device')}), started {info.get('start_time')}, {', '.join(config['measurements'])}."
    df = well_rows(exp, background, corrected, config)
    df, extra, missing = add_analysis_results(df, config, folder)
    series = series_for(exp, corrected, config, list(df["well"]))
    spec = make_spec(df, config, extra, series, background, facts["od_channel"], missing)
    result = write_viewer(df, spec, folder / out, plotly=plotly)
    print(f"Wrote {result['html']} ({len(df)} wells{', data in ' + result['data_file'].name if result['data_file'] else ''})."
          + (f" Not included yet: {', '.join(missing)}." if missing else ""))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", default="results.html", help="File name in the experiment folder (default results.html)")
    parser.add_argument("--plotly", default="cdn", help="cdn (default, needs internet), inline (works offline, +3.5 MB) or a path to plotly.min.js")
    args = parser.parse_args()
    build_viewer(args.config, out=args.out, plotly=args.plotly)


if __name__ == "__main__":
    main()
