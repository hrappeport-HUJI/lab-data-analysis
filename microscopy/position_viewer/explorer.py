"""Build a Data Explorer bundle from loaded Position Viewer caches."""

import csv
import io
import math
from functools import lru_cache
from pathlib import Path

from ..engine.contract import EVENT_FIELDS, FRAME_FIELDS, has_event_fields
from ._format import natural_key

OUTCOME_MAP = {
    "divided": "division",
    "division": "division",
    "unresolved": "loss",
    "lost": "loss",
    "ghost_lysis": "loss",
    "excluded": "exclusion",
    "not_grown": "no division",
    "no_division": "no division",
    "pi_positive_death": "probably dead (PI)",
    "not_assessed": "not assessed",
}

UNLABELED = "Unlabeled"

OUTCOME_ORDER = [
    "division",
    "probably dead (PI)",
    "no division",
    "loss",
    "exclusion",
    "not assessed",
]

OUTCOME_COLORS = {
    "division": "#69e9ae",
    "probably dead (PI)": "#ff4d8d",
    "no division": "#7db8ff",
    "loss": "#ffa257",
    "exclusion": "#b0a2f3",
    "not assessed": "#bccbd1",
}

STRAIN_PALETTE = [
    "#53b3ff",
    "#ff9f43",
    "#69e9ae",
    "#ff6b8b",
    "#c084fc",
    "#2dd4bf",
    "#facc15",
    "#f472b6",
    "#a3e635",
    "#818cf8",
]

FOUNDER_TYPE_ORDER = ["singlet", "doublet", "excluded"]
FOUNDER_TYPE_COLORS = {
    "singlet": "#69e9ae",
    "doublet": "#facc15",
    "excluded": "#b0a2f3",
}

# Known optional per-founder metrics CSV columns (e.g. klyepec_v2_calls.csv).
CSV_METRIC_SPECS = {
    "area0": {"label": "Initial area (px²)", "short": "initial area", "scale": "linear"},
    "max_area": {"label": "Max area (px²)", "short": "max area", "scale": "linear"},
    "last_area": {"label": "Final area (px²)", "short": "final area", "scale": "linear"},
    "growth_ratio": {"label": "Area growth (max / initial)", "short": "growth ratio", "scale": "log", "zone": 1},
    "elongation_ratio": {"label": "Elongation ratio", "short": "elongation", "scale": "linear"},
    "pi_surge_max": {"label": "PI surge max (ADU)", "short": "PI surge max", "scale": "log", "zone": 100},
    "r_0": {"label": "Initial phase ratio (r₀)", "short": "r₀", "scale": "linear"},
    "r_last": {"label": "Final phase ratio (r_last)", "short": "r_last", "scale": "linear"},
    "r_post": {"label": "Post-event phase ratio (r_post)", "short": "r_post", "scale": "linear"},
    "delta_r": {"label": "Phase ratio change (Δr)", "short": "Δr", "scale": "linear"},
    "f0_length_px": {"label": "Initial length (px)", "short": "initial length", "scale": "linear"},
    "f0_solidity0": {"label": "Initial solidity", "short": "solidity", "scale": "linear"},
    "f0_notch_ratio": {"label": "Initial notch ratio", "short": "notch ratio", "scale": "linear"},
    "f0_refractility0": {"label": "Initial refractility", "short": "refractility", "scale": "linear"},
    "f0_baseline_yfp_net": {"label": "Initial YFP (net ADU)", "short": "initial YFP", "scale": "log", "zone": 100},
    "f0_doublet_score": {"label": "Doublet score", "short": "doublet score", "scale": "linear"},
    "first_kink_frame": {"label": "First kink (K) frame", "short": "K frame", "scale": "linear"},
    "visible_septum_frame": {"label": "Visible septum (S) frame", "short": "S frame", "scale": "linear"},
    "physical_separation_frame": {"label": "Physical separation (P) frame", "short": "P frame", "scale": "linear"},
    "confirmation_frame": {"label": "Confirmation frame", "short": "confirmation", "scale": "linear"},
    "raw_division_frame": {"label": "Automatic division frame", "short": "auto division", "scale": "linear"},
    "filament_onset_frame": {"label": "Filament onset frame", "short": "onset frame", "scale": "linear"},
    "control_median_division_length_px": {
        "label": "Control median division length (px)", "short": "control median", "scale": "linear",
    },
    "rel_cutoff_2x": {"label": "Twice control median (px)", "short": "2× cutoff", "scale": "linear"},
    "max_length_px": {"label": "Max cell length (px)", "short": "max length", "scale": "linear"},
    "filament_duration_h": {"label": "Filament duration (h)", "short": "filament duration", "scale": "linear"},
    "elongation_rate_per_h": {"label": "Elongation rate (/h)", "short": "elongation rate", "scale": "linear"},
    "septum_prom": {"label": "Septum prominence", "short": "septum prom", "scale": "linear"},
    "septum_peak": {"label": "Septum peak (depth units)", "short": "septum peak", "scale": "linear"},
    "own_snr": {"label": "Cell phase SNR", "short": "cell SNR", "scale": "linear"},
    "loc_fg_bright": {"label": "Local bright-foreground fraction", "short": "local bright frac", "scale": "linear"},
    "frames_long": {"label": "Frames above filament length", "short": "frames long", "scale": "linear"},
}

# Frame indices and categories come from the active cache. Keep legacy length CSV enrichment.
EVENT_CATEGORIES = {
    "fixed_band": ("Length band (px)", ("100-179", "180-299", "300-400")),
    "morphology": ("Morphology", ("continuous", "constricted", "chain", "branched")),
    "relative_2x_control": ("Sustained 2× control", ("yes", "no")),
}

CSV_SKIP_COLUMNS = {
    *(key for key in EVENT_FIELDS if key != "max_length_px"),
    "founder_id", "id", "pos", "position", "field", "condition", "strain", "label",
    "decision", "outcome", "event_frame", "lower_frame", "upper_frame",
    "last_identity_frame", "last_single_frame", "last_valid_frame", "division_frame",
    "tracking_end_reason", "label0", "f0_label_id", "f0_area0", "f0_is_doublet",
    "f0_is_debris", "f0_touching_neighbour", "f0_touching_count",
    "f0_length_z", "f0_area_z", "pi_0", "pi_max", "pi_last", "flags",
    "contains_gap", "contains_defocus_pause", "used_transient_contact_split",
    "pipe_decision", "pipe_upper_frame", "pipe_end_reason",
    "lag_h", "event_h", "followed_h", "pi_ratio", "pi_delta", "x_px", "y_px",
    "division_time_min", "division_lag_h", "event_time_h", "pi_surge_frame",
    "raw_outcome", "raw_decision", "raw_fate", "fate", "founder_type", "is_doublet",
    "pi_status", "reviewed", "changed_by_review", "excluded_reason", "primary_tag",
    "failure_tags", "confidence", "review_note", "review_actor", "review_updated_at",
    "dec_89", "ev_89", "end_reason_89",
}


def _finite_float(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "inf", "-inf"}:
        return None
    try:
        v = float(text)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _int_or_none(value):
    v = _finite_float(value)
    if v is None:
        return None
    return int(round(v))


def _time_at(times, frame):
    if frame is None or times is None:
        return None
    idx = _int_or_none(frame)
    if idx is None or idx < 0:
        return None
    if isinstance(times, dict):
        raw = times.get(str(idx), times.get(idx))
        return _finite_float(raw)
    if isinstance(times, (list, tuple)) and idx < len(times):
        return _finite_float(times[idx])
    return None


def record_outcome(rec):
    decision = str(rec.get("decision") or "").strip()
    pi_status = str(rec.get("pi_status") or "").strip()
    # Older presets fold PI into fate. Unified records expose PI independently.
    if (not has_event_fields(rec) and decision in {"not_grown", "no_division"}
            and pi_status == "probably_dead"):
        return "probably dead (PI)"
    return OUTCOME_MAP.get(decision, decision or "unknown")


def record_event_frame(rec, outcome=None):
    kind = record_outcome(rec) if outcome is None else outcome
    if kind == "division":
        return _int_or_none(rec.get("division_frame"))
    if kind == "probably dead (PI)":
        for key in ("pi_surge_frame", "pi_high_frame", "event_frame", "last_valid_frame"):
            val = _int_or_none(rec.get(key))
            if val is not None:
                return val
        return None
    if kind == "loss":
        return _int_or_none(rec.get("last_valid_frame"))
    if kind == "exclusion":
        val = _int_or_none(rec.get("baseline_frame"))
        return 0 if val is None else val
    for key in ("event_frame", "last_valid_frame", "baseline_frame"):
        val = _int_or_none(rec.get(key))
        if val is not None:
            return val
    return 0


def _founder_type(rec, outcome):
    if outcome == "exclusion" or str(rec.get("decision") or "") == "excluded":
        return "excluded"
    if rec.get("is_doublet") or (_int_or_none(rec.get("initial_count")) or 1) > 1:
        return "doublet"
    return "singlet"


def _position_key(value):
    text = str(value).strip()
    return text[3:] if text.lower().startswith("pos") and text[3:].isdigit() else text


def _load_metrics_csv(path):
    """Index unique keys only. None records ambiguity even after a third duplicate."""
    by_id, by_label = {}, {}
    if path is None:
        return by_id, by_label, []

    def index(table, key, row):
        table[key] = None if key in table else row

    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = [c for c in reader.fieldnames or [] if c not in CSV_SKIP_COLUMNS and not c.startswith("_")]
        for row in reader:
            fid = (row.get("founder_id") or row.get("id") or "").strip()
            pos = _position_key(row.get("pos") or row.get("position") or row.get("field") or "")
            label = (row.get("label0") or row.get("f0_label_id") or "").strip()
            if fid:
                index(by_id, fid, row)
                if pos:
                    index(by_id, (pos, fid), row)
            if pos and label:
                index(by_label, (pos, label), row)
    return by_id, by_label, columns


def _record_ids(rec):
    return tuple(dict.fromkeys(str(rec[k]).strip() for k in ("founder_id", "id") if rec.get(k) is not None))


def _match_csv_row(pos, rec, by_id, by_label):
    pos = _position_key(pos)
    ids = _record_ids(rec)
    for fid in ids:
        if (pos, fid) in by_id:
            return by_id[pos, fid]
    labels = rec.get("label0_ids") or []
    for label in [*labels[:1], rec.get("founder_id")]:
        if (pos, str(label)) in by_label:
            return by_label[pos, str(label)]
    for fid in ids:
        row = by_id.get(fid)
        if row and not (row.get("pos") or row.get("position") or row.get("field")):
            return row
    return None


def _metric_enrichment(path, tracking_by_pos):
    by_id, by_label, columns = _load_metrics_csv(path)
    # A single unqualified CSV row is still ambiguous for repeated tracking IDs.
    if by_id:
        seen = set()
        for tracking in tracking_by_pos.values():
            for rec in tracking.get("records") or []:
                for fid in _record_ids(rec):
                    if fid in seen:
                        by_id[fid] = None
                    seen.add(fid)

    def enrich(pos, rec):
        values = {k: v for k in CSV_METRIC_SPECS if (v := _finite_float(rec.get(k))) is not None}
        row = _match_csv_row(pos, rec, by_id, by_label)
        if row is not None:
            for col in columns:
                text = (row.get(col) or "").strip()
                if col in values or (col in EVENT_FIELDS and col in rec):
                    continue
                if not text or text.lower() in {"nan", "none", "null"}:
                    continue
                num = _finite_float(text)
                if num is not None:
                    values[col] = num
                elif col not in CSV_METRIC_SPECS:
                    values[col] = text
        return values, row is not None

    return columns, enrich


def _round_num(value):
    if value is None:
        return None
    return round(value, 6)


def _order_values(values, preferred=()):
    present = {v for v in values if v is not None}
    ordered = [v for v in preferred if v in present]
    rest = sorted(present - set(ordered), key=lambda s: (natural_key(str(s)), str(s)))
    return ordered + rest


def _raw_record_view(rec):
    """Return a view of a founder record using its pre-review automated fields."""
    if "raw_decision" not in rec:
        return rec
    raw = dict(rec)
    raw["decision"] = rec["raw_decision"]
    if "raw_division_frame" in rec:
        raw["division_frame"] = rec["raw_division_frame"] if raw["decision"] in {"divided", "division"} else None
    if "raw_last_single_frame" in rec:
        raw["last_single_frame"] = rec["raw_last_single_frame"]
    if "raw_last_valid_frame" in rec:
        raw["last_valid_frame"] = rec["raw_last_valid_frame"]
    if "raw_event_frame" in rec:
        raw["event_frame"] = rec["raw_event_frame"]
    if "raw_is_doublet" in rec:
        raw["is_doublet"] = rec["raw_is_doublet"]
    if "raw_pi_status" in rec:
        raw["pi_status"] = rec["raw_pi_status"]
    return raw


def _compute_review_summary(all_records, *, review_enabled=False, review_revision=0, mode="adjudicated"):
    n_total = len(all_records)
    n_reviewed = 0
    n_comparable = 0
    n_agreed = 0
    n_disagreed = 0
    tag_counts = {}
    for rec in all_records:
        if not rec.get("reviewed"):
            continue
        n_reviewed += 1
        eff = record_outcome(rec)
        raw = record_outcome(_raw_record_view(rec))
        if raw and raw != "not assessed":
            n_comparable += 1
            if eff == raw:
                n_agreed += 1
            else:
                n_disagreed += 1
                tag = rec.get("primary_tag") or (
                    rec["failure_tags"][0] if rec.get("failure_tags") else "unclassified"
                )
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
    pareto = [
        {
            "tag": tag,
            "count": count,
            "share_pct": round(100.0 * count / n_disagreed, 1) if n_disagreed else 0.0,
        }
        for tag, count in sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return {
        "review_enabled": bool(review_enabled),
        "review_revision": int(review_revision or 0),
        "mode": mode,
        "n_total": n_total,
        "n_reviewed": n_reviewed,
        "coverage_pct": round(100.0 * n_reviewed / n_total, 1) if n_total else 0.0,
        "n_comparable": n_comparable,
        "n_agreed": n_agreed,
        "n_disagreed": n_disagreed,
        "agreement_pct": round(100.0 * n_agreed / n_comparable, 1) if n_comparable else None,
        "pareto": pareto[:5],
    }


def _position_labels(entry, tracking):
    def value(key):
        return str(entry.get(key) or tracking.get(key) or "").strip()

    return value("condition"), value("strain")


@lru_cache(maxsize=128)
def _stack_focus(path, mtime_ns):
    import numpy as np
    from microscopy.founder_tracker import compute_focus_score

    stack = np.load(path, mmap_mode="r", allow_pickle=False)
    if stack.ndim != 3:
        raise ValueError("Expected a frame-by-height-by-width Phase stack")
    # Old caches hold no focus scores and no cell masks, so this badge can only use the whole frame.
    defocused, scores, focused = [], [], []
    for frame, image in enumerate(stack):
        score = compute_focus_score(image)
        baseline = float(np.median(focused[:3])) if focused else score
        scores.append(score / baseline if baseline > 0 else None)
        if baseline > 0 and score < 0.60 * baseline:
            defocused.append(frame)
        else:
            focused.append(score)
    return defocused, scores


def _position_focus(pos, tracking, roots):
    frames = tracking.get("defocused_frames") or []
    scores = tracking.get("focus_scores")
    if "defocused_frames" not in tracking and Path(pos).name == pos and pos not in {".", ".."}:
        for root in roots:
            path = root / pos / "Phase-512.npy"
            try:
                frames, measured = _stack_focus(path, path.stat().st_mtime_ns)
                if scores is None:
                    scores = measured
                break
            except (OSError, ValueError, IndexError, EOFError, ImportError):
                continue
    times = tracking.get("times")
    origin = _time_at(times, 0)
    minutes = []
    for frame in frames:
        stamp = _time_at(times, frame)
        minutes.append((stamp - origin) / 60 if stamp is not None and origin is not None else None)
    return dict(frames=frames, times_min=minutes,
                times_hr=[v / 60 if v is not None else None for v in minutes], focus_scores=scores)


def build_explorer_bundle(
    positions,
    tracking_by_pos,
    *,
    metrics_csv=None,
    cache_dirs=(),
    title=None,
    review_mode="adjudicated",
    review_meta=None,
):
    """Aggregate all loaded positions into a Data Viewer bundle."""
    if review_mode not in {"adjudicated", "raw", "reviewed_only"}:
        raise ValueError("review_mode must be 'adjudicated', 'raw', or 'reviewed_only'")
    extra_csv_cols, enrich = _metric_enrichment(metrics_csv, tracking_by_pos)
    pos_meta_reserved = {"pos", "label", "strain", "condition"}
    extra_pos_cols = []
    for entry in positions:
        for key, value in entry.items():
            if key in pos_meta_reserved or key.startswith("_") or value is None:
                continue
            if isinstance(value, (str, int, float, bool)) and key not in extra_pos_cols:
                extra_pos_cols.append(key)

    roots = [Path(root) for root in cache_dirs]
    if not roots and metrics_csv:
        parent = Path(metrics_csv).resolve().parent
        roots = [parent / "cache", parent]
    focus = {"by_pos": {}, "all_events": []}
    rows = []
    all_records = []
    pos_order = []
    csv_matched = 0

    for entry in positions:
        pos = str(entry["pos"])
        tracking = tracking_by_pos.get(pos)
        if not tracking:
            continue
        records = tracking.get("records") or []
        times = tracking.get("times") or []
        t0 = _time_at(times, 0)
        condition, strain = _position_labels(entry, tracking)
        qc = _position_focus(pos, tracking, roots)
        focus["by_pos"][pos] = qc
        for frame, minutes, hours in zip(qc["frames"], qc["times_min"], qc["times_hr"]):
            focus["all_events"].append(dict(pos=pos, condition=condition, strain=strain,
                                            frame=frame, time_min=minutes, time_hr=hours))
        pos_short = f"Pos {pos}"
        if pos_short not in pos_order:
            pos_order.append(pos_short)

        for idx, rec in enumerate(records):
            all_records.append(rec)
            if review_mode == "reviewed_only" and not rec.get("reviewed"):
                continue
            active = _raw_record_view(rec) if review_mode == "raw" else rec
            outcome = record_outcome(active)
            raw_outcome = record_outcome(_raw_record_view(rec))
            ev_frame = record_event_frame(active, outcome)
            founder_id = str(rec.get("founder_id") if rec.get("founder_id") is not None else idx)
            row_id = f"{pos}:{idx}"
            label_text = " · ".join(part for part in (strain or condition, pos_short, f"#{founder_id}") if part)

            div_frame = _int_or_none(active.get("division_frame"))
            last_single = _int_or_none(active.get("last_single_frame"))
            last_valid = _int_or_none(active.get("last_valid_frame"))

            lag_h = None
            if outcome == "division" and div_frame is not None and t0 is not None:
                t_div = _time_at(times, div_frame)
                t_prev = _time_at(times, last_single) if last_single is not None else None
                if t_div is not None and t_prev is not None:
                    lag_h = ((t_div + t_prev) * 0.5 - t0) / 3600.0
                elif t_div is not None:
                    lag_h = (t_div - t0) / 3600.0

            event_h = None
            if ev_frame is not None and t0 is not None:
                t_ev = _time_at(times, ev_frame)
                if t_ev is not None:
                    event_h = (t_ev - t0) / 3600.0

            followed_h = None
            if last_valid is not None and t0 is not None:
                t_lv = _time_at(times, last_valid)
                if t_lv is not None:
                    followed_h = (t_lv - t0) / 3600.0

            pi_0 = _finite_float(rec.get("pi_0"))
            pi_max = _finite_float(rec.get("pi_max"))
            pi_last = _finite_float(rec.get("pi_last"))
            pi_ratio = (pi_max / pi_0) if (pi_0 is not None and pi_0 > 0 and pi_max is not None) else None
            pi_delta = (pi_last - pi_0) if (pi_0 is not None and pi_last is not None) else None

            row = {
                "id": row_id,
                "_label": label_text,
                "_pos": pos,
                "_record_index": idx,
                "_founder_id": founder_id,
                "_event_frame": ev_frame if ev_frame is not None else 0,
                "condition": condition,
                "strain": strain,
                "position": pos_short,
                "outcome": outcome,
                "raw_outcome": raw_outcome,
                "founder_type": _founder_type(active, outcome),
                "pi_status": str(active.get("pi_status") or "").strip() or "none",
                "tracking_end_reason": str(rec.get("tracking_end_reason") or "").strip() or "none",
                "reviewed": "yes" if rec.get("reviewed") else "no",
                "primary_tag": str(rec.get("primary_tag") or "").strip() or "none",
                "lag_h": _round_num(lag_h),
                "event_h": _round_num(event_h),
                "followed_h": _round_num(followed_h),
                "pi_0": _round_num(pi_0),
                "pi_max": _round_num(pi_max),
                "pi_last": _round_num(pi_last),
                "pi_ratio": _round_num(pi_ratio),
                "pi_delta": _round_num(pi_delta),
                **{key: active.get(key) for key in EVENT_CATEGORIES},
                "division_frame": div_frame if outcome == "division" else None,
                "event_frame": float(ev_frame) if ev_frame is not None else None,
                "last_valid_frame": float(last_valid) if last_valid is not None else None,
                "x_px": _round_num(_finite_float(rec.get("x"))),
                "y_px": _round_num(_finite_float(rec.get("y"))),
            }

            for col in extra_pos_cols:
                raw_val = entry.get(col)
                if raw_val is not None and str(raw_val).strip():
                    row.setdefault("_pos_str", {})[col] = str(raw_val).strip()

            metrics, matched = enrich(pos, rec)
            csv_matched += matched
            for col, value in metrics.items():
                if isinstance(value, str):
                    row.setdefault("_csv_str", {})[col] = value
                else:
                    if col in FRAME_FIELDS:
                        row[col] = _int_or_none(value)
                    else:
                        row[col] = value if col in EVENT_FIELDS else _round_num(value)
            rows.append(row)

    rmeta = review_meta or {}
    review_summary = _compute_review_summary(
        all_records,
        review_enabled=rmeta.get("review_enabled", False),
        review_revision=rmeta.get("review_revision", 0),
        mode=review_mode,
    )

    n = len(rows)
    if n == 0:
        empty_msg = (
            "No reviewed founders yet in this experiment"
            if review_mode == "reviewed_only" and all_records
            else "No founder records in the loaded positions"
        )
        return {
            "focus": focus,
            "n": 0,
            "ids": [],
            "data": {},
            "review_summary": review_summary,
            "spec": {
                "title": title or "Founder Data Explorer",
                "subtitle": empty_msg,
                "columns": {},
                "filters": [],
                "views": [],
                "features": {},
            },
        }

    # Build category column definitions
    columns = {}
    strain_vals = {r["strain"] for r in rows if r["strain"]}
    distinct_strain = any(r["strain"] and r["strain"] != r["condition"] for r in rows)
    for key in ("condition", "strain"):
        if key == "strain" and not distinct_strain:
            continue
        if not any(r[key] for r in rows):
            continue
        # Positions without this label join an explicit category instead of a blank "" one.
        for r in rows:
            if not r[key]:
                r[key] = UNLABELED
        values = _order_values([r[key] for r in rows])
        columns[key] = {
            "kind": "category", "label": key.title(), "short": key, "order": values,
            "colors": {v: STRAIN_PALETTE[i % len(STRAIN_PALETTE)] for i, v in enumerate(values)},
        }

    outcome_vals = _order_values([r["outcome"] for r in rows], OUTCOME_ORDER)
    columns["outcome"] = {
        "kind": "category",
        "label": "Outcome",
        "short": "outcome",
        "order": outcome_vals,
        "colors": {v: OUTCOME_COLORS.get(v, "#94a3b8") for v in outcome_vals},
    }

    pos_vals = _order_values([r["position"] for r in rows], pos_order)
    columns["position"] = {
        "kind": "category",
        "label": "Position",
        "short": "position",
        "order": pos_vals,
        "colors": {v: STRAIN_PALETTE[i % len(STRAIN_PALETTE)] for i, v in enumerate(pos_vals)},
    }

    ftype_vals = _order_values([r["founder_type"] for r in rows], FOUNDER_TYPE_ORDER)
    columns["founder_type"] = {
        "kind": "category",
        "label": "Founder type",
        "short": "type",
        "order": ftype_vals,
        "colors": {v: FOUNDER_TYPE_COLORS.get(v, "#94a3b8") for v in ftype_vals},
    }

    pi_status_vals = _order_values([r["pi_status"] for r in rows])
    if any(v != "none" for v in pi_status_vals):
        columns["pi_status"] = {
            "kind": "category",
            "label": "PI status",
            "short": "PI status",
            "order": pi_status_vals,
        }

    end_reason_vals = _order_values([r["tracking_end_reason"] for r in rows])
    if any(v != "none" for v in end_reason_vals):
        columns["tracking_end_reason"] = {
            "kind": "category",
            "label": "Tracking end reason",
            "short": "end reason",
            "order": end_reason_vals,
        }

    rev_vals = _order_values([r["reviewed"] for r in rows], ["yes", "no"])
    if len(rev_vals) > 1:
        columns["reviewed"] = {
            "kind": "category",
            "label": "Reviewed",
            "short": "reviewed",
            "order": rev_vals,
            "colors": {"yes": "#69e9ae", "no": "#f0c68a"},
        }

    tag_vals = _order_values([r["primary_tag"] for r in rows])
    if any(v != "none" for v in tag_vals):
        columns["primary_tag"] = {
            "kind": "category",
            "label": "Failure tag",
            "short": "failure tag",
            "order": tag_vals,
            "colors": {v: STRAIN_PALETTE[i % len(STRAIN_PALETTE)] for i, v in enumerate(tag_vals)},
        }

    extra_cat_filters = []
    for key, (label, preferred) in EVENT_CATEGORIES.items():
        values = [r.get(key) for r in rows]
        if not any(v is not None for v in values):
            continue
        if key == "relative_2x_control":
            values = [None if v is None else "yes" if v else "no" for v in values]
        order = _order_values(values, preferred)
        if None in values:
            order.append("Unknown")
        columns[key] = {
            "kind": "category", "label": label, "short": label, "order": order,
            "colors": {v: STRAIN_PALETTE[i % len(STRAIN_PALETTE)] for i, v in enumerate(order)},
        }
        extra_cat_filters.append(key)
    for col in extra_pos_cols:
        if col in columns:
            continue
        vals = [r.get("_pos_str", {}).get(col) for r in rows]
        non_empty = [v for v in vals if v is not None]
        if not non_empty:
            continue
        for r in rows:
            r[col] = r.get("_pos_str", {}).get(col) or "none"
        cat_vals = _order_values([r[col] for r in rows])
        if 1 < len(cat_vals) <= 40:
            columns[col] = {
                "kind": "category",
                "label": col.replace("_", " "),
                "short": col.replace("_", " "),
                "order": cat_vals,
                "colors": {v: STRAIN_PALETTE[i % len(STRAIN_PALETTE)] for i, v in enumerate(cat_vals)},
            }
            if len(cat_vals) <= 12:
                extra_cat_filters.append(col)

    # Build numeric column definitions (only include columns with >= 1 non-null value)
    base_num_defs = [
        ("lag_h", {"label": "Division lag (h)", "short": "lag (h)", "scale": "linear", "missing": "did not divide"}),
        ("pi_0", {"label": "Initial PI (ADU)", "short": "initial PI", "scale": "log", "zone": 100}),
        ("pi_max", {"label": "Peak PI (ADU)", "short": "peak PI", "scale": "log", "zone": 100}),
        ("pi_last", {"label": "Final PI (ADU)", "short": "final PI", "scale": "log", "zone": 100}),
        ("pi_ratio", {"label": "Peak / initial PI", "short": "PI ratio", "scale": "log", "zone": 1}),
        ("pi_delta", {"label": "PI change (final − initial, ADU)", "short": "ΔPI", "scale": "linear"}),
        ("event_h", {"label": "Event time (h)", "short": "event (h)", "scale": "linear"}),
        ("followed_h", {"label": "Followed time (h)", "short": "followed (h)", "scale": "linear"}),
        ("division_frame", {"label": "Division frame", "short": "div frame", "scale": "linear", "missing": "did not divide"}),
        ("event_frame", {"label": "Event frame", "short": "event frame", "scale": "linear"}),
        ("last_valid_frame", {"label": "Last tracked frame", "short": "last frame", "scale": "linear"}),
        ("x_px", {"label": "Field X (px)", "short": "X (px)", "scale": "linear", "never_outlier": True}),
        ("y_px", {"label": "Field Y (px)", "short": "Y (px)", "scale": "linear", "never_outlier": True}),
    ]

    num_keys = []
    for key, meta in base_num_defs:
        if any(r.get(key) is not None for r in rows):
            columns[key] = {"kind": "number", **meta}
            num_keys.append(key)

    candidate_extra_cols = list(dict.fromkeys([*CSV_METRIC_SPECS.keys(), *extra_csv_cols]))
    for col in candidate_extra_cols:
        if col in columns:
            continue
        str_vals = [r.get("_csv_str", {}).get(col) for r in rows]
        non_empty_str = [v for v in str_vals if v is not None]
        has_num = any(r.get(col) is not None for r in rows)
        if non_empty_str and not has_num:
            unique_str = set(non_empty_str)
            if 2 <= len(unique_str) <= 40:
                for r in rows:
                    r[col] = r.get("_csv_str", {}).get(col) or "none"
                cat_vals = _order_values([r[col] for r in rows])
                columns[col] = {
                    "kind": "category",
                    "label": col.replace("_", " "),
                    "short": col.replace("_", " "),
                    "order": cat_vals,
                    "colors": {v: STRAIN_PALETTE[i % len(STRAIN_PALETTE)] for i, v in enumerate(cat_vals)},
                }
                if len(cat_vals) <= 12:
                    extra_cat_filters.append(col)
            continue
        if has_num:
            spec = CSV_METRIC_SPECS.get(col) or {
                "label": col.replace("_", " "),
                "short": col.replace("_", " "),
                "scale": "linear",
            }
            columns[col] = {"kind": "number", **spec}
            num_keys.append(col)

    # Filter checkboxes on the left rail
    filters = []
    filters.extend(key for key in ("condition", "strain") if key in columns)
    if len(outcome_vals) > 1:
        filters.append("outcome")
    if len(ftype_vals) > 1:
        filters.append("founder_type")
    if 1 < len(pos_vals):
        filters.append("position")
    if "reviewed" in columns:
        filters.append("reviewed")
    if "primary_tag" in columns:
        filters.append("primary_tag")
    filters.extend(extra_cat_filters)
    if not filters:
        filters.append("outcome" if "outcome" in columns else "strain")

    default_color = "outcome"
    for key in ("strain", "condition"):
        if len(columns.get(key, {}).get("order", [])) > 1:
            default_color = key
            break
    non_excluded_types = [t for t in ftype_vals if t != "excluded"] or ftype_vals
    non_excluded_outcomes = [o for o in outcome_vals if o != "exclusion"] or outcome_vals

    is_filament = any(
        isinstance(t, dict) and t.get("preset") == "filament_tracks"
        for t in tracking_by_pos.values()
    )

    views = []
    if is_filament and "max_length_px" in columns and "filament_duration_h" in columns:
        views.append({
            "name": "Filament length vs duration",
            "x": "filament_duration_h",
            "x_scale": "linear",
            "y": "max_length_px",
            "y_scale": "linear",
            "color_by": default_color,
            "filters": {
                **({"outcome": non_excluded_outcomes} if "outcome" in filters else {}),
            },
            "band": True,
            "outliers": True,
        })
    if is_filament and "max_length_px" in columns and "septum_prom" in columns:
        views.append({
            "name": "Septum prominence vs max length",
            "x": "septum_prom",
            "x_scale": "linear",
            "y": "max_length_px",
            "y_scale": "linear",
            "color_by": "outcome",
            "band": False,
            "outliers": True,
        })
    if is_filament and "max_length_px" in columns and "elongation_rate_per_h" in columns:
        views.append({
            "name": "Elongation rate vs max length",
            "x": "elongation_rate_per_h",
            "x_scale": "linear",
            "y": "max_length_px",
            "y_scale": "linear",
            "color_by": default_color,
            "filters": {
                **({"outcome": non_excluded_outcomes} if "outcome" in filters else {}),
            },
            "band": True,
            "outliers": True,
        })
    if "pi_0" in columns and "lag_h" in columns:
        views.append({
            "name": "Initial PI vs lag",
            "x": "pi_0",
            "x_scale": "log",
            "y": "lag_h",
            "y_scale": "linear",
            "color_by": default_color,
            "filters": {
                **({"founder_type": non_excluded_types} if "founder_type" in filters else {}),
                **({"outcome": non_excluded_outcomes} if "outcome" in filters else {}),
            },
            "band": True,
            "outliers": True,
        })
    if "pi_0" in columns and "pi_max" in columns:
        views.append({
            "name": "Initial vs peak PI",
            "x": "pi_0",
            "x_scale": "log",
            "y": "pi_max",
            "y_scale": "log",
            "color_by": "outcome",
            "filters": {
                **({"founder_type": non_excluded_types} if "founder_type" in filters else {}),
            },
            "band": False,
            "outliers": True,
        })
    if "growth_ratio" in columns and "lag_h" in columns:
        views.append({
            "name": "Growth vs lag",
            "x": "growth_ratio",
            "x_scale": "log",
            "y": "lag_h",
            "y_scale": "linear",
            "color_by": default_color,
            "band": True,
            "outliers": True,
        })
    if "area0" in columns and "lag_h" in columns:
        views.append({
            "name": "Initial area vs lag",
            "x": "area0",
            "x_scale": "linear",
            "y": "lag_h",
            "y_scale": "linear",
            "color_by": default_color,
            "band": True,
            "outliers": True,
        })
    if "followed_h" in columns and "lag_h" in columns and "pi_0" not in columns:
        views.append({
            "name": "Followed time vs lag",
            "x": "followed_h",
            "x_scale": "linear",
            "y": "lag_h",
            "y_scale": "linear",
            "color_by": default_color,
            "band": True,
            "outliers": True,
        })
    if "x_px" in columns and "y_px" in columns:
        views.append({
            "name": "Field map (X vs Y)",
            "x": "x_px",
            "x_scale": "linear",
            "y": "y_px",
            "y_scale": "linear",
            "color_by": "outcome",
            "filters": {
                **({"founder_type": ftype_vals} if "founder_type" in filters else {}),
                **({"outcome": outcome_vals} if "outcome" in filters else {}),
            },
            "band": False,
            "outliers": False,
            "trend": False,
        })

    hover_cols = [
        c for c in (
            ("condition", "strain", "position", "outcome", "max_length_px", "filament_duration_h", "septum_prom")
            if is_filament
            else ("condition", "strain", "position", "outcome", "founder_type", "lag_h", "pi_0", "pi_max")
        )
        if c in columns
    ]
    hollow_vals = [v for v in outcome_vals if v != "division"]

    unit_name = "tracks" if is_filament else "founders"
    subtitle_parts = [f"{n} {unit_name} across {len(pos_vals)} position{'s' if len(pos_vals) != 1 else ''}"]
    if len(strain_vals) > 1:
        subtitle_parts.append(f"{len(strain_vals)} strains")
    if csv_matched:
        subtitle_parts.append(f"+{csv_matched} enriched from {Path(metrics_csv).name}")

    # Pack columnar arrays
    data_keys = list(columns.keys()) + ["_label", "_pos", "_record_index", "_founder_id", "_event_frame"]
    if any(map(has_event_fields, all_records)):
        data_keys.extend(key for key in EVENT_FIELDS if key not in columns)
    data = {k: [r.get(k) for r in rows] for k in data_keys}
    ids = [r["id"] for r in rows]

    if is_filament:
        cdf_col = next((c for c in ("max_length_px", "filament_duration_h", "event_h") if c in columns), num_keys[0] if num_keys else None)
    else:
        cdf_col = "lag_h" if "lag_h" in columns else (num_keys[0] if num_keys else None)
    features = {"position_bridge": {"enabled": True}}
    if cdf_col is not None:
        features["cdf"] = {
            "column": cdf_col,
            "scale": "log",
            "x_scale": "linear",
            "title": "Survival curves (1 − CDF)",
        }

    spec = {
        "title": title or "Founder Data Explorer",
        "subtitle": " · ".join(subtitle_parts),
        "label": "{_label}",
        "columns": columns,
        "filters": filters,
        "color_by": default_color,
        "hover": hover_cols,
        "hollow_when": {"column": "outcome", "values": hollow_vals} if hollow_vals else None,
        "views": views,
        "notes": "Click any point to jump the microscopy viewer above to that position and focus on that founder. Solid points = divided; hollow points = non-divided / PI-dead / lost / excluded.",
        "features": features,
    }
    return {"focus": focus, "n": n, "ids": ids, "data": data, "spec": spec, "review_summary": review_summary}


def export_founders_csv(
    positions,
    tracking_by_pos,
    *,
    metrics_csv=None,
    review_mode="adjudicated",
):
    """Export all founders across positions as an Excel-ready CSV string.

    Includes both adjudicated and raw pipeline calls, division timings (frames,
    minutes, hours), PI fluorescence metrics, morphometrics, review notes/tags,
    and any extra columns from ``positions.json`` or ``metrics_csv``.
    """
    if review_mode not in {"adjudicated", "raw", "reviewed_only"}:
        raise ValueError("review_mode must be 'adjudicated', 'raw', or 'reviewed_only'")

    extra_csv_cols, enrich = _metric_enrichment(metrics_csv, tracking_by_pos)
    pos_meta_reserved = {"pos", "label", "strain", "condition"}
    extra_pos_cols = []
    for entry in positions:
        for key, value in entry.items():
            if key in pos_meta_reserved or key.startswith("_") or value is None:
                continue
            if isinstance(value, (str, int, float, bool)) and key not in extra_pos_cols:
                extra_pos_cols.append(key)

    base_cols = [
        "pos",
        "founder_id",
        "condition",
        "strain",
        "fate",
        "decision",
        "raw_fate",
        "raw_decision",
        "reviewed",
        "changed_by_review",
        "founder_type",
        "is_doublet",
        "division_frame",
        *(key for key in EVENT_FIELDS if key != "division_frame"),
        "last_single_frame",
        "last_valid_frame",
        "event_frame",
        "division_time_min",
        "division_lag_h",
        "event_time_h",
        "followed_h",
        "pi_status",
        "pi_surge_frame",
        "pi_0",
        "pi_max",
        "pi_last",
        "pi_ratio",
        "area0",
        "max_area",
        "last_area",
        "growth_ratio",
        "x_px",
        "y_px",
        "excluded_reason",
        "tracking_end_reason",
        "primary_tag",
        "failure_tags",
        "confidence",
        "review_note",
        "review_actor",
        "review_updated_at",
    ]
    all_cols = list(base_cols)
    for col in extra_pos_cols:
        if col not in all_cols:
            all_cols.append(col)
    for col in extra_csv_cols:
        if col not in all_cols:
            all_cols.append(col)

    def _fmt(val):
        if val is None:
            return ""
        if isinstance(val, bool):
            return "yes" if val else "no"
        if isinstance(val, float):
            if not math.isfinite(val):
                return ""
            return f"{val:.6g}"
        return str(val)

    rows_out = []
    for entry in positions:
        pos = str(entry["pos"])
        tracking = tracking_by_pos.get(pos)
        if not tracking:
            continue
        records = tracking.get("records") or []
        times = tracking.get("times") or []
        t0 = _time_at(times, 0)
        condition, strain = _position_labels(entry, tracking)

        for idx, rec in enumerate(records):
            if review_mode == "reviewed_only" and not rec.get("reviewed"):
                continue
            active = _raw_record_view(rec) if review_mode == "raw" else rec
            raw_view = _raw_record_view(rec)
            fate = record_outcome(active)
            raw_fate = record_outcome(raw_view)
            ev_frame = record_event_frame(active, fate)
            founder_id = str(rec.get("founder_id") if rec.get("founder_id") is not None else idx)

            div_frame = _int_or_none(active.get("division_frame"))
            last_single = _int_or_none(active.get("last_single_frame"))
            last_valid = _int_or_none(active.get("last_valid_frame"))
            pi_surge = _int_or_none(active.get("pi_surge_frame"))

            lag_h = None
            div_min = None
            if fate == "division" and div_frame is not None and t0 is not None:
                t_div = _time_at(times, div_frame)
                t_prev = _time_at(times, last_single) if last_single is not None else None
                if t_div is not None and t_prev is not None:
                    mid_s = (t_div + t_prev) * 0.5 - t0
                    lag_h = mid_s / 3600.0
                    div_min = mid_s / 60.0
                elif t_div is not None:
                    lag_h = (t_div - t0) / 3600.0
                    div_min = (t_div - t0) / 60.0

            event_h = None
            if ev_frame is not None and t0 is not None:
                t_ev = _time_at(times, ev_frame)
                if t_ev is not None:
                    event_h = (t_ev - t0) / 3600.0

            followed_h = None
            if last_valid is not None and t0 is not None:
                t_lv = _time_at(times, last_valid)
                if t_lv is not None:
                    followed_h = (t_lv - t0) / 3600.0

            pi_0 = _finite_float(rec.get("pi_0"))
            pi_max = _finite_float(rec.get("pi_max"))
            pi_last = _finite_float(rec.get("pi_last"))
            pi_ratio = (pi_max / pi_0) if (pi_0 is not None and pi_0 > 0 and pi_max is not None) else None

            raw_div_frame = _int_or_none(raw_view.get("division_frame"))
            changed = bool(rec.get("reviewed")) and (
                fate != raw_fate or (fate == "division" and div_frame != raw_div_frame)
            )
            ftags = rec.get("failure_tags")
            ftags_str = ";".join(str(t) for t in ftags if t) if isinstance(ftags, list) else str(ftags or "")

            row = {
                "pos": pos,
                "founder_id": founder_id,
                "condition": condition,
                "strain": strain,
                "fate": fate,
                "decision": str(active.get("decision") or ""),
                "raw_fate": raw_fate,
                "raw_decision": str(raw_view.get("decision") or ""),
                "reviewed": "yes" if rec.get("reviewed") else "no",
                "changed_by_review": "yes" if changed else "no",
                "founder_type": _founder_type(active, fate),
                "is_doublet": "yes" if active.get("is_doublet") else "no",
                **{key: active.get(key) for key in EVENT_FIELDS if key in active},
                "division_frame": div_frame if fate == "division" and div_frame is not None else "",
                "last_single_frame": last_single if last_single is not None else "",
                "last_valid_frame": last_valid if last_valid is not None else "",
                "event_frame": ev_frame if ev_frame is not None else "",
                "division_time_min": _fmt(round(div_min, 2)) if div_min is not None else "",
                "division_lag_h": _fmt(round(lag_h, 4)) if lag_h is not None else "",
                "event_time_h": _fmt(round(event_h, 4)) if event_h is not None else "",
                "followed_h": _fmt(round(followed_h, 4)) if followed_h is not None else "",
                "pi_status": str(active.get("pi_status") or ""),
                "pi_surge_frame": pi_surge if pi_surge is not None else "",
                "pi_0": _fmt(pi_0),
                "pi_max": _fmt(pi_max),
                "pi_last": _fmt(pi_last),
                "pi_ratio": _fmt(pi_ratio),
                "x_px": _fmt(_finite_float(rec.get("x"))),
                "y_px": _fmt(_finite_float(rec.get("y"))),
                "excluded_reason": str(
                    active.get("exclude_reason")
                    or active.get("excluded_reason")
                    or active.get("reason")
                    or ""
                ),
                "tracking_end_reason": str(rec.get("tracking_end_reason") or ""),
                "primary_tag": str(rec.get("primary_tag") or ""),
                "failure_tags": ftags_str,
                "confidence": str(rec.get("confidence") or ""),
                "review_note": str(rec.get("review_note") or rec.get("note") or ""),
                "review_actor": str(rec.get("review_actor") or ""),
                "review_updated_at": str(rec.get("review_updated_at") or ""),
            }
            for col in extra_pos_cols:
                if col not in row and entry.get(col) is not None:
                    row[col] = _fmt(entry.get(col))
            metrics, _ = enrich(pos, rec)
            for col, value in metrics.items():
                row.setdefault(col, _fmt(value))
            rows_out.append(row)

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=all_cols, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows_out)
    return buf.getvalue()

