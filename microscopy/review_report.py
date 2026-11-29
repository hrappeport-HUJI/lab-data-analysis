"""Review-to-Iteration reporting: compare automated calls against human reviews.

Supports both full microscopy Projects (``--project-dir``) and standalone
Position Viewer caches paired with ``--reviews-db``. Produces:

- ``review_report.json``: structured coverage, confusion matrix, timing errors,
  override counts, and failure-mode Pareto.
- ``review_report.md``: concise human/agent-readable summary for the next
  pipeline iteration.
- ``disagreements.csv``: every reviewed founder where the human changed the
  call, timing, doublet/PI status, or recorded a failure tag / comment.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

from .events import summarize
from .position_viewer._format import component, natural_key
from .position_viewer.review_store import StandaloneReviewStore, apply_standalone_review
from .review import materialize
from .storage import Project

_CANONICAL_OUTCOME = {
    "divided": "division",
    "division": "division",
    "not_grown": "no_division",
    "no_division": "no_division",
    "unresolved": "lost",
    "lost": "lost",
    "ghost_lysis": "lost",
    "excluded": "exclude",
    "exclude": "exclude",
    "pi_positive_death": "pi_positive_death",
    "not_assessed": "not_assessed",
}
OUTCOME_ORDER = ("division", "no_division", "lost", "exclude", "pi_positive_death", "not_assessed")


def _canon(decision, pi_status=None):
    key = _CANONICAL_OUTCOME.get(str(decision or "").strip(), str(decision or "unknown"))
    if key == "no_division" and str(pi_status or "").strip() == "probably_dead":
        return "pi_positive_death"
    return key


def _time_at(times, frame_idx):
    if frame_idx is None or times is None:
        return None
    try:
        idx = int(frame_idx)
    except (TypeError, ValueError):
        return None
    if isinstance(times, list) and 0 <= idx < len(times):
        val = times[idx]
        return float(val) if val is not None else None
    if isinstance(times, dict):
        val = times.get(str(idx), times.get(idx))
        return float(val) if val is not None else None
    return None


def _collect_from_project(project_dir, run_id=None):
    project = Project(project_dir)
    resolved_run_id = run_id or project.latest_run()
    review = project.review(resolved_run_id)
    data = materialize(project, resolved_run_id, review["operations"])
    rows = summarize(project, data)
    records = []
    for row in rows:
        raw_dec = _canon(row.get("raw_decision"))
        eff_dec = _canon(row.get("decision"))
        raw_up = row.get("raw_upper_frame") if raw_dec == "division" else None
        eff_up = row.get("upper_frame") if eff_dec == "division" else None
        records.append({
            "pos": str(row.get("field") or ""),
            "condition": str(row.get("condition") or ""),
            "founder_id": str(row.get("id") or ""),
            "reviewed": bool(row.get("reviewed")),
            "raw_outcome": raw_dec,
            "human_outcome": eff_dec,
            "raw_division_frame": raw_up,
            "human_division_frame": eff_up,
            "raw_division_s": row.get("raw_division_midpoint_s"),
            "human_division_s": row.get("division_midpoint_s"),
            "doublet_override": row.get("doublet_override"),
            "pi_override": row.get("pi_override"),
            "primary_tag": row.get("primary_tag"),
            "failure_tags": list(row.get("failure_tags") or []),
            "note": str(row.get("note") or ""),
            "actor": str(row.get("review_actor") or ""),
        })
    return {
        "source": "project",
        "project_dir": str(project.root),
        "run_id": resolved_run_id,
        "revision": int(review["revision"]),
        "records": records,
    }


def _collect_from_cache(cache_dirs, reviews_db, positions_file=None):
    roots = [Path(d).resolve() for d in cache_dirs]
    store = StandaloneReviewStore(reviews_db)
    revision, ops_by_key = store.snapshot()

    default_pos = roots[0] / "positions.json"
    if positions_file is not None or default_pos.is_file():
        path = Path(positions_file) if positions_file is not None else default_pos
        entries = json.loads(path.read_bytes())
        candidates = [(component(str(p["pos"])), p) for p in entries]
    else:
        ids = {
            p.name
            for root in roots
            if root.is_dir()
            for p in root.iterdir()
            if p.is_dir()
        }
        candidates = [(pos, {}) for pos in sorted(ids, key=lambda p: (natural_key(p), p))]

    def find_file(pos, filename):
        for root in roots:
            p = root / pos / filename
            if p.is_file():
                return p
        return None

    records = []
    seen = set()
    for pos, entry in candidates:
        if pos in seen:
            continue
        tracking_path = find_file(pos, "tracking.json")
        if tracking_path is None:
            continue
        seen.add(pos)
        tracking = json.loads(tracking_path.read_bytes())
        times = tracking.get("times") or []
        frames = tracking.get("frames")
        condition = str(
            entry.get("condition")
            or tracking.get("condition")
            or entry.get("strain")
            or tracking.get("strain")
            or ""
        )
        for rec in tracking.get("records") or ():
            fid = str(rec.get("founder_id") or "")
            op = ops_by_key.get((pos, fid))
            merged = apply_standalone_review(rec, op, frames=frames)
            raw_dec = _canon(merged.get("raw_decision"), merged.get("raw_pi_status"))
            eff_dec = _canon(merged.get("decision"), merged.get("pi_status"))
            raw_div = merged.get("raw_division_frame") if raw_dec == "division" else None
            eff_div = merged.get("division_frame") if eff_dec == "division" else None
            records.append({
                "pos": pos,
                "condition": condition,
                "founder_id": fid,
                "reviewed": bool(merged.get("reviewed")),
                "raw_outcome": raw_dec,
                "human_outcome": eff_dec,
                "raw_division_frame": raw_div,
                "human_division_frame": eff_div,
                "raw_division_s": _time_at(times, raw_div),
                "human_division_s": _time_at(times, eff_div),
                "doublet_override": merged.get("doublet_override"),
                "pi_override": merged.get("pi_override"),
                "primary_tag": merged.get("primary_tag"),
                "failure_tags": list(merged.get("failure_tags") or []),
                "note": str(merged.get("note") or ""),
                "actor": str(merged.get("review_actor") or ""),
            })
    return {
        "source": "standalone_cache",
        "cache_dirs": [str(r) for r in roots],
        "reviews_db": str(store.path),
        "revision": revision,
        "records": records,
    }


def compute_review_report(collected):
    """Build structured accuracy, timing, and failure-mode metrics from collected rows."""
    rows = collected["records"]
    total = len(rows)
    reviewed = [r for r in rows if r["reviewed"]]
    n_reviewed = len(reviewed)

    agree = 0
    confusion = defaultdict(Counter)
    per_pos = defaultdict(lambda: {"total": 0, "reviewed": 0, "agreed": 0})
    per_cond = defaultdict(lambda: {"total": 0, "reviewed": 0, "agreed": 0})

    for r in rows:
        per_pos[r["pos"]]["total"] += 1
        per_cond[r["condition"] or "(none)"]["total"] += 1

    frame_diffs = []
    min_diffs = []
    doublet_overrides = 0
    pi_overrides = 0
    primary_tag_counts = Counter()
    all_tag_counts = Counter()
    tag_examples = defaultdict(list)
    disagreements = []

    for r in reviewed:
        raw_o = r["raw_outcome"]
        hum_o = r["human_outcome"]
        matched = raw_o == hum_o
        if matched:
            agree += 1
        confusion[raw_o][hum_o] += 1
        per_pos[r["pos"]]["reviewed"] += 1
        per_cond[r["condition"] or "(none)"]["reviewed"] += 1
        if matched:
            per_pos[r["pos"]]["agreed"] += 1
            per_cond[r["condition"] or "(none)"]["agreed"] += 1

        frame_delta = None
        min_delta = None
        if raw_o == "division" and hum_o == "division":
            if r["raw_division_frame"] is not None and r["human_division_frame"] is not None:
                frame_delta = int(r["raw_division_frame"]) - int(r["human_division_frame"])
                frame_diffs.append(frame_delta)
            if r["raw_division_s"] is not None and r["human_division_s"] is not None:
                min_delta = (float(r["raw_division_s"]) - float(r["human_division_s"])) / 60.0
                min_diffs.append(min_delta)

        if r["doublet_override"] is not None:
            doublet_overrides += 1
        if r["pi_override"] is not None:
            pi_overrides += 1
        if r["primary_tag"]:
            primary_tag_counts[r["primary_tag"]] += 1
            if len(tag_examples[r["primary_tag"]]) < 5:
                tag_examples[r["primary_tag"]].append({
                    "pos": r["pos"],
                    "founder_id": r["founder_id"],
                    "raw": raw_o,
                    "human": hum_o,
                    "note": r["note"],
                })
        for tag in r["failure_tags"]:
            all_tag_counts[tag] += 1

        timing_changed = frame_delta is not None and frame_delta != 0
        if (
            not matched
            or timing_changed
            or r["doublet_override"] is not None
            or r["pi_override"] is not None
            or r["failure_tags"]
            or r["note"]
        ):
            disagreements.append({
                "pos": r["pos"],
                "condition": r["condition"],
                "founder_id": r["founder_id"],
                "raw_outcome": raw_o,
                "human_outcome": hum_o,
                "decision_changed": not matched,
                "raw_division_frame": r["raw_division_frame"],
                "human_division_frame": r["human_division_frame"],
                "frame_delta_raw_minus_human": frame_delta,
                "min_delta_raw_minus_human": round(min_delta, 2) if min_delta is not None else None,
                "doublet_override": r["doublet_override"],
                "pi_override": r["pi_override"],
                "primary_tag": r["primary_tag"] or "",
                "failure_tags": ",".join(r["failure_tags"]),
                "note": r["note"],
                "actor": r["actor"],
            })

    # Per-outcome precision / recall / F1 against human gold standard
    outcomes_seen = [
        o for o in OUTCOME_ORDER
        if any(confusion[o].values()) or any(row[o] for row in confusion.values())
    ]
    for o in sorted(set(confusion.keys()) | {k for row in confusion.values() for k in row}):
        if o not in outcomes_seen:
            outcomes_seen.append(o)

    per_outcome = {}
    for o in outcomes_seen:
        tp = confusion[o][o]
        fp = sum(confusion[o][h] for h in outcomes_seen if h != o)
        fn = sum(confusion[r][o] for r in outcomes_seen if r != o)
        prec = tp / (tp + fp) if (tp + fp) else None
        rec = tp / (tp + fn) if (tp + fn) else None
        f1 = (2 * prec * rec / (prec + rec)) if (prec and rec) else None
        per_outcome[o] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support_human": tp + fn,
            "precision": round(prec, 4) if prec is not None else None,
            "recall": round(rec, 4) if rec is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
        }

    timing = {"n_shared_divisions": len(frame_diffs)}
    if frame_diffs:
        abs_f = [abs(d) for d in frame_diffs]
        n = len(frame_diffs)
        timing.update({
            "exact_rate": round(sum(d == 0 for d in abs_f) / n, 4),
            "within_1_frame_rate": round(sum(d <= 1 for d in abs_f) / n, 4),
            "within_2_frame_rate": round(sum(d <= 2 for d in abs_f) / n, 4),
            "mean_bias_frames": round(sum(frame_diffs) / n, 3),
            "mae_frames": round(sum(abs_f) / n, 3),
            "max_abs_frames": max(abs_f),
        })
    if min_diffs:
        abs_m = [abs(d) for d in min_diffs]
        n = len(min_diffs)
        timing.update({
            "mean_bias_min": round(sum(min_diffs) / n, 2),
            "mae_min": round(sum(abs_m) / n, 2),
        })

    n_decision_disagree = n_reviewed - agree
    pareto = [
        {
            "tag": tag,
            "primary_count": count,
            "total_mentions": all_tag_counts[tag],
            "share_of_disagreements": (
                round(count / n_decision_disagree, 4) if n_decision_disagree else None
            ),
            "examples": tag_examples[tag],
        }
        for tag, count in primary_tag_counts.most_common()
    ]

    return {
        "meta": {k: v for k, v in collected.items() if k != "records"},
        "summary": {
            "n_total": total,
            "n_reviewed": n_reviewed,
            "coverage_rate": round(n_reviewed / total, 4) if total else 0.0,
            "n_agreed": agree,
            "n_disagreed": n_decision_disagree,
            "agreement_rate": round(agree / n_reviewed, 4) if n_reviewed else None,
            "doublet_overrides": doublet_overrides,
            "pi_overrides": pi_overrides,
        },
        "outcomes": outcomes_seen,
        "confusion_matrix": {r: dict(confusion[r]) for r in outcomes_seen},
        "per_outcome_metrics": per_outcome,
        "division_timing": timing,
        "failure_mode_pareto": pareto,
        "by_position": dict(sorted(per_pos.items(), key=lambda kv: natural_key(kv[0]))),
        "by_condition": dict(sorted(per_cond.items())),
        "disagreements": disagreements,
    }


def render_markdown_report(report):
    """Render a concise Markdown summary suitable for lab notebooks or agent iterations."""
    s = report["summary"]
    lines = [
        "# Review-to-Iteration Report",
        "",
        f"- **Source:** `{report['meta'].get('source')}` (revision `{report['meta'].get('revision', 0)}`)",
        f"- **Coverage:** {s['n_reviewed']} / {s['n_total']} founders ({100 * s['coverage_rate']:.1f}%)",
    ]
    if s["agreement_rate"] is not None:
        lines.append(
            f"- **Decision agreement (raw vs. human):** {s['n_agreed']} / {s['n_reviewed']} "
            f"({100 * s['agreement_rate']:.1f}%, {s['n_disagreed']} disagreements)"
        )
    else:
        lines.append("- **Decision agreement:** no reviewed founders yet")
    lines.append(
        f"- **Overrides:** {s['doublet_overrides']} doublet overrides, {s['pi_overrides']} PI overrides"
    )

    t = report["division_timing"]
    if t.get("n_shared_divisions", 0) > 0:
        lines.extend([
            "",
            "## Division Timing Accuracy (raw vs. human)",
            "",
            f"- Shared divisions: **{t['n_shared_divisions']}**",
            f"- Exact frame: **{100 * t['exact_rate']:.1f}%** · ±1 frame: **{100 * t['within_1_frame_rate']:.1f}%** · ±2 frames: **{100 * t['within_2_frame_rate']:.1f}%**",
            f"- Bias (raw − human): **{t['mean_bias_frames']:+.2f} frames** · MAE: **{t['mae_frames']:.2f} frames**"
            + (f" ({t['mae_min']:.1f} min)" if "mae_min" in t else ""),
        ])

    outcomes = report["outcomes"]
    if outcomes and s["n_reviewed"] > 0:
        lines.extend(["", "## Confusion Matrix (rows = raw auto, cols = human)", ""])
        lines.append("| Raw \\ Human | " + " | ".join(outcomes) + " |")
        lines.append("| --- | " + " | ".join(["---:"] * len(outcomes)) + " |")
        cm = report["confusion_matrix"]
        for r in outcomes:
            row_vals = [str(cm.get(r, {}).get(c, 0)) for c in outcomes]
            lines.append(f"| `{r}` | " + " | ".join(row_vals) + " |")

        lines.extend(["", "## Per-Outcome Metrics (vs. human)", ""])
        lines.append("| Outcome | Support | Precision | Recall | F1 |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for o in outcomes:
            m = report["per_outcome_metrics"][o]
            fmt = lambda v: "—" if v is None else f"{100 * v:.1f}%"
            lines.append(f"| `{o}` | {m['support_human']} | {fmt(m['precision'])} | {fmt(m['recall'])} | {fmt(m['f1'])} |")

    pareto = report["failure_mode_pareto"]
    if pareto:
        lines.extend(["", "## Failure-Mode Pareto (ranked by primary tag)", ""])
        lines.append("| Tag | Primary | All mentions | Examples |")
        lines.append("| --- | ---: | ---: | --- |")
        for item in pareto:
            ex = ", ".join(f"Pos{e['pos']}:{e['founder_id']}" for e in item["examples"][:3])
            lines.append(f"| `{item['tag']}` | {item['primary_count']} | {item['total_mentions']} | {ex} |")

    return "\n".join(lines) + "\n"


def export_review_report(report, out_dir):
    """Write review_report.json, review_report.md, and disagreements.csv to out_dir."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "review_report.json"
    md_path = out / "review_report.md"
    csv_path = out / "disagreements.csv"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    fieldnames = [
        "pos", "condition", "founder_id", "raw_outcome", "human_outcome",
        "decision_changed", "raw_division_frame", "human_division_frame",
        "frame_delta_raw_minus_human", "min_delta_raw_minus_human",
        "doublet_override", "pi_override", "primary_tag", "failure_tags",
        "note", "actor",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in report["disagreements"]:
            writer.writerow(row)
    return {"json": json_path, "markdown": md_path, "csv": csv_path}


def generate_project_report(project_dir, *, run_id=None, out_dir=None):
    report = compute_review_report(_collect_from_project(project_dir, run_id=run_id))
    paths = export_review_report(report, out_dir) if out_dir is not None else None
    return report, paths


def generate_cache_report(cache_dirs, reviews_db, *, positions_file=None, out_dir=None):
    report = compute_review_report(
        _collect_from_cache(cache_dirs, reviews_db, positions_file=positions_file)
    )
    paths = export_review_report(report, out_dir) if out_dir is not None else None
    return report, paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, help="Microscopy project directory")
    parser.add_argument("--run-id", help="Run ID within --project-dir (defaults to latest)")
    parser.add_argument("--cache-dir", type=Path, action="append", default=[],
                        help="Position Viewer cache root (repeatable)")
    parser.add_argument("--positions-file", type=Path, help="Optional positions.json path")
    parser.add_argument("--reviews-db", type=Path, help="Standalone SQLite reviews DB")
    parser.add_argument("--out-dir", type=Path, help="Directory to write JSON, Markdown, and disagreements CSV")
    args = parser.parse_args(argv)

    if args.project_dir and (args.cache_dir or args.reviews_db):
        parser.error("Use either --project-dir OR --cache-dir + --reviews-db, not both")
    if args.project_dir:
        report, paths = generate_project_report(args.project_dir, run_id=args.run_id, out_dir=args.out_dir)
    elif args.cache_dir and args.reviews_db:
        report, paths = generate_cache_report(
            args.cache_dir, args.reviews_db, positions_file=args.positions_file, out_dir=args.out_dir
        )
    else:
        parser.error("Provide --project-dir or both --cache-dir and --reviews-db")

    sys.stdout.write(render_markdown_report(report))
    if paths:
        print(f"Wrote report artifacts to {args.out_dir.resolve()}", file=sys.stderr)


if __name__ == "__main__":
    main()
