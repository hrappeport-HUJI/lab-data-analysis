"""Separate biological event evidence from observation limits."""

from collections import defaultdict

from .engine.contract import has_event_fields, project_event

# Every decision a founder can have in a run or a review. Readers (workbench, analysis) must cover all.
DECISIONS = (
    "division",
    "lost",
    "no_division",
    "exclude",
    "not_assessed",  # baseline-only run
    "not_segmented",  # no usable mask at the founder's first frame
    "pi_positive_death",
    "ghost_lysis",
)


def count_decisions(founders):
    """Founders per decision, summing to ``len(founders)``, and the unrecognised values found.

    Values outside DECISIONS are counted under ``unresolved``; that key exists only when there are some.
    """
    counts = dict.fromkeys(DECISIONS, 0)
    unknown = set()
    for founder in founders:
        decision = founder["decision"]
        if decision not in DECISIONS:
            unknown.add(str(decision))
            decision = "unresolved"
        counts[decision] = counts.get(decision, 0) + 1
    return counts, sorted(unknown)


def quality_map(data):
    result = {
        (q["field"], q["frame"], q["channel"]): q["usable"] for q in data["quality"]
    }
    result.update(
        {
            (q["field"], q["frame"], q["channel"]): q["usable"]
            for q in data["quality_overrides"]
        }
    )
    return result


def first_observation_gap(frames, observed, step=1):
    """Return the first unsupported interval, using only acquired frame numbers.

    A missing acquisition and a missing accepted observation both break continuity.
    Frames must be in acquisition order. Several objects may support a single frame.
    """
    previous = None
    for frame in frames:
        if frame not in observed or (previous is not None and frame - previous != step):
            return (previous if previous is not None else frame, frame)
        previous = frame
    return None


def summarize(project, data):
    byid = {n["id"]: n for n in data["observations"]}
    children = defaultdict(list)
    usable = quality_map(data)
    structure = data["config"]["structure_channel"]
    for a, b in data["edges"]:
        if all(
            usable.get((byid[n]["field"], byid[n]["frame"], structure), True)
            for n in [a, b]
        ):
            children[a].append(b)
    required = int(data["config"].get("tracking", {}).get("confirmation_frames", 1))

    def supported(oid):
        for _ in range(required):
            next_ids = children[oid]
            if len(next_ids) != 1:
                return False
            oid = next_ids[0]
        return True

    def confirmation_frame(oid):
        for _ in range(required):
            oid = children[oid][0]
        return byid[oid]["frame"]

    colony_events = data.get("founder_events") or {}
    run_usable = {(q["field"], q["frame"], q["channel"]): q["usable"] for q in data["quality"]}
    output = []
    for founder in data["founders"]:
        root = founder["observation_id"]
        node = byid[root]
        field = founder["field"]
        frames = sorted(
            r["frame"]
            for r in project.manifest
            if r["field"] == field and r["channel"] == structure
        )
        last = frames[-1]
        current = {root}
        reachable = {root}
        division = None
        end = node["frame"]
        reason = "recording_end"
        has_gap = False
        flags = []
        if not usable.get((field, end, structure), True):
            current = set()
            reason = "baseline_unusable"
        evidence = colony_events.get(founder["id"])
        event = evidence if current else None
        if event is not None:
            through = event.get("confirmation_frame")
            if through is None:
                through = event["upper_frame"]
            late = sorted(
                q["frame"] for q in data["quality_overrides"]
                if q["field"] == field and q["channel"] == structure and not q["usable"]
                and node["frame"] <= q["frame"] <= through
                and run_usable.get((field, q["frame"], structure), True)
            )
            if late:
                # Frames excluded in review after the run: the cached automatic call used them.
                event = {**event, "decision": "lost", "tracking_end_reason": "frames_excluded_after_run",
                         "lower_frame": node["frame"], "upper_frame": late[0],
                         "last_identity_frame": node["frame"],
                         "flags": [*event.get("flags", []), "rerun_needed"]}
        if event is not None:
            # Colony-following run: the event was decided while segmenting (microscopy.colony).
            current = set()
            reason = event["tracking_end_reason"]
            end = event["last_identity_frame"]
            reachable = {root, *(i for i in event["observation_ids"] if i in byid)}
            flags = list(event.get("flags", []))
            has_gap = bool(event.get("contains_gap") or event.get("contains_defocus_pause") or late)
            if event["decision"] == "division":
                division = (event["lower_frame"], event["upper_frame"])
        while current:
            end = min(byid[n]["frame"] for n in current)
            if end >= last:
                break
            next_ids = set()
            for oid in current:
                cs = children[oid]
                if not cs:
                    reason = "identity_lost"
                    break
                if len(cs) == 2:
                    if not all(supported(c) for c in cs):
                        reason = "unconfirmed_division_candidate"
                        break
                    if division is None:
                        division = (
                            byid[oid]["frame"],
                            max(confirmation_frame(c) for c in cs)
                            if data["config"].get("tracking", {}).get("adapter") == "cell_lineage"
                            else max(byid[c]["frame"] for c in cs),
                        )
                has_gap = has_gap or any(
                    byid[c]["frame"] - byid[oid]["frame"]
                    != data["config"].get("expected_frame_step", 1)
                    for c in cs
                )
                next_ids.update(cs)
            if reason != "recording_end":
                break
            reachable.update(next_ids)
            current = next_ids
        if data["config"].get("tracking", {}).get("adapter") == "cell_lineage":
            flags = sorted({flag for oid in reachable for flag in byid[oid].get("tracking_flags", [])})
        decision = event["decision"] if event is not None else (
            "division"
            if division
            else (
                "no_division"
                if end == last and reason == "recording_end"
                else "lost"
            )
        )
        if event is not None:
            lower, upper = event["lower_frame"], event["upper_frame"]
        else:
            lower, upper = (
                division if division else (end, next((f for f in frames if f > end), end))
            )
        if decision == "no_division":
            # Recheck even legacy cached events. A final mask alone does not prove
            # continuous observation. Explicit human judgments are applied below.
            observed = {
                n["frame"] for n in (byid[oid] for oid in reachable)
                if n["field"] == field and n["frame"] <= end
                and usable.get((field, n["frame"], structure), True)
                and run_usable.get((field, n["frame"], structure), True)
            }
            gap = first_observation_gap(frames, observed, data["config"].get("expected_frame_step", 1))
            if gap or has_gap or founder["delayed_start"] or end != last or upper != last:
                has_gap = True
                decision, reason = "lost", "incomplete_window"
                lower, upper = gap or (node["frame"], last)
        if data["config"].get("analysis_scope") == "baseline_only":
            decision = "not_assessed"
            reason = "baseline_only"
            lower = upper = founder["baseline_frame"]
        raw_decision = "exclude" if founder.get("excluded_reason") else decision
        raw_lower, raw_upper = lower, upper
        override = data["event_overrides"].get(founder["id"])
        if override:
            decision = override["decision"]
            if decision in {"division", "lost"}:
                lower, upper = override["lower_frame"], override["upper_frame"]
            elif decision == "no_division":
                lower = upper = last
        elif founder.get("excluded_reason"):
            decision = "exclude"

        def seconds(frame):
            return project.frames[(field, frame, structure)]["time_s"]

        lo, hi = seconds(lower), seconds(upper)
        raw_lo, raw_hi = seconds(raw_lower), seconds(raw_upper)
        last_nodes = [byid[n] for n in reachable if byid[n]["frame"] == end]
        last_x = (
            sum(n["x"] for n in last_nodes) / len(last_nodes)
            if last_nodes
            else node["x"]
        )
        last_y = (
            sum(n["y"] for n in last_nodes) / len(last_nodes)
            if last_nodes
            else node["y"]
        )
        row = {
            **founder,
            "last_x": last_x,
            "last_y": last_y,
            "initial_x": node["x"],
            "initial_y": node["y"],
            "contains_tracking_gap": has_gap,
            "condition": project.config.get("conditions", {}).get(field, "Unassigned"),
            "biological_replicate": project.config.get("biological_replicates", {}).get(
                field
            ),
            "raw_decision": raw_decision,
            "raw_lower_frame": raw_lower,
            "raw_upper_frame": raw_upper,
            "raw_division_midpoint_s": (
                (raw_lo + raw_hi) / 2
                if raw_decision == "division" and raw_lo is not None and raw_hi is not None
                else None
            ),
            "decision": decision,
            "reviewed": bool(override),
            "lower_frame": lower,
            "upper_frame": upper,
            "lower_s": lo,
            "upper_s": hi,
            "division_midpoint_s": (
                (lo + hi) / 2
                if decision == "division" and lo is not None and hi is not None
                else None
            ),
            "last_identity_frame": end,
            "tracking_end_reason": reason,
            "flags": flags,
            "observation_ids": sorted(reachable, key=lambda n: (byid[n]["frame"], n)),
            "note": override.get("note", "") if override else "",
            "review_confidence": override.get("confidence", "") if override else "",
            "review_exclude_reason": override.get("exclude_reason", "") if override else "",
            "failure_tags": list(override.get("failure_tags") or []) if override else [],
            "primary_tag": override.get("primary_tag") if override else None,
            "doublet_override": override.get("doublet_override") if override else None,
            "pi_override": override.get("pi_override") if override else None,
            "review_actor": override.get("actor", "") if override else "",
            "review_source": override.get("source_viewer", "") if override else "",
            "review_required": not bool(override),
        }
        if data.get("graph_scope") == "unified" or has_event_fields(evidence or {}):
            row.update(project_event(evidence or {}, decision, upper))
        output.append(row)
    return output
