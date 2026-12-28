"""Translate streaming tracker evidence into canonical project observations."""
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..events import first_observation_gap
from ..storage import digest, file_digest
from .tracker import Action, PositionTracker, associate


def engine_digest(options):
    sources = {p.name: file_digest(p) for p in Path(__file__).parent.glob("*.py")}
    return digest({"sources": sources, "options": options})


def _links_by_source(links):
    # A JSON configuration can supply [from_frame, from_id, to_frame, to_id] rows.
    if isinstance(links, list):
        grouped = defaultdict(list)
        for frame, label, target_frame, target_label in links:
            grouped[frame, label].append((target_frame, target_label))
        return grouped
    return links


def _original(ids, label):
    return int(ids[label]) if ids is not None else int(label)


class UnifiedEvents:
    """Replay one field, retaining only canonical IDs for accepted observations.

    An optional graph supplies links keyed by previous acquisition frame and
    original filtered label. Each target is a (frame, original label) pair.
    Graph links still pass through ownership, optics and morphology checks.
    """

    def __init__(self, field, fi, frames, *, expected_frame_step=1, baseline_only=False,
                 adapter=associate, links=None, **options):
        self.frames = frames
        self.fi = fi
        self.field = field
        self.baseline_only = baseline_only
        self.links = _links_by_source(links)
        self.previous_ids = None
        self.tracker = PositionTracker(field, expected_frame_step=expected_frame_step,
                                       adapter=self._replay if links is not None else adapter, **options)
        self.ids = {}
        self.roots = {}
        self.accepted = set()

    def _replay(self, pair):
        current = {_original(self.current_ids, k): k for k in np.flatnonzero(pair.areas).tolist()}
        actions = {}
        for t in pair.predicted:
            previous = self.tracker.active[t].event.observations[-1]
            targets = {}
            if previous.source == "filtered":
                for k in previous.labels:
                    source = (previous.frame, _original(self.previous_ids, k))
                    for frame, label in self.links.get(source, ()):
                        if frame != pair.frame or label not in current:
                            raise ValueError("Graph link targets an absent frame or label")
                        targets[current[label]] = None
            if not targets:
                actions[t] = Action("exit", reason="missing_link")
            else:
                actions[t] = Action("continue" if len(targets) == 1 else "divide", tuple(targets))
        return actions

    def start(self, frame, pair, image, nodes, founders):
        by_id = {f["observation_id"]: f for f in founders}
        self.roots = {n["label"]: by_id[n["id"]] for n in nodes}
        self.ids = {label: [] for label in self.roots}
        return self.update(frame, pair, image, nodes)

    def skip(self, frame):
        self.tracker.skip(frame)

    def update(self, frame, pair, image, nodes, *, time_s=None, shift=None):
        """Return a derived plane and rebuilt nodes only if recovery adds pixels."""
        from ..pipeline import _extract_nodes

        self.current_ids = pair.filtered_ids
        labels = pair.labels_filtered
        raw = labels if pair.labels_raw is None else pair.labels_raw
        quality = self.tracker.update(frame, labels, raw, image, shift=shift)
        self.previous_ids = self.current_ids
        derived = None
        recovered = {}
        sources = {}
        next_id = int(labels.max(initial=0))
        for t, points in self.tracker.recovered.items():
            if t not in self.roots:
                continue
            obs = self.tracker.founders[t].observations[-1]
            if obs.frame != frame or not obs.area:
                continue
            # A verified eroded remnant retains its own pixels and ID. Add only
            # vacant pixels to the derived plane, and assign both pieces together.
            values = labels[tuple(points.T)]
            ids = np.unique(values[values > 0]).tolist()
            vacant = points[values == 0]
            if len(vacant):
                if derived is None:
                    derived = labels.copy()
                next_id += 1
                derived[tuple(vacant.T)] = next_id
                ids.append(next_id)
                sources[next_id] = (obs.source, _original(pair.raw_ids, obs.labels[0]) if obs.labels else None)
            recovered[t] = ids

        if derived is not None:
            filename = f"derived/{self.fi:04}_{frame:09}.npz"
            nodes = _extract_nodes(derived, self.fi, self.field, frame, time_s, filename)
        by_label = {}
        for node in nodes:
            k = node["label"]
            if k in sources:
                source, original = sources[k]
            else:
                source, original = "filtered", _original(pair.filtered_ids, k)
            node.update(source=source, original_label=original)
            by_label[k] = node["id"]
        self.accepted.clear()
        for t, event in self.tracker.founders.items():
            obs = event.observations[-1]
            if obs.frame == frame and obs.area:
                accepted = [by_label[k] for k in recovered.get(t, obs.labels)]
                self.ids[t].extend(accepted)
                self.accepted.update(accepted)
        return derived, nodes, asdict(quality)

    def evidence(self):
        result = self.tracker.result
        return dict(quality=[asdict(q) for q in result.quality], seed_audit=result.seed_audit,
                    founders={self.roots[e.founder_id]["id"]: asdict(e) for e in result.founders},
                    filaments=[asdict(e) for e in result.filaments])

    def finish(self, final):
        result = self.tracker.finish()
        events = {}
        for event, row in zip(result.founders, result.rows()):
            t = event.founder_id
            founder = self.roots[t]
            base = founder["baseline_frame"]
            last = event.last_valid_frame if event.last_valid_frame is not None else base
            decision = row["decision"]
            gap = first_observation_gap(self.frames, set(row["observed_frames"]), self.tracker.step)
            contains_gap = bool(event.gaps or founder["delayed_start"])
            if decision == "no_division" and (gap or contains_gap or last != final):
                decision, contains_gap = "lost", True
            lower, upper = last, next((f for f in self.frames if f > last), last)
            reason = event.flags[-1] if event.flags else "identity_lost"
            if self.baseline_only:
                decision, reason = "not_assessed", "baseline_only"
                lower = upper = base
            elif founder.get("excluded_reason") or decision == "exclude":
                decision = "exclude"
                reason = founder.get("excluded_reason") or reason
                founder["excluded_reason"] = reason
            elif decision == "division":
                lower, upper = row["lower_frame"], row["upper_frame"]
                reason = "confirmed_division"
            elif decision == "no_division":
                lower = upper = final
                reason = "recording_end"
            elif "unconfirmed_division" in event.flags:
                reason = "unconfirmed_division_candidate"
                upper = event.split_frame if event.split_frame is not None else last
                lower = max((o.frame for o in event.observations if o.area and o.frame < upper), default=base)
                last = lower
            elif gap:
                lower, upper = gap
                if founder["delayed_start"]:
                    reason = "incomplete_window"
            areas = [o.area for o in event.observations if o.area]
            events[founder["id"]] = dict(
                decision=decision, lower_frame=lower, upper_frame=upper, last_identity_frame=last,
                tracking_end_reason=reason, contains_gap=contains_gap, flags=row["flags"],
                is_doublet=row["is_doublet"], observation_ids=self.ids[t],
                area0=areas[0] if areas else None, max_area=max(areas, default=None),
                last_area=areas[-1] if areas else None,
                growth_ratio=round(max(areas)/areas[0], 4) if areas else None,
                div_frame_kink=row["div_frame_kink"], div_frame_septum=row["div_frame_septum"],
                div_frame_separation=row["div_frame_separation"], confirmation_frame=row["confirmation_frame"],
                division_frame=row["division_frame"] if decision == "division" else None,
                filament_onset=row["filament_onset"],
                max_length_px=row["max_length_px"], fixed_band=row["fixed_band"],
                relative_2x_control=row["relative_2x_control"],
                control_median_division_length_px=row["control_median_division_length_px"],
            )
        return events
