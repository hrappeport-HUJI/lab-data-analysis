"""Streaming registered founder tracker. Adapter inputs and outputs use raw pixel coordinates."""
from collections import Counter
from dataclasses import dataclass, field, asdict, replace
from typing import Protocol

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from skimage.feature import match_template

from .contract import consensus, event_scalars
from .faint_recovery import cell_optics, crop, darkness, early, gate, phase_support, recover
from .registration import Shift, optical_qc, prepare, register
from .septum_filament import agar, band, could_be_long, profile


@dataclass
class Observation:
    frame: int
    outcome: str
    labels: tuple = ()
    source: str = "filtered"
    area: int = 0
    length: float | None = None
    waist: float | None = None
    solidity: float | None = None
    septum_prominence: float | None = None
    ridges: tuple = ()
    morphology: str | None = None
    length_band: str | None = None
    relative: bool | None = None


@dataclass
class Event:
    field: str
    founder_id: int
    founder_label: int
    initial_x: float
    initial_y: float
    decision: str = "lost"
    lower_frame: int | None = None
    upper_frame: int | None = None
    div_frame_kink: int | None = None
    div_frame_septum: int | None = None
    div_frame_separation: int | None = None
    confirmation_frame: int | None = None
    deltas: dict = field(default_factory=dict)
    last_valid_frame: int | None = None
    filament_onset: int | None = None
    flags: list = field(default_factory=list)
    gaps: list = field(default_factory=list)
    observations: list = field(default_factory=list)
    partner_id: int | None = None
    phase_votes: list = field(default_factory=list)
    diagnostics: list = field(default_factory=list)
    split_frame: int | None = None
    expected_frame_step: int = 1

    def flag(self, name):
        if name and name not in self.flags:
            self.flags.append(name)


@dataclass
class PositionResult:
    field: str
    frames: list
    quality: list
    founders: list
    filaments: list
    control_median_division_length: float | None
    seed_audit: dict = field(default_factory=dict)

    def rows(self):
        # Also protect exports of cached events after a terminal refit.
        suppressed = {member for e in self.founders if e.partner_id is not None
                      and (e.decision == "division" or "pair_growth" in e.flags or "pair_split" in e.flags)
                      for member in (e.founder_id, e.partner_id)}
        for event in self.founders:
            if event.founder_id in suppressed:
                event = replace(event, decision="exclude", upper_frame=None, lower_frame=None,
                                div_frame_kink=None, div_frame_septum=None, div_frame_separation=None,
                                confirmation_frame=None, deltas={})
            row = asdict(event)
            row.pop("observations")
            accepted = [o for o in event.observations if o.area]
            row.update(founder_id=f"Pos{self.field}-F{event.founder_id}",
                       first_kink_or_constriction=event.div_frame_kink, visible_septum=event.div_frame_septum,
                       physical_separation=event.div_frame_separation, contains_gap=bool(event.gaps),
                       observed_frames=[o.frame for o in accepted], is_doublet="f0_doublet" in event.flags,
                       last_identity_frame=event.last_valid_frame,
                       **event_scalars(event, self.control_median_division_length))
            yield row


@dataclass
class Pair:
    frame: int
    shift: Shift
    previous: np.ndarray
    current: np.ndarray
    predicted: dict  # track id -> registered (N, 2) pixel coordinates
    boxes: list
    areas: np.ndarray
    centers: np.ndarray


@dataclass(frozen=True)
class Action:
    outcome: str
    labels: tuple = ()
    reason: str | None = None


class Adapter(Protocol):
    """Stateful challengers can buffer or pre-solve a sequence and replay these actions."""
    def __call__(self, pair: Pair) -> dict[int, Action]: ...


def _assign(scores):
    """Maximum weight one-to-one links, allowing every row a private null link."""
    rows = list(scores)
    cols = sorted({k for row in scores.values() for k in row})
    index = {k: j for j, k in enumerate(cols)}
    a = np.zeros((len(rows), len(cols)+len(rows)))
    for i, t in enumerate(rows):
        for k, v in scores[t].items():
            a[i, index[k]] = v
    r, c = linear_sum_assignment(a, maximize=True)
    return {rows[i]: cols[j] for i, j in zip(r, c) if a[i, j] > 0}


def _foreign_daughter(pair, t, daughters):
    """Check provenance against *all* prior masks, including retired colonies."""
    offset = np.rint([pair.shift.dy, pair.shift.dx]).astype(int)
    def previous(p):
        q = p + offset
        q = q[((q >= 0) & (q < pair.previous.shape)).all(axis=1)]
        return pair.previous[tuple(q.T)]
    parent = np.unique(previous(pair.predicted[t]))
    parent = parent[parent != 0]
    if not len(parent):
        return False
    for k in daughters:
        labels = previous(_pixels(pair.current, pair.boxes, k))
        own = np.isin(labels, parent).sum()
        other = np.count_nonzero(labels) - own
        if other > own and other >= pair.areas[k] / 3:
            return True
    return False


def associate(pair: Pair):
    """Global primary links, then a second global pass for unowned daughter masks."""
    scores, owners, out = {}, {}, {}
    for t, p in pair.predicted.items():
        ids, ns = np.unique(pair.current[tuple(p.T)], return_counts=True)
        scores[t] = {}
        for k, n in zip(ids.tolist(), ns.tolist()):
            if not k or n < .12*min(len(p), pair.areas[k]):
                continue
            distance = np.linalg.norm(pair.centers[k] - p.mean(0))
            scores[t][k] = 2*n/(len(p)+pair.areas[k]) + .08/(1+distance/8)
            if n > .23*len(p):
                owners.setdefault(k, []).append(t)
        if not scores[t]:
            edge = p.min() <= 1 or np.any(p.max(0) >= np.array(pair.current.shape)-2)
            out[t] = Action("exit") if edge else Action("abstain", reason="no_overlap")
    first = _assign(scores)
    taken = set(first.values())
    alternatives = {}
    for t, links in scores.items():
        if t in out:
            continue
        area = len(pair.predicted[t])
        k = first.get(t)
        p = pair.predicted[t]
        old = p + np.rint([pair.shift.dy, pair.shift.dx]).astype(int)
        border = old.min() == 0 or np.any(old.max(0) == np.array(pair.current.shape)-1)
        # Clipping can reveal more of the same cell, but cannot explain a
        # large jump dominated by another cell already present in the frame.
        if k is None or len(owners.get(k, [])) > 1 or (
            pair.areas[k] > 1.85*area and (not border or _foreign_daughter(pair, t, (k,)))
        ):
            out[t] = Action("merge/contact")
            continue
        alternatives[t] = {}
        for j, score in links.items():
            if j in taken or len(owners.get(j, [])) > 1:
                continue
            total = pair.areas[k]+pair.areas[j]
            if .62*area <= total <= 1.65*area and min(pair.areas[k], pair.areas[j]) >= .16*total:
                alternatives[t][j] = score
    second = _assign(alternatives)
    for t, links in alternatives.items():
        k = first[t]
        if t in second:
            extra = tuple(j for j in links if j not in second.values() and owners.get(j, [t]) == [t]
                          and sum(j in l for l in alternatives.values()) == 1)
            group = (k, second[t]) + extra
            total = sum(pair.areas[j] for j in group)
            if _foreign_daughter(pair, t, group[:2]):
                out[t] = Action("merge/contact")
            elif len(group) > 4 or total > 1.75*len(pair.predicted[t]):
                reason = "too_many_fragments" if len(group) > 4 else "excessive_area"
                out[t] = Action("abstain", reason=reason)
            else:
                out[t] = Action("divide", group)
        elif pair.areas[k] < .42*len(pair.predicted[t]):
            out[t] = Action("abstain", reason="low_primary_overlap")
        else:
            out[t] = Action("continue", (k,))
    return out


def _validate(actions, pair):
    if actions.keys() != pair.predicted.keys():
        raise ValueError("expected one action per active track")
    used = set()
    for a in actions.values():
        expected = {"continue": (1,), "divide": (2, 3, 4), "merge/contact": (0,), "exit": (0,), "abstain": (0,)}
        if len(a.labels) not in expected.get(a.outcome, ()):
            raise ValueError("invalid action or cardinality")
        for k in a.labels:
            if k in used or not (0 < k < len(pair.areas) and pair.areas[k]):
                raise ValueError("duplicate owner or absent mask")
            used.add(k)
    return used


def _catalog(labels):
    boxes = ndi.find_objects(labels)
    y, x = np.nonzero(labels)
    ids = labels[y, x]
    areas = np.bincount(ids, minlength=1)
    sums = np.column_stack([np.bincount(ids, w, minlength=1) for w in (y, x)])
    return boxes, areas, sums/np.maximum(1, areas[:, None])


def _pixels(plane, boxes, k):
    box = boxes[k-1]
    return np.argwhere(plane[box] == k) + [s.start for s in box]


@dataclass
class Track:
    event: Event
    parts: list
    ratio: float = 1.
    evidence: list = field(default_factory=list)
    residual: np.ndarray = field(default_factory=lambda: np.zeros(2))
    optics: list = field(default_factory=list)
    pending_edge: bool = False

    def gap(self, frame, reason, outcome="abstain"):
        if self.pending_edge:
            self.event.decision = "exclude"
        self.event.gaps.append(frame)
        self.event.flag(reason)
        self.event.observations.append(Observation(frame, outcome, source=reason))

    def predict(self, shift, shape):
        move = self.residual - [shift.dy, shift.dx]
        self.residual = move - np.rint(move)
        p = np.vstack(self.parts) + np.rint(move).astype(int)
        return p[((p >= 0) & (p < shape)).all(axis=1)]


def _persistent(old, new, shift):
    """Require a distinct matching child for both daughters."""
    move = np.array([shift.dy, shift.dx])
    links = np.array([[(cKDTree(b).query(a-move)[0] < 2).mean() for b in new] for a in old])
    return max(min(links[0, 0], links[1, 1]), min(links[0, 1], links[1, 0])) >= .32


def _division(e):
    obs = e.observations
    split = e.split_frame if e.split_frame is not None else obs[-2].frame
    e.decision, e.confirmation_frame = "division", obs[-1].frame
    e.div_frame_separation = split
    base = obs[0]
    for o in obs[1:]:
        grown = o.area >= 1.4*base.area or o.length >= 1.4*base.length
        if o.source != "filtered":
            continue
        if grown and e.div_frame_kink is None and (
            (o.waist < .73 and o.solidity < .94)
            or o.solidity < min(.85, base.solidity-.06)
            or (o.ridges and o.septum_prominence > .23)
        ):
            e.div_frame_kink = o.frame
        if e.div_frame_septum is None and o.ridges:
            e.div_frame_septum = o.frame
    dates = [e.div_frame_kink, e.div_frame_septum, split]
    e.upper_frame = consensus(e.div_frame_kink, split, e.expected_frame_step)
    e.lower_frame = max((o.frame for o in obs if o.frame < e.upper_frame and
                         o.source == "filtered" and o.outcome == "continue"), default=None)
    for key, a, b in [("septum_minus_kink", 1, 0), ("separation_minus_kink", 2, 0),
                      ("separation_minus_septum", 2, 1)]:
        e.deltas[key] = None if dates[a] is None or dates[b] is None else dates[a]-dates[b]
    if None in dates:
        e.flag("incomplete_definitions")
    if any(o.length_band or o.relative for o in obs if o.frame < split):
        e.flag("dividing_filament")


def finalize(e):
    """Re-evaluate the terminal event from its observation evidence, without relinking."""
    if e.decision != "division":
        return
    e.div_frame_kink = e.div_frame_septum = e.div_frame_separation = None
    e.lower_frame = e.upper_frame = e.confirmation_frame = None
    e.deltas.clear()
    e.flags = [k for k in e.flags if k not in ("incomplete_definitions", "dividing_filament")]
    obs = e.observations
    if e.partner_id is not None:
        e.flag("pair_split")
        e.decision = "exclude"
        return
    # A newly attached neighbour can inflate a short stationary rod at contact.
    if max(o.area for o in obs) < 1.4*obs[0].area and not any(o.length_band or o.relative for o in obs[:-2]):
        e.decision = "lost"
        e.flag("insufficient_growth")
        return
    _division(e)


def _measure(parts, image, background):
    points = np.vstack(parts)
    box, mask = crop(points, image.shape)
    diff = image[box] - background(*box)
    joined = mask
    if len(parts) == 2:
        # Connect close masks only for profiling, never for ownership or area.
        joined = ndi.binary_closing(mask, iterations=4) | mask
        if ndi.label(joined, np.ones((3, 3)))[1] > 1:
            a, b = parts
            d, j = cKDTree(a).query(b)
            k = d.argmin()
            line = np.linspace(a[j[k]], b[k], int(2*d[k])+2) - [s.start for s in box]
            joined[tuple(np.rint(line).astype(int).T)] = True
    return box, mask, diff, profile(joined, diff)


def _observe(track, parts, ids, source, frame, image, background, raw, shift, control, measured=None):
    e = track.event
    obs = e.observations
    if len(parts) > 2:
        # Primary and secondary Hungarian matches seed distinct daughters.
        e.flag("fragmented_split")
        groups = parts[:2]
        for fragment in parts[2:]:
            dist = [cKDTree(p).query(fragment)[0].min() for p in groups]
            j = int(np.argmin(dist))
            groups[j] = np.vstack([groups[j], fragment])
        parts = groups
    box, mask, diff, g = measured or _measure(parts, image, background)
    split = len(parts) == 2
    paired = bool(obs and len(track.parts) == 2 and split and _persistent(track.parts, parts, shift))
    if source != "phase":
        track.residual[:] = 0
    track.parts = parts
    e.last_valid_frame = frame
    if e.founder_id > 0 and len(obs) < 6:
        if not obs and _clipped(parts[0], image.shape):
            e.flag("clipped_founder")
        track.evidence.append(early(mask, diff, raw[box], g, len(parts)))
        vote = track.evidence[-1]
        e.diagnostics.append(dict(frame=frame, early=asdict(vote)))
        e.flag(gate(track.evidence))
    outcome = "divide" if split else "continue"
    single = not split and g.morphology == "continuous"
    rel = None if control is None else bool(single and g.length >= 2*control)
    o = Observation(frame, outcome, ids, source, int(mask.sum()), g.length, g.waist, g.solidity,
                    g.prominence, g.ridges, g.morphology, band(g.length) if single else None, rel)
    if (rel and obs and obs[-1].relative and frame - obs[-1].frame == e.expected_frame_step
            and e.filament_onset is None):
        e.filament_onset = obs[-1].frame
    obs.append(o)
    if source != "filtered":
        e.flag("faint_recovered")
    if g.morphology in ("chain", "branched"):
        e.flag(g.morphology)
    if not split:
        track.ratio = darkness(parts[0], image, raw)
    if e.founder_id > 0 and len(obs) <= 6 and (
        sum(s.morphology == "branched" and s.solidity < .75 for s in obs) >= 3
        and any(s.outcome == "divide" for s in obs)
    ):
        e.flag("irregular_composite")
        e.decision = "exclude"
        return False
    if "debris" in e.flags or (e.partner_id is None and "f0_doublet" in e.flags
                               and (split or o.area >= 1.3*obs[0].area)):
        e.decision = "exclude"
        return False
    if track.pending_edge and not paired:
        e.flag("interrupted_daughters")
        e.decision = "exclude"
        return False
    if split and not paired:
        e.flag("split_candidate")
        e.split_frame = frame
    elif not split:
        e.split_frame = None
    if split and "clipped_founder" in e.flags:
        clipped = [_clipped(p, image.shape) for p in parts]
        e.diagnostics.append(dict(frame=frame, clipped=clipped))
        if all(clipped):
            e.flag("clipped_daughters")
            if "fragmented_split" in e.flags:
                e.decision = "exclude"
                return False
            track.pending_edge = True
        if track.pending_edge and any(clipped):
            return True
    if paired and e.partner_id is not None:
        # This track alone now owns two persistent children. The F0 partner
        # has always had its own primary link, never one of these children.
        e.flag("new_member_split")
        return False
    if paired and (max(o.area, obs[-2].area) >= 1.35*obs[0].area or
                   any(s.length_band or s.relative for s in obs[:-2])):
        e.decision = "division"
        finalize(e)
        return False
    return True


def _clipped(points, shape):
    return bool(points.min() == 0 or np.any(points.max(axis=0) == np.array(shape)-1))


def _load(source, frame):
    return source(frame) if callable(source) else source[frame]


def _early_phase(active, footprints, image, frame, initial):
    partners, cores = phase_support(footprints, image)
    for t in footprints:
        if t <= 0:
            continue
        e = active[t].event
        vote = dict(frame=frame, partner=partners.get(t), phase_neck=t in cores)
        e.phase_votes.append(vote)
        first = e.phase_votes[0]
        if initial:
            continue
        if vote["partner"] is not None and vote["partner"] == first["partner"]:
            e.partner_id = vote["partner"]
            e.flag("f0_doublet")
        elif vote["phase_neck"] and first["phase_neck"]:
            e.flag("f0_doublet")


def _pair_verdicts(founders, active, frame):
    """Only concurrent accepted footprints contribute to the disjoint union."""
    for t, a in founders.items():
        if a.partner_id is None or t > a.partner_id:
            continue
        b = founders[a.partner_id]
        if t not in active and b.founder_id not in active and a.decision == b.decision == "exclude":
            continue
        members = (a, b)
        growth = (all(e.last_valid_frame == frame for e in members)
                  and sum(e.observations[-1].area for e in members)
                  >= 1.3*sum(e.observations[0].area for e in members))
        split = any("new_member_split" in e.flags for e in members)
        if growth or split:
            for e in members:
                e.decision = "exclude"
                e.flag("pair_growth" if growth else "pair_split")
                active.pop(e.founder_id, None)


def _unique_link(pair, t, k):
    """Reciprocal footprint support, without a competing old or new owner."""
    p = pair.predicted[t]
    values = pair.current[tuple(p.T)]
    if np.any((values != 0) & (values != k)):
        return False
    if 2*(values == k).sum() <= max(len(p), pair.areas[k]):
        return False
    if any(np.any(pair.current[tuple(q.T)] == k) for u, q in pair.predicted.items() if u != t):
        return False
    # A reciprocal link must also identify a single previous filtered owner.
    old = p + np.rint([pair.shift.dy, pair.shift.dx]).astype(int)
    if (old < 0).any() or (old >= pair.previous.shape).any():
        return False
    owners = np.unique(pair.previous[tuple(old.T)])
    return np.count_nonzero(owners) == 1 and not _foreign_daughter(pair, t, (k,))


def _refine(pair, t, track, previous_image, image, used, log):
    """One local translation, using the previous accepted cell as a template."""
    if len(track.parts) != 1 or track.pending_edge:
        return None
    p = track.parts[0]
    # Search the same two-pixel residual allowed by registration consensus.
    radius = 2
    move = -np.rint([pair.shift.dy, pair.shift.dx]).astype(int)
    box, _ = crop(p, image.shape, radius)
    lo = np.array([s.start for s in box]) + move - radius
    hi = np.array([s.stop for s in box]) + move + radius
    if np.any(lo < 0) or np.any(hi > image.shape):
        return None
    patch = image[tuple(map(slice, lo, hi))]
    scores = match_template(patch, previous_image[box])
    dy, dx = np.indices(scores.shape) - radius
    scores[np.hypot(dy, dx) > radius] = -1
    best = float(scores.max())
    log["phase_correlation"] = best
    if best < .9 or np.count_nonzero(np.isclose(scores, best)) != 1:
        return None
    residual = np.array(np.unravel_index(scores.argmax(), scores.shape)) - radius
    log["refinement_yx"] = residual.tolist()
    q = p + move + residual
    candidates = set(np.unique(pair.current[tuple(q.T)]).tolist()) - {0}
    if len(candidates) != 1 or candidates & used:
        return None
    k, = candidates
    shift = replace(pair.shift, dy=-(move[0]+residual[0]), dx=-(move[1]+residual[1]))
    refined = replace(pair, predicted={**pair.predicted, t: q}, shift=shift)
    if not _unique_link(refined, t, k):
        return None
    retry = associate(replace(refined, predicted={t: q}))[t]
    if retry.outcome == "continue" and retry.labels == (k,):
        return k


def _abstentions(actions, pair, active, buckled, prev_image, image, used):
    # Resolve all proposals together so traversal order cannot decide a tie.
    proposals, logs = {}, {}
    for t, action in actions.items():
        if action.outcome != "abstain":
            continue
        tr = active[t]
        ids, counts = np.unique(pair.current[tuple(pair.predicted[t].T)], return_counts=True)
        logs[t] = dict(frame=pair.frame, abstain=action.reason or "adapter",
                       overlaps=dict(zip(map(int, ids), map(int, counts))))
        tr.event.diagnostics.append(logs[t])
        if t not in buckled and not tr.pending_edge:
            k = _refine(pair, t, tr, prev_image, image, used, logs[t])
            if k is not None:
                proposals[t] = k
    counts = Counter(proposals.values())
    for t, k in proposals.items():
        if counts[k] == 1:
            logs[t]["refined_label"] = k
            used.add(k)
        else:
            logs[t]["refinement_veto"] = "contested"
    return logs


def _local_override(pair, t, track, ids, parts, image, raw, qc):
    """A crowded tile is inconclusive only with a stable, unambiguous cell."""
    predicted = pair.predicted[t]
    points = [predicted, *parts]
    tiles = [asdict(qc.tiles[y][x]) for y, x in
             (np.array([p.mean(0) for p in points])*len(qc.tiles)//image.shape).astype(int)]
    record = dict(frame=pair.frame, tiles=tiles, override=False)
    track.event.diagnostics.append(record)
    if (not track.optics or len(ids) != 1 or len(track.parts) != 1
            or not _unique_link(pair, t, ids[0])):
        return False
    ref = np.median(track.optics, axis=0)
    local = [cell_optics(p, image, raw) for p in points]
    record.update(reference=ref.tolist(), local=local)
    record["override"] = all(v is not None and v[0] >= max(.09, .45*ref[0])
                             and v[1] >= max(.003, .45*ref[1]) for v in local)
    return record["override"]


class PositionTracker:
    """One field in acquisition order. Only the most recent planes remain resident."""

    def __init__(self, field="", *, control_median_division_length=None, adapter: Adapter = associate,
                 grid=4, expected_frame_step=1, edge_margin_px=10):
        control = control_median_division_length
        if control is not None and (not np.isfinite(control) or control <= 0):
            raise ValueError("need a positive control length")
        if expected_frame_step < 1 or grid < 1:
            raise ValueError("need a positive frame step and grid size")
        if not np.isfinite(edge_margin_px) or edge_margin_px < 0:
            raise ValueError("need a non-negative edge margin")
        self.edge_margin_px = edge_margin_px
        self.result = PositionResult(str(field), [], [], [], [], control)
        self.step, self.grid, self.adapter = expected_frame_step, grid, adapter
        self.reference, self.active, self.founders = {}, {}, {}
        self.previous = self.prev_labels = self.prev_image = None
        self.recovered = {}

    def _append(self, frame):
        frames = self.result.frames
        if frames and frame <= frames[-1]:
            raise ValueError("need increasing frame numbers")
        frames.append(frame)
        self.recovered.clear()

    def skip(self, frame):
        self._append(frame)
        for track in self.active.values():
            track.gap(frame, "unusable_frame")
        self.active.clear()
        self.previous = self.prev_labels = self.prev_image = None

    def update(self, frame, labels, raw, image, *, bad=False, shift=None):
        self._append(frame)
        result, active, founders = self.result, self.active, self.founders
        frames, control = result.frames, result.control_median_division_length
        index = len(frames) - 1
        reference, grid = self.reference, self.grid
        previous, prev_labels, prev_image = self.previous, self.prev_labels, self.prev_image
        if image.ndim != 2 or image.shape != labels.shape or image.shape != raw.shape:
            raise ValueError("phase and both label planes must be matching 2D arrays")
        boxes, areas, centers = _catalog(labels)
        if shift is None:
            current = prepare(image, centers[areas > 0])
            shift = register(previous, current) if previous is not None else Shift()
        else:
            current = None
        qc = optical_qc(frame, image, raw, shift, reference, grid)
        result.quality.append(qc)
        if bad:
            qc.status = "defocused"
            for row in qc.tiles:
                for tile in row:
                    tile.status = qc.status
        background = agar(image, raw)
        predicted, buckled = {}, set()
        for t, tr in list(active.items()):
            p = tr.predict(shift, labels.shape)
            if frame != frames[index-1]+self.step:
                for missing in range(frames[index-1]+self.step, frame, self.step) or (frame,):
                    tr.gap(missing, "missing_frame")
            elif not len(p):
                tr.gap(frame, "exit", "exit")
            elif (status := qc.local([p.mean(0)], labels.shape)) == "defocused":
                tr.gap(frame, status)
            elif not shift.accepted:
                tr.gap(frame, "registration")
            else:
                if status == "buckled_3d":
                    buckled.add(t)
                predicted[t] = p
                continue
            del active[t]
        used = set()
        if predicted:
            if index < 6:
                _early_phase(active, predicted, image, frame, False)
            pair = Pair(frame, shift, prev_labels, labels, predicted, boxes, areas, centers)
            actions = self.adapter(pair)
            used = _validate(actions, pair)
            abstentions = _abstentions(actions, pair, active, buckled, prev_image, image, used)
            claimed = np.zeros_like(labels, dtype=bool)
            raw_boxes = boxes if raw is labels else ndi.find_objects(raw)
            for t, action in actions.items():
                tr = active[t]
                ids, source = action.labels, "filtered"
                parts = [_pixels(labels, boxes, k) for k in ids]
                if t in abstentions and t not in buckled and not tr.pending_edge:
                    log = abstentions[t]
                    if "refined_label" in log:
                        k = log["refined_label"]
                        parts, ids = [_pixels(labels, boxes, k)], (k,)
                        tr.event.flag("phase_refined")
                    elif "refinement_veto" not in log:
                        rec_pts = predicted[t]
                        ignore_ids = ()
                        if (log.get("abstain") == "low_primary_overlap"
                                and log.get("phase_correlation", 0.0) >= .9
                                and "refinement_yx" in log):
                            cand_pts = predicted[t] + np.asarray(log["refinement_yx"], int)
                            in_bounds = ((cand_pts[:, 0] >= 0) & (cand_pts[:, 0] < labels.shape[0])
                                         & (cand_pts[:, 1] >= 0) & (cand_pts[:, 1] < labels.shape[1]))
                            if in_bounds.all():
                                cids = set(np.unique(labels[tuple(cand_pts.T)]).tolist()) - {0}
                                if cids and not (cids & used) and sum(int(areas[c]) for c in cids) <= len(cand_pts):
                                    rec_pts = cand_pts
                                    ignore_ids = tuple(sorted(cids))
                        found = recover(rec_pts, labels, raw, image, tr.ratio, raw_boxes, claimed, log,
                                        ignore_filtered=ignore_ids)
                        if found:
                            k, p = found
                            self.recovered[t] = p
                            claimed[tuple(p.T)] = True
                            used.update(ignore_ids)
                            parts, source, ids = [p], "raw" if k else "phase", (k,) if k else ()
                if tr.pending_edge and parts and _foreign_daughter(pair, t, ids):
                    tr.gap(frame, "merge/contact", "merge/contact")
                    del active[t]
                    continue
                if not parts:
                    tr.gap(frame, "buckled_3d" if t in buckled else action.outcome, action.outcome)
                    del active[t]
                    continue
                status = qc.local([p.mean(0) for p in parts], labels.shape)
                if status == "defocused":
                    tr.gap(frame, status)
                elif ((t in buckled or status == "buckled_3d") and
                      (source != "filtered" or not _local_override(pair, t, tr, ids, parts, image, raw, qc))):
                    tr.gap(frame, "buckled_3d")
                else:
                    if t in buckled or status == "buckled_3d":
                        tr.event.flag("local_optics_override")
                    elif len(parts) == 1 and source == "filtered":
                        optics = cell_optics(parts[0], image, raw)
                        if optics is not None:
                            tr.optics.append(optics)
                    if _observe(tr, parts, ids, source, frame, image, background, raw, shift, control):
                        continue
                del active[t]
            _pair_verdicts(founders, active, frame)
        # Discover long objects independently even after founder tracking has stopped.
        minimum = min(100, 2*control) if control else 100
        if not index and areas.any():
            log_areas = np.log(areas[areas > 0])
            median = np.median(log_areas)
            small_limit = median - 3 * 1.4826 * np.median(np.abs(log_areas - median))
        for k, box in enumerate(boxes, 1):
            if box is None or k in used:
                continue
            if index and areas[k] < minimum:
                continue
            if index and sum(s.stop-s.start for s in box) < .7*minimum:
                continue
            status = qc.local([centers[k]], labels.shape)
            if index and status != "usable":
                continue
            p = _pixels(labels, boxes, k)
            if index and not could_be_long(p, minimum):
                continue
            measured = _measure([p], image, background) if status == "usable" else None
            if index and measured[-1].length < minimum:
                continue
            t = -(len(result.filaments)+1) if index else k
            y, x = centers[k]
            e = Event(result.field, t, k, float(x), float(y), expected_frame_step=self.step)
            if not index:
                if min(x, y, labels.shape[1] - 1 - x, labels.shape[0] - 1 - y) < self.edge_margin_px:
                    e.flag("edge_centroid")
                if np.log(areas[k]) < small_limit:
                    e.flag("small_f0")
            (result.filaments if index else result.founders).append(e)
            tr = Track(e, [p])
            if status != "usable":
                tr.gap(frame, status)
            elif _observe(tr, [p], (k,), "filtered", frame, image, background, raw, shift, control, measured):
                active[t] = tr
                optics = cell_optics(p, image, raw)
                if optics is not None:
                    tr.optics.append(optics)
        if not index:
            self.founders = {e.founder_id: e for e in result.founders}
            result.seed_audit = dict(raw_ids=np.unique(raw[raw > 0]).tolist(),
                                     filtered_ids=np.flatnonzero(areas).tolist())
            _early_phase(active, {t: tr.parts[0] for t, tr in active.items()}, image, frame, True)
        self.previous, self.prev_labels, self.prev_image = current, labels, image
        return qc

    def finish(self):
        result, active, frames = self.result, self.active, self.result.frames
        if not frames:
            raise ValueError("need at least one frame")
        for t, tr in active.items():
            e = tr.event
            if tr.pending_edge:
                e.decision = "exclude"
            elif any(o.outcome == "divide" for o in e.observations):
                e.flag("unconfirmed_division")
            elif t > 0 and not e.gaps and len(e.observations) == len(frames):
                e.decision = "no_division"
            elif t < 0:
                e.decision = "window_end"
        return result


def run_position(frames, labels_raw, labels_filtered, phase_loader, *, field="",
                 control_median_division_length=None, adapter: Adapter = associate,
                 bad_frames=(), grid=4, shifts=None, expected_frame_step=1, edge_margin_px=10) -> PositionResult:
    """Replay arrays or loaders indexed by acquisition number, optionally with shared shifts."""
    tracker = PositionTracker(field, control_median_division_length=control_median_division_length,
                              adapter=adapter, grid=grid, expected_frame_step=expected_frame_step,
                              edge_margin_px=edge_margin_px)
    for frame in map(int, frames):
        image = np.asarray(_load(phase_loader, frame))
        labels = np.asarray(_load(labels_filtered, frame))
        raw = labels if labels_raw is labels_filtered else np.asarray(_load(labels_raw, frame))
        tracker.update(frame, labels, raw, image, bad=frame in bad_frames,
                       shift=None if shifts is None else shifts[frame])
    return tracker.finish()
