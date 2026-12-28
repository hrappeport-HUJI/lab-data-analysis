"""The unified event contract uses acquisition frames until cache publication."""
import csv

from ..storage import atomic_path
from .septum_filament import band


ENGINE_SCHEMA = 1
FRAME_FIELDS = (
    "first_kink_frame", "visible_septum_frame", "physical_separation_frame",
    "confirmation_frame", "division_frame", "raw_division_frame", "filament_onset_frame",
)
EVENT_FIELDS = FRAME_FIELDS + (
    "control_median_division_length_px", "rel_cutoff_2x", "relative_2x_control",
    "max_length_px", "fixed_band", "morphology",
)
_ALIASES = {
    "first_kink_frame": "div_frame_kink",
    "visible_septum_frame": "div_frame_septum",
    "physical_separation_frame": "div_frame_separation",
    "filament_onset_frame": "filament_onset",
}


def consensus(kink, separation, step=1):
    """Date a confirmed separation, independently of visible septum evidence."""
    if separation is None or kink is None:
        return separation
    return min(kink + 2 * step, separation)


def event_scalars(event, control):
    """Only accepted unsplit observations carry single-object measurements."""
    singles = [o for o in event.observations if o.area and o.outcome == "continue"
               and o.length is not None]
    longest = max(singles, key=lambda o: o.length, default=None)  # first on ties
    peak = max((o.length for o in singles if o.morphology == "continuous"), default=None)
    raw = consensus(event.div_frame_kink, event.div_frame_separation, event.expected_frame_step)
    return dict(
        first_kink_frame=event.div_frame_kink, visible_septum_frame=event.div_frame_septum,
        physical_separation_frame=event.div_frame_separation, confirmation_frame=event.confirmation_frame,
        raw_division_frame=raw, division_frame=event.upper_frame if event.decision == "division" else None,
        control_median_division_length_px=control, rel_cutoff_2x=None if control is None else 2 * control,
        relative_2x_control=None if control is None else event.filament_onset is not None,
        filament_onset_frame=None if control is None else event.filament_onset,
        max_length_px=peak, fixed_band=None if peak is None else band(peak),
        morphology=longest.morphology if longest else None,
    )


def has_event_fields(row):
    """Distinguish unified evidence (including early runs) from legacy presets."""
    return "first_kink_frame" in row or "div_frame_separation" in row


def project_event(event, decision, upper, *, timeline=None):
    """Retain frozen evidence, including aliases in earlier unified runs."""
    values = {key: event.get(key) for key in EVENT_FIELDS}
    for key, alias in _ALIASES.items():
        if key not in event:
            values[key] = event.get(alias)
    if "raw_division_frame" not in event:
        values["raw_division_frame"] = event.get("division_frame")
    values["division_frame"] = upper if decision == "division" else None
    if timeline is not None:
        for key in FRAME_FIELDS:
            values[key] = timeline.get(values[key])
    return values


def filament_rows(result):
    """Independent candidates have field-local track IDs, never founder IDs."""
    for event in result.filaments:
        yield dict(field=result.field, track_id=event.founder_id, first_frame=event.observations[0].frame,
                   last_valid_frame=event.last_valid_frame, decision=event.decision,
                   **event_scalars(event, result.control_median_division_length))


def write_filament_tracks(path, rows):
    fields = ("field", "track_id", "first_frame", "last_valid_frame", "decision", *EVENT_FIELDS)
    with atomic_path(path) as tmp, tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
