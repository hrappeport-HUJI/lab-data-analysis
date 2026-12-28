"""Synthetic unified events from observation evidence through both review stores."""
import csv
import shutil
import subprocess
from contextlib import closing
from io import StringIO

import numpy as np
import pytest

from microscopy.analysis import analyze
from microscopy.engine.contract import EVENT_FIELDS, FRAME_FIELDS, consensus, event_scalars
from microscopy.engine.tracker import Event, Observation, finalize
from microscopy.events import summarize
from microscopy.onboarding import run_onboarding
from microscopy.pipeline import run
from microscopy.position_viewer.cache import build_project_viewer_cache
from microscopy.position_viewer.explorer import build_explorer_bundle, export_founders_csv
from microscopy.position_viewer.review_store import apply_standalone_review
from microscopy.position_viewer.server import WEB, PositionDataset
from microscopy.review import materialize, save
from microscopy.storage import read_json
from microscopy.tests.test_unified_engine import division_movie, fixed_movie, neighbours, phase, rod
from microscopy.tests.test_unified_import import movie, project


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("k,s,p,step,date", [
    (4, None, 9, 1, 6), (4, 6, 5, 1, 5), (None, None, 5, 1, 5), (4, 6, 12, 2, 8),
])
def test_refit_dates_and_lower_bound(k, s, p, step, date):
    event = Event("1", 1, 1, 0, 0, decision="division", expected_frame_step=step)
    for frame in range(0, p + 2 * step, step):
        event.observations.append(Observation(
            frame, "divide" if frame >= p else "continue", area=150 if frame else 100, length=30,
            waist=.5 if frame == k else 1, solidity=.9, ridges=(4.,) if frame == s else (),
            septum_prominence=.21,
        ))
    for _ in range(2):
        finalize(event)
        row = event_scalars(event, None)
        assert [row[key] for key in FRAME_FIELDS[:4]] == [k, s, p, p + step]
        assert row["raw_division_frame"] == row["division_frame"] == event.upper_frame == date
        assert event.lower_frame == date - step
    assert consensus(k, None, step) is None
    event.observations[date // step - 1].source = "phase"
    finalize(event)
    assert event.lower_frame == date - 2 * step


@pytest.mark.parametrize("length,expected", [
    (99, None), (100, "100-179"), (179.9, "100-179"), (180, "180-299"),
    (300, "300-400"), (400, "300-400"), (400.1, None), (401, None),
])
def test_peak_continuous_length_and_earliest_unsplit_morphology(length, expected):
    event = Event("1", 1, 1, 0, 0)
    event.observations = [
        Observation(0, "continue", area=20, length=length, morphology="continuous"),
        Observation(1, "continue", area=20, length=450, morphology="chain"),
        Observation(2, "continue", area=20, length=450, morphology="branched"),
        Observation(3, "divide", area=20, length=500, morphology="constricted"),
        Observation(4, "abstain", length=600, morphology="continuous"),
    ]
    row = event_scalars(event, None)
    assert (row["max_length_px"], row["fixed_band"], row["morphology"]) == (length, expected, "chain")
    assert all(row[k] is None for k in ("control_median_division_length_px", "rel_cutoff_2x",
                                        "relative_2x_control", "filament_onset_frame"))


@pytest.mark.parametrize("widths,onset", [([96, 128, 96], None), ([96, 128, 128], 1), ([128, 128], 0)])
def test_control_crossing_needs_two_eligible_frames(widths, onset):
    row, = fixed_movie([rod(w) for w in widths], control_median_division_length=60).rows()
    assert row["rel_cutoff_2x"] == 120
    assert row["relative_2x_control"] is (onset is not None)
    assert row["filament_onset_frame"] == onset
    assert row["morphology"] == "continuous"


def test_chain_cannot_cross_length_threshold():
    m = rod(138)
    image = phase(m)
    image[:, 60:66] = image[:, 128:134] = 120
    row, = fixed_movie([m, m], [image, image], control_median_division_length=50).rows()
    assert row["morphology"] == "chain"
    assert row["max_length_px"] is row["fixed_band"] is row["filament_onset_frame"] is None
    assert row["relative_2x_control"] is False


@pytest.fixture
def sparse_run(tmp_path):
    root = tmp_path / "Δ movie"
    labels, images = division_movie()
    p = project(root, [(im.astype(np.uint16), m, m) for im, m in zip(images, labels)],
                layout="paired", sparse=True, frames=range(0, 14, 2), expected_frame_step=2,
                tracking={"events": "unified", "unified": {"control_median_division_length": 14}})
    result = run(p)
    return root, p, result


def test_confirmation_exclusion_invalidates_automatic_date(sparse_run):
    _, p, result = sparse_run
    rid = result["run_id"]
    event, = result["founder_events"].values()
    assert (event["division_frame"], event["confirmation_frame"]) == (8, 10)
    exclude = dict(type="set_frame_quality", field="1", frame=10, channel="Phase", usable=False)
    row, = summarize(p, materialize(p, rid, [exclude]))
    assert row["decision"] == "lost" and row["division_frame"] is None
    assert row["raw_division_frame"] == 8 and "rerun_needed" in row["flags"]
    later, = summarize(p, materialize(p, rid, [dict(exclude, frame=12)]))
    assert later["decision"] == "division"
    override = dict(type="set_event", founder_id=row["id"], decision="division", lower_frame=4, upper_frame=6)
    reviewed, = summarize(p, materialize(p, rid, [exclude, override]))
    assert (reviewed["division_frame"], reviewed["raw_division_frame"]) == (6, 8)

    cache = build_project_viewer_cache(p.root, p.root.parent / "excluded cache")
    save(p, rid, exclude, 0)
    with closing(PositionDataset([cache], project_dir=p.root, preload_ram=False)) as ds:
        record, = ds.position_data("1")[0]["records"]
        assert record["decision"] == "unresolved" and record["division_frame"] is None
        assert record["raw_division_frame"] == 5
        assert record["confirmation_frame"] == 6


def test_union_timeline_csv_and_review_round_trip(sparse_run):
    root, p, result = sparse_run
    rid = result["run_id"]
    event, = result["founder_events"].values()
    summary, = summarize(p, materialize(p, rid, []))
    assert [event[k] for k in FRAME_FIELDS] == [4, 6, 8, 10, 8, 8, 0]
    assert all(summary[k] == event[k] for k in EVENT_FIELDS)
    snapshot = analyze(p, rid)
    exported, = csv_rows(p.root / "results" / snapshot["result_id"] / "founders.csv")
    assert [exported[k] for k in FRAME_FIELDS] == ["4", "6", "8", "10", "8", "8", "0"]

    cache = build_project_viewer_cache(p.root, root / "project cache")
    out = root / "standalone"
    run_onboarding(p.raw, out, presets=["unified"], masks_dir=root / "masks",
                   frame_interval_s=30, expected_frame_step=2, control_median_division_length=14)
    metrics, = csv_rows(out / "unified_metrics.csv")
    expected = [3, 4, 5, 6, 5, 5, 0]
    assert [metrics[k] for k in FRAME_FIELDS] == list(map(str, expected))
    for folder, binding in [(cache, dict(project_dir=p.root)), (out / "cache", dict(reviews_db=out / "reviews.sqlite"))]:
        meta = read_json(folder / "1/tracking.json")
        assert meta["engine_schema"] == 1 and meta["frames"] == [0, 1, 2, 4, 6, 8, 10, 12]
        record, = meta["records"]
        assert [record[k] for k in FRAME_FIELDS] == expected
        assert record["event_frame"] == 5
        assert all(record[k] == event[k] for k in EVENT_FIELDS if k not in FRAME_FIELDS)
        with closing(PositionDataset([folder], preload_ram=False, **binding)) as ds:
            target = dict(pos="1", founder_id=record["founder_id"])
            assert ds.explorer_bundle("reviewed_only")["n"] == 0
            status, saved = ds.save_review(dict(target, decision="division", expected_revision=0,
                                                 lower_frame_idx=3, upper_frame_idx=4))
            assert status == 200 and saved["founder"]["raw_division_frame"] == 5
            for mode, date in (("adjudicated", 4), ("raw", 5), ("reviewed_only", 4)):
                bundle = ds.explorer_bundle(mode)
                assert bundle["data"]["division_frame"] == [date]
                assert bundle["data"]["raw_division_frame"] == [5]
                assert bundle["data"]["first_kink_frame"] == [3]
                assert bundle["data"]["relative_2x_control"] == [True]
                row, = csv.DictReader(StringIO(ds.export_founders_csv(mode)))
                assert [row[k] for k in FRAME_FIELDS] == ["3", "4", "5", "6", str(date), "5", "0"]
                assert row["fixed_band"] == ""
            _, changed = ds.save_review(dict(target, expected_revision=1, decision="no_division",
                                               full_window_verified=True, pi_override="positive"))
            assert changed["founder"]["division_frame"] is None
            assert changed["founder"]["raw_division_frame"] == 5
            assert ds.explorer_bundle()["data"]["outcome"] == ["no division"]
            _, cleared = ds.save_review(dict(target, action="clear_event", expected_revision=2))
            assert cleared["founder"]["division_frame"] == cleared["founder"]["raw_division_frame"] == 5
            assert ds.explorer_bundle("reviewed_only")["n"] == 0
        assert read_json(folder / "1/tracking.json") == meta


def test_old_and_mixed_cache_optional_filters_and_blank_cells():
    positions = [{"pos": "1"}]
    legacy = dict(founder_id="old", decision="not_grown", x=5, y=4, last_valid_frame=1)
    tracking = {"1": {"times": [0, 1], "records": [legacy]}}
    assert "fixed_band" not in build_explorer_bundle(positions, tracking)["spec"]["filters"]
    row, = csv.DictReader(StringIO(export_founders_csv(positions, tracking)))
    assert all(row[k] == "" for k in EVENT_FIELDS)
    new = dict(legacy, founder_id="new", first_kink_frame=None, fixed_band="180-299",
               morphology="continuous", relative_2x_control=False, raw_division_frame=0)
    assert apply_standalone_review(new, None)["raw_division_frame"] == 0
    tracking["1"]["records"].append(new)
    bundle = build_explorer_bundle(positions, tracking)
    for key in ("fixed_band", "morphology", "relative_2x_control"):
        assert key in bundle["spec"]["filters"]
        assert bundle["data"][key] == [None, new[key]]
    assert "raw_division_frame" not in legacy


def test_two_edge_fragments_and_three_small_objects_remain_reviewable(tmp_path):
    labels = np.zeros((256, 256), np.int32)
    labels[:8, 30:62] = 1
    labels[-8:, 180:212] = 2
    for i in range(3):
        labels[40:44, 35 + i*80:41 + i*80] = i + 3
    for i in range(7):
        y, x = 85 + 45*(i//3), 24 + 72*(i%3)
        labels[y:y+8, x:x+31+i] = i + 6
    result = run(project(tmp_path, movie(labels, labels), layout="paired"))
    assert not any(f["excluded_reason"] for f in result["founders"])
    events = list(result["founder_events"].values())
    assert [i for i, e in enumerate(events, 1) if "edge_centroid" in e["flags"]] == [1, 2]
    assert [i for i, e in enumerate(events, 1) if "small_f0" in e["flags"]] == [3, 4, 5]
    assert all(e["decision"] == "no_division" for e in events)
    disabled = fixed_movie([labels], edge_margin_px=0)
    assert all("edge_centroid" not in e.flags for e in disabled.founders)


def test_valid_clipped_division_survives_baseline_selection(tmp_path):
    labels, _ = division_movie()
    # The first rod touches the edge. The rest are intact and move gradually inward.
    planes = [np.roll(m, -59 + 2*i, axis=0) for i, m in enumerate(labels)]
    p = project(tmp_path, movie(*planes), layout="paired")
    result = run(p)
    event, = result["founder_events"].values()
    assert "edge_centroid" in event["flags"] and "clipped_founder" in event["flags"]
    assert event["decision"] == "division"
    assert event["physical_separation_frame"] == 4


def test_bright_contact_loss_two_continuous_contacts_and_shrinking_pair():
    pair = neighbours()
    merged = rod(48)
    bright = phase(merged)
    bright[merged > 0] = 145
    lost = fixed_movie([pair, pair, merged], [phase(pair), phase(pair), bright])
    assert all(e.decision == "lost" and e.gaps == [2] for e in lost.founders)
    for series in ([pair]*4, [pair, pair, neighbours(44), neighbours(38)]):
        a, b = fixed_movie(series).rows()
        for member in (a, b):
            assert member["is_doublet"] and member["decision"] == "no_division"
            assert member["division_frame"] is None and not member["gaps"]


def test_independent_filament_export_never_enters_founder_counts(tmp_path):
    long = rod(134)
    seed = np.roll(rod(24), 33, axis=0) * 4
    p = project(tmp_path, movie(seed, seed+long, seed+long), layout="paired",
                tracking={"events": "unified", "unified": {"control_median_division_length": 60}})
    result = run(p)
    rid = result["run_id"]
    assert len(result["founder_events"]) == len(result["founders"]) == 1
    snapshot = analyze(p, rid)
    output = p.root / "results" / snapshot["result_id"]
    assert snapshot["founders"] == len(csv_rows(output / "founders.csv")) == 1
    out = tmp_path / "out"
    run_onboarding(p.raw, out, presets=["unified"], masks_dir=tmp_path / "masks",
                   control_median_division_length=60)
    assert len(csv_rows(out / "unified_metrics.csv")) == 1
    assert len(read_json(out / "cache/1/tracking.json")["records"]) == 1
    for folder in (p.run_path(rid), output, out):
        row, = csv_rows(folder / "filament_tracks.csv")
        assert row["first_frame"] == row["filament_onset_frame"] == "1"
        assert row["fixed_band"] == "100-179" and row["morphology"] == "continuous"
        assert row["physical_separation_frame"] == row["division_frame"] == ""
    for path in (p.run_path(rid) / "prepared/0000_evidence.json", out / "cache/1/evidence.json"):
        track, = read_json(path)["filaments"]
        obs = track["observations"][0]
        assert obs["length"] > 100 and obs["source"] == "filtered"
        assert obs["morphology"] == "continuous" and obs["ridges"] == []


@pytest.mark.skipif(not shutil.which("node"), reason="Node unavailable")
def test_card_jumps_to_evidence_including_zero_but_hides_legacy_and_null_markers():
    source = (WEB / "position.js").read_text(encoding="utf-8").split("function histX")[0]
    dom = """
const assert = require("node:assert/strict");
class Element {
  children = [];
  append(...items) { this.children.push(...items); }
  replaceChildren() { this.children = []; }
  all() { return [this, ...this.children.flatMap(x => x.all())]; }
}
const root = new Element(), window = {location:{pathname:"/"}};
const document = {createElement: () => new Element(), getElementById: () => root};
"""
    checks = """
chosen = 0;
const r = {founder_id:"x", decision:"divided", division_frame:1, raw_division_frame:2};
meta = {records:[r], times:[0,1,2,3,4]};
const clicks = [];
jump = async e => clicks.push([e.i,e.t]);
const markers = () => root.all().filter(x => x.textContent?.includes(" · f ") && x.onclick);
card();
assert.equal(markers().length, 0);
Object.assign(r, {first_kink_frame:0, visible_septum_frame:null, physical_separation_frame:3,
                  confirmation_frame:4});
card();
for (const marker of markers()) marker.onclick();
assert.deepEqual(clicks, [[0,0],[0,3],[0,2],[0,4]]);
r.visible_septum_frame = 1;
card();
markers().find(m => m.textContent.startsWith("S ")).onclick();
assert.deepEqual(clicks.at(-1), [0,1]);
"""
    subprocess.run(["node"], input=dom + source + checks, encoding="utf-8", check=True)
