"""Every confirmed failure from the 2026-12 BaCounter audit, on synthetic scans.

| audit case                                   | v1 result          | expected here     |
|----------------------------------------------|--------------------|-------------------|
| 5 cream colonies, amber LB agar              | 1, TNTC (cov 0.96) | 5, ok             |
| 60 colonies, amber agar                      | 6100, TNTC         | ~60, not TNTC     |
| confluent lawn in a round drop               | ok, 1-2            | tntc              |
| blank spot + illumination gradient           | 4                  | 0                 |
| blank spot + faint dried-drop ring           | 11                 | 0                 |
| 1 colony + neighbour colony at the ROI edge  | 2                  | 1 (+ flag)        |
| two touching plates                          | 1 box in the gap   | 2 plates          |
| portrait plate                               | 12 cols on short   | wells labelled ok |
| plate rotated 3 degrees                      | axis-aligned box   | angle ~3, counts  |
"""

from __future__ import annotations

import numpy as np
import pytest

from bacounter.config import PipelineConfig
from bacounter.grid import spot_center
from bacounter.model import Status
from bacounter.pipeline import analyse_image
from bacounter.tests.conftest import AUDIT_SPOTS
from bacounter.tests.synth import PlateSpec, Spot, loaded, make_scan

SIMPLE = {"A1": Spot(n=5), "B3": Spot(n=12), "C5": Spot(lawn=True), "G11": Spot(n=7), "H12": Spot(n=3)}


def _auto(session, well, plate=0):
    return session.plates[plate].spots[well].auto


def _false_positives(session, expected, plate=0):
    return {w: r.auto.raw_count for w, r in session.plates[plate].spots.items()
            if w not in expected and (r.auto.raw_count or r.auto.status not in (Status.EMPTY,))}


def _assert_simple(session, plate=0):
    for well, spec in SIMPLE.items():
        det = _auto(session, well, plate)
        if spec.lawn:
            assert det.status is Status.TNTC, (well, det.status)
        else:
            assert det.raw_count == spec.n and det.status is Status.OK, (well, det.raw_count, det.status)
    assert _false_positives(session, SIMPLE, plate) == {}


# --------------------------------------------------------------------- per-spot audit cases

def test_five_colonies_on_every_agar(audit_plate):
    palette, session, _ = audit_plate
    det = _auto(session, "A1")
    assert det.raw_count == 5 and det.status is Status.OK, palette
    assert det.coverage < 0.3  # v1 reported 0.96 on amber (inverted mask)
    assert _auto(session, "B3").raw_count == 12
    assert _auto(session, "H12").raw_count == 3


def test_sixty_colonies_counted_not_tntc(audit_plate):
    palette, session, _ = audit_plate
    det = _auto(session, "E2")
    assert det.status is not Status.TNTC, palette
    assert abs(det.raw_count - 60) <= 9, (palette, det.raw_count)  # within 15 %


def test_round_drop_lawn_is_tntc(audit_plate):
    palette, session, _ = audit_plate
    det = _auto(session, "C5")
    assert det.status is Status.TNTC, palette
    assert det.coverage > 0.85  # coverage relative to the droplet, not a square cell
    assert det.estimate and det.estimate > 20  # area estimate kept separately
    assert "tntc" in session.plates[0].spots["C5"].qc


def test_dried_drop_ring_is_empty(audit_plate):
    palette, session, _ = audit_plate
    det = _auto(session, "D7")
    assert det.raw_count == 0 and det.status is Status.EMPTY, palette


def test_neighbour_bleed_not_counted(audit_plate):
    palette, session, _ = audit_plate
    rec = session.plates[0].spots["F6"]
    assert rec.auto.raw_count == 1, palette
    assert {"edge_colonies", "neighbour_bleed"} & set(rec.qc)


def test_no_false_positives_with_gradient(audit_plate):
    palette, session, _ = audit_plate
    assert _false_positives(session, AUDIT_SPOTS) == {}, palette


def test_blank_plate_with_strong_gradient_is_all_zero():
    img, _ = make_scan(PlateSpec(spots={}, palette="amber_lb", gradient=80, vignette=40), dpi=600, seed=5)
    session = analyse_image(loaded(img, 600))
    counts = [r.auto.raw_count for r in session.plates[0].spots.values()]
    assert len(counts) == 96 and sum(counts) == 0
    assert all(r.auto.status is Status.EMPTY for r in session.plates[0].spots.values())


# --------------------------------------------------------------------- resolution and calibration

@pytest.mark.parametrize("dpi", [300, 1200])
def test_other_resolutions(dpi):
    img, _ = make_scan(PlateSpec(spots=SIMPLE, palette="chromogenic" if dpi == 1200 else "grey"),
                       dpi=dpi, seed=dpi)
    session = analyse_image(loaded(img, dpi))
    assert session.scan.px_per_mm == pytest.approx(dpi / 25.4)
    assert session.scan.px_per_mm_source == "dpi"
    _assert_simple(session)


def test_missing_dpi_calibrates_from_plate():
    img, _ = make_scan(PlateSpec(spots=SIMPLE, palette="grey"), dpi=300, seed=8)
    session = analyse_image(loaded(img, None))
    assert session.scan.px_per_mm_source == "plate_geometry"
    assert session.scan.px_per_mm == pytest.approx(300 / 25.4, rel=0.02)
    assert session.plates[0].qc == []
    _assert_simple(session)


def test_wrong_dpi_tag_is_overruled_and_flagged():
    img, _ = make_scan(PlateSpec(spots=SIMPLE, palette="grey"), dpi=300, seed=9)
    session = analyse_image(loaded(img, 72))  # an editor's default tag
    assert session.scan.px_per_mm_source == "plate_geometry"
    assert session.scan.px_per_mm == pytest.approx(300 / 25.4, rel=0.02)
    assert "plate_scale_mismatch" in session.plates[0].qc
    _assert_simple(session)


# --------------------------------------------------------------------- geometry

def test_touching_plates_give_two_plates():
    other = {"B2": Spot(n=4), "D9": Spot(n=9)}
    img, _ = make_scan([PlateSpec(spots=SIMPLE, palette="grey"), PlateSpec(spots=other, palette="amber_lb")],
                       dpi=300, layout="touching_column", seed=12)
    session = analyse_image(loaded(img, 300))
    assert len(session.plates) == 2
    _assert_simple(session, plate=0)
    assert _auto(session, "B2", 1).raw_count == 4
    assert _auto(session, "D9", 1).raw_count == 9
    assert _false_positives(session, other, plate=1) == {}


def test_portrait_plate_wells_are_labelled_correctly():
    img, _ = make_scan(PlateSpec(spots=SIMPLE, palette="grey", portrait=True), dpi=300, seed=13)
    session = analyse_image(loaded(img, 300))
    plate = session.plates[0]
    assert plate.orientation == "portrait" and plate.a1_corner == "top-right"
    _assert_simple(session)


def test_portrait_plate_declared_a1_corner():
    from bacounter.pipeline import PlateSpec as Spec

    img, _ = make_scan(PlateSpec(spots=SIMPLE, palette="grey", portrait=True), dpi=300, seed=13)
    wrong = analyse_image(loaded(img, 300), specs={"1": Spec(plate="1", a1_corner="bottom-left")})
    assert wrong.plates[0].a1_source == "plates_csv"
    # Turned 180 degrees from the truth: A1's five colonies now read as H12.
    assert _auto(wrong, "H12").raw_count == 5


def test_rotated_plate():
    img, truth = make_scan(PlateSpec(spots=SIMPLE, palette="amber_lb", angle_deg=3.0), dpi=600, seed=14)
    session = analyse_image(loaded(img, 600))
    plate = session.plates[0]
    assert plate.angle_deg == pytest.approx(3.0, abs=0.3)
    _assert_simple(session)
    a1 = np.asarray(spot_center(plate.grid, 0, 0))
    assert np.hypot(*(a1 - np.asarray(truth[0]["A1"]["center_px"]))) / session.scan.px_per_mm < 0.6


def test_grid_refines_to_where_the_pinner_hit():
    rng = np.random.default_rng(1)
    spots = {}
    for r in "ABCDEFGH":
        for c in range(1, 13):
            spots[f"{r}{c}"] = Spot(lawn=True) if rng.random() < 0.25 else Spot(n=int(rng.integers(0, 10)))
    img, truth = make_scan(PlateSpec(spots=spots, palette="grey", grid_shift_mm=(1.2, -0.8), pitch_mm=9.05),
                           dpi=300, seed=15)
    session = analyse_image(loaded(img, 300))
    plate = session.plates[0]
    assert plate.grid.source == "refined"
    assert plate.grid.residual_mm is not None and plate.grid.residual_mm < 0.5
    ppm = session.scan.px_per_mm
    errs = [np.hypot(*(np.asarray(spot_center(plate.grid, ord(w[0]) - 65, int(w[1:]) - 1))
                       - np.asarray(truth[0][w]["center_px"]))) / ppm for w in spots]
    assert max(errs) < 0.5
    wrong = [w for w, s in spots.items()
             if (s.lawn and plate.spots[w].auto.status is not Status.TNTC)
             or (not s.lawn and plate.spots[w].auto.raw_count != s.n)]
    assert len(wrong) <= 2, wrong


# --------------------------------------------------------------------- per-experiment cutoffs

def test_cutoffs_are_per_experiment_and_never_clobber_raw_counts():
    from bacounter.export import display_value, spot_rows

    spots = {"A1": Spot(n=40, colony_d_mm=0.5), "B1": Spot(n=5), "C1": Spot(lawn=True)}
    img, _ = make_scan(PlateSpec(spots=spots, palette="grey"), dpi=300, seed=16)
    lenient = analyse_image(loaded(img, 300))
    strict_cfg = PipelineConfig.from_dict({"count": {"countable_max": 30},
                                           "export": {"dense_value": "label", "tntc_value": "estimate"}})
    strict = analyse_image(loaded(img, 300), strict_cfg)
    a_len, a_str = _auto(lenient, "A1"), _auto(strict, "A1")
    assert a_len.status is Status.OK and a_str.status is Status.DENSE
    assert a_len.raw_count == a_str.raw_count and abs(a_str.raw_count - 40) <= 6
    assert lenient.config_hash != strict.config_hash
    rows = {r["well"]: r for r in spot_rows(strict, "scan", strict_cfg)}
    assert rows["A1"]["value"] == "DENSE" and rows["A1"]["raw_count"] == a_str.raw_count
    assert rows["C1"]["status"] == "tntc" and isinstance(rows["C1"]["value"], int)
    assert rows["C1"]["estimate"] is not None
    default_rows = {r["well"]: r for r in spot_rows(lenient, "scan", PipelineConfig())}
    assert default_rows["C1"]["value"] == "TNTC" and default_rows["A1"]["value"] == a_len.raw_count
    assert display_value(lenient.plates[0].spots["B1"].final(), PipelineConfig().export) == 5
