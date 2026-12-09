import json
import math

import numpy as np
import pytest
from scipy.spatial import cKDTree
from skimage.measure import find_contours

from microscopy import cell_length as cl


def tube_mask(length, width, turn=0.0, rot=0.3):
    """Binary mask of a bent spherocylinder with known centerline length (caps included)."""
    s = np.linspace(0, length - width, int((length - width) * 4) + 2)
    theta = turn * math.pi * s / max(s[-1], 1) + rot
    x = np.cumsum(np.cos(theta)) * (s[1] - s[0])
    y = np.cumsum(np.sin(theta)) * (s[1] - s[0])
    pad = int(width) + 4
    h, w = int(np.ptp(y)) + 2 * pad, int(np.ptp(x)) + 2 * pad
    yy, xx = np.mgrid[0:h, 0:w]
    d, _ = cKDTree(np.c_[y - y.min() + pad, x - x.min() + pad]).query(np.c_[yy.ravel(), xx.ravel()])
    return d.reshape(h, w) < width / 2


def tube(length, width, turn=0.0, rot=0.3, origin=(0, 0)):
    """Outline polygons of a bent spherocylinder with known centerline length (caps included)."""
    mask = tube_mask(length, width, turn=turn, rot=rot)
    return [(c[:, ::-1] + origin).tolist() for c in find_contours(np.pad(mask, 1).astype(float), 0.5)]


@pytest.mark.parametrize("length,turn", [(60, 0), (120, 0.5), (120, 1.0), (300, 1.5)])
def test_bent_rods_keep_their_length_and_width(length, turn):
    m = cl.measure_outline(tube(length, 14, turn))
    assert m["skeleton_ends"] == 2 and m["n_parts"] == 1
    assert m["centerline_px"] == pytest.approx(length, rel=0.03)
    assert m["fit_width_px"] == pytest.approx(14, abs=0.6)
    assert cl.area_length(m["area_px"], 14) == pytest.approx(length, rel=0.03)


def test_measure_mask_matches_tight_cropped_mask():
    mask = tube_mask(140, 14, turn=0.6)
    ys, xs = np.nonzero(mask)
    tight = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    m_pad = cl.measure_mask(mask)
    m_tight = cl.measure_mask(tight)
    assert m_pad == m_tight
    assert m_tight["centerline_px"] == pytest.approx(140, rel=0.03)
    assert m_tight["fit_width_px"] == pytest.approx(14, abs=0.6)
    assert cl.measure_mask(np.zeros((10, 10), bool)) is None


def test_duplicate_polygons_do_not_cancel_and_holes_are_cut():
    poly = tube(80, 14)
    assert cl.measure_outline(poly + poly)["area_px"] == cl.measure_outline(poly)["area_px"]
    square = [[0, 0], [40, 0], [40, 40], [0, 40]]
    hole = [[10, 10], [30, 10], [30, 30], [10, 30]]
    mask, _ = cl.rasterize([square, hole])
    assert mask.sum() < cl.rasterize([square])[0].sum() - 300


def test_narrow_waist_lowers_constriction():
    yy, xx = np.mgrid[0:40, 0:140]
    rod = lambda x0, x1: (np.hypot(np.clip(xx, x0, x1) - xx, yy - 20) < 7)
    mask = rod(17, 63) | rod(73, 119)
    mask[17:24, 60:80] = True  # septum: a 7 px neck between two 14 px wide cells
    polys = [c[:, ::-1].tolist() for c in find_contours(np.pad(mask, 1).astype(float), 0.5)]
    joined = cl.measure_outline(polys)
    single = cl.measure_outline(tube(116, 14, rot=0))
    assert joined["n_parts"] == 1
    assert joined["constriction"] < 0.75 < 0.9 < single["constriction"]


def _cache(tmp_path, tracks, times):
    folder = tmp_path / "0"
    folder.mkdir()
    records, frames = [], {}
    for idx, (decision, lengths) in enumerate(tracks):
        last = len(lengths) - 1
        records.append(
            dict(
                founder_id=f"F{idx}",
                decision=decision,
                baseline_frame=0,
                last_single_frame=last if decision == "divided" else None,
                last_valid_frame=last,
            )
        )
        for f, length in enumerate(lengths):
            if length:
                frames.setdefault(f, {})[str(idx)] = tube(length, 14, origin=(0, 200 * idx))
    (folder / "tracking.json").write_text(json.dumps(dict(times=times, records=records, condition="c")))
    for f in range(len(times)):
        (folder / f"a-{f}.json").write_text(json.dumps(frames.get(f, {})))
    return tmp_path


def test_founder_summary_flags_filaments_and_ignores_one_frame_glitches(tmp_path):
    times = [i * 600 for i in range(10)]
    grow = [round(30 * 2 ** (i / 6)) for i in range(10)]
    tracks = [("divided", grow) for _ in range(12)]
    tracks.append(("unresolved", [round(30 * 2 ** (i / 2.2)) for i in range(10)]))  # keeps elongating
    glitchy = list(grow)
    glitchy[5] = 16
    tracks.append(("divided", glitchy))
    root = _cache(tmp_path, tracks, times)
    rows, founders = cl.summarize(cl.position_lengths(root / "0"))
    by = {f["founder_id"]: f for f in founders}
    assert by["F0"]["flags"] == ""
    assert by["F0"]["growth_rate_per_h"] == pytest.approx(math.log(2), rel=0.1)
    assert by["F0"]["width_px"] == pytest.approx(14, abs=0.6)
    assert {"filament", "long_no_division"} <= set(by["F12"]["flags"].split())
    assert by["F13"]["glitch_frames"] == 1 and by["F13"]["flags"] == ""


def test_cli_writes_tables_and_figure(tmp_path):
    times = [i * 600 for i in range(6)]
    root = _cache(tmp_path, [("divided", [30, 33, 36, 40, 44, 48])] * 3, times)
    cl.main([str(root), "--out", str(tmp_path / "out"), "--um-per-px", "0.065"])
    header = (tmp_path / "out" / "founders.csv").read_text().splitlines()[0]
    assert "last_length_px" in header and "last_length_um" in header and "flags" in header
    assert (tmp_path / "out" / "length_traces.png").stat().st_size > 0
