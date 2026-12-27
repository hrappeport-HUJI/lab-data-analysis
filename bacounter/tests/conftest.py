"""Shared synthetic fixtures (session-scoped: each scan is rendered and analysed once)."""

from __future__ import annotations

import warnings

import pytest

from bacounter.pipeline import analyse_image
from bacounter.tests.synth import PlateSpec, Spot, loaded, make_scan, write_tiff

warnings.filterwarnings("ignore", category=FutureWarning, module="skimage")

# One plate carrying every per-spot failure case from the 2026-12 audit.
AUDIT_SPOTS = {
    "A1": Spot(n=5),
    "B3": Spot(n=12),
    "C5": Spot(lawn=True),
    "D7": Spot(ring=True),
    "E2": Spot(n=60, colony_d_mm=0.45, sep_factor=1.0),
    "F6": Spot(n=1, extra_mm=[(4.0, 0.0)]),
    "H12": Spot(n=3),
}


@pytest.fixture(scope="session", params=["amber_lb", "grey", "chromogenic"])
def audit_plate(request):
    img, truth = make_scan(PlateSpec(spots=AUDIT_SPOTS, palette=request.param, gradient=40, vignette=20),
                           dpi=600, seed=11)
    session = analyse_image(loaded(img, 600))
    return request.param, session, truth[0]


@pytest.fixture(scope="session")
def small_scan_files(tmp_path_factory):
    """Two 300-dpi scans on disk with DPI tags, a plates.csv and a dilution_plates.csv."""
    root = tmp_path_factory.mktemp("spotplates")
    scans = root / "scans"
    scans.mkdir()
    spots_a = {
        "A1": Spot(n=40, colony_d_mm=0.5), "B1": Spot(n=5), "C1": Spot(n=1),
        "A2": Spot(lawn=True), "B2": Spot(n=8), "C2": Spot(n=8),
        "D4": Spot(n=3), "F6": Spot(n=1, extra_mm=[(4.0, 0.0)]),
    }
    img, _ = make_scan(PlateSpec(spots=spots_a, palette="amber_lb"), dpi=300, seed=3)
    write_tiff(scans / "scan_a.tif", img, 300)
    spots_b = {"A1": Spot(n=6), "H12": Spot(n=2)}
    img, _ = make_scan(PlateSpec(spots=spots_b, palette="grey"), dpi=300, seed=4)
    write_tiff(scans / "scan_b.tif", img, 300)
    (root / "plates.csv").write_text("scan,plate,label,dilution_plate\nscan_a,1,P1,P1\nscan_b,1,P2,\n",
                                     encoding="utf-8")
    lines = ["label,dilution_plate,well,source_well,medium,total_dilution,plated_uL"]
    for c in (1, 2):
        for i, r in enumerate("ABC"):
            lines.append(f"P1 {r}{c},P1,{r}{c},S{c},LB,{10 ** (4 + i)},5")
    (root / "dilution_plates.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root
