# BaCounter: CFU counts on 96-spot agar plates

BaCounter counts colonies in 96-spot plates: rectangular OmniTray / SBS-footprint trays
spotted as an 8×12 array of droplets, usually from a 96-well dilution plate. It finds every
plate on a flatbed scan, fits the grid, counts the colonies inside each droplet and flags
the spots a person should look at. Review happens in a browser, either on your own computer
or through the Lab Hub. Results go to CSV/XLSX, with CFU/mL when a `dilution_plates.csv` is
given.

The core is headless (numpy / scipy / scikit-image / Pillow; openpyxl for `.xlsx`) and has
no Qt or napari dependency.

## Quick start

```bash
pip install -e '.[bacounter]'            # from the lab-data-analysis checkout
bacounter run path/to/scans --out results \
    [--plates plates.csv] [--dilutions dilution_plates.csv] [--config bacounter.json]
bacounter review results                  # opens the review page; edits save into the sessions
```

`python -m bacounter ...` works the same without installing the script.

`bacounter run` is idempotent. A scan whose file hash, detection settings, engine version
and plate table are unchanged is skipped; its exports are still refreshed. `--force`
recounts, and `--regrid` also discards hand-placed grids. **Neither ever touches a
review.** Raw scans are only read.

## Outputs

```
results/
  counts.csv          all scans, one row per spot (tidy)
  manifest.json       versions, git commit, configuration, px/mm and its source, image hashes
  review.html         review page (data embedded; works as a static file or via `bacounter review`)
  <scan>/
    session.json      Session v2 (atomic writes, image path stored relative)
    counts.csv        this scan only
    counts.xlsx       v1 layout: grid_<plate> sheets + counts + metadata
    overlay_<plate>.png   droplet circles coloured by status, markers, flagged spots ringed
    plate_<plate>.jpg     plain plate crop used by the review page
```

`counts.csv` columns: `scan, plate, well, row, col, status, count, raw_count, estimate,
value, coverage, flags, reviewed, review_by, review_note, auto_status, auto_changed, engine,
engine_version, px_per_mm, px_per_mm_source`, plus `dilution_plate, dilution_well,
total_dilution, cfu_per_mL_factor, cfu_per_mL` and the dilution table's own columns when
`--dilutions` is given.

* `count` is the final count: the review's if there is one, otherwise the automatic one.
  `raw_count` is always the engine's count and `estimate` is always the area-based estimate.
* `value` is the per-experiment display value (see `ExportConfig`). It is what the XLSX
  grids show, for example `TNTC`.
* `status` is one of `ok | empty | dense | tntc | unreadable | not_counted`.

## Configuration (per experiment)

Every length is in mm, so one configuration works at 300, 600 or 1200 dpi. Cutoffs are
configuration, not constants: each experiment picks its own, and `raw_count`, `estimate`
and `status` are stored separately, so a stricter policy never overwrites numbers.

```json
{
  "count":  {"countable_max": 50, "dense_coverage": 0.4, "tntc_coverage": 0.7,
             "drop_diameter_mm": 6.0, "min_colony_diameter_mm": 0.25},
  "export": {"tntc_value": "label", "dense_value": "estimate",
             "cfu_statuses": ["ok", "empty"], "cfu_from_estimate": false}
}
```

| `count` option | default | meaning |
|---|---|---|
| `countable_max` | `null` | above this many colonies a spot is `dense` (`null`: no count cap) |
| `dense_coverage` / `tntc_coverage` | 0.40 / 0.70 | fraction of the **droplet** covered by growth |
| `drop_diameter_mm` | 6.0 | round droplet ROI; colonies outside it are flagged, never counted |
| `min_delta_e`, `noise_k` | 10, 5 | foreground = CIELAB ΔE from the agar model above max(min_delta_e, noise_k·σ) |
| `background_degree` | 2 | polynomial of the plate background fitted on the inter-spot gaps |
| `grid_residual_max_mm` | 1.0 | grid refinement residual above which `grid_residual_high` is raised |
| `plate_size_mm`, `a1_offset_mm`, `pitch_mm` | SBS | plate footprint and 96-well layout |

`export.tntc_value` is `label | estimate | blank` and `export.dense_value` is
`count | estimate | label`.

## `plates.csv` (optional)

| column | meaning |
|---|---|
| `plate` | 1-based plate index on the scan, in reading order (top to bottom, then left to right) |
| `scan` | scan file name or stem; leave empty to apply to every scan |
| `label` | plate label used in outputs, for example `P1` |
| `dilution_plate` | which dilution plate the spots came from |
| `a1_corner` | `top-left` / `top-right` / `bottom-right` / `bottom-left`. Default: top-left for landscape plates, top-right for portrait plates. Also covers mirrored scans |
| `exclude` | `true` to skip counting this plate |

## Dilution plates and CFU/mL (optional)

`--dilutions dilution_plates.csv` reads the table that the lab's dilution-plate workflow
writes, with one row per dilution-plate well:

* required: `dilution_plate, well, total_dilution`, plus `cfu_per_mL_factor` or `plated_uL`
* optional: `spot_well` (when a dilution well was spotted at a different position), `sample`
  or `source_plate`/`source_well`, and any condition columns, which are copied to the export

The agar plate is matched to a dilution plate through `plates.csv` (`dilution_plate`) or by
an equal plate label. Then `CFU/mL = count × factor`, where the factor is
`total_dilution × 1000 / plated_uL`.

**`dilution_inconsistent`**: within one sample, adjacent dilution steps should differ by
about their ratio (10× for a 10-fold series). A pair is flagged when the observed ratio is
off by more than `dilution_tolerance` (3×) **and** by more than `dilution_z` (3) Poisson
standard errors. A pair is also flagged when the more dilute spot is dense or TNTC while the
less dilute one is countable. The check runs on final (reviewed) values, so the flag updates
as spots are reviewed.

## Review: on a Mac or through the Lab Hub

* **Local:** `bacounter review results` starts a stdlib HTTP server on 127.0.0.1 (a free port
  by default) and opens the page. Each save writes the spot's `review` into `session.json`
  atomically and refreshes `counts.csv`, `counts.xlsx`, the overlays and `review.html`.
* **Lab Hub:** choose the experiment type **Spot plates (BaCounter)**
  (`spotplate`, registered in `microscopy/position_viewer/experiment_types.py`). The wizard
  lists every detected plate per scan, so you can enter labels, dilution plates and A1
  corners. The job runs `bacounter.pipeline.run` and the experiment opens `review.html`.
  The Hub serves the page as a static file, so edits are kept in that browser and **Download
  reviews.json** exports them. `bacounter import-reviews results reviews.json` merges them into
  the sessions.

On the page: plate overlay → click a droplet → zoomed spot. Click to add a colony marker and
click a marker to remove it. Set a status or count override, add a note, and choose
*Accept auto* or *Save & next*. `n`/`p` step through the "to review" queue (spots with flags
and no review, or whose automatic result changed since they were reviewed). The arrow keys
move between wells.

## Pipeline

```
load (fixed dtype normalisation, sha256, DPI)
 → detect plates on a ~2 px/mm copy (Otsu, principal axes → angle; touching plates split
   by tiling the known SBS footprint)
 → calibrate px/mm: DPI if the plate agrees within 5 %, otherwise the plate itself
   (source recorded; disagreement → plate_scale_mismatch)
 → quad [A1, A12, H12, H1] from orientation + a1_corner
 → seed the affine grid from SBS offsets → fit the plate background (CIELAB polynomial,
   robust) on the bare inter-spot gaps → refine the grid to the foreground found near each
   spot (weighted affine least squares, outlier trimming, RMS residual from well-filled spots)
 → per spot: one-pitch crop, ΔE from the background model plus a planar correction fitted on
   the cell's own bare corners, hysteresis threshold, thin-structure and size filter,
   round droplet ROI, watershed split
 → status from the droplet-relative coverage and the experiment's cutoffs; area estimate
   from the plate's median colony area; QC flags
```

| Module | Role |
|---|---|
| `io.py` | loading, normalisation, sha256, DPI reading, `calibrate()` |
| `model.py` | Session v2 dataclasses; `auto: Detection` vs `review: Review | None`; `final = review ?? auto`; v1 migration |
| `session.py` | atomic save (temp file + `os.replace`), relative image path, integrity check |
| `plate_detect.py` | downsampled detection, touching-plate split, angle, orientation, A1 corner |
| `grid.py` | affine grid, seed, refinement + residual, droplet mask |
| `segment.py` | inter-spot background model, ΔE signal per spot |
| `counting/` | `CountingMethod` ABC + registry; `classical` engine |
| `qc.py`, `dilutions.py` | QC flags; dilution join, CFU/mL, 10×-step check |
| `pipeline.py`, `cli.py` | orchestration, `plates.csv`, batch `run`, idempotency, review carry-over |
| `export.py` | CSV / XLSX / overlays / manifest |
| `web_review.py`, `web/review.html` | review server and page; Lab Hub glue (`hub_scan`, `hub_job_config`, `hub_run`) |

### QC flags ("to review" reasons)

`grid_residual_high`, `plate_scale_mismatch` (plate level); `dense`, `tntc`,
`edge_colonies` (colonies outside the droplet), `neighbour_bleed` (growth crossing in from a
neighbouring cell), `glare` (saturated pixels in the droplet, excluded from counting),
`low_contrast`, `size_outlier` (colony size far from the plate median) and
`dilution_inconsistent`.

## What changed from BaCounter v1 (audit of 2026-12-26)

| v1 failure (confirmed on synthetic probes) | fix |
|---|---|
| 5 cream colonies on amber LB agar read as 1 / TNTC | chroma-flip rule deleted; unsigned ΔE from a gap-fitted agar model |
| 60 colonies on amber read as 6100 / TNTC | same; no area-based correction inside the count |
| confluent round drop read as "ok, 1–2" | coverage measured relative to the round droplet |
| blank spot + illumination gradient read as 4 | plate-level polynomial + per-cell planar correction |
| faint dried-drop ring read as 11 | noise-calibrated ΔE floor, hysteresis, thin-structure filter |
| neighbour's colony at the ROI edge counted | round droplet ROI; outside growth flagged, not counted |
| touching plates gave 1 box in the gap | blob split by tiling the known footprint |
| portrait / rotated plates | principal-axis angle, orientation, declared A1 corner |
| manual edits overwritten by recount; regrid wiped counts | `auto` / `review` split keyed by well |

**From the `mac-wip-2026-12` branch:** kept review navigation (previous/next through spots
to review, progress count, "accept the automatic result" as an explicit review) and the
rule that a recount never overwrites a reviewed spot. That rule is now enforced by the data
model rather than by a flag. Not kept: the grid of **touching square cells**. Square cells
that share edges put each neighbour's droplet edge inside the ROI and make neighbour bleed
worse, so v2 counts inside round droplet masks on an SBS-seeded, refined affine grid. The
napari GUI was not carried over, because the browser review covers both the Mac and the Hub.
A thin napari shell could call the same core API (`pipeline.analyse_image`,
`pipeline.regrid_plate`, `web_review.apply_review`) if one is wanted later.

## Provenance and credit

BaCounter was started in the `hrappeport-HUJI/BaCounter` repository by git author
**IritLR**, in commits `6f39d90` (headless library foundation), `7dfe78d` (DPI-driven plate
detection on the SBS footprint) and `b73549c` (napari GUI iteration 1), July 2026. The branch
`mac-wip-2026-12` (`34bd53c`) added the square grid, review navigation and the
recount-preserves-review test. This package is a rewrite inside `lab-data-analysis` that
keeps v1's design: a headless core, a resolution-independent grid seeded from the SBS layout,
a colour-agnostic ΔE foreground, a pluggable counting engine, sha256 image checks and the
XLSX layout. It fixes the failures the 2026-12 audit found and migrates v1 sessions on load.

## Tests

```bash
python -m pytest bacounter/tests
```

Every fixture is synthetic (`bacounter/tests/synth.py`): plates rendered at 300, 600 and
1200 dpi on amber LB, grey and chromogenic palettes, with gradients, rings, lawns, stray
colonies, rotation, portrait orientation and touching plates. The suite covers every audit
case above, plus review survival across recount and regrid, v1 migration, dilution CFU/mL
and the 10× flag, per-experiment cutoffs, the web review API, the Hub `spotplate` type and
a Python 3.10 f-string check.
