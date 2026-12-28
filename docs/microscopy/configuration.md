# Configuration

Start with `lab-microscopy inspect RAW --config-template CONFIG.json`; do not copy assumptions from a different experiment silently. The configuration is saved into `project.json` on import, and into each algorithm run/results snapshot.

## Acquisition mapping

| Key | Meaning / initial default |
|---|---|
| `file_pattern` | Full-match regex of each relative image path, with named `field`, `frame`, `channel` captures. Template assumes `Pos1/phase/img_000.tif`; edit to match actual filenames. |
| `structure_channel` | Required; phase/brightfield or another channel suitable for segmentation. No intensity-based guessing. |
| `fluorescence_channels` | Explicit channel names, default empty. |
| `frame_interval_s` | Default null; when supplied, elapsed time is frame index times interval. Use metadata CSV for nonzero/irregular acquisition timestamps. |
| `exposure_ms` | Channel-to-exposure mapping; default empty/unknown. |
| `metadata_csv` | Optional CSV, relative to the initial configuration file or absolute. Populates the immutable manifest; changing this file later does not change imported times. Each supplied row must match an image by exact field, frame and channel. Import reports the match rate in `metadata_match` or lists unmatched keys on failure. Omitted rows and blank values fall back to the declared interval/channel exposure. |
| `conditions` | Field string → condition label, e.g. `{"1":"A","2":"B"}`. Default `Unassigned`. Never baked into founder IDs. |
| `biological_replicates` | Field string → independently assigned replicate ID. No implicit inference from field number. |
| `pixel_size_um` | Optional declaration, currently stored for provenance; exported geometry remains pixels/pixels². |
| `expected_frame_step` | Default 1. Automatic linking requires this index increment; timestamps determine elapsed duration. |

Use a fresh project to change acquisition semantics (channels/time/manifest). Changing condition groups, measurements or planned comparisons in `project.json` is supported; rerun `analyze` without replacing the tracked run. Change segmentation/tracking parameters and create a new `run` to evaluate a new method. Existing run parameters remain frozen.

## Algorithms and QC

`segmentation`: `adapter="threshold"`, `polarity="dark"`, `background_sigma_px=8`, `threshold=null`, `min_area_px=12`, `max_area_px=5000`. Local contrast is Gaussian-background minus image for dark objects, reversed for bright objects. The automatic threshold is `max(median + 3 × 1.4826 × MAD, 0.03 × image range)`. Components use SciPy's default four-connectivity and fill enclosed holes. These are uncalibrated starting values in pixels, not bacterial biology standards.

`tracking`: `adapter="overlap"` (alternative `"centroid"`), `max_displacement_px=15`, `division_area_ratio=[0.65,1.5]`, `min_child_fraction=0.2`, `confirmation_frames=1`. Each child must have one unambiguous possible parent; overlap mode also requires mask intersection. A parent may continue as one child or split into two satisfying area constraints. Each daughter must be between 20% and 80% of parent area by default. Confirmation requires each daughter to continue as one child for the configured number of subsequent links. Thus the last acquired frame alone cannot confirm a new division by default. There is no motion/drift correction, learned shape model, merge recovery, or gap bridging in the reference tracker.

`quality.min_focus_score=null`: focus exclusion is off until calibrated. Score is variance of the Laplacian after per-image 1st–99th percentile scaling. Contrast and integer saturation are also recorded for structure images; they do not automatically exclude images. Manual quality flags are per field/frame/channel. Bad structure frames are retained in acquisition metadata and terminate automatic continuity.

`founders`: `edge_margin_px=3`, `isolation_px=0`, `allow_delayed_start=false`. Candidates are components in the first acquired structure frame; edge candidates remain visible but excluded. Isolation filtering is off by default because a universal separation threshold would be unjustified. If enabled, components with a neighbor within the dilation radius are excluded. Connected components can contain two cells; use the split editor. Delayed start uses the first usable structure image, labels the founder as delayed, and cannot establish no division over the whole recording.

## Fluorescence recipes

For `founder_v2`, the tracker and onboarding look for a case-insensitive `PI` token first, then the first `mCherry`, `mCherryDAPI` or `RFP` token. Punctuation and underscores separate tokens, so `Epi-GFP` alone supplies no PI signal. Check the recorded `pi_channel` in each project event or the position's `tracking.json`. In project mode, set `tracking.founder_v2.pi_channel` to the exact channel name to override detection or to `false` to disable it.

```json
{
  "measurements": [
    {"name":"baseline_PI","channel":"PI","selection":"baseline"},
    {"name":"PI_at_30min","channel":"PI","selection":"event_relative",
     "offset_s":1800,"tolerance_s":120},
    {"name":"GFP_series","channel":"GFP","selection":"all"}
  ],
  "analysis": {
    "comparisons":[["A","B"],["C","D"]],
    "unit":"biological_replicate",
    "allow_field_inference":false,
    "correlations":[["baseline_PI","first_observed_division_h"]]
  }
}
```

Measurement names must be unique. `selection` is `baseline`, `all`, `frame` (requires `frame`), or `event_relative` (relative to first-division interval midpoint; requires `tolerance_s`; `offset_s` defaults zero). Event-relative timing uses the nearest available channel timestamp with a tracked mask, within tolerance. Equidistant images are both exported, and comparisons use the declared median reduction. A per-founder/channel manual frame override supersedes recipe selection for every recipe in that channel; it is recorded explicitly.

Default measurement is mean raw mask intensity minus median local background. The background ring has inner/outer dilation radii 3/10 pixels, excluding all detected objects, with at least 30 pixels required. Configure `background_inner_px`, `background_outer_px`, `min_background_pixels`. Contaminants missed by segmentation can still enter the ring. No flat-field correction, bleaching model or spectral unmixing is assumed.

`channel_shift_yx_px=[0,0]` optionally supplies an integer translation of structure masks into fluorescence coordinates. Image sizes must already agree. This is a declared transform, not an estimated registration. A shifted mask falling outside the image is missing.

Exposure normalization is off. Enabling `normalize_exposure` requires `linear_response_verified=true`, with `reference_exposure_ms=100` by default. It multiplies net mean by reference/exposure. Raw measurements remain available. This corrects exposure scaling only, not differences in staining, gain, illumination or detector response. Saturation fraction is reported; saturated measurements are not automatically filtered in this release.

`frame_workers` sets the global segmentation process pool size (1–8). It defaults to the larger of `field_workers` and the legacy `segmentation.workers` setting. Threshold and watershed segmentation prepare full frames across all fields, submitting round-robin with at most twice the pool size outstanding. Numerical-library threads are capped at one before spawned workers import NumPy/SciPy. Other adapters require one worker. `quality.excluded_structure_frames` maps field strings to explicit unusable frame lists. Such frames remain in the acquisition time axis and terminate automatic continuity.

`lab-microscopy run PROJECT --baseline-only` creates an all-field initial-frame run for fluorescence/QC. Outcomes are `not_assessed` rather than no division or tracking loss. Full time-series runs remain independent. New label files are compressed NumPy archives; legacy uncompressed label files remain readable. Local background calculations use a bounding region containing the complete annulus, preserving numerical definitions while reducing work on large images.

`field_workers` defaults to 1 and limits concurrent field replay jobs, up to the global pool size. After all frames are segmented, that same pool replays colony following and tracking sequentially within each field. No nested pools are created. Results retain deterministic field/observation ordering. `segmentation.threshold_by_field` can explicitly override the local-contrast threshold for selected field strings when a documented acquisition artifact defeats automatic thresholding. Such overrides need pilot validation and are preserved in configuration snapshots.


Frame preparation saves atomic label planes and versioned node/QC sidecars under each run's `prepared/` directory. Sidecars are always regenerated, including on resume; only validated label planes from identically configured segmentation are reused. `field_plan.json` freezes frame ordering and effective threshold parameters, including the original first-frame threshold precedence even when that frame is excluded. Segmentation and replay have separate heartbeats in `progress/`; `timing.json` records phase durations. Resume always replays colony state from baseline.

`started.json` also fingerprints what the label planes depend on: every precomputed label file, any existing file named in `segmentation` or held by the segmenter (such as model weights), the segmenter's source code and the package version. Resume stops with an error when one of these changed for a frame it would reuse. Runs from versions without this record cannot be resumed; start a fresh run. Model weights that are only known by a name, not a file path, are not checked. On Windows, scripts calling `run` with multiple workers need an `if __name__ == "__main__":` guard.

## Onboarding timelines and masks

For `python -m microscopy.onboarding validate` and `run`, Micro-Manager metadata provides elapsed time. Select a multi-slice acquisition with `--z-slice N` (the zero-based FrameKey slice). The same option is available on `lab-microscopy mm-metadata`. Without metadata, `--frame-interval-s S` measures time from the first acquired frame at each position. Set `--frame-origin N` when a known acquisition frame represents time zero. Missing frame numbers preserve their elapsed intervals.

The viewer includes every acquired frame. Colony and founder analyses use the frames with the structure channel. Viewer record indices and the colony CSV's `frame_idx` refer to the full viewer timeline. The cache's `tracking.json` maps these indices to acquisition frame numbers and elapsed seconds. The colony CSV also includes the acquisition frame and time directly.

Under `--masks-dir`, supply one stack or one directory per analyzed position. An NPY stack or NPZ `labels` array needs exactly one plane per structure frame, in structure-frame order. To include extra planes or use a different order, add a one-dimensional integer `frames` array to the NPZ with one unique acquisition frame number per plane. Onboarding selects planes by number and rejects missing structure frames.

In a directory, use a distinct numbered NPY or TIFF per structure frame (e.g. `mask_0002.npy`). Micro-Manager-style names such as `img_000000002_Phase_000.npy` use the frame number after `img_`. For other names containing several numbers, use `--mask-frame-pattern` with a regex matching the whole filename stem, for example `Pos\d+_mask_(?P<frame>\d+)`. Onboarding checks acquisition numbers and zero-based structure-frame indices across the whole position. If both give different complete mappings, select `--mask-numbering acquisition` or `--mask-numbering index`.

Colony fluorescence exports retain area when a net intensity is undefined. The channel's status is `empty_mask` for zero area, `background_unavailable` when dilation leaves no background pixels, and `ok` for a measured net intensity. Undefined net values are blank in CSV. Founder plots label a numeric observation endpoint only when exported no-division founders share a known structure-frame follow-up time.
