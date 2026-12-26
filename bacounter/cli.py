"""Command line: ``bacounter run | review | import-reviews | info``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bacounter import __version__


def _cmd_run(args) -> int:
    from bacounter.config import load_config
    from bacounter.pipeline import run

    cfg = load_config(args.config)
    if args.countable_max is not None:
        cfg.count.countable_max = args.countable_max if args.countable_max > 0 else None
    if args.drop_diameter_mm is not None:
        cfg.count.drop_diameter_mm = args.drop_diameter_mm
    summary = run(args.inputs, args.out, cfg, plates_csv=args.plates, dilutions_csv=args.dilutions,
                  force=args.force, regrid=args.regrid, px_per_mm=args.px_per_mm)
    failed = [s for s in summary.scans if s.status == "failed"]
    print(f"Done: {len(summary.scans)} scan(s) -> {Path(args.out).resolve()}")
    print(f"Review in a browser: bacounter review {args.out}")
    return 1 if failed else 0


def _cmd_review(args) -> int:
    from bacounter.web_review import serve

    serve(args.out, host=args.host, port=args.port, open_browser=not args.no_open)
    return 0


def _cmd_import(args) -> int:
    from bacounter.web_review import import_reviews

    n = import_reviews(args.out, args.reviews, by=args.by)
    print(f"Imported {n} review(s) into {args.out}")
    return 0


def _cmd_info(args) -> int:
    from bacounter.io import load_image

    im = load_image(args.image)
    print(json.dumps({"path": im.path, "width": im.width, "height": im.height, "dpi": im.dpi,
                      "px_per_mm_from_dpi": (im.dpi / 25.4 if im.dpi else None), "sha256": im.sha256},
                     indent=1))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bacounter", description="Count CFUs on 96-spot agar plates.")
    ap.add_argument("--version", action="version", version=f"bacounter {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="detect, count and export (idempotent; never overwrites reviews)")
    r.add_argument("inputs", nargs="+", help="scan files and/or folders of scans")
    r.add_argument("--out", default="bacounter_results", help="output folder (default: ./bacounter_results)")
    r.add_argument("--plates", help="plates.csv: plate, [scan], [label], [dilution_plate], [a1_corner], [exclude]")
    r.add_argument("--dilutions", help="dilution_plates.csv for CFU/mL and the 10x-step QC check")
    r.add_argument("--config", help="JSON config: {\"count\": {...}, \"export\": {...}}")
    r.add_argument("--countable-max", type=int, help="spots with more colonies become 'dense' (0 = no cap)")
    r.add_argument("--drop-diameter-mm", type=float, help="droplet ROI diameter in mm (default 6)")
    r.add_argument("--px-per-mm", type=float, help="override pixel size (otherwise DPI / plate geometry)")
    r.add_argument("--force", action="store_true", help="recount unchanged scans (reviews are kept)")
    r.add_argument("--regrid", action="store_true", help="discard manual grids and refit them")
    r.set_defaults(func=_cmd_run)

    v = sub.add_parser("review", help="browser review UI that saves into the sessions")
    v.add_argument("out", help="a bacounter output folder")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=0, help="0 picks a free port")
    v.add_argument("--no-open", action="store_true", help="do not open a browser")
    v.set_defaults(func=_cmd_review)

    m = sub.add_parser("import-reviews", help="merge a reviews.json downloaded from a read-only review page")
    m.add_argument("out")
    m.add_argument("reviews")
    m.add_argument("--by", default="", help="reviewer name if the file has none")
    m.set_defaults(func=_cmd_import)

    i = sub.add_parser("info", help="print image size, DPI and hash")
    i.add_argument("image")
    i.set_defaults(func=_cmd_info)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
