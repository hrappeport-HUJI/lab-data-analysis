"""Build blinded packets or ingest their responses. No inference worker needs DB access.

Share only the packets/ subtree. Keep requests.jsonl and the immutable packets private.
To ingest, add model_id (provider and immutable build) and response_json (the exact
UTF-8 answer as a JSON string) to each original request row. Increment attempt only
for an intentional repeat. The prompt and generation settings are in packets/prompt.json.
"""

import argparse
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .proposals import ingest_proposal, write_packets
from .server import PositionDataset


def build_packets(dataset, out_dir):
    output = Path(out_dir).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and (output.is_symlink() or not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Packet destination must be empty")
    with TemporaryDirectory(dir=output.parent) as staging:
        root = Path(staging) / "bundle"
        root.mkdir(mode=0o700)
        count = write_packets(dataset, root)
        if output.is_dir():
            output.rmdir()
        root.rename(output)
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, option in (("packets", "--out-dir"), ("ingest", "--responses")):
        cmd = commands.add_parser(name)
        cmd.add_argument("--cache-dir", required=True, action="append", type=Path)
        cmd.add_argument("--reviews-db", required=True, type=Path)
        cmd.add_argument(option, required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        with closing(PositionDataset(args.cache_dir, reviews_db=args.reviews_db, preload_ram=False)) as dataset:
            if args.command == "packets":
                count = build_packets(dataset, args.out_dir)
                print(f"Wrote {count} packets")
            else:
                with args.responses.open(encoding="utf-8") as stream:
                    for number, line in enumerate(stream, 1):
                        try:
                            proposal_id = ingest_proposal(dataset, json.loads(line))
                        except ValueError as exc:
                            parser.error(f"Line {number}: {exc}")
                        print(json.dumps({"proposal_id": proposal_id}))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
