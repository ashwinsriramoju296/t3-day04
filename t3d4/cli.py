"""Command line for the t3d4 prototypes.

Examples:
  python3 -m t3d4.cli churn --data data/telco_slice.csv --customer '{"tenure": 2, ...}'
  python3 -m t3d4.cli filmgate --file scan.jpeg --reference data/cxr_slice_features.csv
  python3 -m t3d4.cli suiteguard --data data/hotel_slice.csv --booking '{...}'
  python3 -m t3d4.cli buffer --data data/hotel_slice.csv --date 2015-07-01
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

from . import churnsignal, filmgate, suiteguard


def _load_json_arg(raw: str) -> dict:
    if raw.startswith("@"):
        with open(raw[1:], encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(raw)


def cmd_churn(args: argparse.Namespace) -> dict:
    model = churnsignal.ChurnModel.from_csv(args.data, limit=args.limit)
    return model.predict(_load_json_arg(args.customer))


def cmd_filmgate(args: argparse.Namespace) -> dict:
    with open(args.file, "rb") as handle:
        data = handle.read()
    reference = filmgate.load_reference_bytes_per_pixel(args.reference)
    return filmgate.analyze_jpeg(data, args.file, reference)


def cmd_suiteguard(args: argparse.Namespace) -> dict:
    model = suiteguard.CancellationModel.from_csv(args.data, limit=args.limit)
    return model.predict(_load_json_arg(args.booking))


def cmd_buffer(args: argparse.Namespace) -> dict:
    model = suiteguard.CancellationModel.from_csv(args.data, limit=args.limit)
    with open(args.data, newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r.get("hotel") == "Resort Hotel"]
    if args.limit is not None:
        rows = rows[: args.limit]
    return suiteguard.overbooking_buffer(model, rows, args.date)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="t3d4", description="Day 4 Track 3 prototypes")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("churn", help="score one subscriber with CHURNSIGNAL")
    p.add_argument("--data", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--customer", required=True, help="JSON string or @path")
    p.set_defaults(func=cmd_churn)

    p = sub.add_parser("filmgate", help="run FILMGATE intake QC on one JPEG")
    p.add_argument("--file", required=True)
    p.add_argument("--reference", required=True)
    p.set_defaults(func=cmd_filmgate)

    p = sub.add_parser("suiteguard", help="score one booking with SUITEGUARD")
    p.add_argument("--data", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--booking", required=True, help="JSON string or @path")
    p.set_defaults(func=cmd_suiteguard)

    p = sub.add_parser("buffer", help="overbooking buffer for one arrival date")
    p.add_argument("--data", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--date", required=True, help="YYYY-MM-DD")
    p.set_defaults(func=cmd_buffer)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.func(args)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
