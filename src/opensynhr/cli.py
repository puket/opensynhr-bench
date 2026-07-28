from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict

from opensynhr.config import load_scenario


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="opensynhr")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser(
        "validate-config",
        help="Validate and display a scenario YAML configuration.",
    )
    validate.add_argument("path", help="Path to a scenario YAML file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "validate-config":
        config = load_scenario(args.path)
        print(json.dumps(asdict(config), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
