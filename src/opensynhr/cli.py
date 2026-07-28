from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict

from opensynhr.config import load_scenario
from opensynhr.generator.population import (
    generate_population,
    load_population_config,
    write_population_tables,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='opensynhr')
    subparsers = parser.add_subparsers(dest='command', required=True)

    validate = subparsers.add_parser(
        'validate-config',
        help='Validate and display a scenario YAML configuration.',
    )
    validate.add_argument('path', help='Path to a scenario YAML file.')

    generate = subparsers.add_parser(
        'generate-population',
        help='Generate synthetic people and employment episodes.',
    )
    generate.add_argument('--config', required=True, help='Population YAML config.')
    generate.add_argument('--output-dir', required=True, help='Output directory.')
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == 'validate-config':
        config = load_scenario(args.path)
        print(json.dumps(asdict(config), indent=2))
        return 0

    if args.command == 'generate-population':
        config = load_population_config(args.config)
        tables = generate_population(config)
        outputs = write_population_tables(tables, args.output_dir, config)
        print(json.dumps(outputs, indent=2, sort_keys=True))
        return 0

    return 1


if __name__ == '__main__':
    raise SystemExit(main())
