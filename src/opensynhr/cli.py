from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict

import pandas as pd

from opensynhr.config import load_scenario
from opensynhr.generator.attendance import (
    generate_attendance,
    load_attendance_config,
    write_attendance,
)
from opensynhr.generator.feature_mart import (
    build_feature_mart,
    load_feature_mart_config,
    write_feature_mart,
)
from opensynhr.generator.manifest import (
    build_generation_manifest,
    load_generation_manifest_config,
    verify_generation_manifest,
    write_generation_manifest,
    write_verification_report,
)
from opensynhr.generator.organization_history import (
    generate_organization_history,
    load_organization_history_config,
    write_organization_history,
)
from opensynhr.generator.population import (
    generate_population,
    load_population_config,
    write_population_tables,
)
from opensynhr.generator.separation import (
    generate_separation_events,
    load_separation_config,
    write_separation_events,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="opensynhr")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser(
        "validate-config",
        help="Validate and display a scenario YAML configuration.",
    )
    validate.add_argument("path", help="Path to a scenario YAML file.")

    generate = subparsers.add_parser(
        "generate-population",
        help="Generate synthetic people and employment episodes.",
    )
    generate.add_argument("--config", required=True, help="Population YAML config.")
    generate.add_argument("--output-dir", required=True, help="Output directory.")

    organization = subparsers.add_parser(
        "generate-organization-history",
        help="Generate effective-dated organization history.",
    )
    organization.add_argument(
        "--episodes",
        required=True,
        help="Input employment_episode Parquet file.",
    )
    organization.add_argument(
        "--config",
        required=True,
        help="Organization-history YAML config.",
    )
    organization.add_argument(
        "--output-dir",
        required=True,
        help="Output directory.",
    )

    attendance = subparsers.add_parser(
        "generate-attendance",
        help="Generate daily attendance and work behavior.",
    )
    attendance.add_argument(
        "--episodes",
        required=True,
        help="Input employment_episode Parquet file.",
    )
    attendance.add_argument(
        "--organization-history",
        required=True,
        help="Input organization_history Parquet file.",
    )
    attendance.add_argument(
        "--config",
        required=True,
        help="Attendance YAML config.",
    )
    attendance.add_argument(
        "--output-dir",
        required=True,
        help="Output directory.",
    )

    separation = subparsers.add_parser(
        "generate-separations",
        help="Generate separation and competing-event records.",
    )
    separation.add_argument(
        "--episodes",
        required=True,
        help="Input employment_episode Parquet file.",
    )
    separation.add_argument(
        "--attendance",
        required=True,
        help="Input attendance_daily Parquet file.",
    )
    separation.add_argument(
        "--config",
        required=True,
        help="Separation YAML config.",
    )
    separation.add_argument(
        "--output-dir",
        required=True,
        help="Output directory.",
    )

    feature_mart = subparsers.add_parser(
        "build-feature-mart",
        help="Build employee-month features and 90-day labels.",
    )
    feature_mart.add_argument(
        "--episodes",
        required=True,
        help="Input employment_episode Parquet file.",
    )
    feature_mart.add_argument(
        "--attendance",
        required=True,
        help="Input attendance_daily Parquet file.",
    )
    feature_mart.add_argument(
        "--organization-history",
        required=True,
        help="Input organization_history Parquet file.",
    )
    feature_mart.add_argument(
        "--separations",
        required=True,
        help="Input separation_events Parquet file.",
    )
    feature_mart.add_argument(
        "--config",
        required=True,
        help="Feature-mart YAML config.",
    )
    feature_mart.add_argument(
        "--output-dir",
        required=True,
        help="Output directory.",
    )

    manifest = subparsers.add_parser(
        "create-generation-manifest",
        help="Create a deterministic dataset generation manifest.",
    )
    manifest.add_argument(
        "--dataset-dir",
        required=True,
        help="Directory containing generated Parquet files.",
    )
    manifest.add_argument(
        "--config",
        required=True,
        help="Generation-manifest YAML config.",
    )
    manifest.add_argument(
        "--repo-root",
        default=".",
        help="Repository root used to resolve configs and schemas.",
    )
    manifest.add_argument(
        "--output",
        required=True,
        help="Output generation_manifest.json path.",
    )

    verify_manifest = subparsers.add_parser(
        "verify-generation-manifest",
        help="Verify a dataset against its generation manifest.",
    )
    verify_manifest.add_argument(
        "--manifest",
        required=True,
        help="Input generation_manifest.json path.",
    )
    verify_manifest.add_argument(
        "--dataset-dir",
        required=True,
        help="Directory containing generated Parquet files.",
    )
    verify_manifest.add_argument(
        "--config",
        required=True,
        help="Generation-manifest YAML config.",
    )
    verify_manifest.add_argument(
        "--repo-root",
        default=".",
        help="Repository root used to resolve configs and schemas.",
    )
    verify_manifest.add_argument(
        "--report",
        help="Optional JSON verification-report output path.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "validate-config":
        config = load_scenario(args.path)
        print(json.dumps(asdict(config), indent=2))
        return 0

    if args.command == "generate-population":
        config = load_population_config(args.config)
        tables = generate_population(config)
        outputs = write_population_tables(tables, args.output_dir, config)
        print(json.dumps(outputs, indent=2, sort_keys=True))
        return 0

    if args.command == "generate-organization-history":
        config = load_organization_history_config(args.config)
        episodes = pd.read_parquet(args.episodes)
        tables = generate_organization_history(episodes, config)
        outputs = write_organization_history(
            tables,
            args.output_dir,
            config,
        )
        print(json.dumps(outputs, indent=2, sort_keys=True))
        return 0

    if args.command == "generate-attendance":
        config = load_attendance_config(args.config)
        episodes = pd.read_parquet(args.episodes)
        organization_history = pd.read_parquet(args.organization_history)
        tables = generate_attendance(
            episodes,
            organization_history,
            config,
        )
        outputs = write_attendance(tables, args.output_dir, config)
        print(json.dumps(outputs, indent=2, sort_keys=True))
        return 0

    if args.command == "generate-separations":
        config = load_separation_config(args.config)
        episodes = pd.read_parquet(args.episodes)
        attendance = pd.read_parquet(args.attendance)
        tables = generate_separation_events(
            episodes,
            attendance,
            config,
        )
        outputs = write_separation_events(
            tables,
            args.output_dir,
            config,
            total_episode_count=len(episodes),
        )
        print(json.dumps(outputs, indent=2, sort_keys=True))
        return 0

    if args.command == "build-feature-mart":
        config = load_feature_mart_config(args.config)
        episodes = pd.read_parquet(args.episodes)
        attendance = pd.read_parquet(args.attendance)
        organization_history = pd.read_parquet(args.organization_history)
        separations = pd.read_parquet(args.separations)
        tables = build_feature_mart(
            episodes,
            attendance,
            organization_history,
            separations,
            config,
        )
        outputs = write_feature_mart(tables, args.output_dir, config)
        print(json.dumps(outputs, indent=2, sort_keys=True))
        return 0

    if args.command == "create-generation-manifest":
        config = load_generation_manifest_config(args.config)
        manifest = build_generation_manifest(
            args.dataset_dir,
            config,
            args.repo_root,
        )
        output = write_generation_manifest(
            manifest,
            args.output,
            args.repo_root,
        )
        print(
            json.dumps(
                {"generation_manifest": output},
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.command == "verify-generation-manifest":
        config = load_generation_manifest_config(args.config)
        report = verify_generation_manifest(
            args.manifest,
            args.dataset_dir,
            config,
            args.repo_root,
        )
        if args.report:
            write_verification_report(report, args.report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["verified"] else 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
