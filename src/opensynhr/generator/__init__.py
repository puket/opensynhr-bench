"""Lazy public exports for synthetic-data generators."""

from __future__ import annotations

from importlib import import_module

_EXPORTS: dict[str, tuple[str, str]] = {
    "AttendanceGeneratorConfig": ("opensynhr.generator.attendance", "AttendanceGeneratorConfig"),
    "AttendanceTables": ("opensynhr.generator.attendance", "AttendanceTables"),
    "FeatureMartConfig": ("opensynhr.generator.feature_mart", "FeatureMartConfig"),
    "FeatureMartTables": ("opensynhr.generator.feature_mart", "FeatureMartTables"),
    "GenerationManifestConfig": ("opensynhr.generator.manifest", "GenerationManifestConfig"),
    "OrganizationHistoryGeneratorConfig": ("opensynhr.generator.organization_history", "OrganizationHistoryGeneratorConfig"),
    "OrganizationHistoryTables": ("opensynhr.generator.organization_history", "OrganizationHistoryTables"),
    "PopulationGeneratorConfig": ("opensynhr.generator.population", "PopulationGeneratorConfig"),
    "PopulationTables": ("opensynhr.generator.population", "PopulationTables"),
    "SeparationGeneratorConfig": ("opensynhr.generator.separation", "SeparationGeneratorConfig"),
    "SeparationTables": ("opensynhr.generator.separation", "SeparationTables"),
    "build_feature_mart": ("opensynhr.generator.feature_mart", "build_feature_mart"),
    "build_generation_manifest": ("opensynhr.generator.manifest", "build_generation_manifest"),
    "build_official_splits": ("opensynhr.generator.feature_mart", "build_official_splits"),
    "config_bundle_sha256": ("opensynhr.generator.manifest", "config_bundle_sha256"),
    "generate_attendance": ("opensynhr.generator.attendance", "generate_attendance"),
    "generate_organization_history": ("opensynhr.generator.organization_history", "generate_organization_history"),
    "generate_population": ("opensynhr.generator.population", "generate_population"),
    "generate_separation_events": ("opensynhr.generator.separation", "generate_separation_events"),
    "load_attendance_config": ("opensynhr.generator.attendance", "load_attendance_config"),
    "load_feature_mart_config": ("opensynhr.generator.feature_mart", "load_feature_mart_config"),
    "load_generation_manifest_config": ("opensynhr.generator.manifest", "load_generation_manifest_config"),
    "load_organization_history_config": ("opensynhr.generator.organization_history", "load_organization_history_config"),
    "load_population_config": ("opensynhr.generator.population", "load_population_config"),
    "load_separation_config": ("opensynhr.generator.separation", "load_separation_config"),
    "sha256_file": ("opensynhr.generator.manifest", "sha256_file"),
    "validate_attendance": ("opensynhr.generator.attendance", "validate_attendance"),
    "validate_feature_mart": ("opensynhr.generator.feature_mart", "validate_feature_mart"),
    "validate_generation_manifest": ("opensynhr.generator.manifest", "validate_generation_manifest"),
    "validate_organization_history": ("opensynhr.generator.organization_history", "validate_organization_history"),
    "validate_population_tables": ("opensynhr.generator.population", "validate_population_tables"),
    "validate_separation_events": ("opensynhr.generator.separation", "validate_separation_events"),
    "verify_generation_manifest": ("opensynhr.generator.manifest", "verify_generation_manifest"),
    "write_attendance": ("opensynhr.generator.attendance", "write_attendance"),
    "write_feature_mart": ("opensynhr.generator.feature_mart", "write_feature_mart"),
    "write_generation_manifest": ("opensynhr.generator.manifest", "write_generation_manifest"),
    "write_organization_history": ("opensynhr.generator.organization_history", "write_organization_history"),
    "write_population_tables": ("opensynhr.generator.population", "write_population_tables"),
    "write_separation_events": ("opensynhr.generator.separation", "write_separation_events"),
    "write_verification_report": ("opensynhr.generator.manifest", "write_verification_report"),
}

__all__ = (
    "AttendanceGeneratorConfig",
    "AttendanceTables",
    "FeatureMartConfig",
    "FeatureMartTables",
    "GenerationManifestConfig",
    "OrganizationHistoryGeneratorConfig",
    "OrganizationHistoryTables",
    "PopulationGeneratorConfig",
    "PopulationTables",
    "SeparationGeneratorConfig",
    "SeparationTables",
    "build_feature_mart",
    "build_generation_manifest",
    "build_official_splits",
    "config_bundle_sha256",
    "generate_attendance",
    "generate_organization_history",
    "generate_population",
    "generate_separation_events",
    "load_attendance_config",
    "load_feature_mart_config",
    "load_generation_manifest_config",
    "load_organization_history_config",
    "load_population_config",
    "load_separation_config",
    "sha256_file",
    "validate_attendance",
    "validate_feature_mart",
    "validate_generation_manifest",
    "validate_organization_history",
    "validate_population_tables",
    "validate_separation_events",
    "verify_generation_manifest",
    "write_attendance",
    "write_feature_mart",
    "write_generation_manifest",
    "write_organization_history",
    "write_population_tables",
    "write_separation_events",
    "write_verification_report",
)


def __getattr__(name: str) -> object:
    """Load a public generator export on first access."""
    try:
        module_name, attribute_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from exc

    value = getattr(
        import_module(module_name),
        attribute_name,
    )
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Return module attributes and lazy public exports."""
    return sorted(set(globals()) | set(__all__))
