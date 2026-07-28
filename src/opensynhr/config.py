from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ScenarioConfig:
    scenario_id: str
    name: str
    generator_family: str
    target_attrition_rate_range: tuple[float, float]
    signal_strength: float
    temporal_drift: str
    proxy_bias: bool
    leakage_trap: bool
    label_noise_rate: float
    seeds: tuple[int, ...]


def load_scenario(path: str | Path) -> ScenarioConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Scenario config not found: {config_path}")

    raw: dict[str, Any]
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    if not isinstance(loaded, dict):
        raise TypeError("Scenario config must contain a YAML mapping.")
    raw = loaded

    required = {
        "scenario_id",
        "name",
        "generator_family",
        "target_attrition_rate_range",
        "signal_strength",
        "temporal_drift",
        "proxy_bias",
        "leakage_trap",
        "label_noise_rate",
        "seeds",
    }
    missing = sorted(required - raw.keys())
    if missing:
        raise ValueError(f"Missing required scenario fields: {missing}")

    rate_range = raw["target_attrition_rate_range"]
    if not isinstance(rate_range, (list, tuple)) or len(rate_range) != 2:
        raise ValueError("target_attrition_rate_range must contain [low, high].")

    low, high = (float(rate_range[0]), float(rate_range[1]))
    if not 0 <= low < high <= 1:
        raise ValueError(
            "target_attrition_rate_range must satisfy 0 <= low < high <= 1."
        )

    seeds = tuple(int(seed) for seed in raw["seeds"])
    if not seeds:
        raise ValueError("At least one random seed is required.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Scenario seeds must be unique.")

    return ScenarioConfig(
        scenario_id=str(raw["scenario_id"]),
        name=str(raw["name"]),
        generator_family=str(raw["generator_family"]),
        target_attrition_rate_range=(low, high),
        signal_strength=float(raw["signal_strength"]),
        temporal_drift=str(raw["temporal_drift"]),
        proxy_bias=bool(raw["proxy_bias"]),
        leakage_trap=bool(raw["leakage_trap"]),
        label_noise_rate=float(raw["label_noise_rate"]),
        seeds=seeds,
    )
