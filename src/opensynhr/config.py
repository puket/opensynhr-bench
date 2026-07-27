from dataclasses import dataclass
from pathlib import Path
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
    p=Path(path)
    if not p.exists(): raise FileNotFoundError(p)
    raw=yaml.safe_load(p.read_text(encoding='utf-8'))
    low,high=raw['target_attrition_rate_range']
    if not (0 <= low < high <= 1): raise ValueError('invalid target rate range')
    return ScenarioConfig(raw['scenario_id'],raw['name'],raw['generator_family'],(float(low),float(high)),float(raw['signal_strength']),raw['temporal_drift'],bool(raw['proxy_bias']),bool(raw['leakage_trap']),float(raw['label_noise_rate']),tuple(int(x) for x in raw['seeds']))
