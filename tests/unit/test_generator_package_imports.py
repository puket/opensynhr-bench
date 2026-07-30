from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_manifest_import_does_not_eagerly_import_pandas() -> None:
    script = """
import sys

import opensynhr.generator
from opensynhr.generator.manifest import (
    load_generation_manifest_config,
)

assert "pandas" not in sys.modules

config = load_generation_manifest_config(
    "configs/generator/generation_manifest_mini.yaml"
)

assert "pandas" not in sys.modules
print(type(config).__name__)
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPOSITORY_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "GenerationManifestConfig"