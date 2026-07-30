from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from opensynhr.evaluation import (
    EvaluationDatasetBundle,
    EvaluationPreprocessingConfig,
    EvaluationPreprocessingError,
    EvaluationSplitDataset,
    fit_evaluation_preprocessor,
    fit_transform_evaluation_dataset,
    load_evaluation_config,
    load_evaluation_preprocessing_config,
    transform_evaluation_dataset,
)

CONFIG_PATH = Path(
    "configs/evaluation/manufacturing_attrition_v1.yaml"
)

FEATURE_NAMES = (
    "feature_a",
    "feature_b",
)


def _split(
    *,
    split: str,
    features: list[list[float]],
    targets: list[int],
    source_start: int,
) -> EvaluationSplitDataset:
    row_count = len(features)

    return EvaluationSplitDataset(
        split=split,
        feature_names=FEATURE_NAMES,
        features=np.asarray(
            features,
            dtype=np.float64,
        ),
        targets=np.asarray(
            targets,
            dtype=np.int8,
        ),
        episode_ids=tuple(
            f"{split}-{index}"
            for index in range(row_count)
        ),
        reference_dates=tuple(
            date(2024, 1, index + 1)
            for index in range(row_count)
        ),
        source_row_indices=tuple(
            range(
                source_start,
                source_start + row_count,
            )
        ),
    )


def _bundle(
    *,
    validation_value: float = 100.0,
    test_value: float = -100.0,
    train_features: list[list[float]] | None = None,
) -> EvaluationDatasetBundle:
    return EvaluationDatasetBundle(
        feature_names=FEATURE_NAMES,
        train=_split(
            split="train",
            features=(
                train_features
                if train_features is not None
                else [
                    [1.0, np.nan],
                    [3.0, 5.0],
                    [5.0, 7.0],
                ]
            ),
            targets=[0, 1, 0],
            source_start=0,
        ),
        validation=_split(
            split="validation",
            features=[
                [validation_value, np.nan],
            ],
            targets=[0],
            source_start=3,
        ),
        test=_split(
            split="test",
            features=[
                [test_value, 9.0],
            ],
            targets=[1],
            source_start=4,
        ),
    )


def _config() -> EvaluationPreprocessingConfig:
    return EvaluationPreprocessingConfig(
        fit_split="train",
        imputation_strategy="median",
        scaling_enabled=True,
        with_mean=True,
        with_std=True,
        constant_feature_scale=1.0,
    )


def test_loads_preprocessing_configuration() -> None:
    evaluation_config = load_evaluation_config(
        CONFIG_PATH
    )

    config = load_evaluation_preprocessing_config(
        evaluation_config
    )

    assert config.fit_split == "train"
    assert config.imputation_strategy == "median"
    assert config.scaling_enabled is True
    assert config.with_mean is True
    assert config.with_std is True
    assert config.constant_feature_scale == 1.0


def test_fits_medians_from_training_only() -> None:
    fitted = fit_evaluation_preprocessor(
        config=_config(),
        datasets=_bundle(),
    )

    assert fitted.imputation_values == (3.0, 6.0)
    assert fitted.training_missing_counts == (0, 1)
    assert fitted.fit_split == "train"


def test_validation_and_test_values_do_not_change_fit() -> None:
    first = fit_evaluation_preprocessor(
        config=_config(),
        datasets=_bundle(
            validation_value=100.0,
            test_value=-100.0,
        ),
    )
    second = fit_evaluation_preprocessor(
        config=_config(),
        datasets=_bundle(
            validation_value=999_999.0,
            test_value=-999_999.0,
        ),
    )

    assert first == second


def test_transforms_all_splits_and_preserves_alignment() -> None:
    source = _bundle()

    result = fit_transform_evaluation_dataset(
        config=_config(),
        datasets=source,
    )

    transformed = result.datasets

    for original, processed in zip(
        source.splits,
        transformed.splits,
        strict=True,
    ):
        assert processed.targets.tolist() == (
            original.targets.tolist()
        )
        assert processed.episode_ids == original.episode_ids
        assert (
            processed.reference_dates
            == original.reference_dates
        )
        assert (
            processed.source_row_indices
            == original.source_row_indices
        )
        assert np.isfinite(processed.features).all()
        assert processed.features.flags.writeable is False
        assert processed.targets.flags.writeable is False


def test_repeated_fit_and_transform_is_deterministic() -> None:
    source = _bundle()

    first = fit_transform_evaluation_dataset(
        config=_config(),
        datasets=source,
    )
    second = fit_transform_evaluation_dataset(
        config=_config(),
        datasets=source,
    )

    assert first.preprocessor == second.preprocessor

    for first_split, second_split in zip(
        first.datasets.splits,
        second.datasets.splits,
        strict=True,
    ):
        np.testing.assert_array_equal(
            first_split.features,
            second_split.features,
        )


def test_rejects_feature_entirely_missing_in_training() -> None:
    source = _bundle(
        train_features=[
            [1.0, np.nan],
            [3.0, np.nan],
            [5.0, np.nan],
        ]
    )

    with pytest.raises(
        EvaluationPreprocessingError,
        match="entirely missing in training",
    ):
        fit_evaluation_preprocessor(
            config=_config(),
            datasets=source,
        )


def test_rejects_non_train_fit_split() -> None:
    with pytest.raises(
        EvaluationPreprocessingError,
        match="train split only",
    ):
        EvaluationPreprocessingConfig(
            fit_split="validation",
            imputation_strategy="median",
            scaling_enabled=True,
            with_mean=True,
            with_std=True,
            constant_feature_scale=1.0,
        )


def test_rejects_fitted_feature_contract_mismatch() -> None:
    source = _bundle()

    fitted = fit_evaluation_preprocessor(
        config=_config(),
        datasets=source,
    )

    mismatched = replace(
        fitted,
        feature_names=(
            "feature_b",
            "feature_a",
        ),
    )

    with pytest.raises(
        EvaluationPreprocessingError,
        match="feature names do not match",
    ):
        transform_evaluation_dataset(
            preprocessor=mismatched,
            datasets=source,
        )


def test_constant_feature_uses_configured_scale() -> None:
    source = _bundle(
        train_features=[
            [1.0, 2.0],
            [1.0, 4.0],
            [1.0, 6.0],
        ]
    )

    fitted = fit_evaluation_preprocessor(
        config=_config(),
        datasets=source,
    )

    assert fitted.scales[0] == 1.0

    transformed = transform_evaluation_dataset(
        preprocessor=fitted,
        datasets=source,
    )

    np.testing.assert_array_equal(
        transformed.train.features[:, 0],
        np.zeros(3),
    )


def test_preprocessing_import_does_not_import_pandas() -> None:
    script = """
import sys

from opensynhr.evaluation.preprocessing import (
    EvaluationPreprocessingConfig,
    fit_evaluation_preprocessor,
)

assert "pandas" not in sys.modules
print(EvaluationPreprocessingConfig.__name__)
print(fit_evaluation_preprocessor.__name__)
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "EvaluationPreprocessingConfig",
        "fit_evaluation_preprocessor",
    ]
