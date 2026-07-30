from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from opensynhr.evaluation import (
    BaselineModelConfig,
    EvaluationDatasetBundle,
    EvaluationModelError,
    EvaluationModelsConfig,
    EvaluationSplitDataset,
    FittedBaselineModel,
    fit_and_score_baseline_models,
    fit_baseline_models,
    load_evaluation_config,
    load_evaluation_models_config,
    score_fitted_baseline_model,
)

CONFIG_PATH = Path(
    "configs/evaluation/manufacturing_attrition_v1.yaml"
)

FEATURE_NAMES = (
    "feature_a",
    "feature_b",
    "feature_c",
)


def _split(
    *,
    split: str,
    row_count: int,
    source_start: int,
    offset: float,
    target_shift: int = 0,
) -> EvaluationSplitDataset:
    row_numbers = np.arange(
        row_count,
        dtype=np.float64,
    )

    features = np.column_stack(
        (
            row_numbers + offset,
            np.sin(row_numbers / 3.0) + offset,
            (row_numbers % 7.0) + offset,
        )
    )

    targets = np.asarray(
        [
            1 if (index + target_shift) % 5 == 0 else 0
            for index in range(row_count)
        ],
        dtype=np.int8,
    )

    start_date = date(2024, 1, 1)

    return EvaluationSplitDataset(
        split=split,
        feature_names=FEATURE_NAMES,
        features=features,
        targets=targets,
        episode_ids=tuple(
            f"{split}-{index:04d}"
            for index in range(row_count)
        ),
        reference_dates=tuple(
            start_date + timedelta(days=index)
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
    validation_offset: float = 100.0,
    test_offset: float = 200.0,
    validation_target_shift: int = 0,
    test_target_shift: int = 0,
) -> EvaluationDatasetBundle:
    return EvaluationDatasetBundle(
        feature_names=FEATURE_NAMES,
        train=_split(
            split="train",
            row_count=40,
            source_start=0,
            offset=0.0,
        ),
        validation=_split(
            split="validation",
            row_count=12,
            source_start=40,
            offset=validation_offset,
            target_shift=validation_target_shift,
        ),
        test=_split(
            split="test",
            row_count=15,
            source_start=52,
            offset=test_offset,
            target_shift=test_target_shift,
        ),
    )


def _models_config() -> EvaluationModelsConfig:
    evaluation_config = load_evaluation_config(
        CONFIG_PATH
    )

    return load_evaluation_models_config(
        evaluation_config
    )


def test_loads_enabled_model_contract() -> None:
    config = _models_config()

    assert [
        model.model_id
        for model in config.models
    ] == [
        "prevalence",
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "histogram_gradient_boosting",
    ]

    assert config.evaluation_seed == 20260729

    random_forest = next(
        model
        for model in config.models
        if model.model_id == "random_forest"
    )

    assert random_forest.parameter_dict == {
        "n_estimators": 200,
        "max_depth": 8,
        "min_samples_leaf": 10,
        "class_weight": None,
        "random_state": 20260729,
        "n_jobs": 1,
    }


def test_fits_and_scores_all_configured_models() -> None:
    datasets = _bundle()

    results = fit_and_score_baseline_models(
        config=_models_config(),
        datasets=datasets,
    )

    assert [
        result.model.model_id
        for result in results
    ] == [
        "prevalence",
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "histogram_gradient_boosting",
    ]

    for result in results:
        assert result.model.training_row_count == 40
        assert result.model.training_positive_count == 8
        assert result.model.training_negative_count == 32

        for original, scored in zip(
            datasets.splits,
            result.splits,
            strict=True,
        ):
            assert scored.row_count == original.row_count
            assert scored.targets.tolist() == (
                original.targets.tolist()
            )
            assert scored.episode_ids == original.episode_ids
            assert (
                scored.reference_dates
                == original.reference_dates
            )
            assert (
                scored.source_row_indices
                == original.source_row_indices
            )
            assert np.isfinite(
                scored.probabilities
            ).all()
            assert np.all(
                scored.probabilities >= 0.0
            )
            assert np.all(
                scored.probabilities <= 1.0
            )
            assert (
                scored.probabilities.flags.writeable
                is False
            )


def test_prevalence_scores_equal_training_rate() -> None:
    result = fit_and_score_baseline_models(
        config=_models_config(),
        datasets=_bundle(),
    )[0]

    expected = 8 / 40

    for scored in result.splits:
        np.testing.assert_array_equal(
            scored.probabilities,
            np.full(scored.row_count, expected),
        )


def test_repeated_fitting_is_deterministic() -> None:
    datasets = _bundle()
    config = _models_config()

    first = fit_and_score_baseline_models(
        config=config,
        datasets=datasets,
    )
    second = fit_and_score_baseline_models(
        config=config,
        datasets=datasets,
    )

    for first_result, second_result in zip(
        first,
        second,
        strict=True,
    ):
        assert (
            first_result.model.model_id
            == second_result.model.model_id
        )
        assert (
            first_result.model.parameters
            == second_result.model.parameters
        )

        for first_split, second_split in zip(
            first_result.splits,
            second_result.splits,
            strict=True,
        ):
            np.testing.assert_array_equal(
                first_split.probabilities,
                second_split.probabilities,
            )


def test_validation_and_test_do_not_change_training_fit() -> None:
    config = _models_config()

    first = fit_and_score_baseline_models(
        config=config,
        datasets=_bundle(
            validation_offset=100.0,
            test_offset=200.0,
        ),
    )
    second = fit_and_score_baseline_models(
        config=config,
        datasets=_bundle(
            validation_offset=999_999.0,
            test_offset=-999_999.0,
            validation_target_shift=2,
            test_target_shift=3,
        ),
    )

    for first_result, second_result in zip(
        first,
        second,
        strict=True,
    ):
        np.testing.assert_array_equal(
            first_result.train.probabilities,
            second_result.train.probabilities,
        )


def test_fitted_metadata_records_seed_and_versions() -> None:
    models = fit_baseline_models(
        config=_models_config(),
        datasets=_bundle(),
    )

    by_id = {
        model.model_id: model
        for model in models
    }

    assert (
        by_id["prevalence"].estimator_random_state
        is None
    )
    assert (
        by_id["logistic_regression"]
        .estimator_random_state
        is None
    )
    assert (
        by_id["decision_tree"]
        .estimator_random_state
        == 20260729
    )
    assert (
        by_id["random_forest"]
        .estimator_random_state
        == 20260729
    )
    assert (
        by_id["histogram_gradient_boosting"]
        .estimator_random_state
        == 20260729
    )

    versions = dict(models[0].package_versions)

    assert "numpy" in versions
    assert "scikit-learn" in versions


def test_rejects_unsupported_implementation() -> None:
    with pytest.raises(
        EvaluationModelError,
        match="Unsupported baseline implementation",
    ):
        BaselineModelConfig(
            model_id="unsupported",
            implementation="example.UnsupportedClassifier",
            parameters=(),
        )


def test_rejects_missing_stochastic_seed() -> None:
    with pytest.raises(
        EvaluationModelError,
        match="must define an integer random_state",
    ):
        BaselineModelConfig(
            model_id="random_forest",
            implementation=(
                "sklearn.ensemble."
                "RandomForestClassifier"
            ),
            parameters=(
                ("n_estimators", 10),
            ),
        )


def test_rejects_fitted_feature_contract_mismatch() -> None:
    datasets = _bundle()

    fitted = fit_baseline_models(
        config=_models_config(),
        datasets=datasets,
    )[0]

    mismatched = replace(
        fitted,
        feature_names=(
            "feature_c",
            "feature_b",
            "feature_a",
        ),
    )

    with pytest.raises(
        EvaluationModelError,
        match="feature names do not match",
    ):
        score_fitted_baseline_model(
            model=mismatched,
            datasets=datasets,
        )


class _NoProbabilityEstimator:
    classes_ = np.asarray([0, 1])


def test_rejects_estimator_without_probability_support() -> None:
    datasets = _bundle()

    model = FittedBaselineModel(
        model_id="invalid",
        implementation="custom",
        parameters=(),
        evaluation_seed=20260729,
        estimator_random_state=None,
        feature_names=datasets.feature_names,
        training_row_count=datasets.train.row_count,
        training_negative_count=32,
        training_positive_count=8,
        package_versions=(
            ("numpy", np.__version__),
        ),
        _estimator=_NoProbabilityEstimator(),
    )

    with pytest.raises(
        EvaluationModelError,
        match="does not expose predict_proba",
    ):
        score_fitted_baseline_model(
            model=model,
            datasets=datasets,
        )


def test_models_import_does_not_import_sklearn_or_pandas() -> None:
    script = """
import sys

from opensynhr.evaluation.models import (
    BaselineModelConfig,
    load_evaluation_models_config,
)

assert "sklearn" not in sys.modules
assert "pandas" not in sys.modules

print(BaselineModelConfig.__name__)
print(load_evaluation_models_config.__name__)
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
        "BaselineModelConfig",
        "load_evaluation_models_config",
    ]
