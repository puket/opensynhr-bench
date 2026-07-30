"""Deterministic baseline-model fitting and probability scoring."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from importlib import metadata
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import yaml
from numpy.typing import NDArray

from opensynhr.evaluation.config import EvaluationConfig
from opensynhr.evaluation.dataset import (
    EvaluationDatasetBundle,
    EvaluationSplitDataset,
)

ConfigurationValue: TypeAlias = (
    str | int | float | bool | None
)

_PREVALENCE_IMPLEMENTATION = "custom_train_prevalence"

_SUPPORTED_IMPLEMENTATIONS = {
    _PREVALENCE_IMPLEMENTATION,
    "sklearn.linear_model.LogisticRegression",
    "sklearn.tree.DecisionTreeClassifier",
    "sklearn.ensemble.RandomForestClassifier",
    "sklearn.ensemble.HistGradientBoostingClassifier",
}

_STOCHASTIC_IMPLEMENTATIONS = {
    "sklearn.tree.DecisionTreeClassifier",
    "sklearn.ensemble.RandomForestClassifier",
    "sklearn.ensemble.HistGradientBoostingClassifier",
}


class EvaluationModelError(ValueError):
    """Raised when baseline-model fitting violates its contract."""


@dataclass(frozen=True)
class BaselineModelConfig:
    """Configuration for one deterministic baseline model."""

    model_id: str
    implementation: str
    parameters: tuple[
        tuple[str, ConfigurationValue],
        ...,
    ]

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise EvaluationModelError(
                "Model identifier must be non-empty"
            )

        if self.implementation not in _SUPPORTED_IMPLEMENTATIONS:
            raise EvaluationModelError(
                "Unsupported baseline implementation: "
                f"{self.implementation!r}"
            )

        parameter_names = [
            name
            for name, _value in self.parameters
        ]

        if len(parameter_names) != len(set(parameter_names)):
            raise EvaluationModelError(
                "Model parameter names must be unique"
            )

        for name, value in self.parameters:
            if not name.strip():
                raise EvaluationModelError(
                    "Model parameter names must be non-empty"
                )

            if not isinstance(
                value,
                (str, int, float, bool, type(None)),
            ):
                raise EvaluationModelError(
                    f"Unsupported value for model parameter "
                    f"{name!r}"
                )

        if self.implementation in _STOCHASTIC_IMPLEMENTATIONS:
            random_state = self.parameter_dict.get(
                "random_state"
            )

            if (
                isinstance(random_state, bool)
                or not isinstance(random_state, int)
            ):
                raise EvaluationModelError(
                    f"Stochastic model {self.model_id!r} "
                    "must define an integer random_state"
                )

    @property
    def parameter_dict(
        self,
    ) -> dict[str, ConfigurationValue]:
        """Return configured parameters as a new dictionary."""
        return dict(self.parameters)

    @property
    def estimator_random_state(self) -> int | None:
        """Return the estimator random state when configured."""
        value = self.parameter_dict.get("random_state")

        if isinstance(value, bool) or not isinstance(value, int):
            return None

        return value


@dataclass(frozen=True)
class EvaluationModelsConfig:
    """Enabled deterministic baseline-model configurations."""

    models: tuple[BaselineModelConfig, ...]
    evaluation_seed: int

    def __post_init__(self) -> None:
        if not self.models:
            raise EvaluationModelError(
                "At least one baseline model must be enabled"
            )

        identifiers = [
            model.model_id
            for model in self.models
        ]

        if len(identifiers) != len(set(identifiers)):
            raise EvaluationModelError(
                "Enabled model identifiers must be unique"
            )

        if isinstance(self.evaluation_seed, bool):
            raise EvaluationModelError(
                "Evaluation seed must be an integer"
            )


@dataclass(frozen=True)
class FittedBaselineModel:
    """A fitted estimator with auditable training metadata."""

    model_id: str
    implementation: str
    parameters: tuple[
        tuple[str, ConfigurationValue],
        ...,
    ]
    evaluation_seed: int
    estimator_random_state: int | None
    feature_names: tuple[str, ...]
    training_row_count: int
    training_negative_count: int
    training_positive_count: int
    package_versions: tuple[tuple[str, str], ...]
    _estimator: object = field(
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if self.training_row_count <= 0:
            raise EvaluationModelError(
                "Training row count must be positive"
            )

        if (
            self.training_negative_count
            + self.training_positive_count
            != self.training_row_count
        ):
            raise EvaluationModelError(
                "Training class counts do not match "
                "the training row count"
            )

        if not self.feature_names:
            raise EvaluationModelError(
                "Fitted model must declare feature names"
            )


@dataclass(frozen=True)
class ModelScoreDataset:
    """Probability scores aligned with one official split."""

    model_id: str
    split: str
    feature_names: tuple[str, ...]
    probabilities: NDArray[np.float64]
    targets: NDArray[np.int8]
    episode_ids: tuple[str, ...]
    reference_dates: tuple[date, ...]
    source_row_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        row_count = self.probabilities.shape[0]

        if self.probabilities.ndim != 1:
            raise EvaluationModelError(
                "Probability scores must be one-dimensional"
            )

        if self.targets.ndim != 1:
            raise EvaluationModelError(
                "Score targets must be one-dimensional"
            )

        aligned_lengths = {
            row_count,
            self.targets.shape[0],
            len(self.episode_ids),
            len(self.reference_dates),
            len(self.source_row_indices),
        }

        if len(aligned_lengths) != 1:
            raise EvaluationModelError(
                "Model scores are not aligned with split rows"
            )

        if not np.isfinite(self.probabilities).all():
            raise EvaluationModelError(
                "Probability scores must be finite"
            )

        if (
            np.any(self.probabilities < 0.0)
            or np.any(self.probabilities > 1.0)
        ):
            raise EvaluationModelError(
                "Probability scores must fall within [0, 1]"
            )

        if self.probabilities.flags.writeable:
            raise EvaluationModelError(
                "Probability scores must be read-only"
            )

    @property
    def row_count(self) -> int:
        """Return the number of scored rows."""
        return int(self.probabilities.shape[0])


@dataclass(frozen=True)
class BaselineModelScores:
    """Fitted-model metadata and aligned split probabilities."""

    model: FittedBaselineModel
    train: ModelScoreDataset
    validation: ModelScoreDataset
    test: ModelScoreDataset

    def __post_init__(self) -> None:
        expected_splits = (
            ("train", self.train),
            ("validation", self.validation),
            ("test", self.test),
        )

        for expected_split, dataset in expected_splits:
            if dataset.split != expected_split:
                raise EvaluationModelError(
                    "Scored split ordering does not match "
                    "the official evaluation contract"
                )

            if dataset.model_id != self.model.model_id:
                raise EvaluationModelError(
                    "Score dataset model identifier does not "
                    "match fitted-model metadata"
                )

    @property
    def splits(
        self,
    ) -> tuple[ModelScoreDataset, ...]:
        """Return scored datasets in official split order."""
        return (
            self.train,
            self.validation,
            self.test,
        )


def _required_mapping(
    document: Mapping[str, Any],
    key: str,
) -> Mapping[str, Any]:
    value = document.get(key)

    if not isinstance(value, Mapping):
        raise EvaluationModelError(
            f"Configuration section {key!r} must be a mapping"
        )

    return value


def _required_string(
    document: Mapping[str, Any],
    key: str,
) -> str:
    value = document.get(key)

    if not isinstance(value, str) or not value.strip():
        raise EvaluationModelError(
            f"Configuration field {key!r} must be "
            "a non-empty string"
        )

    return value


def _required_bool(
    document: Mapping[str, Any],
    key: str,
) -> bool:
    value = document.get(key)

    if not isinstance(value, bool):
        raise EvaluationModelError(
            f"Configuration field {key!r} must be a boolean"
        )

    return value


def _required_int(
    document: Mapping[str, Any],
    key: str,
) -> int:
    value = document.get(key)

    if isinstance(value, bool) or not isinstance(value, int):
        raise EvaluationModelError(
            f"Configuration field {key!r} must be an integer"
        )

    return value


def _configuration_value(
    *,
    model_id: str,
    parameter_name: str,
    value: Any,
) -> ConfigurationValue:
    if not isinstance(
        value,
        (str, int, float, bool, type(None)),
    ):
        raise EvaluationModelError(
            f"Unsupported configured value for model "
            f"{model_id!r} parameter {parameter_name!r}"
        )

    return value


def load_evaluation_models_config(
    config: EvaluationConfig,
) -> EvaluationModelsConfig:
    """Load enabled baseline models from evaluation YAML."""
    path = Path(config.source_path)

    try:
        document = yaml.safe_load(
            path.read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        raise
    except yaml.YAMLError as exc:
        raise EvaluationModelError(
            f"Invalid evaluation YAML: {path}"
        ) from exc

    if not isinstance(document, Mapping):
        raise EvaluationModelError(
            "Evaluation configuration root must be a mapping"
        )

    configured_models = _required_mapping(
        document,
        "models",
    )
    reproducibility = _required_mapping(
        document,
        "reproducibility",
    )

    enabled_models: list[BaselineModelConfig] = []

    for model_id, model_document in configured_models.items():
        if not isinstance(model_id, str):
            raise EvaluationModelError(
                "Model identifiers must be strings"
            )

        if not isinstance(model_document, Mapping):
            raise EvaluationModelError(
                f"Model configuration {model_id!r} "
                "must be a mapping"
            )

        enabled = _required_bool(
            model_document,
            "enabled",
        )

        if not enabled:
            continue

        implementation = _required_string(
            model_document,
            "implementation",
        )

        parameter_document = model_document.get(
            "parameters",
            {},
        )

        if not isinstance(parameter_document, Mapping):
            raise EvaluationModelError(
                f"Model parameters for {model_id!r} "
                "must be a mapping"
            )

        parameters = tuple(
            (
                str(parameter_name),
                _configuration_value(
                    model_id=model_id,
                    parameter_name=str(parameter_name),
                    value=value,
                ),
            )
            for parameter_name, value
            in parameter_document.items()
        )

        enabled_models.append(
            BaselineModelConfig(
                model_id=model_id,
                implementation=implementation,
                parameters=parameters,
            )
        )

    return EvaluationModelsConfig(
        models=tuple(enabled_models),
        evaluation_seed=_required_int(
            reproducibility,
            "evaluation_seed",
        ),
    )


class _TrainPrevalenceEstimator:
    """Internal train-prevalence probability estimator."""

    def fit(
        self,
        features: NDArray[np.float64],
        targets: NDArray[np.int8],
    ) -> _TrainPrevalenceEstimator:
        del features

        self.classes_ = np.asarray(
            [0, 1],
            dtype=np.int8,
        )
        self.positive_probability_ = float(
            np.mean(targets)
        )

        return self

    def predict_proba(
        self,
        features: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        row_count = int(features.shape[0])

        positive = np.full(
            row_count,
            self.positive_probability_,
            dtype=np.float64,
        )

        return np.column_stack(
            (
                1.0 - positive,
                positive,
            )
        )


def _build_estimator(
    model: BaselineModelConfig,
) -> object:
    parameters = model.parameter_dict

    if model.implementation == _PREVALENCE_IMPLEMENTATION:
        if parameters:
            raise EvaluationModelError(
                "Train-prevalence baseline must not define "
                "estimator parameters"
            )

        return _TrainPrevalenceEstimator()

    if (
        model.implementation
        == "sklearn.linear_model.LogisticRegression"
    ):
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(**parameters)

    if (
        model.implementation
        == "sklearn.tree.DecisionTreeClassifier"
    ):
        from sklearn.tree import DecisionTreeClassifier

        return DecisionTreeClassifier(**parameters)

    if (
        model.implementation
        == "sklearn.ensemble.RandomForestClassifier"
    ):
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(**parameters)

    if (
        model.implementation
        == (
            "sklearn.ensemble."
            "HistGradientBoostingClassifier"
        )
    ):
        from sklearn.ensemble import (
            HistGradientBoostingClassifier,
        )

        return HistGradientBoostingClassifier(
            **parameters
        )

    raise EvaluationModelError(
        "Unsupported baseline implementation: "
        f"{model.implementation!r}"
    )


def _validate_preprocessed_datasets(
    datasets: EvaluationDatasetBundle,
) -> None:
    if not datasets.feature_names:
        raise EvaluationModelError(
            "Evaluation datasets must declare model features"
        )

    for dataset in datasets.splits:
        matrix = np.asarray(
            dataset.features,
            dtype=np.float64,
        )

        if matrix.ndim != 2:
            raise EvaluationModelError(
                f"Split {dataset.split!r} feature matrix "
                "must be two-dimensional"
            )

        if matrix.shape[1] != len(datasets.feature_names):
            raise EvaluationModelError(
                f"Split {dataset.split!r} feature width "
                "does not match the feature contract"
            )

        if dataset.feature_names != datasets.feature_names:
            raise EvaluationModelError(
                f"Split {dataset.split!r} feature names "
                "do not match the evaluation bundle"
            )

        if not np.isfinite(matrix).all():
            raise EvaluationModelError(
                f"Split {dataset.split!r} contains "
                "non-finite preprocessed features"
            )

        targets = np.asarray(dataset.targets)

        if targets.ndim != 1:
            raise EvaluationModelError(
                f"Split {dataset.split!r} targets must be "
                "one-dimensional"
            )

        if not np.isin(targets, (0, 1)).all():
            raise EvaluationModelError(
                f"Split {dataset.split!r} contains "
                "non-binary targets"
            )

    training_classes = np.unique(
        datasets.train.targets
    )

    if not np.array_equal(
        training_classes,
        np.asarray([0, 1]),
    ):
        raise EvaluationModelError(
            "Training targets must contain both binary classes"
        )


def _package_versions() -> tuple[tuple[str, str], ...]:
    return (
        ("numpy", metadata.version("numpy")),
        (
            "scikit-learn",
            metadata.version("scikit-learn"),
        ),
    )


def fit_baseline_models(
    *,
    config: EvaluationModelsConfig,
    datasets: EvaluationDatasetBundle,
) -> tuple[FittedBaselineModel, ...]:
    """Fit every enabled baseline using train rows only."""
    _validate_preprocessed_datasets(datasets)

    training_features = np.array(
        datasets.train.features,
        dtype=np.float64,
        copy=True,
    )
    training_targets = np.array(
        datasets.train.targets,
        dtype=np.int8,
        copy=True,
    )

    negative_count = int(
        np.count_nonzero(training_targets == 0)
    )
    positive_count = int(
        np.count_nonzero(training_targets == 1)
    )

    versions = _package_versions()
    fitted_models: list[FittedBaselineModel] = []

    for model_config in config.models:
        estimator = _build_estimator(model_config)

        fit_method = getattr(estimator, "fit", None)

        if not callable(fit_method):
            raise EvaluationModelError(
                f"Estimator for model "
                f"{model_config.model_id!r} "
                "does not expose fit"
            )

        fitted_estimator = fit_method(
            training_features,
            training_targets,
        )

        fitted_models.append(
            FittedBaselineModel(
                model_id=model_config.model_id,
                implementation=(
                    model_config.implementation
                ),
                parameters=model_config.parameters,
                evaluation_seed=config.evaluation_seed,
                estimator_random_state=(
                    model_config.estimator_random_state
                ),
                feature_names=datasets.feature_names,
                training_row_count=(
                    datasets.train.row_count
                ),
                training_negative_count=negative_count,
                training_positive_count=positive_count,
                package_versions=versions,
                _estimator=fitted_estimator,
            )
        )

    return tuple(fitted_models)


def _readonly_probabilities(
    values: NDArray[np.float64],
) -> NDArray[np.float64]:
    result = np.array(
        values,
        dtype=np.float64,
        copy=True,
    )
    result.setflags(write=False)

    return result


def _positive_class_probabilities(
    *,
    model: FittedBaselineModel,
    dataset: EvaluationSplitDataset,
) -> NDArray[np.float64]:
    predict_proba = getattr(
        model._estimator,
        "predict_proba",
        None,
    )

    if not callable(predict_proba):
        raise EvaluationModelError(
            f"Estimator for model {model.model_id!r} "
            "does not expose predict_proba"
        )

    raw_probabilities = np.asarray(
        predict_proba(dataset.features),
        dtype=np.float64,
    )

    if raw_probabilities.ndim != 2:
        raise EvaluationModelError(
            f"Estimator for model {model.model_id!r} "
            "returned a non-matrix probability output"
        )

    if raw_probabilities.shape[0] != dataset.row_count:
        raise EvaluationModelError(
            f"Estimator for model {model.model_id!r} "
            "returned an incorrect probability row count"
        )

    classes = np.asarray(
        getattr(model._estimator, "classes_", ()),
    )

    if classes.ndim != 1:
        raise EvaluationModelError(
            f"Estimator for model {model.model_id!r} "
            "does not expose one-dimensional classes_"
        )

    positive_indices = np.flatnonzero(classes == 1)

    if positive_indices.size != 1:
        raise EvaluationModelError(
            f"Estimator for model {model.model_id!r} "
            "does not expose binary positive class 1"
        )

    positive_index = int(positive_indices[0])

    if positive_index >= raw_probabilities.shape[1]:
        raise EvaluationModelError(
            f"Estimator for model {model.model_id!r} "
            "returned a probability-column mismatch"
        )

    probabilities = raw_probabilities[
        :,
        positive_index,
    ]

    if not np.isfinite(probabilities).all():
        raise EvaluationModelError(
            f"Estimator for model {model.model_id!r} "
            "returned non-finite probabilities"
        )

    if (
        np.any(probabilities < 0.0)
        or np.any(probabilities > 1.0)
    ):
        raise EvaluationModelError(
            f"Estimator for model {model.model_id!r} "
            "returned probabilities outside [0, 1]"
        )

    return _readonly_probabilities(probabilities)


def _score_split(
    *,
    model: FittedBaselineModel,
    dataset: EvaluationSplitDataset,
) -> ModelScoreDataset:
    if dataset.feature_names != model.feature_names:
        raise EvaluationModelError(
            f"Split {dataset.split!r} feature names or "
            "ordering do not match the fitted model"
        )

    return ModelScoreDataset(
        model_id=model.model_id,
        split=dataset.split,
        feature_names=dataset.feature_names,
        probabilities=_positive_class_probabilities(
            model=model,
            dataset=dataset,
        ),
        targets=dataset.targets,
        episode_ids=dataset.episode_ids,
        reference_dates=dataset.reference_dates,
        source_row_indices=dataset.source_row_indices,
    )


def score_fitted_baseline_model(
    *,
    model: FittedBaselineModel,
    datasets: EvaluationDatasetBundle,
) -> BaselineModelScores:
    """Score all official supervised splits."""
    _validate_preprocessed_datasets(datasets)

    if datasets.feature_names != model.feature_names:
        raise EvaluationModelError(
            "Evaluation bundle feature names do not match "
            "the fitted model"
        )

    return BaselineModelScores(
        model=model,
        train=_score_split(
            model=model,
            dataset=datasets.train,
        ),
        validation=_score_split(
            model=model,
            dataset=datasets.validation,
        ),
        test=_score_split(
            model=model,
            dataset=datasets.test,
        ),
    )


def score_baseline_models(
    *,
    models: tuple[FittedBaselineModel, ...],
    datasets: EvaluationDatasetBundle,
) -> tuple[BaselineModelScores, ...]:
    """Score multiple fitted models in configuration order."""
    return tuple(
        score_fitted_baseline_model(
            model=model,
            datasets=datasets,
        )
        for model in models
    )


def fit_and_score_baseline_models(
    *,
    config: EvaluationModelsConfig,
    datasets: EvaluationDatasetBundle,
) -> tuple[BaselineModelScores, ...]:
    """Fit enabled baselines on train and score all splits."""
    models = fit_baseline_models(
        config=config,
        datasets=datasets,
    )

    return score_baseline_models(
        models=models,
        datasets=datasets,
    )
