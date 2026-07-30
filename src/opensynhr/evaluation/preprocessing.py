"""Training-only preprocessing for evaluation datasets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from opensynhr.evaluation.config import EvaluationConfig
from opensynhr.evaluation.dataset import (
    EvaluationDatasetBundle,
    EvaluationSplitDataset,
)


class EvaluationPreprocessingError(ValueError):
    """Raised when preprocessing violates its contract."""


@dataclass(frozen=True)
class EvaluationPreprocessingConfig:
    """Configuration for deterministic training-only preprocessing."""

    fit_split: str
    imputation_strategy: str
    scaling_enabled: bool
    with_mean: bool
    with_std: bool
    constant_feature_scale: float

    def __post_init__(self) -> None:
        if self.fit_split != "train":
            raise EvaluationPreprocessingError(
                "Preprocessing parameters must be fitted "
                "from the train split only"
            )

        if self.imputation_strategy != "median":
            raise EvaluationPreprocessingError(
                "Only median imputation is supported"
            )

        if (
            not np.isfinite(self.constant_feature_scale)
            or self.constant_feature_scale <= 0
        ):
            raise EvaluationPreprocessingError(
                "Constant-feature scale must be finite "
                "and greater than zero"
            )


@dataclass(frozen=True)
class FittedEvaluationPreprocessor:
    """Immutable preprocessing parameters fitted from training data."""

    feature_names: tuple[str, ...]
    fit_split: str
    imputation_strategy: str
    imputation_values: tuple[float, ...]
    scaling_enabled: bool
    with_mean: bool
    with_std: bool
    means: tuple[float, ...]
    scales: tuple[float, ...]
    training_missing_counts: tuple[int, ...]

    def __post_init__(self) -> None:
        lengths = {
            len(self.feature_names),
            len(self.imputation_values),
            len(self.means),
            len(self.scales),
            len(self.training_missing_counts),
        }

        if len(lengths) != 1:
            raise EvaluationPreprocessingError(
                "Fitted preprocessing statistics must align "
                "with the feature names"
            )

        if self.fit_split != "train":
            raise EvaluationPreprocessingError(
                "Fitted preprocessing state must originate "
                "from the train split"
            )

        if self.imputation_strategy != "median":
            raise EvaluationPreprocessingError(
                "Fitted preprocessing state must use "
                "median imputation"
            )

        fitted_values = np.asarray(
            (
                *self.imputation_values,
                *self.means,
                *self.scales,
            ),
            dtype=np.float64,
        )

        if not np.isfinite(fitted_values).all():
            raise EvaluationPreprocessingError(
                "Fitted preprocessing statistics must be finite"
            )

        if any(scale <= 0 for scale in self.scales):
            raise EvaluationPreprocessingError(
                "Fitted feature scales must be greater than zero"
            )

        if any(count < 0 for count in self.training_missing_counts):
            raise EvaluationPreprocessingError(
                "Training missing counts cannot be negative"
            )


@dataclass(frozen=True)
class PreprocessedEvaluationBundle:
    """Fitted preprocessing state and transformed datasets."""

    preprocessor: FittedEvaluationPreprocessor
    datasets: EvaluationDatasetBundle


def _required_mapping(
    document: Mapping[str, Any],
    key: str,
) -> Mapping[str, Any]:
    value = document.get(key)

    if not isinstance(value, Mapping):
        raise EvaluationPreprocessingError(
            f"Configuration section {key!r} must be a mapping"
        )

    return value


def _required_string(
    section: Mapping[str, Any],
    key: str,
) -> str:
    value = section.get(key)

    if not isinstance(value, str) or not value.strip():
        raise EvaluationPreprocessingError(
            f"Configuration field {key!r} must be "
            "a non-empty string"
        )

    return value


def _required_bool(
    section: Mapping[str, Any],
    key: str,
) -> bool:
    value = section.get(key)

    if not isinstance(value, bool):
        raise EvaluationPreprocessingError(
            f"Configuration field {key!r} must be a boolean"
        )

    return value


def _required_float(
    section: Mapping[str, Any],
    key: str,
) -> float:
    value = section.get(key)

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
    ):
        raise EvaluationPreprocessingError(
            f"Configuration field {key!r} must be numeric"
        )

    return float(value)


def load_evaluation_preprocessing_config(
    config: EvaluationConfig,
) -> EvaluationPreprocessingConfig:
    """Load preprocessing settings from an evaluation config."""
    path = Path(config.source_path)

    try:
        document = yaml.safe_load(
            path.read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        raise
    except yaml.YAMLError as exc:
        raise EvaluationPreprocessingError(
            f"Invalid evaluation YAML: {path}"
        ) from exc

    if not isinstance(document, Mapping):
        raise EvaluationPreprocessingError(
            "Evaluation configuration root must be a mapping"
        )

    preprocessing = _required_mapping(
        document,
        "preprocessing",
    )
    numeric = _required_mapping(
        preprocessing,
        "numeric",
    )

    deterministic_feature_order = _required_bool(
        preprocessing,
        "deterministic_feature_order",
    )

    if not deterministic_feature_order:
        raise EvaluationPreprocessingError(
            "Preprocessing must preserve deterministic "
            "feature ordering"
        )

    scaling_enabled = _required_bool(
        numeric,
        "scale_for_linear_models",
    )

    return EvaluationPreprocessingConfig(
        fit_split=_required_string(
            preprocessing,
            "fit_split",
        ),
        imputation_strategy=_required_string(
            numeric,
            "missing_value_strategy",
        ),
        scaling_enabled=scaling_enabled,
        with_mean=scaling_enabled,
        with_std=scaling_enabled,
        constant_feature_scale=1.0,
    )


def _validate_training_matrix(
    bundle: EvaluationDatasetBundle,
) -> NDArray[np.float64]:
    matrix = np.asarray(
        bundle.train.features,
        dtype=np.float64,
    )

    if matrix.ndim != 2:
        raise EvaluationPreprocessingError(
            "Training feature matrix must be two-dimensional"
        )

    if matrix.shape[1] != len(bundle.feature_names):
        raise EvaluationPreprocessingError(
            "Training feature width does not match "
            "the declared feature names"
        )

    if np.isinf(matrix).any():
        raise EvaluationPreprocessingError(
            "Training feature matrix contains infinite values"
        )

    return matrix


def fit_evaluation_preprocessor(
    *,
    config: EvaluationPreprocessingConfig,
    datasets: EvaluationDatasetBundle,
) -> FittedEvaluationPreprocessor:
    """Fit preprocessing statistics using training rows only."""
    if config.fit_split != datasets.train.split:
        raise EvaluationPreprocessingError(
            "Configured preprocessing fit split does not "
            "match the training dataset"
        )

    matrix = _validate_training_matrix(datasets)

    missing_counts_array = np.isnan(matrix).sum(
        axis=0,
        dtype=np.int64,
    )
    observed_counts = (
        matrix.shape[0] - missing_counts_array
    )

    all_missing_indices = np.flatnonzero(
        observed_counts == 0
    )

    if all_missing_indices.size:
        names = [
            datasets.feature_names[index]
            for index in all_missing_indices
        ]

        raise EvaluationPreprocessingError(
            "Model features are entirely missing in training: "
            f"{names}"
        )

    imputation_values = np.nanmedian(
        matrix,
        axis=0,
    )

    imputed_training = np.where(
        np.isnan(matrix),
        imputation_values,
        matrix,
    )

    if not np.isfinite(imputed_training).all():
        raise EvaluationPreprocessingError(
            "Imputed training matrix contains "
            "non-finite values"
        )

    if config.scaling_enabled:
        if config.with_mean:
            means = imputed_training.mean(axis=0)
        else:
            means = np.zeros(
                imputed_training.shape[1],
                dtype=np.float64,
            )

        if config.with_std:
            raw_scales = imputed_training.std(
                axis=0,
                ddof=0,
            )

            scales = np.where(
                raw_scales == 0,
                config.constant_feature_scale,
                raw_scales,
            )
        else:
            scales = np.ones(
                imputed_training.shape[1],
                dtype=np.float64,
            )
    else:
        means = np.zeros(
            imputed_training.shape[1],
            dtype=np.float64,
        )
        scales = np.ones(
            imputed_training.shape[1],
            dtype=np.float64,
        )

    if (
        not np.isfinite(imputation_values).all()
        or not np.isfinite(means).all()
        or not np.isfinite(scales).all()
    ):
        raise EvaluationPreprocessingError(
            "Fitted preprocessing statistics contain "
            "non-finite values"
        )

    return FittedEvaluationPreprocessor(
        feature_names=datasets.feature_names,
        fit_split=config.fit_split,
        imputation_strategy=(
            config.imputation_strategy
        ),
        imputation_values=tuple(
            float(value)
            for value in imputation_values
        ),
        scaling_enabled=config.scaling_enabled,
        with_mean=config.with_mean,
        with_std=config.with_std,
        means=tuple(
            float(value)
            for value in means
        ),
        scales=tuple(
            float(value)
            for value in scales
        ),
        training_missing_counts=tuple(
            int(value)
            for value in missing_counts_array
        ),
    )


def _transform_split(
    *,
    preprocessor: FittedEvaluationPreprocessor,
    dataset: EvaluationSplitDataset,
) -> EvaluationSplitDataset:
    if dataset.feature_names != preprocessor.feature_names:
        raise EvaluationPreprocessingError(
            "Dataset feature names or ordering do not "
            "match the fitted preprocessor"
        )

    matrix = np.asarray(
        dataset.features,
        dtype=np.float64,
    )

    if np.isinf(matrix).any():
        raise EvaluationPreprocessingError(
            f"Split {dataset.split!r} contains infinite values"
        )

    imputation_values = np.asarray(
        preprocessor.imputation_values,
        dtype=np.float64,
    )
    means = np.asarray(
        preprocessor.means,
        dtype=np.float64,
    )
    scales = np.asarray(
        preprocessor.scales,
        dtype=np.float64,
    )

    transformed = np.where(
        np.isnan(matrix),
        imputation_values,
        matrix,
    )

    if preprocessor.scaling_enabled:
        if preprocessor.with_mean:
            transformed = transformed - means

        if preprocessor.with_std:
            transformed = transformed / scales

    if not np.isfinite(transformed).all():
        raise EvaluationPreprocessingError(
            f"Transformed split {dataset.split!r} "
            "contains non-finite values"
        )

    return EvaluationSplitDataset(
        split=dataset.split,
        feature_names=dataset.feature_names,
        features=transformed,
        targets=dataset.targets,
        episode_ids=dataset.episode_ids,
        reference_dates=dataset.reference_dates,
        source_row_indices=dataset.source_row_indices,
    )


def transform_evaluation_dataset(
    *,
    preprocessor: FittedEvaluationPreprocessor,
    datasets: EvaluationDatasetBundle,
) -> EvaluationDatasetBundle:
    """Transform all supervised splits using fitted parameters."""
    if datasets.feature_names != preprocessor.feature_names:
        raise EvaluationPreprocessingError(
            "Evaluation bundle feature names do not match "
            "the fitted preprocessor"
        )

    return EvaluationDatasetBundle(
        feature_names=datasets.feature_names,
        train=_transform_split(
            preprocessor=preprocessor,
            dataset=datasets.train,
        ),
        validation=_transform_split(
            preprocessor=preprocessor,
            dataset=datasets.validation,
        ),
        test=_transform_split(
            preprocessor=preprocessor,
            dataset=datasets.test,
        ),
    )


def fit_transform_evaluation_dataset(
    *,
    config: EvaluationPreprocessingConfig,
    datasets: EvaluationDatasetBundle,
) -> PreprocessedEvaluationBundle:
    """Fit on train and transform train, validation, and test."""
    preprocessor = fit_evaluation_preprocessor(
        config=config,
        datasets=datasets,
    )

    transformed = transform_evaluation_dataset(
        preprocessor=preprocessor,
        datasets=datasets,
    )

    return PreprocessedEvaluationBundle(
        preprocessor=preprocessor,
        datasets=transformed,
    )
