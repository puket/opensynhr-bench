"""Deterministic expected-calibration-error diagnostics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from opensynhr.evaluation.config import EvaluationConfig
from opensynhr.evaluation.models import (
    BaselineModelScores,
    ModelScoreDataset,
)

_UNIFORM_BINNING = "uniform"
_BOUNDARY_RULE = (
    "left_closed_right_open_except_final_closed"
)


class EvaluationCalibrationError(ValueError):
    """Raised when calibration diagnostics violate their contract."""


@dataclass(frozen=True)
class EvaluationCalibrationConfig:
    """Configured calibration diagnostics."""

    expected_calibration_error_enabled: bool
    bin_count: int
    binning: str
    calibration_intercept_enabled: bool
    calibration_slope_enabled: bool

    def __post_init__(self) -> None:
        if self.bin_count <= 0:
            raise EvaluationCalibrationError(
                "Calibration bin count must be positive"
            )

        if self.binning != _UNIFORM_BINNING:
            raise EvaluationCalibrationError(
                "Only uniform calibration binning is supported"
            )

        if self.calibration_intercept_enabled:
            raise EvaluationCalibrationError(
                "Calibration intercept is not implemented"
            )

        if self.calibration_slope_enabled:
            raise EvaluationCalibrationError(
                "Calibration slope is not implemented"
            )


@dataclass(frozen=True)
class CalibrationBin:
    """Auditable diagnostics for one probability bin."""

    bin_index: int
    lower_bound: float
    upper_bound: float
    lower_inclusive: bool
    upper_inclusive: bool
    row_count: int
    positive_count: int
    mean_probability: float | None
    observed_event_rate: float | None
    absolute_gap: float | None
    weighted_contribution: float

    def __post_init__(self) -> None:
        if self.bin_index < 0:
            raise EvaluationCalibrationError(
                "Calibration bin index cannot be negative"
            )

        if (
            not np.isfinite(self.lower_bound)
            or not np.isfinite(self.upper_bound)
            or self.lower_bound < 0.0
            or self.upper_bound > 1.0
            or self.lower_bound >= self.upper_bound
        ):
            raise EvaluationCalibrationError(
                "Calibration bin boundaries are invalid"
            )

        if not self.lower_inclusive:
            raise EvaluationCalibrationError(
                "Calibration bins must be left-inclusive"
            )

        if self.row_count < 0:
            raise EvaluationCalibrationError(
                "Calibration bin row count cannot be negative"
            )

        if (
            self.positive_count < 0
            or self.positive_count > self.row_count
        ):
            raise EvaluationCalibrationError(
                "Calibration positive count is invalid"
            )

        if (
            not np.isfinite(self.weighted_contribution)
            or self.weighted_contribution < 0.0
        ):
            raise EvaluationCalibrationError(
                "Calibration contribution must be finite "
                "and non-negative"
            )

        diagnostic_values = (
            self.mean_probability,
            self.observed_event_rate,
            self.absolute_gap,
        )

        if self.row_count == 0:
            if any(
                value is not None
                for value in diagnostic_values
            ):
                raise EvaluationCalibrationError(
                    "Empty calibration bins must expose "
                    "unavailable diagnostics"
                )

            if self.weighted_contribution != 0.0:
                raise EvaluationCalibrationError(
                    "Empty calibration bins must contribute zero"
                )

            return

        if any(value is None for value in diagnostic_values):
            raise EvaluationCalibrationError(
                "Non-empty calibration bins must expose diagnostics"
            )

        numeric_values = np.asarray(
            diagnostic_values,
            dtype=np.float64,
        )

        if (
            not np.isfinite(numeric_values).all()
            or np.any(numeric_values < 0.0)
            or np.any(numeric_values > 1.0)
        ):
            raise EvaluationCalibrationError(
                "Calibration-bin diagnostics must be finite "
                "and within [0, 1]"
            )


@dataclass(frozen=True)
class ExpectedCalibrationErrorResult:
    """ECE and ordered per-bin evidence for one model split."""

    model_id: str
    split: str
    row_count: int
    bin_count: int
    binning: str
    boundary_rule: str
    expected_calibration_error: float
    bins: tuple[CalibrationBin, ...]

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise EvaluationCalibrationError(
                "Calibration model identifier must be non-empty"
            )

        if not self.split.strip():
            raise EvaluationCalibrationError(
                "Calibration split must be non-empty"
            )

        if self.row_count <= 0:
            raise EvaluationCalibrationError(
                "Calibration row count must be positive"
            )

        if self.bin_count != len(self.bins):
            raise EvaluationCalibrationError(
                "Calibration bin count does not match "
                "the reported bins"
            )

        if self.binning != _UNIFORM_BINNING:
            raise EvaluationCalibrationError(
                "Calibration result must use uniform binning"
            )

        if self.boundary_rule != _BOUNDARY_RULE:
            raise EvaluationCalibrationError(
                "Calibration boundary rule is invalid"
            )

        if (
            not np.isfinite(self.expected_calibration_error)
            or self.expected_calibration_error < 0.0
            or self.expected_calibration_error > 1.0
        ):
            raise EvaluationCalibrationError(
                "Expected calibration error must be finite "
                "and within [0, 1]"
            )

        expected_indices = tuple(
            range(self.bin_count)
        )
        actual_indices = tuple(
            bin_result.bin_index
            for bin_result in self.bins
        )

        if actual_indices != expected_indices:
            raise EvaluationCalibrationError(
                "Calibration bins must be ordered by index"
            )

        reported_rows = sum(
            bin_result.row_count
            for bin_result in self.bins
        )

        if reported_rows != self.row_count:
            raise EvaluationCalibrationError(
                "Calibration bin counts do not reconcile "
                "with the split row count"
            )

        contribution_sum = float(
            sum(
                bin_result.weighted_contribution
                for bin_result in self.bins
            )
        )

        if not np.isclose(
            contribution_sum,
            self.expected_calibration_error,
            rtol=0.0,
            atol=1e-15,
        ):
            raise EvaluationCalibrationError(
                "Calibration contributions do not reconcile "
                "with expected calibration error"
            )


@dataclass(frozen=True)
class BaselineModelCalibration:
    """ECE diagnostics for all supervised splits of one model."""

    model_id: str
    train: ExpectedCalibrationErrorResult
    validation: ExpectedCalibrationErrorResult
    test: ExpectedCalibrationErrorResult

    def __post_init__(self) -> None:
        expected = (
            ("train", self.train),
            ("validation", self.validation),
            ("test", self.test),
        )

        for expected_split, result in expected:
            if result.split != expected_split:
                raise EvaluationCalibrationError(
                    "Calibration split ordering does not match "
                    "the official evaluation contract"
                )

            if result.model_id != self.model_id:
                raise EvaluationCalibrationError(
                    "Calibration model identifiers do not align"
                )

    @property
    def splits(
        self,
    ) -> tuple[ExpectedCalibrationErrorResult, ...]:
        """Return calibration diagnostics in official split order."""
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
        raise EvaluationCalibrationError(
            f"Configuration section {key!r} must be a mapping"
        )

    return value


def _required_bool(
    document: Mapping[str, Any],
    key: str,
) -> bool:
    value = document.get(key)

    if not isinstance(value, bool):
        raise EvaluationCalibrationError(
            f"Configuration field {key!r} must be boolean"
        )

    return value


def _required_int(
    document: Mapping[str, Any],
    key: str,
) -> int:
    value = document.get(key)

    if isinstance(value, bool) or not isinstance(value, int):
        raise EvaluationCalibrationError(
            f"Configuration field {key!r} must be an integer"
        )

    return value


def _required_string(
    document: Mapping[str, Any],
    key: str,
) -> str:
    value = document.get(key)

    if not isinstance(value, str) or not value.strip():
        raise EvaluationCalibrationError(
            f"Configuration field {key!r} must be "
            "a non-empty string"
        )

    return value


def load_evaluation_calibration_config(
    config: EvaluationConfig,
) -> EvaluationCalibrationConfig:
    """Load calibration-diagnostic configuration."""
    path = Path(config.source_path)

    try:
        document = yaml.safe_load(
            path.read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        raise
    except yaml.YAMLError as exc:
        raise EvaluationCalibrationError(
            f"Invalid evaluation YAML: {path}"
        ) from exc

    if not isinstance(document, Mapping):
        raise EvaluationCalibrationError(
            "Evaluation configuration root must be a mapping"
        )

    calibration = _required_mapping(
        document,
        "calibration",
    )
    expected_calibration_error = _required_mapping(
        calibration,
        "expected_calibration_error",
    )

    return EvaluationCalibrationConfig(
        expected_calibration_error_enabled=_required_bool(
            expected_calibration_error,
            "enabled",
        ),
        bin_count=_required_int(
            expected_calibration_error,
            "bins",
        ),
        binning=_required_string(
            expected_calibration_error,
            "binning",
        ),
        calibration_intercept_enabled=_required_bool(
            calibration,
            "calibration_intercept",
        ),
        calibration_slope_enabled=_required_bool(
            calibration,
            "calibration_slope",
        ),
    )


def _validated_inputs(
    *,
    targets: NDArray[np.int8],
    probabilities: NDArray[np.float64],
) -> tuple[
    NDArray[np.int8],
    NDArray[np.float64],
]:
    target_values = np.asarray(targets)
    probability_values = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if target_values.ndim != 1:
        raise EvaluationCalibrationError(
            "Calibration targets must be one-dimensional"
        )

    if probability_values.ndim != 1:
        raise EvaluationCalibrationError(
            "Calibration probabilities must be one-dimensional"
        )

    if target_values.shape[0] != probability_values.shape[0]:
        raise EvaluationCalibrationError(
            "Calibration targets and probabilities "
            "are not aligned"
        )

    if target_values.shape[0] == 0:
        raise EvaluationCalibrationError(
            "Calibration inputs cannot be empty"
        )

    if not np.isin(target_values, (0, 1)).all():
        raise EvaluationCalibrationError(
            "Calibration targets must be binary"
        )

    if not np.isfinite(probability_values).all():
        raise EvaluationCalibrationError(
            "Calibration probabilities must be finite"
        )

    if (
        np.any(probability_values < 0.0)
        or np.any(probability_values > 1.0)
    ):
        raise EvaluationCalibrationError(
            "Calibration probabilities must fall within [0, 1]"
        )

    return (
        np.asarray(target_values, dtype=np.int8),
        probability_values,
    )


def calculate_expected_calibration_error(
    *,
    model_id: str,
    split: str,
    targets: NDArray[np.int8],
    probabilities: NDArray[np.float64],
    config: EvaluationCalibrationConfig,
) -> ExpectedCalibrationErrorResult:
    """Calculate uniform-bin expected calibration error."""
    if not config.expected_calibration_error_enabled:
        raise EvaluationCalibrationError(
            "Expected calibration error is disabled"
        )

    target_values, probability_values = _validated_inputs(
        targets=targets,
        probabilities=probabilities,
    )

    edges = np.linspace(
        0.0,
        1.0,
        config.bin_count + 1,
        dtype=np.float64,
    )

    bin_indices = (
        np.searchsorted(
            edges,
            probability_values,
            side="right",
        )
        - 1
    )

    bin_indices = np.clip(
        bin_indices,
        0,
        config.bin_count - 1,
    )

    total_count = int(target_values.shape[0])
    results: list[CalibrationBin] = []

    for bin_index in range(config.bin_count):
        mask = bin_indices == bin_index
        row_count = int(np.count_nonzero(mask))
        lower_bound = float(edges[bin_index])
        upper_bound = float(edges[bin_index + 1])

        if row_count == 0:
            results.append(
                CalibrationBin(
                    bin_index=bin_index,
                    lower_bound=lower_bound,
                    upper_bound=upper_bound,
                    lower_inclusive=True,
                    upper_inclusive=(
                        bin_index == config.bin_count - 1
                    ),
                    row_count=0,
                    positive_count=0,
                    mean_probability=None,
                    observed_event_rate=None,
                    absolute_gap=None,
                    weighted_contribution=0.0,
                )
            )
            continue

        bin_targets = target_values[mask]
        bin_probabilities = probability_values[mask]

        positive_count = int(
            np.count_nonzero(bin_targets == 1)
        )
        mean_probability = float(
            np.mean(
                bin_probabilities,
                dtype=np.float64,
            )
        )
        observed_event_rate = float(
            positive_count / row_count
        )
        absolute_gap = float(
            abs(
                mean_probability
                - observed_event_rate
            )
        )
        weighted_contribution = float(
            (row_count / total_count)
            * absolute_gap
        )

        results.append(
            CalibrationBin(
                bin_index=bin_index,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                lower_inclusive=True,
                upper_inclusive=(
                    bin_index == config.bin_count - 1
                ),
                row_count=row_count,
                positive_count=positive_count,
                mean_probability=mean_probability,
                observed_event_rate=observed_event_rate,
                absolute_gap=absolute_gap,
                weighted_contribution=weighted_contribution,
            )
        )

    bins = tuple(results)
    expected_calibration_error = float(
        sum(
            bin_result.weighted_contribution
            for bin_result in bins
        )
    )

    return ExpectedCalibrationErrorResult(
        model_id=model_id,
        split=split,
        row_count=total_count,
        bin_count=config.bin_count,
        binning=config.binning,
        boundary_rule=_BOUNDARY_RULE,
        expected_calibration_error=(
            expected_calibration_error
        ),
        bins=bins,
    )


def _evaluate_score_dataset(
    *,
    scores: ModelScoreDataset,
    config: EvaluationCalibrationConfig,
) -> ExpectedCalibrationErrorResult:
    return calculate_expected_calibration_error(
        model_id=scores.model_id,
        split=scores.split,
        targets=scores.targets,
        probabilities=scores.probabilities,
        config=config,
    )


def evaluate_baseline_model_calibration(
    *,
    scores: BaselineModelScores,
    config: EvaluationCalibrationConfig,
) -> BaselineModelCalibration:
    """Calculate ECE for every supervised split of one model."""
    return BaselineModelCalibration(
        model_id=scores.model.model_id,
        train=_evaluate_score_dataset(
            scores=scores.train,
            config=config,
        ),
        validation=_evaluate_score_dataset(
            scores=scores.validation,
            config=config,
        ),
        test=_evaluate_score_dataset(
            scores=scores.test,
            config=config,
        ),
    )


def evaluate_baseline_models_calibration(
    *,
    scores: tuple[BaselineModelScores, ...],
    config: EvaluationCalibrationConfig,
) -> tuple[BaselineModelCalibration, ...]:
    """Calculate ECE for multiple models in model order."""
    return tuple(
        evaluate_baseline_model_calibration(
            scores=model_scores,
            config=config,
        )
        for model_scores in scores
    )
