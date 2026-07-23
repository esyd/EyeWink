#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Synthetic inference validation for the EyeWink Zenodo preregistration.

Version: v0.2

This script resolves the remaining preregistration questions without reading
real discourse-category or ocular outcomes.

It tests:
1. true Poisson versus overdispersed negative-binomial blink data;
2. circular-shift permutation inference within recordings;
3. Holm correction within preregistered hypothesis families;
4. leave-one-speaker-out robustness criteria;
5. the previously proposed category-support rules.

The simulation uses only already known structural information:
- 6 speakers;
- 28 non-pilot baseline recordings;
- 1,441 transcript segments;
- the observed number of segments per recording.

No real content labels, gaze values, blink values, or associations are read.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import pandas as pd
    import scipy
    import statsmodels
    import statsmodels.api as sm
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install with:\n"
        "python -m pip install numpy pandas scipy statsmodels patsy\n"
        f"Original error: {exc}"
    )


VERSION = "v0.2"

RECORDING_SEGMENT_COUNTS: tuple[tuple[int, str, int], ...] = (
    (1, "Subject_1_Take03", 207),
    (2, "Subject_2_Take01", 43),
    (2, "Subject_2_Take03", 80),
    (2, "Subject_2_Take04", 46),
    (2, "Subject_2_Take05", 43),
    (3, "Subject_3_Take04", 36),
    (3, "Subject_3_Take07", 36),
    (3, "Subject_3_Take09", 10),
    (3, "Subject_3_Take10", 24),
    (3, "Subject_3_Take11", 29),
    (3, "Subject_3_Take12", 11),
    (3, "Subject_3_Take13", 20),
    (3, "Subject_3_Take14", 15),
    (4, "Subject_4_Take08", 46),
    (4, "Subject_4_Take09", 61),
    (4, "Subject_4_Take10", 80),
    (5, "Subject_5_Take01", 29),
    (5, "Subject_5_Take02", 13),
    (5, "Subject_5_Take03", 38),
    (5, "Subject_5_Take08", 55),
    (5, "Subject_5_Take09", 17),
    (5, "Subject_5_Take10", 46),
    (5, "Subject_5_Take11", 17),
    (6, "Subject_6_Take07", 66),
    (6, "Subject_6_Take08", 110),
    (6, "Subject_6_Take09", 75),
    (6, "Subject_6_Take10", 126),
    (6, "Subject_6_Take11", 62),
)

TEMPORAL_LEVELS = (
    "present_general",
    "past",
    "future_normative",
    "mixed_unclear",
)
MODALITY_LEVELS = (
    "real_events",
    "assumptions_recommendations",
)


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    temporal_probs: tuple[float, float, float, float]
    modality_prob_assumptions: float
    category_persistence: float
    outcome_ar1: float
    blink_alpha: float
    effect_pattern: str
    gaze_effect_scale: float
    blink_effect_scale: float
    blink_latent_noise_sd: float
    rare_future_speakers: tuple[int, ...] = ()
    rare_future_probability: float = 0.015


@dataclass(frozen=True)
class SupportRule:
    name: str
    min_segments_each_category_per_speaker: int
    min_supporting_speakers: int
    min_recordings_each_category: int


@dataclass(frozen=True)
class TestDefinition:
    name: str
    family: str
    predictor: str
    category: str
    reference: str
    outcome: str


SCENARIOS = (
    Scenario(
        name="null_poisson",
        description=(
            "No content effect and truly Poisson blink counts. Tests false "
            "positive control and Poisson retention."
        ),
        temporal_probs=(0.38, 0.32, 0.20, 0.10),
        modality_prob_assumptions=0.45,
        category_persistence=0.55,
        outcome_ar1=0.35,
        blink_alpha=0.0,
        effect_pattern="null",
        gaze_effect_scale=0.0,
        blink_effect_scale=0.0,
        blink_latent_noise_sd=0.0,
    ),
    Scenario(
        name="null_negative_binomial",
        description=(
            "No content effect with overdispersed blink counts. Tests false "
            "positive control and negative-binomial selection."
        ),
        temporal_probs=(0.38, 0.32, 0.20, 0.10),
        modality_prob_assumptions=0.45,
        category_persistence=0.55,
        outcome_ar1=0.35,
        blink_alpha=0.70,
        effect_pattern="null",
        gaze_effect_scale=0.0,
        blink_effect_scale=0.0,
        blink_latent_noise_sd=0.10,
    ),
    Scenario(
        name="consistent_effect",
        description=(
            "Modest content effects in the same direction in all speakers."
        ),
        temporal_probs=(0.38, 0.32, 0.20, 0.10),
        modality_prob_assumptions=0.45,
        category_persistence=0.55,
        outcome_ar1=0.35,
        blink_alpha=0.70,
        effect_pattern="consistent",
        gaze_effect_scale=1.0,
        blink_effect_scale=1.0,
        blink_latent_noise_sd=0.10,
    ),
    Scenario(
        name="rare_future_effect",
        description=(
            "Future-normative segments are rare for four speakers."
        ),
        temporal_probs=(0.44, 0.36, 0.10, 0.10),
        modality_prob_assumptions=0.30,
        category_persistence=0.60,
        outcome_ar1=0.35,
        blink_alpha=0.70,
        effect_pattern="consistent",
        gaze_effect_scale=1.0,
        blink_effect_scale=1.0,
        blink_latent_noise_sd=0.10,
        rare_future_speakers=(1, 2, 3, 4),
        rare_future_probability=0.015,
    ),
    Scenario(
        name="one_speaker_driven",
        description=(
            "Only Subject 6 has a strong effect. Tests robustness criteria."
        ),
        temporal_probs=(0.38, 0.32, 0.20, 0.10),
        modality_prob_assumptions=0.45,
        category_persistence=0.55,
        outcome_ar1=0.35,
        blink_alpha=0.70,
        effect_pattern="subject6_only",
        gaze_effect_scale=2.20,
        blink_effect_scale=2.20,
        blink_latent_noise_sd=0.10,
    ),
)

SUPPORT_RULES = (
    SupportRule("R2_candidate", 5, 4, 4),
    SupportRule("R3_recording_strict", 5, 4, 6),
    SupportRule("R4_count_strict", 10, 4, 6),
)

TESTS = (
    TestDefinition(
        "gaze_x_past_vs_present",
        "H1_temporal",
        "temporal",
        "past",
        "present_general",
        "gaze_x",
    ),
    TestDefinition(
        "gaze_y_past_vs_present",
        "H1_temporal",
        "temporal",
        "past",
        "present_general",
        "gaze_y",
    ),
    TestDefinition(
        "gaze_x_future_vs_present",
        "H1_temporal",
        "temporal",
        "future_normative",
        "present_general",
        "gaze_x",
    ),
    TestDefinition(
        "gaze_y_future_vs_present",
        "H1_temporal",
        "temporal",
        "future_normative",
        "present_general",
        "gaze_y",
    ),
    TestDefinition(
        "gaze_x_assumptions_vs_real",
        "H1_modality",
        "modality",
        "assumptions_recommendations",
        "real_events",
        "gaze_x",
    ),
    TestDefinition(
        "gaze_y_assumptions_vs_real",
        "H1_modality",
        "modality",
        "assumptions_recommendations",
        "real_events",
        "gaze_y",
    ),
    TestDefinition(
        "blink_past_vs_present",
        "H2_temporal",
        "temporal",
        "past",
        "present_general",
        "blink_count",
    ),
    TestDefinition(
        "blink_future_vs_present",
        "H2_temporal",
        "temporal",
        "future_normative",
        "present_general",
        "blink_count",
    ),
    TestDefinition(
        "blink_assumptions_vs_real",
        "H2_modality",
        "modality",
        "assumptions_recommendations",
        "real_events",
        "blink_count",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate permutation inference, blink distribution selection, "
            "and leave-one-speaker-out rules on synthetic data."
        )
    )
    parser.add_argument(
        "--replicates",
        type=int,
        default=30,
        help="Monte Carlo replicates per scenario. Default: 30.",
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=199,
        help=(
            "Circular-shift permutations per test. Use values ending in 9 "
            "for convenient p-value resolution. Default: 199."
        ),
    )
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument(
        "--output-dir",
        default="data/preregistration_simulation_v0_2",
    )
    parser.add_argument(
        "--dispersion-threshold",
        type=float,
        default=1.5,
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--save-example-data",
        action="store_true",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.replicates < 1:
        raise ValueError("--replicates must be >= 1.")
    if args.permutations < 19:
        raise ValueError("--permutations must be >= 19.")
    if args.dispersion_threshold <= 1:
        raise ValueError("--dispersion-threshold must be > 1.")
    if not 0 < args.alpha < 1:
        raise ValueError("--alpha must be between 0 and 1.")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return

    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)

    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def base_frame() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for speaker_number, recording_id, n_segments in RECORDING_SEGMENT_COUNTS:
        for sequence_index in range(n_segments):
            rows.append(
                {
                    "speaker_number": speaker_number,
                    "speaker_id": f"Subject_{speaker_number}",
                    "recording_id": recording_id,
                    "sequence_index": sequence_index,
                }
            )
    frame = pd.DataFrame(rows)
    if len(frame) != 1441:
        raise AssertionError(len(frame))
    return frame


def sticky_sequence(
    rng: np.random.Generator,
    n: int,
    levels: tuple[str, ...],
    probabilities: np.ndarray,
    persistence: float,
) -> np.ndarray:
    probabilities = probabilities / probabilities.sum()
    result = np.empty(n, dtype=object)
    result[0] = rng.choice(levels, p=probabilities)
    for index in range(1, n):
        if rng.random() < persistence:
            result[index] = result[index - 1]
        else:
            result[index] = rng.choice(levels, p=probabilities)
    return result


def ar1_noise(
    rng: np.random.Generator,
    n: int,
    rho: float,
    innovation_sd: float,
) -> np.ndarray:
    values = np.zeros(n, dtype=float)
    innovations = rng.normal(0.0, innovation_sd, size=n)
    if n == 0:
        return values
    values[0] = innovations[0] / math.sqrt(max(1 - rho ** 2, 1e-8))
    for index in range(1, n):
        values[index] = rho * values[index - 1] + innovations[index]
    return values


def zscore(values: pd.Series) -> pd.Series:
    sd = float(values.std(ddof=0))
    if not math.isfinite(sd) or sd == 0:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - float(values.mean())) / sd


def temporal_probabilities(
    scenario: Scenario,
    speaker_number: int,
) -> np.ndarray:
    probs = np.asarray(scenario.temporal_probs, dtype=float).copy()
    if speaker_number not in scenario.rare_future_speakers:
        return probs / probs.sum()

    future_index = TEMPORAL_LEVELS.index("future_normative")
    removed = probs[future_index] - scenario.rare_future_probability
    probs[future_index] = scenario.rare_future_probability

    present_index = TEMPORAL_LEVELS.index("present_general")
    past_index = TEMPORAL_LEVELS.index("past")
    denominator = probs[present_index] + probs[past_index]
    probs[present_index] += removed * probs[present_index] / denominator
    probs[past_index] += removed * probs[past_index] / denominator
    return probs / probs.sum()


def effect_multiplier(scenario: Scenario, speaker_number: int) -> float:
    if scenario.effect_pattern == "null":
        return 0.0
    if scenario.effect_pattern == "consistent":
        return 1.0
    if scenario.effect_pattern == "subject6_only":
        return 1.0 if speaker_number == 6 else 0.0
    raise ValueError(scenario.effect_pattern)


def simulate_dataset(
    scenario: Scenario,
    rng: np.random.Generator,
) -> pd.DataFrame:
    frame = base_frame()

    frame["segment_duration"] = np.clip(
        rng.lognormal(1.55, 0.45, size=len(frame)),
        1.0,
        20.0,
    )
    frame["valid_duration"] = (
        frame["segment_duration"]
        * rng.uniform(0.78, 1.0, size=len(frame))
    )
    frame["speech_rate"] = np.clip(
        rng.normal(145.0, 24.0, size=len(frame)),
        65.0,
        235.0,
    )
    frame["speech_rate_z"] = zscore(frame["speech_rate"])
    frame["log_duration_z"] = zscore(np.log(frame["segment_duration"]))

    temporal = np.empty(len(frame), dtype=object)
    modality = np.empty(len(frame), dtype=object)

    for _, rows in frame.groupby("recording_id", sort=False):
        indices = rows.index.to_numpy()
        speaker_number = int(rows["speaker_number"].iloc[0])

        temporal[indices] = sticky_sequence(
            rng,
            len(indices),
            TEMPORAL_LEVELS,
            temporal_probabilities(scenario, speaker_number),
            scenario.category_persistence,
        )
        modality[indices] = sticky_sequence(
            rng,
            len(indices),
            MODALITY_LEVELS,
            np.array(
                [
                    1.0 - scenario.modality_prob_assumptions,
                    scenario.modality_prob_assumptions,
                ]
            ),
            scenario.category_persistence,
        )

    frame["temporal"] = temporal
    frame["modality"] = modality

    speaker_gx = {
        number: rng.normal(0.0, 0.22) for number in range(1, 7)
    }
    speaker_gy = {
        number: rng.normal(0.0, 0.22) for number in range(1, 7)
    }
    speaker_log_blink = {
        number: rng.normal(math.log(0.28), 0.28)
        for number in range(1, 7)
    }

    recording_gx = {
        recording: rng.normal(0.0, 0.10)
        for recording in frame["recording_id"].unique()
    }
    recording_gy = {
        recording: rng.normal(0.0, 0.10)
        for recording in frame["recording_id"].unique()
    }
    recording_log_blink = {
        recording: rng.normal(0.0, 0.17)
        for recording in frame["recording_id"].unique()
    }

    temporal_gx = {
        "present_general": 0.00,
        "past": -0.075,
        "future_normative": 0.095,
        "mixed_unclear": 0.00,
    }
    temporal_gy = {
        "present_general": 0.00,
        "past": 0.065,
        "future_normative": -0.085,
        "mixed_unclear": 0.00,
    }
    temporal_blink = {
        "present_general": 0.00,
        "past": 0.16,
        "future_normative": -0.13,
        "mixed_unclear": 0.00,
    }
    modality_gx = {
        "real_events": 0.00,
        "assumptions_recommendations": 0.050,
    }
    modality_gy = {
        "real_events": 0.00,
        "assumptions_recommendations": -0.040,
    }
    modality_blink = {
        "real_events": 0.00,
        "assumptions_recommendations": 0.12,
    }

    gaze_x = np.zeros(len(frame), dtype=float)
    gaze_y = np.zeros(len(frame), dtype=float)
    log_rate = np.zeros(len(frame), dtype=float)

    for recording_id, rows in frame.groupby("recording_id", sort=False):
        indices = rows.index.to_numpy()
        speaker_number = int(rows["speaker_number"].iloc[0])
        multiplier = effect_multiplier(scenario, speaker_number)

        gx_noise = ar1_noise(
            rng, len(indices), scenario.outcome_ar1, 0.16
        )
        gy_noise = ar1_noise(
            rng, len(indices), scenario.outcome_ar1, 0.16
        )
        blink_noise = ar1_noise(
            rng,
            len(indices),
            scenario.outcome_ar1,
            scenario.blink_latent_noise_sd,
        )

        for local_index, row_index in enumerate(indices):
            temporal_value = str(frame.at[row_index, "temporal"])
            modality_value = str(frame.at[row_index, "modality"])

            gaze_x[row_index] = (
                speaker_gx[speaker_number]
                + recording_gx[recording_id]
                + scenario.gaze_effect_scale
                * multiplier
                * (
                    temporal_gx[temporal_value]
                    + modality_gx[modality_value]
                )
                + 0.025 * frame.at[row_index, "speech_rate_z"]
                + gx_noise[local_index]
            )
            gaze_y[row_index] = (
                speaker_gy[speaker_number]
                + recording_gy[recording_id]
                + scenario.gaze_effect_scale
                * multiplier
                * (
                    temporal_gy[temporal_value]
                    + modality_gy[modality_value]
                )
                - 0.020 * frame.at[row_index, "speech_rate_z"]
                + gy_noise[local_index]
            )
            log_rate[row_index] = (
                speaker_log_blink[speaker_number]
                + recording_log_blink[recording_id]
                + scenario.blink_effect_scale
                * multiplier
                * (
                    temporal_blink[temporal_value]
                    + modality_blink[modality_value]
                )
                + 0.045 * frame.at[row_index, "speech_rate_z"]
                + blink_noise[local_index]
            )

    frame["gaze_x"] = gaze_x
    frame["gaze_y"] = gaze_y

    mean_counts = np.exp(log_rate) * frame["valid_duration"].to_numpy()
    if scenario.blink_alpha == 0.0:
        frame["blink_count"] = rng.poisson(mean_counts).astype(int)
    else:
        alpha = scenario.blink_alpha
        gamma_shape = 1.0 / alpha
        gamma_scale = mean_counts * alpha
        latent_means = rng.gamma(gamma_shape, gamma_scale)
        frame["blink_count"] = rng.poisson(latent_means).astype(int)

    return frame


def one_hot_recordings(data: pd.DataFrame) -> np.ndarray:
    categories = pd.Categorical(data["recording_id"])
    dummies = pd.get_dummies(categories, drop_first=True, dtype=float)
    return dummies.to_numpy(dtype=float)


def design_matrix(data: pd.DataFrame, outcome: str) -> np.ndarray:
    columns = [
        np.ones(len(data), dtype=float),
        data["speech_rate_z"].to_numpy(dtype=float),
    ]
    if outcome in {"gaze_x", "gaze_y"}:
        columns.append(data["log_duration_z"].to_numpy(dtype=float))
    recording_dummies = one_hot_recordings(data)
    if recording_dummies.shape[1] > 0:
        columns.append(recording_dummies)
    return np.column_stack(columns)


def residualize(
    vector: np.ndarray,
    design: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    if weights is None:
        coefficients, *_ = np.linalg.lstsq(design, vector, rcond=None)
        return vector - design @ coefficients

    sqrt_w = np.sqrt(np.clip(weights, 1e-12, None))
    design_w = design * sqrt_w[:, None]
    vector_w = vector * sqrt_w
    coefficients, *_ = np.linalg.lstsq(
        design_w, vector_w, rcond=None
    )
    return vector - design @ coefficients


def prepare_test_data(
    data: pd.DataFrame,
    test: TestDefinition,
) -> pd.DataFrame:
    subset = data[
        data[test.predictor].isin([test.category, test.reference])
    ].copy()
    subset = subset.sort_values(
        ["recording_id", "sequence_index"]
    ).reset_index(drop=True)
    subset["x"] = (
        subset[test.predictor] == test.category
    ).astype(float)
    return subset


def circular_shift_x(
    data: pd.DataFrame,
    rng: np.random.Generator,
) -> np.ndarray:
    permuted = np.zeros(len(data), dtype=float)
    for _, rows in data.groupby("recording_id", sort=False):
        indices = rows.index.to_numpy()
        values = rows["x"].to_numpy(dtype=float)
        n = len(values)
        if n <= 1:
            permuted[indices] = values
            continue
        shift = int(rng.integers(1, n))
        permuted[indices] = np.roll(values, shift)
    return permuted


def estimate_gaze(
    data: pd.DataFrame,
    outcome: str,
) -> tuple[float, np.ndarray, np.ndarray]:
    design = design_matrix(data, outcome)
    y = data[outcome].to_numpy(dtype=float)
    x = data["x"].to_numpy(dtype=float)
    y_residual = residualize(y, design)
    x_residual = residualize(x, design)
    denominator = float(np.dot(x_residual, x_residual))
    if denominator <= 1e-12:
        return math.nan, y_residual, design
    beta = float(np.dot(x_residual, y_residual) / denominator)
    return beta, y_residual, design


def estimate_nb_alpha(
    y: np.ndarray,
    mu: np.ndarray,
) -> float:
    denominator = float(np.sum(mu ** 2))
    if denominator <= 0:
        return 0.1
    numerator = float(np.sum((y - mu) ** 2 - mu))
    return float(np.clip(numerator / denominator, 0.01, 5.0))


def fit_blink_null(
    data: pd.DataFrame,
    dispersion_threshold: float,
) -> dict[str, Any]:
    design = design_matrix(data, "blink_count")
    y = data["blink_count"].to_numpy(dtype=float)
    offset = np.log(
        np.clip(
            data["valid_duration"].to_numpy(dtype=float),
            1e-9,
            None,
        )
    )

    poisson_model = sm.GLM(
        y,
        design,
        family=sm.families.Poisson(),
        offset=offset,
    )
    poisson_result = poisson_model.fit(maxiter=100, disp=0)
    mu_poisson = np.asarray(poisson_result.fittedvalues, dtype=float)
    dispersion = float(
        np.sum(poisson_result.resid_pearson ** 2)
        / max(float(poisson_result.df_resid), 1.0)
    )

    if dispersion <= dispersion_threshold:
        return {
            "distribution": "poisson",
            "alpha": 0.0,
            "dispersion": dispersion,
            "mu": mu_poisson,
            "design": design,
            "y": y,
            "offset": offset,
        }

    alpha_hat = estimate_nb_alpha(y, mu_poisson)
    nb_model = sm.GLM(
        y,
        design,
        family=sm.families.NegativeBinomial(alpha=alpha_hat),
        offset=offset,
    )
    nb_result = nb_model.fit(maxiter=100, disp=0)
    return {
        "distribution": "negative_binomial",
        "alpha": alpha_hat,
        "dispersion": dispersion,
        "mu": np.asarray(nb_result.fittedvalues, dtype=float),
        "design": design,
        "y": y,
        "offset": offset,
    }


def blink_score_statistic(
    x: np.ndarray,
    null_fit: dict[str, Any],
) -> float:
    mu = null_fit["mu"]
    y = null_fit["y"]
    alpha = float(null_fit["alpha"])
    design = null_fit["design"]

    denominator_factor = 1.0 + alpha * mu
    weights = mu / denominator_factor
    score_residual = (y - mu) / denominator_factor

    x_residual = residualize(x, design, weights=weights)
    information = float(np.sum(weights * x_residual ** 2))
    if information <= 1e-12:
        return math.nan
    score = float(np.sum(x_residual * score_residual))
    return score / math.sqrt(information)


def fit_blink_coefficient(
    data: pd.DataFrame,
    distribution: str,
    alpha: float,
) -> float:
    design_null = design_matrix(data, "blink_count")
    x = data["x"].to_numpy(dtype=float)[:, None]
    design_full = np.column_stack([design_null, x])
    y = data["blink_count"].to_numpy(dtype=float)
    offset = np.log(
        np.clip(
            data["valid_duration"].to_numpy(dtype=float),
            1e-9,
            None,
        )
    )

    family = (
        sm.families.Poisson()
        if distribution == "poisson"
        else sm.families.NegativeBinomial(alpha=max(alpha, 0.01))
    )
    result = sm.GLM(
        y,
        design_full,
        family=family,
        offset=offset,
    ).fit(maxiter=100, disp=0)
    return float(result.params[-1])


def permutation_test(
    data: pd.DataFrame,
    test: TestDefinition,
    rng: np.random.Generator,
    permutations: int,
    dispersion_threshold: float,
) -> dict[str, Any]:
    x_observed = data["x"].to_numpy(dtype=float)

    if test.outcome in {"gaze_x", "gaze_y"}:
        beta, y_residual, design = estimate_gaze(data, test.outcome)
        observed_statistic = beta
        distribution = "gaussian_ols"
        dispersion = ""
        estimated_alpha = ""

        exceedances = 0
        valid_permutations = 0
        for _ in range(permutations):
            x_permuted = circular_shift_x(data, rng)
            x_residual = residualize(x_permuted, design)
            denominator = float(np.dot(x_residual, x_residual))
            if denominator <= 1e-12:
                continue
            statistic = float(
                np.dot(x_residual, y_residual) / denominator
            )
            valid_permutations += 1
            if abs(statistic) >= abs(observed_statistic):
                exceedances += 1

        p_value = (
            (exceedances + 1) / (valid_permutations + 1)
            if valid_permutations > 0
            else math.nan
        )
        return {
            "estimate": beta,
            "observed_statistic": observed_statistic,
            "permutation_p": p_value,
            "valid_permutations": valid_permutations,
            "selected_distribution": distribution,
            "poisson_dispersion": dispersion,
            "estimated_nb_alpha": estimated_alpha,
        }

    null_fit = fit_blink_null(data, dispersion_threshold)
    observed_statistic = blink_score_statistic(x_observed, null_fit)
    beta = fit_blink_coefficient(
        data,
        null_fit["distribution"],
        float(null_fit["alpha"]),
    )

    exceedances = 0
    valid_permutations = 0
    for _ in range(permutations):
        x_permuted = circular_shift_x(data, rng)
        statistic = blink_score_statistic(x_permuted, null_fit)
        if not math.isfinite(statistic):
            continue
        valid_permutations += 1
        if abs(statistic) >= abs(observed_statistic):
            exceedances += 1

    p_value = (
        (exceedances + 1) / (valid_permutations + 1)
        if valid_permutations > 0
        else math.nan
    )
    return {
        "estimate": beta,
        "observed_statistic": observed_statistic,
        "permutation_p": p_value,
        "valid_permutations": valid_permutations,
        "selected_distribution": null_fit["distribution"],
        "poisson_dispersion": null_fit["dispersion"],
        "estimated_nb_alpha": null_fit["alpha"],
    }


def coefficient_for_subset(
    data: pd.DataFrame,
    test: TestDefinition,
    distribution: str,
    nb_alpha: float,
) -> float:
    if test.outcome in {"gaze_x", "gaze_y"}:
        beta, _, _ = estimate_gaze(data, test.outcome)
        return beta
    return fit_blink_coefficient(
        data,
        distribution,
        nb_alpha,
    )


def loso_summary(
    data: pd.DataFrame,
    test: TestDefinition,
    full_estimate: float,
    distribution: str,
    nb_alpha: float,
) -> dict[str, Any]:
    estimates: list[float] = []
    omitted_speakers: list[str] = []

    for speaker_id in sorted(data["speaker_id"].unique()):
        reduced = data[data["speaker_id"] != speaker_id].copy()
        try:
            estimate = coefficient_for_subset(
                reduced,
                test,
                distribution,
                nb_alpha,
            )
        except Exception:
            estimate = math.nan
        estimates.append(float(estimate))
        omitted_speakers.append(str(speaker_id))

    finite = [value for value in estimates if math.isfinite(value)]
    if not finite or not math.isfinite(full_estimate) or full_estimate == 0:
        return {
            "loso_estimates_json": json.dumps(estimates),
            "loso_omitted_speakers_json": json.dumps(omitted_speakers),
            "loso_valid_count": len(finite),
            "loso_same_sign_count": 0,
            "loso_min_abs_ratio": "",
            "loso_max_relative_change": "",
            "robust_L1_sign_5_of_6": False,
            "robust_L2_all_signs": False,
            "robust_L3_all_signs_min_ratio_0_50": False,
            "robust_L4_sign_5_of_6_min_ratio_0_25": False,
        }

    full_sign = math.copysign(1.0, full_estimate)
    same_sign_count = sum(
        math.copysign(1.0, value) == full_sign
        for value in finite
        if value != 0
    )
    ratios = [
        abs(value) / abs(full_estimate)
        for value in finite
    ]
    relative_changes = [
        abs(value - full_estimate) / abs(full_estimate)
        for value in finite
    ]

    min_ratio = min(ratios) if ratios else math.nan
    max_change = max(relative_changes) if relative_changes else math.nan
    valid_count = len(finite)

    return {
        "loso_estimates_json": json.dumps(estimates),
        "loso_omitted_speakers_json": json.dumps(omitted_speakers),
        "loso_valid_count": valid_count,
        "loso_same_sign_count": same_sign_count,
        "loso_min_abs_ratio": min_ratio,
        "loso_max_relative_change": max_change,
        "robust_L1_sign_5_of_6": (
            valid_count == 6 and same_sign_count >= 5
        ),
        "robust_L2_all_signs": (
            valid_count == 6 and same_sign_count == 6
        ),
        "robust_L3_all_signs_min_ratio_0_50": (
            valid_count == 6
            and same_sign_count == 6
            and min_ratio >= 0.50
        ),
        "robust_L4_sign_5_of_6_min_ratio_0_25": (
            valid_count == 6
            and same_sign_count >= 5
            and min_ratio >= 0.25
        ),
    }


def support_for_test(
    data: pd.DataFrame,
    test: TestDefinition,
    rule: SupportRule,
) -> dict[str, Any]:
    subset = prepare_test_data(data, test)
    table = pd.crosstab(
        subset["speaker_id"],
        subset[test.predictor],
    )
    for category in (test.category, test.reference):
        if category not in table.columns:
            table[category] = 0

    supporting_speakers = int(
        (
            (table[test.category] >=
             rule.min_segments_each_category_per_speaker)
            &
            (table[test.reference] >=
             rule.min_segments_each_category_per_speaker)
        ).sum()
    )
    category_recordings = int(
        subset.loc[
            subset[test.predictor] == test.category,
            "recording_id",
        ].nunique()
    )
    reference_recordings = int(
        subset.loc[
            subset[test.predictor] == test.reference,
            "recording_id",
        ].nunique()
    )
    estimable = (
        supporting_speakers >= rule.min_supporting_speakers
        and category_recordings >= rule.min_recordings_each_category
        and reference_recordings >= rule.min_recordings_each_category
    )
    return {
        "supporting_speakers": supporting_speakers,
        "category_recordings": category_recordings,
        "reference_recordings": reference_recordings,
        "category_count": int(
            (subset[test.predictor] == test.category).sum()
        ),
        "reference_count": int(
            (subset[test.predictor] == test.reference).sum()
        ),
        "estimable": estimable,
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    adjusted = [math.nan] * len(p_values)
    finite_indices = [
        index for index, value in enumerate(p_values)
        if math.isfinite(value)
    ]
    if not finite_indices:
        return adjusted

    ordered = sorted(
        finite_indices,
        key=lambda index: p_values[index],
    )
    m = len(ordered)
    running_max = 0.0
    for rank, original_index in enumerate(ordered):
        candidate = (m - rank) * p_values[original_index]
        running_max = max(running_max, candidate)
        adjusted[original_index] = min(running_max, 1.0)
    return adjusted


def apply_holm(rows: list[dict[str, Any]], alpha: float) -> None:
    families: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        families.setdefault(str(row["family"]), []).append(index)

    for family_indices in families.values():
        p_values = [
            float(rows[index]["permutation_p"])
            for index in family_indices
        ]
        adjusted = holm_adjust(p_values)
        for index, adjusted_p in zip(family_indices, adjusted):
            rows[index]["holm_p"] = adjusted_p
            rows[index]["raw_significant"] = (
                float(rows[index]["permutation_p"]) < alpha
            )
            rows[index]["holm_significant"] = (
                math.isfinite(adjusted_p) and adjusted_p < alpha
            )


def scenario_rows() -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        row = asdict(scenario)
        row["temporal_probs"] = json.dumps(
            dict(zip(TEMPORAL_LEVELS, scenario.temporal_probs))
        )
        row["rare_future_speakers"] = json.dumps(
            scenario.rare_future_speakers
        )
        output.append(row)
    return output


def aggregate_inference(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frame = pd.DataFrame(rows)
    numeric_columns = (
        "estimate",
        "permutation_p",
        "holm_p",
        "poisson_dispersion",
        "estimated_nb_alpha",
        "loso_min_abs_ratio",
        "loso_max_relative_change",
    )
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    grouped = (
        frame.groupby(
            [
                "scenario",
                "test",
                "family",
                "outcome",
                "selected_distribution",
            ],
            dropna=False,
            as_index=False,
        )
        .agg(
            replicates=("replicate", "nunique"),
            mean_estimate=("estimate", "mean"),
            sd_estimate=("estimate", "std"),
            mean_permutation_p=("permutation_p", "mean"),
            raw_rejection_rate=("raw_significant", "mean"),
            holm_rejection_rate=("holm_significant", "mean"),
            mean_poisson_dispersion=("poisson_dispersion", "mean"),
            mean_estimated_nb_alpha=("estimated_nb_alpha", "mean"),
            mean_loso_min_abs_ratio=("loso_min_abs_ratio", "mean"),
            mean_loso_max_relative_change=(
                "loso_max_relative_change",
                "mean",
            ),
            robust_L1_rate=("robust_L1_sign_5_of_6", "mean"),
            robust_L2_rate=("robust_L2_all_signs", "mean"),
            robust_L3_rate=(
                "robust_L3_all_signs_min_ratio_0_50",
                "mean",
            ),
            robust_L4_rate=(
                "robust_L4_sign_5_of_6_min_ratio_0_25",
                "mean",
            ),
        )
    )
    return grouped.to_dict(orient="records")


def aggregate_families(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frame = pd.DataFrame(rows)
    grouped_rows: list[dict[str, Any]] = []

    for (scenario, replicate, family), group in frame.groupby(
        ["scenario", "replicate", "family"],
        sort=False,
    ):
        grouped_rows.append(
            {
                "scenario": scenario,
                "replicate": replicate,
                "family": family,
                "any_raw_rejection": bool(
                    group["raw_significant"].any()
                ),
                "any_holm_rejection": bool(
                    group["holm_significant"].any()
                ),
            }
        )

    summary = (
        pd.DataFrame(grouped_rows)
        .groupby(["scenario", "family"], as_index=False)
        .agg(
            replicates=("replicate", "nunique"),
            raw_familywise_rejection_rate=(
                "any_raw_rejection",
                "mean",
            ),
            holm_familywise_rejection_rate=(
                "any_holm_rejection",
                "mean",
            ),
        )
    )
    return summary.to_dict(orient="records")


def aggregate_distribution(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frame = pd.DataFrame(rows)
    blink = frame[frame["outcome"] == "blink_count"].copy()
    if blink.empty:
        return []

    totals = (
        blink.groupby("scenario", as_index=False)
        .size()
        .rename(columns={"size": "scenario_total_rows"})
    )
    grouped = (
        blink.groupby(
            ["scenario", "selected_distribution"],
            as_index=False,
        )
        .agg(
            result_rows=("test", "count"),
            replicates=("replicate", "nunique"),
            mean_poisson_dispersion=("poisson_dispersion", "mean"),
            mean_estimated_nb_alpha=("estimated_nb_alpha", "mean"),
        )
        .merge(totals, on="scenario", how="left")
    )
    grouped["selection_rate"] = (
        grouped["result_rows"] / grouped["scenario_total_rows"]
    )
    return grouped.to_dict(orient="records")


def aggregate_support(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frame = pd.DataFrame(rows)
    return (
        frame.groupby(
            ["scenario", "test", "rule"],
            as_index=False,
        )
        .agg(
            replicates=("replicate", "nunique"),
            estimable_rate=("estimable", "mean"),
            mean_supporting_speakers=("supporting_speakers", "mean"),
            mean_category_recordings=("category_recordings", "mean"),
            mean_reference_recordings=("reference_recordings", "mean"),
            mean_category_count=("category_count", "mean"),
            mean_reference_count=("reference_count", "mean"),
        )
        .to_dict(orient="records")
    )


def metadata_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    return [
        {"key": "script_version", "value": VERSION},
        {"key": "seed", "value": args.seed},
        {"key": "replicates_per_scenario", "value": args.replicates},
        {"key": "permutations_per_test", "value": args.permutations},
        {
            "key": "dispersion_threshold",
            "value": args.dispersion_threshold,
        },
        {"key": "alpha", "value": args.alpha},
        {"key": "speakers", "value": 6},
        {"key": "recordings", "value": 28},
        {"key": "segments", "value": 1441},
        {"key": "python_version", "value": sys.version},
        {"key": "platform", "value": platform.platform()},
        {"key": "numpy_version", "value": np.__version__},
        {"key": "pandas_version", "value": pd.__version__},
        {"key": "scipy_version", "value": scipy.__version__},
        {"key": "statsmodels_version", "value": statsmodels.__version__},
    ]


def main() -> int:
    args = parse_args()
    validate_args(args)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_sequence = np.random.SeedSequence(args.seed)
    child_sequences = seed_sequence.spawn(
        len(SCENARIOS) * args.replicates
    )

    inference_rows: list[dict[str, Any]] = []
    support_rows: list[dict[str, Any]] = []

    child_index = 0
    for scenario in SCENARIOS:
        print(f"Scenario: {scenario.name}")

        for replicate in range(1, args.replicates + 1):
            rng = np.random.default_rng(child_sequences[child_index])
            child_index += 1
            data = simulate_dataset(scenario, rng)

            if args.save_example_data and replicate == 1:
                data.to_csv(
                    output_dir
                    / f"example_{scenario.name}_v0_2.csv",
                    index=False,
                    encoding="utf-8-sig",
                )

            replicate_rows: list[dict[str, Any]] = []

            for test in TESTS:
                test_data = prepare_test_data(data, test)

                permutation_result = permutation_test(
                    test_data,
                    test,
                    rng,
                    args.permutations,
                    args.dispersion_threshold,
                )
                loso_result = loso_summary(
                    test_data,
                    test,
                    float(permutation_result["estimate"]),
                    str(
                        permutation_result["selected_distribution"]
                    ),
                    float(
                        permutation_result["estimated_nb_alpha"]
                        if permutation_result[
                            "estimated_nb_alpha"
                        ] != ""
                        else 0.0
                    ),
                )

                replicate_rows.append(
                    {
                        "scenario": scenario.name,
                        "replicate": replicate,
                        "test": test.name,
                        "family": test.family,
                        "predictor": test.predictor,
                        "category": test.category,
                        "reference": test.reference,
                        "outcome": test.outcome,
                        "n_segments": len(test_data),
                        **permutation_result,
                        **loso_result,
                    }
                )

                for rule in SUPPORT_RULES:
                    support_rows.append(
                        {
                            "scenario": scenario.name,
                            "replicate": replicate,
                            "test": test.name,
                            "rule": rule.name,
                            "min_segments_each_category_per_speaker": (
                                rule.min_segments_each_category_per_speaker
                            ),
                            "min_supporting_speakers": (
                                rule.min_supporting_speakers
                            ),
                            "min_recordings_each_category": (
                                rule.min_recordings_each_category
                            ),
                            **support_for_test(data, test, rule),
                        }
                    )

            apply_holm(replicate_rows, args.alpha)
            inference_rows.extend(replicate_rows)

            if (
                replicate == 1
                or replicate == args.replicates
                or replicate % 10 == 0
            ):
                print(
                    f"  replicate {replicate}/{args.replicates}"
                )

    inference_summary = aggregate_inference(inference_rows)
    family_summary = aggregate_families(inference_rows)
    distribution_summary = aggregate_distribution(inference_rows)
    support_summary = aggregate_support(support_rows)

    paths = {
        "scenario_definitions": (
            output_dir / "synthetic_scenario_definitions_v0_2.csv"
        ),
        "inference_results": (
            output_dir / "synthetic_inference_results_v0_2.csv"
        ),
        "inference_summary": (
            output_dir / "synthetic_inference_summary_v0_2.csv"
        ),
        "family_summary": (
            output_dir / "synthetic_familywise_summary_v0_2.csv"
        ),
        "distribution_summary": (
            output_dir / "synthetic_distribution_summary_v0_2.csv"
        ),
        "support_results": (
            output_dir / "synthetic_support_results_v0_2.csv"
        ),
        "support_summary": (
            output_dir / "synthetic_support_summary_v0_2.csv"
        ),
        "metadata": (
            output_dir / "synthetic_run_metadata_v0_2.csv"
        ),
    }

    write_csv(paths["scenario_definitions"], scenario_rows())
    write_csv(paths["inference_results"], inference_rows)
    write_csv(paths["inference_summary"], inference_summary)
    write_csv(paths["family_summary"], family_summary)
    write_csv(paths["distribution_summary"], distribution_summary)
    write_csv(paths["support_results"], support_rows)
    write_csv(paths["support_summary"], support_summary)
    write_csv(paths["metadata"], metadata_rows(args))

    print("")
    print(f"Script version: {VERSION}")
    print(
        f"Completed {len(SCENARIOS)} scenarios x "
        f"{args.replicates} replicates x {len(TESTS)} tests."
    )
    for path in paths.values():
        print(f"Saved: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
