#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Synthetic preregistration decision simulation for the EyeWink Zenodo study.

Version: v0.1

Purpose
-------
Test candidate preregistration rules and model fallbacks without inspecting
real discourse-category distributions or real ocular outcomes.

The script simulates:
- 6 speakers;
- 28 baseline recordings;
- 1,441 transcript segments;
- unequal numbers of recordings and segments;
- temporal-orientation and modality categories;
- two-dimensional relative eye orientation (gaze_x, gaze_y);
- segment-level blink counts with valid-duration exposure;
- recording-specific baselines and within-recording autocorrelation.

It evaluates:
- category-support decision rules;
- fixed-effect gaze models;
- Poisson versus negative-binomial blink-model branching;
- consistency of effects across speakers;
- null, consistent-effect, rare-category, and one-speaker-driven scenarios.

No real gaze, blink, or content-category outcomes are read.

Outputs
-------
synthetic_scenario_definitions_v0_1.csv
synthetic_support_rule_results_v0_1.csv
synthetic_support_summary_v0_1.csv
synthetic_model_results_v0_1.csv
synthetic_model_summary_v0_1.csv
synthetic_run_metadata_v0_1.csv
optionally: example_<scenario>_v0_1.csv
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
from typing import Any, Iterable

try:
    import numpy as np
    import pandas as pd
    import scipy
    import statsmodels
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from patsy.contrasts import Treatment
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install with:\n"
        "python -m pip install numpy pandas scipy statsmodels patsy\n"
        f"Original error: {exc}"
    )


VERSION = "v0.1"

# Exact outcome-blind structural information already observed:
# 28 non-pilot baseline recordings and 1,441 transcript segments.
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
    category_autocorrelation: float
    outcome_ar1: float
    blink_alpha: float
    effect_pattern: str
    gaze_effect_scale: float
    blink_effect_scale: float
    rare_future_speakers: tuple[int, ...] = ()
    rare_future_probability: float = 0.02


@dataclass(frozen=True)
class SupportRule:
    name: str
    min_segments_each_category_per_speaker: int
    min_supporting_speakers: int
    min_recordings_each_category: int


SCENARIOS = (
    Scenario(
        name="balanced_null",
        description=(
            "Balanced categories, no true content effect; evaluates false "
            "positive control and model stability."
        ),
        temporal_probs=(0.38, 0.32, 0.20, 0.10),
        modality_prob_assumptions=0.45,
        category_autocorrelation=0.55,
        outcome_ar1=0.35,
        blink_alpha=0.70,
        effect_pattern="null",
        gaze_effect_scale=0.00,
        blink_effect_scale=0.00,
    ),
    Scenario(
        name="balanced_consistent_effect",
        description=(
            "Balanced categories with a modest effect in the same direction "
            "for all six speakers."
        ),
        temporal_probs=(0.38, 0.32, 0.20, 0.10),
        modality_prob_assumptions=0.45,
        category_autocorrelation=0.55,
        outcome_ar1=0.35,
        blink_alpha=0.70,
        effect_pattern="consistent",
        gaze_effect_scale=1.00,
        blink_effect_scale=1.00,
    ),
    Scenario(
        name="rare_future_effect",
        description=(
            "Future-normative segments are rare for four speakers; evaluates "
            "the category-support decision tree."
        ),
        temporal_probs=(0.44, 0.36, 0.10, 0.10),
        modality_prob_assumptions=0.30,
        category_autocorrelation=0.60,
        outcome_ar1=0.35,
        blink_alpha=0.70,
        effect_pattern="consistent",
        gaze_effect_scale=1.00,
        blink_effect_scale=1.00,
        rare_future_speakers=(1, 2, 3, 4),
        rare_future_probability=0.015,
    ),
    Scenario(
        name="one_speaker_driven",
        description=(
            "Only Subject 6 has a strong content effect; evaluates the "
            "speaker-specific robustness rule."
        ),
        temporal_probs=(0.38, 0.32, 0.20, 0.10),
        modality_prob_assumptions=0.45,
        category_autocorrelation=0.55,
        outcome_ar1=0.35,
        blink_alpha=0.70,
        effect_pattern="subject6_only",
        gaze_effect_scale=2.20,
        blink_effect_scale=2.20,
    ),
)

SUPPORT_RULES = (
    SupportRule("R1_lenient", 3, 3, 3),
    SupportRule("R2_candidate", 5, 4, 4),
    SupportRule("R3_recording_strict", 5, 4, 6),
    SupportRule("R4_count_strict", 10, 4, 6),
)

CONTRASTS = (
    ("temporal_past_vs_present", "temporal", "past", "present_general"),
    (
        "temporal_future_vs_present",
        "temporal",
        "future_normative",
        "present_general",
    ),
    (
        "modality_assumptions_vs_real",
        "modality",
        "assumptions_recommendations",
        "real_events",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Simulate preregistration decision rules without reading real "
            "content or ocular outcomes."
        )
    )
    parser.add_argument(
        "--replicates",
        type=int,
        default=30,
        help="Monte Carlo replicates per scenario. Default: 30.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260722,
        help="Master random seed.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/preregistration_simulation",
    )
    parser.add_argument(
        "--save-example-data",
        action="store_true",
        help="Save one synthetic segment-level dataset per scenario.",
    )
    parser.add_argument(
        "--dispersion-threshold",
        type=float,
        default=1.5,
        help=(
            "Poisson Pearson-dispersion threshold above which the synthetic "
            "decision tree selects a negative-binomial GLM. Default: 1.5."
        ),
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level used only for simulation summaries.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.replicates < 1:
        raise ValueError("--replicates must be at least 1.")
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


def recording_frame() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for speaker_id, recording_id, n_segments in RECORDING_SEGMENT_COUNTS:
        for sequence_index in range(n_segments):
            rows.append(
                {
                    "speaker_id": f"Subject_{speaker_id}",
                    "speaker_number": speaker_id,
                    "recording_id": recording_id,
                    "sequence_index": sequence_index,
                    "n_segments_recording": n_segments,
                }
            )
    frame = pd.DataFrame(rows)
    if len(frame) != 1441:
        raise AssertionError(f"Expected 1441 rows, got {len(frame)}.")
    return frame


def sticky_categorical_sequence(
    rng: np.random.Generator,
    n: int,
    levels: tuple[str, ...],
    probabilities: np.ndarray,
    persistence: float,
) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = probabilities / probabilities.sum()
    values = np.empty(n, dtype=object)
    values[0] = rng.choice(levels, p=probabilities)
    for index in range(1, n):
        if rng.random() < persistence:
            values[index] = values[index - 1]
        else:
            values[index] = rng.choice(levels, p=probabilities)
    return values


def speaker_effect_multiplier(
    scenario: Scenario,
    speaker_number: int,
) -> float:
    if scenario.effect_pattern == "null":
        return 0.0
    if scenario.effect_pattern == "consistent":
        return 1.0
    if scenario.effect_pattern == "subject6_only":
        return 1.0 if speaker_number == 6 else 0.0
    raise ValueError(f"Unknown effect pattern: {scenario.effect_pattern}")


def temporal_probabilities_for_speaker(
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
    total_target = probs[present_index] + probs[past_index]
    if total_target <= 0:
        raise ValueError("Invalid temporal probabilities.")
    probs[present_index] += removed * (
        probs[present_index] / total_target
    )
    probs[past_index] += removed * (
        probs[past_index] / total_target
    )
    return probs / probs.sum()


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
    values[0] = innovations[0] / math.sqrt(max(1 - rho ** 2, 1e-6))
    for index in range(1, n):
        values[index] = rho * values[index - 1] + innovations[index]
    return values


def standardize(series: pd.Series) -> pd.Series:
    sd = float(series.std(ddof=0))
    if not math.isfinite(sd) or sd == 0:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - float(series.mean())) / sd


def simulate_dataset(
    scenario: Scenario,
    rng: np.random.Generator,
) -> pd.DataFrame:
    frame = recording_frame()

    # Structural segment covariates.
    frame["segment_duration"] = np.clip(
        rng.lognormal(mean=1.55, sigma=0.45, size=len(frame)),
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

    temporal = np.empty(len(frame), dtype=object)
    modality = np.empty(len(frame), dtype=object)

    for (_, recording_rows) in frame.groupby(
        "recording_id",
        sort=False,
    ):
        indices = recording_rows.index.to_numpy()
        speaker_number = int(recording_rows["speaker_number"].iloc[0])

        temporal_probs = temporal_probabilities_for_speaker(
            scenario,
            speaker_number,
        )
        temporal[indices] = sticky_categorical_sequence(
            rng,
            len(indices),
            TEMPORAL_LEVELS,
            temporal_probs,
            scenario.category_autocorrelation,
        )

        modality_probs = np.array(
            [
                1.0 - scenario.modality_prob_assumptions,
                scenario.modality_prob_assumptions,
            ]
        )
        modality[indices] = sticky_categorical_sequence(
            rng,
            len(indices),
            MODALITY_LEVELS,
            modality_probs,
            scenario.category_autocorrelation,
        )

    frame["temporal"] = pd.Categorical(
        temporal,
        categories=TEMPORAL_LEVELS,
    )
    frame["modality"] = pd.Categorical(
        modality,
        categories=MODALITY_LEVELS,
    )
    frame["speech_rate_z"] = standardize(frame["speech_rate"])
    frame["log_duration_z"] = standardize(
        np.log(frame["segment_duration"])
    )

    speaker_gaze_x = {
        speaker: rng.normal(0.0, 0.22)
        for speaker in range(1, 7)
    }
    speaker_gaze_y = {
        speaker: rng.normal(0.0, 0.22)
        for speaker in range(1, 7)
    }
    speaker_log_blink = {
        speaker: rng.normal(math.log(0.28), 0.28)
        for speaker in range(1, 7)
    }

    recording_gaze_x = {
        recording: rng.normal(0.0, 0.10)
        for recording in frame["recording_id"].unique()
    }
    recording_gaze_y = {
        recording: rng.normal(0.0, 0.10)
        for recording in frame["recording_id"].unique()
    }
    recording_log_blink = {
        recording: rng.normal(0.0, 0.17)
        for recording in frame["recording_id"].unique()
    }

    gaze_x = np.empty(len(frame), dtype=float)
    gaze_y = np.empty(len(frame), dtype=float)
    log_rate = np.empty(len(frame), dtype=float)

    temporal_gaze_x = {
        "present_general": 0.00,
        "past": -0.075,
        "future_normative": 0.095,
        "mixed_unclear": 0.00,
    }
    temporal_gaze_y = {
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
    modality_gaze_x = {
        "real_events": 0.00,
        "assumptions_recommendations": 0.050,
    }
    modality_gaze_y = {
        "real_events": 0.00,
        "assumptions_recommendations": -0.040,
    }
    modality_blink = {
        "real_events": 0.00,
        "assumptions_recommendations": 0.12,
    }

    for recording_id, recording_rows in frame.groupby(
        "recording_id",
        sort=False,
    ):
        indices = recording_rows.index.to_numpy()
        speaker_number = int(recording_rows["speaker_number"].iloc[0])
        multiplier = speaker_effect_multiplier(
            scenario,
            speaker_number,
        )

        gx_noise = ar1_noise(
            rng,
            len(indices),
            scenario.outcome_ar1,
            innovation_sd=0.16,
        )
        gy_noise = ar1_noise(
            rng,
            len(indices),
            scenario.outcome_ar1,
            innovation_sd=0.16,
        )
        blink_latent_noise = ar1_noise(
            rng,
            len(indices),
            scenario.outcome_ar1,
            innovation_sd=0.10,
        )

        for local_index, row_index in enumerate(indices):
            temporal_value = str(frame.at[row_index, "temporal"])
            modality_value = str(frame.at[row_index, "modality"])

            gx_effect = scenario.gaze_effect_scale * multiplier * (
                temporal_gaze_x[temporal_value]
                + modality_gaze_x[modality_value]
            )
            gy_effect = scenario.gaze_effect_scale * multiplier * (
                temporal_gaze_y[temporal_value]
                + modality_gaze_y[modality_value]
            )
            blink_effect = scenario.blink_effect_scale * multiplier * (
                temporal_blink[temporal_value]
                + modality_blink[modality_value]
            )

            gaze_x[row_index] = (
                speaker_gaze_x[speaker_number]
                + recording_gaze_x[recording_id]
                + gx_effect
                + 0.025 * frame.at[row_index, "speech_rate_z"]
                + gx_noise[local_index]
            )
            gaze_y[row_index] = (
                speaker_gaze_y[speaker_number]
                + recording_gaze_y[recording_id]
                + gy_effect
                - 0.020 * frame.at[row_index, "speech_rate_z"]
                + gy_noise[local_index]
            )
            log_rate[row_index] = (
                speaker_log_blink[speaker_number]
                + recording_log_blink[recording_id]
                + blink_effect
                + 0.045 * frame.at[row_index, "speech_rate_z"]
                + blink_latent_noise[local_index]
            )

    frame["gaze_x"] = gaze_x
    frame["gaze_y"] = gaze_y

    mean_counts = np.exp(log_rate) * frame["valid_duration"].to_numpy()
    alpha = scenario.blink_alpha
    gamma_shape = 1.0 / alpha
    gamma_scale = mean_counts * alpha
    poisson_means = rng.gamma(
        shape=gamma_shape,
        scale=gamma_scale,
    )
    frame["blink_count"] = rng.poisson(poisson_means).astype(int)

    return frame


def contrast_support(
    data: pd.DataFrame,
    variable: str,
    category_a: str,
    category_b: str,
    rule: SupportRule,
) -> dict[str, Any]:
    subset = data[data[variable].isin([category_a, category_b])].copy()

    speaker_table = pd.crosstab(
        subset["speaker_id"],
        subset[variable],
    )
    for category in (category_a, category_b):
        if category not in speaker_table.columns:
            speaker_table[category] = 0

    supporting_speakers = int(
        (
            (speaker_table[category_a] >=
             rule.min_segments_each_category_per_speaker)
            &
            (speaker_table[category_b] >=
             rule.min_segments_each_category_per_speaker)
        ).sum()
    )

    recordings_a = int(
        subset.loc[
            subset[variable] == category_a,
            "recording_id",
        ].nunique()
    )
    recordings_b = int(
        subset.loc[
            subset[variable] == category_b,
            "recording_id",
        ].nunique()
    )

    count_a = int((subset[variable] == category_a).sum())
    count_b = int((subset[variable] == category_b).sum())

    estimable = (
        count_a > 0
        and count_b > 0
        and supporting_speakers >= rule.min_supporting_speakers
        and recordings_a >= rule.min_recordings_each_category
        and recordings_b >= rule.min_recordings_each_category
    )

    return {
        "count_category_a": count_a,
        "count_category_b": count_b,
        "supporting_speakers": supporting_speakers,
        "recordings_category_a": recordings_a,
        "recordings_category_b": recordings_b,
        "estimable": estimable,
    }


def formula_for(variable: str, outcome: str) -> str:
    if variable == "temporal":
        content_term = (
            'C(temporal, Treatment(reference="present_general"))'
        )
    elif variable == "modality":
        content_term = (
            'C(modality, Treatment(reference="real_events"))'
        )
    else:
        raise ValueError(variable)

    if outcome in {"gaze_x", "gaze_y"}:
        return (
            f"{outcome} ~ {content_term} + speech_rate_z "
            "+ log_duration_z + C(recording_id)"
        )
    if outcome == "blink_count":
        return (
            f"blink_count ~ {content_term} + speech_rate_z "
            "+ C(recording_id)"
        )
    raise ValueError(outcome)


def content_parameter_rows(
    result: Any,
    variable: str,
) -> list[dict[str, Any]]:
    prefix = f"C({variable}, Treatment"
    rows: list[dict[str, Any]] = []
    for term in result.params.index:
        if not term.startswith(prefix):
            continue
        rows.append(
            {
                "term": term,
                "estimate": float(result.params[term]),
                "standard_error": float(result.bse[term]),
                "p_value": float(result.pvalues[term]),
            }
        )
    return rows


def fit_gaze_model(
    data: pd.DataFrame,
    variable: str,
    outcome: str,
) -> tuple[list[dict[str, Any]], str]:
    formula = formula_for(variable, outcome)
    try:
        model = smf.ols(formula, data=data)
        result = model.fit(
            cov_type="cluster",
            cov_kwds={"groups": data["recording_id"]},
        )
        return content_parameter_rows(result, variable), "success"
    except Exception as exc:
        return [], f"failed:{type(exc).__name__}:{exc}"


def poisson_dispersion(result: Any) -> float:
    denominator = max(float(result.df_resid), 1.0)
    return float(np.sum(result.resid_pearson ** 2) / denominator)


def estimate_nb_alpha(y: np.ndarray, mu: np.ndarray) -> float:
    numerator = np.sum((y - mu) ** 2 - mu)
    denominator = np.sum(mu ** 2)
    if denominator <= 0:
        return 0.1
    alpha = float(numerator / denominator)
    return float(np.clip(alpha, 0.01, 5.0))


def fit_blink_model(
    data: pd.DataFrame,
    variable: str,
    dispersion_threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    formula = formula_for(variable, "blink_count")
    offset = np.log(np.clip(data["valid_duration"].to_numpy(), 1e-6, None))

    diagnostics: dict[str, Any] = {
        "poisson_dispersion": "",
        "selected_distribution": "",
        "estimated_nb_alpha": "",
        "status": "",
    }

    try:
        poisson_model = smf.glm(
            formula,
            data=data,
            family=sm.families.Poisson(),
            offset=offset,
        )
        poisson_result = poisson_model.fit()
        dispersion = poisson_dispersion(poisson_result)
        diagnostics["poisson_dispersion"] = dispersion

        if dispersion <= dispersion_threshold:
            final_result = poisson_model.fit(
                cov_type="cluster",
                cov_kwds={"groups": data["recording_id"]},
            )
            diagnostics["selected_distribution"] = "poisson"
            diagnostics["status"] = "success"
        else:
            alpha_hat = estimate_nb_alpha(
                data["blink_count"].to_numpy(dtype=float),
                poisson_result.fittedvalues.to_numpy(dtype=float),
            )
            nb_model = smf.glm(
                formula,
                data=data,
                family=sm.families.NegativeBinomial(alpha=alpha_hat),
                offset=offset,
            )
            final_result = nb_model.fit(
                cov_type="cluster",
                cov_kwds={"groups": data["recording_id"]},
            )
            diagnostics["selected_distribution"] = "negative_binomial"
            diagnostics["estimated_nb_alpha"] = alpha_hat
            diagnostics["status"] = "success"

        return content_parameter_rows(final_result, variable), diagnostics

    except Exception as exc:
        diagnostics["status"] = (
            f"failed:{type(exc).__name__}:{exc}"
        )
        return [], diagnostics


def speaker_specific_direction_summary(
    data: pd.DataFrame,
    variable: str,
    category: str,
    reference: str,
    outcome: str,
) -> dict[str, Any]:
    estimates: list[float] = []
    fitted_speakers = 0

    for speaker_id, speaker_data in data.groupby("speaker_id"):
        relevant = speaker_data[
            speaker_data[variable].isin([category, reference])
        ].copy()

        if relevant[variable].nunique() < 2:
            continue
        if len(relevant) < 10:
            continue

        try:
            if outcome in {"gaze_x", "gaze_y"}:
                formula = (
                    f'{outcome} ~ C({variable}, '
                    f'Treatment(reference="{reference}")) '
                    "+ speech_rate_z + log_duration_z "
                    "+ C(recording_id)"
                )
                result = smf.ols(formula, data=relevant).fit()
            else:
                formula = (
                    f'blink_count ~ C({variable}, '
                    f'Treatment(reference="{reference}")) '
                    "+ speech_rate_z + C(recording_id)"
                )
                offset = np.log(
                    np.clip(
                        relevant["valid_duration"].to_numpy(),
                        1e-6,
                        None,
                    )
                )
                result = smf.glm(
                    formula,
                    data=relevant,
                    family=sm.families.NegativeBinomial(alpha=0.7),
                    offset=offset,
                ).fit()

            target = [
                term for term in result.params.index
                if term.startswith(f"C({variable}, Treatment")
                and f"[T.{category}]" in term
            ]
            if len(target) != 1:
                continue

            estimate = float(result.params[target[0]])
            if math.isfinite(estimate):
                estimates.append(estimate)
                fitted_speakers += 1
        except Exception:
            continue

    positive = sum(value > 0 for value in estimates)
    negative = sum(value < 0 for value in estimates)
    same_direction_majority = max(positive, negative)

    return {
        "speaker_models_fitted": fitted_speakers,
        "speaker_positive_estimates": positive,
        "speaker_negative_estimates": negative,
        "speaker_same_direction_max": same_direction_majority,
        "speaker_estimates_json": json.dumps(estimates),
    }


def model_rows_for_dataset(
    data: pd.DataFrame,
    scenario: Scenario,
    replicate: int,
    dispersion_threshold: float,
    alpha_level: float,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []

    for variable in ("temporal", "modality"):
        for outcome in ("gaze_x", "gaze_y"):
            parameter_rows, status = fit_gaze_model(
                data,
                variable,
                outcome,
            )
            if not parameter_rows:
                output.append(
                    {
                        "scenario": scenario.name,
                        "replicate": replicate,
                        "variable": variable,
                        "outcome": outcome,
                        "model_distribution": "gaussian_ols",
                        "term": "",
                        "estimate": "",
                        "standard_error": "",
                        "p_value": "",
                        "significant": "",
                        "model_status": status,
                        "poisson_dispersion": "",
                        "estimated_nb_alpha": "",
                    }
                )
            else:
                for row in parameter_rows:
                    output.append(
                        {
                            "scenario": scenario.name,
                            "replicate": replicate,
                            "variable": variable,
                            "outcome": outcome,
                            "model_distribution": "gaussian_ols",
                            **row,
                            "significant": row["p_value"] < alpha_level,
                            "model_status": status,
                            "poisson_dispersion": "",
                            "estimated_nb_alpha": "",
                        }
                    )

        parameter_rows, diagnostics = fit_blink_model(
            data,
            variable,
            dispersion_threshold,
        )
        if not parameter_rows:
            output.append(
                {
                    "scenario": scenario.name,
                    "replicate": replicate,
                    "variable": variable,
                    "outcome": "blink_count",
                    "model_distribution": diagnostics[
                        "selected_distribution"
                    ],
                    "term": "",
                    "estimate": "",
                    "standard_error": "",
                    "p_value": "",
                    "significant": "",
                    "model_status": diagnostics["status"],
                    "poisson_dispersion": diagnostics[
                        "poisson_dispersion"
                    ],
                    "estimated_nb_alpha": diagnostics[
                        "estimated_nb_alpha"
                    ],
                }
            )
        else:
            for row in parameter_rows:
                output.append(
                    {
                        "scenario": scenario.name,
                        "replicate": replicate,
                        "variable": variable,
                        "outcome": "blink_count",
                        "model_distribution": diagnostics[
                            "selected_distribution"
                        ],
                        **row,
                        "significant": row["p_value"] < alpha_level,
                        "model_status": diagnostics["status"],
                        "poisson_dispersion": diagnostics[
                            "poisson_dispersion"
                        ],
                        "estimated_nb_alpha": diagnostics[
                            "estimated_nb_alpha"
                        ],
                    }
                )

    # Predefined speaker-specific robustness summaries.
    robustness_targets = (
        (
            "temporal",
            "past",
            "present_general",
            "gaze_x",
        ),
        (
            "temporal",
            "future_normative",
            "present_general",
            "gaze_y",
        ),
        (
            "modality",
            "assumptions_recommendations",
            "real_events",
            "blink_count",
        ),
    )
    for variable, category, reference, outcome in robustness_targets:
        summary = speaker_specific_direction_summary(
            data,
            variable,
            category,
            reference,
            outcome,
        )
        output.append(
            {
                "scenario": scenario.name,
                "replicate": replicate,
                "variable": variable,
                "outcome": f"{outcome}_speaker_robustness",
                "model_distribution": "speaker_specific_descriptive",
                "term": f"{category}_vs_{reference}",
                "estimate": "",
                "standard_error": "",
                "p_value": "",
                "significant": "",
                "model_status": "success",
                "poisson_dispersion": "",
                "estimated_nb_alpha": "",
                **summary,
            }
        )

    return output


def support_rows_for_dataset(
    data: pd.DataFrame,
    scenario: Scenario,
    replicate: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for contrast_name, variable, category_a, category_b in CONTRASTS:
        for rule in SUPPORT_RULES:
            support = contrast_support(
                data,
                variable,
                category_a,
                category_b,
                rule,
            )
            rows.append(
                {
                    "scenario": scenario.name,
                    "replicate": replicate,
                    "contrast": contrast_name,
                    "variable": variable,
                    "category_a": category_a,
                    "category_b": category_b,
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
                    **support,
                }
            )

    return rows


def aggregate_support(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return []

    grouped = (
        frame.groupby(
            ["scenario", "contrast", "rule"],
            dropna=False,
            as_index=False,
        )
        .agg(
            replicates=("replicate", "nunique"),
            estimable_rate=("estimable", "mean"),
            mean_supporting_speakers=("supporting_speakers", "mean"),
            mean_recordings_category_a=("recordings_category_a", "mean"),
            mean_recordings_category_b=("recordings_category_b", "mean"),
            mean_count_category_a=("count_category_a", "mean"),
            mean_count_category_b=("count_category_b", "mean"),
        )
    )
    return grouped.to_dict(orient="records")


def aggregate_models(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return []

    inferential = frame[
        frame["term"].astype(str).ne("")
        & ~frame["outcome"].astype(str).str.endswith(
            "_speaker_robustness"
        )
    ].copy()
    if inferential.empty:
        return []

    inferential["estimate_numeric"] = pd.to_numeric(
        inferential["estimate"],
        errors="coerce",
    )
    inferential["p_numeric"] = pd.to_numeric(
        inferential["p_value"],
        errors="coerce",
    )
    inferential["significant_numeric"] = (
        inferential["p_numeric"] < 0.05
    )
    inferential["successful"] = (
        inferential["model_status"] == "success"
    )

    grouped = (
        inferential.groupby(
            [
                "scenario",
                "variable",
                "outcome",
                "term",
                "model_distribution",
            ],
            dropna=False,
            as_index=False,
        )
        .agg(
            result_rows=("replicate", "count"),
            successful_rate=("successful", "mean"),
            mean_estimate=("estimate_numeric", "mean"),
            sd_estimate=("estimate_numeric", "std"),
            significance_rate=("significant_numeric", "mean"),
            median_p_value=("p_numeric", "median"),
        )
    )
    return grouped.to_dict(orient="records")


def scenario_definition_rows() -> list[dict[str, Any]]:
    rows = []
    for scenario in SCENARIOS:
        row = asdict(scenario)
        row["temporal_probs"] = json.dumps(
            dict(zip(TEMPORAL_LEVELS, scenario.temporal_probs))
        )
        row["rare_future_speakers"] = json.dumps(
            scenario.rare_future_speakers
        )
        rows.append(row)
    return rows


def metadata_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    return [
        {"key": "script_version", "value": VERSION},
        {"key": "master_seed", "value": args.seed},
        {"key": "replicates_per_scenario", "value": args.replicates},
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

    master_sequence = np.random.SeedSequence(args.seed)
    child_sequences = master_sequence.spawn(
        len(SCENARIOS) * args.replicates
    )

    support_rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []

    child_index = 0
    for scenario in SCENARIOS:
        print(f"Scenario: {scenario.name}")
        for replicate in range(1, args.replicates + 1):
            rng = np.random.default_rng(child_sequences[child_index])
            child_index += 1

            data = simulate_dataset(scenario, rng)

            if args.save_example_data and replicate == 1:
                example_path = (
                    output_dir
                    / f"example_{scenario.name}_{VERSION.replace('.', '_')}.csv"
                )
                data.to_csv(
                    example_path,
                    index=False,
                    encoding="utf-8-sig",
                )

            support_rows.extend(
                support_rows_for_dataset(
                    data,
                    scenario,
                    replicate,
                )
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model_rows.extend(
                    model_rows_for_dataset(
                        data,
                        scenario,
                        replicate,
                        args.dispersion_threshold,
                        args.alpha,
                    )
                )

            if (
                replicate == 1
                or replicate == args.replicates
                or replicate % 10 == 0
            ):
                print(
                    f"  replicate {replicate}/{args.replicates}"
                )

    support_summary = aggregate_support(support_rows)
    model_summary = aggregate_models(model_rows)

    scenario_path = (
        output_dir / "synthetic_scenario_definitions_v0_1.csv"
    )
    support_results_path = (
        output_dir / "synthetic_support_rule_results_v0_1.csv"
    )
    support_summary_path = (
        output_dir / "synthetic_support_summary_v0_1.csv"
    )
    model_results_path = (
        output_dir / "synthetic_model_results_v0_1.csv"
    )
    model_summary_path = (
        output_dir / "synthetic_model_summary_v0_1.csv"
    )
    metadata_path = (
        output_dir / "synthetic_run_metadata_v0_1.csv"
    )

    write_csv(scenario_path, scenario_definition_rows())
    write_csv(support_results_path, support_rows)
    write_csv(support_summary_path, support_summary)
    write_csv(model_results_path, model_rows)
    write_csv(model_summary_path, model_summary)
    write_csv(metadata_path, metadata_rows(args))

    print("")
    print(f"Script version: {VERSION}")
    print(
        f"Completed {len(SCENARIOS)} scenarios x "
        f"{args.replicates} replicates."
    )
    print(f"Saved: {scenario_path}")
    print(f"Saved: {support_results_path}")
    print(f"Saved: {support_summary_path}")
    print(f"Saved: {model_results_path}")
    print(f"Saved: {model_summary_path}")
    print(f"Saved: {metadata_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
