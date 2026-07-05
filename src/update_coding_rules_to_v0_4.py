#!/usr/bin/env python
# -*- coding: utf-8 -*-

r"""
update_coding_rules_to_v0_4.py

Create config/coding_rules_v0_4.yaml from config/coding_rules_v0_3.yaml.

This script appends genre-general rules for academic/explanatory and
conflict-communication lecture discourse. It does not delete or modify
existing rules, except metadata version/unit notes.

Example
-------
python src\update_coding_rules_to_v0_4.py `
  --input config\coding_rules_v0_3.yaml `
  --output config\coding_rules_v0_4.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as exc:
    raise SystemExit(
        "PyYAML is required. It is likely already installed for the classifier. "
        "If not, run: pip install pyyaml"
    ) from exc


SCRIPT_VERSION = "v0.1"


def rule(rule_id: str, name: str, description: str, patterns: list[str], score: int, notes: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "rule_id": rule_id,
        "name": name,
        "description": description,
        "patterns": patterns,
        "score": score,
    }
    if notes:
        out["notes"] = notes
    return out


TEMP_PRESENT_RULES = [
    rule(
        "TEMP_PRESENT_009",
        "research_based_general_claim",
        "Research-based or evidence-framed claims used to state a general principle rather than a concrete autobiographical event.",
        [
            r"\bwhat we found from (?:the )?research is\b",
            r"\bwhat (?:you|we) find is\b",
            r"\bwhat (?:the )?research (?:shows|suggests|tells us) is\b",
            r"\bwhat that tells (?:us|you) is\b",
        ],
        4,
        "Added in v0.4 after pilot_004 external validation. Intended to override false past/real-event readings of research-framing clauses.",
    ),
    rule(
        "TEMP_PRESENT_010",
        "explanatory_power_or_function_claim",
        "Statements explaining what a concept, process, or technique does in general.",
        [
            r"\bthe power of\b.*\bis that\b",
            r"\bthe point of\b.*\bis\b",
            r"\bthe goal of\b.*\bis\b",
            r"\bwhat .* does is\b",
            r"\bit builds trust\b",
            r"\bit (?:also )?reveals\b",
            r"\bthis makes all the difference\b",
            r"\bthis is everything\b",
        ],
        3,
    ),
    rule(
        "TEMP_PRESENT_011",
        "general_human_or_social_state",
        "General claims about how people feel, need, want, trust, listen, or respond.",
        [
            r"\bpeople feel\b",
            r"\bpeople need\b",
            r"\bpeople want\b",
            r"\bpeople (?:will )?(?:listen|respond|trust|open up)\b",
            r"\bthey feel (?:heard|respected|like)\b",
            r"\bwe all (?:have|as humans|can)\b",
            r"\bhumans can\b",
            r"\bthere'?s usually\b",
            r"\bthere is usually\b",
            r"\bunderneath that,? there'?s usually\b",
        ],
        3,
    ),
    rule(
        "TEMP_PRESENT_012",
        "current_conceptual_definition_or_understory",
        "Present-tense conceptual definitions common in conflict-communication lectures.",
        [
            r"\bwhat .* really about\b",
            r"\bwhat .* underneath\b",
            r"\bthe understory of\b",
            r"\bone of (?:a few|the common) things going on\b",
            r"\bmost of the common understories are\b",
            r"\babout power and control\b",
            r"\brespect and recognition\b",
            r"\bcare and concern\b",
            r"\bstress and overwhelm\b",
        ],
        3,
    ),
]

TEMP_FUTURE_RULES = [
    rule(
        "TEMP_FUTURE_009",
        "conditional_ability_or_next_step",
        "Conditional or next-step constructions describing what a listener can/should do.",
        [
            r"\bif you can\b",
            r"\bif we can\b",
            r"\bif .* can identify\b",
            r"\bthen you can\b",
            r"\bthen we can\b",
            r"\byou can figure out\b",
            r"\bwe can try to figure out\b",
            r"\bwe could have a shot at\b",
            r"\byou have to prove\b",
            r"\bbefore you do .* you have to\b",
        ],
        3,
    ),
    rule(
        "TEMP_FUTURE_010",
        "practice_transfer_future_capacity",
        "Practice-transfer constructions describing increased future ability under stress or later conditions.",
        [
            r"\bthe more I practice\b.*\bthe more easily I\b",
            r"\bthe more (?:you|we) practice\b.*\bthe more easily (?:you|we)\b",
            r"\bcan do it under stress\b",
            r"\bin low stakes settings\b.*\bunder stress\b",
        ],
        3,
    ),
]

MOD_ASSUMP_RULES = [
    rule(
        "MOD_ASSUMP_013",
        "active_listening_recommendation",
        "Recommendations or normative practices for listening, looping, or conflict communication.",
        [
            r"\bbe genuinely curious\b",
            r"\bdon'?t just say it\b",
            r"\breally want to know the answer\b",
            r"\bcheck if you got it right\b",
            r"\bis that right\b",
            r"\bam I missing anything\b",
            r"\bpeople feel heard\b",
            r"\bthey feel heard\b",
            r"\btrying to understand\b",
            r"\bprove to .* that .* understand\b",
            r"\byou have to prove\b",
        ],
        4,
    ),
    rule(
        "MOD_ASSUMP_014",
        "conflict_understory_explanation",
        "Interpretive explanation of underlying conflict needs or dynamics.",
        [
            r"\bunderstory\b",
            r"\bwhat .* really fighting about\b",
            r"\bwhat .* really about\b",
            r"\bpower and control\b",
            r"\brespect and recognition\b",
            r"\bcare and concern\b",
            r"\bstress and overwhelm\b",
            r"\bwhat we both need\b",
            r"\bwhat .* need\b",
        ],
        4,
    ),
    rule(
        "MOD_ASSUMP_015",
        "research_based_explanatory_generalization",
        "Research-framed or concept-framed explanatory generalizations, not concrete event reports.",
        [
            r"\bwhat we found from (?:the )?research is\b",
            r"\bwhat (?:you|we) find is\b",
            r"\bthe power of\b.*\bis that\b",
            r"\bit builds trust\b",
            r"\bit (?:also )?reveals\b",
            r"\bthis makes all the difference\b",
        ],
        4,
        "Added to reduce false mixed/real-event classifications for research-based general claims.",
    ),
    rule(
        "MOD_ASSUMP_016",
        "conditional_problem_solving_recommendation",
        "Conditional or possibility-based problem-solving statements.",
        [
            r"\byou can figure out\b",
            r"\bwe can try to figure out\b",
            r"\bif you can identify\b",
            r"\bif we can (?:at least )?figure\b",
            r"\bwe could have a shot at\b",
            r"\byou can give\b",
            r"\bI can give people\b",
            r"\bmake that happen\b",
        ],
        4,
    ),
    rule(
        "MOD_ASSUMP_017",
        "belonging_respect_dignity_generalization",
        "General claims about respect, dignity, mattering, belonging, and feeling cared for.",
        [
            r"\bthey felt respected\b",
            r"\bthey felt like .* cared\b",
            r"\bthey felt like .* dignity\b",
            r"\bfeel like we matter\b",
            r"\bfeel like we belong\b",
            r"\bpeople feel (?:heard|respected|like they matter|like they belong)\b",
            r"\bwe all as humans can put up with\b",
        ],
        4,
    ),
]

MOD_REAL_RULES = [
    rule(
        "MOD_REAL_009",
        "concrete_conflict_communication_example",
        "Concrete illustrative example involving a specific person/group, email, meeting, or attempted communication action.",
        [
            r"\bI recently\b",
            r"\bwe got an email\b",
            r"\ba mayor of a small town\b",
            r"\bcity council meetings were\b",
            r"\bshe was saying\b",
            r"\bshe tried\b",
            r"\bshe tried looping\b",
            r"\bwhat she found was\b",
            r"\bthey felt respected\b",
            r"\bthey felt like she cared\b",
        ],
        3,
        "Concrete examples remain real_events, but research-framing clauses are handled under assumptions/explanations.",
    ),
]


def append_unique(existing: list[dict[str, Any]], new_rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    existing_ids = {r.get("rule_id") for r in existing if isinstance(r, dict)}
    for new_rule in new_rules:
        if new_rule["rule_id"] not in existing_ids:
            existing.append(new_rule)
            existing_ids.add(new_rule["rule_id"])
    return existing


def ensure_path(data: dict[str, Any], path: list[str]) -> Any:
    cur: Any = data
    for key in path:
        if key not in cur or cur[key] is None:
            cur[key] = {}
        cur = cur[key]
    return cur


def main() -> None:
    parser = argparse.ArgumentParser(description="Append v0.4 rules to a v0.3 coding rules YAML file.")
    parser.add_argument("--input", required=True, help="Input YAML, usually config/coding_rules_v0_3.yaml")
    parser.add_argument("--output", required=True, help="Output YAML, usually config/coding_rules_v0_4.yaml")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError("Input YAML root must be a mapping/dictionary.")

    metadata = data.setdefault("metadata", {})
    metadata["version"] = "0.4.0"
    metadata["unit_of_analysis"] = "sentence_like_transcript_segment"
    metadata["v0_4_update_note"] = (
        "Expanded rules for academic/explanatory and conflict-communication lecture discourse "
        "after external pilot validation revealed systematic under-coverage."
    )

    temporal_rules = ensure_path(data, ["temporal_orientation", "rules"])
    modality_rules = ensure_path(data, ["modality", "rules"])

    temporal_rules.setdefault("present_general", [])
    temporal_rules.setdefault("future_normative", [])
    modality_rules.setdefault("assumptions_recommendations", [])
    modality_rules.setdefault("real_events", [])

    temporal_rules["present_general"] = append_unique(temporal_rules["present_general"], TEMP_PRESENT_RULES)
    temporal_rules["future_normative"] = append_unique(temporal_rules["future_normative"], TEMP_FUTURE_RULES)
    modality_rules["assumptions_recommendations"] = append_unique(
        modality_rules["assumptions_recommendations"], MOD_ASSUMP_RULES
    )
    modality_rules["real_events"] = append_unique(modality_rules["real_events"], MOD_REAL_RULES)

    with output_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True, width=120)

    print(f"Script version: {SCRIPT_VERSION}")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print("Added if missing:")
    print(f"  temporal.present_general: {len(TEMP_PRESENT_RULES)} rules")
    print(f"  temporal.future_normative: {len(TEMP_FUTURE_RULES)} rules")
    print(f"  modality.assumptions_recommendations: {len(MOD_ASSUMP_RULES)} rules")
    print(f"  modality.real_events: {len(MOD_REAL_RULES)} rules")
    print("Done.")


if __name__ == "__main__":
    main()
