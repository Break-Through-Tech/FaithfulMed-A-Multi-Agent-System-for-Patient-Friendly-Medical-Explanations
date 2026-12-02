"""Frozen human-labeled evaluation view over the local MedAESQA release."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


MEDAESQA_PATH = Path(__file__).resolve().parents[1] / "data" / "medaesqa_v1.json"
MEDAESQA_EVAL_VERSION = "medaesqa-human-accuracy-v1"
MEDAESQA_SHA256 = "a9206da0f978280f405c41d7cc2e6a995abff83b5426d1ce9adcc7a07f243a1c"
MEDAESQA_QUESTION_IDS = tuple(str(question_id) for question_id in range(116, 156))
MEDAESQA_MODEL_IDS = tuple(f"M{model_id}" for model_id in range(1, 31))


def load_frozen_medaesqa(
    path: Path = MEDAESQA_PATH,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Load the pinned release and return question-level and answer-level gold."""
    raw = path.read_bytes()
    fingerprint = hashlib.sha256(raw).hexdigest()
    if fingerprint != MEDAESQA_SHA256:
        raise ValueError(
            "The local MedAESQA file does not match the frozen evaluation release "
            f"{MEDAESQA_EVAL_VERSION} (expected SHA-256 {MEDAESQA_SHA256}, "
            f"got {fingerprint}). Do not silently change a frozen evaluation set."
        )

    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("The frozen MedAESQA file must contain a JSON list.")

    questions: list[dict[str, Any]] = []
    answers: list[dict[str, Any]] = []
    seen_question_ids: set[str] = set()
    for row in data:
        if not isinstance(row, dict):
            raise ValueError("Every MedAESQA record must be a JSON object.")
        question_id = str(row.get("question_id", ""))
        question = row.get("question")
        expert_answer = row.get("expert_curated_answer")
        nuggets = row.get("nuggets")
        machine_answers = row.get("machine_generated_answers")
        if (
            not question_id
            or not isinstance(question, str)
            or not isinstance(expert_answer, str)
            or not isinstance(nuggets, list)
            or not all(isinstance(nugget, str) and nugget.strip() for nugget in nuggets)
            or not isinstance(machine_answers, dict)
        ):
            raise ValueError(
                f"MedAESQA question {question_id or '<missing>'} has an invalid schema."
            )
        if question_id in seen_question_ids:
            raise ValueError(f"Duplicate MedAESQA question ID {question_id}.")
        seen_question_ids.add(question_id)
        if set(machine_answers) != set(MEDAESQA_MODEL_IDS):
            raise ValueError(
                f"MedAESQA question {question_id} does not contain the frozen "
                "M1-M30 answer set."
            )

        questions.append({
            "question_id": question_id,
            "question": question,
            "expert_answer": expert_answer,
            "gold_nuggets": [nugget.strip() for nugget in nuggets],
        })
        for model_id in MEDAESQA_MODEL_IDS:
            answer = machine_answers[model_id]
            if not isinstance(answer, dict):
                raise ValueError(
                    f"MedAESQA answer {question_id}/{model_id} must be an object."
                )
            text = answer.get("answer")
            label = str(answer.get("is_answer_accurate", "")).strip().casefold()
            if not isinstance(text, str) or not text.strip() or label not in {"yes", "no"}:
                raise ValueError(
                    f"MedAESQA answer {question_id}/{model_id} must include "
                    "non-empty answer text and a yes/no human accuracy label."
                )
            answers.append({
                "case_id": f"q{question_id}-{model_id}",
                "question_id": question_id,
                "model_id": model_id,
                "question": question,
                "expert_answer": expert_answer,
                "answer": text.strip(),
                "expected_accurate": label == "yes",
                "expected_issue": label == "no",
            })

    if tuple(question["question_id"] for question in questions) != MEDAESQA_QUESTION_IDS:
        raise ValueError(
            f"The frozen MedAESQA question IDs changed for {MEDAESQA_EVAL_VERSION}."
        )
    if len(questions) != 40 or len(answers) != 1200:
        raise ValueError(
            "The frozen MedAESQA evaluation set must contain 40 questions and "
            "1,200 human-labeled answers."
        )
    return questions, answers, fingerprint


def select_balanced_answers(
    answers: list[dict[str, Any]],
    limit: int | None,
) -> list[dict[str, Any]]:
    """Select a deterministic, label-balanced sample round-robin by question."""
    if limit is None:
        return list(answers)
    if limit < 1:
        raise ValueError("Evaluation case limit must be at least one.")
    if limit > len(answers):
        raise ValueError(
            f"Evaluation case limit {limit} exceeds the {len(answers)} frozen answers."
        )

    groups: dict[bool, dict[str, list[dict[str, Any]]]] = {
        False: defaultdict(list),
        True: defaultdict(list),
    }
    for answer in answers:
        groups[answer["expected_issue"]][answer["question_id"]].append(answer)
    question_ids = sorted({answer["question_id"] for answer in answers})
    for by_question in groups.values():
        for question_answers in by_question.values():
            question_answers.sort(
                key=lambda answer: int(answer["model_id"][1:])
            )

    issue_target = min(sum(map(len, groups[True].values())), (limit + 1) // 2)
    accurate_target = min(sum(map(len, groups[False].values())), limit // 2)
    remaining = limit - issue_target - accurate_target
    accurate_target += min(
        remaining,
        sum(map(len, groups[False].values())) - accurate_target,
    )
    remaining = limit - issue_target - accurate_target
    issue_target += min(
        remaining,
        sum(map(len, groups[True].values())) - issue_target,
    )

    def take_label(label: bool, count: int) -> list[dict[str, Any]]:
        selected_for_label: list[dict[str, Any]] = []
        while len(selected_for_label) < count:
            advanced = False
            for question_id in question_ids:
                question_answers = groups[label].get(question_id)
                if question_answers:
                    selected_for_label.append(question_answers.pop(0))
                    advanced = True
                    if len(selected_for_label) == count:
                        break
            if not advanced:
                raise RuntimeError(
                    "Frozen MedAESQA label counts changed during sample selection."
                )
        return selected_for_label

    accurate = take_label(False, accurate_target)
    issues = take_label(True, issue_target)
    selected = []
    for index in range(max(len(accurate), len(issues))):
        if index < len(accurate):
            selected.append(accurate[index])
        if index < len(issues):
            selected.append(issues[index])
    return selected[:limit]
