"""Scoring helpers for synthetic FaithfulMed technical benchmarks."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from math import fsum
from typing import Any

from agents.readability.metrics import measure_readability


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


def score_extraction(
    gold_atoms: Sequence[Mapping[str, Any]],
    predicted_atoms: Sequence[Mapping[str, Any]],
    source_text: str,
) -> dict[str, Any]:
    """Score strict atom text matching, category accuracy, quotes, and duplicates."""
    gold_by_text = {_normalize(atom["text"]): atom for atom in gold_atoms}
    remaining_gold = Counter(gold_by_text.keys())
    predicted_texts = [_normalize(atom["text"]) for atom in predicted_atoms]
    matches = []
    for atom, text in zip(predicted_atoms, predicted_texts):
        if remaining_gold[text] > 0:
            matches.append((atom, gold_by_text[text]))
            remaining_gold[text] -= 1
    true_positives = len(matches)
    precision = true_positives / len(predicted_atoms) if predicted_atoms else 0.0
    recall = true_positives / len(gold_atoms) if gold_atoms else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    quote_supported = sum(
        _normalize(atom["source_quote"]) in _normalize(source_text)
        for atom in predicted_atoms
    )
    type_correct = sum(
        predicted["type"] == gold["type"] for predicted, gold in matches
    )
    duplicate_count = len(predicted_texts) - len(set(predicted_texts))
    return {
        "gold_atom_count": len(gold_atoms),
        "predicted_atom_count": len(predicted_atoms),
        "exact_text_precision": precision,
        "exact_text_recall": recall,
        "exact_text_f1": f1,
        "category_accuracy_on_exact_matches": (
            type_correct / true_positives if true_positives else 0.0
        ),
        "quote_support_rate": (
            quote_supported / len(predicted_atoms) if predicted_atoms else 1.0
        ),
        "duplicate_text_count": duplicate_count,
        "note": (
            "Strict text matching can undercount valid paraphrased atoms. Quote "
            "support does not measure completeness or clinical importance."
        ),
    }


def score_nugget_extraction(
    gold_nuggets: Sequence[str],
    predicted_atoms: Sequence[Mapping[str, Any]],
) -> dict[str, int | float]:
    """Score exact nugget matching without inventing atom-category labels."""
    remaining_gold = Counter(_normalize(nugget) for nugget in gold_nuggets)
    predicted = [_normalize(atom["text"]) for atom in predicted_atoms]
    matches = 0
    for text in predicted:
        if remaining_gold[text] > 0:
            matches += 1
            remaining_gold[text] -= 1
    precision = matches / len(predicted) if predicted else 0.0
    recall = matches / len(gold_nuggets) if gold_nuggets else 0.0
    return {
        "gold_nugget_count": len(gold_nuggets),
        "predicted_atom_count": len(predicted_atoms),
        "exact_match_precision": precision,
        "exact_match_recall": recall,
        "exact_match_f1": (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        ),
        "duplicate_text_count": len(predicted) - len(set(predicted)),
    }


def score_text(
    text: str,
    required_fact_alternatives: list[list[str]],
    target_grade: int = 8,
) -> dict[str, Any]:
    """Return readability measures and coverage of curated synthetic key facts."""
    normalized_text = _normalize(text)
    fact_results = [
        {
            "matched": any(
                _normalize(variant) in normalized_text for variant in alternatives
            ),
            "alternatives": alternatives,
        }
        for alternatives in required_fact_alternatives
    ]
    metrics = measure_readability(text)
    covered = sum(result["matched"] for result in fact_results)
    return {
        "readability": {
            "word_count": metrics.word_count,
            "sentence_count": metrics.sentence_count,
            "average_sentence_length": metrics.average_sentence_length,
            "flesch_kincaid_grade": metrics.flesch_kincaid_grade,
            "flesch_reading_ease": metrics.flesch_reading_ease,
            "smog_index": metrics.smog_index,
            "difficult_word_ratio": metrics.difficult_word_ratio,
        },
        "target_grade": target_grade,
        "meets_grade_target": metrics.flesch_kincaid_grade <= target_grade,
        "required_fact_count": len(fact_results),
        "required_fact_coverage": (
            covered / len(fact_results) if fact_results else 1.0
        ),
        "required_facts": fact_results,
        "note": (
            "Fact coverage uses curated phrase alternatives and may miss valid "
            "paraphrases or accept contextually incorrect matches."
        ),
    }


def score_binary_cases(
    outcomes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute binary detection metrics from expected_issue and detected_issue."""
    confusion: Counter[str] = Counter()
    per_category: dict[str, Counter[str]] = {}
    for outcome in outcomes:
        expected = bool(outcome["expected_issue"])
        detected = bool(outcome["detected_issue"])
        label = (
            "true_positive" if expected and detected
            else "false_negative" if expected
            else "false_positive" if detected
            else "true_negative"
        )
        confusion[label] += 1
        category_counts = per_category.setdefault(
            outcome["category"],
            Counter(),
        )
        category_counts[label] += 1

    def summarize(counts: Counter[str]) -> dict[str, float | int]:
        tp = counts["true_positive"]
        fp = counts["false_positive"]
        fn = counts["false_negative"]
        tn = counts["true_negative"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        total = tp + fp + fn + tn
        accuracy = (tp + tn) / total if total else 0.0
        expected_positive = tp + fn
        predicted_positive = tp + fp
        expected_negative = tn + fp
        predicted_negative = tn + fn
        expected_agreement = (
            (expected_positive * predicted_positive)
            + (expected_negative * predicted_negative)
        ) / (total * total) if total else 0.0
        kappa = (
            (accuracy - expected_agreement) / (1 - expected_agreement)
            if total and expected_agreement < 1
            else 0.0
        )
        return {
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "cohen_kappa": kappa,
            "f1": (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            ),
        }


    return {
        "overall": summarize(confusion),
        "confusion_matrix": {
            "labels": ["issue", "no_issue"],
            "rows_actual_columns_predicted": [
                [
                    confusion["true_positive"],
                    confusion["false_negative"],
                ],
                [
                    confusion["false_positive"],
                    confusion["true_negative"],
                ],
            ],
        },
        "by_category": {
            category: summarize(counts)
            for category, counts in sorted(per_category.items())
        },
        "case_count": len(outcomes),
        "note": (
            "Synthetic benchmark scores do not estimate performance on real "
            "clinical notes without a representative human-labeled test set."
        ),
    }


def mean_metric(
    results: list[dict[str, Any]],
    *path: str,
) -> float:
    """Average a numeric nested field across benchmark case results."""
    values: list[float] = []
    for result in results:
        value: Any = result
        for key in path:
            value = value[key]
        if isinstance(value, (int, float)):
            values.append(float(value))
    return fsum(values) / len(values) if values else 0.0
