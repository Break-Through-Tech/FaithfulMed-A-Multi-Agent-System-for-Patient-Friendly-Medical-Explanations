"""Run selectable synthetic FaithfulMed agent and pipeline benchmarks.

Examples:
    python -m agents.run_benchmarks --suite extractor
    python -m agents.run_benchmarks --suite verifier
    python -m agents.run_benchmarks --suite pipeline --limit 2
    python -m agents.run_benchmarks --suite medaesqa --limit 20
    python -m agents.run_benchmarks --suite ablations --limit 1
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from agents.benchmark_cases import (
    BENCHMARK_CASES,
    REFINER_BENCHMARK_CASES,
    VERIFIER_BENCHMARK_CASES,
    BenchmarkCase,
    RefinerBenchmarkCase,
    VerifierBenchmarkCase,
)
from agents.benchmark_metrics import (
    mean_metric,
    score_binary_cases,
    score_extraction,
    score_nugget_extraction,
    score_text,
)
from agents.contracts import PipelineCase
from agents.extractor_agent import ALLOWED_TYPES, extractor_agent
from agents.medaesqa_eval import (
    MEDAESQA_EVAL_VERSION,
    MEDAESQA_MODEL_IDS,
    MEDAESQA_PATH,
    load_frozen_medaesqa,
    select_balanced_answers,
)
from agents.model_runner import MODEL, execute_agent
from agents.readability.agent import root_agent as readability_agent
from agents.refiner import refiner
from agents.simplifier.agent import root_agent as simplifier_agent
from agents.step_runner import run_agent_stage
from agents.verifier import (
    check_verifier_output,
    make_verifier_input,
    verifier_agent,
)


SUITES = (
    "extractor",
    "simplifier",
    "readability",
    "verifier",
    "refiner",
    "pipeline",
    "medaesqa",
    "ablations",
)
REPORT_DIR = Path(__file__).resolve().parents[1] / "reports" / "benchmarks"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _git_value(*args: str) -> str | None:
    result = subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _usage_metadata(result: dict[str, Any]) -> dict[str, Any] | None:
    usage = result.get("_usage_metadata")
    return usage if isinstance(usage, dict) else None


def _collect_usage(value: Any) -> list[dict[str, Any]]:
    usage_records: list[dict[str, Any]] = []
    if isinstance(value, dict):
        if "duration_seconds" in value and "model" in value:
            return [value]
        for key, child in value.items():
            if key in {"_usage_metadata", "model_usage"} and isinstance(child, dict):
                usage_records.append(child)
            else:
                usage_records.extend(_collect_usage(child))
    elif isinstance(value, list):
        for child in value:
            usage_records.extend(_collect_usage(child))
    return usage_records


def _summarize_usage(report: dict[str, Any]) -> dict[str, Any]:
    records = _collect_usage(report)

    def total(field: str) -> int | None:
        values = [
            record[field]
            for record in records
            if isinstance(record.get(field), int)
        ]
        return sum(values) if values else None

    durations = [
        record["duration_seconds"]
        for record in records
        if isinstance(record.get("duration_seconds"), (int, float))
    ]
    missing_usage_count = sum(
        record.get("total_token_count") is None for record in records
    )
    return {
        "model_call_count": len(records),
        "total_prompt_tokens": total("prompt_token_count"),
        "total_output_tokens": total("output_token_count"),
        "total_tokens": total("total_token_count"),
        "token_usage_complete": (
            bool(records)
            and all(record.get("total_token_count") is not None for record in records)
        ),
        "calls_missing_total_token_count": missing_usage_count,
        "summed_model_call_duration_seconds": round(sum(durations), 3),
        "estimated_cost_usd": None,
        "cost_note": (
            "The API response does not provide a billing amount. Set model-specific "
            "provider prices externally before estimating cost."
        ),
    }


def _base_report(suite: str) -> dict[str, Any]:
    return {
        "suite": suite,
        "model": MODEL,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_set": (
            MEDAESQA_EVAL_VERSION if suite == "medaesqa"
            else "synthetic-faithfulmed-v1"
        ),
        "clinical_validation": False,
        "git_branch": _git_value("branch", "--show-current"),
        "git_commit": _git_value("rev-parse", "HEAD"),
        "python_version": platform.python_version(),
    }


async def _run_extractor(case: BenchmarkCase) -> dict[str, Any]:
    from agents.extractor_agent import extractor_agent

    started = perf_counter()
    result = await execute_agent(
        extractor_agent,
        {"source_text": case["source_text"]},
        "Extract all source-grounded clinical facts from source_text.",
    )
    elapsed = perf_counter() - started
    output = result["extractor_output"]
    return {
        "case_id": case["case_id"],
        "metrics": score_extraction(
            case["gold_atoms"],
            output["atoms"],
            case["source_text"],
        ),
        "duration_seconds": round(elapsed, 3),
        "_usage_metadata": _usage_metadata(result),
        "output": output,
    }


def _case_atoms(case: BenchmarkCase) -> list[dict[str, Any]]:
    return [
        {
            "id": f"gold-{index:03d}",
            **atom,
        }
        for index, atom in enumerate(case["gold_atoms"], start=1)
    ]


async def _run_simplifier(case: BenchmarkCase) -> dict[str, Any]:
    started = perf_counter()
    result = await execute_agent(
        simplifier_agent,
        {
            "source_text": case["source_text"],
            "atoms": _case_atoms(case),
            "retrieved_context": [],
            "protected_facts": [],
            "target_grade": 8,
        },
        "Create a patient-friendly explanation from the supplied source and atoms.",
    )
    elapsed = perf_counter() - started
    draft = result["draft"]
    return {
        "case_id": case["case_id"],
        "metrics": score_text(
            draft,
            case["required_fact_alternatives"],
        ),
        "duration_seconds": round(elapsed, 3),
        "_usage_metadata": _usage_metadata(result),
        "output": draft,
    }


async def _run_readability(case: BenchmarkCase) -> dict[str, Any]:
    draft = case["readability_draft"]
    started = perf_counter()
    result = await execute_agent(
        readability_agent,
        {
            "source_text": case["source_text"],
            "atoms": _case_atoms(case),
            "retrieved_context": [],
            "protected_facts": [],
            "target_grade": 8,
            "draft": draft,
        },
        "Improve the readability of the supplied patient-facing draft.",
    )
    elapsed = perf_counter() - started
    candidate = result["readability_draft"]
    before = score_text(draft, case["required_fact_alternatives"])
    after = score_text(candidate, case["required_fact_alternatives"])
    return {
        "case_id": case["case_id"],
        "before": before,
        "after": after,
        "grade_change": (
            after["readability"]["flesch_kincaid_grade"]
            - before["readability"]["flesch_kincaid_grade"]
        ),
        "word_count_change": (
            after["readability"]["word_count"]
            - before["readability"]["word_count"]
        ),
        "duration_seconds": round(elapsed, 3),
        "_usage_metadata": _usage_metadata(result),
        "output": candidate,
    }


async def _run_verifier(limit: int | None = None) -> dict[str, Any]:
    outcomes = []
    cases: list[VerifierBenchmarkCase] = VERIFIER_BENCHMARK_CASES[:limit]
    for case in cases:
        prompt = make_verifier_input(
            original_text=case["source_text"],
            simplified_text=case["candidate_text"],
        )
        started = perf_counter()
        result = await execute_agent(
            verifier_agent,
            {
                "original_text": case["source_text"],
                "simplified_text": case["candidate_text"],
                "clinical_atoms": [],
            },
            prompt,
        )
        elapsed = perf_counter() - started
        feedback = check_verifier_output(result["verifier_feedback"]).model_dump(
            mode="json"
        )
        check = feedback[case["category"]]
        outcomes.append({
            "case_id": case["case_id"],
            "category": case["category"],
            "expected_issue": case["expected_issue"],
            "detected_issue": not check["passed"] or bool(check["issues"]),
            "duration_seconds": round(elapsed, 3),
            "_usage_metadata": _usage_metadata(result),
            "feedback": feedback,
        })

    scores = score_binary_cases(outcomes)
    scores["project_targets"] = {
        "accuracy_at_least_0_80": scores["overall"]["accuracy"] >= 0.8,
        "kappa_at_least_0_60": scores["overall"]["cohen_kappa"] >= 0.6,
        "warning": (
            "These targets are project goals. A small synthetic set does not "
            "establish agreement on human-labeled clinical examples."
        ),
    }
    return {"scores": scores, "cases": outcomes}


async def _run_refiner(limit: int | None = None) -> dict[str, Any]:
    results = []
    cases: list[RefinerBenchmarkCase] = REFINER_BENCHMARK_CASES[:limit]
    for case in cases:
        state = {
            "original_text": case["source_text"],
            "simplified_text": case["candidate_text"],
            "verifier_feedback": case["verifier_feedback"],
        }
        started = perf_counter()
        result = await execute_agent(
            refiner,
            state,
            "Refine the current explanation using the verifier feedback.",
        )
        refiner_duration = perf_counter() - started
        revised = result["simplified_text"]
        before = score_text(
            case["candidate_text"],
            case["required_fact_alternatives"],
        )
        after = score_text(
            revised,
            case["required_fact_alternatives"],
        )
        verify_prompt = make_verifier_input(
            original_text=case["source_text"],
            simplified_text=revised,
        )
        verify_started = perf_counter()
        verify_result = await execute_agent(
            verifier_agent,
            {
                "original_text": case["source_text"],
                "simplified_text": revised,
                "clinical_atoms": [],
            },
            verify_prompt,
        )
        verify_duration = perf_counter() - verify_started
        feedback = check_verifier_output(
            verify_result["verifier_feedback"]
        ).model_dump(mode="json")
        results.append({
            "case_id": case["case_id"],
            "before": before,
            "after": after,
            "required_fact_coverage_change": (
                after["required_fact_coverage"] - before["required_fact_coverage"]
            ),
            "post_refinement_verifier_pass": feedback["overall_pass"],
            "duration_seconds": round(refiner_duration, 3),
            "verification_duration_seconds": round(verify_duration, 3),
            "usage": [
                usage
                for usage in (
                    _usage_metadata(result),
                    _usage_metadata(verify_result),
                )
                if usage is not None
            ],
            "output": revised,
            "post_refinement_feedback": feedback,
        })
    return {
        "case_count": len(results),
        "cases": results,
        "summary": {
            "mean_required_fact_coverage_before": mean_metric(
                results, "before", "required_fact_coverage"
            ),
            "mean_required_fact_coverage_after": mean_metric(
                results, "after", "required_fact_coverage"
            ),
            "post_refinement_verifier_pass_rate": (
                sum(result["post_refinement_verifier_pass"] for result in results)
                / len(results) if results else 0.0
            ),
        },
    }


async def _run_pipeline(case: BenchmarkCase) -> dict[str, Any]:
    baseline_started = perf_counter()
    baseline_state = await execute_agent(
        simplifier_agent,
        {
            "source_text": case["source_text"],
            "atoms": [],
            "retrieved_context": [],
            "protected_facts": [],
            "target_grade": 8,
        },
        "Create a patient-friendly explanation from the source text.",
    )
    baseline_duration = perf_counter() - baseline_started
    baseline = baseline_state["draft"]

    state: dict[str, Any] = {}
    pipeline_started = perf_counter()
    step_count = 0
    while True:
        stage = state.get("next_stage", "Extractor")
        if stage is None:
            break
        state, _ = await run_agent_stage(
            stage,
            case["source_text"],
            [],
            8,
            state,
            use_retrieval=False,
        )
        step_count += 1
        if step_count > 8:
            raise RuntimeError("Pipeline exceeded its expected bounded stage count.")
    pipeline_duration = perf_counter() - pipeline_started

    final_text = state.get("candidate")
    if not isinstance(final_text, str) or not final_text.strip():
        raise RuntimeError(f"Pipeline produced no final text for {case['case_id']}.")
    return {
        "case_id": case["case_id"],
        "baseline": score_text(baseline, case["required_fact_alternatives"]),
        "pipeline_final": score_text(final_text, case["required_fact_alternatives"]),
        "baseline_verifier_calls": 0,
        "pipeline_final_verifier_pass": state["verifier_feedback"]["overall_pass"],
        "pipeline_deterministic_checks_passed": state["acceptance"][
            "deterministic_checks_passed"
        ],
        "pipeline_verifier_issue_counts": {
            category: len(state["verifier_feedback"][category]["issues"])
            for category in (
                "faithfulness",
                "omissions",
                "unsupported_additions",
                "reading_level",
            )
        },
        "refinement_count": state.get("refinements", 0),
        "baseline_duration_seconds": round(baseline_duration, 3),
        "pipeline_duration_seconds": round(pipeline_duration, 3),
        "baseline_usage": _usage_metadata(baseline_state),
        "pipeline_usage": [
            result["metrics"]["model_usage"]
            for result in state["history"]
            if isinstance(result["metrics"].get("model_usage"), dict)
        ],
        "pipeline_stage_count": step_count,
        "baseline_output": baseline,
        "pipeline_final_output": final_text,
        "human_review_required": True,
    }


async def _run_medaesqa(
    limit: int | None,
    report: dict[str, Any],
) -> dict[str, Any]:
    questions, all_answers, fingerprint = load_frozen_medaesqa(MEDAESQA_PATH)
    selected_answers = select_balanced_answers(all_answers, limit)
    selected_question_ids = {
        answer["question_id"] for answer in selected_answers
    }
    selected_questions = [
        question for question in questions
        if question["question_id"] in selected_question_ids
    ]

    extractor_results = []
    for question in selected_questions:
        started = perf_counter()
        result = await execute_agent(
            extractor_agent,
            {"source_text": question["expert_answer"]},
            "Extract all source-grounded clinical facts from source_text.",
        )
        extractor_results.append({
            "case_id": f"q{question['question_id']}-expert-nuggets",
            "question_id": question["question_id"],
            "metrics": score_nugget_extraction(
                question["gold_nuggets"],
                result["extractor_output"]["atoms"],
            ),
            "duration_seconds": round(perf_counter() - started, 3),
            "_usage_metadata": _usage_metadata(result),
            "output": result["extractor_output"],
        })

    verifier_results = []
    for answer in selected_answers:
        prompt = make_verifier_input(
            original_text=answer["expert_answer"],
            simplified_text=answer["answer"],
        )
        started = perf_counter()
        result = await execute_agent(
            verifier_agent,
            {
                "original_text": answer["expert_answer"],
                "simplified_text": answer["answer"],
                "clinical_atoms": [],
            },
            prompt,
        )
        feedback = check_verifier_output(result["verifier_feedback"]).model_dump(
            mode="json"
        )
        check = feedback["faithfulness"]
        verifier_results.append({
            "case_id": answer["case_id"],
            "question_id": answer["question_id"],
            "candidate_model_id": answer["model_id"],
            "category": "faithfulness",
            "expected_issue": answer["expected_issue"],
            "detected_issue": not check["passed"] or bool(check["issues"]),
            "duration_seconds": round(perf_counter() - started, 3),
            "_usage_metadata": _usage_metadata(result),
            "feedback": feedback,
        })

    report.update({
        "benchmark_set": MEDAESQA_EVAL_VERSION,
        "source_dataset": "MedAESQA",
        "source_dataset_sha256": fingerprint,
        "human_label_definition": (
            "MedAESQA machine answer is_answer_accurate yes/no. The verifier is "
            "tested against the expert-curated answer; this is not a human rating "
            "of FaithfulMed-generated clinical-note explanations."
        ),
        "frozen_question_ids": [question["question_id"] for question in questions],
        "frozen_model_ids": list(MEDAESQA_MODEL_IDS),
        "human_label_distribution": {
            "accurate_yes": sum(
                not answer["expected_issue"] for answer in all_answers
            ),
            "inaccurate_no": sum(answer["expected_issue"] for answer in all_answers),
        },
        "selected_verifier_case_ids": [
            answer["case_id"] for answer in selected_answers
        ],
        "extractor_questions": extractor_results,
        "extractor_summary": {
            "question_count": len(extractor_results),
            "mean_exact_match_precision": mean_metric(
                extractor_results, "metrics", "exact_match_precision"
            ),
            "mean_exact_match_recall": mean_metric(
                extractor_results, "metrics", "exact_match_recall"
            ),
            "mean_exact_match_f1": mean_metric(
                extractor_results, "metrics", "exact_match_f1"
            ),
        },
        "cases": verifier_results,
        "scores": score_binary_cases(verifier_results),
    })
    return report


ABLATION_VARIANTS = (
    "single_simplifier_baseline",
    "full_pipeline",
    "without_extractor",
    "without_simplifier",
    "without_readability",
    "without_verifier",
    "without_refiner",
)


async def _run_ablation_variant(
    case: BenchmarkCase,
    variant: str,
) -> dict[str, Any]:
    started = perf_counter()
    if variant == "single_simplifier_baseline":
        result = await execute_agent(
            simplifier_agent,
            {
                "source_text": case["source_text"],
                "atoms": [],
                "retrieved_context": [],
                "protected_facts": [],
                "target_grade": 8,
            },
            "Create a patient-friendly explanation from the source text.",
        )
        output = result["draft"]
        return {
            "variant": variant,
            "metrics": score_text(output, case["required_fact_alternatives"]),
            "duration_seconds": round(perf_counter() - started, 3),
            "stage_count": 1,
            "_usage_metadata": _usage_metadata(result),
            "output": output,
        }

    state: dict[str, Any] = {}
    if variant == "without_extractor":
        present_types = {atom["type"] for atom in case["gold_atoms"]}
        pipeline_case = PipelineCase.from_extractor_output(
            case["source_text"],
            {
                "atoms": case["gold_atoms"],
                "not_found_types": sorted(ALLOWED_TYPES - present_types),
            },
            target_grade=8,
        )
        state = {
            "case": pipeline_case.model_dump(mode="json"),
            "next_stage": "Simplifier",
            "refinements": 0,
        }
    else:
        state, _ = await run_agent_stage(
            "Extractor",
            case["source_text"],
            [],
            8,
            state,
            use_retrieval=False,
        )

    if variant == "without_simplifier":
        state["draft"] = case["source_text"]
        state["next_stage"] = "Readability"
    elif variant != "without_extractor":
        state, _ = await run_agent_stage(
            "Simplifier",
            case["source_text"],
            [],
            8,
            state,
            use_retrieval=False,
        )

    if variant == "without_readability":
        state["candidate"] = state["draft"]
        state["next_stage"] = "Verifier"

    stage_limit = len(ABLATION_VARIANTS) + 2
    stage_count = len(state.get("history", []))
    for _ in range(stage_limit):
        stage = state.get("next_stage")
        if stage is None:
            break
        if variant == "without_verifier" and stage == "Verifier":
            break
        if variant == "without_refiner" and stage == "Refiner":
            break
        state, _ = await run_agent_stage(
            stage,
            case["source_text"],
            [],
            8,
            state,
            use_retrieval=False,
        )
        stage_count += 1
    else:
        raise RuntimeError(f"Ablation {variant} exceeded its stage limit.")

    output = state.get("candidate")
    if not isinstance(output, str) or not output.strip():
        raise RuntimeError(f"Ablation {variant} produced no candidate text.")
    usage = [
        result["metrics"]["model_usage"]
        for result in state.get("history", [])
        if isinstance(result.get("metrics", {}).get("model_usage"), dict)
    ]
    return {
        "variant": variant,
        "metrics": score_text(output, case["required_fact_alternatives"]),
        "duration_seconds": round(perf_counter() - started, 3),
        "stage_count": stage_count,
        "usage": usage,
        "output": output,
        "human_review_required": True,
    }


async def _run_ablations(
    limit: int | None,
    report: dict[str, Any],
) -> dict[str, Any]:
    cases = BENCHMARK_CASES[:limit]
    results = []
    for case in cases:
        variants = {}
        for variant in ABLATION_VARIANTS:
            variants[variant] = await _run_ablation_variant(case, variant)
        baseline_coverage = variants["single_simplifier_baseline"]["metrics"][
            "required_fact_coverage"
        ]
        for result in variants.values():
            result["required_fact_coverage_change_vs_baseline"] = (
                result["metrics"]["required_fact_coverage"] - baseline_coverage
            )
        results.append({
            "case_id": case["case_id"],
            "variants": variants,
        })

    report["cases"] = results
    report["ablation_variants"] = list(ABLATION_VARIANTS)
    report["summary"] = {
        variant: {
            "mean_required_fact_coverage": mean_metric(
                results, "variants", variant, "metrics", "required_fact_coverage"
            ),
            "mean_flesch_kincaid_grade": mean_metric(
                results,
                "variants",
                variant,
                "metrics",
                "readability",
                "flesch_kincaid_grade",
            ),
            "mean_word_count": mean_metric(
                results, "variants", variant, "metrics", "readability", "word_count"
            ),
            "mean_duration_seconds": mean_metric(
                results, "variants", variant, "duration_seconds"
            ),
        }
        for variant in ABLATION_VARIANTS
    }
    report["note"] = (
        "Synthetic ablations are engineering comparisons, not clinical evidence. "
        "The without-Extractor variant receives gold atoms (teacher-forced); "
        "without-Simplifier passes the source directly to Readability."
    )
    return report


async def run_suite(suite: str, limit: int | None = None) -> dict[str, Any]:
    started = perf_counter()
    report = _base_report(suite)
    if suite != "medaesqa":
        report["benchmark_source_sha256"] = hashlib.sha256(
            json.dumps(
                BENCHMARK_CASES,
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
    if suite == "extractor":
        cases = BENCHMARK_CASES[:limit]
        results = [await _run_extractor(case) for case in cases]
        report["cases"] = results
        report["summary"] = {
            "mean_exact_text_precision": mean_metric(
                results, "metrics", "exact_text_precision"
            ),
            "mean_exact_text_recall": mean_metric(
                results, "metrics", "exact_text_recall"
            ),
            "mean_exact_text_f1": mean_metric(results, "metrics", "exact_text_f1"),
            "mean_quote_support_rate": mean_metric(
                results, "metrics", "quote_support_rate"
            ),
            "mean_category_accuracy": mean_metric(
                results, "metrics", "category_accuracy_on_exact_matches"
            ),
        }
    elif suite == "simplifier":
        cases = BENCHMARK_CASES[:limit]
        results = [await _run_simplifier(case) for case in cases]
        report["cases"] = results
        report["summary"] = {
            "mean_required_fact_coverage": mean_metric(
                results, "metrics", "required_fact_coverage"
            ),
            "percent_at_or_below_grade_8": (
                100 * sum(
                    result["metrics"]["meets_grade_target"] for result in results
                ) / len(results) if results else 0.0
            ),
            "mean_flesch_kincaid_grade": mean_metric(
                results, "metrics", "readability", "flesch_kincaid_grade"
            ),
            "mean_word_count": mean_metric(
                results, "metrics", "readability", "word_count"
            ),
        }
    elif suite == "readability":
        cases = BENCHMARK_CASES[:limit]
        results = [await _run_readability(case) for case in cases]
        report["cases"] = results
        report["summary"] = {
            "mean_grade_change": mean_metric(results, "grade_change"),
            "mean_word_count_change": mean_metric(results, "word_count_change"),
            "mean_required_fact_coverage_before": mean_metric(
                results, "before", "required_fact_coverage"
            ),
            "mean_required_fact_coverage_after": mean_metric(
                results, "after", "required_fact_coverage"
            ),
            "percent_at_or_below_grade_8_after": (
                100 * sum(result["after"]["meets_grade_target"] for result in results)
                / len(results) if results else 0.0
            ),
        }
    elif suite == "verifier":
        report.update(await _run_verifier(limit))
    elif suite == "refiner":
        report.update(await _run_refiner(limit))
    elif suite == "pipeline":
        cases = BENCHMARK_CASES[:limit]
        results = [await _run_pipeline(case) for case in cases]
        report["cases"] = results
        report["summary"] = {
            "mean_baseline_required_fact_coverage": mean_metric(
                results, "baseline", "required_fact_coverage"
            ),
            "mean_pipeline_required_fact_coverage": mean_metric(
                results, "pipeline_final", "required_fact_coverage"
            ),
            "mean_baseline_flesch_kincaid_grade": mean_metric(
                results, "baseline", "readability", "flesch_kincaid_grade"
            ),
            "mean_pipeline_flesch_kincaid_grade": mean_metric(
                results, "pipeline_final", "readability", "flesch_kincaid_grade"
            ),
            "mean_baseline_word_count": mean_metric(
                results, "baseline", "readability", "word_count"
            ),
            "mean_pipeline_word_count": mean_metric(
                results, "pipeline_final", "readability", "word_count"
            ),
            "pipeline_percent_at_or_below_grade_8": (
                100 * sum(
                    result["pipeline_final"]["meets_grade_target"]
                    for result in results
                ) / len(results) if results else 0.0
            ),
            "mean_required_fact_coverage_change": (
                mean_metric(results, "pipeline_final", "required_fact_coverage")
                - mean_metric(results, "baseline", "required_fact_coverage")
            ),
            "pipeline_verifier_pass_rate": (
                sum(result["pipeline_final_verifier_pass"] for result in results)
                / len(results) if results else 0.0
            ),
            "pipeline_deterministic_check_pass_rate": (
                sum(
                    result["pipeline_deterministic_checks_passed"]
                    for result in results
                ) / len(results) if results else 0.0
            ),
            "note": (
                "Phrase coverage is an automated proxy, not human factual fidelity. "
                "This suite does not estimate clinical accuracy or API cost."
            ),
        }
    elif suite == "medaesqa":
        await _run_medaesqa(limit, report)
    elif suite == "ablations":
        await _run_ablations(limit, report)
    else:
        raise ValueError(f"Unknown benchmark suite: {suite}")
    report["case_count"] = len(report.get("cases", []))
    if suite == "medaesqa":
        report["extractor_question_count"] = len(report["extractor_questions"])
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["elapsed_seconds"] = round(perf_counter() - started, 3)
    report["usage_summary"] = _summarize_usage(report)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        required=True,
        choices=SUITES,
        help="Choose one agent suite or the full pipeline comparison.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Limit case count for case-based suites (default: all cases).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON report path (default: reports/benchmarks/<suite>-<time>.json).",
    )
    return parser.parse_args()


async def _main() -> None:
    args = _parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least one.")
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY before benchmarking.")

    report = await run_suite(args.suite, args.limit)
    output_path = args.output or (
        REPORT_DIR
        / f"{args.suite}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "suite": report["suite"],
        "model": report["model"],
        "benchmark_set": report["benchmark_set"],
        "report_path": str(output_path.resolve()),
        "case_count": len(report.get("cases", [])),
        "clinical_validation": report["clinical_validation"],
    }, indent=2))


if __name__ == "__main__":
    asyncio.run(_main())
