"""Local Gradio interface for stepping through agents and inspecting handoffs."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import gradio as gr
import matplotlib.pyplot as plt

from agents.contracts import PipelineCase
from agents.run_pipeline import SYNTHETIC_SOURCE
from agents.run_benchmarks import REPORT_DIR, SUITES, run_suite
from agents.step_runner import MAX_REFINEMENTS, STAGES, run_agent_stage


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATASET_LIMIT = 8
BENCHMARK_CASE_HEADERS = [
    "case_id",
    "source_model_id",
    "variant",
    "category",
    "expected_issue",
    "detected_issue",
    "precision",
    "recall",
    "f1",
    "fact_coverage",
    "flesch_kincaid_grade",
    "duration_seconds",
    "input_tokens",
    "output_tokens",
    "estimated_cost_usd",
]
DEFAULT_PROTECTED_FACTS = "\n".join(
    [
        "three days",
        "No fever",
        "No fever or shortness of breath is reported",
        "is suspected",
        "rest, fluids",
        "follow-up if symptoms worsen or persist",
    ]
)


def _case_table_row(
    case_id: str,
    *,
    source_model_id: str = "",
    variant: str = "",
    category: str = "",
    expected_issue: bool | None = None,
    detected_issue: bool | None = None,
    metrics: dict | None = None,
    duration: float | None = None,
    usage: dict | None = None,
) -> list:
    metrics = metrics or {}
    readability = metrics.get("readability", {})
    return [
        case_id,
        source_model_id,
        variant,
        category,
        expected_issue,
        detected_issue,
        metrics.get("exact_text_precision", metrics.get("exact_match_precision")),
        metrics.get("exact_text_recall", metrics.get("exact_match_recall")),
        metrics.get("exact_text_f1", metrics.get("exact_match_f1")),
        metrics.get("required_fact_coverage"),
        readability.get("flesch_kincaid_grade"),
        duration,
        (usage or {}).get("prompt_token_count"),
        (usage or {}).get("output_token_count"),
        (usage or {}).get("estimated_cost_usd"),
    ]


def _case_usage_totals(usage: dict | list | None) -> dict | None:
    if isinstance(usage, dict):
        return usage
    if not isinstance(usage, list):
        return None
    totals = {}
    for field in ("prompt_token_count", "output_token_count"):
        values = [
            item[field]
            for item in usage
            if isinstance(item, dict) and isinstance(item.get(field), int)
        ]
        totals[field] = sum(values) if values else None
    costs = [
        item["estimated_cost_usd"]
        for item in usage
        if isinstance(item, dict)
        and isinstance(item.get("estimated_cost_usd"), (int, float))
    ]
    totals["estimated_cost_usd"] = (
        sum(costs) if usage and len(costs) == len(usage) else None
    )
    return totals


def _apply_cost_estimates(
    value: Any,
    input_price_per_million: float,
    output_price_per_million: float,
) -> None:
    if isinstance(value, dict):
        if "model" in value and "duration_seconds" in value:
            input_tokens = value.get("prompt_token_count")
            output_tokens = value.get("output_token_count")
            if isinstance(input_tokens, int) and isinstance(output_tokens, int):
                value["estimated_cost_usd"] = round(
                    input_tokens * input_price_per_million / 1_000_000
                    + output_tokens * output_price_per_million / 1_000_000,
                    6,
                )
            return
        for child in value.values():
            _apply_cost_estimates(
                child,
                input_price_per_million,
                output_price_per_million,
            )
    elif isinstance(value, list):
        for child in value:
            _apply_cost_estimates(
                child,
                input_price_per_million,
                output_price_per_million,
            )


def build_benchmark_case_rows(suite: str, report: dict) -> list[list]:
    """Create a filterable table row per benchmark case and pipeline variant."""
    rows = []
    for case in report.get("cases", []):
        case_id = str(case.get("case_id", ""))
        if "variants" in case:
            for variant, result in case["variants"].items():
                rows.append(_case_table_row(
                    case_id,
                    variant=variant,
                    metrics=result.get("metrics"),
                    duration=result.get("duration_seconds"),
                    usage=_case_usage_totals(
                        result.get("_usage_metadata", result.get("usage"))
                    ),
                ))
            continue

        if suite == "pipeline":
            for variant, result, duration, usage in (
                (
                    "single_simplifier_baseline",
                    case.get("baseline"),
                    case.get("baseline_duration_seconds"),
                    case.get("baseline_usage"),
                ),
                (
                    "full_pipeline",
                    case.get("pipeline_final"),
                    case.get("pipeline_duration_seconds"),
                    case.get("pipeline_usage"),
                ),
            ):
                rows.append(_case_table_row(
                    case_id,
                    variant=variant,
                    metrics=result,
                    duration=duration,
                    usage=_case_usage_totals(usage),
                ))
            continue

        if suite in {"verifier", "medaesqa"}:
            rows.append(_case_table_row(
                case_id,
                source_model_id=str(case.get("candidate_model_id", "")),
                category=str(case.get("category", "")),
                expected_issue=case.get("expected_issue"),
                detected_issue=case.get("detected_issue"),
                duration=case.get("duration_seconds"),
                usage=_case_usage_totals(
                    case.get("_usage_metadata", case.get("usage"))
                ),
            ))
            continue

        metrics = case.get("metrics")
        if isinstance(metrics, dict):
            rows.append(_case_table_row(
                case_id,
                metrics=metrics,
                duration=case.get("duration_seconds"),
                usage=_case_usage_totals(
                    case.get("_usage_metadata", case.get("usage"))
                ),
            ))
        for variant in ("before", "after"):
            result = case.get(variant)
            if isinstance(result, dict):
                rows.append(_case_table_row(
                    case_id,
                    variant=variant,
                    metrics=result,
                    duration=case.get("duration_seconds"),
                    usage=_case_usage_totals(
                        case.get("_usage_metadata", case.get("usage"))
                    ),
                ))
    if suite == "medaesqa":
        for case in report.get("extractor_questions", []):
            rows.append(_case_table_row(
                str(case.get("case_id", "")),
                variant="Extractor vs human nuggets",
                metrics=case.get("metrics"),
                duration=case.get("duration_seconds"),
                usage=_case_usage_totals(case.get("_usage_metadata")),
            ))
    return rows


def _plot_values(suite: str, report: dict) -> tuple[list[str], list[list[float]], list[str]]:
    if suite in {"verifier", "medaesqa"}:
        scores = report.get("scores", {})
        values = scores.get("overall", {})
        metrics = ("accuracy", "precision", "recall", "f1", "cohen_kappa")
        labels = [metric for metric in metrics if isinstance(values.get(metric), (int, float))]
        return labels, [[float(values[label]) for label in labels]], ["Verifier"]

    if suite == "pipeline":
        summary = report.get("summary", {})
        labels = ["required fact coverage", "FK grade", "word count"]
        rows = [
            [
                summary.get("mean_baseline_required_fact_coverage", 0.0),
                summary.get("mean_baseline_flesch_kincaid_grade", 0.0),
                summary.get("mean_baseline_word_count", 0.0),
            ],
            [
                summary.get("mean_pipeline_required_fact_coverage", 0.0),
                summary.get("mean_pipeline_flesch_kincaid_grade", 0.0),
                summary.get("mean_pipeline_word_count", 0.0),
            ],
        ]
        return labels, rows, ["Single-agent baseline", "Multi-agent"]

    if suite == "ablations":
        summary = report.get("summary", {})
        names = list(summary)
        coverage = [
            float(summary[name].get("mean_required_fact_coverage", 0.0))
            for name in names
        ]
        return names, [coverage], ["Required fact coverage"]

    summary = report.get("summary", {})
    if suite == "refiner":
        summary = report.get("summary", {})
        labels = [
            key.replace("mean_", "").replace("_", " ")
            for key, value in summary.items()
            if isinstance(value, (int, float))
        ]
        values = [
            float(value)
            for value in summary.values()
            if isinstance(value, (int, float))
        ]
    elif suite == "readability":
        labels = [
            "grade change",
            "word count change",
            "fact coverage before",
            "fact coverage after",
        ]
        values = [
            float(summary.get("mean_grade_change", 0.0)),
            float(summary.get("mean_word_count_change", 0.0)),
            float(summary.get("mean_required_fact_coverage_before", 0.0)),
            float(summary.get("mean_required_fact_coverage_after", 0.0)),
        ]
    elif suite == "simplifier":
        labels = [
            "fact coverage",
            "percent at/below grade 8",
            "mean FK grade",
            "mean word count",
        ]
        values = [
            float(summary.get("mean_required_fact_coverage", 0.0)),
            float(summary.get("percent_at_or_below_grade_8", 0.0)),
            float(summary.get("mean_flesch_kincaid_grade", 0.0)),
            float(summary.get("mean_word_count", 0.0)),
        ]
    else:
        labels = [
            key.replace("mean_", "").replace("_", " ")
            for key, value in summary.items()
            if isinstance(value, (int, float))
        ]
        values = [
            float(value)
            for value in summary.values()
            if isinstance(value, (int, float))
        ]
    return labels, [values], [suite.title()]


def build_benchmark_figures(suite: str, report: dict):
    if suite in {"pipeline", "ablations"}:
        if suite == "pipeline":
            summary = report.get("summary", {})
            labels = ["Single-agent", "Multi-agent"]
            comparisons = [
                (
                    "Required-fact coverage",
                    [
                        summary.get("mean_baseline_required_fact_coverage", 0.0),
                        summary.get("mean_pipeline_required_fact_coverage", 0.0),
                    ],
                ),
                (
                    "Flesch-Kincaid grade (lower is easier)",
                    [
                        summary.get("mean_baseline_flesch_kincaid_grade", 0.0),
                        summary.get("mean_pipeline_flesch_kincaid_grade", 0.0),
                    ],
                ),
            ]
        else:
            summary = report.get("summary", {})
            labels = list(summary)
            comparisons = [
                (
                    "Required-fact coverage",
                    [
                        summary[name].get("mean_required_fact_coverage", 0.0)
                        for name in labels
                    ],
                ),
                (
                    "Flesch-Kincaid grade (lower is easier)",
                    [
                        summary[name].get("mean_flesch_kincaid_grade", 0.0)
                        for name in labels
                    ],
                ),
            ]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for axis, (title, values) in zip(axes, comparisons):
            axis.bar(range(len(labels)), values)
            axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
            axis.set_title(title)
            axis.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        return fig, None

    labels, series, series_names = _plot_values(suite, report)
    if not labels:
        return None, None

    if suite in {"verifier", "medaesqa"}:
        fig, axis = plt.subplots(figsize=(max(7, len(labels) * 1.15), 4.2))
        positions = list(range(len(labels)))
        width = 0.8 / len(series)
        for index, (name, values) in enumerate(zip(series_names, series)):
            offset = (index - (len(series) - 1) / 2) * width
            axis.bar(
                [position + offset for position in positions],
                values,
                width=width,
                label=name,
            )
        axis.set_xticks(positions, labels, rotation=25, ha="right")
        axis.set_ylim(-1, 1)
        axis.set_title(f"{suite.title()} benchmark metrics")
        axis.grid(axis="y", alpha=0.25)
        fig.tight_layout()
    else:
        fig, axes = plt.subplots(
            len(labels),
            1,
            figsize=(8, max(3, len(labels) * 1.25)),
            squeeze=False,
        )
        for axis, label_index in zip(axes[:, 0], range(len(labels))):
            for name, values in zip(series_names, series):
                axis.barh([name], [values[label_index]])
            axis.set_title(labels[label_index])
            axis.grid(axis="x", alpha=0.25)
        fig.tight_layout()

    score = report.get("scores", {})
    matrix_data = score.get("confusion_matrix")
    if not isinstance(matrix_data, dict):
        return fig, None
    matrix = matrix_data.get("rows_actual_columns_predicted", [])
    matrix_labels = matrix_data.get("labels", [])
    if len(matrix) != 2 or len(matrix_labels) != 2:
        return fig, None

    matrix_fig, matrix_axis = plt.subplots(figsize=(4.5, 3.8))
    image = matrix_axis.imshow(matrix, cmap="Blues")
    matrix_axis.set_xticks(range(2), [f"Predicted {label}" for label in matrix_labels])
    matrix_axis.set_yticks(range(2), [f"Actual {label}" for label in matrix_labels])
    matrix_axis.set_title("Verifier confusion matrix")
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            matrix_axis.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color="black",
            )
    matrix_fig.colorbar(image, ax=matrix_axis, fraction=0.046, pad=0.04)
    matrix_fig.tight_layout()
    return fig, matrix_fig


def load_dataset_examples(
    data_dir: Path = DATA_DIR,
    limit_per_dataset: int = DATASET_LIMIT,
) -> dict[str, str]:
    """Load a small catalog of longer local dataset records for UI testing."""
    if limit_per_dataset < 1:
        raise ValueError("limit_per_dataset must be at least one")

    examples: dict[str, str] = {}
    mtsamples_path = data_dir / "mtsamples_baseline_outputs.csv"
    if mtsamples_path.is_file():
        with mtsamples_path.open(encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            required_columns = {"sample_name", "transcription"}
            missing_columns = required_columns - set(reader.fieldnames or [])
            if missing_columns:
                raise ValueError(
                    f"{mtsamples_path} is missing columns: {sorted(missing_columns)}"
                )
            records = [
                row
                for row in reader
                if (row.get("transcription") or "").strip()
            ]
        records.sort(
            key=lambda row: len(row["transcription"]),
            reverse=True,
        )
        for row in records[:limit_per_dataset]:
            name = row["sample_name"].strip() or "Unnamed sample"
            source = row["transcription"].strip()
            label = (
                f"MTSamples | {name} | {len(source)} chars / "
                f"{len(source.split())} words"
            )
            examples[label] = source

    medaesqa_path = data_dir / "medaesqa_v1.json"
    if medaesqa_path.is_file():
        records = json.loads(medaesqa_path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError(f"{medaesqa_path} must contain a JSON list")
        medaesqa_records = [
            row
            for row in records
            if isinstance(row, dict)
            and isinstance(row.get("expert_curated_answer"), str)
            and row["expert_curated_answer"].strip()
        ]
        medaesqa_records.sort(
            key=lambda row: len(row["expert_curated_answer"]),
            reverse=True,
        )
        for row in medaesqa_records[:limit_per_dataset]:
            answer = row["expert_curated_answer"].strip()
            question = " ".join(str(row.get("question", "")).split())
            label = (
                f"MedAESQA | ID {row.get('question_id', 'unknown')} | "
                f"{question[:100]} | {len(answer)} chars"
            )
            examples[label] = answer

    return examples


def load_selected_dataset_case(
    selection: str,
    examples: Mapping[str, str],
) -> tuple[str, str]:
    """Load a selected dataset record into the source field and clear facts."""
    if selection not in examples:
        raise ValueError("Select an available local dataset example.")
    return examples[selection], ""


def build_case_from_ui(
    source_text: str,
    protected_facts_text: str,
    target_grade: int,
) -> PipelineCase:
    """Build a shared case from user-entered source and optional exact facts."""
    facts = [
        line.strip()
        for line in protected_facts_text.splitlines()
        if line.strip()
    ]
    extractor_output = {
        "atoms": [
            {
                "text": fact,
                "type": "user_supplied_fact",
                "source_quote": fact,
            }
            for fact in facts
        ],
        "not_found_types": [],
    }
    return PipelineCase.from_extractor_output(
        source_text=source_text,
        extractor_output=extractor_output,
        protected_facts=facts,
        target_grade=target_grade,
    )


async def run_ui_stage(
    source_text: str,
    protected_facts_text: str,
    target_grade: int,
    use_retrieval: bool,
    state: dict | None,
    stage: str,
):
    protected_facts = [
        line.strip()
        for line in protected_facts_text.splitlines()
        if line.strip()
    ]
    updated_state, result = await run_agent_stage(
        stage,
        source_text,
        protected_facts,
        int(target_grade),
        state,
        use_retrieval=use_retrieval,
    )
    next_stage = updated_state.get("next_stage")
    status = (
        f"Completed **{stage}**. Next in sequence: **{next_stage}**."
        if next_stage
        else f"Completed **{stage}**. The sequence is complete; review every output."
    )
    return (
        updated_state,
        status,
        updated_state.get("candidate", ""),
        updated_state.get("acceptance"),
        result,
        result["metrics"],
        updated_state["history"],
    )


async def run_next_ui_stage(
    source_text: str,
    protected_facts_text: str,
    target_grade: int,
    use_retrieval: bool,
    state: dict | None,
):
    next_stage = (state or {}).get("next_stage", "Extractor")
    if next_stage is None:
        raise ValueError("No next agent is queued. Review results or reset the run.")
    return await run_ui_stage(
        source_text,
        protected_facts_text,
        target_grade,
        use_retrieval,
        state,
        next_stage,
    )


async def run_full_ui_workflow(
    source_text: str,
    protected_facts_text: str,
    target_grade: int,
    use_retrieval: bool,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
):
    """Run the bounded agent sequence from a clean state to final verification."""
    state: dict = {}
    latest_result: dict | None = None
    max_steps = len(STAGES) - 1 + MAX_REFINEMENTS * 2
    step_count = 0
    while state.get("next_stage", "Extractor") is not None:
        if step_count >= max_steps:
            raise RuntimeError("The workflow exceeded its bounded stage limit.")
        stage = state.get("next_stage", "Extractor")
        progress(None, desc=f"Running {stage} (step {step_count + 1})")
        state, latest_result = await run_agent_stage(
            stage,
            source_text,
            [
                line.strip()
                for line in protected_facts_text.splitlines()
                if line.strip()
            ],
            int(target_grade),
            state,
            use_retrieval=use_retrieval,
        )
        step_count += 1

    if not state or state.get("next_stage") is not None:
        raise RuntimeError("The workflow ended before final verification.")

    feedback = state.get("verifier_feedback", {})
    verifier_status = (
        "Verifier found no remaining issues."
        if feedback.get("overall_pass")
        else "Verifier reported issues for human review."
    )
    completed_stages = " → ".join(
        result["agent"] for result in state["history"]
    )
    status = (
        f"Workflow complete ({len(state['history'])} steps): {completed_stages}. "
        f"{verifier_status} Human review is required."
    )
    progress(1.0, desc="Workflow complete")
    latest_metrics = (
        latest_result["metrics"] if latest_result is not None else None
    )
    return (
        state,
        status,
        state.get("candidate", ""),
        state.get("acceptance"),
        latest_result,
        latest_metrics,
        state["history"],
    )


async def run_benchmark_suite(
    suite: str,
    case_limit: int | float | None,
    input_price_per_million: int | float | None = None,
    output_price_per_million: int | float | None = None,
):
    """Run a benchmark, persist it, and prepare scorecard views."""
    if suite not in SUITES:
        raise ValueError(f"Unknown benchmark suite {suite!r}. Choose from {SUITES}.")
    if case_limit is None:
        limit = 0
    elif float(case_limit).is_integer():
        limit = int(case_limit)
    else:
        raise ValueError("Case limit must be a whole number.")
    if limit < 0:
        raise ValueError("Case limit must be zero (all cases) or a positive integer.")
    if (input_price_per_million is None) != (output_price_per_million is None):
        raise ValueError("Enter both token prices to estimate API cost.")
    if (
        input_price_per_million is not None
        and output_price_per_million is not None
        and (input_price_per_million < 0 or output_price_per_million < 0)
    ):
        raise ValueError("Token prices cannot be negative.")

    report = await run_suite(suite, limit or None)
    usage_summary = report["usage_summary"]
    if (
        input_price_per_million is not None
        and output_price_per_million is not None
        and usage_summary.get("token_usage_complete")
    ):
        _apply_cost_estimates(
            report,
            float(input_price_per_million),
            float(output_price_per_million),
        )
        input_tokens = usage_summary.get("total_prompt_tokens")
        output_tokens = usage_summary.get("total_output_tokens")
        if input_tokens is not None and output_tokens is not None:
            usage_summary["estimated_cost_usd"] = round(
                input_tokens * input_price_per_million / 1_000_000
                + output_tokens * output_price_per_million / 1_000_000,
                6,
            )
            usage_summary["cost_rates_usd_per_million_tokens"] = {
                "input": input_price_per_million,
                "output": output_price_per_million,
            }
            usage_summary["cost_note"] = (
                "Estimate uses the prices entered for this run; verify model-specific "
                "billing, cached-input pricing, and provider rounding separately."
            )
    output_path = REPORT_DIR / (
        f"{suite}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    case_count = len(report.get("cases", []))
    if suite == "medaesqa":
        case_count = report.get("scores", {}).get("case_count", case_count)
        summary = {
            "verifier": report.get("scores", {}).get("overall", {}),
            "extractor": report.get("extractor_summary", {}),
            "usage": report.get("usage_summary", {}),
        }
        source_note = (
            "Uses frozen MedAESQA human labels and expert nuggets; it evaluates "
            "the verifier on MedAESQA answers, not FaithfulMed-generated clinical notes."
        )
    elif suite == "verifier":
        case_count = report.get("scores", {}).get("case_count", case_count)
        summary = report.get("scores", {})
        source_note = "Uses the project's synthetic verifier controls."
    else:
        summary = report.get("summary", {})
        source_note = (
            "Uses synthetic engineering cases; results are not clinical validation."
        )
    metadata = {
        key: report.get(key)
        for key in (
            "suite",
            "model",
            "benchmark_set",
            "started_at_utc",
            "finished_at_utc",
            "elapsed_seconds",
            "git_branch",
            "git_commit",
            "python_version",
            "source_dataset",
            "source_dataset_sha256",
            "benchmark_source_sha256",
            "clinical_validation",
            "usage_summary",
            "frozen_question_ids",
            "selected_verifier_case_ids",
            "frozen_model_ids",
            "human_label_distribution",
        )
        if key in report
    }
    main_plot, confusion_plot = build_benchmark_figures(suite, report)
    case_rows = build_benchmark_case_rows(suite, report)
    status = (
        f"Completed the {suite} benchmark on {case_count} cases. {source_note} "
        f"Saved report to {output_path}."
    )
    return (
        status,
        metadata,
        summary,
        main_plot,
        confusion_plot,
        case_rows,
        report,
        str(output_path),
    )


def create_demo() -> gr.Blocks:
    dataset_examples = load_dataset_examples()
    dataset_status = (
        f"Loaded {sum(label.startswith('MTSamples |') for label in dataset_examples)} "
        "long MTSamples notes and "
        f"{sum(label.startswith('MedAESQA |') for label in dataset_examples)} "
        "MedAESQA expert answers from the local data directory."
        if dataset_examples
        else "No supported local dataset files found. You can still enter synthetic text."
    )

    with gr.Blocks(title="FaithfulMed Agent Workbench") as demo:
        gr.Markdown("# FaithfulMed Agent Workbench")
        with gr.Tab("Run explanation"):
            gr.Markdown(
                "Run the complete workflow for a final draft, or use the advanced "
                "controls to inspect and run one agent at a time. The sequence is "
                "**Extractor → Simplifier → Readability → Verifier**, with Refiner "
                "and another Verifier pass when needed."
            )
            gr.Markdown(
                "Use synthetic or approved de-identified notes only. Local examples "
                "are not sent to Gemini until you start a workflow. Every result "
                "requires human review; no automated check approves clinical text."
            )
            run_state = gr.State({})
            with gr.Row():
                with gr.Column(scale=2):
                    dataset = gr.Dropdown(
                        choices=list(dataset_examples),
                        value=next(iter(dataset_examples), None),
                        label="Optional local dataset example",
                        interactive=bool(dataset_examples),
                    )
                    gr.Markdown(dataset_status)
                    load_dataset_button = gr.Button(
                        "Load selected example",
                        interactive=bool(dataset_examples),
                    )
                    source = gr.Textbox(
                        label="Source note",
                        value=SYNTHETIC_SOURCE,
                        lines=8,
                    )
                    protected = gr.Textbox(
                        label="Critical facts to require exactly (one per line)",
                        value=DEFAULT_PROTECTED_FACTS,
                        lines=6,
                    )
                    target = gr.Slider(
                        minimum=1,
                        maximum=12,
                        value=8,
                        step=1,
                        label="Target reading grade",
                    )
                    use_retrieval = gr.Checkbox(
                        label="Use local MedlinePlus retrieval during Simplifier",
                        value=False,
                    )
                    run_full = gr.Button("Run full workflow", variant="primary")
                    with gr.Accordion(
                        "Advanced: inspect or run individual agents",
                        open=False,
                    ):
                        selected_stage = gr.Dropdown(
                            choices=list(STAGES),
                            value=STAGES[0],
                            label="Agent to run",
                        )
                        with gr.Row():
                            run_selected = gr.Button("Run selected agent")
                            run_next = gr.Button("Run next in sequence")
                            reset = gr.Button("Reset run")
                with gr.Column(scale=3):
                    status = gr.Markdown("Ready. Run the full workflow or start with Extractor.")
                    final_output = gr.Textbox(
                        label="Final patient-friendly explanation",
                        lines=8,
                        interactive=False,
                    )
                    acceptance = gr.JSON(
                        label="Review checks (human review required)"
                    )
                    with gr.Accordion("Agent trace and measurements", open=False):
                        with gr.Row():
                            latest_result = gr.JSON(
                                label="Latest agent input and output"
                            )
                            stage_metrics = gr.JSON(
                                label=(
                                    "Stage measurements "
                                    "(automatic signals; not clinical validation)"
                                )
                            )
                        all_results = gr.JSON(label="All completed agent steps")

            load_dataset_button.click(
                fn=lambda selection: load_selected_dataset_case(
                    selection,
                    dataset_examples,
                ),
                inputs=[dataset],
                outputs=[source, protected],
            )
            full_outputs = [
                run_state,
                status,
                final_output,
                acceptance,
                latest_result,
                stage_metrics,
                all_results,
            ]
            run_full.click(
                fn=run_full_ui_workflow,
                inputs=[source, protected, target, use_retrieval],
                outputs=full_outputs,
            )
            run_selected.click(
                fn=run_ui_stage,
                inputs=[
                    source,
                    protected,
                    target,
                    use_retrieval,
                    run_state,
                    selected_stage,
                ],
                outputs=full_outputs,
            )
            run_next.click(
                fn=run_next_ui_stage,
                inputs=[source, protected, target, use_retrieval, run_state],
                outputs=full_outputs,
            )
            reset.click(
                fn=lambda: ({}, "Ready. Run the full workflow or start with Extractor.", "", None, None, None, []),
                inputs=[],
                outputs=full_outputs,
            )
            gr.Markdown(
                "The full workflow always starts fresh. In step-by-step mode, "
                "changing the source or settings requires rerunning Extractor. "
                "Refinement is capped at two runs."
            )

        with gr.Tab("Benchmarks"):
            gr.Markdown(
                "Choose a synthetic technical suite or the frozen MedAESQA "
                "human-labeled evaluation. The MedAESQA set contains 40 questions, "
                "expert nuggets, and 1,200 existing yes/no judgments for machine "
                "answers. Its verifier score is agreement with those answer-level "
                "labels against the expert answer; it is not a human rating of "
                "FaithfulMed-generated clinical explanations."
            )
            gr.Markdown(
                "Each benchmark makes live Gemini calls and uses API quota. "
                "For MedAESQA, the selected expert and machine-generated answer "
                "texts are sent to Gemini for Verifier evaluation. "
                "A case limit of 0 runs all cases; MedAESQA subsets are "
                "deterministically label-balanced as far as the data allows "
                "(the full set keeps its natural label distribution). The suite "
                "also evaluates Extractor nugget matching. Reports are saved under "
                "`reports/benchmarks/`. Token usage and latency are recorded when "
                "the API returns them. Enter both current input and output token "
                "prices to calculate an optional cost estimate."
            )
            benchmark_suite = gr.Dropdown(
                choices=list(SUITES),
                value="pipeline",
                label="Benchmark suite",
            )
            benchmark_limit = gr.Number(
                value=10,
                minimum=0,
                precision=0,
                label="Case limit (default 10; 0 = all cases)",
                info=(
                    "MedAESQA makes one Verifier call per selected answer plus "
                    "one Extractor call per represented question."
                ),
            )
            with gr.Row():
                input_token_price = gr.Number(
                    value=None,
                    minimum=0,
                    label="Optional input price (USD / 1M tokens)",
                )
                output_token_price = gr.Number(
                    value=None,
                    minimum=0,
                    label="Optional output price (USD / 1M tokens)",
                )
            run_benchmark = gr.Button("Run benchmark", variant="primary")
            benchmark_status = gr.Markdown("No benchmark has been run in this session.")
            benchmark_metadata = gr.JSON(label="Run and dataset metadata")
            benchmark_summary = gr.JSON(label="Benchmark scorecard")
            benchmark_plot = gr.Plot(label="Metrics and paired comparisons")
            confusion_plot = gr.Plot(label="Verifier confusion matrix")
            benchmark_cases = gr.Dataframe(
                headers=BENCHMARK_CASE_HEADERS,
                interactive=False,
                label="Per-case results",
                wrap=True,
            )
            benchmark_report_file = gr.File(label="Download saved JSON report")
            with gr.Accordion("Full benchmark report and per-case results", open=False):
                benchmark_report = gr.JSON(label="Full report")
            run_benchmark.click(
                fn=run_benchmark_suite,
                inputs=[
                    benchmark_suite,
                    benchmark_limit,
                    input_token_price,
                    output_token_price,
                ],
                outputs=[
                    benchmark_status,
                    benchmark_metadata,
                    benchmark_summary,
                    benchmark_plot,
                    confusion_plot,
                    benchmark_cases,
                    benchmark_report,
                    benchmark_report_file,
                ],
            )
    return demo


if __name__ == "__main__":
    create_demo().launch(server_name="127.0.0.1", inbrowser=True)
