import asyncio
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agents.ui import (
    build_case_from_ui,
    build_benchmark_case_rows,
    build_benchmark_figures,
    create_demo,
    load_dataset_examples,
    load_selected_dataset_case,
    run_benchmark_suite,
    run_full_ui_workflow,
)


class UserInterfaceTests(unittest.TestCase):
    def test_builds_pipeline_case_from_note_and_manual_facts(self):
        case = build_case_from_ui(
            "The patient reports a cough for three days.",
            "cough for three days\nreports a cough",
            7,
        )

        self.assertEqual(case.target_grade, 7)
        self.assertEqual(len(case.atoms), 2)
        self.assertEqual(case.protected_facts[0], "cough for three days")

    def test_rejects_protected_fact_not_in_source(self):
        with self.assertRaisesRegex(ValueError, "source_quote"):
            build_case_from_ui(
                "The patient reports a cough.",
                "has pneumonia",
                8,
            )

    def test_loads_long_local_dataset_examples_into_source(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            with (data_dir / "mtsamples_baseline_outputs.csv").open(
                "w",
                encoding="utf-8",
                newline="",
            ) as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=["sample_name", "transcription"],
                )
                writer.writeheader()
                writer.writerow({
                    "sample_name": "Long note",
                    "transcription": "Clinical note. " * 250,
                })
            (data_dir / "medaesqa_v1.json").write_text(
                json.dumps([
                    {
                        "question_id": "test-1",
                        "question": "What is the condition?",
                        "expert_curated_answer": "Detailed expert answer. " * 100,
                    }
                ]),
                encoding="utf-8",
            )

            examples = load_dataset_examples(data_dir, limit_per_dataset=1)

        self.assertEqual(len(examples), 2)
        mtsamples_label = next(
            label for label in examples if label.startswith("MTSamples |")
        )
        self.assertIn("words", mtsamples_label)
        source_text, protected_facts = load_selected_dataset_case(
            mtsamples_label,
            examples,
        )
        self.assertGreater(len(source_text), 3000)
        self.assertEqual(protected_facts, "")

    def test_rejects_unknown_dataset_selection(self):
        with self.assertRaisesRegex(ValueError, "available local dataset"):
            load_selected_dataset_case("unknown sample", {})

    def test_full_workflow_runs_until_verification_finishes(self):
        calls = []

        async def fake_run_agent_stage(
            stage,
            *args,
            use_retrieval,
        ):
            self.assertFalse(use_retrieval)
            self.assertEqual(args[0], "A synthetic source note.")
            self.assertEqual(args[1], ["one protected fact"])
            self.assertEqual(args[2], 8)
            state = args[3]
            calls.append(stage)
            state = dict(state)
            state["history"] = [
                *state.get("history", []),
                {"agent": stage, "metrics": {"stage": stage}},
            ]
            next_stages = {
                "Extractor": "Simplifier",
                "Simplifier": "Readability",
                "Readability": "Verifier",
                "Refiner": "Verifier",
            }
            state["candidate"] = "Final patient-friendly explanation."
            if stage == "Verifier":
                verifier_runs = state.get("verifier_runs", 0) + 1
                state["verifier_runs"] = verifier_runs
                passed = verifier_runs > 1
                state["next_stage"] = "Refiner" if not passed else None
                state["verifier_feedback"] = {"overall_pass": passed}
                if passed:
                    state["acceptance"] = {
                        "review_status": "human_review_required"
                    }
            else:
                state["next_stage"] = next_stages[stage]
            return state, state["history"][-1]

        with patch("agents.ui.run_agent_stage", side_effect=fake_run_agent_stage):
            result = asyncio.run(
                run_full_ui_workflow(
                    "A synthetic source note.",
                    "one protected fact",
                    8,
                    False,
                )
            )

        state, status, final_text, review, latest, metrics, history = result
        self.assertEqual(
            calls,
            [
                "Extractor",
                "Simplifier",
                "Readability",
                "Verifier",
                "Refiner",
                "Verifier",
            ],
        )
        self.assertEqual(final_text, state["candidate"])
        self.assertIn("Human review is required", status)
        self.assertEqual(review, state["acceptance"])
        if not isinstance(latest, dict):
            self.fail("Full workflow should return its final Verifier result.")
        self.assertEqual(latest["agent"], "Verifier")
        self.assertEqual(metrics, latest["metrics"])
        self.assertEqual(len(history), 6)

    def test_benchmark_callback_saves_full_report(self):
        report = {
            "suite": "extractor",
            "cases": [{
                "case_id": "synthetic-1",
                "metrics": {"exact_text_f1": 1.0},
                "_usage_metadata": {
                    "model": "test",
                    "duration_seconds": 0.1,
                    "prompt_token_count": 100,
                    "output_token_count": 20,
                    "total_token_count": 120,
                },
            }],
            "summary": {"mean_exact_text_f1": 1.0},
            "usage_summary": {
                "total_prompt_tokens": 1_000,
                "total_output_tokens": 500,
                "token_usage_complete": True,
            },
        }

        async def fake_run_suite(suite, limit):
            self.assertEqual(suite, "extractor")
            self.assertEqual(limit, 1)
            return report

        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch("agents.ui.run_suite", side_effect=fake_run_suite),
                patch("agents.ui.REPORT_DIR", Path(temp_dir)),
            ):
                (
                    status,
                    metadata,
                    summary,
                    main_plot,
                    confusion_plot,
                    case_rows,
                    full_report,
                    report_path,
                ) = asyncio.run(
                    run_benchmark_suite("extractor", 1, 2, 10)
                )

            self.assertTrue(Path(report_path).is_file())
            self.assertEqual(json.loads(Path(report_path).read_text()), report)

        self.assertIn("synthetic engineering cases", status)
        self.assertEqual(metadata["suite"], "extractor")
        self.assertEqual(summary, report["summary"])
        self.assertIsNotNone(main_plot)
        self.assertIsNone(confusion_plot)
        self.assertEqual(case_rows[0][0], "synthetic-1")
        self.assertEqual(full_report, report)
        self.assertEqual(report["usage_summary"]["estimated_cost_usd"], 0.007)
        self.assertEqual(case_rows[0][-1], 0.0004)

    def test_medaesqa_benchmark_views_show_labels_and_confusion_matrix(self):
        report = {
            "scores": {
                "overall": {
                    "accuracy": 0.75,
                    "precision": 0.5,
                    "recall": 1.0,
                    "f1": 2 / 3,
                    "cohen_kappa": 0.5,
                },
                "confusion_matrix": {
                    "labels": ["issue", "no_issue"],
                    "rows_actual_columns_predicted": [[1, 0], [1, 2]],
                },
            },
            "cases": [{
                "case_id": "q116-M2",
                "candidate_model_id": "M2",
                "category": "faithfulness",
                "expected_issue": True,
                "detected_issue": True,
            }],
            "extractor_questions": [{
                "case_id": "q116-expert-nuggets",
                "metrics": {"exact_match_precision": 0.5},
            }],
        }

        rows = build_benchmark_case_rows("medaesqa", report)
        metrics_plot, confusion_plot = build_benchmark_figures("medaesqa", report)

        self.assertEqual(rows[0][0:4], ["q116-M2", "M2", "", "faithfulness"])
        self.assertEqual(rows[0][4:6], [True, True])
        self.assertEqual(rows[1][2], "Extractor vs human nuggets")
        self.assertIsNotNone(metrics_plot)
        self.assertIsNotNone(confusion_plot)

    def test_creates_gradio_app(self):
        app = create_demo()

        try:
            config = app.get_config_file()
            self.assertGreater(len(config["components"]), 0)
            self.assertTrue(
                any(
                    component.get("props", {}).get("label")
                    == (
                        "Stage measurements "
                        "(automatic signals; not clinical validation)"
                    )
                    for component in config["components"]
                )
            )
            config_text = repr(config)
            self.assertIn("Benchmarks", config_text)
            self.assertIn("MedAESQA", config_text)
            self.assertIn("Verifier confusion matrix", config_text)
            self.assertIn("Per-case results", config_text)
            self.assertIn("Run full workflow", config_text)
            self.assertIn("Run benchmark", config_text)
            component_labels = [
                component.get("props", {}).get("value")
                for component in config["components"]
            ]
            self.assertIn("Run full workflow", component_labels)
        finally:
            app.close(verbose=False)


if __name__ == "__main__":
    unittest.main()
