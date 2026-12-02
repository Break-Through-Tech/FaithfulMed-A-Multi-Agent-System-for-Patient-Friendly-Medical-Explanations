import asyncio
import unittest
from unittest.mock import patch

from agents.benchmark_cases import BENCHMARK_CASES
from agents.run_benchmarks import (
    ABLATION_VARIANTS,
    _base_report,
    _run_ablation_variant,
    _run_medaesqa,
)


class AblationBenchmarkTests(unittest.TestCase):
    def test_leave_one_agent_out_variants_skip_only_the_selected_stage(self):
        case = BENCHMARK_CASES[0]
        stage_calls = []

        async def fake_execute_agent(_agent, _state, _prompt):
            return {"draft": case["source_text"]}

        async def fake_run_agent_stage(
            stage,
            _source_text,
            _protected_facts,
            _target_grade,
            previous_state,
            *,
            use_retrieval,
        ):
            self.assertFalse(use_retrieval)
            stage_calls.append(stage)
            state = dict(previous_state)
            history = list(state.get("history", []))
            result = {"agent": stage, "metrics": {}}
            history.append(result)
            state["history"] = history
            if stage == "Extractor":
                state.setdefault("case", {"source_text": case["source_text"]})
                state["next_stage"] = "Simplifier"
            elif stage == "Simplifier":
                state["draft"] = case["source_text"]
                state["next_stage"] = "Readability"
            elif stage == "Readability":
                state["candidate"] = state["draft"]
                state["next_stage"] = "Verifier"
            elif stage == "Verifier":
                verifier_runs = state.get("verifier_runs", 0) + 1
                state["verifier_runs"] = verifier_runs
                passed = verifier_runs > 1
                state["verifier_feedback"] = {"overall_pass": passed}
                state["next_stage"] = "Refiner" if not passed else None
            elif stage == "Refiner":
                state["next_stage"] = "Verifier"
            return state, result

        async def run_variants():
            results = {}
            for variant in ABLATION_VARIANTS:
                stage_calls.clear()
                with (
                    patch(
                        "agents.run_benchmarks.execute_agent",
                        side_effect=fake_execute_agent,
                    ),
                    patch(
                        "agents.run_benchmarks.run_agent_stage",
                        side_effect=fake_run_agent_stage,
                    ),
                ):
                    results[variant] = await _run_ablation_variant(case, variant)
                results[variant]["observed_stages"] = list(stage_calls)
            return results

        results = asyncio.run(run_variants())
        self.assertEqual(
            results["full_pipeline"]["observed_stages"],
            ["Extractor", "Simplifier", "Readability", "Verifier", "Refiner", "Verifier"],
        )
        self.assertNotIn(
            "Extractor",
            results["without_extractor"]["observed_stages"],
        )
        self.assertNotIn(
            "Simplifier",
            results["without_simplifier"]["observed_stages"],
        )
        self.assertNotIn(
            "Readability",
            results["without_readability"]["observed_stages"],
        )
        self.assertNotIn(
            "Verifier",
            results["without_verifier"]["observed_stages"],
        )
        self.assertNotIn(
            "Refiner",
            results["without_refiner"]["observed_stages"],
        )
        self.assertTrue(all(result["output"] for result in results.values()))


class MedAESQABenchmarkTests(unittest.TestCase):
    def test_runs_human_labeled_verifier_and_nugget_extractor_cases(self):
        question = {
            "question_id": "116",
            "question": "Question text",
            "expert_answer": "The expert answer contains a fact.",
            "gold_nuggets": ["The expert answer contains a fact."],
        }
        answers = [
            {
                "case_id": "q116-M1",
                "question_id": "116",
                "model_id": "M1",
                "expert_answer": question["expert_answer"],
                "answer": "Accurate machine answer.",
                "expected_issue": False,
            },
            {
                "case_id": "q116-M2",
                "question_id": "116",
                "model_id": "M2",
                "expert_answer": question["expert_answer"],
                "answer": "Inaccurate machine answer.",
                "expected_issue": True,
            },
        ]

        async def fake_execute_agent(agent, _state, _prompt):
            if agent.name == "extractor_agent":
                return {
                    "extractor_output": {
                        "atoms": [{"text": question["gold_nuggets"][0]}]
                    },
                    "_usage_metadata": {
                        "model": "test",
                        "duration_seconds": 0.1,
                        "prompt_token_count": 10,
                        "output_token_count": 2,
                        "total_token_count": 12,
                    },
                }
            return {
                "verifier_feedback": {
                    "faithfulness": {"passed": True, "issues": []},
                    "omissions": {"passed": True, "issues": []},
                    "unsupported_additions": {"passed": True, "issues": []},
                    "reading_level": {
                        "passed": True,
                        "estimated_grade": 7,
                        "issues": [],
                    },
                    "overall_pass": True,
                    "refiner_instructions": [],
                },
                "_usage_metadata": {
                    "model": "test",
                    "duration_seconds": 0.1,
                    "prompt_token_count": 10,
                    "output_token_count": 2,
                    "total_token_count": 12,
                },
            }

        async def run():
            with (
                patch(
                    "agents.run_benchmarks.load_frozen_medaesqa",
                    return_value=([question], answers, "frozen-hash"),
                ),
                patch(
                    "agents.run_benchmarks.select_balanced_answers",
                    return_value=answers,
                ),
                patch(
                    "agents.run_benchmarks.execute_agent",
                    side_effect=fake_execute_agent,
                ),
            ):
                return await _run_medaesqa(2, _base_report("medaesqa"))

        report = asyncio.run(run())
        self.assertEqual(report["source_dataset_sha256"], "frozen-hash")
        self.assertEqual(report["scores"]["case_count"], 2)
        self.assertEqual(
            report["scores"]["confusion_matrix"]["rows_actual_columns_predicted"],
            [[0, 1], [0, 1]],
        )
        self.assertEqual(
            report["extractor_summary"]["mean_exact_match_recall"],
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
