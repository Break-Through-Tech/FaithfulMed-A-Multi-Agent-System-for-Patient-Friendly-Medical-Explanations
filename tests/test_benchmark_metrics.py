import unittest

from agents.benchmark_cases import (
    BENCHMARK_CASES,
    REFINER_BENCHMARK_CASES,
    VERIFIER_BENCHMARK_CASES,
)
from agents.benchmark_metrics import (
    score_binary_cases,
    score_extraction,
    score_nugget_extraction,
    score_text,
)
from agents.extractor_agent import ALLOWED_TYPES, validate_extractor_output


class BenchmarkMetricsTests(unittest.TestCase):
    def test_synthetic_extractor_gold_quotes_validate(self):
        for case in BENCHMARK_CASES:
            present_types = {atom["type"] for atom in case["gold_atoms"]}
            result = validate_extractor_output(
                {
                    "atoms": case["gold_atoms"],
                    "not_found_types": sorted(ALLOWED_TYPES - present_types),
                },
                case["source_text"],
            )
            self.assertEqual(len(result.atoms), len(case["gold_atoms"]))

    def test_extraction_scores_are_one_to_one_and_report_duplicates(self):
        gold = [
            {"text": "The patient reports cough", "type": "symptom"},
            {"text": "No fever is reported", "type": "negative_finding"},
        ]
        predicted = [
            {
                "text": "The patient reports cough",
                "type": "symptom",
                "source_quote": "reports cough",
            },
            {
                "text": "The patient reports cough",
                "type": "symptom",
                "source_quote": "reports cough",
            },
            {
                "text": "No fever is reported",
                "type": "symptom",
                "source_quote": "No fever is reported",
            },
        ]

        result = score_extraction(
            gold,
            predicted,
            "The patient reports cough. No fever is reported.",
        )

        self.assertAlmostEqual(result["exact_text_precision"], 2 / 3)
        self.assertEqual(result["exact_text_recall"], 1.0)
        self.assertEqual(result["duplicate_text_count"], 1)
        self.assertEqual(result["category_accuracy_on_exact_matches"], 0.5)
        self.assertEqual(result["quote_support_rate"], 1.0)

    def test_text_scores_required_facts_and_readability_separately(self):
        result = score_text(
            "The patient reports a cough for three days. No fever is reported.",
            [["dry cough", "cough"], ["three days"], ["no fever"], ["suspected"]],
        )

        self.assertEqual(result["required_fact_coverage"], 0.75)
        self.assertIn("flesch_kincaid_grade", result["readability"])
        self.assertIsInstance(result["meets_grade_target"], bool)

    def test_binary_verifier_metrics_include_kappa_and_category_breakdown(self):
        results = score_binary_cases([
            {
                "category": "faithfulness",
                "expected_issue": True,
                "detected_issue": True,
            },
            {
                "category": "faithfulness",
                "expected_issue": False,
                "detected_issue": False,
            },
            {
                "category": "omissions",
                "expected_issue": True,
                "detected_issue": False,
            },
            {
                "category": "omissions",
                "expected_issue": False,
                "detected_issue": True,
            },
        ])

        self.assertEqual(results["overall"]["accuracy"], 0.5)
        self.assertEqual(results["overall"]["cohen_kappa"], 0.0)
        self.assertEqual(results["overall"]["false_positive"], 1)
        self.assertEqual(results["overall"]["false_negative"], 1)
        self.assertIn("faithfulness", results["by_category"])
        self.assertEqual(
            results["confusion_matrix"]["rows_actual_columns_predicted"],
            [[1, 1], [1, 1]],
        )

    def test_nugget_extraction_scores_exact_facts_without_fake_categories(self):
        result = score_nugget_extraction(
            ["No fever is reported", "Cough began three days ago"],
            [
                {"text": "No fever is reported"},
                {"text": "No fever is reported"},
                {"text": "Cough began three days ago"},
            ],
        )

        self.assertEqual(result["exact_match_precision"], 2 / 3)
        self.assertEqual(result["exact_match_recall"], 1.0)
        self.assertEqual(result["duplicate_text_count"], 1)

    def test_benchmark_suite_has_positive_controls_and_refiner_cases(self):
        self.assertGreaterEqual(len(BENCHMARK_CASES), 3)
        self.assertTrue(any(case["expected_issue"] for case in VERIFIER_BENCHMARK_CASES))
        self.assertTrue(any(not case["expected_issue"] for case in VERIFIER_BENCHMARK_CASES))
        self.assertGreaterEqual(len(REFINER_BENCHMARK_CASES), 2)


if __name__ == "__main__":
    unittest.main()
