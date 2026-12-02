import unittest

from agents.medaesqa_eval import load_frozen_medaesqa, select_balanced_answers


class MedAESQAEvaluationTests(unittest.TestCase):
    def test_selects_repeatable_balanced_cases_across_questions(self):
        answers = [
            {
                "case_id": f"q{question_id}-{model_id}",
                "question_id": str(question_id),
                "model_id": model_id,
                "expected_issue": expected_issue,
            }
            for question_id in ("116", "117", "118")
            for model_id, expected_issue in (
                ("M1", False),
                ("M2", True),
                ("M3", False),
                ("M4", True),
            )
        ]

        selected = select_balanced_answers(answers, 4)

        self.assertEqual(
            [answer["case_id"] for answer in selected],
            ["q116-M1", "q116-M2", "q117-M1", "q117-M2"],
        )
        self.assertEqual(
            select_balanced_answers(answers, 4),
            selected,
        )
        self.assertEqual(sum(answer["expected_issue"] for answer in selected), 2)
        self.assertEqual(len(selected), 4)

    def test_rejects_non_positive_limited_sample(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            select_balanced_answers([], 0)

    def test_real_twenty_case_sample_has_even_labels(self):
        _, answers, _ = load_frozen_medaesqa()

        selected = select_balanced_answers(answers, 20)

        self.assertEqual(len(selected), 20)
        self.assertEqual(sum(answer["expected_issue"] for answer in selected), 10)

    def test_rejects_limit_larger_than_frozen_set(self):
        with self.assertRaisesRegex(ValueError, "exceeds"):
            select_balanced_answers([{"expected_issue": False}], 2)


if __name__ == "__main__":
    unittest.main()
