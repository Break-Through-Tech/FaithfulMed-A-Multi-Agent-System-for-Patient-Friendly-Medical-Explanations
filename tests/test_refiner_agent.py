import unittest

from agents.model_runner import MODEL
from agents.refiner import refiner

async def main():
    runner = InMemoryRunner(
        agent=refiner,
        app_name="refiner_test"
    )

    session = await runner.session_service.create_session(
    app_name="refiner_test",
    user_id="test_user",



    state = {
        "original_text": (
            "The patient has hypertension and was prescribed "
            "lisinopril 10 mg daily."
        ),
        "simplified_text": (
            "The patient has high blood pressure and was prescribed "
            "lisinopril 10 mg daily."
        ),
        "verifier_feedback": json.dumps({
            "faithfulness": {"passed": True, "issues": []},
            "omissions": {"passed": True, "issues": []},
            "unsupported_additions": {"passed": True, "issues": []},
            "reading_level": {
                "passed": True,
                "estimated_grade": 7,
                "issues": []
            },
            "overall_pass": True,
            "refiner_instructions": []
        })
    }


)
    message = types.Content(
    role="user",
    parts=[
        types.Part(text="Refine the simplified explanation.")
    ]
)

class RefinerAgentTests(unittest.TestCase):
    def test_refiner_has_direct_model_call_contract(self):
        self.assertEqual(refiner.name, "Refiner")
        self.assertEqual(refiner.output_key, "simplified_text")
        self.assertEqual(refiner.model, MODEL)
        self.assertIn("verifier_feedback", refiner.instruction)
        self.assertIsNone(refiner.output_schema)


if __name__ == "__main__":
    unittest.main()
