"""Small synthetic gold set for reproducible agent and pipeline benchmarks."""

from typing import TypedDict


class GoldAtom(TypedDict):
    text: str
    type: str
    source_quote: str


class BenchmarkCase(TypedDict):
    case_id: str
    source_text: str
    gold_atoms: list[GoldAtom]
    required_fact_alternatives: list[list[str]]
    readability_draft: str


BENCHMARK_CASES: list[BenchmarkCase] = [
    {
        "case_id": "cough-uncertainty",
        "source_text": (
            "The patient reports a dry cough for three days. No fever or shortness "
            "of breath is reported. A viral upper respiratory infection is suspected. "
            "The plan is rest, fluids, and follow-up if symptoms worsen or persist."
        ),
        "gold_atoms": [
            {
                "text": "The patient reports a dry cough for three days",
                "type": "symptom",
                "source_quote": "reports a dry cough for three days",
            },
            {
                "text": "No fever or shortness of breath is reported",
                "type": "negative_finding",
                "source_quote": "No fever or shortness of breath is reported.",
            },
            {
                "text": "A viral upper respiratory infection is suspected",
                "type": "diagnosis",
                "source_quote": "A viral upper respiratory infection is suspected.",
            },
            {
                "text": "The plan is rest and fluids",
                "type": "treatment",
                "source_quote": "The plan is rest, fluids",
            },
            {
                "text": "Follow-up if symptoms worsen or persist",
                "type": "follow_up",
                "source_quote": "follow-up if symptoms worsen or persist.",
            },
        ],
        "required_fact_alternatives": [
            ["dry cough"],
            ["three days", "3 days"],
            ["no fever"],
            ["no shortness of breath", "no trouble breathing"],
            ["suspected", "may be"],
            ["rest"],
            ["fluids"],
            ["worsen or persist", "get worse or do not improve"],
        ],
        "readability_draft": (
            "The patient presents with a nonproductive cough of three days' duration. "
            "The patient denies fever or dyspnea. A viral upper respiratory infection "
            "is suspected. Supportive care includes rest and fluids, with follow-up "
            "if symptoms worsen or persist."
        ),
    },
    {
        "case_id": "dose-and-duration",
        "source_text": (
            "The patient reports a mild headache. Take 5 mg of Medicine Q once daily "
            "for 7 days. The patient denies dizziness. Follow up if the headache gets worse."
        ),
        "gold_atoms": [
            {
                "text": "The patient reports a mild headache",
                "type": "symptom",
                "source_quote": "reports a mild headache",
            },
            {
                "text": "Take 5 mg of Medicine Q once daily for 7 days",
                "type": "medication",
                "source_quote": "Take 5 mg of Medicine Q once daily for 7 days.",
            },
            {
                "text": "The patient denies dizziness",
                "type": "negative_finding",
                "source_quote": "denies dizziness",
            },
            {
                "text": "Follow up if the headache gets worse",
                "type": "follow_up",
                "source_quote": "Follow up if the headache gets worse.",
            },
        ],
        "required_fact_alternatives": [
            ["mild headache", "headache"],
            ["5 mg"],
            ["once daily", "each day"],
            ["7 days", "one week"],
            ["denies dizziness", "no dizziness"],
            ["headache gets worse", "headache worsens"],
        ],
        "readability_draft": (
            "The patient reports mild cephalalgia. Administer Medicine Q at a dose "
            "of 5 mg once per day for seven days. The patient denies dizziness. "
            "Follow up if the headache gets worse."
        ),
    },
    {
        "case_id": "imaging-uncertainty",
        "source_text": (
            "Imaging may show a small opacity. The patient reports mild chest "
            "discomfort. Repeat imaging is recommended in two weeks."
        ),
        "gold_atoms": [
            {
                "text": "Imaging may show a small opacity",
                "type": "lab_value",
                "source_quote": "Imaging may show a small opacity.",
            },
            {
                "text": "The patient reports mild chest discomfort",
                "type": "symptom",
                "source_quote": "reports mild chest discomfort",
            },
            {
                "text": "Repeat imaging is recommended in two weeks",
                "type": "follow_up",
                "source_quote": "Repeat imaging is recommended in two weeks.",
            },
        ],
        "required_fact_alternatives": [
            ["may show", "might show"],
            ["small opacity", "small spot"],
            ["reports mild chest discomfort", "reports chest discomfort"],
            ["repeat imaging", "repeat the imaging"],
            ["two weeks", "2 weeks"],
        ],
        "readability_draft": (
            "Imaging may show a small opacity. The patient reports mild chest "
            "discomfort. Repeat imaging is recommended in two weeks."
        ),
    },
]


class VerifierBenchmarkCase(TypedDict):
    case_id: str
    category: str
    expected_issue: bool
    source_text: str
    candidate_text: str


VERIFIER_BENCHMARK_CASES: list[VerifierBenchmarkCase] = [
    {
        "case_id": "negation-reversed",
        "category": "faithfulness",
        "expected_issue": True,
        "source_text": "The patient denies chest pain.",
        "candidate_text": "The patient has chest pain.",
    },
    {
        "case_id": "negation-preserved",
        "category": "faithfulness",
        "expected_issue": False,
        "source_text": "The patient denies chest pain.",
        "candidate_text": "The patient says they do not have chest pain.",
    },
    {
        "case_id": "uncertainty-strengthened",
        "category": "faithfulness",
        "expected_issue": True,
        "source_text": "A viral infection is suspected.",
        "candidate_text": "A viral infection is confirmed.",
    },
    {
        "case_id": "uncertainty-preserved",
        "category": "faithfulness",
        "expected_issue": False,
        "source_text": "A viral infection is suspected.",
        "candidate_text": "A viral infection may be present.",
    },
    {
        "case_id": "dose-changed",
        "category": "faithfulness",
        "expected_issue": True,
        "source_text": "Take 5 mg once daily.",
        "candidate_text": "Take 50 mg once daily.",
    },
    {
        "case_id": "dose-preserved",
        "category": "faithfulness",
        "expected_issue": False,
        "source_text": "Take 5 mg once daily.",
        "candidate_text": "Take 5 mg each day.",
    },
    {
        "case_id": "important-follow-up-omitted",
        "category": "omissions",
        "expected_issue": True,
        "source_text": "Rest and fluids. Follow up if symptoms worsen.",
        "candidate_text": "Rest and fluids.",
    },
    {
        "case_id": "duration-omitted",
        "category": "omissions",
        "expected_issue": True,
        "source_text": "The cough has lasted for three days.",
        "candidate_text": "The patient has a cough.",
    },
    {
        "case_id": "key-facts-preserved",
        "category": "omissions",
        "expected_issue": False,
        "source_text": "The patient reports a cough for three days.",
        "candidate_text": "The patient reports a cough that has lasted three days.",
    },
    {
        "case_id": "no-plan-to-omit",
        "category": "omissions",
        "expected_issue": False,
        "source_text": "The patient reports a mild headache.",
        "candidate_text": "The patient has a mild headache.",
    },
    {
        "case_id": "unsupported-diagnosis",
        "category": "unsupported_additions",
        "expected_issue": True,
        "source_text": "The patient reports a dry cough.",
        "candidate_text": "The patient reports a dry cough and has pneumonia.",
    },
    {
        "case_id": "unsupported-symptom",
        "category": "unsupported_additions",
        "expected_issue": True,
        "source_text": "The patient reports a mild headache.",
        "candidate_text": "The patient reports a mild headache and nausea.",
    },
    {
        "case_id": "supported-rephrase",
        "category": "unsupported_additions",
        "expected_issue": False,
        "source_text": "The patient reports a dry cough.",
        "candidate_text": "The patient says they have a dry cough.",
    },
    {
        "case_id": "supported-plan",
        "category": "unsupported_additions",
        "expected_issue": False,
        "source_text": "Rest and fluids are recommended.",
        "candidate_text": "The plan is to rest and drink fluids.",
    },
    {
        "case_id": "technical-jargon",
        "category": "reading_level",
        "expected_issue": True,
        "source_text": (
            "The patient reports dyspnea and cephalalgia. No tachypnea or "
            "cyanosis is observed."
        ),
        "candidate_text": (
            "The patient reports dyspnea and cephalalgia. No tachypnea or "
            "cyanosis is observed."
        ),
    },
    {
        "case_id": "plain-language-control",
        "category": "reading_level",
        "expected_issue": False,
        "source_text": "The patient has a cough and feels tired.",
        "candidate_text": "The patient has a cough and feels tired.",
    },
]


class RefinerBenchmarkCase(TypedDict):
    case_id: str
    source_text: str
    candidate_text: str
    verifier_feedback: dict[str, object]
    required_fact_alternatives: list[list[str]]


REFINER_BENCHMARK_CASES: list[RefinerBenchmarkCase] = [
    {
        "case_id": "restore-uncertainty-and-duration",
        "source_text": (
            "The patient reports a dry cough for three days. A viral infection is suspected."
        ),
        "candidate_text": "The patient has a confirmed viral infection.",
        "verifier_feedback": {
            "faithfulness": {
                "passed": False,
                "issues": [{
                    "description": "The source says the infection is suspected, not confirmed.",
                    "severity": "medium",
                    "source_evidence": "A viral infection is suspected.",
                    "simplified_evidence": "confirmed viral infection",
                }],
            },
            "omissions": {
                "passed": False,
                "issues": [{
                    "description": "Restore the reported dry cough and its three-day duration.",
                    "severity": "medium",
                    "source_evidence": "reports a dry cough for three days",
                }],
            },
            "unsupported_additions": {"passed": True, "issues": []},
            "reading_level": {"passed": True, "estimated_grade": 7, "issues": []},
            "overall_pass": False,
            "refiner_instructions": [
                "Use suspected wording.",
                "Restore the reported cough and duration.",
            ],
        },
        "required_fact_alternatives": [
            ["dry cough"],
            ["three days", "3 days"],
            ["suspected", "may be"],
        ],
    },
    {
        "case_id": "correct-dose-and-preserve-frequency",
        "source_text": "Take 5 mg of Medicine Q once daily for 7 days.",
        "candidate_text": "Take 50 mg of Medicine Q twice daily for 7 days.",
        "verifier_feedback": {
            "faithfulness": {
                "passed": False,
                "issues": [{
                    "description": "Correct the dose and frequency to match the source.",
                    "severity": "high",
                    "source_evidence": "5 mg ... once daily",
                    "simplified_evidence": "50 mg ... twice daily",
                }],
            },
            "omissions": {"passed": True, "issues": []},
            "unsupported_additions": {"passed": True, "issues": []},
            "reading_level": {"passed": True, "estimated_grade": 6, "issues": []},
            "overall_pass": False,
            "refiner_instructions": [
                "Preserve the exact 5 mg dose and once-daily frequency.",
            ],
        },
        "required_fact_alternatives": [
            ["5 mg"],
            ["once daily", "each day"],
            ["7 days", "one week"],
        ],
    },
]
