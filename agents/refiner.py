from google.adk.agents import LlmAgent

MODEL = "gemini-3.8-flash"

REFINER_INSTRUCTION = """
Original medical text:
{original_text}

Current simplified explanation:
{simplified_text}

Verifier feedback:
{verifier_feedback}


If overall_pass is true, return the simplified text unchanged.

Otherwise:
- Correct inaccuracies identified in faithfulness.
- Restore important information identified in omissions.
- Remove claims identified in unsupported_additions.
- Improve readability based on reading_level and any identified readability issues.
- Follow refiner_instructions when supported by the original text.

The original medical text is the authoritative source
for patient-specific facts.

Treat the current simplified explanation as a draft to edit,
not an invitation to write a new explanation.

Make minimal corrections and preserve accurate wording.

For readability:
- Aim for an eighth-grade reading level or below.
- Replace unnecessarily complex medical terms with simpler words when possible.
- Briefly explain medical terms that must be retained, without adding unsupported information.
- Shorten overly long or complicated sentences.
- Prefer clear, direct sentences and familiar vocabulary.
- Preserve the meaning, clinical accuracy, and important details of the original explanation.
- Do not make unnecessary stylistic changes to text that is already clear.

Make only the changes necessary to address the verifier's
identified issues or readability problems. Preserve all other
accurate and understandable content.

Do not add background information or explanations unless
they are necessary to correct an identified issue and are
supported by the original medical text.

Never add unsupported medical information.

Prioritize clinical faithfulness and completeness over
simplifying language. If a medical detail cannot be simplified
without changing its meaning, preserve the detail.

Output only the corrected explanation.

"""

refiner = LlmAgent(
    name="Refiner",
    model=MODEL,
    instruction=REFINER_INSTRUCTION,
    output_key="simplified_text",
)