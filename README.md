# FaithfulMed: A Multi-Agent System for Faithful, Patient-Friendly Medical Explanations

### 👥 **Team Members**

**Example:**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Aanchal Puri     | @aanchalpuri  | Developed the vector retrieval index using Gemini embeddings and ChromaDB (RAG pipeline) over the MedlinePlus glossary and health guidelines  |
| Arshiya Salehi   | @arshiya-salehi | Developing the UI and connecting the agent to work with each other, and also worked on Synthia data generation. |
| Rudra Patel      | @rudra-045    | Added refusal detection and aggregate scoring to the shared evaluation harness; integrated and evaluated the 50 single-agent Gemini baseline outputs. |
| Jia Panjwani     | @jiap6        | .... |
| Aliaa Mahgoub    | @AliaaMahgoub | Performed MedlinePlus exploratory data analysis, contributed to vector retrieval index with Aanchal, developed and tested extractor agent|
| Shayna Jain      | @shaynajain   | Created medaesqa_eda.ipynb; developed mtsamples_baseline.ipynb, including dataset curation and single-agent Gemini baseline generation. |
| Lauren Cullari   | @lcullari     | Did an exploratory data analysis on MedAESQA, curated the ~50 sample dataset for the single-agent baseline using MTSamples with Shayna. |

---

## 🎯 **Project Highlights**

**Example:**

- Developed a machine learning model using `[model type/technique]` to address `[challenge project task]`.
- Achieved `[key metric or result]`, demonstrating `[value or impact]` for `[host company]`.
- Generated actionable insights to inform business decisions at `[host company or stakeholders]`.
- Implemented `[specific methodology]` to address industry constraints or expectations.

---

## 👩🏽‍💻 **Setup and Installation**

**Provide step-by-step instructions so someone else can run your code and reproduce your results. Depending on your setup, include:**

* How to clone the repository
* How to install dependencies
* How to set up the environment
* How to access the dataset(s)
* How to run the notebook or scripts

### Agent pipeline and local UI

The agents call Gemini directly through `google-genai`; orchestration and
handoffs are managed by the project code rather than an agent framework. The
shared `PipelineCase` validates Extractor atoms and adapts them for the
Simplifier, Readability, Verifier, and Refiner. See the [Simplifier README](agents/simplifier/README.md)
and [Readability README](agents/readability/README.md) for details.

Install dependencies and run the local workbench from the repository root:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$secureKey = Read-Host -AsSecureString "Gemini API key"
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
$env:FAITHFULMED_MODEL = "gemini-3.5-flash-lite"
.\.venv\Scripts\python.exe -m agents.ui
```

Open the localhost URL printed by Gradio (normally `http://127.0.0.1:7860`).
On **Run explanation**, enter a note or load one of the local examples, set any
critical facts and the reading-grade target, then select **Run full workflow**.
It runs Extractor → Simplifier → Readability → Verifier, adding Refiner and a
new Verifier pass when needed. The final explanation and review checks appear
above the expandable agent trace. Use **Advanced: inspect or run individual
agents** to execute one stage at a time; changing the note or settings in this
mode requires rerunning Extractor. Refinement is capped at two runs.

The local example picker reads up to eight longer records from each supported
file in `data/`: `mtsamples_baseline_outputs.csv` (requires `sample_name` and
`transcription` columns) and `medaesqa_v1.json` (uses
`expert_curated_answer`). These files are local and git-ignored; see
[data/README.md](data/README.md) for dataset details and access. MTSamples
transcriptions are the supported clinical-note examples. MedAESQA entries are
expert answers to health questions, not patient notes; use them only as
illustrative text, not as patient records. Synthea FHIR records are not loaded
by this UI. If no supported files are present, the built-in synthetic note is
available. Loading a record does not send it to Gemini; clicking a workflow
button does.

The **Benchmarks** tab runs the synthetic suites (Extractor, Simplifier,
Readability, Verifier, Refiner, pipeline, and ablations) or the pinned MedAESQA
evaluation. It makes live Gemini calls; set the API key as above. Set **Case
limit** to `0` to run every case, or use a positive number for a smaller run.
The dashboard displays benchmark metadata, scorecards, per-case rows, paired
baseline comparisons, and a Verifier confusion matrix where applicable. The
JSON report is saved under `reports/benchmarks/` and offered for download.

The `medaesqa` suite requires the local `data/medaesqa_v1.json` file to match
the pinned SHA-256 and IDs in `agents/medaesqa_eval.py`. That freezes its 40
questions, 498 expert nuggets, and 1,200 existing yes/no judgments attached to
MedAESQA machine answers. A limited run deterministically samples both label
classes as evenly as the available cases allow; the full run keeps the dataset's
natural label distribution while evaluating all 1,200 answers and extracting
nuggets from the 40 expert answers. Extractor metrics are exact nugget matching; Verifier
metrics include a confusion matrix, precision, recall, F1, accuracy, and
Cohen's kappa against the dataset labels. The verifier task compares a machine
answer with the expert-curated answer. These existing judgments do **not**
rate FaithfulMed-generated clinical-note explanations and are not a substitute
for a project-specific clinician-reviewed test set.
Because MedAESQA texts are sent to Gemini during this suite, run it only when
that data transfer is permitted by your dataset terms and team policy. Try a
small stratified sample first:

```powershell
.\.venv\Scripts\python.exe -m agents.run_benchmarks --suite medaesqa --limit 20
.\.venv\Scripts\python.exe -m agents.run_benchmarks --suite ablations --limit 1
```

The `ablations` suite runs the same synthetic cases through the single-Simplifier
baseline, full pipeline, and leave-one-stage-out variants. It reports paired
required-fact coverage and Flesch-Kincaid grade. The without-Extractor variant
uses gold atoms (teacher forcing); without-Simplifier sends the source directly
to Readability. These design details are included in each report because the
variants are not perfectly symmetric.

The UI's optional cost estimate requires both input and output prices in USD
per million tokens. Enter the current rates for the selected Gemini model.
When usage counts are missing, the UI leaves cost unestimated rather than
assuming zero.

Run metadata records the model, branch/commit, Python version, timestamps,
elapsed time, benchmark version, and dataset/case fingerprint. Gemini token
usage and per-call durations are included when the API returns them. The API
does not provide billing cost in this response; enter both input and output
prices (USD per million tokens) in the UI to calculate a clearly labeled
estimate. Confirm current model pricing and cached-token rules with the provider.
Synthetic results are engineering checks, not clinical validation; phrase-based
fact coverage can miss valid paraphrases.

Dataset examples are read from this machine and are not sent until an agent is
run. If MedlinePlus retrieval is enabled, its query is also sent to Gemini for
embedding. Use synthetic or approved de-identified notes only, and keep the
interface bound to localhost. Every run requires human review; a passing
Verifier is not proof of clinical correctness. The optional MedlinePlus index is
local and not committed; retrieved definitions may help explain terminology
but never establish patient-specific facts.

The Readability output is measured independently using Flesch-Kincaid grade
(the primary <= 8 target), Flesch Reading Ease, SMOG, Coleman-Liau, Automated
Readability Index, Gunning Fog, Dale-Chall, sentence length, and difficult-word
ratio. These are complementary estimates, not guarantees; difficult-word ratio
is not a medical-jargon detector. `assess_candidate` checks protected facts and
keeps a failed rewrite from silently replacing its input.

The expandable **Agent trace and measurements** panel compares each stage's
output with its input where applicable. Extractor shows atom counts, categories,
duplicates, and quote-validation status; Simplifier shows text readability,
length, and retrieval status; Readability and Refiner show before/after
readability and length changes; Verifier shows issue counts by category/severity
and the separate deterministic-check result. Stage duration is measured
locally. These are diagnostic signals, not proof of factual accuracy: quote
validation is not Extractor recall, readability formulas do not assess medical
comprehension, Verifier checks are model judgments, and deterministic checks
are heuristics. Review the source and final output manually. For agent-quality
claims, evaluate the same frozen cases against human-labeled facts and compare
pipeline ablations.

Run the synthetic pipeline or offline tests:

```powershell
.\.venv\Scripts\python.exe -m agents.run_pipeline
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The pipeline and handoff tests use injected fake executors and need no Gemini
key. `python -m agents.evaluate_verifier_cases` runs live synthetic cases and
uses Gemini API quota.

### Technical benchmark suites

The selectable synthetic benchmark runner evaluates each agent independently
and compares the full pipeline against a single-Simplifier baseline. Run one
suite at a time; each performs live Gemini calls and saves a JSON report under
`reports/benchmarks/`:

```powershell
.\.venv\Scripts\python.exe -m agents.run_benchmarks --suite extractor
.\.venv\Scripts\python.exe -m agents.run_benchmarks --suite simplifier
.\.venv\Scripts\python.exe -m agents.run_benchmarks --suite readability
.\.venv\Scripts\python.exe -m agents.run_benchmarks --suite verifier
.\.venv\Scripts\python.exe -m agents.run_benchmarks --suite refiner
.\.venv\Scripts\python.exe -m agents.run_benchmarks --suite pipeline
```

Case-based suites accept `--limit 1` for a smaller initial run. The Verifier
suite includes both issue examples and clean controls; its scorecard reports
precision, recall, F1, accuracy, Cohen's kappa, and per-category results. The
Extractor suite reports strict atom precision/recall/F1, category accuracy,
quote support, and duplicates. Simplifier and Readability report curated key-fact
coverage and reading metrics. Refiner is rechecked by Verifier. The pipeline
suite compares readability and key-fact coverage against the same-model,
single-Simplifier baseline and reports the final automated signals.

These are engineering smoke/calibration benchmarks built from synthetic cases,
not estimates of clinical performance. Exact phrase coverage can miss valid
paraphrases, automated issue checks can disagree with clinicians, and a passing
Verifier is not approval. For research claims, freeze a representative test
set, annotate it independently with qualified human reviewers, adjudicate
disagreements, and report the same cases across model/pipeline variants and
leave-one-agent-out ablations. The offline benchmark metric tests run without
Gemini: `python -m unittest tests.test_benchmark_metrics -v`.

---

## 🏗️ **Project Overview**

**Describe:**

- How this project is connected to the Break Through Tech AI Program
- Your AI Studio host company and the project objective and scope
- The real-world significance of the problem and the potential impact of your work

---

## 📊 **Data Exploration**

**You might consider describing the following (as applicable):**

* The dataset(s) used: origin, format, size, type of data
* Data exploration and preprocessing approaches
* Insights from your Exploratory Data Analysis (EDA)
* Challenges and assumptions when working with the dataset(s)

**Potential visualizations to include:**

* Plots, charts, heatmaps, feature visualizations, sample dataset images

---

## 🧠 **Model Development**

**You might consider describing the following (as applicable):**

* Model(s) used (e.g., CNN with transfer learning, regression models)
* Feature selection and Hyperparameter tuning strategies
* Training setup (e.g., % of data for training/validation, evaluation metric, baseline performance)


---

## 📈 **Results & Key Findings**

**You might consider describing the following (as applicable):**

* Performance metrics (e.g., Accuracy, F1 score, RMSE)
* How your model performed
* Insights from evaluating model fairness

**Potential visualizations to include:**

* Confusion matrix, precision-recall curve, feature importance plot, prediction distribution, outputs from fairness or explainability tools

---

## 🚀 **Next Steps**

**You might consider addressing the following (as applicable):**

* What are some of the limitations of your model?
* What would you do differently with more time/resources?
* What additional datasets or techniques would you explore?

---

## 📝 **License**

Specify how your project can be used by others. Choose an appropriate license and link it here (e.g., MIT, Apache 2.0). Make sure your Challenge Advisor approves of the selected license type. 

**Example:**
This project is licensed under the MIT License.

---

## 📄 **References** (Optional but encouraged)

Cite relevant papers, articles, or resources that supported your project.

---

## 🙏 **Acknowledgements** (Optional but encouraged)

Thank your Challenge Advisor, host company representatives, TA, and others who supported your project.
