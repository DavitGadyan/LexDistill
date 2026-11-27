# Legal Intelligence Distillation Lab --- Build Specification

**File:** `build.md`\
**Project:** Legal Intelligence Distillation Lab\
**Target environment:** Ubuntu 24.04 LTS, NVIDIA RTX 4090 Laptop GPU (16
GB VRAM), Intel i9-14900, 128 GB system RAM\
**Primary objective:** Build a reproducible pipeline that uses Claude
frontier models as teachers to create a high-quality legal-domain
dataset, then distills that behavior into a local Qwen student using
supervised fine-tuning (SFT) with QLoRA.

------------------------------------------------------------------------

## 1. Product objective

Build a local legal-domain assistant that can:

1.  Extract and normalize clauses from contracts.
2.  Classify clauses by type.
3.  Identify potentially risky, missing, conflicting, or unusual
    clauses.
4.  Answer questions grounded in supplied legal documents.
5.  Summarize obligations, rights, deadlines, termination provisions,
    liability, indemnities, governing law, and dispute resolution.
6.  Compare two contract versions and explain material changes.
7.  Produce structured outputs with evidence spans and source
    references.
8.  Clearly distinguish document facts, legal interpretation,
    assumptions, and issues requiring qualified legal review.

The project is an ML engineering and research prototype, not a
legal-advice product. It must not claim to replace a lawyer or provide
definitive legal conclusions. It must preserve jurisdictional context
and flag when the applicable law or facts are insufficient.

### Success criterion

Demonstrate that a compact Qwen model fine-tuned on Claude-generated and
independently validated legal examples materially outperforms the same
base Qwen checkpoint on a held-out legal benchmark, while reducing
inference cost and enabling local/private inference.

Do not promise parity with Claude. Measure it.

------------------------------------------------------------------------

## 2. Scope and non-goals

### In scope

-   Claude API-based teacher generation.
-   Configurable teacher model IDs.
-   Legal task taxonomy and synthetic/curated prompt generation.
-   Teacher answer generation with structured output.
-   Dataset validation, deduplication, provenance and quality scoring.
-   SFT/QLoRA student training.
-   Baseline and post-training evaluation.
-   Cost estimation and experiment tracking.
-   Local inference API and a small demo CLI.
-   Reproducible configs, logs, model cards and reports.

### Explicitly out of scope for version 1

-   RLHF, PPO, reward-model training, DPO and online preference
    optimization.
-   Training a foundation model from scratch.
-   Direct teacher/student logit matching. Claude's API does not provide
    the teacher's full token logits in the required form, and
    Claude/Qwen tokenizers are not aligned.
-   Autonomous legal actions, filing, sending notices, or making
    decisions on behalf of users.
-   Ingesting confidential client documents into an external teacher API
    without an explicit, documented data-processing approval.

SFT on teacher-generated demonstrations is the first training stage. It
is commonly called response-based or sequence-level knowledge
distillation. It is not RLHF.

------------------------------------------------------------------------

## 3. Model selection

### Teacher models

Use Anthropic Claude through the official Messages API. The teacher must
be configurable in YAML and selected through an environment variable.

Recommended configuration:

-   Primary high-quality teacher: `claude-opus-5-5`
-   Lower-cost teacher for bulk generation/second-pass tasks:
    `claude-sonnet-5-5`
-   Optional classification/extraction teacher: `claude-haiku-5-5`

Do not hard-code model IDs in source code. Validate the configured model
ID against the current Anthropic documentation before running a large
job. Model availability and pricing can change.

Teacher strategy:

1.  Use Opus for difficult legal reasoning, nuanced risk analysis, and
    gold-standard examples.
2.  Use Sonnet for routine clause extraction, summarization, and broad
    synthetic-data generation where its quality passes validation.
3.  Use Haiku only for inexpensive routing, tagging, or simple
    extraction after validation.
4.  For a small gold set, have Opus generate the answer and a separate
    pass critique it. Where practical, have a second model independently
    solve the same task; do not treat model agreement as legal truth.

### Student models

Default student:

-   `Qwen/Qwen3-4B` or the current official Qwen3 4B instruction-tuned
    checkpoint appropriate for supervised fine-tuning.
-   Confirm the exact repository/checkpoint and chat template before
    implementation.
-   Prefer an Apache-2.0-licensed Qwen3 checkpoint for a project that
    may later be commercialized.

Optional stretch student:

-   `Qwen/Qwen3-8B` using 4-bit QLoRA, gradient checkpointing, short
    initial sequence lengths, and batch size 1.
-   Treat 8B training on 16 GB VRAM as a constrained experiment, not a
    guaranteed configuration. Implement automatic fallback to 4B/shorter
    sequence length if CUDA OOM occurs.

Do not use Qwen2.5-3B without checking its specific license; license
terms vary across older Qwen2.5 sizes. Record the exact model revision,
license, tokenizer revision, and source URL in every experiment.

------------------------------------------------------------------------

## 4. Hardware and runtime constraints

Target machine:

-   Ubuntu 24.04 LTS.
-   NVIDIA RTX 4090 Laptop GPU, 16 GB VRAM.
-   128 GB system RAM.
-   CUDA-capable PyTorch environment.
-   Python 3.11 or 3.12 in a virtual environment.

The GPU is used for student fine-tuning and local inference. Claude
teacher inference runs remotely through the API, so the teacher does not
consume local GPU VRAM.

### VRAM policy

-   Use 4-bit NF4 quantization for QLoRA.
-   Use BF16 compute when supported; otherwise FP16.
-   Enable gradient checkpointing.
-   Start with sequence length 1024; test 2048 only after a stable run.
-   Start with per-device batch size 1 and gradient accumulation 8.
-   Keep CUDA memory headroom; do not assume all 16 GB are available to
    model weights.
-   Log `torch.cuda.max_memory_allocated()` and
    `torch.cuda.max_memory_reserved()`.
-   On OOM, retry in this order: reduce sequence length, reduce batch
    size, enable/confirm gradient checkpointing, reduce LoRA target
    modules, then use the smaller student.

### Environment setup

Create:

``` bash
mkdir -p legal-distillation
cd legal-distillation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install compatible pinned versions of:

-   `torch` (CUDA wheel compatible with installed NVIDIA driver)
-   `transformers`
-   `datasets`
-   `trl`
-   `peft`
-   `accelerate`
-   `bitsandbytes`
-   `anthropic`
-   `pydantic`
-   `jsonschema`
-   `scikit-learn`
-   `evaluate`
-   `rouge-score`
-   `bert-score`
-   `pandas`
-   `numpy`
-   `mlflow`
-   `pytest`
-   `python-dotenv`
-   `fastapi`
-   `uvicorn`

Create a `requirements.txt` with tested, pinned versions. Do not blindly
install latest versions if they break compatibility between
Transformers, TRL, PEFT, and bitsandbytes. Add a startup diagnostic that
reports Python, PyTorch, CUDA, GPU name, VRAM, and package versions.

------------------------------------------------------------------------

## 5. System architecture

``` text
                 LEGAL SOURCES / TASK TEMPLATES
                              |
                              v
                    TASK & PROMPT GENERATOR
                              |
                              v
                 CLAUDE TEACHER ORCHESTRATOR
             Opus / Sonnet / Haiku via Anthropic API
                              |
                              v
                    RAW TEACHER RESPONSES
                              |
                              v
             STRUCTURED PARSING + SCHEMA VALIDATION
                              |
                              v
             QUALITY CONTROL / VERIFICATION LAYER
       citations, evidence spans, rule checks, deduplication,
         jurisdiction checks, PII checks, contradiction flags
                              |
                              v
                  VERSIONED DISTILLATION DATASET
                              |
                              v
                  QWEN STUDENT BASELINE EVALUATION
                              |
                              v
                     QLoRA + SFT TRAINING
                              |
                              v
                 POST-TRAINING EVALUATION
                              |
                              v
                 MODEL / ADAPTER / REPORT EXPORT
                              |
                              v
                  LOCAL INFERENCE API + CLI
```

Important: use a sequential GPU workflow. Teacher generation is
API-based. Do not attempt to load a large teacher and student on the 16
GB GPU at the same time.

------------------------------------------------------------------------

## 6. Legal task taxonomy and dataset design

Build a balanced dataset with task labels. Initial target: 5,000-example
pilot; expand to 15,000--25,000 only after the pilot passes quality
gates.

Suggested distribution for a 10,000-example first full run:

  ------------------------------------------------------------------------
  Task                               Target examples Expected output
  --------------------- ---------------------------- ---------------------
  Clause extraction                            1,500 Clause type, exact
                                                     text span, normalized
                                                     summary

  Clause classification                        1,000 Label, confidence,
                                                     evidence

  Contract                                     1,000 Structured summary
  summarization                                      and obligations

  Risk identification                          1,500 Risk, severity,
                                                     rationale, evidence,
                                                     review action

  Missing-clause                                 750 Potential omission,
  detection                                          context, caveat

  Legal document Q&A                           1,500 Answer grounded in
                                                     supplied document

  Obligation/deadline                            750 Party, action,
  extraction                                         deadline, trigger,
                                                     source span

  Contract comparison                            750 Changed text,
                                                     materiality, likely
                                                     effect

  Jurisdiction-aware                             750 Jurisdiction, issue,
  issue spotting                                     caveat, sources
                                                     needed

  **Total**                               **10,000** 
  ------------------------------------------------------------------------

Use a mix of: - Public-domain or appropriately licensed legal
materials. - Public statutes, regulations, and official guidance where
licensing and terms permit. - Synthetic contracts and fictional fact
patterns. - User-provided documents only when the user has authority and
the data handling policy permits it.

Do not scrape copyrighted legal databases or proprietary commentary
without permission. Do not send confidential client documents to Claude
by default. Provide a local-only mode for sensitive documents.

### Jurisdiction handling

Every example must include one of:

-   `jurisdiction`: e.g. `ES`, `EU`, `US-CA`, `UK-ENG`, `UNKNOWN`
-   `governing_law_text`: exact wording when available
-   `as_of_date`: date for time-sensitive law
-   `source_refs`: official source names/URLs or `document_only`
-   `legal_scope`: `document_interpretation`, `general_information`, or
    `jurisdiction_specific_issue_spotting`

If jurisdiction is unknown, the model must say so and avoid asserting
jurisdiction-specific legal rules.

### Required answer structure

Teacher should generate JSON objects matching a strict schema:

``` json
{
  "task_type": "risk_identification",
  "jurisdiction": "ES",
  "as_of_date": "2026-11-28",
  "answer": "Plain-language explanation.",
  "findings": [
    {
      "issue": "Uncapped liability",
      "severity": "high",
      "reasoning_summary": "The clause does not state a monetary cap.",
      "evidence": [
        {
          "quote": "The exact excerpt from the supplied contract.",
          "start_char": 120,
          "end_char": 184
        }
      ],
      "uncertainty": "The commercial context and other contract provisions may affect the assessment.",
      "recommended_review": "Ask counsel whether a cap and appropriate exclusions are required."
    }
  ],
  "assumptions": [],
  "limitations": [
    "This is issue spotting, not a legal opinion."
  ],
  "needs_lawyer_review": true
}
```

For tasks that do not need `findings`, use a task-specific schema while
preserving provenance and jurisdiction fields.

Do not train on hidden chain-of-thought. Ask teachers for concise
explanations, answer rationales, evidence, assumptions, and verification
summaries---not private internal reasoning traces.

------------------------------------------------------------------------

## 7. Teacher generation pipeline

Implement a resumable, rate-limited, asynchronous API generation
service.

Required behavior:

1.  Read tasks from JSONL or SQLite.
2.  Build prompts from versioned templates.
3.  Call the configured Claude model through the Anthropic SDK.
4.  Request structured JSON output where supported; otherwise parse and
    validate JSON.
5.  Store raw response, parsed response, model ID, prompt version,
    timestamp, token usage, latency, stop reason, and error details.
6.  Retry transient errors with exponential backoff and jitter.
7.  Respect rate limits.
8.  Support checkpoint/resume; never regenerate successful records by
    default.
9.  Track input/output tokens and estimated cost per record.
10. Support a dry-run mode and a hard spending limit.

Environment variables:

``` bash
ANTHROPIC_API_KEY=...
TEACHER_MODEL=claude-opus-5-5
TEACHER_FALLBACK_MODEL=claude-sonnet-5-5
MAX_TEACHER_SPEND_USD=200
```

Never commit API keys. Include `.env.example`, and add `.env`, raw
confidential files, model checkpoints, and local datasets to
`.gitignore`.

### Teacher prompt requirements

The system prompt must instruct the teacher to:

-   Use only the supplied document and supplied sources for
    document-specific claims.
-   Never invent clause text, citations, statutory provisions, cases, or
    URLs.
-   Quote exact supporting evidence from the input.
-   Distinguish fact, interpretation, assumption, and recommendation.
-   State jurisdiction and date limitations.
-   Return valid JSON matching the schema.
-   Flag ambiguity and missing context.
-   Avoid giving a definitive legal opinion.
-   Never expose private chain-of-thought; provide concise, auditable
    rationale instead.

------------------------------------------------------------------------

## 8. Dataset quality control

Do not assume that Claude-generated output is ground truth. Teacher
outputs are candidate labels and must pass validation.

Implement these checks:

### Automated checks

-   JSON schema validation.
-   Required fields and allowed enum values.
-   Evidence quote must occur in the source document (exact or
    normalized matching).
-   Character offsets must map to the quoted evidence.
-   No empty answer or malformed output.
-   Duplicate and near-duplicate detection.
-   Jurisdiction consistency checks.
-   Date format and as-of-date checks.
-   PII detection and configurable redaction.
-   Token length limits.
-   Unsupported citation/URL detection.
-   For arithmetic/date calculations: independent Python verification.
-   For extracted deadlines: check that the extracted date/trigger is
    supported by source text.

### Quality scoring

Create a 0--100 quality score:

  Dimension                          Weight
  -------------------------------- --------
  Evidence support                       30
  Factual consistency                    25
  Schema/format validity                 15
  Jurisdiction and date handling         10
  Completeness                           10
  Clarity and usefulness                 10

Initial acceptance threshold: 80/100 and no critical failure. Any
fabricated citation, evidence quote absent from the source, or
unsupported legal assertion is a critical failure and must be rejected
regardless of score.

Use deterministic checks first. LLM-as-judge may be used as a secondary
triage signal, never as the only validation method. Sample at least
5--10% of accepted examples for human review, and review all
high-severity risk examples in the pilot.

Keep rejected examples and rejection reasons in a separate audit file;
do not silently delete them.

------------------------------------------------------------------------

## 9. Dataset splitting and leakage prevention

Split by source document, template family, and matter---not randomly by
individual row alone.

Target: - 80% train - 10% validation - 10% test

Rules: - All chunks and questions derived from one source document must
remain in one split. - Near-duplicate contract templates must not cross
splits. - Keep a small expert-reviewed gold test set that is never used
for training or prompt tuning. - Record dataset version and hash. - Use
a separate out-of-domain test set for unseen document formats and clause
wording.

Create: - `data/raw/` - `data/processed/` - `data/train.jsonl` -
`data/validation.jsonl` - `data/test.jsonl` - `data/gold/` -
`data/rejected/`

------------------------------------------------------------------------

## 10. Student SFT / QLoRA training

Use Hugging Face Transformers + TRL SFTTrainer + PEFT + bitsandbytes,
with a tested compatible package set.

### Initial training configuration

``` yaml
student:
  model_id: "Qwen/Qwen3-4B"
  trust_remote_code: false
  revision: "main"

quantization:
  load_in_4bit: true
  quant_type: "nf4"
  double_quant: true
  compute_dtype: "bfloat16"  # fall back to fp16 if unsupported

lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj

training:
  max_seq_length: 1024
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 8
  learning_rate: 0.0001
  num_train_epochs: 2
  warmup_ratio: 0.03
  weight_decay: 0.01
  lr_scheduler_type: "cosine"
  gradient_checkpointing: true
  logging_steps: 10
  eval_strategy: "steps"
  eval_steps: 100
  save_steps: 100
  save_total_limit: 3
  bf16: true
  fp16: false
  optim: "paged_adamw_8bit"
  seed: 42

output:
  dir: "artifacts/qwen3-4b-legal-sft"
```

The exact Qwen3 checkpoint may require a specific chat template and
formatting. Inspect and use the tokenizer's official chat template. Do
not manually invent role tokens.

### Loss masking

Train on assistant targets, not on user prompt tokens. Implement
response-only loss masking using the chat template or TRL's supported
completion/assistant-only loss mechanism. Add a unit test that confirms
prompt tokens have label `-100` and assistant target tokens contribute
to loss.

### Training experiments

Run at least these experiments:

-   E0: Original Qwen3-4B baseline, no fine-tuning.
-   E1: SFT on 1,000 accepted teacher examples.
-   E2: SFT on 5,000 accepted teacher examples.
-   E3: SFT on 10,000 accepted teacher examples, if data quality and
    budget permit.
-   E4: Optional Qwen3-8B SFT on the same subset, only if it fits the
    GPU safely.

Keep hyperparameters fixed for the first data-scaling comparison. Then
tune only after recording those results.

Do not describe this as full-parameter fine-tuning. It is QLoRA adapter
fine-tuning. Save adapter weights, tokenizer files, base model
ID/revision, training config, dataset hash, and metrics.

------------------------------------------------------------------------

## 11. Evaluation framework

Evaluation must compare the original student and distilled student on
exactly the same held-out examples. Use deterministic decoding for
comparable runs (e.g. temperature 0 where supported).

### Primary task metrics

  --------------------------------------------------------------------------
  Task                    Metrics                    How to measure
  ----------------------- -------------------------- -----------------------
  Clause extraction       Span precision, recall, F1 Compare predicted
                                                     spans/types to gold
                                                     labels

  Clause classification   Macro-F1, per-class F1     Gold clause taxonomy

  Risk identification     Precision, recall, F1 by   Expert-reviewed issue
                          severity                   labels

  Legal Q&A               Evidence precision, answer Gold answer + evidence
                          correctness                support

  Summarization           Key-fact coverage,         Structured fact
                          omission rate              checklist; ROUGE only
                                                     secondary

  Obligation extraction   Entity/action/deadline     Compare parties,
                          exact match and F1         action, trigger,
                                                     deadline

  Contract comparison     Change detection F1,       Annotated pairs
                          materiality accuracy       

  Jurisdiction handling   Correct                    Unknown and conflicting
                          abstention/qualification   jurisdiction cases
                          rate                       

  Hallucination           Unsupported-claim rate     Claim-level evidence
                                                     audit
  --------------------------------------------------------------------------

### Overall metrics

-   Macro-F1 across legal task categories.
-   Critical error rate.
-   Unsupported citation rate.
-   Evidence-grounding precision.
-   Abstention quality when information is insufficient.
-   Inference latency: p50 and p95.
-   Time to first token.
-   Output tokens/second.
-   Peak VRAM.
-   RAM usage.
-   Cost per 1,000 requests.
-   Student/teacher quality gap.

Do not use BLEU/ROUGE as the primary legal correctness metric. Text
similarity does not establish legal accuracy.

### Required evaluation thresholds for pilot

These are project acceptance targets, not promised outcomes:

-   JSON/schema validity: \>= 99%.
-   Evidence quote validity: \>= 98%.
-   Clause classification macro-F1: improve by \>= 10 percentage points
    over base Qwen, or document why the dataset failed to improve it.
-   Risk identification recall: report by severity; do not optimize
    recall without also reporting precision.
-   Unsupported citation rate: 0 in the expert-reviewed gold test set.
-   Critical legal error rate: report explicitly; target zero in the
    small gold set, but do not infer zero real-world risk from a finite
    sample.
-   No material regression on general instruction-following smoke tests.
-   p50 and p95 latency measured on the same GPU, context length, output
    length, and serving stack.

The project is not accepted merely because training loss decreases.

### Evaluation report

Generate: - `reports/baseline_vs_distilled.md` -
`reports/metrics.json` - `reports/per_task_metrics.csv` -
`reports/cost_report.md` - confusion matrices for classification/risk
severity - representative correct and failed examples - error taxonomy
and recommendations

------------------------------------------------------------------------

## 12. Cost model and API budget

Use live provider pricing at run time when possible. Store a pricing
snapshot in the experiment report. The values below are planning
assumptions based on the official Anthropic pricing page checked for
this specification; verify before execution.

Indicative API rates per 1 million tokens:

  Teacher               Input / 1M tokens   Output / 1M tokens
  ------------------- ------------------- --------------------
  Claude Opus 5.5                  \$4.00              \$20.00
  Claude Sonnet 5.5                \$2.00              \$10.00

These are API token rates, not subscription-plan prices. They exclude
optional tools, retries, taxes, caching effects, and any price changes.

### Example dataset-generation cost

Assumption: each generated example uses 2,000 input tokens and 1,000
output tokens. Actual prompts may be longer when including contract
excerpts.

  --------------------------------------------------------------------------
        Examples   Input tokens  Output tokens       Opus 5.5     Sonnet 5.5
                                                     estimate       estimate
  -------------- -------------- -------------- -------------- --------------
           1,000             2M             1M           \$28           \$14

           5,000            10M             5M          \$140           \$70

          10,000            20M            10M          \$280          \$140

          20,000            40M            20M          \$560          \$280
  --------------------------------------------------------------------------

Formula:

`teacher_cost_usd = input_tokens / 1_000_000 * input_rate + output_tokens / 1_000_000 * output_rate`

Add a configurable 20% contingency to the budget estimate for retries,
critique passes, longer prompts, and malformed outputs. Do not assume
all examples have equal token lengths.

### Recommended teacher allocation

For a 10,000-example dataset, a cost-conscious but quality-focused
strategy:

-   Opus: 20% difficult/high-value examples.
-   Sonnet: 70% routine generation.
-   Haiku: optional 10% tagging/routing only after validation.

At the stated token assumptions, a 2,000-example Opus portion plus
7,000-example Sonnet portion costs approximately:

-   Opus: 2,000 × \$0.028 = \$56
-   Sonnet: 7,000 × \$0.014 = \$98
-   Total: \$154 before contingency; approximately \$185 with 20%
    contingency.

This is an illustrative mixed-teacher estimate. The actual cost must be
computed from API-reported token usage, not example counts.

### Local training and inference cost

Local training has no per-token API charge, but it is not free. Track: -
electricity consumed (kWh), - local runtime hours, - GPU utilization, -
storage, - operator time, - model hosting/deployment costs if moved to a
server.

Estimate electricity as:

`electricity_cost = measured_average_power_kw * runtime_hours * electricity_price_per_kwh`

Measure power using `nvidia-smi` where supported or a wall-power meter.
Do not invent an electricity rate.

### Cost comparison against Claude inference

Build a configurable calculator for: - teacher-only inference, -
student-only local inference, - hybrid routing (student handles routine
requests; teacher handles low-confidence/high-risk cases).

For illustration only, at Opus 5.5 rates, a request with 2,000 input
tokens and 1,000 output tokens costs:

`0.002 * $4 + 0.001 * $20 = $0.028`

At 1,000 such requests, this is \$28 in API token charges.

The local student has no Anthropic per-token charge, but incurs
electricity, hardware depreciation, maintenance, and quality-control
costs. Report these separately rather than claiming local inference is
free.

Implement break-even analysis:

`break_even_requests = one_time_distillation_cost / (teacher_cost_per_request - student_variable_cost_per_request)`

Only calculate if denominator is positive. Show sensitivity to prompt
length, completion length, teacher model, student electricity cost, and
fallback percentage.

### Budget safeguards

-   Default pilot cap: \$50.
-   Default full-run cap: \$250, configurable.
-   Stop before sending a request that would exceed the configured
    budget based on estimated tokens.
-   Reconcile estimates with actual provider usage after every batch.
-   Require explicit CLI confirmation for a run whose estimated cost
    exceeds the configured cap.
-   Support `--max-examples`, `--dry-run`, `--resume`, and
    `--estimate-only`.

------------------------------------------------------------------------

## 13. Faster than RLHF: project strategy and schedule

The requested first release is SFT-based distillation, not RLHF.

Why this is faster: - No human preference-labeling campaign. - No reward
model training. - No PPO rollout/optimization loop. - No online policy
sampling infrastructure. - One supervised training objective and a clear
held-out benchmark.

It is not guaranteed to be faster in every circumstance: teacher
generation, dataset validation, and expert review can still take time.
The implementation should minimize these costs through batching,
caching, and resumability.

### Suggested milestones

  Milestone   Deliverable
  ----------- -------------------------------------------------------------
  M1          Environment diagnostics, project skeleton, config and tests
  M2          100-example teacher-generation smoke test
  M3          1,000-example pilot dataset with validation
  M4          Baseline Qwen evaluation
  M5          First QLoRA SFT run
  M6          Post-training evaluation and error analysis
  M7          5,000--10,000-example expansion if pilot succeeds
  M8          Cost report, model card, local inference API

Target a short engineering iteration, not an unverified promise of a
fixed number of days.

------------------------------------------------------------------------

## 14. Repository structure

Implement this repository:

``` text
legal-distillation/
├── README.md
├── build.md
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
├── configs/
│   ├── teacher.yaml
│   ├── dataset.yaml
│   ├── student_qwen3_4b.yaml
│   ├── training_qlora.yaml
│   ├── evaluation.yaml
│   └── cost_budget.yaml
├── prompts/
│   ├── system_legal_teacher.txt
│   ├── clause_extraction.txt
│   ├── risk_identification.txt
│   ├── legal_qa.txt
│   └── contract_comparison.txt
├── src/legal_distill/
│   ├── cli.py
│   ├── config.py
│   ├── telemetry.py
│   ├── teacher/
│   │   ├── anthropic_client.py
│   │   ├── generator.py
│   │   └── retry.py
│   ├── data/
│   │   ├── schemas.py
│   │   ├── builder.py
│   │   ├── validators.py
│   │   ├── deduplicate.py
│   │   ├── pii.py
│   │   └── split.py
│   ├── training/
│   │   ├── format_dataset.py
│   │   ├── train_sft.py
│   │   └── gpu_utils.py
│   ├── evaluation/
│   │   ├── run_eval.py
│   │   ├── classification.py
│   │   ├── extraction.py
│   │   ├── grounding.py
│   │   ├── legal_qa.py
│   │   ├── latency.py
│   │   └── report.py
│   ├── economics/
│   │   ├── pricing.py
│   │   └── break_even.py
│   └── serving/
│       ├── api.py
│       └── inference.py
├── data/
│   ├── raw/
│   ├── processed/
│   ├── train/
│   ├── validation/
│   ├── test/
│   ├── gold/
│   └── rejected/
├── artifacts/
├── experiments/
├── reports/
└── tests/
    ├── test_schemas.py
    ├── test_validators.py
    ├── test_cost_calculator.py
    ├── test_data_split.py
    └── test_loss_masking.py
```

------------------------------------------------------------------------

## 15. CLI requirements

Provide a single CLI entry point, for example:

``` bash
# Verify local GPU and dependencies
python -m legal_distill.cli doctor

# Estimate teacher generation cost without API calls
python -m legal_distill.cli estimate --examples 1000

# Generate a tiny teacher dataset
python -m legal_distill.cli generate --examples 100 --dry-run

# Run actual generation after confirming budget
python -m legal_distill.cli generate --examples 100 --max-spend-usd 10

# Validate and filter generated records
python -m legal_distill.cli validate --input data/raw/teacher.jsonl

# Create leakage-safe splits
python -m legal_distill.cli prepare-data

# Evaluate original student
python -m legal_distill.cli evaluate --model base

# Train QLoRA student
python -m legal_distill.cli train --config configs/student_qwen3_4b.yaml

# Evaluate distilled student
python -m legal_distill.cli evaluate --model artifacts/qwen3-4b-legal-sft

# Produce cost and quality report
python -m legal_distill.cli report
```

The CLI must have useful `--help`, structured logs, clear errors, and
resumable operations.

------------------------------------------------------------------------

## 16. Security, privacy, and legal safeguards

-   Never commit API keys or private documents.
-   Do not send confidential contracts to Anthropic without explicit
    authorization and review of applicable provider data-processing and
    retention terms.
-   Provide a `local_only` setting that disables external teacher calls.
-   Redact or pseudonymize personal data before external teacher
    generation where appropriate.
-   Keep source documents, generated labels, and model artifacts
    access-controlled.
-   Log document IDs/hashes rather than logging full confidential
    content by default.
-   Maintain provenance: source, license, date retrieved, jurisdiction,
    teacher model, prompt version, and transformation history.
-   Respect copyright, database terms, and dataset licenses.
-   Include a legal disclaimer in the demo.
-   Never present a generated risk score as a definitive legal
    determination.
-   For jurisdiction-specific legal statements, require authoritative
    sources and an as-of date. The model should abstain when evidence is
    missing.

------------------------------------------------------------------------

## 17. Definition of done

The project is complete when:

1.  `doctor` reports the RTX 4090, VRAM, CUDA, Python, and package
    versions.
2.  Teacher generation can create and resume a small dataset.
3.  Every accepted example passes schema and evidence validation.
4.  Dataset splits prevent source-document leakage.
5.  The base Qwen checkpoint has baseline evaluation results.
6.  QLoRA SFT completes on the 16 GB GPU without OOM under the default
    configuration.
7.  The adapter and all experiment metadata are saved.
8.  The distilled model is evaluated on the same held-out test set as
    the baseline.
9.  The report includes per-task quality, critical errors, latency,
    VRAM, token throughput, teacher API costs, local electricity
    assumptions, and break-even analysis.
10. The local inference API can answer at least one example from each
    supported task category.
11. Unit tests pass.
12. README documents setup, commands, limitations, data provenance, and
    reproduction steps.

Do not mark the project complete if the only evidence is a successful
training loss curve.

------------------------------------------------------------------------

## 18. Implementation instructions for Claude Code

Build the project incrementally in the following order:

1.  Inspect the machine and create the environment/diagnostics.
2.  Create repository structure, configs, schemas, and unit tests.
3.  Implement cost estimation before enabling API generation.
4.  Implement Claude teacher generation with dry-run, budget cap,
    retries, and resume.
5.  Implement validation, evidence checking, deduplication, PII
    controls, and leakage-safe splits.
6.  Implement baseline inference and evaluation for the base Qwen model.
7.  Implement QLoRA SFT with response-only loss masking and GPU memory
    monitoring.
8.  Implement post-training evaluation and comparative reporting.
9.  Implement local inference API and CLI.
10. Run the 100-example smoke test, then 1,000-example pilot. Do not
    start the 10,000-example run until pilot quality, cost, and GPU
    behavior are reviewed.

At each milestone: - Run relevant tests. - Save logs and configs. -
Record git commit/hash where available. - Do not silently skip failed
tests. - Explain any version incompatibility and pin the working
versions. - Never fabricate evaluation metrics or cost measurements. -
Ask for user confirmation before spending beyond the configured API
budget.

**First action:** inspect the Ubuntu environment and GPU, then implement
the project skeleton and `doctor` command. Do not call the Claude API or
download large model weights until the user has reviewed the estimated
pilot cost and the setup diagnostics.

------------------------------------------------------------------------

## 19. Reference links

Use official documentation and verify current details during
implementation:

-   Anthropic models overview:
    https://platform.claude.com/docs/en/models/overview
-   Anthropic pricing: https://claude.com/pricing
-   Anthropic Messages API:
    https://platform.claude.com/docs/en/api/messages
-   Qwen3 model family and training guidance:
    https://github.com/QwenLM/Qwen3
-   Qwen3-8B model card: https://huggingface.co/Qwen/Qwen3-8B
-   Hugging Face Transformers: https://huggingface.co/docs/transformers
-   Hugging Face TRL: https://huggingface.co/docs/trl
-   PEFT / LoRA: https://huggingface.co/docs/peft
-   bitsandbytes quantization: https://huggingface.co/docs/bitsandbytes
-   MLflow: https://mlflow.org/docs/latest/

Pricing and model IDs in this document are planning references, not
immutable constants. Re-check official provider documentation before
each paid generation run.
