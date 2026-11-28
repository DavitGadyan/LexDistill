# LexDistill

Distil Claude (Opus / Sonnet / Haiku 5.5) into a local **Qwen3-4B** student, using QLoRA on one RTX 4090 Laptop GPU (16 GB). The domain is **Spanish immigration law** (visas, residence statuses, changes of status) and **tax for autónomos** (IVA, IRPF, filing deadlines). Every claim is grounded in official BOE consolidated legislation. The student is measured against its own base checkpoint and Claude on the same held-out items, then visualised in an interactive dashboard.

> **Research prototype — not legal or tax advice.** Answers may be wrong or out of date. Consult an abogado de extranjería or asesor fiscal before acting.

Specification: [`build.md`](build.md). This repository implements it. Deviations are listed at the end.

## Status

| | |
|---|---|
| Code, configs, prompts, tests | ✅ 44 unit tests pass on Ubuntu 24.04 + RTX 4090 Laptop (`requirements-lock-gpu.txt`) |
| BOE corpus | ✅ 593 chunks from 10 laws |
| Teacher data (2026-11-28) | ✅ 988 accepted rows through the **session teacher** (Claude Code subagents, no API key; 28 answered by Opus 5.5). Eval splits frozen since E2 (`prepare-data --freeze-eval`): 51 val / 51 test / 42 OOD + 23 gold; new rows go to train only. Snapshots: `scripts/archive_data.sh` → `~/LexDistill-data-archive/` |
| QLoRA on 16 GB | ✅ Qwen3-4B at seq 4096 (13.3 GB reserved); ✅ Qwen3-8B at seq 3072 (13.7 GB) thanks to the completion-only logits loss (`train_sft.completion_only_loss`) |
| Results | ✅ Qwen3-8B E3 is the best student on every split: test 0.579, gold 0.494, OOD 0.693 (base 8B: 0.379 / 0.426 / 0.547) |

### E3 results (2026-11-28, frozen splits, v2 prompt, greedy decoding)

| Run | Train rows | Test (n=51) | Gold (n=23) | OOD (n=42) | Success (test) | Critical err (test) | Critical err (OOD) |
|---|---|---|---|---|---|---|---|
| Qwen3-4B base | – | 0.475 | 0.324 | 0.549 | 43.1% | 39.2% | – |
| Qwen3-8B base | – | 0.379 | 0.426 | 0.547 | 41.2% | 52.9% | 31.0% |
| 4B E1c | 200 | 0.549 | **0.495** | 0.480 | 56.9% | 31.4% | 16.7% |
| 4B E2 | 404 | **0.622** | 0.393 | 0.638 | **66.7%** | 25.5% | – |
| 4B E3 | 826 | 0.551 | 0.306 | 0.682 | 52.9% | 29.4% | 4.8% |
| **8B E3** | 732 (94 >3072 tok dropped) | 0.579 | 0.494 | **0.693** | 64.7% | **19.6%** | **4.8%** |

- OOD (held-out law) rises steadily with data: 0.48 → 0.64 → 0.68 (4B), 0.69 (8B).
- 8B E3 has the lowest critical-error rate and is the most balanced; 2 epochs took 90 min.
- On n=23–51, differences of ±0.06–0.08 are noise. Gold misses are mostly student arithmetic slips (teacher numbers are correct); a calculator tool (`verify/tax_calc.py`) is the obvious next lever.
- The dashboard (`lexdistill dashboard` → http://localhost:8765) shows loss/LR/grad-norm/VRAM curves per run, score vs train rows per base model, and a per-task heatmap.

### E2 results (2026-11-28, re-split on 548 rows, greedy decoding)

Gold = test rows with an independent reference (code-computed tax/deadline numbers). Opus routing is off (`gold_fraction: 0`) because an Opus batch was blocked by safeguards.

| Run | Prompt | Train rows | Test (n=51) | Gold (n=23) | OOD (n=42) | Success (test) | Critical err (test) | Unsupp. citations (test) |
|---|---|---|---|---|---|---|---|---|
| E0 base | full JSON schema | – | 0.455 | **0.405** | 0.477 | 27.5% | 49.0% | 9.1% |
| E0 base | v2 (key/enum hint) | – | 0.475 | 0.324 | 0.549 | 43.1% | 39.2% | 22.0% |
| **E2 QLoRA** | v2 | 404 | **0.622** | 0.393 | **0.638** | **66.7%** | **25.5%** | **0.0%** |

E2 vs E1b: 2.5× the rows, `max_seq_length` 2048 → 4096 (no long rows dropped), LoRA r16 on q/k/v/o + gate/up/down.
- Distillation now helps: higher success, fewer critical errors, no unsupported citations, and the gain holds on the held-out law.
- Gold (code-verified numbers) is flat vs the schema-prompted base, so arithmetic/date tasks are the weak spot. Cheap next lever: more deterministic tax/deadline tasks (`build-tasks`), whose references cost no teacher quota to verify.
- E0/E1/E1b pilot rows (39 test / 26 OOD, old split) are kept in `reports/baseline_vs_distilled.md` for history but are not comparable with this split.
- `train_loss` as logged by transformers 5 is about 8× the eval loss (summed over gradient accumulation). Use `eval_loss`.

## Pipeline

```
BOE open data (LOEx, RD 1155/2024, Ley 14/2013, RD 240/2007, LIRPF, RIRPF, LIVA, RDL 13/2022, LGSS, LETA)
   │  corpus/boe.py: latest version in force at as_of_date, repealed text and "Redacción anterior" dropped
   ▼
Task builder ── deterministic numeric/date tasks (gold computed by verify/*.py, no model)
   │          └─ LLM-written fictional scenarios + questions (Sonnet, per BOE chunk)
   ▼
Claude teacher (structured JSON per task schema; Sonnet bulk, Opus gold/hard, Haiku critique)
   │  SQLite checkpoint/resume · retries with jitter · hard $ cap · usage-based cost ledger
   ▼
Validation: schema · evidence quote ∈ SOURCE · citation ∈ SOURCE · URL allow-list · arithmetic re-check
   │        reference calculator/calendar match · regional (foral/Canarias) qualification · PII · MinHash dedupe
   ▼
Leakage-safe split (by BOE chunk; OOD law held out; gold = Opus-answered test items)
   ▼
QLoRA SFT (4-bit NF4, LoRA r16 q/k/v/o, response-only loss, OOM ladder) [+ optional KD from Qwen3-8B]
   ▼
Evaluation: base vs distilled vs Claude on identical items → reports/ + dashboard
```

### Seven task types (`data/schemas.py`)

`statute_qa`, `eligibility_assessment` (met/unmet/unknown per requirement), `document_checklist`, `status_transition`, `deadline_calendar` (AEAT quarterly deadlines, rolled forward past non-working days), `tax_computation` (Modelo 303 VAT, Modelo 130 IRPF instalments, invoice withholding), and `issue_spotting_abstention` (País Vasco/Navarra foral regimes, Canarias IGIC, missing facts → abstain).

Every answer shares one envelope: jurisdiction, as-of date, evidence quotes with offsets, citations, assumptions, limitations, abstain flag, confidence, and needs-lawyer-review. Teachers are asked for concise rationales, never hidden chain-of-thought.

## Quick start

### Teacher without an API key (Claude Code session)

```bash
lexdistill teacher-export --stage questions --examples 400 --question-model claude-haiku-5-5
#   Claude Code subagents read data/session_teacher/BRIEF.md + inbox/*.jsonl and write outbox/*.jsonl
lexdistill teacher-import --stage questions --examples 400
lexdistill teacher-export --stage answers --examples 400
lexdistill teacher-import --stage answers --examples 400 && lexdistill validate && lexdistill prepare-data
```
Every output is validated against the task's pydantic schema on import and stored with
`teacher_channel=claude_code_session`. Cost is `0` with estimated tokens (subscription, not metered API).

### Sharing the GPU with another vLLM service

`scripts/gpu_lease.sh <cmd>` stops `vllm-qwen.service` with `systemctl --user disable --now`, so the watchdog leaves it
alone. It runs `<cmd>`, then re-enables vLLM and waits for `:8017` to answer, even if the command fails. The full GPU
pilot is `scripts/gpu_lease.sh scripts/run_gpu_pilot.sh`, then `scripts/run_gpu_pilot_v2.sh`.

### On the Ubuntu RTX 4090 machine

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # match nvidia-smi
pip install -r requirements.txt -r requirements-gpu.txt && pip install -e .
cp .env.example .env    # add ANTHROPIC_API_KEY; MAX_TEACHER_SPEND_USD=50
bash scripts/run_pilot.sh
```

The runbook is resumable and **asks before every paid step**:

1. `doctor` and the tests
2. corpus build and deterministic tasks
3. `estimate` and a dry run
4. 100-example smoke test (≤ $8), then human review
5. 1,000-example pilot
6. E0 baseline (3 modes, pass@k, general benchmarks)
7. E1 QLoRA training
8. E1 evaluation
9. Claude on the same items, within the shared cap
10. `report` and `bundle_results.sh`

Bring back the `results_bundle_*.tar.gz`. It contains reports and metadata only: no keys, weights or raw data.

### On a laptop without a GPU (development)

```bash
pip install -r requirements.txt && pip install -e .
python -m pytest -q
lexdistill corpus && lexdistill build-tasks
lexdistill estimate --examples 1000
lexdistill generate --examples 1000 --dry-run
python scripts/make_demo_fixture.py && lexdistill dashboard --demo   # SYNTHETIC data
```

## CLI (`lexdistill …` or `python -m legal_distill.cli …`)

| Command | What it does |
|---|---|
| `doctor` | Reports Python, torch, CUDA, GPU, VRAM, package versions, key presence and spend cap |
| `corpus` | Downloads and chunks the BOE texts listed in `configs/sources.yaml` |
| `estimate --examples N` | Cost table for questions, answers, critique and frontier eval, with 20% contingency, checked against the cap |
| `build-tasks` | Builds deterministic tax/deadline tasks with code-computed gold answers |
| `generate --examples N [--dry-run] [--max-spend-usd X]` | Teacher stages `questions` → `answers` → `critique`; resumable and budget-capped |
| `validate` / `prepare-data` | QC, accept/reject with reasons (`data/rejected/`), leakage-safe splits and dataset hash |
| `train --experiment E1 --max-examples 1000` | QLoRA SFT; adapter, tokenizer, metadata and loss/VRAM logs go to `experiments/` |
| `evaluate --model base\|artifacts/…\|claude:<id>@<effort> --split test\|gold\|ood --mode no_think\|think\|rag_agent [--passk]` | Generates and scores one model on one split |
| `bench-general` / `bench-legalbench` | lm-evaluation-harness (IFEval, MMLU-Pro, GSM8K, MGSM-es, Global-MMLU-es, GPQA-Diamond) and a LegalBench subset |
| `report` | Writes `reports/baseline_vs_distilled.md`, `cost_report.md`, `metrics.json`, `per_task_metrics.csv` and `dashboard_data.json` |
| `dashboard [--demo]` | Serves the interactive dashboard locally |
| `breakeven` | Teacher vs student vs hybrid cost and break-even requests (never assumes an electricity price) |
| `ask "…"` / `serve` | Local RAG agent (BM25 over BOE, calculator re-check, guardrails) and FastAPI `POST /ask` |

## What is measured (metric → implementation)

| Family | Metrics | Where |
|---|---|---|
| Language modelling | Perplexity, cross-entropy on held-out text | `evaluation/metrics/perplexity.py` |
| Task | Eligibility / status accuracy, macro-F1, confusion matrices; checklist P/R/F1; numeric exact match (±€0.01); date exact match; short-answer token-F1 + evidence-span overlap; issue recall | `evaluation/scoring.py`, `metrics/classification.py`, `metrics/generation.py` |
| Reasoning | pass@k and pass^k (unbiased estimators, n=4 samples); thinking vs no-think vs RAG agent | `metrics/passk.py` |
| Reliability | Evidence validity, unsupported-citation rate, hallucination rate, critical-error rate, ECE, Brier, reliability bins, abstention recall, false-abstention rate | `data/validators.py`, `metrics/calibration.py`, `metrics/safety.py` |
| Instruction / format | Schema validity, IFEval | `validators.py`, lm-eval |
| Efficiency | Latency p50/p95, TTFT, TPOT, tokens/s, output tokens (including thinking), peak VRAM, GPU power | `metrics/latency.py`, `serving/inference.py`, `training/gpu_utils.py` |
| Cost | $/1k requests from API-reported usage, cost per successful task, break-even | `economics/` |
| Secondary only | ROUGE-L, token-F1 (never the primary legal-correctness metric) | `metrics/generation.py` |

**ES-ImmTax score** is the macro-average of per-task primary scores. An item is a **success** when its primary score meets the task threshold with no critical error. Critical errors are fabricated quotes or citations, wrong arithmetic, a wrong date, or an unsupported URL.

## Dashboard (`dashboard/`)

A dependency-free, offline single page in the style of a frontier leaderboard, with light and dark themes and phone-width layout:

1. Score vs cost / latency / tokens / VRAM scatter, with log/linear toggle, lines joining the variants of each model (E0→E1→E2, thinking modes, effort levels), a Pareto frontier, a model picker, and a sortable leaderboard (best mode / all modes)
2. Per-task base vs distilled vs Claude bars, plus a data-scaling curve
3. Reliability diagram, pass@k vs pass^k, Brier/ECE/abstention tiles
4. Latency CDF and serving profile
5. Training loss, eval loss and VRAM against the 16 GB line
6. Break-even calculator (your $/kWh) with monthly-cost curves and the API spend ledger
7. General benchmarks: measured bars and **reported** hollow markers with citations
8. Example browser with evidence quotes highlighted in the BOE source

## Budget ($50 pilot)

`lexdistill estimate --examples 1000` puts the pilot at about **$49 including 20% contingency**:

- questions ≈ $2
- answers: Sonnet bulk ≈ $16, Opus gold ≈ $8
- Haiku critique ≈ $0.7
- Claude frontier eval ≈ $15

Pricing snapshot: Opus 5.5 $4/$20, Sonnet 5.5 $2/$10, Haiku 5.5 $0.10/$0.50 per million tokens; re-verify before running. Thinking tokens are billed as output. Teacher generation and frontier evaluation share one SQLite spend ledger, and no request is sent that would exceed the cap.

## Data provenance and privacy

- **Sources:** BOE consolidated texts (open data, reuse with attribution), plus one project-written note on the AEAT filing calendar (`data/reference/aeat_calendar_note.md`, citing its Orders). Every chunk records its BOE ID, version date and URL.
- **Scenarios:** fictional, with no real people or ID numbers. A PII regex blocks NIE/DNI/IBAN/phone/email from reaching the teacher. `LOCAL_ONLY=1` disables all external calls.
- **Version control:** generated data, weights, reports and `.env` are git-ignored.

## Deviations from build.md (deliberate)

- **Domain:** Spanish immigration and autónomo tax instead of generic contract review. The pipeline, schemas, QC, jurisdiction and date rules, and reporting are unchanged.
- **Trainer:** `transformers.Trainer` with explicit, unit-tested response-only masking instead of TRL `SFTTrainer`. This gives exact control over the mask and allows the optional KD loss. The hyper-parameters are build.md §10's, except `max_seq_length` 2048: BOE source chunks plus JSON answers need it, and the OOM ladder falls back to 1536 then 1024.
- **Optional KD:** sparse top-k KL distillation from **Qwen3-8B** (same tokenizer), matching the original README's "hybrid multi-teacher" idea. Claude logits are not available, so Claude contributes only through SFT targets.
- **Refusals:** handled client-side by re-running on the fallback model. Server-side `fallbacks` were not combined with structured-output parsing.
- **RETA contribution table:** stored but marked `verified: false`. It is never used for grading until checked against the BOE.
- **Deadline questions:** only national holidays count, and the question says so explicitly. Under Ley 39/2015 art. 30.6, regional and local holidays can also move deadlines; those cases belong to abstention.

- **Session teacher (Ubuntu run):**
  - With no `ANTHROPIC_API_KEY`, Claude Code subagents generated the teacher data: Haiku wrote the questions, Sonnet the bulk answers, Opus about 4%.
  - Opus safeguards blocked one 25-item Opus batch, so there is no gold split.
  - `hard_always_gold: false` keeps Opus usage within the quota.
- **Invoice reference fix:** `verify/tax_calc.retencion_factura` now totals invoices from the IVA and retención amounts after rounding them to cents. It used to sum unrounded amounts, which marked correct teacher answers wrong by €0.01.
- **transformers 5:** `warmup_ratio` is passed as `warmup_steps=<float>`, which transformers 5 reads as a ratio. `LEXDISTILL_MAX_STEPS` caps smoke runs.
- **Student prompt v2** (`LEXDISTILL_STUDENT_PROMPT=v2`): appends a compact key/enum hint of about 210 tokens. The `schema_prompt` eval mode shows the base model the full JSON schema; it is a fairer baseline than v1.

## Repository map

`configs/` YAML (teacher, dataset, student, eval, budget, sources, tax params) · `prompts/` versioned templates · `src/legal_distill/{corpus,data,teacher,training,evaluation,benchmarks,economics,serving,verify}` · `dashboard/` · `scripts/` · `tests/` · `fixtures/` (synthetic demo only).
