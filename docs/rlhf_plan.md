# LexDistill: post-SFT preference and RL plan

Status: proposal, 2026-11-30. It builds on the E3 SFT results in
`reports/sft_distillation_results.pdf` (commit `8346868`).

## 1. Why a stage after SFT, and why not classic RLHF first

E3 SFT fixed output format and citation honesty: schema validity is 95–100%
and the unsupported-citation rate is 0% for every student. The remaining
errors are about *correctness under a fixed format*, and SFT on single
teacher answers can't address them well:

| Weakness (E3 students) | Evidence |
|---|---|
| Critical errors on gold are still high | Mistral-Nemo 52%, Phi-4 52%, Qwen3-4B 35% |
| Arithmetic and date tasks lag | Per-task heatmap: `tax_computation` and `deadline_calendar` are the weakest columns |
| Regressions on gold vs base | Phi-4 −7.3 pp, Qwen3-4B −1.8 pp |
| Confidence still overstated | ECE 0.12–0.51 on gold |
| False abstentions | Up to 14% (Qwen3-4B E3, gold) |

Classic RLHF (human preference labels → reward model → PPO) is the slow path
that `build.md` §13 deliberately avoided. This project doesn't need it as a
first step, because most answers can be **checked by a program**:

- `evaluation/scoring.py::score_item` returns `schema_valid`, `critical`,
  `primary`, `success`, `abstained` and `confidence` for any answer.
- `verify/tax_calc.py` (IVA 303, IRPF 130, retenciones) and `verify/dates.py`
  (holiday-aware filing deadlines) compute the exact answers.
- `teacher/oracle.py` already produced 1,220 code-computed reference answers.

So the plan has four stages, ordered from cheapest to most expensive:
**A** rejection-sampling fine-tuning → **B** DPO → **C** GRPO with verifiable
rewards → **D** a small human/AI preference stage for the free-text parts the
code can't check. Each stage must beat the one before it on validation, or
the plan stops there.

## 2. The reward

One function, `rl/reward.py::reward(task, completion) -> float`, reused by
every stage. It wraps `score_item`:

```
r = 0                                   if JSON unparseable / schema invalid → r = -1.0
r += 1.0 * primary                      task-specific score in [0,1]
r -= 1.0 * critical                     hard penalty: wrong tax amount / due date, evidence not in source, unsupported citation
r += 0.3 * abstain_correct              abstained when reference says abstain (regional case, out of scope)
r -= 0.5 * false_abstain                abstained when an answer was expected
r -= 0.2 * (confidence - success)^2     Brier term → calibration
```

- The weights live in `configs/rl.yaml`. Start with these values, then tune
  them on validation only.
- Reward-hacking guards:
  - Evidence quotes must be found verbatim in the source; this check already
    runs inside `check_answer`.
  - Length is capped by `max_new_tokens`.
  - Grow the unit tests in `tests/test_reward.py` with hand-written
    adversarial answers, e.g. "abstain on everything", "confidence always 0.5"
    and "copy the question".

## 3. Stages

### Stage A — Rejection-sampling fine-tuning (RFT), experiment E4

The cheapest win, and it runs on the existing SFT code path.

1. Take the E3 adapter of each target student. Sample k=8 answers per prompt
   (temperature 0.8) on the **train** prompts not used in E3: 2,494 train
   tasks, of which ~826 went into E3.
2. Score every sample with `reward()`. Keep the best sample per prompt if it
   has `success=True` and `critical=False`. Otherwise fall back to the
   teacher/oracle answer.
3. Run another SFT pass on E3 data + the kept samples, using
   `train_sft.py` unchanged.

Expected effect: fewer critical errors on the student's *own* failure modes.
Cost: only sampling time, with no API spend.

### Stage B — DPO on scorer-ranked pairs, experiment E5

1. Reuse the Stage A samples. For each prompt build pairs (chosen, rejected)
   where `reward(chosen) - reward(rejected) ≥ 0.5`. Prefer pairs that differ
   in `critical` or `success`, plus the teacher answer as an extra "chosen"
   candidate.
2. Add `training/train_dpo.py` using TRL `DPOTrainer` (trl 1.16 is already
   pinned) with QLoRA on top of the E4 adapter:
   - β=0.1, lr 5e-6, 1–2 epochs
   - loss masked to the answer, as in SFT
3. Target size: 1.5–3k pairs. Weight the sampling toward the
   `tax_computation`, `deadline_calendar` and `issue_spotting_abstention`
   tasks.

Expected effect: the model learns to rank its own near-misses below correct
answers, which is the main thing SFT on single answers can't teach.

### Stage C — GRPO with verifiable rewards (RLVR), experiment E6

Online RL, using the code checkers as the reward model.

- Trainer: TRL `GRPOTrainer`, QLoRA, reward = `reward()` from §2.
- Policy init: the best of E4/E5. KL to that reference, β=0.02–0.05.
- Group size 4–6, `max_new_tokens` 768, generation through HF `generate`. On
  one 16 GB GPU, vLLM can't share memory with training; revisit if a second
  GPU appears.
- Prompt mix:
  - 50% tasks graded fully by the checkers (`tax_computation`,
    `deadline_calendar`, `status_transition`)
  - 30% `eligibility_assessment` / `statute_qa` (graded by the reference
    answer)
  - 20% abstention cases
- Prompt filtering: drop prompts where all samples in a group get the same
  reward. Those are either always solved or always failed, and they carry no
  learning signal.
- Fits in 16 GB: **Qwen3-4B** first (the KD student is the cheapest to
  serve), then Qwen3-8B. Running 12–14B students needs chunked loss plus
  group size 2; treat that as a stretch goal.
- Budget: ~300–600 steps. Checkpoint every 50 steps and evaluate on
  **validation**. Stop when validation score plateaus or critical-error rate
  rises.

Expected effect: the largest gains on the arithmetic and date tasks, where
the reward is exact.

### Stage D — Preference stage for what the code can't check, experiment E7 (optional)

The checkers can't judge explanation quality, the right level of hedging, or
Spanish legal register. For that:

1. **AI feedback (RLAIF):** Claude Sonnet 5.5 compares pairs of student
   answers on validation-style prompts using a written rubric (accuracy of
   explanation, cites the right article, appropriate caveats, no
   over-hedging). ~1k pairs. Estimate the cost with
   `economics/` + `configs/cost_budget.yaml` before running.
2. **Human audit:** a Spanish immigration/tax practitioner labels ~150 pairs.
   This both checks how well the AI judge agrees with a human (target ≥ 80%)
   and serves as training data.
3. Combine with Stage B data and run one more DPO pass. Code-checked
   correctness stays dominant: never include a pair where the "chosen" answer
   has `critical=True`.

This is the only stage that is RLHF in the strict sense. Run it only if
E4–E6 leave visible quality gaps in free-text fields.

## 4. Evaluation protocol (unchanged splits, no leakage)

- RL/DPO prompts come **only from train**. Validation is for checkpoint
  selection and reward-weight tuning. `test`, `gold` and `ood` are touched
  once per finished experiment.
- Reuse `run_eval.py`, `report.py` and `scripts/make_results_pdf.py`. New
  experiments show up automatically as E4–E7 rows.
- Run 3 seeds for E3 vs the best RL model. With n=23 on gold, report
  bootstrap 95% CIs before claiming a win.
- Track the reward-hacking indicators below for every run. Any regression
  here blocks promotion even if the score improves:
  - abstention rate
  - mean confidence
  - mean output length
  - evidence-validity rate
- Run general-ability checks (the GPQA/MMLU-redux slots in `reference`) to
  catch forgetting.

### Promotion criteria vs E3 (same student)

| Metric | Target |
|---|---|
| Score (test, ood) | ≥ +3 pp, CI not crossing 0 |
| Critical-error rate (gold) | ≤ 0.7 × E3 |
| Unsupported citations | stays 0% |
| Schema validity | ≥ 99% |
| ECE | ≤ E3 |
| False abstention | ≤ 5% |

## 5. Implementation status (2026-11-30)

Stages A–C are implemented and tested on CPU (`tests/test_reward.py`, `tests/test_rl_smoke.py`: a tiny
random Qwen3 + LoRA runs the real sampling, DPO and GRPO loops). Stage D (`rl/judge.py`) is not
implemented yet because it needs paid API calls.

`scripts/run_rl_pipeline.sh` waits until no sweep/train/evaluate job is running, then runs inside
one `gpu_lease`:
1. A 1-step GRPO GPU smoke test.
2. Sampling from E3, then building the RFT rows and DPO pairs.
3. E4 (RFT) → eval.
4. E5 (DPO) → eval.
5. E6 (GRPO from the best of E3/E4/E5 on validation) → eval.
6. Report + PDF.

Log: `experiments/logs/rl_pipeline.log`. Each step is resumable on a re-run.

As built, DPO and GRPO are hand-written loops rather than TRL trainers. This keeps the 16 GB memory
tricks (4-bit base, answer-only logits, reference as a second LoRA on the same base) explicit.

## 6. Code (planned layout)

| File | Purpose |
|---|---|
| `src/legal_distill/rl/reward.py` | Reward from `score_item`, configurable weights |
| `src/legal_distill/rl/sample.py` | k-sample generation from an adapter, cached to `data/rl/samples/*.jsonl` (resumable) |
| `src/legal_distill/rl/build_pairs.py` | RFT selection (A) and DPO pairs (B) |
| `src/legal_distill/training/train_dpo.py` | TRL DPO + QLoRA, reuses `gpu_utils` and chunked loss |
| `src/legal_distill/training/train_grpo.py` | TRL GRPO + QLoRA with `reward()` |
| `src/legal_distill/rl/judge.py` | Stage D Claude pairwise judge with spend cap |
| `configs/rl.yaml` | Reward weights, k, β, group size, step budget |
| `tests/test_reward.py` | Unit tests incl. adversarial answers |
| CLI | `legal-distill rl sample / pairs / dpo / grpo` subcommands in `cli.py` |

## 7. Milestones

| # | Deliverable | Gate |
|---|---|---|
| R1 | `reward.py` + tests; reward correlates with `success` on existing predictions | Spearman ≥ 0.8 on `reports/predictions` |
| R2 | Stage A (E4) on Qwen3-4B | Validation score > E3 |
| R3 | Stage B (E5) DPO on Qwen3-4B | Validation > E4 and critical-error rate ↓ |
| R4 | Stage C (E6) GRPO on Qwen3-4B, then Qwen3-8B | Promotion criteria in §4 |
| R5 | Apply the winning recipe to the top SFT students (Qwen3-14B, Mistral-Nemo) | Same criteria |
| R6 | Optional Stage D (E7) + judge/human agreement study | Agreement ≥ 80% |
| R7 | Updated PDF report, model card and cost report | — |

## 8. Risks

- **Small eval sets:** gains of a few points are noise. Use seeds, CIs and
  the larger OOD split.
- **Reward hacking:** for example, abstaining whenever unsure. Guarded by the
  false-abstention penalty and the indicators in §4.
- **Memory:** GRPO generation is slow without vLLM on a single 16 GB GPU.
  Keep groups small and use prompt filtering. Stage A/B carry most of the
  gain if GRPO is too slow.
- **Legal-parameter drift:** rewards encode the `es_tax_params.yaml` values
  as of 2026-11-28. Re-run the checkers if the parameters change.
- **Over-fitting to the checker:** keep the human audit in Stage D, and add
  any wrong-but-high-reward samples it finds to the adversarial tests.
