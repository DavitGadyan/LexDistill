"""LexDistill CLI — `python -m legal_distill.cli <command> --help`."""

from __future__ import annotations

import json
import platform
import sys
from importlib import metadata
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .config import budget_cfg, dataset_cfg, local_only, max_spend_usd, repo_path, teacher_cfg

app = typer.Typer(add_completion=False, help="Distil Claude into a local Qwen3 student for Spanish immigration "
                                              "and autónomo tax questions. Research prototype — not legal advice.")
con = Console()

PKGS = ["torch", "transformers", "trl", "peft", "accelerate", "bitsandbytes", "datasets", "anthropic", "pydantic",
        "lm_eval", "mlflow", "rank-bm25", "fastapi"]


@app.command()
def doctor():
    """Report Python, PyTorch, CUDA, GPU, VRAM and package versions."""
    t = Table(title="LexDistill doctor")
    t.add_column("item")
    t.add_column("value")
    t.add_row("python", sys.version.split()[0])
    t.add_row("platform", platform.platform())
    for p in PKGS:
        try:
            t.add_row(p, metadata.version(p))
        except metadata.PackageNotFoundError:
            t.add_row(p, "[yellow]not installed[/]")
    try:
        import torch

        t.add_row("torch.cuda.is_available", str(torch.cuda.is_available()))
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            t.add_row("gpu", props.name)
            t.add_row("vram_gb", f"{props.total_memory / 1024**3:.1f}")
            t.add_row("cuda (torch build)", str(torch.version.cuda))
            t.add_row("bf16 supported", str(torch.cuda.is_bf16_supported()))
        else:
            t.add_row("gpu", "[yellow]none — training/local eval must run on the CUDA machine[/]")
    except Exception as e:  # torch missing or broken
        t.add_row("torch", f"[red]{type(e).__name__}: {e}[/]")
    import os

    t.add_row("ANTHROPIC_API_KEY set", str(bool(os.getenv("ANTHROPIC_API_KEY"))))
    t.add_row("LOCAL_ONLY", str(local_only()))
    tc = teacher_cfg()
    t.add_row("teacher bulk / gold / judge", f"{tc['bulk_model']} / {tc['gold_model']} / {tc['judge_model']}")
    t.add_row("spend cap (USD)", str(max_spend_usd()))
    corpus = repo_path(dataset_cfg()["paths"]["corpus"]) / "chunks.jsonl"
    t.add_row("corpus chunks", str(sum(1 for _ in open(corpus))) if corpus.exists() else "not built")
    con.print(t)


@app.command()
def corpus(refresh: bool = typer.Option(False, help="re-download BOE XML")):
    """Download + chunk the official BOE consolidated texts (configs/sources.yaml)."""
    from .corpus.boe import build_corpus

    con.print(f"wrote {build_corpus(refresh)}")


@app.command()
def estimate(examples: int = typer.Option(1000, help="number of answered examples"),
             avg_input: Optional[int] = None, avg_output: Optional[int] = None):
    """Estimate teacher + frontier-eval cost without calling the API."""
    from .economics.pricing import estimate_generation

    tc, b = teacher_cfg(), budget_cfg()
    gold_n = int(examples * tc["gold_fraction"])
    bulk_n = examples - gold_n
    rows = [
        ("questions (bulk, low)", estimate_generation(tc["bulk_model"], max(1, examples // 6), 1800, 1400, "low")),
        ("answers bulk", estimate_generation(tc["bulk_model"], bulk_n, avg_input, avg_output, tc["bulk_effort"])),
        ("answers gold", estimate_generation(tc["gold_model"], gold_n, avg_input, avg_output, tc["gold_effort"])),
        ("critique (judge)", estimate_generation(tc["judge_model"], examples, 3800, 300, "low")),
    ]
    from .config import load_yaml

    for fm in load_yaml("frontier_models.yaml")["frontier"]:
        for eff in fm["efforts"]:
            n = min(fm["max_items"], int(examples * 0.15) * len(fm["splits"]))
            rows.append((f"frontier eval {fm['label']} @{eff}", estimate_generation(fm["id"], n, avg_input, avg_output, eff)))
    t = Table(title=f"Cost estimate (pricing snapshot {b['pricing_snapshot']['checked_on']}; verify before paid runs)")
    for c in ["stage", "model", "requests", "input tok", "output tok", "cost $", "+contingency $"]:
        t.add_column(c)
    total = 0.0
    for name, e in rows:
        total += e.cost_with_contingency_usd
        t.add_row(name, e.model, str(e.examples), f"{e.input_tokens:,}", f"{e.output_tokens:,}", f"{e.cost_usd:.2f}",
                  f"{e.cost_with_contingency_usd:.2f}")
    con.print(t)
    cap = max_spend_usd()
    con.print(f"[bold]Total with {int(b['budget']['contingency']*100)}% contingency: ${total:.2f}[/] — cap ${cap:.2f} "
              + ("[green]within cap[/]" if total <= cap else "[red]EXCEEDS CAP — reduce examples or raise cap explicitly[/]"))


@app.command("build-tasks")
def build_tasks(deterministic: int = typer.Option(200, help="numeric/date tasks with code-computed gold"),
                seed: int = 42,
                mix: str = typer.Option("legacy", help="legacy (4 original templates) | new (weighted to RETA/Beckham/tarifa plana)"),
                start_idx: Optional[int] = typer.Option(None, help="id index offset for --mix new (default: number of existing deterministic tasks, so repeated runs append new ids)")):
    """Create deterministic tax/deadline tasks (no API) and append to the task file (only new ids are added)."""
    from .data.builder import append_tasks, deterministic_tasks
    from .telemetry import read_jsonl

    path = dataset_cfg()["paths"]["tasks"]
    if mix == "new" and start_idx is None:
        start_idx = sum(1 for r in read_jsonl(repo_path(path)) if r.get("origin") == "deterministic") if repo_path(path).exists() else 0
    tasks = deterministic_tasks(deterministic, seed, mix=mix, start_idx=start_idx or 0)
    n = append_tasks(path, tasks)
    con.print(f"appended {n} deterministic tasks (mix={mix}, start_idx={start_idx or 0})")


@app.command("oracle-answers")
def oracle_answers(limit: Optional[int] = typer.Option(None, help="max answers to write"),
                   regenerate: bool = typer.Option(False, help="overwrite existing oracle answers")):
    """Write code-computed (no LLM) answers for deterministic tasks that have no answer yet, into the teacher store.

    Rows get model=oracle-code and teacher_channel=deterministic_oracle, then data/raw/teacher.jsonl is re-exported,
    so `validate` and `prepare-data --freeze-eval` treat them like any teacher row."""
    from .teacher.anthropic_client import CallResult
    from .teacher.generator import Generator, export_raw, load_tasks
    from .teacher.oracle import CHANNEL, MODEL, SUPPORTED, oracle_answer

    gen = Generator(0, dry_run=True)
    n_ok = n_skip = 0
    for t in load_tasks():
        if limit is not None and n_ok >= limit:
            break
        if t.origin != "deterministic" or t.template_family not in SUPPORTED:
            continue
        job_id = f"a:{gen.pv}:{t.task_id}"
        if gen.store.done(job_id) and not regenerate:
            n_skip += 1
            continue
        ans = oracle_answer(t)
        raw = json.dumps(ans, ensure_ascii=False)
        res = CallResult(model=MODEL, parsed=ans, raw_text=raw, stop_reason="oracle", usage={"input_tokens": 0, "output_tokens": 0},
                         cost_usd=0.0, latency_s=0.0)
        gen.store.save(job_id, "answers", t.task_id, gen.pv, {"model": MODEL, "channel": CHANNEL, "effort": "none"}, res)
        n_ok += 1
    rows = export_raw(gen.store, dataset_cfg()["paths"]["raw"])
    con.print_json(json.dumps({"oracle_written": n_ok, "skipped_existing": n_skip, "exported_raw_rows": rows}))


@app.command()
def generate(stage: str = typer.Option("all", help="questions | answers | critique | all"),
             examples: int = typer.Option(100, help="target number of answered examples"),
             per_chunk: int = typer.Option(6, help="questions generated per BOE chunk"),
             max_spend_usd_: Optional[float] = typer.Option(None, "--max-spend-usd", help="hard cap (all API stages)"),
             dry_run: bool = typer.Option(False, help="plan + estimate only, no API calls"),
             estimate_only: bool = typer.Option(False, help="alias of --dry-run"),
             resume: bool = typer.Option(True, help="skip jobs already successful (default)"),
             yes: bool = typer.Option(False, help="confirm a run whose estimate exceeds the cap")):
    """Teacher generation with checkpoint/resume, retries and a hard budget cap."""
    from .data.builder import append_tasks, load_chunks, sample_chunks_for_questions
    from .teacher.generator import Generator, export_raw, load_tasks, questions_to_tasks

    dry = dry_run or estimate_only
    if local_only() and not dry:
        raise typer.BadParameter("LOCAL_ONLY=1 — external teacher calls disabled")
    cap = max_spend_usd_ if max_spend_usd_ is not None else max_spend_usd()
    ds = dataset_cfg()
    gen = Generator(cap, dry_run=dry, regenerate=not resume)
    chunks = load_chunks()
    by_id = {c.chunk_id: c for c in chunks}
    out = {}
    det = [t for t in load_tasks() if t.origin == "deterministic"]
    n_llm = max(0, examples - min(len(det), int(examples * 0.27)))
    if stage in ("questions", "all"):
        n_chunks = max(1, -(-n_llm // per_chunk))
        picked = sample_chunks_for_questions([c for c in chunks if not c.law_id.startswith("CURATED")], n_chunks)
        out["questions"] = gen.run(gen.question_jobs(picked, per_chunk))
        if not dry:
            append_tasks(ds["paths"]["tasks"], questions_to_tasks(gen.store, by_id, ds["as_of_date"]))
    if stage in ("answers", "all"):
        tasks = load_tasks()
        det = [t for t in tasks if t.origin == "deterministic"][: int(examples * 0.27)]
        llm = [t for t in tasks if t.origin != "deterministic"][: examples - len(det)]
        if dry and not llm:
            con.print("[yellow]dry-run: no LLM questions yet — estimating answers from the target count[/]")
        out["answers"] = gen.run(gen.answer_jobs(det + llm))
        if dry and not llm and n_llm:
            from .economics.pricing import estimate_generation

            e = estimate_generation(teacher_cfg()["bulk_model"], n_llm, effort=teacher_cfg()["bulk_effort"])
            out["answers"]["planned_cost_usd_llm_questions_not_yet_generated"] = e.cost_usd
    if stage in ("critique", "all"):
        out["critique"] = gen.run(gen.critique_jobs({t.task_id: t for t in load_tasks()}))
    if not dry:
        n = export_raw(gen.store, ds["paths"]["raw"])
        out["exported_raw_rows"] = n
    out["spent_usd_total"] = round(gen.store.spent(), 4)
    con.print_json(json.dumps(out, default=str))


def _frozen_ids() -> tuple[set[str], set[str]]:
    """(chunk_ids, task_ids) of the frozen eval files; rows built from them are dropped by `prepare-data --freeze-eval`."""
    from .telemetry import read_jsonl

    ds = dataset_cfg()["paths"]
    chunks, tasks = set(), set()
    for k in ("validation", "test", "ood", "gold"):
        p = repo_path(ds[k])
        if p.exists():
            for r in read_jsonl(p):
                chunks.add(r["task"]["source"]["chunk_id"])
                tasks.add(r["task"]["task_id"])
    return chunks, tasks


def _session_jobs(gen, stage: str, examples: int, per_chunk: int, det_fraction: float = 0.27,
                  laws: Optional[str] = None, all_pending: bool = False):
    """Same task selection as `generate`, for the session-teacher channel.

    questions: chunks of `laws` (comma list of law_ids; default all), minus chunks used by the frozen eval files and
      chunks that already have >= per_chunk questions in the task file.
    answers: `examples` NEW tasks (no ok answer in the store yet); deterministic share = det_fraction; tasks built from
      frozen eval chunks are skipped. `all_pending=True` returns every task (used by teacher-import to resolve job ids)."""
    from .data.builder import load_chunks, sample_chunks_for_questions
    from .teacher.generator import load_tasks

    tasks_exist = repo_path(dataset_cfg()["paths"]["tasks"]).exists()
    frozen_chunks, frozen_tasks = _frozen_ids()
    if stage == "questions":
        all_tasks = load_tasks() if tasks_exist else []
        det = [t for t in all_tasks if t.origin == "deterministic"]
        n_llm = max(0, examples - min(len(det), int(examples * det_fraction)))
        have: dict[str, int] = {}
        for t in all_tasks:
            if t.origin != "deterministic":
                have[t.source.chunk_id] = have.get(t.source.chunk_id, 0) + 1
        wanted = {x.strip() for x in laws.split(",")} if laws else None
        chunks = [c for c in load_chunks() if not c.law_id.startswith("CURATED")
                  and (wanted is None or c.law_id in wanted)
                  and c.chunk_id not in frozen_chunks and have.get(c.chunk_id, 0) < per_chunk]
        if not chunks:
            return []
        return list(gen.question_jobs(sample_chunks_for_questions(chunks, max(1, -(-n_llm // per_chunk))), per_chunk))
    tasks = load_tasks()
    if stage == "answers":
        if all_pending:
            return list(gen.answer_jobs(tasks))
        pending = [t for t in tasks if not gen.store.done(f"a:{gen.pv}:{t.task_id}") and t.task_id not in frozen_tasks
                   and not (t.origin != "deterministic" and t.source.chunk_id in frozen_chunks)]
        det = [t for t in pending if t.origin == "deterministic"][: int(examples * det_fraction)]
        llm = [t for t in pending if t.origin != "deterministic"][: examples - len(det)]
        return list(gen.answer_jobs(det + llm))
    return list(gen.critique_jobs({t.task_id: t for t in tasks}))


@app.command("teacher-export")
def teacher_export(stage: str = typer.Option(..., help="questions | answers | critique"),
                   examples: int = typer.Option(100), per_chunk: int = 6, batch_size: int = 40,
                   det_fraction: float = typer.Option(0.27, help="share of code-verified deterministic tasks"),
                   question_model: Optional[str] = typer.Option(None, help="override model for the questions stage"),
                   laws: Optional[str] = typer.Option(None, help="questions stage: comma list of law_ids to sample chunks from")):
    """Export pending teacher jobs to data/session_teacher/inbox for a Claude Code session (no API key)."""
    from .teacher.generator import Generator
    from .teacher.session_teacher import export_jobs

    gen = Generator(0, dry_run=True)
    jobs = _session_jobs(gen, stage, examples, per_chunk, det_fraction, laws)
    if question_model and stage == "questions":
        jobs = [j[:3] + (question_model,) + j[4:] for j in jobs]
    paths = export_jobs(gen.store, jobs, gen.system, batch_size)
    con.print_json(json.dumps({"jobs": len(jobs), "batches": [str(p) for p in paths]}))


@app.command("teacher-import")
def teacher_import(stage: str = typer.Option(..., help="questions | answers | critique"),
                   examples: int = typer.Option(100), per_chunk: int = 6,
                   det_fraction: float = typer.Option(0.27, help="must match teacher-export")):
    """Validate + import session-teacher outputs (outbox) into the teacher store, then export raw."""
    from .data.builder import append_tasks, load_chunks
    from .teacher.generator import Generator, export_raw, load_tasks, questions_to_tasks
    from .teacher.session_teacher import import_outputs

    gen = Generator(0, dry_run=True)
    jobs = _session_jobs(gen, stage, examples, per_chunk, det_fraction, all_pending=True) if stage == "answers" \
        else _session_jobs(gen, stage, examples, per_chunk, det_fraction)
    index = {j[0]: j for j in jobs}
    if stage == "questions":  # accept any chunk's question job, not only the current sample
        from .data.builder import load_chunks as lc
        index = {j[0]: j for j in gen.question_jobs(lc(), per_chunk)}
    out = import_outputs(gen.store, index, gen.pv, stage=stage)
    if stage == "questions":
        have = {t.task_id for t in load_tasks()} if repo_path(dataset_cfg()["paths"]["tasks"]).exists() else set()
        new = [t for t in questions_to_tasks(gen.store, {c.chunk_id: c for c in load_chunks()}, dataset_cfg()["as_of_date"])
               if t.task_id not in have]
        out["new_tasks"] = append_tasks(dataset_cfg()["paths"]["tasks"], new)
    out["exported_raw_rows"] = export_raw(gen.store, dataset_cfg()["paths"]["raw"])
    con.print_json(json.dumps(out))


@app.command()
def validate(input: Optional[str] = typer.Option(None, help="raw teacher JSONL (default data/raw/teacher.jsonl)")):
    """Schema/evidence/citation/arithmetic checks, quality score, dedupe; writes accepted/rejected."""
    from .data.pipeline import validate as run

    con.print_json(json.dumps(run(input)))


@app.command("prepare-data")
def prepare_data(freeze_eval: bool = typer.Option(False, help="keep current val/test/OOD; new rows go to train only")):
    """Leakage-safe train/validation/test/gold/OOD splits + dataset hash."""
    from .data.pipeline import prepare_data as run

    con.print_json(json.dumps(run(freeze_eval), default=str))


@app.command()
def train(config: str = typer.Option("configs/student_qwen3_4b.yaml"),
          experiment: str = typer.Option("E1", help="E1 (1k), E2 (5k), E3 (10k), E4 (8B)…"),
          max_examples: Optional[int] = typer.Option(None, help="cap training rows (data-scaling runs)"),
          output_dir: Optional[str] = None):
    """QLoRA SFT (+optional Qwen-teacher KD) with OOM fallback ladder."""
    from .training.train_sft import train as run

    meta = run(config, experiment, max_examples, output_dir)
    con.print_json(json.dumps({k: meta[k] for k in ("run_id", "adapter_dir", "train_examples", "train_runtime_s", "vram")}, default=str))


@app.command("rl-sample")
def rl_sample(adapter: str = typer.Option(..., help="artifacts/<adapter> to sample from"),
              out: str = typer.Option("data/rl/samples_E3.jsonl"),
              max_prompts: Optional[int] = typer.Option(None, help="override configs/rl.yaml sample.max_prompts")):
    """Stage A/B: k scored samples per train prompt (resumable)."""
    from .rl.sample import sample

    con.print(str(sample(adapter, out, max_prompts)))


@app.command("rl-build")
def rl_build(samples: str = typer.Option("data/rl/samples_E3.jsonl")):
    """Stage A rows (RFT) and Stage B DPO pairs from scored samples."""
    from .rl.build import build_dpo_pairs, build_rft

    con.print_json(json.dumps({"rft": build_rft(samples), "dpo": build_dpo_pairs(samples)}))


@app.command("rl-dpo")
def rl_dpo(init_adapter: str = typer.Option(...), pairs: str = typer.Option("data/rl/dpo_pairs.jsonl"),
           experiment: str = typer.Option("E5"), output_dir: str = typer.Option(...)):
    """Stage B: DPO (QLoRA) on scorer-ranked pairs."""
    from .training.train_dpo import train_dpo

    meta = train_dpo(init_adapter, pairs, experiment, output_dir)
    con.print_json(json.dumps({k: meta.get(k) for k in ("run_id", "adapter_dir", "train_examples", "steps", "eval_metrics")}, default=str))


@app.command("rl-grpo")
def rl_grpo(init_adapter: str = typer.Option(...), experiment: str = typer.Option("E6"),
            output_dir: str = typer.Option(...)):
    """Stage C: GRPO with verifiable rewards (QLoRA)."""
    from .training.train_grpo import train_grpo

    meta = train_grpo(init_adapter, experiment, output_dir)
    con.print_json(json.dumps({k: meta.get(k) for k in ("run_id", "adapter_dir", "train_examples", "steps")}, default=str))


@app.command()
def evaluate(model: str = typer.Option(..., help="base | artifacts/<adapter> | claude:<model>@<effort>"),
             split: str = typer.Option("test", help="test | gold | ood | validation"),
             mode: str = typer.Option("no_think", help="local: no_think | think | rag_agent | schema_prompt (JSON schema shown in prompt)"),
             max_items: Optional[int] = None, passk: bool = typer.Option(False, help="also sample n for pass@k/pass^k"),
             max_spend_usd_: Optional[float] = typer.Option(None, "--max-spend-usd")):
    """Run + score one model on an ES-ImmTax split."""
    from .evaluation.run_eval import evaluate as run

    m = run(model, split, mode, max_items, passk, max_spend_usd_)
    con.print_json(json.dumps({k: m.get(k) for k in ("label", "split", "n", "score", "success_rate", "schema_validity",
                                                     "evidence_validity", "critical_error_rate", "ece",
                                                     "latency_p50_s", "total_cost_usd")}, default=str))


@app.command("bench-general")
def bench_general(model: str = typer.Option("base", help="base | artifacts/<adapter>"),
                  limit: Optional[int] = None, tasks: Optional[str] = typer.Option(None, help="comma list")):
    """lm-evaluation-harness regression suite (IFEval, MMLU-Pro, GSM8K, MGSM-es, Global-MMLU-es, GPQA)."""
    import yaml

    from .benchmarks.lm_eval_runner import run

    s = yaml.safe_load(repo_path("configs/student_qwen3_4b.yaml").read_text())["student"]
    adapter = None if model == "base" else str(repo_path(model))
    label = "base" if model == "base" else repo_path(model).name
    con.print_json(json.dumps(run(s["model_id"], adapter, label, tasks.split(",") if tasks else None, limit)))


@app.command("bench-legalbench")
def bench_legalbench(model: str = typer.Option("base")):
    """Small LegalBench subset (general legal reasoning)."""
    import yaml

    from .benchmarks.legalbench import run_local
    from .serving.inference import HFBackend

    s = yaml.safe_load(repo_path("configs/student_qwen3_4b.yaml").read_text())["student"]
    adapter = None if model == "base" else str(repo_path(model))
    label = "base" if model == "base" else repo_path(model).name
    con.print_json(json.dumps(run_local(HFBackend(s["model_id"], adapter=adapter, max_new_tokens=32), label)))


@app.command()
def report():
    """Write reports/*.md, metrics.json, per_task_metrics.csv and dashboard_data.json."""
    from .evaluation.report import build

    d = build()
    con.print(f"runs: {len(d['runs'])} · training runs: {len(d['training'])} · API spend ${d['api_spend']['total_usd']:.2f}")
    con.print("open the dashboard: lexdistill dashboard")


@app.command()
def dashboard(port: int = 8765, demo: bool = typer.Option(False, help="load the SYNTHETIC demo fixture")):
    """Serve the interactive results dashboard locally."""
    import functools
    import http.server
    import shutil
    import webbrowser

    root = repo_path("dashboard")
    data = repo_path("fixtures/demo_dashboard_data.json") if demo else repo_path("reports/dashboard_data.json")
    if not data.exists():
        raise typer.BadParameter(f"{data} missing — run `lexdistill report` (or use --demo)")
    dst = root / "dashboard_data.json"
    dst.unlink(missing_ok=True)
    try:  # symlink so a later `lexdistill report` shows up on refresh without restarting the server
        dst.symlink_to(data.resolve())
    except OSError:
        shutil.copy(data, dst)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    url = f"http://127.0.0.1:{port}/"
    con.print(f"serving {root} at {url} ({'DEMO' if demo else 'real'} data) — Ctrl+C to stop")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    http.server.ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()


@app.command()
def breakeven(model: str = typer.Option("claude-opus-5-5"), prompt_tokens: int = 2600, completion_tokens: int = 900,
              one_time_cost: Optional[float] = typer.Option(None, help="default: measured teacher spend"),
              power_w: Optional[float] = typer.Option(None, help="measured GPU W during inference"),
              usd_per_kwh: Optional[float] = typer.Option(None, help="your electricity price"),
              seconds_per_request: float = 6.0, fallback: float = 0.1):
    """Teacher-only vs student vs hybrid cost and break-even requests."""
    from .economics.break_even import StudentCosts, break_even_requests, hybrid_cost_per_request, teacher_cost_per_request
    from .evaluation.report import api_spend

    otc = one_time_cost if one_time_cost is not None else api_spend()["total_usd"]
    t = teacher_cost_per_request(model, prompt_tokens, completion_tokens)
    s = StudentCosts(power_w / 1000 if power_w else None, usd_per_kwh, seconds_per_request).variable_cost_per_request()
    out = {"teacher_cost_per_request": t, "teacher_cost_per_1k": t * 1000, "one_time_cost": otc,
           "student_variable_cost_per_request": s}
    if s is not None:
        h = hybrid_cost_per_request(t, s, fallback)
        out.update({"hybrid_cost_per_request": h, "break_even_requests_student": break_even_requests(otc, t, s),
                    "break_even_requests_hybrid": break_even_requests(otc, t, h)})
    else:
        out["note"] = "student variable cost unknown: pass --power-w and --usd-per-kwh (never assumed)"
    con.print_json(json.dumps(out))


@app.command()
def ask(question: str, scenario: str = "", task_type: str = "statute_qa",
        adapter: Optional[str] = typer.Option(None, help="artifacts/<adapter>; default base model")):
    """Ask the local RAG agent a question (GPU machine)."""
    import yaml

    from .serving.agent import Agent
    from .serving.inference import HFBackend

    s = yaml.safe_load(repo_path("configs/student_qwen3_4b.yaml").read_text())["student"]
    agent = Agent(HFBackend(s["model_id"], adapter=str(repo_path(adapter)) if adapter else None))
    con.print_json(json.dumps(agent.ask(question, scenario, task_type), ensure_ascii=False, default=str))


@app.command()
def serve(adapter: Optional[str] = None, host: str = "127.0.0.1", port: int = 8000):
    """Local FastAPI inference server (POST /ask)."""
    import os

    import uvicorn

    if adapter:
        os.environ["LEXDISTILL_ADAPTER"] = str(repo_path(adapter))
    uvicorn.run("legal_distill.serving.api:app", host=host, port=port)


if __name__ == "__main__":
    app()
