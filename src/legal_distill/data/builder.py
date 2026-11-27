"""Build task records (prompts) for teacher generation and evaluation.

Two sources of tasks:
  * deterministic generators (tax_computation, deadline_calendar): fictional
    persona facts are sampled in code and the gold answer is computed by the
    independent verifiers in `legal_distill.verify` — no model involved;
  * LLM question generation (other task types): the bulk teacher writes
    fictional scenarios + questions grounded in one BOE chunk (see
    teacher/generator.py, stage "questions").
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from ..config import dataset_cfg, repo_path
from ..telemetry import read_jsonl
from ..verify import dates as D
from ..verify import tax_calc as T
from .schemas import SourceChunk, TaskRecord

NAMES = ["Lucía", "Omar", "Mei", "Andrés", "Priya", "Kwame", "Sofía", "Yuki", "Mateo", "Amara",
         "Ivan", "Fatima", "Chloe", "Diego", "Nadia", "Tom", "Aylin", "Rafael", "Leila", "Jonas"]
NATIONALITIES = ["argentina", "marroquí", "china", "colombiana", "india", "ghanesa", "venezolana",
                 "japonesa", "mexicana", "nigeriana", "ucraniana", "pakistaní", "estadounidense",
                 "brasileña", "filipina", "británica", "turca", "peruana", "alemana", "francesa"]
CURATED_CALENDAR_ID = "CURATED-AEAT-CALENDAR"


def load_chunks(path: str | Path | None = None) -> list[SourceChunk]:
    path = repo_path(path or Path(dataset_cfg()["paths"]["corpus"]) / "chunks.jsonl")
    return [SourceChunk(**{k: v for k, v in r.items() if k in SourceChunk.model_fields}) for r in read_jsonl(path)]


def find_chunk(chunks: list[SourceChunk], law_id: str, article_prefix: str) -> SourceChunk | None:
    for c in chunks:
        if c.law_id == law_id and any(a.startswith(article_prefix) for a in c.articles):
            return c
    return None


def article_source(chunks: list[SourceChunk], law_id: str, article: str | list[str], max_chars: int = 9000) -> SourceChunk | None:
    """Merge every chunk holding `article` (long articles are split across chunks)
    so a numeric task's SOURCE contains the whole rule (e.g. art. 110 RIRPF incl.
    the withholding deduction in its last paragraph)."""
    wanted = [article] if isinstance(article, str) else article
    parts = [c for c in chunks if c.law_id == law_id and any(a == w or a.startswith(w + ".") for a in c.articles for w in wanted)]
    if not parts:
        return None
    text, used = [], []
    for c in parts:
        if sum(len(t) for t in text) + len(c.text) > max_chars and text:
            break
        text.append(c.text)
        used.append(c)
    first = used[0]
    return first.model_copy(update={"chunk_id": "+".join(c.chunk_id for c in used), "text": "\n".join(text),
                                    "articles": sorted({a for c in used for a in c.articles})})


def curated_calendar_chunk() -> SourceChunk:
    text = (repo_path("data/reference/aeat_calendar_note.md")).read_text(encoding="utf-8")
    return SourceChunk(
        chunk_id=f"{CURATED_CALENDAR_ID}#c0000", law_id=CURATED_CALENDAR_ID,
        law_title="Nota curada: calendario de autoliquidaciones trimestrales (AEAT) y cómputo de plazos",
        articles=["Plazos trimestrales", "Cómputo de plazos"], text=text, version_date="2026-11-28",
        url="https://sede.agenciatributaria.gob.es/Sede/calendario-contribuyente.html",
        license="project-authored summary citing Orden HAC/3625/2003, Orden EHA/672/2007, Ley 39/2015 art. 30",
    )


def _tid(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


def _money(x: float, lang: str) -> str:
    s = f"{x:,.2f}"
    return (s.replace(",", "X").replace(".", ",").replace("X", ".") + " €") if lang == "es" else f"€{s}"


# ---------------------------------------------------- deterministic numeric tasks
def gen_irpf130(rng: random.Random, src: SourceChunk, as_of: str, idx: int) -> TaskRecord:
    lang = rng.choice(["es", "en"])
    name, nat = rng.choice(NAMES), rng.choice(NATIONALITIES)
    q = rng.choice(["Q1", "Q2", "Q3", "Q4"])
    n_q = int(q[1])
    ing = round(rng.uniform(6000, 22000) * n_q, 2)
    gas = round(ing * rng.uniform(0.15, 0.45), 2)
    prev = 0.0 if n_q == 1 else round(max(0, 0.2 * (ing - gas) * (n_q - 1) / n_q * rng.uniform(0.6, 1.0)), 2)
    ret = round(ing * rng.choice([0, 0, 0.05, 0.1]) * 0.15, 2)
    exp = T.irpf_130(ing, gas, prev, ret)
    if lang == "es":
        sc = (f"{name}, de nacionalidad {nat}, trabaja por cuenta propia en estimación directa en Madrid. Sus rendimientos "
              f"netos del año anterior superaron 12.000 €. Datos acumulados del 1 de enero al cierre del {q} del año: "
              f"ingresos {_money(ing, lang)}, gastos deducibles {_money(gas, lang)}, pagos fraccionados que "
              f"correspondió ingresar en los trimestres anteriores {_money(prev, lang)}, retenciones soportadas {_money(ret, lang)}.")
        qu = f"¿Cuánto debe ingresar {name} en el Modelo 130 del {q}?"
    else:
        sc = (f"{name}, a {nat} national, is self-employed (estimación directa) in Madrid. Prior-year net income "
              f"exceeded €12,000. Year-to-date figures at the end of {q}: income {_money(ing, lang)}, deductible "
              f"expenses {_money(gas, lang)}, instalments already paid in earlier quarters {_money(prev, lang)}, "
              f"withholdings suffered {_money(ret, lang)}.")
        qu = f"How much does {name} have to pay with Modelo 130 for {q}?"
    return TaskRecord(task_id=_tid("130", idx), task_type="tax_computation", language=lang, question=qu, scenario=sc,
                      source=src, template_family="irpf_130", as_of_date=as_of, origin="deterministic",
                      expected={"computation_type": "irpf_130_quarter", **exp})


def gen_iva303(rng: random.Random, src: SourceChunk, as_of: str, idx: int) -> TaskRecord:
    lang = rng.choice(["es", "en"])
    name = rng.choice(NAMES)
    b21 = round(rng.uniform(3000, 30000), 2)
    b10 = round(rng.choice([0, 0, rng.uniform(500, 5000)]), 2)
    sop = round((b21 * 0.21 + b10 * 0.10) * rng.uniform(0.05, 1.3), 2)
    exp = T.iva_303({0.21: b21, 0.10: b10} if b10 else {0.21: b21}, sop)
    extra_es = f" y {_money(b10, 'es')} sujetos al tipo reducido del 10 %" if b10 else ""
    extra_en = f" and {_money(b10, 'en')} subject to the 10% reduced rate" if b10 else ""
    if lang == "es":
        sc = (f"{name} trabaja por cuenta propia en régimen general de IVA (península). En el trimestre ha facturado "
              f"{_money(b21, 'es')} de base imponible al tipo general{extra_es}. El IVA soportado deducible "
              f"del trimestre es {_money(sop, 'es')}. No hay cuotas a compensar de periodos anteriores.")
        qu = "¿Cuál es el resultado de la autoliquidación del Modelo 303 de este trimestre?"
    else:
        sc = (f"{name} is self-employed under the general VAT regime (mainland Spain). This quarter they invoiced a "
              f"taxable base of {_money(b21, 'en')} at the general rate{extra_en}. Deductible input VAT for the "
              f"quarter is {_money(sop, 'en')}. No amounts carried forward from earlier periods.")
        qu = "What is the result of this quarter's Modelo 303 return?"
    return TaskRecord(task_id=_tid("303", idx), task_type="tax_computation", language=lang, question=qu, scenario=sc,
                      source=src, template_family="iva_303", as_of_date=as_of, origin="deterministic",
                      expected={"computation_type": "iva_303_quarter", **exp})


def gen_invoice(rng: random.Random, src: SourceChunk, as_of: str, idx: int) -> TaskRecord:
    lang = rng.choice(["es", "en"])
    name = rng.choice(NAMES)
    base = round(rng.uniform(300, 8000), 2)
    new = rng.random() < 0.4
    exp = T.retencion_factura(base, 0.21, new)
    if lang == "es":
        start = "Inició su actividad profesional este año" if new else "Lleva más de cinco años de actividad"
        sc = (f"{name} es profesional (actividad del art. 95 RIRPF) y factura a una empresa española. {start}. "
              f"Base imponible de la factura: {_money(base, 'es')}; IVA al tipo general.")
        qu = "¿Qué importe total cobrará de la factura tras aplicar IVA y retención de IRPF?"
    else:
        start = "They started the professional activity this year" if new else "They have been active for over five years"
        sc = (f"{name} is a professional (activity under art. 95 RIRPF) invoicing a Spanish company. {start}. "
              f"Invoice taxable base: {_money(base, 'en')}; general VAT rate.")
        qu = "What total amount will they collect after VAT and IRPF withholding?"
    return TaskRecord(task_id=_tid("ret", idx), task_type="tax_computation", language=lang, question=qu, scenario=sc,
                      source=src, template_family="retencion_factura", as_of_date=as_of, origin="deterministic",
                      expected={"computation_type": "retencion_factura", **exp})


def gen_deadline(rng: random.Random, src: SourceChunk, as_of: str, idx: int) -> TaskRecord:
    lang = rng.choice(["es", "en"])
    name = rng.choice(NAMES)
    year = rng.choice([2025, 2026, 2027])
    q = rng.choice(["Q1", "Q2", "Q3", "Q4"])
    due = D.quarterly_deadline(year, q).isoformat()
    if lang == "es":
        sc = (f"{name} trabaja por cuenta propia y presenta el Modelo 303 y el Modelo 130 sin domiciliación bancaria. "
              "A efectos del cálculo, considere inhábiles solo los sábados, domingos y festivos nacionales.")
        qu = f"¿Cuál es el último día para presentar los modelos 303 y 130 del {q} de {year}?"
    else:
        sc = (f"{name} is self-employed and files Modelo 303 and Modelo 130 without direct debit. "
              "For this calculation, treat only Saturdays, Sundays and national holidays as non-working days.")
        qu = f"What is the last day to file Modelo 303 and 130 for {q} {year}?"
    return TaskRecord(task_id=_tid("cal", idx), task_type="deadline_calendar", language=lang, question=qu, scenario=sc,
                      source=src, template_family="quarterly_calendar", as_of_date=as_of, origin="deterministic",
                      expected={"due_date": due, "forms": ["Modelo 303", "Modelo 130"], "period": f"{year}-{q}"})


def deterministic_tasks(n: int, seed: int = 42, chunks: list[SourceChunk] | None = None) -> list[TaskRecord]:
    ds = dataset_cfg()
    as_of = ds["as_of_date"]
    rng = random.Random(seed)
    chunks = chunks if chunks is not None else load_chunks()
    srcs = {
        "irpf130": article_source(chunks, "BOE-A-2007-6820", "Artículo 110"),
        "iva303": article_source(chunks, "BOE-A-1992-28740", ["Artículo 90", "Artículo 91"], max_chars=6000),
        "invoice": article_source(chunks, "BOE-A-2007-6820", "Artículo 95", max_chars=4000),
        "deadline": curated_calendar_chunk(),
    }
    gens = {"irpf130": gen_irpf130, "iva303": gen_iva303, "invoice": gen_invoice, "deadline": gen_deadline}
    missing = [k for k, v in srcs.items() if v is None]
    if missing:
        raise RuntimeError(f"corpus lacks source articles for {missing}; run `lexdistill corpus` first")
    out = []
    keys = list(gens)
    for i in range(n):
        k = keys[i % len(keys)]
        out.append(gens[k](rng, srcs[k], as_of, i))
    return out


def sample_chunks_for_questions(chunks: list[SourceChunk], n_chunks: int, seed: int = 42) -> list[SourceChunk]:
    """Stratified by law so every source contributes."""
    rng = random.Random(seed)
    by_law: dict[str, list[SourceChunk]] = {}
    for c in chunks:
        by_law.setdefault(c.law_id, []).append(c)
    for v in by_law.values():
        rng.shuffle(v)
    picked: list[SourceChunk] = []
    while len(picked) < n_chunks and any(by_law.values()):
        for law in sorted(by_law):
            if by_law[law] and len(picked) < n_chunks:
                picked.append(by_law[law].pop())
    return picked


def append_tasks(path: str | Path, tasks: list[TaskRecord]) -> int:
    path = repo_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = {r["task_id"] for r in read_jsonl(path)}
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for t in tasks:
            if t.task_id in existing:
                continue
            f.write(json.dumps(t.model_dump(mode="json"), ensure_ascii=False) + "\n")
            n += 1
    return n
