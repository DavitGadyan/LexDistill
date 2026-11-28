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
import re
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


# ------------------------------------------------ new-topic deterministic generators
RETA_LAW = "BOE-A-2022-12482"
MONTHS_ES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
             "noviembre", "diciembre"]
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December"]
_RETA_ROW = re.compile(r"Tramo (\d+)\.\n([^\n]+)\n(\d{1,3}(?:\.\d{3})*,\d{2})\n(\d{1,3}(?:\.\d{3})*(?:,\d{2})?)")


def _es_num(s: str) -> float:
    return float(s.replace(".", "").replace(",", "."))


def parse_reta_block(text: str) -> list[dict]:
    """Parse one year's RETA table block (as printed in the BOE chunk) into rows.

    Returns dicts {table, tramo, base_min, base_max, row_text}; `row_text` is the exact 4-line
    substring of `text` (usable as an evidence quote)."""
    general_at = text.find("Tabla general.")
    rows = []
    for m in _RETA_ROW.finditer(text):
        rows.append({"table": "reducida" if general_at < 0 or m.start() < general_at else "general",
                     "tramo": int(m.group(1)), "base_min": _es_num(m.group(3)), "base_max": _es_num(m.group(4)),
                     "row_text": m.group(0)})
    return rows


def reta_source(chunks: list[SourceChunk], year: int) -> SourceChunk | None:
    """DT 1ª RDL 13/2022 apdo. 2: intro paragraph + only the requested year's table (<=9000 chars)."""
    parts = [c for c in chunks if c.law_id == RETA_LAW and c.articles == ["Disposición transitoria primera"]]
    parts.sort(key=lambda c: c.chunk_id)
    if not parts:
        return None
    pieces = []
    for i, c in enumerate(parts):
        t = c.text
        if i > 0 and t.startswith("Disposición transitoria primera\n"):
            t = t[len("Disposición transitoria primera\n"):]  # repeated running header at a chunk boundary
        pieces.append(t)
    full = "\n".join(pieces)
    i0, i1 = full.find("2. Los trabajadores"), full.find("Conforme lo dispuesto en el párrafo anterior")
    head = full[:full.find("\n")] + "\n" + full[i0:full.find("\n", i1)]
    y0 = full.find(f"Tramos de rendimientos netos {year}")
    if i0 < 0 or i1 < 0 or y0 < 0:
        return None
    y1 = full.find("Tramos de rendimientos netos", y0 + 10)
    if y1 < 0:
        y1 = full.find("\n3. Antes del 1 de enero de 2026", y0)
    block = full[y0:y1].rstrip()
    used = [c for c in parts if c.chunk_id.split("#")[-1] in ("c0054", "c0055" if year == 2025 else "c0054")]
    return parts[0].model_copy(update={"chunk_id": "+".join(c.chunk_id for c in used),
                                       "text": head + "\n" + block, "articles": ["Disposición transitoria primera"]})


def _reta_year_pool(year: int) -> list[tuple]:
    return T.params()["reta"]["years"][year]["tramos"]


def gen_reta(rng: random.Random, srcs: dict, as_of: str, idx: int) -> TaskRecord:
    lang = rng.choice(["es", "en"])
    name, nat = rng.choice(NAMES), rng.choice(NATIONALITIES)
    year = rng.choices([2023, 2024, 2025], weights=[0.25, 0.3, 0.45])[0]
    rows = _reta_year_pool(year)
    row = rng.choice(rows)
    table, tramo, upper, bmin, bmax = row
    lower = 0.0 if (table, tramo) == ("reducida", 1) else float(next(
        r[2] for r in rows if (r[0], r[1]) == (("reducida", tramo - 1) if table == "reducida" else (("general", tramo - 1) if tramo > 1 else ("reducida", 3)))))
    hi = float(upper) if upper != float("inf") else 9000.0
    lo = max(lower + 0.01, 400.0) if lower == 0.0 else lower + 0.01
    income = round(rng.uniform(lo, hi), 2)
    if rng.random() < 0.04:  # boundary cases: the upper bound itself
        income = hi if hi != 9000.0 and (table, tramo) != ("reducida", 3) else income
    income = min(income, hi - 0.01) if (table, tramo) == ("reducida", 3) else income
    chosen = None if rng.random() < 0.45 else round(rng.uniform(bmin, bmax), 2)
    exp = T.reta_cuota(income, chosen, year=year)
    rate_pct = exp["contribution_rate"] * 100
    src = srcs[year]
    if lang == "es":
        rate_s = f"{rate_pct:.1f}".replace(".", ",")
        base_s = (f"Elige cotizar por la base mínima que le corresponda según su tramo" if chosen is None
                  else f"Elige una base de cotización mensual de {_money(chosen, 'es')}, dentro de los límites de su tramo")
        sc = (f"{name}, de nacionalidad {nat}, es trabajador autónomo persona física, dado de alta en el RETA durante "
              f"todo {year}, sin bonificaciones ni cuota reducida. Calcula que sus rendimientos netos mensuales medios "
              f"de {year} serán de {_money(income, 'es')}. {base_s}. Suponga un tipo de cotización total del "
              f"{rate_s} % (dato del enunciado; no figura en la fuente).")
        qu = f"¿Qué cuota mensual de autónomos le corresponde pagar a {name} en {year} según el sistema de cotización por ingresos reales?"
    else:
        rate_s = f"{rate_pct:.1f}"
        base_s = (f"They choose to contribute on the minimum base of their income bracket" if chosen is None
                  else f"They choose a monthly contribution base of {_money(chosen, 'en')}, within the limits of their bracket")
        sc = (f"{name}, a {nat} national, is a self-employed individual registered in the RETA for the whole of {year}, "
              f"with no discounts or reduced flat fee. Their average monthly net income (rendimientos netos) for {year} is "
              f"expected to be {_money(income, 'en')}. {base_s}. Assume a total contribution rate of {rate_s}% "
              f"(given in the question; not stated in the source).")
        qu = f"What monthly self-employed (RETA) contribution does {name} owe in {year} under the income-based contribution system?"
    return TaskRecord(task_id=_tid("reta", idx), task_type="tax_computation", language=lang, question=qu, scenario=sc,
                      source=src, template_family="reta_cuota", as_of_date=as_of, origin="deterministic",
                      expected={"computation_type": "reta_cuota", **exp, "monthly_net_income": income,
                                "chosen_base": chosen})


def gen_beckham(rng: random.Random, src: SourceChunk, as_of: str, idx: int) -> TaskRecord:
    lang = rng.choice(["es", "en"])
    name, nat = rng.choice(NAMES), rng.choice(NATIONALITIES)
    u = rng.random()
    gross = round(rng.uniform(25_000, 200_000) if u < 0.55 else rng.uniform(200_000, 600_000) if u < 0.85
                  else rng.uniform(600_000.5, 1_800_000), 2)
    nomad = rng.random() < 0.5
    withholding = rng.random() < 0.3
    exp = T.beckham_tax(gross)
    exp = {**exp, "result_label": "retención total anual" if withholding else exp["result_label"]}
    if lang == "es":
        who = (f"{name}, de nacionalidad {nat}, se ha trasladado a España con el visado de teletrabajo de carácter "
               f"internacional y trabaja a distancia, por cuenta ajena, para una empresa extranjera (nómada digital)"
               if nomad else
               f"{name}, de nacionalidad {nat}, se ha desplazado a España por un contrato de trabajo con una empresa española")
        sc = (f"{who}. Cumple todos los requisitos del régimen especial del artículo 93 de la Ley del IRPF y ha ejercido la "
              f"opción de tributar por el Impuesto sobre la Renta de no Residentes. Sus rendimientos del trabajo íntegros "
              f"del año natural son {_money(gross, 'es')}, todos obtenidos en territorio español y satisfechos por un único "
              f"pagador. No tiene otras rentas ni reducciones aplicables, de modo que la base liquidable es igual a esos rendimientos.")
        qu = (f"¿Qué retención total sobre los rendimientos del trabajo debe practicarse a {name} en el año?" if withholding
              else f"¿Cuál es la cuota íntegra que debe pagar {name} por esos rendimientos con el régimen especial?")
    else:
        who = (f"{name}, a {nat} national, moved to Spain on the international teleworking visa and works remotely as an "
               f"employee for a foreign company (digital nomad)" if nomad else
               f"{name}, a {nat} national, moved to Spain under an employment contract with a Spanish company")
        sc = (f"{who}. They meet all the conditions of the special regime in article 93 of the IRPF Law and have opted to be taxed "
              f"under the Non-Resident Income Tax rules. Their gross employment income for the calendar year is "
              f"{_money(gross, 'en')}, all earned in Spain and paid by a single payer. They have no other income or applicable "
              f"reductions, so the taxable base equals that employment income.")
        qu = (f"What total withholding must be applied to {name}'s employment income for the year?" if withholding
              else f"What is the gross tax liability (cuota íntegra) {name} owes on that income under the special regime?")
    return TaskRecord(task_id=_tid("bk", idx), task_type="tax_computation", language=lang, question=qu, scenario=sc,
                      source=src, template_family="beckham_tax", as_of_date=as_of, origin="deterministic",
                      expected={"computation_type": "beckham_tax", **exp, "gross_income": gross, "nomad": nomad,
                                "withholding": withholding})


def gen_tarifa_plana(rng: random.Random, src: SourceChunk, as_of: str, idx: int) -> TaskRecord:
    lang = rng.choice(["es", "en"])
    name, nat = rng.choice(NAMES), rng.choice(NATIONALITIES)
    year = rng.choices([2023, 2024, 2025], weights=[0.3, 0.3, 0.4])[0]
    month = rng.randint(1, 12)
    n_max = min(12, (2025 - year) * 12 + (12 - month + 1))  # stay inside the 2023-2025 window of the 80 EUR rule
    n = rng.randint(1, n_max)
    saving = rng.random() < 0.4
    ordinary = round(rng.uniform(200, 520), 2) if saving else None
    exp = T.tarifa_plana(n, ordinary)
    if lang == "es":
        sc = (f"{name}, de nacionalidad {nat}, causa alta inicial en el RETA con efectos desde el 1 de {MONTHS_ES[month - 1]} de {year}; "
              f"no había estado de alta como autónomo en los dos años anteriores y solicita la cuota reducida en el momento del alta.")
        if saving:
            sc += (f" Suponga que sin la reducción pagaría una cuota ordinaria de {_money(ordinary, 'es')} al mes "
                   f"(dato del enunciado; no figura en la fuente).")
            qu = f"¿Cuánto se ahorra {name} en los primeros {n} meses de actividad con la cuota reducida?"
        else:
            qu = f"¿Cuánto paga {name} en total por cuotas de autónomo durante los primeros {n} meses de actividad?"
    else:
        sc = (f"{name}, a {nat} national, registers for the first time in the RETA with effect from 1 {MONTHS_EN[month - 1]} {year}; "
              f"they had not been registered as self-employed in the previous two years and request the reduced contribution when registering.")
        if saving:
            sc += (f" Assume that without the reduction they would pay an ordinary contribution of {_money(ordinary, 'en')} "
                   f"per month (given in the question; not stated in the source).")
            qu = f"How much does {name} save over the first {n} months of activity thanks to the reduced contribution?"
        else:
            qu = f"How much does {name} pay in total in self-employed contributions during the first {n} months of activity?"
    return TaskRecord(task_id=_tid("tp", idx), task_type="tax_computation", language=lang, question=qu, scenario=sc,
                      source=src, template_family="tarifa_plana", as_of_date=as_of, origin="deterministic",
                      expected={"computation_type": "other", **exp, "start_year": year, "start_month": month})


def gen_deadline_390(rng: random.Random, src: SourceChunk, as_of: str, idx: int) -> TaskRecord:
    lang = rng.choice(["es", "en"])
    name = rng.choice(NAMES)
    year = rng.choice([2024, 2025, 2026, 2027])
    due = D.annual_390_deadline(year).isoformat()
    if lang == "es":
        sc = (f"{name} trabaja por cuenta propia en régimen general de IVA y presenta el resumen anual del IVA (Modelo 390) "
              "sin domiciliación bancaria. A efectos del cálculo, considere inhábiles solo los sábados, domingos y festivos nacionales.")
        qu = f"¿Cuál es el último día para presentar el Modelo 390 del ejercicio {year}?"
    else:
        sc = (f"{name} is self-employed under the general VAT regime and files the annual VAT summary (Modelo 390) without "
              "direct debit. For this calculation, treat only Saturdays, Sundays and national holidays as non-working days.")
        qu = f"What is the last day to file Modelo 390 for the {year} tax year?"
    return TaskRecord(task_id=_tid("c390", idx), task_type="deadline_calendar", language=lang, question=qu, scenario=sc,
                      source=src, template_family="annual_390_calendar", as_of_date=as_of, origin="deterministic",
                      expected={"due_date": due, "forms": ["Modelo 390"], "period": str(year)})


# mixes: share of each generator (the "new" mix favours the new RETA / special-regime topics)
MIX_LEGACY = {"irpf130": 1, "iva303": 1, "invoice": 1, "deadline": 1}
MIX_NEW = {"reta": 0.42, "beckham": 0.29, "tarifa": 0.08, "deadline390": 0.05, "deadline": 0.04,
           "irpf130": 0.05, "iva303": 0.04, "invoice": 0.03}
NEW_FAMILIES = ["reta_cuota", "beckham_tax", "tarifa_plana", "annual_390_calendar"]


def _allocate(n: int, mix: dict[str, float]) -> list[str]:
    tot = sum(mix.values())
    raw = {k: n * v / tot for k, v in mix.items()}
    cnt = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - cnt[k], reverse=True)[: n - sum(cnt.values())]:
        cnt[k] += 1
    return [k for k, c in cnt.items() for _ in range(c)]


def deterministic_tasks(n: int, seed: int = 42, chunks: list[SourceChunk] | None = None,
                        mix: str = "legacy", start_idx: int = 0) -> list[TaskRecord]:
    """`mix="legacy"`: round-robin over the original 4 templates (idx = i, unchanged output for a given seed).
    `mix="new"`: weighted towards RETA/Beckham/tarifa plana; ids use idx = start_idx + i so repeated runs
    with a larger start_idx append new tasks instead of colliding."""
    ds = dataset_cfg()
    as_of = ds["as_of_date"]
    chunks = chunks if chunks is not None else load_chunks()
    srcs = {
        "irpf130": article_source(chunks, "BOE-A-2007-6820", "Artículo 110"),
        "iva303": article_source(chunks, "BOE-A-1992-28740", ["Artículo 90", "Artículo 91"], max_chars=6000),
        "invoice": article_source(chunks, "BOE-A-2007-6820", "Artículo 95", max_chars=4000),
        "deadline": curated_calendar_chunk(),
    }
    gens = {"irpf130": gen_irpf130, "iva303": gen_iva303, "invoice": gen_invoice, "deadline": gen_deadline}
    if mix == "new":
        srcs.update({
            "reta": {y: reta_source(chunks, y) for y in (2023, 2024, 2025)},
            "beckham": article_source(chunks, "BOE-A-2006-20764", "Artículo 93", max_chars=9000),
            "tarifa": find_chunk(chunks, "BOE-A-2007-13409", "Artículo 38 ter"),
            "deadline390": curated_calendar_chunk(),
        })
        gens.update({"reta": gen_reta, "beckham": gen_beckham, "tarifa": gen_tarifa_plana, "deadline390": gen_deadline_390})
    missing = [k for k, v in srcs.items() if v is None or (isinstance(v, dict) and None in v.values())]
    if missing:
        raise RuntimeError(f"corpus lacks source articles for {missing}; run `lexdistill corpus` first")
    if mix == "new":
        rng = random.Random(f"{seed}:{start_idx}")
        order = _allocate(n, MIX_NEW)
        rng.shuffle(order)
    else:
        rng = random.Random(seed)
        keys = list(MIX_LEGACY)
        order = [keys[i % len(keys)] for i in range(n)]
    # in the "new" mix the original templates use a 100000 offset so their ids can never collide with the legacy 0..N ids
    off = {k: (100_000 if mix == "new" and k in MIX_LEGACY else 0) for k in gens}
    return [gens[k](rng, srcs[k], as_of, off[k] + start_idx + i) for i, k in enumerate(order)]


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
