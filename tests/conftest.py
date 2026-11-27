import copy

import pytest

from legal_distill.data.schemas import SourceChunk, TaskRecord

SOURCE = (
    "Artículo 74 bis. Definición.\n"
    "1. Se halla en situación de residencia por teletrabajo de carácter internacional el nacional de un tercer "
    "Estado, autorizado a permanecer en España para ejercer una actividad laboral o profesional a distancia para "
    "empresas radicadas fuera del territorio nacional.\n"
    "Artículo 110. Importe del fraccionamiento.\n"
    "a) el 20 por ciento del rendimiento neto correspondiente al período de tiempo transcurrido."
)


@pytest.fixture
def source():
    return SourceChunk(chunk_id="BOE-A-2013-10074#c0001", law_id="BOE-A-2013-10074", law_title="Ley 14/2013",
                       articles=["Artículo 74 bis", "Artículo 110"], text=SOURCE, url="https://www.boe.es/buscar/act.php?id=BOE-A-2013-10074")


def make_task(source, task_type="statute_qa", **kw):
    base = dict(task_id="t1", task_type=task_type, language="es", question="¿Qué es el teletrabajo internacional?",
                scenario="Mei, china, trabaja en remoto para una empresa de Singapur.", source=source,
                template_family="fam", as_of_date="2026-11-28")
    base.update(kw)
    return TaskRecord(**base)


@pytest.fixture
def task(source):
    return make_task(source)


def quote_ev(text, quote):
    i = text.find(quote)
    return {"quote": quote, "start_char": i, "end_char": i + len(quote)}


@pytest.fixture
def good_answer():
    q = "ejercer una actividad laboral o profesional a distancia"
    return {
        "task_type": "statute_qa", "jurisdiction": "ES", "as_of_date": "2026-11-28", "language": "es",
        "legal_scope": "general_information",
        "answer": "Es la residencia de un nacional de un tercer Estado que trabaja a distancia para empresas extranjeras.",
        "result": {"kind": "statute_qa", "short_answer": "Trabajo a distancia para empresas fuera de España"},
        "evidence": [quote_ev(SOURCE, q)],
        "citations": [{"law_id": "BOE-A-2013-10074", "article": "Artículo 74 bis"}],
        "assumptions": [], "limitations": ["Información general, no asesoramiento."],
        "abstain": False, "confidence": 0.9, "needs_lawyer_review": False,
    }


@pytest.fixture
def clone():
    return copy.deepcopy
