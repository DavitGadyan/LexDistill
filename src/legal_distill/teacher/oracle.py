"""Code-written (no LLM) answers for the deterministic task templates.

`oracle_answer(task)` returns a complete `LegalAnswer` JSON dict for every deterministic template
(irpf_130, iva_303, retencion_factura, quarterly_calendar, annual_390_calendar, reta_cuota, beckham_tax,
tarifa_plana). The figures come from `task.expected` (computed by `verify/tax_calc`, `verify/dates`);
evidence quotes are located in the task's SOURCE text so offsets are exact; CalcStep formulas are
evaluable by `verify.tax_calc.safe_eval`. Answers pass the same validators as teacher answers.
"""

from __future__ import annotations

import calendar
import re
from datetime import date

from ..data.builder import _money, parse_reta_block
from ..data.schemas import LegalAnswer, TaskRecord
from ..verify import dates as D

CHANNEL = "deterministic_oracle"
MODEL = "oracle-code"
SUPPORTED = {"irpf_130", "iva_303", "retencion_factura", "quarterly_calendar", "annual_390_calendar",
             "reta_cuota", "beckham_tax", "tarifa_plana"}

_ES_MONEY = re.compile(r"(\d{1,3}(?:\.\d{3})*,\d{2}) €")
_EN_MONEY = re.compile(r"€(\d{1,3}(?:,\d{3})*\.\d{2})")
WEEKDAYS = {"es": ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"],
            "en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]}


def _ev(src: str, quote: str) -> dict:
    i = src.find(quote)
    if i < 0:
        raise ValueError(f"oracle quote not found in SOURCE: {quote[:60]!r}")
    return {"quote": quote, "start_char": i, "end_char": i + len(quote)}


def _evs(src: str, quotes: list[str]) -> list[dict]:
    seen, out = set(), []
    for q in quotes:
        if q not in seen:
            seen.add(q)
            out.append(_ev(src, q))
    return out


def _money_values(t: TaskRecord) -> list[float]:
    rx = _ES_MONEY if t.language == "es" else _EN_MONEY
    sep = (".", ",") if t.language == "es" else (",", ".")
    return [float(m.replace(sep[0], "").replace(sep[1], ".")) for m in rx.findall(t.scenario)]


def _name(t: TaskRecord) -> str:
    return t.scenario.split(",")[0].split(" trabaja")[0].split(" is ")[0].strip()


def _step(desc: str, formula: str, value: float) -> dict:
    return {"description": desc, "formula": formula, "value": round(float(value), 2)}


def _num(x: float) -> str:
    return repr(round(float(x), 2))


def _envelope(t: TaskRecord, answer: str, result: dict, evidence: list[dict], citations: list[dict],
              assumptions: list[str], limitations: list[str], scope: str = "general_information",
              confidence: float = 0.9) -> dict:
    out = {
        "task_type": t.task_type.value if hasattr(t.task_type, "value") else t.task_type,
        "jurisdiction": "ES", "as_of_date": t.as_of_date, "language": t.language, "legal_scope": scope,
        "answer": answer, "result": result, "evidence": evidence, "citations": citations,
        "assumptions": assumptions, "limitations": limitations, "abstain": False, "confidence": confidence,
        "needs_lawyer_review": False,
    }
    return LegalAnswer.model_validate(out).model_dump(mode="json")


def _tax_result(ctype: str, steps: list[dict], exp: dict, label: str) -> dict:
    return {"kind": "tax_computation", "computation_type": ctype, "steps": steps,
            "result_eur": float(exp["result_eur"]), "result_label": label}


def _finish(steps: list[dict], exp: dict) -> list[dict]:
    """Last step carries the reference result (steps are rounded individually, so they may differ by a cent)."""
    assert abs(steps[-1]["value"] - exp["result_eur"]) <= 0.011, (steps[-1], exp["result_eur"])
    steps[-1]["value"] = float(exp["result_eur"])
    return steps


# ------------------------------------------------------------------ irpf_130
def _o_irpf130(t: TaskRecord) -> dict:
    es = t.language == "es"
    ing, gas, prev, ret = _money_values(t)[:4]
    exp, src = t.expected, t.source.text
    q = re.search(r"Q[1-4]", t.question).group(0)
    name = _name(t)
    rend, bruto = round(ing - gas, 2), exp["cuota_bruta"]
    after_prev = round(bruto - prev, 2)
    after_ret = round(after_prev - ret, 2)
    m = lambda x: _money(x, t.language)
    steps = [
        _step("Rendimiento neto acumulado (ingresos - gastos)" if es else "Cumulative net income (income - expenses)",
              f"{_num(ing)} - {_num(gas)}", rend),
        _step("20 % del rendimiento neto acumulado" if es else "20% of cumulative net income", f"0.20 * {_num(rend)}", bruto),
        _step("Menos pagos fraccionados de trimestres anteriores" if es else "Less instalments of earlier quarters",
              f"{_num(bruto)} - {_num(prev)}", after_prev),
        _step("Menos retenciones soportadas" if es else "Less withholdings suffered", f"{_num(after_prev)} - {_num(ret)}", after_ret),
    ]
    if after_ret < 0:
        steps.append(_step("El pago fraccionado no puede ser negativo: resultado 0" if es else "An instalment cannot be negative: result 0", "0", 0.0))
    steps = _finish(steps, exp)
    res = exp["result_eur"]
    if es:
        tail = (f"{name} debe ingresar {m(res)} en el Modelo 130 del {q}." if res > 0 else
                f"El resultado es cero (no negativo), por lo que {name} no ingresa nada en el Modelo 130 del {q}.")
        ans = (f"Con estimación directa, el pago fraccionado es el 20 % del rendimiento neto acumulado hasta el cierre del {q} "
               f"({m(rend)}), es decir {m(bruto)}, menos los pagos fraccionados de trimestres anteriores ({m(prev)}) y las "
               f"retenciones soportadas ({m(ret)}). {tail} No se aplica la minoración del art. 110.3.c) porque los rendimientos "
               f"del año anterior superaron 12.000 €.")
        assum = ["Las cifras del escenario son acumuladas desde el 1 de enero hasta el cierre del trimestre.",
                 "Los rendimientos netos del ejercicio anterior superaron 12.000 €, por lo que no procede la minoración del art. 110.3.c).",
                 "No se aplican otras deducciones (p. ej. vivienda habitual, art. 110.3.d), que requieren hechos no indicados."]
        lim = ["Solo se usa el art. 110 del Reglamento del IRPF; no se comprueban modificaciones posteriores.",
               "El modelo oficial 130 puede contener casillas o reglas no recogidas en la fuente."]
        label = f"Importe a ingresar en el Modelo 130 del {q}: {m(res)}" if res > 0 else f"Cero (no negativo) en el Modelo 130 del {q}"
    else:
        tail = (f"{name} must pay {m(res)} with Modelo 130 for {q}." if res > 0 else
                f"The result is zero (it cannot be negative), so {name} pays nothing with Modelo 130 for {q}.")
        ans = (f"Under estimación directa the instalment is 20% of cumulative net income up to the end of {q} ({m(rend)}), i.e. "
               f"{m(bruto)}, minus instalments of earlier quarters ({m(prev)}) and withholdings suffered ({m(ret)}). {tail} The "
               f"art. 110.3.c) reduction does not apply because prior-year net income exceeded €12,000.")
        assum = ["The scenario figures are cumulative from 1 January to the end of the quarter.",
                 "Prior-year net income exceeded €12,000, so the art. 110.3.c) reduction does not apply.",
                 "No other deductions (e.g. main-home art. 110.3.d) apply; they would need facts not given."]
        lim = ["Only art. 110 of the IRPF Regulation is used; later amendments are not checked.",
               "The official Modelo 130 form may contain boxes or rules not covered by the source."]
        label = f"Amount payable with Modelo 130 for {q}: {m(res)}" if res > 0 else f"Zero (not negative) for Modelo 130 {q}"
    quotes = ["el 20 por ciento del rendimiento neto correspondiente al período de tiempo transcurrido desde el primer día del año hasta el último día del trimestre",
              "se deducirán los pagos fraccionados que, en relación con estas actividades, habría correspondido ingresar en los trimestres anteriores del mismo año"]
    if ret > 0:
        quotes.append("Las retenciones practicadas y los ingresos a cuenta efectuados correspondientes al período de tiempo transcurrido desde el primer día del año hasta el último día del trimestre")
    quotes.append("Cuando la cuantía de los rendimientos netos de actividades económicas del ejercicio anterior sea igual o inferior a 12.000 euros")
    return _envelope(t, ans, _tax_result("irpf_130_quarter", steps, exp, label), _evs(src, quotes),
                     [{"law_id": t.source.law_id, "article": "Artículo 110"}], assum, lim)


# ------------------------------------------------------------------- iva_303
def _o_iva303(t: TaskRecord) -> dict:
    es = t.language == "es"
    vals = _money_values(t)
    b21, sop = vals[0], vals[-1]
    b10 = vals[1] if len(vals) == 3 else 0.0
    exp, src = t.expected, t.source.text
    m = lambda x: _money(x, t.language)
    d21 = round(b21 * 0.21, 2)
    steps = [_step("IVA devengado al tipo general (21 %)" if es else "Output VAT at the general rate (21%)", f"0.21 * {_num(b21)}", d21)]
    dev = d21
    if b10:
        d10 = round(b10 * 0.10, 2)
        dev = round(d21 + d10, 2)
        steps.append(_step("IVA devengado al tipo reducido (10 %)" if es else "Output VAT at the reduced rate (10%)", f"0.10 * {_num(b10)}", d10))
        steps.append(_step("IVA devengado total" if es else "Total output VAT", f"{_num(d21)} + {_num(d10)}", dev))
    steps.append(_step("Menos IVA soportado deducible" if es else "Less deductible input VAT", f"{_num(dev)} - {_num(sop)}", round(dev - sop, 2)))
    steps = _finish(steps, exp)
    res = exp["result_eur"]
    if es:
        part = f"El IVA devengado es {m(d21)} al 21 %" + (f" más {m(round(b10 * 0.10, 2))} al 10 %, total {m(dev)}" if b10 else "")
        out = (f"resultado a ingresar de {m(res)}" if res > 0 else
               (f"resultado negativo de {m(res)} (a compensar o devolver)" if res < 0 else "resultado cero"))
        ans = f"{part}. Restando el IVA soportado deducible de {m(sop)} se obtiene un {out} en el Modelo 303 de este trimestre."
        label = f"Resultado del Modelo 303: {m(res)} " + ("a ingresar" if res > 0 else "a compensar/devolver" if res < 0 else "sin actividad")
        assum = ["Todo el IVA soportado es deducible y está justificado; sin prorrata ni regímenes especiales.",
                 "Sin cuotas a compensar de periodos anteriores ni regularización anual."]
        if b10:
            assum.append("La base del 10 % corresponde a operaciones que cumplen el art. 91 (así lo indica el escenario).")
        lim = ["Solo los arts. 90 y 91 de la Ley 37/1992 figuran en la fuente; las reglas de deducción se toman del escenario.",
               "No se comprueban cambios de tipos posteriores a la versión de la fuente."]
    else:
        part = f"Output VAT is {m(d21)} at 21%" + (f" plus {m(round(b10 * 0.10, 2))} at 10%, total {m(dev)}" if b10 else "")
        out = (f"payable result of {m(res)}" if res > 0 else
               (f"negative result of {m(res)} (to offset or refund)" if res < 0 else "zero result"))
        ans = f"{part}. Subtracting deductible input VAT of {m(sop)} gives a {out} on this quarter's Modelo 303."
        label = f"Modelo 303 result: {m(res)} " + ("payable" if res > 0 else "to offset/refund" if res < 0 else "no activity")
        assum = ["All input VAT is deductible and properly supported; no pro-rata or special regimes.",
                 "No amounts carried forward from earlier periods and no annual regularisation."]
        if b10:
            assum.append("The 10% base relates to operations that qualify under art. 91 (as the scenario states).")
        lim = ["Only arts. 90 and 91 of Ley 37/1992 are in the source; deduction rules are taken from the scenario.",
               "Rate changes after the source version are not checked."]
    quotes = ["El Impuesto se exigirá al tipo del 21 por ciento"] + (["Se aplicará el tipo del 10 por ciento a las operaciones siguientes"] if b10 else [])
    cites = [{"law_id": t.source.law_id, "article": "Artículo 90"}] + ([{"law_id": t.source.law_id, "article": "Artículo 91"}] if b10 else [])
    return _envelope(t, ans, _tax_result("iva_303_quarter", steps, exp, label), _evs(src, quotes), cites, assum, lim)


# ------------------------------------------------------------ retencion_factura
def _o_invoice(t: TaskRecord) -> dict:
    es = t.language == "es"
    base = _money_values(t)[0]
    exp, src = t.expected, t.source.text
    rate = exp["ret_rate"]
    new = rate < 0.1
    m = lambda x: _money(x, t.language)
    name = _name(t)
    pct = int(round(rate * 100))
    steps = _finish([
        _step("IVA al tipo general (21 %)" if es else "VAT at the general rate (21%)", f"0.21 * {_num(base)}", exp["iva"]),
        _step(f"Retención de IRPF ({pct} %)" if es else f"IRPF withholding ({pct}%)", f"{rate} * {_num(base)}", exp["retencion"]),
        _step("Total a cobrar (base + IVA - retención)" if es else "Total collected (base + VAT - withholding)",
              f"{_num(base)} + {_num(exp['iva'])} - {_num(exp['retencion'])}", exp["result_eur"]),
    ], exp)
    res = exp["result_eur"]
    if es:
        why = ("por inicio de actividad profesional se aplica el tipo reducido del 7 %" if new
               else "al llevar más de cinco años de actividad se aplica el tipo general del 15 %")
        ans = (f"La base imponible es {m(base)}; el IVA al 21 % es {m(exp['iva'])} y la retención de IRPF del {pct} % ({why}) es "
               f"{m(exp['retencion'])}. {name} cobrará {m(res)} (base + IVA - retención).")
        label = f"Total cobrado de la factura: {m(res)}"
        assum = ["El IVA general es del 21 %; el art. 95 RIRPF no fija el tipo de IVA, es un supuesto del escenario (\"tipo general\").",
                 "La retención se calcula sobre la base imponible, sin incluir el IVA.",
                 "Importes de IVA y retención redondeados a céntimos."]
        lim = ["La fuente (art. 95 RIRPF) no indica el tipo de IVA ni el redondeo.",
               "No se consideran otros tipos especiales de retención del art. 95.1."]
    else:
        why = ("the reduced 7% rate applies because the professional activity has just started" if new
               else "the general 15% rate applies because the activity is over five years old")
        ans = (f"The taxable base is {m(base)}; VAT at 21% is {m(exp['iva'])} and the IRPF withholding at {pct}% ({why}) is "
               f"{m(exp['retencion'])}. {name} will collect {m(res)} (base + VAT - withholding).")
        label = f"Total collected from the invoice: {m(res)}"
        assum = ["General VAT is 21%; art. 95 RIRPF does not set the VAT rate, it is the scenario's assumption (\"general rate\").",
                 "Withholding is computed on the taxable base, excluding VAT.",
                 "VAT and withholding amounts are rounded to cents."]
        lim = ["The source (art. 95 RIRPF) states neither the VAT rate nor rounding rules.",
               "Other special withholding rates in art. 95.1 are not considered."]
    q = ("el tipo de retención será del 7 por ciento en el período impositivo de inicio de actividades y en los dos siguientes" if new
         else "se aplicará el tipo de retención del 15 por ciento sobre los ingresos íntegros satisfechos")
    return _envelope(t, ans, _tax_result("retencion_factura", steps, exp, label), _evs(src, [q]),
                     [{"law_id": t.source.law_id, "article": "Artículo 95"}], assum, lim)


# --------------------------------------------------------------------- calendar
_WINDOW = {"Q1": "primer trimestre, del 1 al 20 de abril", "Q2": "segundo trimestre, del 1 al 20 de julio",
           "Q3": "tercer trimestre, del 1 al 20 de octubre", "Q4": "cuarto trimestre, del 1 al 30 de enero del año siguiente"}
_ROLL = "Cuando el último día del plazo sea inhábil, se entenderá prorrogado al primer día hábil siguiente."
_INHABIL = "Son inhábiles los sábados, los domingos y los declarados festivos."
_FESTIVOS = "A efectos de esta nota solo se consideran los festivos nacionales"


def _o_calendar(t: TaskRecord) -> dict:
    es = t.language == "es"
    exp, src = t.expected, t.source.text
    due = date.fromisoformat(exp["due_date"])
    annual = t.template_family == "annual_390_calendar"
    if annual:
        year = int(exp["period"])
        end = date(year + 1, 1, 30)
        window_q = "El resumen anual del IVA (Modelo 390) se presenta del 1 al 30 de enero del año siguiente."
        forms = [("Resumen anual del IVA" if es else "Annual VAT summary", "Modelo 390")]
    else:
        year, q = int(exp["period"][:4]), exp["period"][5:]
        end = date(year + 1, 1, 30) if q == "Q4" else date(year, {"Q1": 4, "Q2": 7, "Q3": 10}[q], 20)
        window_q = _WINDOW[q]
        forms = [("Autoliquidación trimestral de IVA" if es else "Quarterly VAT return", "Modelo 303"),
                 ("Pago fraccionado trimestral del IRPF (estimación directa)" if es else "Quarterly IRPF instalment (estimación directa)", "Modelo 130")]
    rolled = end != due
    wd = WEEKDAYS[t.language][end.weekday()]
    quotes = [window_q] + ([_ROLL, _INHABIL] if rolled else [])
    if rolled and end.weekday() < 5:
        quotes.append(_FESTIVOS)
    if es:
        rule = (f"El plazo general ({window_q}) termina el {end.isoformat()} ({wd}), que es inhábil; se prorroga al primer día hábil siguiente, {due.isoformat()}."
                if rolled else f"El plazo general ({window_q}) termina el {end.isoformat()} ({wd}), día hábil; no hay prórroga.")
    else:
        rule = (f"The general window ends on {end.isoformat()} ({wd}), a non-working day, so it extends to the next working day, {due.isoformat()}."
                if rolled else f"The general window ends on {end.isoformat()} ({wd}), a working day, so there is no extension.")
    ev = _evs(src, quotes)
    deadlines = [{"obligation": o, "form": f, "period": exp["period"], "due_date": due.isoformat(), "rule": rule, "evidence": ev}
                 for o, f in forms]
    names = " y ".join(f for _, f in forms) if es else " and ".join(f for _, f in forms)
    if es:
        ans = (f"El último día para presentar {names} ({exp['period']}) es el {due.isoformat()}. " +
               (f"El plazo general termina el {end.isoformat()} ({wd}), inhábil, y se prorroga al primer día hábil siguiente. " if rolled
                else f"El plazo general termina el {end.isoformat()} ({wd}), día hábil. ") +
               "Al no domiciliar el pago no se aplica el plazo anticipado de la domiciliación.")
        assum = ["Solo se consideran inhábiles los sábados, domingos y los festivos nacionales de la fuente.",
                 "La presentación es sin domiciliación bancaria, por lo que rige el plazo general."]
        lim = ["Los festivos autonómicos y locales podrían modificar el cómputo.",
               "Se basa en la nota del calendario AEAT de la fuente; no se reproducen las órdenes que cita."]
    else:
        ans = (f"The last day to file {names} ({exp['period']}) is {due.isoformat()}. " +
               (f"The general window ends on {end.isoformat()} ({wd}), a non-working day, and moves to the next working day. " if rolled
                else f"The general window ends on {end.isoformat()} ({wd}), a working day. ") +
               "Without direct debit, the earlier direct-debit deadline does not apply.")
        assum = ["Only Saturdays, Sundays and the national holidays listed in the source are non-working days.",
                 "Filing is without direct debit, so the general window applies."]
        lim = ["Regional and local holidays could change the computation.",
               "Based on the AEAT calendar note in the source; the underlying orders are not reproduced."]
    result = {"kind": "deadline_calendar", "deadlines": deadlines}
    return _envelope(t, ans, result, ev, [{"law_id": t.source.law_id, "article": "Plazos trimestrales"},
                                          {"law_id": t.source.law_id, "article": "Cómputo de plazos"}], assum, lim)


# ------------------------------------------------------------------------- reta
def _o_reta(t: TaskRecord) -> dict:
    es = t.language == "es"
    exp, src = t.expected, t.source.text
    year, tramo, table = exp["year"], exp["tramo"], exp["table"]
    income, base, rate, cuota = exp["monthly_net_income"], exp["base"], exp["contribution_rate"], exp["result_eur"]
    chosen = exp.get("chosen_base")
    m = lambda x: _money(x, t.language)
    rate_s = f"{rate * 100:.1f}".replace(".", ",") if es else f"{rate * 100:.1f}"
    row = next(r for r in parse_reta_block(src) if (r["table"], r["tramo"]) == (table, tramo))
    assert (row["base_min"], row["base_max"]) == (exp["base_min"], exp["base_max"])
    tname = {"reducida": ("reducida", "reduced"), "general": ("general", "general")}[table][0 if es else 1]
    steps = _finish([
        _step(f"Base de cotización aplicada (tramo {tramo}, tabla {tname})" if es else f"Contribution base applied (bracket {tramo}, {tname} table)",
              _num(base), base),
        _step(f"Cuota mensual = base x {rate_s} %" if es else f"Monthly contribution = base x {rate_s}%", f"{_num(base)} * {rate}", cuota),
    ], exp)
    if es:
        pick = ("Como no indica otra base, cotiza por la base mínima de su tramo" if chosen is None
                else f"La base elegida ({m(chosen)}) está dentro del rango del tramo")
        ans = (f"En {year}, con unos rendimientos netos mensuales de {m(income)}, le corresponde el tramo {tramo} de la tabla {tname} "
               f"(base mínima {m(exp['base_min'])}, base máxima {m(exp['base_max'])}). {pick}: base {m(base)}. Con un tipo total del "
               f"{rate_s} % la cuota mensual es {m(base)} x {rate_s} % = {m(cuota)}.")
        assum = [f"Se aplica el tipo de cotización total del {rate_s} % que da el enunciado; no figura en la fuente.",
                 "Los rendimientos netos mensuales indicados son la media prevista del año (art. 308.1 LGSS).",
                 "Autónomo persona física, de alta todo el año, sin bonificaciones ni cuota reducida."]
        lim = ["La regularización anual con los rendimientos reales declarados no se modela.",
               "La base máxima de la Ley de Presupuestos no figura en la fuente; se usa la base máxima de la tabla del tramo.",
               "Solo se usa la disposición transitoria primera del RDL 13/2022."]
        label = f"Cuota mensual de autónomos {year}: {m(cuota)}"
    else:
        pick = ("As no other base is given, they contribute on the minimum base of their bracket" if chosen is None
                else f"The chosen base ({m(chosen)}) lies within the bracket's range")
        ans = (f"In {year}, with monthly net income of {m(income)}, bracket {tramo} of the {tname} table applies "
               f"(minimum base {m(exp['base_min'])}, maximum base {m(exp['base_max'])}). {pick}: base {m(base)}. At a total rate of "
               f"{rate_s}% the monthly contribution is {m(base)} x {rate_s}% = {m(cuota)}.")
        assum = [f"The total contribution rate of {rate_s}% given in the question is applied; it is not in the source.",
                 "The stated monthly net income is the expected yearly average (art. 308.1 LGSS).",
                 "Self-employed individual registered all year, with no discounts or reduced fee."]
        lim = ["The annual regularisation against actual declared income is not modelled.",
               "The Budget Law maximum base is not in the source; the table's maximum base for the bracket is used.",
               "Only the first transitional provision of RDL 13/2022 is used."]
        label = f"Monthly self-employed contribution {year}: {m(cuota)}"
    quotes = ["deberán cotizar en función de los rendimientos que obtengan durante los ejercicios 2023, 2024 y 2025 calculados de acuerdo con lo establecido en el artículo 308.1",
              f"Tramos de rendimientos netos {year}", row["row_text"]]
    if chosen is not None:
        quotes.insert(1, "pudiendo elegir a esos efectos una base de cotización que esté comprendida entre la base de cotización que corresponda a su tramo de ingresos")
    return _envelope(t, ans, _tax_result("reta_cuota", steps, exp, label), _evs(src, quotes),
                     [{"law_id": t.source.law_id, "article": "Disposición transitoria primera"}], assum, lim)


# --------------------------------------------------------------------- beckham
_NOMAD_Q = ("En particular, se entenderá cumplida esta circunstancia en el caso de trabajadores por cuenta ajena que cuenten con el "
            "visado para teletrabajo de carácter internacional previsto en la Ley 14/2013")
_SCALE_Q = "Hasta 600.000 euros.\n24\nDesde 600.000,01 euros en adelante.\n47"
_WH_Q = ("el porcentaje de retención o ingreso a cuenta sobre rendimientos del trabajo será el 24 por ciento. Cuando las retribuciones "
         "satisfechas por un mismo pagador de rendimientos del trabajo durante el año natural excedan de 600.000 euros, el porcentaje "
         "de retención aplicable al exceso será el 47 por ciento.")


def _o_beckham(t: TaskRecord) -> dict:
    es = t.language == "es"
    exp, src = t.expected, t.source.text
    g, res = exp["gross_income"], exp["result_eur"]
    wh, nomad = exp.get("withholding"), exp.get("nomad")
    m = lambda x: _money(x, t.language)
    if g <= 600_000:
        steps = [_step("Cuota al 24 % (todo el tramo hasta 600.000 €)" if es else "Tax at 24% (whole amount is within the 600,000 band)",
                       f"{_num(g)} * 0.24", round(g * 0.24, 2))]
    else:
        low, high = 144000.0, round((g - 600000) * 0.47, 2)
        steps = [_step("Cuota al 24 % sobre los primeros 600.000 €" if es else "Tax at 24% on the first €600,000", "600000 * 0.24", low),
                 _step("Cuota al 47 % sobre el exceso de 600.000 €" if es else "Tax at 47% on the excess over €600,000",
                       f"({_num(g)} - 600000) * 0.47", high),
                 _step("Cuota total" if es else "Total tax", f"{_num(low)} + {_num(high)}", round(low + high, 2))]
    steps = _finish(steps, exp)
    over = g > 600_000
    if es:
        what = "retención total" if wh else "cuota íntegra"
        how = ("24 % hasta 600.000 € y 47 % sobre el exceso" if over else "24 %, al no superar los 600.000 €")
        ans = (f"Con el régimen especial del art. 93 (tributación según la normativa de no residentes), la escala es del 24 % hasta 600.000 € "
               f"y del 47 % desde 600.000,01 €. Sobre rendimientos del trabajo de {m(g)} se aplica {how}: {what} de {m(res)}.")
        assum = ["Se cumplen todos los requisitos del régimen especial y se ha ejercido la opción (dato del escenario)."
                 + (" El visado de teletrabajo internacional encaja en el art. 93.1.b).1.º." if nomad else ""),
                 "Todos los rendimientos son del trabajo, obtenidos en España y pagados por un único pagador; sin otras rentas ni reducciones.",
                 "La base liquidable es igual a los rendimientos del trabajo íntegros."]
        lim = ["No se aplica la escala del ahorro (art. 25.1.f TRLIRNR) ni otras rentas.",
               "Solo se usa el art. 93 de la Ley 35/2006; los requisitos reglamentarios no se comprueban."]
        label = ("Retención total anual: " if wh else "Cuota íntegra régimen especial art. 93: ") + m(res)
    else:
        what = "total withholding" if wh else "gross tax liability (cuota íntegra)"
        how = ("24% up to €600,000 and 47% on the excess" if over else "24%, as it does not exceed €600,000")
        ans = (f"Under the special regime of art. 93 (taxed under the non-resident rules), the scale is 24% up to €600,000 and 47% from "
               f"€600,000.01. On employment income of {m(g)}, {how} applies: {what} of {m(res)}.")
        assum = ["All conditions of the special regime are met and the option has been exercised (scenario fact)."
                 + (" The international teleworking visa fits art. 93.1.b).1.º." if nomad else ""),
                 "All income is employment income earned in Spain from a single payer; no other income or reductions.",
                 "The taxable base equals gross employment income."]
        lim = ["The savings-income scale (art. 25.1.f TRLIRNR) and other income are not applied.",
               "Only art. 93 of Ley 35/2006 is used; regulatory conditions are not verified."]
        label = ("Total annual withholding: " if wh else "Gross tax under special regime art. 93: ") + m(res)
    quotes = [_SCALE_Q] + ([_WH_Q] if wh else []) + ([_NOMAD_Q] if nomad else [])
    return _envelope(t, ans, _tax_result("beckham_tax", steps, exp, label), _evs(src, quotes),
                     [{"law_id": t.source.law_id, "article": "Artículo 93"}], assum, lim)


# ----------------------------------------------------------------- tarifa plana
def _o_tarifa(t: TaskRecord) -> dict:
    es = t.language == "es"
    exp, src = t.expected, t.source.text
    n, red, res = exp["n_months"], exp["total_reduced"], exp["result_eur"]
    m = lambda x: _money(x, t.language)
    steps = [_step(f"Cuota reducida de {n} meses (80 € al mes)" if es else f"Reduced contribution for {n} months (€80 a month)",
                   f"{_num(exp['monthly_eur'])} * {n}", red)]
    saving = "ordinary_monthly" in exp
    if saving:
        steps.append(_step("Cuota ordinaria supuesta de los mismos meses" if es else "Assumed ordinary contribution over the same months",
                           f"{_num(exp['ordinary_monthly'])} * {n}", exp["ordinary_total"]))
        steps.append(_step("Ahorro (ordinaria - reducida)" if es else "Saving (ordinary - reduced)",
                           f"{_num(exp['ordinary_total'])} - {_num(red)}", res))
    steps = _finish(steps, exp)
    if es:
        ans = (f"Durante 2023-2025 la cuota reducida es de 80 € al mes durante los doce primeros meses naturales completos desde el alta. "
               f"En {n} meses se pagan {m(red)}." +
               (f" Frente a la cuota ordinaria supuesta de {m(exp['ordinary_monthly'])} al mes ({m(exp['ordinary_total'])}), el ahorro es de {m(res)}." if saving else ""))
        assum = ["Alta inicial (o sin alta en los dos años anteriores) con efectos el día 1 de un mes, y reducción solicitada al alta.",
                 "El periodo considerado cae entre 2023 y 2025, años en que la cuota reducida es de 80 € al mes."]
        if saving:
            assum.append("La cuota ordinaria mensual es la indicada en el enunciado; no figura en la fuente.")
        lim = ["Solo se considera la cuota reducida general de los primeros doce meses (art. 38 ter.1); no la ampliación del apartado 2.",
               "Para 2026 en adelante el importe lo fija la Ley de Presupuestos; no está en la fuente."]
        label = (f"Ahorro en {n} meses: " if saving else f"Total cuota reducida en {n} meses: ") + m(res)
    else:
        ans = (f"During 2023-2025 the reduced contribution is €80 a month for the first twelve full calendar months after registration. "
               f"Over {n} months that is {m(red)}." +
               (f" Against the assumed ordinary contribution of {m(exp['ordinary_monthly'])} a month ({m(exp['ordinary_total'])}), the saving is {m(res)}." if saving else ""))
        assum = ["Initial registration (or none in the previous two years) effective on the 1st of a month, with the reduction requested at registration.",
                 "The period falls within 2023-2025, when the reduced contribution is €80 a month."]
        if saving:
            assum.append("The ordinary monthly contribution is the figure in the question; it is not in the source.")
        lim = ["Only the general reduced contribution for the first twelve months (art. 38 ter.1) is considered, not the extension in paragraph 2.",
               "From 2026 the amount is set by the Budget Law; it is not in the source."]
        label = (f"Saving over {n} months: " if saving else f"Total reduced contributions over {n} months: ") + m(res)
    quotes = ["durante el periodo comprendido entre los años 2023 y 2025 la cuantía de la cuota reducida será de 80 euros mensuales",
              "a contar desde la fecha de efectos del alta y durante los doce meses naturales completos siguientes"]
    return _envelope(t, ans, _tax_result("other", steps, exp, label), _evs(src, quotes),
                     [{"law_id": t.source.law_id, "article": "Artículo 38 ter"}], assum, lim)


_DISPATCH = {"irpf_130": _o_irpf130, "iva_303": _o_iva303, "retencion_factura": _o_invoice,
             "quarterly_calendar": _o_calendar, "annual_390_calendar": _o_calendar, "reta_cuota": _o_reta,
             "beckham_tax": _o_beckham, "tarifa_plana": _o_tarifa}


def oracle_answer(task: TaskRecord) -> dict:
    """Full valid LegalAnswer JSON for a deterministic task (raises KeyError for unsupported templates)."""
    return _DISPATCH[task.template_family](task)
