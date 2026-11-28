"""Independent reference calculators for autónomo tax questions.

These never call a model. They produce the gold `result_eur` for numeric
benchmark items and re-check teacher arithmetic during dataset QC. Rates come
from configs/es_tax_params.yaml (each with its BOE source).
"""

from __future__ import annotations

import ast
import operator
from functools import lru_cache

from ..config import load_yaml


@lru_cache(maxsize=1)
def params() -> dict:
    return load_yaml("es_tax_params.yaml")


def r2(x: float) -> float:
    return float(f"{x + 0.0:.2f}")


# ------------------------------------------------------------------ IVA (303)
def iva_303(bases_by_rate: dict[float, float], iva_soportado_deducible: float) -> dict:
    """Quarterly VAT result = IVA devengado (repercutido) - IVA soportado deducible."""
    devengado = sum(base * rate for rate, base in bases_by_rate.items())
    result = devengado - iva_soportado_deducible
    return {
        "iva_devengado": r2(devengado),
        "iva_soportado": r2(iva_soportado_deducible),
        "result_eur": r2(result),
        "result_label": "a ingresar" if result > 0 else ("a compensar/devolver" if result < 0 else "sin actividad"),
    }


# --------------------------------------------------------------- IRPF (130)
def irpf_130(ingresos_acum: float, gastos_acum: float, pagos_previos_acum: float, retenciones_acum: float) -> dict:
    """Pago fraccionado estimación directa (art. 110.1.a RIRPF): 20% of the
    year-to-date net income minus earlier pagos fraccionados and withholdings.
    Assumes the art. 110.3.c deduction does not apply (prior-year net income
    > 12,000 EUR) — benchmark scenarios state this explicitly."""
    rate = params()["irpf"]["pago_fraccionado_130"]["rate"]
    rend = ingresos_acum - gastos_acum
    bruto = rate * rend
    result = max(0.0, bruto - pagos_previos_acum - retenciones_acum)
    return {"rendimiento_neto": r2(rend), "cuota_bruta": r2(bruto), "result_eur": r2(result),
            "result_label": "a ingresar" if result > 0 else "cero (no negativo)"}


# ------------------------------------------------------- invoice withholding
def retencion_factura(base: float, iva_rate: float, new_activity: bool) -> dict:
    p = params()["irpf"]["retencion_profesional"]
    ret_rate = p["inicio_actividad"] if new_activity else p["general"]
    # Invoice line amounts (cuota IVA, retención) are rounded to cents first; the total is built from them.
    iva = r2(base * iva_rate)
    ret = r2(base * ret_rate)
    return {"iva": iva, "retencion": ret, "ret_rate": ret_rate,
            "result_eur": r2(base + iva - ret), "result_label": "total factura a cobrar"}


# ---------------------------------------------------------------- Beckham
def beckham_tax(base_liquidable: float) -> dict:
    """Art. 93.2.e).1.º Ley 35/2006: 24 % up to 600.000 EUR, 47 % on the excess."""
    p = params()["irpf"]["beckham"]
    low = min(base_liquidable, 600_000) * p["flat_rate_upto_600k"]
    high = max(0.0, base_liquidable - 600_000) * p["rate_above_600k"]
    return {"result_eur": r2(r2(low) + r2(high)), "result_label": "cuota íntegra régimen especial art. 93"}


# ------------------------------------------------------------------- RETA
def reta_tramo(monthly_net_income: float, year: int) -> tuple[str, int, float, float]:
    """(table, tramo, base_min, base_max) for the year's RDL 13/2022 DT 1ª table.

    Tabla reducida tramo 3 is `> 900 and < 1.166,70`; every other upper bound is inclusive."""
    rows = params()["reta"]["years"][year]["tramos"]
    for table, tramo, upper, bmin, bmax in rows:
        upper = float(upper)
        inside = monthly_net_income < upper if (table == "reducida" and tramo == 3) else monthly_net_income <= upper
        if inside:
            return table, int(tramo), float(bmin), float(bmax)
    raise AssertionError("unreachable")


def reta_cuota(monthly_net_income: float, chosen_base: float | None = None, year: int = 2025,
               rate: float | None = None, allow_unverified: bool = False) -> dict:
    p = params()["reta"]
    if not p.get("verified") and not allow_unverified:
        raise ValueError("RETA table in es_tax_params.yaml is unverified; verify against BOE before grading.")
    table, tramo, bmin, bmax = reta_tramo(monthly_net_income, year)
    rate = p["years"][year]["contribution_rate"] if rate is None else rate
    base = bmin if chosen_base is None else min(max(chosen_base, bmin), bmax)
    return {"year": year, "table": table, "tramo": tramo, "base_min": bmin, "base_max": bmax, "base": r2(base),
            "contribution_rate": rate, "result_eur": r2(base * rate), "result_label": f"cuota mensual {year}"}


# ------------------------------------------------------------ tarifa plana
def tarifa_plana(n_months: int, ordinary_monthly: float | None = None) -> dict:
    """Cuota reducida (art. 38 ter Ley 20/2007; 80 EUR/month 2023-2025, RDL 13/2022 DT 5ª)."""
    p = params()["tarifa_plana"]
    if not 1 <= n_months <= p["months"]:
        raise ValueError("cuota reducida applies to the first 12 natural months")
    total = r2(p["monthly_eur"] * n_months)
    out = {"monthly_eur": p["monthly_eur"], "n_months": n_months, "total_reduced": total}
    if ordinary_monthly is None:
        return {**out, "result_eur": total, "result_label": f"total cuota reducida {n_months} meses"}
    ordinary_total = r2(ordinary_monthly * n_months)
    return {**out, "ordinary_monthly": ordinary_monthly, "ordinary_total": ordinary_total,
            "result_eur": r2(ordinary_total - total), "result_label": f"ahorro frente a la cuota ordinaria en {n_months} meses"}


# --------------------------------------------- safe arithmetic for CalcStep
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Pow: operator.pow}


def safe_eval(expr: str) -> float:
    """Evaluate a numbers-only arithmetic expression (no names, no calls)."""
    expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-").replace("€", "").replace("%", "/100")
    # Spanish decimal comma -> point when unambiguous (e.g. "1.234,56")
    if "," in expr and "." in expr:
        expr = expr.replace(".", "").replace(",", ".")
    elif "," in expr:
        expr = expr.replace(",", ".")
    tree = ast.parse(expr.strip(), mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"disallowed expression element: {ast.dump(node)[:60]}")

    return ev(tree)


COMPUTERS = {
    "iva_303_quarter": iva_303,
    "irpf_130_quarter": irpf_130,
    "retencion_factura": retencion_factura,
    "beckham_tax": beckham_tax,
    "reta_cuota": reta_cuota,
    "tarifa_plana": tarifa_plana,
}
