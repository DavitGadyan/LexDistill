from datetime import date

import pytest

from legal_distill.verify import dates as D
from legal_distill.verify import tax_calc as T


def test_easter_and_holidays():
    assert D.easter_sunday(2026) == date(2026, 4, 5)
    assert date(2026, 4, 3) in D.national_holidays(2026)  # Viernes Santo


def test_quarterly_deadlines_roll_forward():
    assert D.quarterly_deadline(2025, "Q1") == date(2025, 4, 21)  # 20 Apr 2025 is Sunday
    assert D.quarterly_deadline(2026, "Q3") == date(2026, 10, 20)
    assert D.quarterly_deadline(2026, "Q4") == date(2027, 2, 1)  # 30 Jan 2027 is Saturday


def test_calculators():
    assert T.iva_303({0.21: 10000}, 900)["result_eur"] == 1200.0
    assert T.irpf_130(30000, 8000, 1500, 1200)["result_eur"] == 1700.0
    assert T.irpf_130(1000, 900, 500, 0)["result_eur"] == 0.0  # never negative
    assert T.retencion_factura(1000, 0.21, False)["result_eur"] == 1060.0
    assert T.beckham_tax(700_000)["result_eur"] == pytest.approx(600_000 * 0.24 + 100_000 * 0.47)


def test_reta_cuota():
    r = T.reta_cuota(1500, year=2025)
    assert (r["table"], r["tramo"], r["base_min"]) == ("general", 2, 960.78)
    assert T.reta_cuota(1166.70, year=2025)["table"] == "general"  # reducida tramo 3 is exclusive
    assert T.reta_cuota(1166.69, year=2025)["table"] == "reducida"
    assert T.reta_cuota(700, year=2023)["base_min"] == 849.67
    assert T.reta_cuota(7000, year=2024)["base_min"] == 1732.03
    assert T.reta_cuota(1500, 1200, year=2025, rate=0.314)["result_eur"] == pytest.approx(376.8)


def test_tarifa_plana():
    assert T.tarifa_plana(12)["result_eur"] == 960.0
    assert T.tarifa_plana(5, 300)["result_eur"] == 1100.0


def test_safe_eval():
    assert T.safe_eval("0.2*(30000-8000)") == pytest.approx(4400)
    assert T.safe_eval("1.234,56 + 0,44") == pytest.approx(1235.0)
    with pytest.raises(ValueError):
        T.safe_eval("__import__('os')")


def test_invoice_total_uses_rounded_line_amounts():
    from legal_distill.verify.tax_calc import retencion_factura
    r = retencion_factura(4990.31, 0.21, True)
    assert r["result_eur"] == round(4990.31 + r["iva"] - r["retencion"], 2) == 5688.96
