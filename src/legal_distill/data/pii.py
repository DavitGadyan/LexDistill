"""Lightweight PII detection/redaction for Spanish contexts (regex-based).

Scenarios are synthetic, but user-supplied text must be redacted before any
external call. Patterns: DNI/NIE/NIF, passport-like IDs, IBAN, phone, email.
For production use, layer a proper NER model (e.g. Presidio) on top.
"""

from __future__ import annotations

import re

PATTERNS = {
    "NIE": re.compile(r"\b[XYZ][-\s]?\d{7}[-\s]?[A-Z]\b", re.I),
    "DNI": re.compile(r"\b\d{8}[-\s]?[A-HJ-NP-TV-Z]\b", re.I),
    "IBAN": re.compile(r"\bES\d{2}(?:\s?\d{4}){5}\b", re.I),
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "PHONE": re.compile(r"(?<!\d)(?:\+34[\s-]?)?[6789]\d{2}[\s-]?\d{3}[\s-]?\d{3}(?!\d)"),
    "PASSPORT": re.compile(r"\b(?:pasaporte|passport)\s*(?:n[º°o.]*\s*)?[A-Z0-9]{6,9}\b", re.I),
}


def detect(text: str) -> list[tuple[str, str]]:
    return [(k, m.group(0)) for k, rx in PATTERNS.items() for m in rx.finditer(text)]


def redact(text: str) -> str:
    for k, rx in PATTERNS.items():
        text = rx.sub(f"[{k}]", text)
    return text
