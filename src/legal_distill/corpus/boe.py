"""Fetch and chunk consolidated Spanish legislation from the BOE open-data API.

Each <bloque> may hold several <version> elements (amendments over time). We
keep the latest version whose fecha_vigencia <= as_of_date, so the corpus
reflects the law in force on the dataset's as-of date.
"""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from pathlib import Path

import httpx

from ..config import dataset_cfg, load_yaml, repo_path
from ..telemetry import get_logger

log = get_logger("corpus")
API = "https://www.boe.es/datosabiertos/api/legislacion-consolidada/id/{id}/{part}"
HUMAN_URL = "https://www.boe.es/buscar/act.php?id={id}"


@dataclass
class Article:
    law_id: str
    block_id: str
    title: str
    text: str
    fecha_vigencia: str | None


def fetch_xml(law_id: str, cache_dir: Path, refresh: bool = False) -> str:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{law_id}.xml"
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    url = API.format(id=law_id, part="texto")
    for attempt in range(4):
        try:
            r = httpx.get(url, headers={"Accept": "application/xml"}, timeout=60)
            r.raise_for_status()
            path.write_text(r.text, encoding="utf-8")
            return r.text
        except httpx.HTTPError as e:  # transient network errors
            log.warning("BOE fetch %s failed (%s), retry %d", law_id, e, attempt + 1)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Could not fetch {law_id} from BOE")


_REPEALED = re.compile(r"^\((sin contenido|derogad[oa]|suprimid[oa])", re.I)
# Editorial notes from the BOE consolidation team. "Redacción anterior" holds
# superseded wording: training on it would teach repealed law, so it is cut.
_CUT_FROM = re.compile(r"^(Redacción anterior|Texto anterior|Se modifica|Se añade|Se suprime|Se deroga)", re.I)


def _text_of(version: ET.Element) -> str:
    paras = []
    for el in version.iter():
        if el.tag in {"p", "td"}:
            t = "".join(el.itertext()).strip()
            if not t:
                continue
            if _CUT_FROM.match(t):
                break
            paras.append(t)
    return "\n".join(paras)


def is_repealed(text: str) -> bool:
    lines = [l for l in text.split("\n") if l.strip()][:3]
    return any(_REPEALED.match(l.strip()) for l in lines)


def parse_articles(xml_text: str, law_id: str, as_of: str) -> list[Article]:
    root = ET.fromstring(xml_text)
    as_of_compact = as_of.replace("-", "")
    out: list[Article] = []
    for bloque in root.iter("bloque"):
        if bloque.get("tipo") not in {"precepto", "parte_dispositiva"}:
            continue
        versions = [v for v in bloque.findall("version")]
        valid = [v for v in versions if (v.get("fecha_vigencia") or "0") <= as_of_compact] or versions
        if not valid:
            continue
        v = max(valid, key=lambda v: v.get("fecha_vigencia") or "")
        text = _text_of(v)
        if not text or is_repealed(text):
            continue
        out.append(Article(law_id, bloque.get("id", ""), bloque.get("titulo", ""), text, v.get("fecha_vigencia")))
    return out


def chunk_articles(articles: list[Article], max_chars: int) -> list[list[Article]]:
    """Greedy-pack whole articles into chunks; long articles become their own chunk
    (split on paragraph boundaries so evidence quotes stay intact)."""
    chunks: list[list[Article]] = []
    cur: list[Article] = []
    size = 0
    for a in articles:
        if len(a.text) > max_chars:
            if cur:
                chunks.append(cur)
                cur, size = [], 0
            paras = a.text.split("\n")
            buf: list[str] = []
            for p in paras:
                if sum(len(x) + 1 for x in buf) + len(p) > max_chars and buf:
                    chunks.append([Article(a.law_id, a.block_id, a.title, "\n".join(buf), a.fecha_vigencia)])
                    buf = []
                buf.append(p)
            if buf:
                chunks.append([Article(a.law_id, a.block_id, a.title, "\n".join(buf), a.fecha_vigencia)])
            continue
        if size + len(a.text) > max_chars and cur:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(a)
        size += len(a.text) + len(a.title) + 2
    if cur:
        chunks.append(cur)
    return chunks


def render_chunk(arts: list[Article]) -> str:
    return "\n\n".join(a.text if a.text.startswith(a.title) else f"{a.title}\n{a.text}" for a in arts)


def build_corpus(refresh: bool = False, out_dir: str | Path | None = None) -> Path:
    ds = dataset_cfg()
    as_of = ds["as_of_date"]
    out = repo_path(out_dir or ds["paths"]["corpus"])
    cache = out / "xml"
    sources = load_yaml("sources.yaml")["sources"]
    rows = []
    for src in sources:
        xml_text = fetch_xml(src["law_id"], cache, refresh)
        arts = parse_articles(xml_text, src["law_id"], as_of)
        if src.get("articles_filter"):
            rx = re.compile(src["articles_filter"])
            arts = [a for a in arts if rx.search(a.title)]
        for i, group in enumerate(chunk_articles(arts, ds["chunk_chars"])):
            rows.append(
                {
                    "chunk_id": f"{src['law_id']}#c{i:04d}",
                    "law_id": src["law_id"],
                    "law_title": src["title"],
                    "domain": src["domain"],
                    "articles": [a.title for a in group],
                    "text": render_chunk(group),
                    "version_date": max((a.fecha_vigencia or "") for a in group) or None,
                    "url": HUMAN_URL.format(id=src["law_id"]),
                }
            )
        log.info("%s: %d articles", src["law_id"], len(arts))
    path = out / "chunks.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "manifest.json").write_text(
        json.dumps({"as_of_date": as_of, "n_chunks": len(rows), "sources": sources,
                    "retrieved": time.strftime("%Y-%m-%d")}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log.info("wrote %d chunks to %s", len(rows), path)
    return path
