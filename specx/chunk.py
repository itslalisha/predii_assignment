"""Step 2a - structure-aware chunking.

1. Pages are grouped into *documents*: each procedure in the manual was one
   HTML file (SE240003.HTM ...), and the footer tells us which one, so a
   procedure that spans five pages becomes one logical unit.
2. Each document inherits its section metadata (e.g. "206-03 Front Disc Brake",
   "SPECIFICATIONS") from the page that carried the header.
3. Long documents are split on line boundaries into ~chunk_words windows with
   overlap. Table rows are never cut in half, and when a torque table carries
   over into the next chunk its column header is repeated, so the rows stay
   interpretable on their own.
4. Every chunk gets a short context prefix ("[206-03 Front Disc Brake |
   SPECIFICATIONS | Torque Specifications]") that is embedded together with
   the text. This lets a query like "front brake caliper torque" match the
   right section even when the chunk body only says "Brake caliper flow bolt 35 26".
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .clean import CleanPage

TABLE_HEADER_RE = re.compile(r"^(Description\s+Nm\b.*|Item\s+Specification\b.*)$")
ROW_END_RE = re.compile(r"(\d|—|-)\s*$")


@dataclass
class Document:
    doc_id: str
    section_id: str
    section_title: str
    doc_type: str
    title: str
    pages: list[int]
    lines: list[str]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    section_id: str
    section_title: str
    doc_type: str
    title: str
    pages: list[int]
    text: str

    @property
    def context(self) -> str:
        return f"[{self.section_id} {self.section_title} | {self.doc_type} | {self.title}]"

    @property
    def embed_text(self) -> str:
        return f"{self.context}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def group_documents(pages: list[CleanPage]) -> list[Document]:
    docs: list[Document] = []
    cur: Document | None = None
    last_section = ("unknown", "Unknown section")
    for i, p in enumerate(pages):
        doc_id = p.doc_id or (cur.doc_id if cur else f"DOC{i}")
        if cur is None or doc_id != cur.doc_id:
            cur = Document(doc_id, last_section[0], last_section[1], "UNKNOWN", "", [], [])
            docs.append(cur)
        if p.section_id:
            cur.section_id, cur.section_title = p.section_id, p.section_title or ""
            last_section = (cur.section_id, cur.section_title)
        if p.doc_type:
            cur.doc_type = p.doc_type
        cur.pages.append(p.page_no)
        cur.lines.extend(p.lines)

    # a procedure file can be interrupted by another one; keep ids unique
    seen: dict[str, int] = {}
    for d in docs:
        d.title = next((ln for ln in d.lines if ln.strip()), d.doc_id)
        if d.doc_id in seen:
            seen[d.doc_id] += 1
            d.doc_id = f"{d.doc_id}_{seen[d.doc_id]}"
        else:
            seen[d.doc_id] = 0
    return [d for d in docs if d.lines]


def chunk_documents(docs: list[Document], chunk_words: int = 220, overlap_words: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []
    for d in docs:
        for n, text in enumerate(_split_lines(d.lines, chunk_words, overlap_words)):
            chunks.append(
                Chunk(
                    chunk_id=f"{d.doc_id}-{n:02d}",
                    doc_id=d.doc_id,
                    section_id=d.section_id,
                    section_title=d.section_title,
                    doc_type=d.doc_type,
                    title=d.title,
                    pages=d.pages,
                    text=text,
                )
            )
    return chunks


def _split_lines(lines: list[str], max_words: int, overlap_words: int) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    cur_words = 0
    table_header: str | None = None

    def flush() -> list[str]:
        out.append("\n".join(cur))
        # carry the tail of the chunk over as overlap
        tail, words = [], 0
        for ln in reversed(cur):
            w = len(ln.split())
            if words + w > overlap_words:
                break
            tail.insert(0, ln)
            words += w
        return tail

    for ln in lines:
        if TABLE_HEADER_RE.match(ln):
            table_header = ln
        w = len(ln.split())
        if cur and cur_words + w > max_words:
            cur = flush()
            # continuing a table: repeat its header so the rows keep their units
            if table_header and ROW_END_RE.search(ln) and table_header not in cur:
                cur.insert(0, table_header)
            cur_words = sum(len(x.split()) for x in cur)
        cur.append(ln)
        cur_words += w
    if cur:
        out.append("\n".join(cur))
    return out
