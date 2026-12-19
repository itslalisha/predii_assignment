"""Step 1b - text cleaning and metadata capture.

The manual is a print-out of HTML pages, so every page carries noise that
hurts both retrieval and extraction:

    SECTION 204-01A: Front Suspension — Rear Wheel Drive (RWD) 2014 F-150 Workshop Manual
    SPECIFICATIONS Procedure revision date: 10/25/2013
    2014 F-150 Workshop Manual Page 1 sur 5
    file:///C:/TSO/.../SE2~us~en~file=SE241A01.HTM~gen~ref.H... 2014-03-01

Those lines are not thrown away: they become metadata (section id, section
title, document type, source document id) attached to every page, and later
to every chunk. Bullet glyphs that the PDF font maps to the letter "z" are
normalised to "- ".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .extract import RawPage

SECTION_RE = re.compile(
    r"^\s*SECTION\s+(?P<id>\d{3}-\d{2}[A-Z]?):\s*(?P<title>.*?)\s*(?:\d{4}\s+F-150\s+Workshop Manual)?\s*$"
)
DOCTYPE_RE = re.compile(r"^\s*(?P<type>[A-Z][A-Z ]+?)\s+Procedure revision date:.*$")
PAGE_HDR_RE = re.compile(r"^\s*\d{4}\s+F-150\s+Workshop Manual\s+Page\s+\d+\s+(?:sur|of)\s+\d+\s*$")
FOOTER_RE = re.compile(r"^\s*file:///.*$")
DOC_ID_RE = re.compile(r"file=([A-Z0-9]+)\.HTM", re.IGNORECASE)
BULLET_RE = re.compile(r"^z\s+")
SPACES_RE = re.compile(r"[ \t]+")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


@dataclass
class CleanPage:
    page_no: int
    doc_id: str | None
    section_id: str | None
    section_title: str | None
    doc_type: str | None
    lines: list[str] = field(default_factory=list)


def clean_page(page: RawPage) -> CleanPage:
    doc_id = section_id = section_title = doc_type = None
    m = DOC_ID_RE.search(page.text)
    if m:
        doc_id = m.group(1).upper()

    lines: list[str] = []
    for raw in page.text.splitlines():
        line = SPACES_RE.sub(" ", CONTROL_RE.sub("-", raw)).strip()
        if not line or FOOTER_RE.match(line) or PAGE_HDR_RE.match(line):
            continue
        sm = SECTION_RE.match(line)
        if sm:
            section_id, section_title = sm.group("id"), sm.group("title").strip()
            continue
        dm = DOCTYPE_RE.match(line)
        if dm:
            doc_type = dm.group("type").strip()
            continue
        line = BULLET_RE.sub("- ", line)
        lines.append(line)

    return CleanPage(page.page_no, doc_id, section_id, section_title, doc_type, lines)


def clean_pages(pages: list[RawPage]) -> list[CleanPage]:
    return [clean_page(p) for p in pages]
