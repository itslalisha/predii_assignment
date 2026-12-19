"""Deterministic spec parser: no LLM, no network.

Used in two ways:
1. As the `rules` backend, so the pipeline runs on any machine.
2. As a baseline to compare the LLM output against.

It recognises the four patterns that carry most specs in this manual:

* torque tables      "Brake caliper flow bolt 35 26 —"      (under "Description Nm lb-ft lb-in")
* spec rows          "Brake disc minimum thickness 32 mm (1.259 in)"
* inline torque      "Tighten the tie-rod end jam nut(s) to 103 Nm (76 lb-ft)."
* material tables    lubricant / fluid name, part number and fill capacity
"""

from __future__ import annotations

import re

from .chunk import Chunk
from .schema import SpecResult

NUM = r"\d+(?:[.,]\d+)?"
CELL = rf"(?:{NUM}|—|-)"

TORQUE_HDR_RE = re.compile(r"^Description\s+(Nm(?:\s+lb-ft)?(?:\s+lb-in)?)\s*$")
ANY_HDR_RE = re.compile(r"^(Description\s+Nm|Item\s+Specification|Material)\b")
SPEC_ROW_RE = re.compile(
    rf"^(?P<desc>[A-Za-z][^\n]*?)\s+(?P<v>{NUM}(?:\s?-\s?{NUM})?)\s?(?P<u>mm|in|Nm|kPa|psi|L|ml|°)\s*"
    rf"\((?P<v2>{NUM}(?:\s?-\s?{NUM})?)\s?(?P<u2>in|mm|lb-ft|lb-in|psi|kPa|pt|qt|oz|°F)\)\s*$"
)
INLINE_TORQUE_RE = re.compile(
    rf"[Tt]ighten\s+(?:the\s+)?(?P<comp>[^.;:]{{2,90}}?)\s+to\s+(?P<v>{NUM})\s?Nm"
    rf"(?:\s*\((?P<v2>{NUM})\s?(?P<u2>lb-ft|lb-in)\))?"
)
INSTALL_RE = re.compile(
    r"(?:Install|Position|Connect)\s+(?:the\s+)?(?:\d+\s+)?(?:new\s+)?"
    r"(?P<comp>[A-Za-z0-9 \-/()]+?(?:nut|bolt|screw|stud|fitting)s?(?:\(s\))?)\b"
)
CAPACITY_RE = re.compile(
    rf"(?<![\w\-.,])(?P<v>{NUM})\s?(?P<u>L|ml|qt|pt|oz)\b\s*(?:\((?P<v2>{NUM})\s?(?P<u2>pt|qt|oz|L|ml)\))?"
)
PART_NO_RE = re.compile(r"\b(?:[A-Z]{1,4}\d?-[A-Z0-9]+(?:-[A-Z0-9]+)*|[A-Z]{2,}\d+[A-Z0-9-]*)\b")
GENERIC_COMPONENTS = {"nut", "nuts", "bolt", "bolts", "nut(s)", "bolt(s)", "screw", "screws", "fasteners", "it"}


def parse_chunk(chunk: Chunk) -> list[SpecResult]:
    lines = chunk.text.splitlines()
    out: list[SpecResult] = []
    out += _torque_tables(lines, chunk)
    out += _spec_rows(lines, chunk)
    out += _inline_torque(chunk)
    out += _material_table(lines, chunk)
    return out


# ---------------------------------------------------------------- torque tables
def _torque_tables(lines: list[str], chunk: Chunk) -> list[SpecResult]:
    out, cols, i = [], None, 0
    while i < len(lines):
        ln = lines[i]
        hdr = TORQUE_HDR_RE.match(ln)
        if hdr:
            cols = hdr.group(1).split()
            i += 1
            continue
        if cols and ANY_HDR_RE.match(ln):
            cols = None
        if cols:
            row_re = re.compile(rf"^(?P<desc>[A-Za-z(][^\n]*?)\s+" + r"\s+".join([f"({CELL})"] * len(cols)) + r"\s*$")
            m = row_re.match(ln)
            if not m and i + 1 < len(lines):  # row wrapped onto two lines
                m = row_re.match(ln + " " + lines[i + 1])
                if m:
                    i += 1
            if m:
                vals = dict(zip(cols, m.groups()[1:]))
                primary = next(((u, v) for u, v in vals.items() if _is_num(v)), None)
                if primary:
                    secondary = next(((u, v) for u, v in vals.items() if _is_num(v) and u != primary[0]), (None, None))
                    out.append(_result(chunk, m.group("desc"), "Torque", primary[1], primary[0], *secondary[::-1],
                                       evidence=m.group(0)))
        i += 1
    return out


# ---------------------------------------------------------------- "Item Specification" rows
def _spec_rows(lines: list[str], chunk: Chunk) -> list[SpecResult]:
    out = []
    for ln in lines:
        m = SPEC_ROW_RE.match(ln)
        if not m:
            continue
        desc, unit = m.group("desc").strip(), m.group("u")
        out.append(_result(chunk, desc, _spec_type(desc, unit), m.group("v"), unit, m.group("v2"), m.group("u2"),
                           evidence=ln))
    return out


# ---------------------------------------------------------------- inline "Tighten ... to X Nm"
def _inline_torque(chunk: Chunk) -> list[SpecResult]:
    text = " ".join(chunk.text.splitlines())
    out = []
    for m in INLINE_TORQUE_RE.finditer(text):
        comp = m.group("comp").strip()
        notes = None
        if comp.lower() in GENERIC_COMPONENTS:
            # "Tighten the nuts to 55 Nm" -> look back for what was installed
            prev = list(INSTALL_RE.finditer(text[max(0, m.start() - 400) : m.start()]))
            if prev:
                notes = f"generic '{comp}' resolved from the preceding step"
                comp = prev[-1].group("comp").strip()
        comp = re.sub(r"^(?:\d+\s+)?(?:new\s+)?", "", comp)
        out.append(_result(chunk, comp, "Torque", m.group("v"), "Nm", m.group("v2"), m.group("u2"),
                           notes=notes, evidence=m.group(0)))
    return out


# ---------------------------------------------------------------- material tables
VARIANT_CONT_RE = re.compile(r"^(Traction-Lok|Non\b|ELD\b)|\b(equipped|only)\b")


def _material_table(lines: list[str], chunk: Chunk) -> list[SpecResult]:
    """Rows of "Material | Item | Specification | Fill Capacity" wrap over many lines, e.g.

        Motorcraft® SAE 80W-90            <- name
        Premium Rear Axle Lubricant       <- name
        XY-80W90-QL (US); CXY80W90-1L     <- part number
        WSP-M2C197-A                      <- Ford specification
        1.66L                             <- fill capacity
        (3.5 pt)

    A row ends at "—" (no capacity), or after a capacity once the next line
    starts a new name (capital letter, not a variant note like "Traction-Lok equipped").
    """
    out, block, in_table = [], [], False
    for i, ln in enumerate(lines):
        if ln.startswith("Item Specification Fill"):
            in_table, block = True, []
            continue
        if not in_table or ln in ("Capacity", "Material"):
            continue
        if ANY_HDR_RE.match(ln) or ln == "Item Specification":
            if block:
                out += _material_block(block, chunk)
            in_table, block = False, []
            continue
        block.append(ln)
        has_cap = CAPACITY_RE.search(" ".join(block)) is not None
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        ends_row = (ln.endswith("—") and not has_cap) or (
            has_cap and (not nxt or (nxt[:1].isupper() and not VARIANT_CONT_RE.search(nxt)))
        )
        if ends_row:
            out += _material_block(block, chunk)
            block = []
    if in_table and block:
        out += _material_block(block, chunk)
    return out


def _material_block(block: list[str], chunk: Chunk) -> list[SpecResult]:
    name_lines, part = [], None
    for ln in block:
        if "(US)" in ln or (name_lines and PART_NO_RE.search(ln)):
            part = ln
            break
        name_lines.append(ln)
    name = " ".join(name_lines).strip(" -")
    if not name or name[0].islower():
        return []
    joined = " ".join(block)
    res = []
    if part:
        part_text = part
        idx = block.index(part)
        if idx + 1 < len(block) and block[idx + 1].startswith("(Canada)"):
            part_text += " " + block[idx + 1]
        res.append(_result(chunk, name, "Part Number", part_text.strip(" —"), "", evidence=part))
    caps = list(CAPACITY_RE.finditer(joined))
    for j, m in enumerate(caps):
        tail_end = caps[j + 1].start() if j + 1 < len(caps) else len(joined)
        note = joined[m.end() : tail_end].strip(" —()") or None
        res.append(_result(chunk, name, "Fill Capacity", m.group("v"), m.group("u"), m.group("v2"),
                           m.group("u2"), notes=note, evidence=m.group(0)))
    return res


# ---------------------------------------------------------------- helpers
def _is_num(v: str | None) -> bool:
    return bool(v) and v not in ("—", "-")


def _spec_type(desc: str, unit: str) -> str:
    d = desc.lower()
    if unit == "Nm" or "torque" in d:
        return "Torque"
    if unit in ("kPa", "psi") or "pressure" in d:
        return "Pressure"
    if unit in ("L", "ml"):
        return "Fill Capacity"
    if unit == "°" or "angle" in d:
        return "Angle"
    for kw in ("thickness", "runout", "clearance", "wear", "diameter", "height", "backlash", "play", "endplay"):
        if kw in d:
            return kw.title()
    return "Dimension"


def _result(chunk, component, spec_type, value, unit, secondary_value=None, secondary_unit=None,
            notes=None, evidence=None) -> SpecResult:
    return SpecResult(
        component=component.strip(),
        spec_type=spec_type,
        value=str(value).strip(),
        unit=unit,
        secondary_value=secondary_value,
        secondary_unit=secondary_unit,
        notes=notes,
        section=f"{chunk.section_id} {chunk.section_title}",
        source_title=chunk.title,
        pages=chunk.pages,
        evidence=evidence,
        verified=True,  # copied verbatim from the text
        method="rules",
    )
