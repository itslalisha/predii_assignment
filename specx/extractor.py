"""Step 3b - turn retrieved chunks into structured specs.

LLM path
    The top-k chunks go into one prompt with a strict JSON schema and a
    one-shot example built on a *fictional* part (so the model cannot copy the
    example's numbers into a real answer). Temperature 0 / greedy decoding.

Grounding (hallucination guard)
    An LLM answer is kept only if its value appears in a retrieved chunk *on a
    line whose neighbourhood mentions the component* (at least half of the
    component's informative words within two lines). A value that merely
    appears somewhere, e.g. "18" in "Brake master cylinder nuts 25 18 —"
    for a "wheel speed sensor bolt", is rejected. Answers whose unit does not
    fit the asked spec type (a torque in "inch") are rejected too.

Hybrid merge
    The deterministic rule parser runs on the same chunks. Its candidates are
    merged with the LLM's: an answer both agree on gets a bonus, and the rules
    act as a safety net when the LLM misses a row or returns broken JSON.

Ranking
    IDF-weighted overlap between the query and each result's component (and its
    section), so "caliper" counts far more than "bolt".
"""

from __future__ import annotations

import logging
import re

from .chunk import Chunk
from .llm import LLMError, parse_json_loose
from .retrieve import tokenize
from .rules import parse_chunk
from .schema import SpecResult

log = logging.getLogger(__name__)

SPEC_TYPE_KEYWORDS = {
    "Torque": ["torque", "tighten", "tightening", "nm", "lb-ft"],
    "Fill Capacity": ["capacity", "fill", "how much fluid", "how much oil", "quantity", "volume"],
    "Part Number": ["part number", "part no", "part #", "specification number", "which fluid", "which lubricant"],
    "Pressure": ["pressure", "psi", "kpa"],
    "Thickness": ["thickness", "thick"],
    "Runout": ["runout"],
    "Wear": ["wear", "taper"],
}
# units that make sense for a spec type (others are rejected)
TYPE_UNITS = {
    "Torque": {"nm", "lb-ft", "lb-in"},
    "Fill Capacity": {"l", "ml", "qt", "pt", "oz"},
    "Pressure": {"kpa", "psi", "bar"},
    "Thickness": {"mm", "in"},
    "Runout": {"mm", "in"},
}
QUERY_NOISE = {
    "torque", "tighten", "tightening", "spec", "specs", "specification", "value", "capacity", "fill",
    "part", "number", "nm", "lb", "ft", "required", "need", "needed", "minimum", "maximum", "max", "min",
    "pressure", "thickness", "runout", "quantity", "much", "f-150", "2014", "ford",
}
GENERIC = {"nut", "bolt", "screw", "stud", "fastener", "fitting", "it", "the"}
UNIT_TAIL_RE = re.compile(r"^\s*(?P<v>[\d.,]+(?:\s*-\s*[\d.,]+)?)\s*(?P<u>[A-Za-z°][A-Za-z\-°]*)\s*$")

SYSTEM_PROMPT = """You extract vehicle specifications from automotive service manual excerpts.
Rules:
- Use ONLY values that appear in the excerpts. Never guess or convert numbers.
- Only answer the question asked: the component and the kind of value it asks for.
- Return one entry per matching component or variant (e.g. a 4WD row and an RWD row are two entries).
- "value" is only the number exactly as written, WITHOUT the unit. Put the metric figure in value/unit and the
  imperial figure, if given, in secondary_value/secondary_unit. For a part number, value is the part number
  and unit is "".
- spec_type is one of "Torque", "Fill Capacity", "Part Number", "Thickness", "Runout", "Pressure", "Wear", "Other".
- "source" is the excerpt number the value came from.
- At most 6 entries. If nothing in the excerpts answers the question, return {"results": []}.
- The example below only shows the format. Its part does not exist; never copy it.
Respond with compact JSON only, in this shape:
{"results": [{"component": str, "spec_type": str, "value": str, "unit": str,
  "secondary_value": str|null, "secondary_unit": str|null, "notes": str|null, "source": int}]}"""

FEW_SHOT = """Example (format only)
Question: Torque for the example bracket bolts
Excerpt [1] [000-00 Example Section | SPECIFICATIONS | Torque Specifications]
Description Nm lb-ft lb-in
Example bracket bolts 42 31 —
Example bracket bolts (Heavy Duty) 47 35 —
Answer: {"results": [{"component": "Example bracket bolts", "spec_type": "Torque", "value": "42", "unit": "Nm", "secondary_value": "31", "secondary_unit": "lb-ft", "notes": null, "source": 1}, {"component": "Example bracket bolts", "spec_type": "Torque", "value": "47", "unit": "Nm", "secondary_value": "35", "secondary_unit": "lb-ft", "notes": "Heavy Duty", "source": 1}]}
"""


class Extractor:
    min_overlap_abs = 0.25   # a candidate must cover >= 25% of the (IDF-weighted) query words
    min_overlap_rel = 0.6    # ... and >= 60% of what the best candidate covers
    llm_bonus = 0.05         # LLM picked it
    agree_bonus = 0.10       # LLM and rules both found it

    def __init__(self, llm=None, max_results: int = 5, keep_unverified: bool = False,
                 idf: dict[str, float] | None = None, hybrid: bool = True):
        self.llm = llm
        self.idf = idf or {}
        self.max_results = max_results
        self.keep_unverified = keep_unverified
        self.hybrid = hybrid

    # ------------------------------------------------------------------ public
    def extract(self, query: str, hits: list[tuple[Chunk, float]]) -> list[SpecResult]:
        chunks = [c for c, _ in hits]
        rule_results = self._extract_rules(chunks)
        if self.llm is None:
            return self._finalise(query, rule_results)
        try:
            llm_results = self._extract_llm(query, chunks)
        except LLMError as e:
            log.warning("%s -> falling back to rule-based extraction", e)
            return self._finalise(query, rule_results)
        if not self.hybrid:
            return self._finalise(query, llm_results)
        return self._finalise(query, self._merge(llm_results, rule_results))

    # ------------------------------------------------------------------ LLM
    def _extract_llm(self, query: str, chunks: list[Chunk]) -> list[SpecResult]:
        excerpts = "\n\n".join(f"Excerpt [{i}] {c.context}\n{c.text}" for i, c in enumerate(chunks, start=1))
        user = f"{FEW_SHOT}\nNow the real task.\nQuestion: {query}\n\n{excerpts}\n\nAnswer:"
        raw = self.llm.generate(SYSTEM_PROMPT, user)
        data = parse_json_loose(raw)
        items = data.get("results", []) if isinstance(data, dict) else data

        out = []
        for it in items if isinstance(items, list) else []:
            if not isinstance(it, dict) or not it.get("value"):
                continue
            value, unit = _split_unit(str(it.get("value")).strip(), str(it.get("unit") or "").strip())
            unit = normalise_unit(unit)
            component = str(it.get("component") or "").strip()
            res = SpecResult(
                component=component,
                spec_type=canonical_type(str(it.get("spec_type") or ""), unit),
                value=value,
                unit=unit,
                secondary_value=_s(it.get("secondary_value")),
                secondary_unit=_s(it.get("secondary_unit")),
                notes=_s(it.get("notes")),
                method="llm",
            )
            src = _to_int(it.get("source"))
            preferred = chunks[src - 1] if src and 1 <= src <= len(chunks) else None
            found = ground(value, component, chunks, preferred)
            if found:
                chunk, line = found
                res.verified = True
                res.section = f"{chunk.section_id} {chunk.section_title}"
                res.source_title = chunk.title
                res.pages = chunk.pages
                res.evidence = line
            out.append(res)
        return out

    # ------------------------------------------------------------------ rules
    def _extract_rules(self, chunks: list[Chunk]) -> list[SpecResult]:
        out = []
        for rank, c in enumerate(chunks):
            for r in parse_chunk(c):
                r.score = -rank * 0.01  # tie-break by retrieval rank
                out.append(r)
        return out

    def _merge(self, llm_results: list[SpecResult], rule_results: list[SpecResult]) -> list[SpecResult]:
        """When the LLM and the rule parser agree, keep the rule parser's record (its units and
        columns are read deterministically) with a bonus, and drop the LLM's copy."""
        merged = list(rule_results)
        for l in llm_results:
            twin = next((r for r in rule_results if l.verified and l.value == r.value and l.section == r.section
                         and _comp_overlap(l.component, r.component) >= 0.5), None)
            if twin is not None:
                twin.method = "llm+rules"
                twin.score += self.agree_bonus
                twin.notes = twin.notes or l.notes
            else:
                l.score += self.llm_bonus
                merged.append(l)
        return merged

    # ------------------------------------------------------------------ filtering + ranking
    def _finalise(self, query: str, results: list[SpecResult]) -> list[SpecResult]:
        wanted_types = detect_spec_types(query)
        q_tokens = component_tokens(query)

        scored = []
        for r in results:
            if not r.verified and not self.keep_unverified:
                continue
            if wanted_types and r.spec_type not in wanted_types:
                continue
            if not unit_fits(r.spec_type, r.unit):
                continue
            comp_tokens = set(tokenize(f"{r.component} {r.notes or ''}"))
            ctx_tokens = comp_tokens | set(tokenize(f"{r.section or ''} {r.source_title or ''}"))
            r._ctx = 1.0
            if q_tokens:
                comp_overlap = self._overlap(q_tokens, comp_tokens)
                ctx_overlap = self._overlap(q_tokens, ctx_tokens)
                if comp_overlap == 0:
                    continue
                r.score += 0.7 * comp_overlap + 0.3 * ctx_overlap - negation_penalty(query, r)
                r._ctx = ctx_overlap
            scored.append(r)

        # keep candidates whose query coverage (component + section, since "9.75" lives in
        # the section title, not in the row) is close to the best one
        best = max((r._ctx for r in scored), default=0.0)
        floor = max(self.min_overlap_abs, self.min_overlap_rel * best)
        kept = [r for r in scored if r._ctx >= floor]

        seen, unique = set(), []
        for r in sorted(kept, key=lambda r: -r.score):
            key = (" ".join(sorted(set(tokenize(r.component)))), r.value, r.unit.lower(), r.section)
            if key not in seen:
                seen.add(key)
                unique.append(r)
        return unique[: self.max_results]

    def _overlap(self, q: set[str], c: set[str]) -> float:
        w = lambda t: max(self.idf.get(t, 1.0), 0.1)
        total = sum(w(t) for t in q)
        return sum(w(t) for t in q & c) / total if total else 0.0


# ---------------------------------------------------------------------- query analysis
EXPANSIONS = {
    "Torque": "Nm",
    "Fill Capacity": "Material Item Specification Fill Capacity",
    "Part Number": "Material Item Specification Fill Capacity Motorcraft US Canada",
    "Pressure": "kPa psi pressure",
}


def expand_query(query: str) -> str:
    """Keywords that the manual uses for the spec type being asked about.
    "part number" never appears in the manual; the part numbers sit in "Material" tables."""
    return " ".join(EXPANSIONS[t] for t in detect_spec_types(query) if t in EXPANSIONS)


def detect_spec_types(query: str) -> set[str]:
    q = query.lower()
    return {t for t, kws in SPEC_TYPE_KEYWORDS.items() if any(k in q for k in kws)}


_NOISE_TOKENS = {t for n in QUERY_NOISE for t in tokenize(n)}


def component_tokens(query: str) -> set[str]:
    return {t for t in tokenize(query) if t not in _NOISE_TOKENS}


def canonical_type(label: str, unit: str = "") -> str:
    l, u = label.lower(), unit.lower()
    for key, name in (("torque", "Torque"), ("capacity", "Fill Capacity"), ("fill", "Fill Capacity"),
                      ("volume", "Fill Capacity"), ("part", "Part Number"), ("pressure", "Pressure"),
                      ("thick", "Thickness"), ("runout", "Runout"), ("wear", "Wear")):
        if key in l:
            return name
    for name, units in TYPE_UNITS.items():  # fall back on the unit
        if u in units and name in ("Torque", "Fill Capacity", "Pressure"):
            return name
    return label.strip().title() or "Other"


UNIT_ALIASES = {
    "nm": "Nm", "n·m": "Nm", "n.m": "Nm", "n-m": "Nm", "n m": "Nm", "newton meter": "Nm", "newton-meters": "Nm",
    "lb-ft": "lb-ft", "lb ft": "lb-ft", "lbf-ft": "lb-ft", "ft-lb": "lb-ft", "ft lb": "lb-ft", "ft-lbs": "lb-ft",
    "lb-in": "lb-in", "lb in": "lb-in", "in-lb": "lb-in", "in-lbs": "lb-in",
    "l": "L", "liter": "L", "liters": "L", "litre": "L", "litres": "L", "ml": "ml",
    "pt": "pt", "pint": "pt", "pints": "pt", "qt": "qt", "quart": "qt", "quarts": "qt", "oz": "oz",
    "mm": "mm", "in": "in", "inch": "in", "inches": "in", "kpa": "kPa", "psi": "psi",
}


def normalise_unit(unit: str) -> str:
    return UNIT_ALIASES.get(unit.strip().lower(), unit.strip())


NEG_RE = re.compile(r"\b(?:non|without|except|w/o)[\s-]+([a-z0-9][a-z0-9-]*)")


def negation_penalty(query: str, r: SpecResult) -> float:
    """'Non Traction-Lok equipped' must not win for a question about Traction-Lok (and vice versa)."""
    q = query.lower()
    text = f"{r.component} {r.notes or ''}".lower()
    q_neg = set(NEG_RE.findall(q))
    r_neg = set(NEG_RE.findall(text))
    penalty = 0.0
    for term in r_neg - q_neg:          # result is the negated variant, query is not
        if term in q:
            penalty += 0.15
    for term in q_neg - r_neg:          # query asks for the negated variant, result is not
        if term in text:
            penalty += 0.15
    return penalty


def unit_fits(spec_type: str, unit: str) -> bool:
    allowed = TYPE_UNITS.get(spec_type)
    return allowed is None or unit.lower() in allowed


# ---------------------------------------------------------------------- grounding
def ground(value: str, component: str, chunks: list[Chunk], preferred: Chunk | None = None):
    """Return (chunk, line) where the value appears near the component, or None."""
    order = ([preferred] if preferred else []) + [c for c in chunks if c is not preferred]
    for chunk in order:
        lines = chunk.text.splitlines()
        for i, ln in enumerate(lines):
            if not _value_in(value, ln):
                continue
            window = " ".join(lines[max(0, i - 2) : i + 2])
            if _component_near(component, window):
                return chunk, ln
    return None


def _component_near(component: str, window: str) -> bool:
    ctoks = set(tokenize(component)) - GENERIC - _NOISE_TOKENS
    if not ctoks:
        return True
    wtoks = set(tokenize(window))
    return len(ctoks & wtoks) / len(ctoks) >= 0.5


def _comp_overlap(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    return len(ta & tb) / max(1, min(len(ta), len(tb)))


# ---------------------------------------------------------------------- small helpers
def _split_unit(value: str, unit: str) -> tuple[str, str]:
    """Small models often write "1.66L" or "32 mm" into the value field."""
    m = UNIT_TAIL_RE.match(value)
    if m:
        value = m.group("v").strip()
        unit = unit or m.group("u")
    return value, unit


def _value_in(value: str, text: str) -> bool:
    v = re.escape(value.strip())
    return re.search(rf"(?<![\d.]){v}(?![\d])", text) is not None


def _to_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _s(x):
    if x is None:
        return None
    x = str(x).strip()
    if not x or x.lower() in ("null", "none", "—", "-"):
        return None
    return x
