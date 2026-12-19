"""Output schema. The first four fields are exactly the format the assignment asks for;
the rest is provenance so every answer can be traced back to the manual."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

CORE_FIELDS = ["component", "spec_type", "value", "unit"]
STANDARD_FIELDS = CORE_FIELDS + ["secondary_value", "secondary_unit", "notes", "section", "pages"]


@dataclass
class SpecResult:
    component: str
    spec_type: str
    value: str
    unit: str
    secondary_value: str | None = None   # e.g. the lb-ft figure next to the Nm figure
    secondary_unit: str | None = None
    notes: str | None = None             # variant / condition, e.g. "SVT Raptor"
    section: str | None = None           # e.g. "206-03 Front Disc Brake"
    source_title: str | None = None      # e.g. "Torque Specifications"
    pages: list[int] = field(default_factory=list)
    evidence: str | None = None          # the exact source line
    verified: bool = False               # value found verbatim in the retrieved text
    method: str = "llm"                  # "llm" | "rules"
    score: float = 0.0

    def core(self) -> dict:
        return {k: getattr(self, k) for k in CORE_FIELDS}

    def standard(self) -> dict:
        """Core fields + the context needed to tell e.g. front and rear brake values apart."""
        return {k: getattr(self, k) for k in STANDARD_FIELDS}

    def full(self) -> dict:
        return asdict(self)


def write_json(results: list[SpecResult], path: str | Path, view: str = "standard") -> None:
    rows = [getattr(r, view)() for r in results]
    Path(path).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(rows: list[dict], path: str | Path) -> None:
    if not rows:
        Path(path).write_text("")
        return
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (";".join(map(str, v)) if isinstance(v, list) else v) for k, v in r.items()})
