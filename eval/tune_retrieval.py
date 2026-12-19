"""Retrieval-only sweep (no LLM, takes seconds): hit@k for different dense weights and k.

    python3 eval/tune_retrieval.py

hit = the gold value appears in a retrieved chunk of the right section.
Note: tuning on the same 20 gold questions overfits; treat the result as a sanity check.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from specx.config import Config  # noqa: E402
from specx.pipeline import SpecPipeline  # noqa: E402

gold = [json.loads(l) for l in Path(__file__).with_name("gold.jsonl").read_text().splitlines() if l.strip()]
has = lambda v, t: re.search(rf"(?<![\d.]){re.escape(v)}(?![\d])", t) is not None

pipe = SpecPipeline.load("index", Config(backend="rules"))
print(f"dense index: {'on' if pipe.retriever.has_dense else 'off'}\n")
print("dense_weight  " + "  ".join(f"hit@{k:<2d}" for k in (4, 6, 8, 10)) + "   misses@8")
for w in (0.0, 0.25, 0.5, 0.75, 1.0):
    pipe.retriever.dense_weight = w
    row, misses = [], []
    for k in (4, 6, 8, 10):
        pipe.cfg.top_k = k
        hits = 0
        for g in gold:
            ok = any(has(g["value"], c.text) and c.section_id.startswith(g["section"]) for c, _ in pipe.retrieve(g["query"]))
            hits += ok
            if k == 8 and not ok:
                misses.append(g["query"][:30])
        row.append(f"{hits:>2d}/20 ")
    print(f"{w:<12}  " + "  ".join(row) + "   " + "; ".join(misses))
