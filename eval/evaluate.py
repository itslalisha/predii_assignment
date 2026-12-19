"""Evaluate retrieval and extraction against a small hand-checked gold set.

    python3 eval/evaluate.py --backend rules
    python3 eval/evaluate.py --backend ollama --model llama3.2:3b

Metrics
    retrieval hit@k  - the gold value appears in one of the top-k chunks of the right section
    answer recall    - the gold value is among the returned results (right section)
    top-1 accuracy   - the first returned result carries the gold value
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from specx.config import Config  # noqa: E402
from specx.pipeline import SpecPipeline  # noqa: E402


def contains(value: str, text: str) -> bool:
    return re.search(rf"(?<![\d.]){re.escape(value)}(?![\d])", text) is not None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="index")
    ap.add_argument("--gold", default=str(Path(__file__).with_name("gold.jsonl")))
    ap.add_argument("--backend", default="rules", choices=["rules", "ollama", "hf"])
    ap.add_argument("--model")
    ap.add_argument("--top-k", type=int, default=Config.top_k)
    ap.add_argument("--dense-weight", type=float, default=Config.dense_weight)
    ap.add_argument("--out", help="write per-query results as JSON")
    args = ap.parse_args()

    cfg = Config(backend=args.backend, top_k=args.top_k, dense_weight=args.dense_weight)
    if args.model:
        setattr(cfg, "hf_model" if args.backend == "hf" else "ollama_model", args.model)
    pipe = SpecPipeline.load(args.index, cfg)
    gold = [json.loads(line) for line in Path(args.gold).read_text().splitlines() if line.strip()]

    hit = recall = top1 = 0
    rows = []
    for g in gold:
        hits = pipe.retrieve(g["query"])
        r_ok = any(contains(g["value"], c.text) and c.section_id.startswith(g["section"]) for c, _ in hits)
        results = pipe.extractor.extract(g["query"], hits)
        a_ok = any(contains(g["value"], r.value) and (r.section or "").startswith(g["section"]) for r in results)
        t_ok = bool(results) and contains(g["value"], results[0].value)
        hit, recall, top1 = hit + r_ok, recall + a_ok, top1 + t_ok
        first = results[0] if results else None
        print(f"{'✓' if r_ok else '✗'}R {'✓' if a_ok else '✗'}A {'✓' if t_ok else '✗'}1  {g['query'][:55]:55s} "
              f"gold={g['value']:7s} got={(first.value + ' ' + first.unit) if first else '-'}")
        rows.append({**g, "retrieval_hit": r_ok, "answer_found": a_ok, "top1": t_ok,
                     "results": [r.standard() for r in results]})

    n = len(gold)
    dense = "on" if pipe.retriever.has_dense else "off"
    model = (cfg.hf_model if args.backend == "hf" else cfg.ollama_model) if args.backend != "rules" else "-"
    print(f"\nbackend={args.backend} model={model} dense={dense} dense_weight={args.dense_weight} "
          f"top_k={args.top_k}  n={n}")
    print(f"retrieval hit@{args.top_k}: {hit}/{n} = {hit / n:.0%}")
    print(f"answer recall:    {recall}/{n} = {recall / n:.0%}")
    print(f"top-1 accuracy:   {top1}/{n} = {top1 / n:.0%}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
