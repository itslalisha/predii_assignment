"""Command line interface.

    python3 -m specx build  --manual data/service_manual.pdf
    python3 -m specx query  "Torque for brake caliper bolts"
    python3 -m specx query  "Torque for brake caliper bolts" --backend rules --format csv
    python3 -m specx batch  queries.txt --out outputs/results.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import Config
from .pipeline import SpecPipeline
from .schema import write_csv

DEFAULT_INDEX = "index"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="specx", description="Vehicle spec extraction (RAG + LLM)")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="parse the manual and build the index")
    b.add_argument("--manual", required=True, help=".pdf (or extracted .txt) service manual")
    b.add_argument("--index", default=DEFAULT_INDEX)
    b.add_argument("--no-dense", action="store_true", help="BM25 only (no embedding model download)")
    b.add_argument("--embedding-model", default=Config.embedding_model)
    b.add_argument("--ocr", action="store_true", help="OCR scanned pages without a text layer (needs tesseract)")

    for name in ("query", "batch"):
        q = sub.add_parser(name)
        q.add_argument("text" if name == "query" else "file", help="question" if name == "query" else "one query per line")
        q.add_argument("--index", default=DEFAULT_INDEX)
        q.add_argument("--backend", choices=["ollama", "hf", "rules"], default=Config.backend)
        q.add_argument("--model", help="Ollama model tag or HF model id")
        q.add_argument("--top-k", type=int, default=Config.top_k)
        q.add_argument("--dense-weight", type=float, default=Config.dense_weight, help="RRF weight of dense retrieval")
        q.add_argument("--max-results", type=int, default=Config.max_results)
        q.add_argument("--format", choices=["json", "csv"], default="json")
        q.add_argument("--view", choices=["core", "standard", "full"], default="standard",
                       help="core = the 4 fields from the brief; standard adds imperial value, notes, section, "
                            "pages; full adds evidence line, verification flag and score")
        q.add_argument("--out", help="write results to this file instead of stdout")
        q.add_argument("--show-context", action="store_true", help="print the retrieved chunks too")

    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    if args.cmd == "build":
        cfg = Config(use_dense=not args.no_dense, embedding_model=args.embedding_model, ocr=args.ocr)
        pipe = SpecPipeline.build(args.manual, cfg, index_dir=args.index)
        r = pipe.retriever
        print(f"Indexed {len(r.chunks)} chunks -> {args.index}/  (dense={r.has_dense}, bm25=True)")
        return 0

    cfg = Config(backend=args.backend, top_k=args.top_k, max_results=args.max_results, dense_weight=args.dense_weight)
    if args.model:
        if args.backend == "hf":
            cfg.hf_model = args.model
        else:
            cfg.ollama_model = args.model
    if not Path(args.index, "chunks.jsonl").exists():
        print(f"No index at {args.index}/. Run: python3 -m specx build --manual <file>", file=sys.stderr)
        return 1
    pipe = SpecPipeline.load(args.index, cfg)

    queries = [args.text] if args.cmd == "query" else [
        ln.strip() for ln in Path(args.file).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")
    ]

    rows = []
    for q in queries:
        if args.show_context:
            for c, s in pipe.retrieve(q):
                print(f"--- {s:.4f} {c.chunk_id} {c.context}\n{c.text[:400]}\n", file=sys.stderr)
        for r in pipe.query(q):
            d = getattr(r, args.view)()
            if args.cmd == "batch":
                d = {"query": q, **d}
            rows.append(d)

    if args.format == "csv":
        target = args.out or "/dev/stdout"
        write_csv(rows, target)
    else:
        text = json.dumps(rows, indent=2, ensure_ascii=False)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
        else:
            print(text)
    if args.out:
        print(f"{len(rows)} results -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
