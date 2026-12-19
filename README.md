# Vehicle Specification Extraction (RAG + local LLM)

Extracts structured vehicle specifications (torque values, fluid capacities, part numbers, wear limits)
from an automotive service manual. The sample is the 2014 Ford F-150 Workshop Manual: suspension, driveline
and brakes, 852 pages.

```bash
$ python3 -m specx query "Torque for brake caliper bolts" --view core
[
  {"component": "Brake caliper flow bolt",       "spec_type": "Torque", "value": "35",  "unit": "Nm"},
  {"component": "Brake caliper guide pin bolts", "spec_type": "Torque", "value": "33",  "unit": "Nm"},
  ...
]
```

**Everything is free and local:** no API key, no paid service. Embeddings come from Sentence-Transformers,
the vector store is FAISS, and the LLM runs through Ollama (Llama-3.2 3B) or Hugging Face transformers.

---

## Quick start

```bash
pip install -r requirements.txt accelerate

# 1. Local LLM, pick one (both free, no API key):
#    a) Hugging Face transformers on a GPU (used for the results below): nothing to install,
#       add  --backend hf --model Qwen/Qwen2.5-7B-Instruct  to the commands
#    b) Ollama: install from https://ollama.com/download, then
ollama pull llama3.2:3b

# 2. Build the index (parse → clean → chunk → embed)
#    put the service manual from the assignment at data/service_manual.pdf (not included in the repo: copyrighted)
python3 -m specx build --manual data/service_manual.pdf      # or data/service_manual.txt

# 3. Ask (default backend: ollama)
python3 -m specx query "Torque for brake caliper bolts" --backend hf --model Qwen/Qwen2.5-7B-Instruct
python3 -m specx query "Torque for brake caliper bolts"
python3 -m specx query "9.75-inch rear axle lubricant capacity" --format csv
python3 -m specx batch queries.txt --out outputs/results.json

# 4. UI (bonus)
python3 -m streamlit run app.py
```

| Option | Meaning |
|---|---|
| `--backend ollama` (default) | local LLM through Ollama; `--model mistral` / `llama3.1:8b` / `qwen2.5:7b` also work |
| `--backend hf` | Hugging Face transformers, default `Qwen/Qwen2.5-1.5B-Instruct`; on a GPU use `--model Qwen/Qwen2.5-7B-Instruct`. No Ollama needed, works on Colab |
| `--backend rules` | no LLM at all: deterministic regex parser (also the automatic fallback) |
| `--view core / standard / full` | `core` = exactly the 4 fields of the brief; `standard` adds imperial value, variant notes, section, pages; `full` adds the evidence line and verification flag |
| `build --no-dense` | BM25 only, skips the embedding-model download |
| `build --ocr` | OCR pages that have no text layer (needs `tesseract`) |

Tests: `python3 -m pytest -q` (19 tests: parsers, a mock Ollama server, and regression tests for every LLM
failure seen in the evaluation below).
Evaluation: `python3 eval/evaluate.py --backend hf --model Qwen/Qwen2.5-7B-Instruct`; retrieval sweep: `python3 eval/tune_retrieval.py`.

---

## Design

```
 PDF ──► 1. extract ──► 2. clean ──► 3. chunk ──► 4. index ──────────────┐
         PyMuPDF       headers →     per-procedure   BM25 + FAISS         │
                       metadata      docs, table-    (MiniLM embeddings)  │
                                     aware split                          ▼
 query ──► query analysis ──► 5. hybrid retrieval (RRF) ──► 6. extraction ──► 7. grounding check ──► JSON / CSV
           spec type,             top-k chunks               LLM (JSON mode)     value must appear
           keyword expansion                                 or rules            in the cited text
```

### 1. Text extraction (`specx/extract.py`)
PyMuPDF with `sort=True`, which reads blocks top-to-bottom and left-to-right, so a table row such as
`Brake caliper flow bolt 35 26 —` stays on one line. pypdf is the fallback. An optional OCR step
(pytesseract) handles pages without a text layer.

### 2. Cleaning (`specx/clean.py`)
The manual is a browser print-out of HTML pages, so each page carries a section header, a document-type line,
a page counter and a `file:///…SE240003.HTM` footer. These lines are removed from the text **and kept as
metadata**: section `204-01A`, title `Front Suspension — RWD`, type `SPECIFICATIONS` and source document id.
PDF bullet glyphs that come out as the letter `z` are normalised to `-`.

### 3. Chunking (`specx/chunk.py`)
The chunking follows the structure of the manual instead of a fixed character window:
* **Pages → documents.** Each procedure was one HTML file, and the footer says which one. A five-page
  procedure becomes one unit and is never mixed with the next procedure. Result: 852 pages → 177 documents.
* **Documents → chunks** of about 220 words with 40 words of overlap, split only at line boundaries. The
  embedding model truncates at 256 word pieces, which sets the size. Table rows are never cut in half, and
  when a torque table continues into the next chunk, its column header (`Description Nm lb-ft lb-in`) is
  repeated so the numbers keep their units. Result: 710 chunks.
* **Contextual prefix.** Every chunk is embedded as
  `[206-03 Front Disc Brake | SPECIFICATIONS | Torque Specifications]` + text. A spec-table row usually doesn't
  say *front* or *brake*, so the section header carries that information to both retrievers.

### 4–5. Hybrid retrieval (`specx/retrieve.py`)
* **Dense:** `all-MiniLM-L6-v2` embeddings in a FAISS inner-product index (cosine similarity). It handles
  paraphrases such as "tightening spec" for "torque".
* **Sparse:** BM25. Service queries are full of exact part words ("guide pin", "9.75-inch", "Traction-Lok") that
  keyword search matches more reliably than a small embedding model.
* The two rankings are merged with **Reciprocal Rank Fusion**, `Σ 1/(60 + rank)`, which needs no score
  calibration between them.
* **Query analysis** (`extractor.py`) detects the spec type being asked for: torque, capacity, part number,
  thickness, runout, pressure. Two things follow from it:
  * BM25 gets the manual's own vocabulary for that type. "Part number" never appears in the manual: part
    numbers live in *Material / Item / Specification / Fill Capacity* tables, so those words are added.
  * Chunks from `SPECIFICATIONS` pages get a small prior.
* Tokenisation keeps compounds whole *and* split (`tie-rod` → `tie-rod`, `tie`, `rod`) and strips plurals.

If the embedding model can't be downloaded, the retriever logs a warning and continues with BM25 only.

### 6. Extraction (`specx/extractor.py`, `specx/llm.py`, `specx/rules.py`)
**LLM path.** The top-10 chunks go into one prompt as numbered excerpts with their context headers. The
prompt has a strict JSON schema and a one-shot example, and uses greedy decoding (temperature 0, JSON mode on
Ollama). The model must copy values exactly, give metric + imperial separately, list each variant (4WD / RWD /
SVT Raptor) as its own entry, and cite the excerpt number. The one-shot example uses a **fictional** part:
with a real row from the manual, a 1.5B model copied the example's answer into unrelated questions. Values
like `"1.66L"` or `"32 mm"` are split into value and unit. The JSON parser tolerates code fences and prose,
and when the output is cut off by the token limit it keeps every complete entry.

**Grounding check (hallucination guard).** An LLM answer is kept only if
* its value appears in a retrieved excerpt **on a line whose neighbourhood (±2 lines) contains at least half of
  the component's informative words**. A value that merely occurs somewhere is not enough: "18" for *wheel
  speed sensor bolt* is rejected when the only "18" is in `Brake master cylinder nuts 25 18 —`;
* its unit fits the spec type asked for. A "Fill Capacity" of `9.75 inch` (taken from "9.75-Inch Ring Gear")
  is rejected.

A kept result gets `verified: true`, the source line as `evidence`, its section and its pages.
`keep_unverified=True` keeps the rest with a flag instead of dropping them.

**Hybrid merge.** The rule parser (below) runs on the same chunks. When the LLM and the rules agree on a value
in the same section, the result is marked `llm+rules` and gets a bonus. Rule results the LLM missed stay in as
candidates. Everything is then ranked together by how well the component matches the query. A small model
that picks the wrong row (*Shock rod nut 55* for "lower ball joint nut") no longer wins over the right row.
A stress test with a fake LLM that answers with *random* rows from the excerpts keeps 20/20 recall and 19/20
top-1, so the LLM can only add to the result, not break it.

**Rule-based path.** A deterministic parser for the four patterns that hold almost all specs in this manual:

| Pattern | Example |
|---|---|
| torque tables (incl. rows wrapped onto two lines) | `Brake caliper flow bolt 35 26 —` under `Description Nm lb-ft lb-in` |
| spec rows | `Brake disc minimum thickness 32 mm (1.259 in)` |
| inline procedure steps | `Tighten the tie-rod end jam nut(s) to 103 Nm (76 lb-ft).` A generic "Tighten the nuts" is resolved from the preceding "Install the … nuts" step |
| material tables (multi-line rows) | name → part number `XY-80W90-QL (US); CXY80W90-1L (Canada)` → fill capacity `1.66L (3.5 pt)`, with variant notes such as "Traction-Lok equipped" |

All candidates are ranked by **IDF-weighted overlap** between the query and the component name plus its
section. Matching "caliper" counts far more than matching "bolt", so *disc shield bolts* doesn't come back for
a caliper question. Results whose spec type differs from the one asked for are dropped. The rules serve as
the no-LLM backend, as the automatic fallback when the LLM is unreachable or returns unusable output, and as
the safety net in the hybrid merge.

### 7. Output (`specx/schema.py`)
```json
{
  "component": "Brake caliper flow bolt", "spec_type": "Torque", "value": "35", "unit": "Nm",
  "secondary_value": "26", "secondary_unit": "lb-ft", "notes": null,
  "section": "206-03 Front Disc Brake", "source_title": "General Specifications", "pages": [636, 637],
  "evidence": "Brake caliper flow bolt 35 26 —", "verified": true, "method": "llm"
}
```
The first four fields match the brief exactly. The rest is provenance, so any answer can be checked against
the manual. The same component often has different values in different sections (front caliper guide pin
37 Nm, rear 33 Nm), so the section field matters.

---

## Evaluation

`eval/gold.jsonl` holds 20 hand-checked questions with their answers and sections. They cover table torques,
inline procedure torques, SVT Raptor variants, fluid capacities, part numbers, thickness and runout.

| Run | Retrieval hit | Answer recall | Top-1 accuracy |
|---|---|---|---|
| rules, BM25 only, top-8 | 20/20 (100%) | 20/20 (100%) | 20/20 (100%) |
| v1: `hf` Qwen2.5-1.5B, LLM answers (rules only on broken JSON), dense, top-6 | 19/20 (95%) | 15/20 (75%) | 15/20 (75%) |
| v2: `hf` Qwen2.5-7B, hybrid merge + strict grounding, dense, top-8 | 19/20 (95%) | 18/20 (90%) | 17/20 (85%) |
| **v3 (final): v2 + merge fix + unit normalisation + negation-aware ranking, dense weight 0.25, top-10** | **20/20 (100%)** | **20/20 (100%)** | **20/20 (100%)** |

**What v1 showed, and what changed.** The first LLM run (A100, Qwen2.5-1.5B-Instruct) did worse than the rules
alone. Its failures, each now covered by a regression test:

| Failure | Example | Fix |
|---|---|---|
| copied the one-shot example | "brake caliper bolts" → *Wheel speed sensor bolt 18 Nm* | fictional example part |
| loose grounding let it through | that "18" was the lb-ft column of *Brake master cylinder nuts 25 18* | value must sit next to the component |
| picked a neighbouring row | lower ball joint → *55* (shock rod nut); SVT Raptor shock → *90* | hybrid merge + component ranking |
| answered the wrong spec type | "part number of the brake fluid" → *1,420 ml* | spec-type filter on all results |
| nonsense unit | 9.75" axle capacity → *9.75 inch* | unit must fit the spec type |
| unit inside the value | `"1.66L"`, `"32 mm"` | value/unit splitting |
| JSON cut off at 512 tokens | 3 queries fell back to rules | 1024 tokens, compact JSON, truncated-JSON repair |

**What v2 showed.** With Qwen2.5-7B, recall rose from 75% to 90%. Three misses were left:

| Failure | Cause | Fix |
|---|---|---|
| lower ball joint nut → no answer | merge bug: when LLM and rules agreed, the rule record was dropped, and the LLM copy was then filtered for its unit (`N·m` / empty) | keep the rule record on agreement; normalise LLM units |
| 9.75" axle *with Traction-Lok* → 2.60 L | "Non Traction-Lok equipped" matched as well as "Traction-Lok equipped" | negation-aware ranking (`non` / `without` / `except`) |
| halfshaft nut → retrieval miss (dense on) | dense retrieval ranks many "halfshaft" procedure chunks above the 4WD spec table | weighted RRF (`--dense-weight`), top-k 10 |

**Choosing the dense weight.** `eval/tune_retrieval.py` sweeps the RRF weight of the dense ranking (BM25 = 1):

| dense weight | hit@4 | hit@6 | hit@8 | hit@10 |
|---|---|---|---|---|
| 0.0 (BM25 only) | 19/20 | 20/20 | 20/20 | 20/20 |
| **0.25** | 19/20 | 19/20 | 19/20 | **20/20** |
| 0.5 – 1.0 | 19/20 | 19/20 | 19/20 | 19/20 |

Only one question ("halfshaft nut") separates the settings. BM25 alone scores best here, but the gold questions
use the manual's own wording, which favours keyword search. Real users paraphrase ("how tight do the caliper
bolts go?"), and that is where embeddings help. So the final setting keeps dense retrieval at a low weight
(0.25) and passes 10 chunks to the extractor.

Reproduce the final row (A100, ~1 min after the model download):
`python3 eval/evaluate.py --backend hf --model Qwen/Qwen2.5-7B-Instruct --out outputs/eval_hf.json`.

Caveat: 100% on 20 questions is not 100% on the manual. The set is small, it was written by the same person as
the code, and the retrieval knobs (keyword expansion, the SPECIFICATIONS prior, the dense weight) and the
negation rule were chosen while looking at it. Paraphrased questions are not covered. A larger held-out set is the first item below.

---

## Ideas for improvement

1. **A bigger, held-out evaluation set.** About 200 questions, auto-generated from the parsed torque tables
   and spot-checked, with per-field precision/recall and separate dev and test splits.
2. **Table-first indexing.** Parse every spec table into rows at index time and store them in a small SQL or
   JSON table next to the vector index. "Torque for X" then becomes a lookup with LLM fallback, which is
   faster, cheaper and exact.
3. **Layout-aware parsing.** Use `page.get_text("dict")` coordinates or `pdfplumber` table detection to rebuild
   table columns properly, especially the multi-line *Material* tables.
4. **A cross-encoder re-ranker** (e.g. `bge-reranker-base`) on the top 30 fused results before the LLM, and a
   stronger embedding model (`bge-small-en-v1.5`, `e5-base`) with an instruction prefix for queries.
5. **Query understanding.** Pull vehicle variant (4WD/RWD, SVT Raptor, 8.8" vs 9.75" axle), position (front/rear)
   and spec type into filters on the chunk metadata, instead of relying on similarity alone.
6. **Validation and normalisation.** Unit conversion checks (Nm ↔ lb-ft within ±2%), a controlled vocabulary for
   `spec_type`, and component-name normalisation ("nut(s)" → "nut").
7. **Images and diagrams.** Many procedures refer to callouts in figures ("Item 3"). OCR plus a vision-language
   model could link those to component names.
8. **Serving.** A FastAPI endpoint, query caching, and incremental indexing for many manuals with a
   `vehicle/year/model` filter.

---

## Repository layout

```
specx/
  extract.py     PDF → pages (PyMuPDF / pypdf, optional OCR)
  clean.py       header/footer removal → metadata
  chunk.py       page → document grouping, table-aware chunking, context prefix
  retrieve.py    BM25 + Sentence-Transformers/FAISS, RRF fusion, save/load
  llm.py         Ollama and HF-transformers clients, lenient JSON parsing
  extractor.py   query analysis, LLM prompt, grounding check, ranking
  rules.py       deterministic spec parser (no-LLM backend and fallback)
  schema.py      output dataclass, JSON/CSV writers
  pipeline.py    SpecPipeline.build / load / retrieve / query
  __main__.py    CLI
app.py           Streamlit UI
notebooks/       demo.ipynb walkthrough (make_notebook.py regenerates it)
eval/            gold.jsonl, evaluate.py, tune_retrieval.py (dense-weight / top-k sweep)
tests/           pytest suite
outputs/         sample results (JSON + CSV) and evaluation output
data/            the service manual
```

**Note on the sample outputs:** regenerate `outputs/*` with the LLM backend you use, e.g.
`python3 -m specx batch queries.txt --backend hf --model Qwen/Qwen2.5-7B-Instruct --out outputs/sample_results.json`.
