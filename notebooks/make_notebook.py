"""Generates demo.ipynb (kept as a script so the notebook stays reviewable in git)."""

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# Vehicle Specification Extraction: pipeline walkthrough

Extract specs (torque values, fluid capacities, part numbers) from the 2014 F-150 service manual with
**hybrid retrieval + a local LLM**. Everything here is free and runs without an API key.

| Step | What | Tool |
|---|---|---|
| 1 | PDF text extraction, header/footer cleaning | PyMuPDF |
| 2 | Structure-aware chunking + embeddings | Sentence-Transformers, FAISS, BM25 |
| 3 | Hybrid retrieval (RRF) + LLM extraction with grounding check | Ollama (Llama-3.2) / HF transformers / rules |
| 4 | JSON / CSV output | |

**Setup**
```bash
pip install -r requirements.txt
# local LLM (free): https://ollama.com/download
ollama pull llama3.2:3b
```
No Ollama? Use `BACKEND = "hf"`: it runs a Qwen2.5 instruct model with Hugging Face transformers (GPU recommended)."""),
    code("""import sys, json, collections
sys.path.insert(0, "..")

MANUAL = "../data/service_manual.txt"   # or the original .pdf
BACKEND = "hf"                           # "hf" (transformers) | "ollama" | "rules" (no LLM)
MODEL = "Qwen/Qwen2.5-7B-Instruct"       # use "Qwen/Qwen2.5-1.5B-Instruct" on a small GPU / Colab
"""),
    md("## Step 1: text extraction\nThe manual is a print-out of HTML pages, so every page carries a section header, a page counter and a `file:///` footer."),
    code("""from specx.extract import extract_pages
pages = extract_pages(MANUAL)
print(len(pages), "pages\\n")
print(pages[22].text[:900])"""),
    md("Cleaning turns that noise into **metadata** (section id/title, document type, source document id) and normalises the `z` bullet glyphs."),
    code("""from specx.clean import clean_pages
clean = clean_pages(pages)
p = clean[22]
print(p.section_id, "|", p.section_title, "|", p.doc_type, "|", p.doc_id)
print("\\n".join(p.lines[:15]))"""),
    md("""## Step 2a: chunking
* pages are grouped into **documents** by the footer's source file id, so a 5-page procedure is one unit;
* documents are split on line boundaries (~220 words, 40 overlap): table rows are never cut, and a torque table that continues in the next chunk gets its column header repeated;
* each chunk gets a context prefix `[section | doc type | title]` that is embedded with the text."""),
    code("""from specx.chunk import group_documents, chunk_documents
docs = group_documents(clean)
chunks = chunk_documents(docs, 220, 40)
print(len(docs), "documents ->", len(chunks), "chunks")
print(collections.Counter(d.doc_type for d in docs).most_common())
c = next(c for c in chunks if "Brake caliper flow bolt" in c.text)
print("\\n" + c.embed_text[:800])"""),
    md("""## Step 2b: embeddings + vector store
Dense: `all-MiniLM-L6-v2` → FAISS (cosine). Sparse: BM25. Merged with Reciprocal Rank Fusion.
If the embedding model can't be downloaded, the retriever falls back to BM25 only."""),
    code("""from specx.retrieve import HybridRetriever
retriever = HybridRetriever(chunks, "sentence-transformers/all-MiniLM-L6-v2")
print("dense index built:", retriever.build_dense())"""),
    md("## Step 3a: retrieval\nThe query is analysed for the spec type it asks about; that adds a few manual-specific keywords for BM25 and a small prior for SPECIFICATIONS pages."),
    code("""from specx.config import Config
from specx.pipeline import SpecPipeline
pipe = SpecPipeline(retriever, Config(backend=BACKEND, hf_model=MODEL, ollama_model="llama3.2:3b"))

query = "Torque for brake caliper bolts"
for chunk, score in pipe.retrieve(query):
    print(f"{score:.4f}  {chunk.context}")"""),
    md("""## Step 3b: structured extraction
* **LLM** (`hf` / `ollama`): the top-k chunks go into one prompt with a JSON schema and a one-shot example
  (fictional part), greedy decoding.
* **Grounding:** a value is kept only if it appears next to its component in the retrieved text, and its unit
  fits the spec type asked for.
* **rules**: regex parser for torque tables, `Tighten … to X Nm` sentences, spec rows and material tables.
* **Hybrid merge:** LLM and rule candidates are ranked together; answers both agree on get a bonus
  (`method: "llm+rules"`)."""),
    code("""results = pipe.query(query)
print(json.dumps([r.core() for r in results], indent=2))"""),
    md("Each result also carries provenance: imperial value, section, pages, and the exact source line."),
    code("""print(json.dumps(results[0].full(), indent=2, ensure_ascii=False))"""),
    md("## More queries: fluid capacity, part number, inline torque"),
    code("""for q in ["9.75-inch rear axle lubricant capacity", "Part number of the brake fluid", "Tie-rod end jam nut torque"]:
    print("##", q)
    for r in pipe.query(q)[:3]:
        print(f"   {r.component} | {r.spec_type} | {r.value} {r.unit} | {r.notes or ''} | {r.section}")"""),
    md("## Step 4: JSON / CSV output"),
    code("""from specx.schema import write_json, write_csv
write_json(results, "../outputs/notebook_results.json", view="core")
write_csv([r.standard() for r in results], "../outputs/notebook_results.csv")
print(open("../outputs/notebook_results.csv").read()[:500])"""),
    md("## Evaluation on a hand-checked gold set (20 queries)"),
    code("""import re
gold = [json.loads(l) for l in open("../eval/gold.jsonl")]
has = lambda v, t: re.search(rf"(?<![\\d.]){re.escape(v)}(?![\\d])", t) is not None
hit = rec = top1 = 0
for g in gold:
    hits = pipe.retrieve(g["query"])
    res = pipe.extractor.extract(g["query"], hits)
    hit += any(has(g["value"], c.text) and c.section_id.startswith(g["section"]) for c, _ in hits)
    rec += any(has(g["value"], r.value) and (r.section or "").startswith(g["section"]) for r in res)
    top1 += bool(res) and has(g["value"], res[0].value)
n = len(gold)
print(f"retrieval hit@{pipe.cfg.top_k}: {hit}/{n}   answer recall: {rec}/{n}   top-1: {top1}/{n}")"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "demo.ipynb")
print("wrote demo.ipynb")
