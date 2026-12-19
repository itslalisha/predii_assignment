"""Streamlit UI (bonus).   streamlit run app.py"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from specx.config import Config
from specx.pipeline import SpecPipeline

st.set_page_config(page_title="Vehicle Spec Extractor", layout="wide")
st.title("Vehicle Specification Extractor")
st.caption("Hybrid retrieval (BM25 + embeddings) over a service manual, then a local LLM or rules turn the text into JSON.")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Index")
    index_dir = st.text_input("Index folder", "index")
    upload = st.file_uploader("…or build from a manual (.pdf / .txt)", type=["pdf", "txt"])
    use_dense = st.checkbox("Dense embeddings", value=True, help="Off = BM25 only, no model download")

    st.header("Extraction")
    backend = st.selectbox("Backend", ["ollama", "hf", "rules"],
                           help="ollama/hf = local LLM, no API key. rules = regex parser, no LLM.")
    model = st.text_input("Model", {"ollama": Config.ollama_model, "hf": Config.hf_model}.get(backend, ""),
                          disabled=backend == "rules")
    top_k = st.slider("Chunks to retrieve (top-k)", 2, 12, Config.top_k)
    max_results = st.slider("Max results", 1, 20, Config.max_results)


@st.cache_resource(show_spinner="Building index…")
def build_index(data: bytes, name: str, dense: bool, out_dir: str) -> str:
    tmp = Path(tempfile.mkdtemp()) / name
    tmp.write_bytes(data)
    SpecPipeline.build(tmp, Config(use_dense=dense), index_dir=out_dir)
    return out_dir


@st.cache_resource(show_spinner="Loading index…")
def load_pipeline(index: str, backend: str, model: str, top_k: int, max_results: int) -> SpecPipeline:
    cfg = Config(backend=backend, top_k=top_k, max_results=max_results)
    if backend == "ollama":
        cfg.ollama_model = model
    elif backend == "hf":
        cfg.hf_model = model
    return SpecPipeline.load(index, cfg)


if upload is not None:
    index_dir = build_index(upload.getvalue(), upload.name, use_dense, "index_ui")

if not Path(index_dir, "chunks.jsonl").exists():
    st.info("No index yet. Upload the manual in the sidebar, or run `python3 -m specx build --manual <file>`.")
    st.stop()

pipe = load_pipeline(index_dir, backend, model, top_k, max_results)
st.sidebar.success(f"{len(pipe.retriever.chunks)} chunks · dense={'on' if pipe.retriever.has_dense else 'off'}")

# ------------------------------------------------------------------ query
examples = ["Torque for brake caliper bolts", "Front drive axle lubricant fill capacity",
            "Tie-rod end jam nut torque", "Part number of the brake fluid", "Front brake disc minimum thickness"]
col1, col2 = st.columns([3, 1])
example = col2.selectbox("Examples", examples)
query = col1.text_input("Ask for a specification", example)

if query:
    with st.spinner("Retrieving and extracting…"):
        hits = pipe.retrieve(query)
        results = pipe.extractor.extract(query, hits)

    if not results:
        st.warning("No specification found in the retrieved text.")
    else:
        rows = [r.standard() for r in results]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        c1.download_button("Download JSON", json.dumps([r.full() for r in results], indent=2, ensure_ascii=False),
                           "specs.json", "application/json")
        c2.download_button("Download CSV", pd.DataFrame(rows).to_csv(index=False), "specs.csv", "text/csv")
        with st.expander("Core JSON (assignment format)"):
            st.json([r.core() for r in results])
        methods = {r.method for r in results}
        if backend != "rules" and methods == {"rules"}:
            st.caption("The LLM was unreachable, so these come from the rule-based fallback.")

    with st.expander(f"Retrieved chunks ({len(hits)})"):
        for chunk, score in hits:
            st.markdown(f"**{chunk.context}** · pages {chunk.pages[0]}–{chunk.pages[-1]} · score {score:.4f}")
            st.code(chunk.text, language=None)
