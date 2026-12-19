"""Central configuration. Every value can be overridden from the CLI or the UI."""

from dataclasses import dataclass


@dataclass
class Config:
    # --- extraction ---
    ocr: bool = False               # OCR pages that have no text layer (needs tesseract)

    # --- chunking ---
    chunk_words: int = 220          # all-MiniLM-L6-v2 truncates at 256 word-pieces, so stay below it
    chunk_overlap_words: int = 40

    # --- retrieval ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    use_dense: bool = True          # falls back to BM25-only if the model cannot be loaded
    top_k: int = 10                 # chunks handed to the extractor
    rrf_k: int = 60                 # constant for Reciprocal Rank Fusion
    dense_weight: float = 0.25      # weight of the dense ranking in RRF (BM25 = 1.0)
    spec_boost: float = 0.2         # prior for SPECIFICATIONS pages when a spec type is asked

    # --- extraction ---
    backend: str = "ollama"         # "ollama" | "hf" | "rules"
    ollama_model: str = "llama3.2:3b"
    ollama_url: str = "http://localhost:11434"
    hf_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_results: int = 8
    keep_unverified: bool = False   # drop LLM answers that are not grounded in the source text
    hybrid: bool = True             # merge rule-parser candidates with the LLM's answers
