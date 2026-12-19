"""Step 2b + 3a - embeddings, vector store and hybrid retrieval.

Two retrievers run side by side and are merged with Reciprocal Rank Fusion:

* **Dense**: Sentence-Transformers embeddings in a FAISS inner-product index
  (cosine similarity on normalised vectors). Handles paraphrases such as
  "tightening spec" vs "torque".
* **Sparse**: BM25 over the same chunks. Service-manual queries are full of
  exact part words ("caliper", "guide pin", "9.75-inch") that keyword search
  matches better than a small embedding model.

RRF needs no score calibration between the two:
    score(chunk) = sum over retrievers of 1 / (rrf_k + rank)

If the embedding model cannot be downloaded (offline machine, blocked
network), the retriever logs a warning and runs BM25-only.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunk import Chunk

log = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
STOPWORDS = {
    "the", "a", "an", "of", "for", "to", "and", "or", "in", "on", "is", "what", "which",
    "with", "at", "by", "be", "are", "as", "it", "this", "that", "from", "how", "much",
}


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens with a light plural stemmer. Compounds are kept whole
    *and* split, so "tie-rod" matches "tie rod" and "9.75-inch" matches "9.75"."""
    out = []
    for t in TOKEN_RE.findall(text.lower()):
        if t in STOPWORDS:
            continue
        out.append(_stem(t))
        if "-" in t:
            out.extend(_stem(p) for p in t.split("-") if p and p not in STOPWORDS)
    return out


def _stem(tok: str) -> str:
    # tiny plural stemmer: bolts -> bolt, nuts -> nut, assemblies -> assembly
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedding_model: str | None, rrf_k: int = 60,
                 dense_weight: float = 1.0):
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight  # weight of the dense ranking in RRF (BM25 has weight 1)
        self.embedding_model_name = embedding_model
        self._bm25 = BM25Okapi([tokenize(c.embed_text) for c in chunks])
        self._model = None
        self._index = None

    # ---------- dense side ----------
    def build_dense(self) -> bool:
        if not self.embedding_model_name:
            return False
        model = self._load_model()
        if model is None:
            return False
        import faiss

        emb = model.encode(
            [c.embed_text for c in self.chunks],
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype("float32")
        self._index = faiss.IndexFlatIP(emb.shape[1])
        self._index.add(emb)
        return True

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.embedding_model_name)
        except Exception as e:  # no network, missing package, ...
            log.warning("Dense retrieval disabled (%s). Using BM25 only.", e.__class__.__name__)
            self._model = None
        return self._model

    @property
    def idf(self) -> dict[str, float]:
        return self._bm25.idf

    @property
    def has_dense(self) -> bool:
        return self._index is not None

    # ---------- search ----------
    def search(self, query: str, k: int = 5, candidates: int = 30, expansion: str = "",
               spec_boost: float = 0.0) -> list[tuple[Chunk, float]]:
        """expansion: extra keywords for BM25 only (e.g. table headers for the asked spec type).
        spec_boost: RRF bonus for chunks from SPECIFICATIONS pages, where most values live."""
        rankings: list[tuple[float, list[int]]] = []

        bm25_scores = self._bm25.get_scores(tokenize(f"{query} {expansion}"))
        rankings.append((1.0, list(np.argsort(-bm25_scores)[:candidates])))

        if self.has_dense and self.dense_weight > 0:
            q = self._model.encode([query], normalize_embeddings=True).astype("float32")
            _, idx = self._index.search(q, candidates)
            rankings.append((self.dense_weight, [int(i) for i in idx[0] if i >= 0]))

        fused: dict[int, float] = {}
        for weight, ranking in rankings:
            for rank, i in enumerate(ranking):
                fused[int(i)] = fused.get(int(i), 0.0) + weight / (self.rrf_k + rank + 1)
        if spec_boost:
            for i in fused:
                if self.chunks[i].doc_type == "SPECIFICATIONS":
                    fused[i] += spec_boost / (self.rrf_k + 1)
        best = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [(self.chunks[i], s) for i, s in best]

    # ---------- persistence ----------
    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        meta = {"embedding_model": self.embedding_model_name if self.has_dense else None, "rrf_k": self.rrf_k}
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        if self.has_dense:
            import faiss

            faiss.write_index(self._index, str(out / "faiss.index"))

    @classmethod
    def load(cls, in_dir: str | Path) -> "HybridRetriever":
        d = Path(in_dir)
        meta = json.loads((d / "meta.json").read_text())
        with open(d / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        r = cls(chunks, meta.get("embedding_model"), meta.get("rrf_k", 60))
        if meta.get("embedding_model") and (d / "faiss.index").exists():
            import faiss

            if r._load_model() is not None:
                r._index = faiss.read_index(str(d / "faiss.index"))
        return r
