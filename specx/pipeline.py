"""End-to-end pipeline:  PDF -> clean pages -> chunks -> hybrid index -> retrieve -> extract -> JSON/CSV."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from .chunk import chunk_documents, group_documents
from .clean import clean_pages
from .config import Config
from .extract import extract_pages
from .extractor import Extractor, detect_spec_types, expand_query
from .llm import make_llm
from .retrieve import HybridRetriever
from .schema import SpecResult

log = logging.getLogger(__name__)


class SpecPipeline:
    def __init__(self, retriever: HybridRetriever, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.retriever = retriever
        self.retriever.dense_weight = self.cfg.dense_weight
        self._extractor: Extractor | None = None

    # ------------------------------------------------------------------ build / load
    @classmethod
    def build(cls, manual_path: str | Path, cfg: Config | None = None, index_dir: str | Path | None = None):
        cfg = cfg or Config()
        t0 = time.time()
        pages = extract_pages(manual_path, ocr=cfg.ocr)
        docs = group_documents(clean_pages(pages))
        chunks = chunk_documents(docs, cfg.chunk_words, cfg.chunk_overlap_words)
        log.info("%d pages -> %d documents -> %d chunks", len(pages), len(docs), len(chunks))

        retriever = HybridRetriever(chunks, cfg.embedding_model if cfg.use_dense else None, cfg.rrf_k)
        dense = retriever.build_dense() if cfg.use_dense else False
        log.info("index ready in %.1fs (dense=%s, bm25=True)", time.time() - t0, dense)
        if index_dir:
            retriever.save(index_dir)
        return cls(retriever, cfg)

    @classmethod
    def load(cls, index_dir: str | Path, cfg: Config | None = None):
        return cls(HybridRetriever.load(index_dir), cfg)

    # ------------------------------------------------------------------ query
    @property
    def extractor(self) -> Extractor:
        if self._extractor is None:
            llm = make_llm(self.cfg.backend, self.cfg)
            self._extractor = Extractor(llm, self.cfg.max_results, self.cfg.keep_unverified,
                                        idf=self.retriever.idf, hybrid=self.cfg.hybrid)
        return self._extractor

    def retrieve(self, query: str):
        boost = self.cfg.spec_boost if detect_spec_types(query) else 0.0
        return self.retriever.search(query, k=self.cfg.top_k, expansion=expand_query(query), spec_boost=boost)

    def query(self, query: str) -> list[SpecResult]:
        hits = self.retrieve(query)
        return self.extractor.extract(query, hits)
