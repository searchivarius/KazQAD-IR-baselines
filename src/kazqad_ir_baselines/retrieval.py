"""Retrieve and rank passages using the downloaded FlexNeuART collection."""

from __future__ import annotations

import json
from pathlib import Path

from . import process_query
from .evaluation import METHODS, read_qrels
from .neural import NeuralReranker

INITIAL_CANDIDATES = 10_000


class FlexRetriever:
    def __init__(self, collection_dir: str | Path, methods=METHODS):
        import jnius_config
        from flexneuart import configure_classpath

        if not jnius_config.vm_running:
            configure_classpath()

        from flexneuart.retrieval import create_featextr_resource_manager
        from flexneuart.retrieval.cand_provider import (
            PROVIDER_TYPE_LUCENE, create_cand_provider, run_query,
        )
        from flexneuart.retrieval.fwd_index import ForwardIndex
        from flexneuart.ranker.classic import ClassicRanker

        self.collection_dir = Path(collection_dir).expanduser().resolve()
        self.resource_manager = create_featextr_resource_manager(
            str(self.collection_dir), fwd_index_dir="forward_index",
            model1_root_dir="derived_data/giza",
        )
        self.provider = create_cand_provider(
            self.resource_manager, PROVIDER_TYPE_LUCENE, "lucene_index_title_text_white_space",
            add_config_file="exper_desc/bm25_title_text_white_space_conf.json",
        )
        self.run_query = run_query
        self.forward = ForwardIndex(self.resource_manager, "title_text_raw")
        self.rankers = {}
        for method in methods:
            if method not in METHODS:
                raise ValueError(f"Unknown method: {method}")
            if method != METHODS[0]:
                self.rankers[method] = ClassicRanker(
                    self.resource_manager,
                    feat_extr_file_name=f"exper_desc/extractors/{method}.json",
                    model_file_name=f"exper_desc/models/{method}.model",
                )

    def queries(self, split: str) -> dict:
        return read_queries(self.collection_dir, split)

    def qrels(self, split: str) -> dict:
        return read_qrels(self.collection_dir / "input_data" / split / "qrels.txt")

    def document_text(self, doc_id: str) -> str:
        text = self.forward.get_doc_text_raw(doc_id)
        if text is None:
            raise KeyError(doc_id)
        return text

    def retrieve(self, query: dict, method: str, depth: int = 100) -> dict[str, float]:
        """Retrieve using a preprocessed FlexNeuART query dictionary."""
        if depth < 1:
            raise ValueError("depth must be positive")
        # The JSONL also contains answer_list, which is training metadata.
        # JNI accepts text fields and binary vectors, but not lists of strings.
        query = {key: value for key, value in query.items() if isinstance(value, str)}
        if method == METHODS[0]:
            _, candidates = self.run_query(self.provider, depth, query)
            return {entry.doc_id: float(entry.score) for entry in candidates}
        ranker = self.rankers[method]
        _, candidates = self.run_query(self.provider, max(INITIAL_CANDIDATES, depth), query)
        if not candidates:
            return {}
        scores = ranker.score_candidates(candidates, query)
        return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True)[:depth])

    def search(
        self, text: str, *, method: str = "bm25_mix_model1", top_k: int = 10,
        reranker: NeuralReranker | None = None, rerank_depth: int = 100,
        query_id: str = "interactive", tokenizer: str | None = None,
    ) -> list[dict]:
        if top_k < 1 or rerank_depth < 1:
            raise ValueError("top_k and rerank_depth must be positive")
        kwargs = {"tokenizer": tokenizer} if tokenizer is not None else {}
        query = process_query(query_id, text, **kwargs)
        depth = max(top_k, rerank_depth) if reranker is not None else top_k
        scores = self.retrieve(query, method, depth)
        if reranker is not None:
            scores = reranker.rerank(text, scores, self.document_text)
        return [
            {"doc_id": doc_id, "score": score, "text": self.document_text(doc_id)}
            for doc_id, score in list(scores.items())[:top_k]
        ]


def read_queries(collection_dir: str | Path, split: str) -> dict:
    path = Path(collection_dir) / "input_data" / split / "QuestionFields.jsonl"
    with path.open(encoding="utf-8") as source:
        queries = (json.loads(line) for line in source)
        return {row["DOCNO"]: row for row in queries}
