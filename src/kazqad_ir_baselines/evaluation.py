"""Shared TREC run handling and evaluation for both retrieval backends."""

from __future__ import annotations

import bz2
import math
from collections import defaultdict
from pathlib import Path

METHODS = ("bm25_title_text_white_space", "bm25_mix", "bm25_mix_model1")
METRICS = {
    "ndcg_cut_10": "NDCG@10",
    "ndcg_cut_20": "NDCG@20",
    "ndcg_cut_100": "NDCG@100",
    "P_20": "P@20",
    "map": "MAP",
    "recip_rank": "MRR",
}

# A run is a mapping of query IDs to score dictionaries in candidate order.
Run = dict[str, dict[str, float]]
Qrels = dict[str, dict[str, int]]


def qrels_from_rows(rows) -> Qrels:
    qrels = defaultdict(dict)
    for row in rows:
        query_id, doc_id = row["query_id"], row["doc_id"]
        grade = float(row["relevance"])
        if not grade.is_integer():
            raise ValueError(f"Nonintegral relevance for {query_id}/{doc_id}: {grade}")
        if doc_id in qrels[query_id]:
            raise ValueError(f"Duplicate judgment for {query_id}/{doc_id}")
        qrels[query_id][doc_id] = int(grade)
    return dict(qrels)


def run_from_rows(rows, depth: int | None = None) -> Run:
    """Read published run rows in their original rank order."""
    ranked = defaultdict(dict)
    for row in rows:
        query_id, doc_id = row["query_id"], row["doc_id"]
        rank, score = int(row["rank"]), float(row["score"])
        if rank < 1 or not math.isfinite(score):
            raise ValueError(f"Invalid rank or score for {query_id}/{doc_id}")
        if doc_id in ranked[query_id]:
            raise ValueError(f"Duplicate candidate for {query_id}/{doc_id}")
        ranked[query_id][doc_id] = (rank, score)
    return {
        query_id: {
            doc_id: score
            for doc_id, (_, score) in sorted(docs.items(), key=lambda item: item[1][0])[:depth]
        }
        for query_id, docs in ranked.items()
    }


def read_qrels(path: str | Path) -> Qrels:
    with open(path, encoding="utf-8") as source:
        return qrels_from_rows(
            dict(zip(("query_id", "iteration", "doc_id", "relevance"), line.split()))
            for line in source
        )


def read_run(path: str | Path, depth: int | None = None) -> Run:
    opener = bz2.open if str(path).endswith(".bz2") else open
    with opener(path, "rt", encoding="utf-8") as source:
        rows = (
            dict(zip(("query_id", "iteration", "doc_id", "rank", "score", "tag"), line.split()))
            for line in source
        )
        return run_from_rows(rows, depth=depth)


def evaluate(qrels: Qrels, run: Run) -> tuple[dict, dict]:
    """Return aggregate and per-query metrics, including historical micro recall."""
    import pytrec_eval

    if not qrels:
        raise ValueError("No judgments supplied")
    unknown = set(run).difference(qrels)
    if unknown:
        raise ValueError(f"Run contains unknown query IDs: {sorted(unknown)[:5]}")
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, set(METRICS) | {"num_rel", "num_rel_ret"})
    per_query = evaluator.evaluate({qid: run.get(qid, {}) for qid in qrels})
    # trec_eval may omit queries with no retrieved documents.
    for query_id, judgments in qrels.items():
        if query_id not in per_query:
            per_query[query_id] = {metric: 0.0 for metric in METRICS}
            per_query[query_id]["num_rel_ret"] = 0.0
        # Some bindings return num_rel=0 for empty result lists.
        per_query[query_id]["num_rel"] = sum(grade > 0 for grade in judgments.values())
    total_rel = sum(row["num_rel"] for row in per_query.values())
    aggregate = {
        label: sum(row[metric] for row in per_query.values()) / len(qrels)
        for metric, label in METRICS.items()
    }
    aggregate["Recall"] = sum(row["num_rel_ret"] for row in per_query.values()) / total_rel if total_rel else 0.0
    aggregate["queries"] = len(qrels)
    return aggregate, per_query


def write_run(run: Run, path: str | Path, tag: str) -> None:
    """Export ordered scores in TREC run format."""
    with open(path, "w", encoding="utf-8") as output:
        for query_id, docs in run.items():
            for rank, (doc_id, score) in enumerate(docs.items(), 1):
                output.write(f"{query_id} Q0 {doc_id} {rank} {score:.17g} {tag}\n")
