"""Batch evaluation for published HF runs and freshly retrieved FlexNeuART runs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from tqdm.auto import tqdm

from .evaluation import METHODS, evaluate, read_qrels, write_run
from .hf import DATASET_ID, HFCollection
from .neural import NeuralReranker
from .retrieval import FlexRetriever, read_queries


class EvaluationWorker:
    """Initialize retrieval resources and the optional neural ranker once per worker."""

    def __init__(
        self, backend, collection, method, depth, model_id=None, device="cpu", batch_size=16,
        amp=False
    ):
        self.method = method
        self.depth = depth
        self.backend = (
            FlexRetriever(collection, methods=(method,))
            if backend == "flexneuart" else HFCollection(collection)
        )
        self.reranker = NeuralReranker(model_id, device, batch_size, amp=amp) if model_id else None

    def __call__(self, task):
        query_id, query, cached = task
        scores = self.backend.retrieve(query, self.method, self.depth) if cached is None else cached
        if self.reranker is not None:
            scores = self.reranker.rerank(query["text_raw"], scores, self.backend.document_text)
        return query_id, scores


def rank_queries(
    tasks, *, backend, collection, method, depth=100, model_id=None,
    devices=("cpu",), workers=1, batch_size=16, amp=False,
):
    """Rank plain Python query records, optionally using a pool of device workers.

    Each task is (query_id, query fields, cached scores or None).
    """
    if workers < 1 or depth < 1 or batch_size < 1 or not devices:
        raise ValueError("Specify positive workers, depth and batch_size and at least one device")
    if model_id and workers < len(devices):
        raise ValueError("Use at least one worker per selected device")
    args = (backend, collection, method, depth, model_id)
    if workers == 1:
        worker = EvaluationWorker(*args, device=devices[0], batch_size=batch_size, amp=amp)
        return dict(worker(task) for task in tqdm(tasks, desc=method))

    import multiprocess
    from mtasklite import ExceptionBehaviour, delayed_init
    from mtasklite.processes import pqdm

    # JNI and accelerator runtimes must be initialized in the child process.
    multiprocess.set_start_method("spawn", force=True)
    delayed_worker = delayed_init(EvaluationWorker)
    pool_workers = [
        delayed_worker(*args, device=devices[i % len(devices)], batch_size=batch_size, amp=amp)
        for i in range(workers)
    ]
    with pqdm(tasks, pool_workers, exception_behaviour=ExceptionBehaviour.IMMEDIATE, desc=method) as results:
        return dict(results)


def evaluate_split(
    *, backend="hf", collection=None, split="test", methods=METHODS, depth=100,
    neural=False, candidate_method="bm25_mix_model1", model_id=None,
    rerank_depth=100, devices=("cpu",), workers=1, batch_size=16, amp=False,
    max_queries=None, output_dir=None,
):
    """Return aggregate metrics for one split.

    candidate_method selects the classical run used for neural reranking.
    model_id identifies the neural reranker and is required when neural=True.
    amp enables FP16 mixed-precision inference on CUDA or MPS.
    """
    if backend not in ("hf", "flexneuart"):
        raise ValueError(f"Unknown backend: {backend}")
    if neural and not model_id:
        raise ValueError("Specify model_id when neural=True")
    if neural and amp and any(str(device).split(":")[0] not in ("cuda", "mps") for device in devices):
        raise ValueError("FP16 AMP requires CUDA or MPS devices")
    if depth < 1 or rerank_depth < 1 or (max_queries is not None and max_queries < 1):
        raise ValueError("Candidate depths and query limit must be positive")
    methods = tuple(methods)
    if any(method not in METHODS for method in (*methods, candidate_method)):
        raise ValueError("Unknown classical retrieval method")

    if backend == "hf":
        collection = collection or DATASET_ID
        data = HFCollection(collection)
        queries, qrels = data.queries(split), data.qrels(split)
    else:
        collection = Path(collection or default_collection()).expanduser().resolve()
        queries = read_queries(collection, split)
        qrels = read_qrels(collection / "input_data" / split / "qrels.txt")
        if workers == 1:
            selected_methods = set(methods)
            if neural:
                selected_methods.add(candidate_method)
            data = FlexRetriever(collection, methods=selected_methods)
    missing = set(qrels).difference(queries)
    if missing:
        raise ValueError(f"Judgments have no query text: {sorted(missing)[:5]}")
    query_ids = list(qrels)[:max_queries]
    qrels = {qid: qrels[qid] for qid in query_ids}

    if workers < 1 or not devices or batch_size < 1:
        raise ValueError("Specify positive workers and batch_size and at least one device")
    if neural and workers < len(devices):
        raise ValueError("Use at least one worker per selected device")
    rows = []
    neural_candidates = None
    for method in methods:
        if backend == "hf":
            cached = data.run(method, split, depth)
            run = {qid: cached.get(qid, {}) for qid in query_ids}
        elif workers == 1:
            run = {
                qid: data.retrieve(queries[qid], method, depth)
                for qid in tqdm(query_ids, desc=method)
            }
        else:
            tasks = [(qid, queries[qid], None) for qid in query_ids]
            run = rank_queries(
                tasks, backend=backend, collection=collection, method=method, depth=depth,
                devices=devices, workers=workers, batch_size=batch_size,
            )
        # HF publishes separate runs at each depth. Use the matching cached
        # candidate run, even when classical metrics use a larger depth.
        if neural and method == candidate_method and depth == rerank_depth:
            neural_candidates = run
        rows.append(_report(qrels, run, split, method, depth, output_dir))

    if neural:
        if neural_candidates is None and backend == "hf":
            neural_candidates = data.run(candidate_method, split, rerank_depth)
        if workers == 1:
            reranker = NeuralReranker(model_id, devices[0], batch_size, amp=amp)
            run = {}
            for qid in tqdm(query_ids, desc=f"{candidate_method}_neural"):
                candidates = (
                    data.retrieve(queries[qid], candidate_method, rerank_depth)
                    if neural_candidates is None else neural_candidates.get(qid, {})
                )
                run[qid] = reranker.rerank(queries[qid]["text_raw"], candidates, data.document_text)
        else:
            if backend == "hf":
                # Prepare the Arrow cache before the workers open it.
                _ = data.passages
            tasks = [
                (qid, queries[qid], None if neural_candidates is None else neural_candidates.get(qid, {}))
                for qid in query_ids
            ]
            run = rank_queries(
                tasks, backend=backend, collection=collection, method=candidate_method, depth=rerank_depth,
                model_id=model_id, devices=devices, workers=workers, batch_size=batch_size, amp=amp,
            )
        rows.append(_report(
            qrels, run, split, f"{candidate_method}_neural", rerank_depth, output_dir,
            model_id=model_id, amp=amp,
        ))
    return rows


def _report(qrels, run, split, method, depth, output_dir, *, model_id=None, amp=False):
    aggregate, per_query = evaluate(qrels, run)
    row = {"split": split, "method": method, "depth": depth, **aggregate}
    if model_id is not None:
        row.update(model_id=str(model_id), amp=amp)
    if output_dir is not None:
        directory = Path(output_dir) / split
        directory.mkdir(parents=True, exist_ok=True)
        stem = directory / f"{method}_{depth}"
        write_run(run, stem.with_suffix(".trec"), method)
        stem.with_suffix(".metrics.json").write_text(
            json.dumps({"aggregate": row, "per_query": per_query}, indent=2) + "\n",
            encoding="utf-8",
        )
    return row


def default_collection():
    return Path(os.environ.get("COLLECT_ROOT", "~/data/flexneuart_collections")).expanduser() / "kazqad"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("hf", "flexneuart"), default="hf")
    parser.add_argument("--collection", help="HF dataset ID or FlexNeuART collection directory")
    parser.add_argument("--split", choices=("train", "dev", "test"), nargs="+", default=["dev", "test"])
    parser.add_argument("--methods", choices=METHODS, nargs="*", default=list(METHODS))
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--neural", action="store_true", help="also evaluate neural reranking")
    parser.add_argument("--candidate-method", "--neural-method",
                        choices=METHODS, default="bm25_mix_model1",
                        help="classical candidate run for neural reranking")
    parser.add_argument("--model", help="HF model ID or local model directory (required with --neural)")
    parser.add_argument("--amp", action="store_true", help="use FP16 AMP for neural reranking on CUDA or MPS")
    parser.add_argument("--rerank-depth", type=int, default=100)
    parser.add_argument("--devices", nargs="+", default=["cpu"], help="e.g. cpu, mps, cuda:0 cuda:1")
    parser.add_argument("--workers", type=int, help="default: one worker per selected device")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-queries", type=int, help="limit each split for a quick smoke test")
    parser.add_argument("--output-dir", type=Path, help="optionally export TREC runs and per-query metrics")
    args = parser.parse_args()
    if args.neural and not args.model:
        parser.error("--neural requires --model")
    if args.workers is None:
        args.workers = len(args.devices)
    rows = []
    for split in args.split:
        rows.extend(evaluate_split(
            backend=args.backend, collection=args.collection, split=split,
            methods=args.methods, depth=args.depth, neural=args.neural,
            candidate_method=args.candidate_method, model_id=args.model, rerank_depth=args.rerank_depth,
            devices=args.devices, workers=args.workers, batch_size=args.batch_size, amp=args.amp,
            max_queries=args.max_queries, output_dir=args.output_dir,
        ))
    import pandas as pd
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
