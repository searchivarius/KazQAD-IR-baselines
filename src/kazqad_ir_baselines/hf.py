"""Access the released KazQAD datasets without FlexNeuART."""

from __future__ import annotations

from functools import cached_property

from .evaluation import METHODS, qrels_from_rows, run_from_rows

DATASET_ID = "searchivarius-tech/kazqad-ir-baselines-data"


class HFCollection:
    def __init__(self, dataset_id: str = DATASET_ID):
        self.dataset_id = dataset_id

    def load(self, configuration: str, split: str):
        from datasets import load_dataset

        return load_dataset(self.dataset_id, configuration, split=split, keep_in_memory=False)

    def queries(self, split: str) -> dict:
        return {row["query_id"]: row for row in self.load("questions", split)}

    def qrels(self, split: str) -> dict:
        return qrels_from_rows(self.load("judgments", split))

    def run(self, method: str, split: str, depth: int = 100) -> dict:
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")
        available = (100, 1000, 2000) if method == "bm25_mix" else (100, 1000)
        if not 1 <= depth <= available[-1]:
            raise ValueError(f"Available cached depths for {method}: {available}")
        cached_depth = next(value for value in available if value >= depth)
        return run_from_rows(self.load(f"{method}_{cached_depth}", split), depth)

    @cached_property
    def passages(self):
        return self.load("passages", "pass").select_columns(["doc_id", "title_text_raw"])

    @cached_property
    def passage_rows(self) -> dict[str, int]:
        ids = self.passages.select_columns(["doc_id"])["doc_id"]
        rows = {doc_id: i for i, doc_id in enumerate(ids)}
        if len(rows) != len(self.passages):
            raise ValueError("Duplicate document IDs in HF passages")
        return rows

    def document_text(self, doc_id: str) -> str:
        return self.passages[self.passage_rows[doc_id]]["title_text_raw"]
