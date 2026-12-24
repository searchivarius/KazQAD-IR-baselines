"""Neural reranking of raw query and passage pairs using the HF export."""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import nullcontext

MODEL_ID = "searchivarius-tech/msmarco-kazqad-mbert-reranker"


class NeuralReranker:
    def __init__(self, model_id: str, device: str = "cpu", batch_size: int = 16,
                 *, amp: bool = False):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.device = torch.device(device)
        if amp and self.device.type not in ("cuda", "mps"):
            raise ValueError("FP16 AMP requires a CUDA or MPS device")
        self.amp = amp
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, trust_remote_code=True
        ).to(self.device).eval()

    def rerank(
        self, query: str, candidates: dict[str, float], document_text: Callable[[str], str]
    ) -> dict[str, float]:
        import torch

        doc_ids = list(candidates)
        scores = {}
        autocast = (
            torch.autocast(device_type=self.device.type, dtype=torch.float16)
            if self.amp else nullcontext()
        )
        with torch.inference_mode(), autocast:
            for start in range(0, len(doc_ids), self.batch_size):
                ids = doc_ids[start:start + self.batch_size]
                pairs = [(query, document_text(doc_id)) for doc_id in ids]
                features = self.tokenizer(
                    pairs, padding=True, truncation=True, return_tensors="pt"
                ).to(self.device)
                logits = self.model(**features).logits[:, 0].cpu().tolist()
                for doc_id, score in zip(ids, logits):
                    if not math.isfinite(score):
                        raise ValueError(f"Invalid neural score for {doc_id}: {score}")
                    scores[doc_id] = score
        return dict(sorted(scores.items(), key=lambda item: item[1], reverse=True))
