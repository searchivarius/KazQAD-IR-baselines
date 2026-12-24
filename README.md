# KazQAD IR baselines

Retrieval and ranking baselines for the [KazQAD](https://github.com/IS2AI/KazQAD)
Kazakh question-answering collection, including BM25, BM25 mix, Model 1 and
mBERT and XLM-R neural rerankers trained on KazQAD.

The processed dataset and cached runs are available on
[Hugging Face](https://huggingface.co/datasets/searchivarius-tech/kazqad-ir-baselines-data).

## Neural rerankers

The following cross-encoder rerankers score raw query and passage text. **All
results are for reranking the strongest non-neural run, BM25 mix + Model 1**
(`bm25_mix_model1`).

| Reranker | Training | MRR | NDCG@10 |
| --- | --- | ---: | ---: |
| [msmarco-kazqad-mbert-reranker](https://huggingface.co/searchivarius-tech/msmarco-kazqad-mbert-reranker) | mBERT, MS MARCO then KazQAD with answer-based relevance judgments | **0.3752** | **0.3849** |
| [msmarco-kazqad-xlmr-reranker](https://huggingface.co/searchivarius-tech/msmarco-kazqad-xlmr-reranker) | XLM-R-base, MS MARCO then KazQAD with original and answer-based judgments | 0.3602 | 0.3724 |
| [kazqad-only-xlmr-reranker](https://huggingface.co/searchivarius-tech/kazqad-only-xlmr-reranker) | XLM-R-base, KazQAD with original and answer-based judgments | 0.3086 | 0.3202 |

The effectiveness of these rankers differs slightly from the results reported
in the [KazQAD paper](https://aclanthology.org/2024.lrec-main.843/) because the
released rankers were trained somewhat differently.

## Full reproduction

[Reproduce the collection, indexes, Model 1 and neural training](REPRODUCTION.md).
[Generate SentenceBERT training triplets](REPRODUCTION.md#generate-sentencebert-training-triplets).

## Easy reproduction

- [Hugging Face evaluation](notebooks/evaluate_hf.ipynb) evaluates published
  classical runs and optionally reranks the fixed queries using mBERT.
- [FlexNeuART retrieval and evaluation](notebooks/evaluate_flexneuart.ipynb)
  downloads published retrieval resources, builds forward indexes and supports
  fresh batch evaluation and arbitrary interactive queries.

Both workflows use pytrec_eval. The batch evaluator can use multiple processes
and devices.
