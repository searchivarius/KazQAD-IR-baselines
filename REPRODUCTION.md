# Full reproduction of KazQAD IR baselines

Preprocess [KazQAD](https://github.com/IS2AI/KazQAD) retrieval data for FlexNeuART.

## Install

From this repository, install the KazQAD package and its published FlexNeuART
dependency, then install the FlexNeuART scripts in the same environment.
Use Python 3.10 or newer and a JDK compatible with FlexNeuART. Choose a new scripts directory because the installer replaces its destination.

```sh
python -m pip install -e '.[flexneuart]'
./scripts/install_flexneuart_extra.sh "$HOME/flexneuart_scripts" 1
export FLEXNEUART_SCRIPTS_DIR="$HOME/flexneuart_scripts"
export COLLECT_ROOT="$HOME/data/flexneuart_collections"
```

On Apple Silicon, the installer wrapper selects the macOS 26.5 SDK when it
is installed and `SDKROOT` is unset. If you invoke the FlexNeuART installer
directly, set this SDK before installation to avoid the linker error seen
with macOS 27.0.

```sh
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
```

Use flag `1` to build MGIZA when reproducing Model 1 training. For evaluation with the published Model 1, use flag `0`. To reuse
published models, run `python -m resources.collection download` from the
installed scripts directory with `--collection`, `--root`, and the model's
`--resource` ID. The collection download command requires a FlexNeuART build
with the resource CLI, which was added after the PyPI 1.2.6 release.

## Convert the retrieval collection

```sh
python -m kazqad_ir_baselines.data.kazqad_to_flexneuart_collection \
    --kazqad-root ~/src/KazQAD \
    --output-dir ~/collections/KazQAD
```

Run `./hist_scripts/create_kazqad_collection.sh` for the historical setup. It
clones KazQAD into `~/src/KazQAD` if needed and writes the collection under
`$COLLECT_ROOT/kazqad`.

Use `--tokenizer /path/to/tokenizer` to load local tokenizer files. The converter
writes `input_data/pass/AnswerFields.jsonl.gz` and creates `train`, `dev`, and
`test` directories under `input_data`, each with `QuestionFields.jsonl` and
`qrels.txt`. Each query's `answer_list` contains the original short answers
from its matching reading-comprehension split, or an empty list if there are
none. The source validation split becomes `dev`, and the original qrels are
copied byte for byte. Choose an output directory without an existing `input_data`.

## Restore experiment configurations and build indexes

Download the original experiment and model configurations and BM25-mix
weights. FlexNeuART fetches the published registry automatically. These weights
define the historical ranking function.

```sh
(
    cd "$FLEXNEUART_SCRIPTS_DIR"
    python -m resources.collection download \
        --collection kazqad --root "$COLLECT_ROOT" \
        --resource experiment_config/exper_desc/default \
        --resource experiment_config/model_conf/default \
        --resource feature_model/exper_desc_models_bm25_mix_model/default \
        --resource feature_model/exper_desc_models_bm25_mix_model1_model/default
)
./hist_scripts/index.sh kazqad
```

## Generate Model 1 bitext

After indexing, use the collection's `exper_desc/run_bm25_mix_test.json` and
its BM25-mix model and extractor files to cache a ranked TREC run. The cache
script prints the path to the archive under
`derived_data/trec_runs_cached/bm25_mix/train/`.

Run `./hist_scripts/cache_runs_bm25_mix_all_partitions.sh` to cache every
partition with a `QuestionFields.jsonl` file. It prints one archive path per
partition.

```sh
./hist_scripts/cache_runs_bm25_mix.sh
./hist_scripts/create_bitext_from_answ_list.sh
```

The wrapper reads `answer_list` from the converted queries and uses the
collection's `title_text_raw` forward index. It defaults to the released
`train` split. For the original split, run the cache script with `train_main`
and set `TRAIN_PART=train_main` when invoking the bitext wrapper. Set `N` on
the wrapper if you cached a run at a different candidate count. Set `COLLECT_ROOT` or
`FLEXNEUART_SCRIPTS_DIR` to use a different collections directory or
FlexNeuART installation.

The packaged generator uses the 2023 character-span matcher and output
whitespace. It reads every candidate in the supplied run and writes aligned
`question_text_white_space` and `answer_text_white_space` files in
`derived_data/bitext.context_wind_5` by default. Regenerate collections created
before the converter added `answer_list`.

## Train Model 1

With MGIZA installed through FlexNeuART's extra-scripts installer (flag `1`),
run `./hist_scripts/create_giza_tran_from_bitext.sh` after generating bitext
and building the `text_white_space` forward index. It trains and filters
Model 1 under `derived_data/giza`. Set `CONTEXT_SIZE` to match the bitext
window when using a value other than 5. The wrapper stops if either model
output directory already exists.

## Cache evaluation runs at depth 100

Run `./hist_scripts/cache_runs_all_n100.sh` after indexing and setting up
the Model 1 artifacts and experiment descriptors. It caches the title-and-text
BM25, BM25-mix, and main KazQAD BM25-mix + Model 1 runs for every query
partition. Pass a partition name to cache just that split. Archives are written to
`derived_data/trec_runs_cached/<run>/<partition>/run_100.bz2`.

## Generate answer-based training qrels

Run `./hist_scripts/cache_runs_all_n1000.sh train` and then
`./hist_scripts/create_answ_based_qrels.sh`. The wrapper uses ten threads
to find answer-bearing passages in the cached BM25-mix and main KazQAD
BM25-mix + Model 1 runs. It writes `qrels.txt` under
`input_data/train_answ_based_qrels_bm25_mix` and
`input_data/train_answ_based_qrels_bm25_mix_model1`.

## Export CEDR training data

Cache the depth-1000 runs for `train` and `dev` before exporting. Both
exporters combine those cached candidates and use ten threads.

- Run `./hist_scripts/export_train.sh` to use the original training qrels.
  It writes to `derived_data/cedr_train_<run>_cand_train_100`.
- After generating answer-based qrels, run
  `./hist_scripts/export_train_answ_based_qrels.sh` to export them. It writes
  to `derived_data/cedr_train_answ_based_qrels_<run>_cand_train_100`.

Run `./hist_scripts/mix_train_data.sh` once to combine the two exports.
The mixer keeps every training query from both exports and uses the regular
export's dev run. It writes to
`derived_data/cedr_train_mixed_bm25_mix_model1_cand_train_100`.

## Generate SentenceBERT training triplets

Convert the mixed CEDR export to SentenceBERT-style
`anchor`, `positive`, and `negative` text triplets using FlexNeuART's
`convert_to_sbert_format.py`.

**Choose the number of sampling epochs according to the starting model.**

- Starting from a pretrained language encoder and training a retrieval model
  from scratch on KazQAD, generate multiple sampling epochs. In our
  experiments, about **5–7 KazQAD training epochs** gave the best accuracy.
  Six sampling epochs (`--epochs 6`) are a reasonable starting point.
- When fine-tuning a model that has **already been fine-tuned on MS MARCO**,
  generate only one sampling epoch (`--epochs 1`). In our experience, one
  epoch of KazQAD fine-tuning was sufficient. Additional KazQAD epochs did
  not improve effectiveness.

The converter samples fresh training pairs across epochs where sufficient
positive and negative candidates are available, and concatenates the sampled
triplets into one file. A single training pass over the six-epoch export
provides approximately six sampling passes over the KazQAD training queries.
Use the development set to select the best checkpoint.

Generate the triplets using the mixed CEDR export generated above.

```sh
train_dir="$COLLECT_ROOT/kazqad/derived_data/cedr_train_mixed_bm25_mix_model1_cand_train_100"
converter="$FLEXNEUART_SCRIPTS_DIR/data_convert/biencoder/sbert/convert_to_sbert_format.py"
epochs=6  # Use 1 for a model already fine-tuned on MS MARCO.
output_dir="$train_dir/sbert_epochs_${epochs}"
mkdir -p "$output_dir"

python "$converter" \
    --datafiles "$train_dir/data_docs.tsv" "$train_dir/data_query.tsv" \
    --qrels "$train_dir/qrels.txt" \
    --train_pairs "$train_dir/train_pairs.tsv" \
    --valid_run "$train_dir/test_run.txt" \
    --epochs "$epochs" --neg_qty_per_query 1 --seed 0 \
    --output_dir "$output_dir"
```

The converter writes three files.

- `train_triplets.jsonl` with `anchor`, `positive`, and `negative` texts for training.
- `train_triplets_id.jsonl` with the corresponding query and passage IDs.
- `eval.json` with the development queries and their positive and negative passage lists, one JSON record per line.

For the released mixed export, one negative per query and seed 0 produce
6,037 training triplets for one sampling epoch and 36,222 for six epochs.
Both exports contain 548 development query records.

## Train neural rerankers on Model 1 exports

With `model_conf/xlm_r.json` and `model_conf/mbert.json` in the collection,
run `./hist_scripts/train_xlm_r.sh` or `./hist_scripts/train_mbert.sh` to use
the original qrels. Use `train_xlm_r_answ_based_qrels.sh` or
`train_mbert_answ_based_qrels.sh` for the answer-based qrels.

All four launchers train a fresh reranker from the configured pretrained
encoder with the `bm25_mix_model1` CEDR export. They write checkpoints to
`derived_data/ir_models/vanilla_bert/<backbone>/<export>/0`.

Use `--device mps` on Apple Silicon or `--device cpu` for CPU training.
The default is `cuda:0`. The launchers enable FP16 AMP for `cuda` and
`cuda:<index>`. On Apple Silicon, pass `--device mps --amp` to enable FP16
mixed-precision training with a FlexNeuART build that supports MPS AMP.
Without the flag, MPS training uses full precision. Keep `amp` out of the
model JSON configs so the launchers can select precision.

Training defaults to one epoch. Pass `--epoch-qty N` or set `EPOCH_QTY=N`
to change it. The command-line option takes precedence.

After training XLM-R on answer-based qrels, run
`./hist_scripts/train_xlm_r_init_from_answ_based_qrels.sh --device mps --epoch-qty 10`
to initialize from its `model.best` and train on the original qrels. The
checkpoint directory uses the regular export name with the suffix
`_init_from_answ_based_qrels`.

To train a fresh XLM-R reranker on the mixed Model 1 export, run:

```sh
./hist_scripts/train_xlm_r_mixed.sh --device mps --epoch-qty 10
```


### Continue training mBERT from the 2023 MS MARCO-fine-tuned checkpoint

The archived mBERT checkpoint was initially fine-tuned on MS MARCO and
subsequently trained on the 2023 KazQAD answer-based qrels. Continue training
it on the same mixed Model 1 export used by `train_xlm_r_mixed.sh`, using
the collection's `model_conf/mbert.json`.

```sh
./hist_scripts/train_mbert_mixed_init_from_mmarco_iter2.sh --device mps
```

The launcher initializes from the following archived checkpoint.

```text
$HOME/data/model_arch/kazqad2023/ir_models/vanilla_bert/from_mmarco_full_iter2/0/cedr_train_answ_based_qrels_2023-08-21_cand_train_100_2023-08-26/0/model.best
```

It writes new checkpoints to
`derived_data/ir_models/vanilla_bert/mbert/cedr_train_mixed_bm25_mix_model1_cand_train_100_init_from_mmarco_iter2/0`.
The shared `--epoch-qty` and `--device` options apply.


### Train XLM-R on MS MARCO

Train a fresh vanilla BERT reranker starting from the pretrained XLM-R-base
encoder, using the MS MARCO document training export in
`$COLLECT_ROOT/msmarco_doc_v1/derived_data/training/original/text_raw`.
The launcher reuses the XLM-R configuration from
`$COLLECT_ROOT/kazqad/model_conf/xlm_r.json`.

```sh
./hist_scripts/train_xlm_r_msmarco_doc_v1.sh --device mps
```

The shared device and epoch options apply. Checkpoints are written under
`$COLLECT_ROOT/msmarco_doc_v1/derived_data/ir_models/vanilla_bert/xlm_r/training/original/text_raw/0`.


### Fine-tune MS MARCO-pretrained XLM-R on KazQAD

Initialize XLM-R from the MS MARCO checkpoint trained by
`train_xlm_r_msmarco_doc_v1.sh` and fine-tune it on the mixed KazQAD Model 1
export using `model_conf/xlm_r.json`.

The launcher reads the archived MS MARCO checkpoint at

```text
$HOME/data/model_arch/msmarco_doc_v1/vanilla_bert/xlm_r/training/original/text_raw/0/model.best
```

```sh
./hist_scripts/train_xlm_r_mixed_init_from_mmarco.sh --device mps --amp
```

New checkpoints are written to
`derived_data/ir_models/vanilla_bert/xlm_r/cedr_train_mixed_bm25_mix_model1_cand_train_100_init_from_mmarco/0`
under the KazQAD collection. The shared `--epoch-qty` option also applies.

Continue training for a second iteration on the same mixed KazQAD export
using the first iteration's `model.best` checkpoint.

```sh
./hist_scripts/train_xlm_r_mixed_init_from_mmarco_iter2.sh --device mps --amp
```

The second iteration writes checkpoints to
`derived_data/ir_models/vanilla_bert/xlm_r/cedr_train_mixed_bm25_mix_model1_cand_train_100_init_from_mmarco_iter2/0`.

## Export and evaluate the reranker

The released [XLM-R reranker](https://huggingface.co/searchivarius-tech/kazqad-only-xlmr-reranker)
was trained from the pretrained encoder on the mixed KazQAD training set for
10 epochs. The earlier paper used additional MS MARCO training. Set the
compatible model checkpoint and output paths in
`hist_scripts/convert_xlm_r_mixed_to_hf.sh` (or invoke the same converter with
your own paths):

```sh
run=cedr_train_mixed_bm25_mix_model1_cand_train_100
checkpoint="$COLLECT_ROOT/kazqad/derived_data/ir_models/vanilla_bert/xlm_r/$run/0/model.best"
python -m flexneucore.verify "$checkpoint" --convert-to "$HOME/kazqad-xlmr-hf"
```

Evaluate fresh classical runs and the newly exported model on both development
and test data. The classical mix and Model 1 rank the top 10,000 Lucene candidates;
neural evaluation reranks the top 100 Model 1 candidates.

```sh
kazqad-evaluate --backend flexneuart --collection "$COLLECT_ROOT/kazqad" \
    --split dev test --neural --model "$HOME/kazqad-xlmr-hf" \
    --devices mps --output-dir results
```

Select CPU or CUDA devices as available. Neural evaluation requires an explicit
`--model`. Add `--amp` for FP16 mixed-precision inference on CUDA or MPS.
The evaluator uses pytrec_eval,
with micro recall as in historical FlexNeuART reports. The
[FlexNeuART notebook](notebooks/evaluate_flexneuart.ipynb) describes the
evaluation and interactive retrieval interfaces.


### Reference cached-run results

The following scores were computed with pytrec_eval using the published
depth-100 runs and original judgments. Recall is micro-averaged.

| Split | Method | NDCG@10 | MRR | Recall |
| --- | --- | ---: | ---: | ---: |
| dev | BM25 | 0.145904 | 0.143034 | 0.449935 |
| dev | BM25 mix | 0.214143 | 0.205556 | 0.537061 |
| dev | BM25 mix + Model 1 | 0.295580 | 0.291798 | 0.635891 |
| test | BM25 | 0.144673 | 0.144316 | 0.440397 |
| test | BM25 mix | 0.199166 | 0.196054 | 0.551141 |
| test | BM25 mix + Model 1 | 0.270627 | 0.269082 | 0.643120 |
