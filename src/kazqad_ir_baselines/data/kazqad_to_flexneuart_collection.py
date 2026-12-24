"""Convert a KazQAD checkout's retrieval data to a FlexNeuART collection."""

import argparse
import gzip
import json
import shutil
import tempfile
from pathlib import Path
from typing import Mapping, TextIO

from flexneuart.config import ANSWER_FILE_JSONL_GZ, ANSWER_LIST_FIELD_NAME, QREL_FILE, QUESTION_FILE_JSON
from tqdm import tqdm

from kazqad_ir_baselines import DEFAULT_TOKENIZER, process_document, process_query


SPLITS = {"train": "train", "validation": "dev", "test": "test"}


def valid_id(value: object) -> bool:
    return isinstance(value, str) and bool(value) and not any(
        char.isspace() for char in value
    )


def write_record(output: TextIO, fields: Mapping[str, object]) -> None:
    output.write(json.dumps(fields, ensure_ascii=False) + "\n")


def convert_corpus(shards: list[Path], destination: Path, tokenizer: str) -> set[str]:
    document_ids = set()
    destination.parent.mkdir()
    with gzip.open(destination, "wt", encoding="utf-8", newline="\n") as output:
        for shard_number, shard in enumerate(shards, 1):
            with gzip.open(shard, "rt", encoding="utf-8") as source:
                progress = tqdm(
                    source, desc=f"Corpus shard {shard_number}/{len(shards)}", unit="passage"
                )
                for line_number, line in enumerate(progress, 1):
                    location = f"{shard}:{line_number}"
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"{location}: {error.msg}") from error
                    if not isinstance(record, dict):
                        raise ValueError(f"{location}: expected a JSON object")
                    doc_id = record.get("docid")
                    title = record.get("title")
                    text = record.get("text")
                    if not valid_id(doc_id):
                        raise ValueError(f"{location}: expected a nonempty document ID")
                    if not isinstance(title, str) or not isinstance(text, str):
                        raise ValueError(f"{location}: expected string title and text")
                    if doc_id in document_ids:
                        raise ValueError(f"{location}: duplicate document ID {doc_id!r}")
                    document_ids.add(doc_id)
                    write_record(output, process_document(doc_id, title, text, tokenizer=tokenizer))
    return document_ids


def read_answer_lists(path: Path) -> dict[str, list[str]]:
    """Group raw RC answers by IR query ID, preserving order and repeats."""
    answers: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                record = json.loads(line)
                query_id, separator, passage_id = record["id"].partition("#")
                texts = record["answers"]["text"]
                if not query_id or not separator or not passage_id or not isinstance(texts, list):
                    raise ValueError
                if any(not isinstance(text, str) for text in texts):
                    raise ValueError
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: invalid KazQAD answer record") from error
            answers.setdefault(query_id, []).extend(texts)
    return answers


def convert_topics(
    topics: Path, destination: Path, tokenizer: str, answers: dict[str, list[str]]
) -> set[str]:
    query_ids = set()
    with topics.open(encoding="utf-8") as source:
        with destination.open("w", encoding="utf-8", newline="\n") as output:
            for line_number, line in enumerate(source, 1):
                location = f"{topics}:{line_number}"
                fields = line.removesuffix("\n").split("\t")
                if len(fields) != 2:
                    raise ValueError(
                        f"{location}: expected exactly two tab-separated topic fields"
                    )
                query_id, text = fields
                if not valid_id(query_id):
                    raise ValueError(f"{location}: expected a nonempty query ID without whitespace")
                if query_id in query_ids:
                    raise ValueError(f"{location}: duplicate query ID {query_id!r}")
                query_ids.add(query_id)
                fields = process_query(query_id, text, tokenizer=tokenizer)
                write_record(output, {**fields, ANSWER_LIST_FIELD_NAME: answers.get(query_id, [])})
    return query_ids


def copy_qrels(source: Path, destination: Path, queries: set[str], documents: set[str]) -> int:
    shutil.copyfile(source, destination)
    judgments = set()
    with destination.open(encoding="utf-8") as qrels:
        for line_number, line in enumerate(qrels, 1):
            location = f"{source}:{line_number}"
            fields = line.split()
            if len(fields) != 4:
                raise ValueError(f"{location}: expected four TREC qrel fields")
            query_id, _, doc_id, grade = fields
            try:
                int(grade)
            except ValueError as error:
                raise ValueError(f"{location}: expected an integer relevance grade") from error
            if query_id not in queries:
                raise ValueError(f"{location}: unknown query ID {query_id!r}")
            if doc_id not in documents:
                raise ValueError(f"{location}: unknown document ID {doc_id!r}")
            judgment = (query_id, doc_id)
            if judgment in judgments:
                raise ValueError(f"{location}: duplicate judgment for {query_id!r} and {doc_id!r}")
            judgments.add(judgment)
    return len(judgments)


def convert(kazqad_root: Path, output_dir: Path, tokenizer: str) -> None:
    retrieval = kazqad_root / "data" / "information-retrieval"
    reading_comprehension = kazqad_root / "data" / "reading-comprehension"
    shards = [
        retrieval / "corpus" / f"kazqad-corpus-v1.0-kk-part-{part}.jsonl.gz"
        for part in range(1, 4)
    ]
    sources = {
        split: (
            retrieval / "topics" / f"kazqad-topics-v1.0-kk-{split}.tsv",
            retrieval / "qrels" / f"kazqad-qrels-v1.0-{split}.tsv",
            reading_comprehension / f"kazqad-reading-comprehension-v1.0-kk-{split}.jsonl",
        )
        for split in SPLITS
    }
    destination = output_dir / "input_data"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"destination already exists: {destination}")
    for source in shards + [path for files in sources.values() for path in files]:
        if not source.is_file():
            raise FileNotFoundError(f"missing KazQAD input: {source}")

    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    with tempfile.TemporaryDirectory(prefix=".kazqad-", dir=output_dir) as temporary:
        staged = Path(temporary) / "input_data"
        staged.mkdir()
        document_ids = convert_corpus(shards, staged / "pass" / ANSWER_FILE_JSONL_GZ, tokenizer)
        for source_split, output_split in SPLITS.items():
            topics, qrels, answers_path = sources[source_split]
            split_dir = staged / output_split
            split_dir.mkdir()
            answers = read_answer_lists(answers_path)
            query_ids = convert_topics(topics, split_dir / QUESTION_FILE_JSON, tokenizer, answers)
            num_qrels = copy_qrels(qrels, split_dir / QREL_FILE, query_ids, document_ids)
            counts[output_split] = (len(query_ids), num_qrels)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"destination already exists: {destination}")
        staged.rename(destination)

    print(f"pass: {len(document_ids):,} passages")
    for split, (num_queries, num_qrels) in counts.items():
        print(f"{split}: {num_queries:,} queries, {num_qrels:,} judgments")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kazqad-root", type=Path, required=True, help="KazQAD checkout")
    parser.add_argument("--output-dir", type=Path, required=True, help="FlexNeuART collection root")
    parser.add_argument(
        "--tokenizer", default=DEFAULT_TOKENIZER, help="model name or local directory"
    )
    args = parser.parse_args()
    try:
        convert(args.kazqad_root, args.output_dir, args.tokenizer)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
