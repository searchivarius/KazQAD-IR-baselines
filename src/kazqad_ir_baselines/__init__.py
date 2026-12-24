"""Preprocess KazQAD queries and passages for FlexNeuART."""

import re
from functools import lru_cache
from unicodedata import normalize

DEFAULT_TOKENIZER = "bert-base-multilingual-cased"
__all__ = ["DEFAULT_TOKENIZER", "process_document", "process_query"]

_NON_WORD = re.compile(r"\W+")


@lru_cache(maxsize=None)
def _load_tokenizer(name_or_path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name_or_path)


def _normalize(text: str) -> str:
    """Normalize Unicode and collapse each run of punctuation and whitespace."""
    return _NON_WORD.sub(" ", normalize("NFC", text.lower())).strip()


def process_query(
    query_id: str, text: str, *, tokenizer: str = DEFAULT_TOKENIZER
) -> dict[str, str]:
    """Return the raw and tokenized query fields, preserving the query ID."""
    from flexneuart.config import DOCID_FIELD
    from flexneuart.text_proc.parse import get_retokenized

    words = _normalize(text)
    return {
        DOCID_FIELD: query_id,
        "text_raw": text,
        "text_white_space": words,
        "text_bert": get_retokenized(_load_tokenizer(tokenizer), words),
    }


def process_document(
    doc_id: str, title: str, text: str, *, tokenizer: str = DEFAULT_TOKENIZER
) -> dict[str, str]:
    """Return the raw and tokenized passage fields, preserving the document ID."""
    from flexneuart.config import DOCID_FIELD
    from flexneuart.text_proc.parse import get_retokenized

    model = _load_tokenizer(tokenizer)
    title_words = _normalize(title)
    text_words = _normalize(text)
    return {
        DOCID_FIELD: doc_id,
        "text_raw": text,
        "title_text_raw": f"{title} {text}",
        "title_white_space": title_words,
        "title_bert": get_retokenized(model, title_words),
        "text_bert": get_retokenized(model, text_words),
        "text_white_space": text_words,
        "title_text_white_space": f"{title_words} {text_words}".strip(),
    }
