#!/usr/bin/env python
import re
import os
import argparse

from tqdm import tqdm

from flexneuart import configure_classpath
from flexneuart.config import TEXT_RAW_FIELD_NAME, QUESTION_FILE_JSON

configure_classpath()

from flexneuart.retrieval import create_featextr_resource_manager
from flexneuart.io.runs import read_run_dict
from flexneuart.io.queries import read_queries_dict
from flexneuart.retrieval.fwd_index import get_forward_index

from kazqad_ir_baselines import _normalize

LOWERCASE_MATCH = True

def replace_non_letters(s):
    return re.sub(f'[\W]+', ' ', s)


def replace_nl(s):
    return s.replace('\n', ' ').replace('\r', ' ')

def extract_phrase_context(phrase, doc_text, context_size, lc_match=LOWERCASE_MATCH):
    doc_text = f' {doc_text} '
    sep_start = []
    sep_end = []

    phrase = replace_non_letters(phrase)
    if lc_match:
        phrase = phrase.lower()

    for match in re.finditer(r"\W+", doc_text):
        sep_start.append(match.span()[0])
        sep_end.append(match.span()[1])

    plen = len(phrase)

    contexts = []

    for sep_id in range(len(sep_start)):
        match_start = sep_end[sep_id]
        match_end = match_start + plen
        doc_substr = replace_non_letters(doc_text[match_start: match_end])
        if lc_match:
            doc_substr = doc_substr.lower()
        if doc_substr == phrase:
            try:
                s0 = max(0, sep_id - context_size)
                s1 = min(sep_start.index(match_end) + context_size, len(sep_start))
                contexts.append(doc_text[sep_end[s0]:sep_start[s1]])
            except:
                # This means that sep_start does not have match_end so the phrase is only a substring and 
                # not a complete / proper match
                continue

    return contexts


def save_bitext(collection_root, dataset, bitext, field_name, context_size):
    pref = f'{collection_root}/{dataset}/derived_data/bitext.context_wind_{context_size}'
    os.makedirs(pref, exist_ok=True)
    with open(f'{pref}/question_{field_name}', 'w') as f_q:
        with open(f'{pref}/answer_{field_name}', 'w') as f_a:
            for q, a in tqdm(bitext):
                f_q.write(replace_nl(q) + '\n')
                f_a.write(replace_nl(a) + '\n')


parser = argparse.ArgumentParser()

parser.add_argument('--collection_root', type=str, required=True)
parser.add_argument('--dataset', type=str, required=True)
parser.add_argument('--train_part', type=str, required=True)
parser.add_argument('--cand_qty', type=int, help='number of candidates')
parser.add_argument('--bert_model_name', default='bert-base-multilingual-cased')
parser.add_argument('--index_field_name', required=True)
parser.add_argument('--query_field_name', default=TEXT_RAW_FIELD_NAME)
parser.add_argument('--output_field_name', required=True, help='typically the name of the field for which bitext is applied')
parser.add_argument('--context_size', type=int, default=5)
parser.add_argument('--cached_run_subdir', type=str, required=True)

args = parser.parse_args()
print(args)

ANSWER_LIST_FIELD='answer_list'

collection_root = args.collection_root
dataset = args.dataset
train_part = args.train_part
N = args.cand_qty
bert_model_name = args.bert_model_name
index_text_field_name = args.index_field_name
cached_run_subdir = args.cached_run_subdir
context_size = args.context_size
output_field_name = args.output_field_name

# create a resource manager
resource_manager=create_featextr_resource_manager(resource_root_dir=f'{collection_root}/{dataset}/',
                                                  fwd_index_dir='forward_index')
query_dict = read_queries_dict(f'{collection_root}/{dataset}/input_data/{train_part}/{QUESTION_FILE_JSON}')
cached_run = read_run_dict(f'{collection_root}/{dataset}/{cached_run_subdir}')

print('# of cached run queries', len(cached_run),
      'avg. # of enries per query:', sum([len(v) for k, v in cached_run.items()])/len(cached_run))

raw_indx = get_forward_index(resource_manager, index_text_field_name)

bitext_text_raw = []

for qid, e in tqdm(query_dict.items(), 'finding answers in documents'):
    query_text = _normalize(e[TEXT_RAW_FIELD_NAME])
    answ_list = [s for s in e[ANSWER_LIST_FIELD]]

    run = cached_run[qid]
    hit_qty = 0
    for did in run:
        doc_text = raw_indx.get_doc_text_raw(did)

        for answ in answ_list:
            for context in extract_phrase_context(answ, doc_text, context_size):
                bitext_text_raw.append((query_text, _normalize(context)))

print('# of bitext entries created:', len(bitext_text_raw))

save_bitext(collection_root, dataset, bitext_text_raw, output_field_name, context_size)
