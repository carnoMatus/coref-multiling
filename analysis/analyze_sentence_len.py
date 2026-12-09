"""Gold sentence length distribution of Czech-PDT (train), in mBERT subtokens.

Used to pick the context padding sizes (context_window_subtokens / max_segment_len) of
Experiment 3. Lengths come from grouping `sentence_map` entries per document. The
doc-final [SEP] gets its own sentence_map id (a length-1 pseudo-sentence), which is
left out.

Thesis: Experiment 3, table of gold mention and sentence length percentiles.
Run (from the repo root): python analysis/analyze_sentence_len.py
Reads:  the preprocessed Czech-PDT train .jsonlines file (PATH below).
Writes: nothing; prints the percentiles and the mean to the console.
"""
import json
from collections import Counter

PATH = "./data/UD/CorefUD-1.4-public/data/CorefUD_Czech-PDT/cs_pdt-corefud-train.512.jsonlines"

sent_lens = []
for line in open(PATH):
    doc = json.loads(line)
    counts = Counter(doc["sentence_map"])
    del counts[doc["sentence_map"][-1]]  # the doc-final [SEP] pseudo-sentence
    sent_lens.extend(counts.values())

sent_lens.sort()
n = len(sent_lens)
print(f"Total sentences: {n}")
for p in [10, 25, 50, 75, 90, 95, 97, 99, 99.5, 100]:
    idx = min(n - 1, int(n * p / 100))
    print(f"  p{p}: {sent_lens[idx]} subtokens/sentence")
print(f"  mean: {sum(sent_lens)/n:.1f}")
