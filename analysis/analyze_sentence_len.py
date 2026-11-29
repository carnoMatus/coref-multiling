"""Gold sentence length distribution, in mBERT subtokens, used to pick experiment 3's
context_window_subtokens / max_segment_len conditions (see experiment3-numeric-value-
selection.md). Lengths come from grouping `sentence_map` entries per document; note the
doc-final [SEP] gets its own sentence_map id, contributing a length-1 pseudo-sentence
per document.

Run: python analysis/analyze_sentence_len.py
"""
import json
from collections import Counter

PATH = "./data/UD/CorefUD-1.4-public/data/CorefUD_Czech-PDT/cs_pdt-corefud-train.512.jsonlines"

sent_lens = []
for line in open(PATH):
    doc = json.loads(line)
    counts = Counter(doc["sentence_map"])
    sent_lens.extend(counts.values())

sent_lens.sort()
n = len(sent_lens)
print(f"Total sentences: {n}")
for p in [10, 25, 50, 75, 90, 95, 97, 99, 99.5, 100]:
    idx = min(n - 1, int(n * p / 100))
    print(f"  p{p}: {sent_lens[idx]} subtokens/sentence")
print(f"  mean: {sum(sent_lens)/n:.1f}")
