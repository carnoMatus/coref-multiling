"""Gold mention length distribution of Czech-PDT (train), in mBERT subtokens.

Used to pick the max_span_width conditions of Experiment 3. `clusters` in the
preprocessed .jsonlines already stores mention spans in subtoken coordinates -- the same
unit max_span_width operates on in model.py -- so reading them straight from there needs
no re-tokenization and matches exactly what the model sees. Reports, for a range of
candidate widths, what fraction of gold mentions on the training set each width would
cover.

Thesis: Experiment 3, table of gold mention and sentence length percentiles.
Run (from the repo root): python analysis/analyze_span_width.py
Reads:  the preprocessed Czech-PDT train .jsonlines file (PATH below).
Writes: nothing; prints the percentiles and the coverage per width to the console.
"""
import json

PATH = "./data/UD/CorefUD-1.4-public/data/CorefUD_Czech-PDT/cs_pdt-corefud-train.512.jsonlines"

lengths = []
for line in open(PATH):
    doc = json.loads(line)
    for cluster in doc["clusters"]:
        for start, end in cluster:
            lengths.append(end - start + 1)

lengths.sort()
n = len(lengths)
print(f"Total gold mentions: {n}")
for p in [10, 25, 50, 75, 90, 95, 97, 99, 99.5, 100]:
    idx = min(n - 1, int(n * p / 100))
    print(f"  p{p}: {lengths[idx]} subtokens")

print()
for width in [5, 8, 10, 15, 20, 25, 30, 35, 40, 50]:
    covered = sum(1 for l in lengths if l <= width)
    print(f"max_span_width={width:>3}: covers {covered}/{n} = {100*covered/n:.2f}% of gold mentions")
