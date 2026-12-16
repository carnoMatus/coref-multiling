# Analysis scripts

Scripts written for the thesis. They support the experiments and the error analysis; none of them is needed to train a model.

All commands are run **from the repository root**.

| Script | What it does | Thesis |
|---|---|---|
| `analyze_span_width.py` | Gold mention length percentiles and how many mentions each `max_span_width` covers | Experiment 3, length percentiles table |
| `analyze_sentence_len.py` | Gold sentence length percentiles | Experiment 3, length percentiles table |
| `exp3_precision_rerun.py` | Re-runs the Experiment 3 checkpoints to print mention recall and precision after pruning | Experiment 3 results |
| `error_analysis/error_analysis.py` | Classifies every gold mention of the dev set that survives span pruning (correct, false new, false link, wrong link) and saves a sample of the errors with their top-ranked antecedent candidates as JSON | Qualitative Error Analysis |
| `error_analysis/visualize_errors.py` | Turns that JSON into an HTML page with highlighted mentions and score bars | Qualitative Error Analysis, appendix screenshots |
| `error_analysis/dump_cluster_html.py` | Renders the documents of a configuration as one readable HTML page with the gold mentions coloured by cluster. Used to read the full text around the sampled errors; singletons and nested or overlapping mentions are not drawn, so it is for reading only | Qualitative Error Analysis (reading aid), no reported result |
| `predict.py` | Predicts coreference for one raw `.conllu` file (no gold annotation needed) with a trained checkpoint and writes a `.conllu` with the predicted entities. Made to produce the prediction files for the CRAC 2026 Codabench submission | Official evaluation of the final configuration |
| `error_analysis/coref_io.py`, `error_analysis/prodrop.py` | Helpers used by the error-analysis scripts | Not run directly |

## Typical use

Error analysis, in two steps:

```
python analysis/error_analysis/error_analysis.py <config_name> <saved_suffix> <gpu_id> --total-errors 100 --out errors.json
python analysis/error_analysis/visualize_errors.py errors.json <config_name> --out errors.html
```

Reading the full documents around the errors (reading aid, not a result):

```
python analysis/error_analysis/dump_cluster_html.py <config_name> --out clusters.html
```

Predicting a raw file, for example for a shared-task submission:

```
python analysis/predict.py <config_name> <saved_suffix> <gpu_id> <input.conllu> <output.conllu>
```

The input needs no `Entity=` annotation. One file is predicted per call, so run it once for each
file to submit. The output is a CorefUD `.conllu` file with the predicted entities. The scores of
the submission are in `logs/codabench/`, see the README in the root.

The Experiment 3 analyses:

```
python analysis/analyze_span_width.py
python analysis/analyze_sentence_len.py
python analysis/exp3_precision_rerun.py <gpu_id>
```

Arguments used by several scripts:

* `config_name`: a configuration name from `experiments.conf`.
* `saved_suffix`: the part of a checkpoint name between `model_` and `.bin`.
* `gpu_id`: index of the GPU to use.

## What the scripts need

* **Code from the baseline system.** The scripts import `run.py`, `tensorize.py`, `preprocess.py`, `util.py` and `udapi_io.py` from the project root. These belong to the baseline system, with the thesis changes applied (see the README in the root), so the scripts do not run without them.
* **Python packages.** Those listed under Requirements in the README in the root.
* **Data and checkpoints, not included.** The scripts read the preprocessed CorefUD 1.4 data under `data_dir` (set in `experiments.conf`) and trained checkpoints. `exp3_precision_rerun.py` lists the exact checkpoints of the Experiment 3 runs in its `CONDITIONS`, so it can only be re-run with those files.
