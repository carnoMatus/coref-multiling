# Span-Based Coreference Resolution for the Czech Language

Source code of the thesis. This archive contains **only the code written for the thesis**.
It builds on an existing system, so it does not run on its own; see
[Rebuilding the project](#rebuilding-the-project).

## Origin of the code

The baseline system is [ondfa/coref-multiling](https://github.com/ondfa/coref-multiling)
(Pražák et al., *Multilingual Coreference Resolution with Harmonized Annotations*, RANLP 2021),
which is itself based on [lxucs/coref-hoi](https://github.com/lxucs/coref-hoi) (Xu and Choi,
EMNLP 2020). It is distributed under the Apache License 2.0.

The code written for the thesis is released under the MIT License (`LICENSE`), including the
modifications in `changes.patch`. The lines of the baseline system that appear in the patch
remain under the Apache License 2.0 (`LICENSE-APACHE`).

## Contents

| File | Content |
|---|---|
| `changes.patch` | All changes to files of the baseline system |
| `ling_features.py` | New module: linguistic features of Experiment 5 |
| `analysis/` | New scripts for the experiment analyses and the error analysis, see [Analysis scripts](#analysis-scripts) and `analysis/README.md` |
| `LICENSE` | MIT License, for the code written for the thesis |
| `LICENSE-APACHE` | Apache License 2.0, for the lines of the baseline system |

`changes.patch` is a standard Git patch. Lines starting with `+` were added, lines starting
with `-` were removed or replaced, and the remaining lines are unchanged code of the baseline
system, included to locate the change.

| Patched file | What changed |
|---|---|
| `experiments.conf` | Six new options in the shared `best` block, all off by default so the baseline behaviour is unchanged (context window, linguistic features, two logging switches), plus the configurations of all experiments |
| `model.py` | Context window extension (Experiment 3), linguistic features (Experiment 5) |
| `run.py` | Mention recall/precision and head ambiguity logging, GPU selection, checkpoints are saved from the first evaluation |
| `preprocess.py`, `tensorize.py` | Preparation of the linguistic features (Experiment 5) |
| `metrics.py` | `linear_assignment` (removed from scikit-learn) replaced by `scipy.optimize.linear_sum_assignment` |

`model.py` also has a one-line import fix for newer Python versions.

## Rebuilding the project

```
git clone -c core.autocrlf=false https://github.com/ondfa/coref-multiling.git
cd coref-multiling
git checkout 296862d
```

Copy `ling_features.py`, `analysis/` and `changes.patch` from this archive into the cloned
directory, then run:

```
git apply changes.patch
```

## Requirements

* Python 3.10.12 with these packages, in the versions used for the thesis experiments:

  | Package | Version | Used for |
  |---|---|---|
  | `torch` | 2.9.0 | model, training, TensorBoard writer |
  | `transformers` | 4.40.0 | encoders and tokenizers |
  | `numpy` | 1.26.4 | |
  | `scipy` | 1.15.3 | `linear_sum_assignment` in `metrics.py` |
  | `pyhocon` | 0.3.61 | reading `experiments.conf` |
  | `tensorboard` | 2.10.1 | `torch.utils.tensorboard` |
  | `tensorflow` | 2.10.0 | imported in `run.py` (to hide the GPU from it) |
  | `udapi` | commit `836ce88` of `github.com/udapi/udapi-python` | reading and writing CorefUD files |

  Install udapi with `pip install git+https://github.com/udapi/udapi-python@836ce88222d085962a17a20a2a2fda0de90ce462`.
  The `requirements.txt` of the baseline system is out of date and is not used.
* The official scorer, cloned into the project root:
  `git clone https://github.com/ufal/corefud-scorer`
* [CorefUD 1.4](https://hdl.handle.net/11234/1-6108). The data, the trained models and their
  predictions are not included; the training logs are, see [Logs](#logs).

## Configurations and the thesis

Which configuration in `experiments.conf` produced which row of the thesis tables.

**Baseline.** The baseline reported in the thesis is the mean of five runs of the same setup:
`train_mbert_czech_rr`, `train_exp2_czech_pdt`, `train_exp3_base`, `train_exp4_rep1` and
`train_exp5_baseline`, in this order Runs 1 to 5 of the thesis. The "Baseline" rows of the result
tables refer to this mean.

**Experiment 1, encoders** (`rr` marks the re-run on CorefUD 1.4)

| Thesis | Configuration |
|---|---|
| Baseline (mBERT) | `train_mbert_czech_rr` |
| SlavicBERT | `train_slavicbert_czech_rr` |
| XLM-R Base | `train_xlmr_base_czech_rr` |
| XLM-R Large | `train_xlmr_large_czech_rr` |
| RobeCzech | `train_robeczech_czech_rr` |
| Czert-B (excluded, unstable training) | `train_czert_czech_rr` |

**Experiment 2, training data**

| Thesis | Configuration |
|---|---|
| A, Baseline | `train_exp2_czech_pdt` |
| B, All Czech | `train_exp2_czech_all` |
| C, Czech + Slavic | `train_exp2_slavic` |
| D, Slavic zero-shot | `train_exp2_zerosshot` |
| E, Multilingual | `train_exp2_multilingual` |
| F, Multilingual zero-shot | `train_exp2_multilingual_zerosshot` |
| G, Czech without PDT | `train_exp2_czech_no_pdt` |

**Experiment 3, mention candidate strategy**

| Thesis | Configuration |
|---|---|
| Baseline | `train_exp3_base` |
| Width: small (15) | `train_exp3_width_small` |
| Width: extended (46) | `train_exp3_width_extended` |
| Pruning: tight (0.2) | `train_exp3_pruning_tight` |
| Pruning: loose (0.6) | `train_exp3_pruning_loose` |
| Context: small (p = 16) | `train_exp3_context_small` |
| Context: extended (p = 32) | `train_exp3_context_extended` |
| Context: wide (p = 64) | `train_exp3_context_wide` |

**Experiment 4, training parameters**

| Thesis | Configuration |
|---|---|
| `blr_low`, `blr_high` | `train_exp4_blr_low`, `train_exp4_blr_high` |
| `tlr_low`, `tlr_high` | `train_exp4_tlr_low`, `train_exp4_tlr_high` |
| `accum4` | `train_exp4_accum4` |

`train_exp4_rep1` is a repeat of the baseline setup.

**Experiment 5, linguistic features**

| Thesis | Configuration |
|---|---|
| 1, Baseline | `train_exp5_baseline` |
| 2, POS-only | `train_exp5_pos` |
| 3, Morph-only | `train_exp5_morph` |
| 4, Combined | `train_exp5_combined` |
| 5, Pairwise agreement | `train_exp5_agreement` |

**Final combined configuration:** `train_final_xlmr_multilingual`.

## Running an experiment

All commands are run from the project root.

```
python preprocess.py <config>
python run.py <config> <gpu_id>
```

`preprocess.py` reads `<language>-train.conllu` and `<language>-dev.conllu` from the
`data_dir` of the configuration, where `language` is also set by the configuration.
`run.py` trains the model and writes logs and checkpoints to `data/<config>/`.

| Experiment | Configurations | Data needed in `data_dir` |
|---|---|---|
| 1, encoders | `train_*_czech_rr` | Czech-PDT train and dev |
| 2, training data | `train_exp2_*` | See below |
| 3, mention candidates | `train_exp3_*` | Czech-PDT train and dev. Each `context_*` configuration has its own `data_dir` and is preprocessed separately |
| 4, hyperparameters | `train_exp4_*` | Czech-PDT, same directory as `train_exp2_czech_pdt` |
| 5, linguistic features | `train_exp5_*` | Czech-PDT. Run `python preprocess.py train_exp5_ling` once; `train_exp5_baseline` uses the Experiment 3 baseline data |
| Final configuration | `train_final_xlmr_multilingual` | Multilingual, see below |

The configurations with `language = joined` read `joined-train.conllu` and `joined-dev.conllu`.
`joined-dev.conllu` is the Czech-PDT dev file. Both files are made by hand in the `data_dir` of
the configuration before running `preprocess.py`: copy `cs_pdt-corefud-dev.conllu` to
`joined-dev.conllu`, and make `joined-train.conllu` by concatenating CorefUD 1.4 train files:

| Configuration | Train files concatenated |
|---|---|
| `train_exp2_czech_all` | `cs_pdt`, `cs_pcedt`, `cs_pdtsc` |
| `train_exp2_czech_no_pdt` | `cs_pcedt`, `cs_pdtsc` |
| `train_exp2_slavic` | all three Czech, `pl_pcc`, `ru_rucor` |
| `train_exp2_zerosshot` | `pl_pcc`, `ru_rucor` |
| `train_exp2_multilingual` | all datasets |
| `train_exp2_multilingual_zerosshot` | all datasets except the Czech ones |
| `train_final_xlmr_multilingual` | all datasets |

`train_exp2_czech_pdt` uses the Czech-PDT files directly, without concatenation.

## Official evaluation

The official CRAC 2026 scores reported in the thesis are in
`logs/codabench/scoring_result/scores.json`, as returned by Codabench: the CoNLL F1 of each
dataset (`cs_pdt` is Czech-PDT, 73.34) and their average (`avg`, 62.7).

The submitted predictions were made with `analysis/predict.py`, using the best checkpoint
(step 285,000) of `train_final_xlmr_multilingual`, one call per input file:

```
python analysis/predict.py train_final_xlmr_multilingual <saved_suffix> <gpu_id> <input.conllu> <output.conllu>
```

The inputs are the CRAC 2026 mini-test files with empty nodes predicted by the organizers'
baseline. Neither the inputs nor the predictions are included.

## Analysis scripts

The scripts behind the experiment analyses and the Qualitative Error Analysis are in `analysis/`.
They are not needed to train a model. `analysis/README.md` lists each script with the thesis
section it belongs to, how to run it, and what it needs. The error-analysis output they
produced for the thesis is in `logs/error_analysis/`, see [Logs](#logs).

## Logs

`logs/` contains the training log of each run reported in the thesis, in one folder per
configuration (`logs/<configuration>/log_<date>.txt`). They are the source of the numbers in the
thesis tables.

Each log starts with the full configuration. During training it reports the loss every 100
steps and the dev score (`Eval_Avg_F1`) every 1,000 steps. At the end, the official scorer is run
on two prediction files: `*_predictions.conllu` (the last checkpoint) and
`*_predictions-best.conllu` (the best checkpoint on the dev set). Each file is scored twice,
first without singletons and then with them (`Official result with singletons`). The CoNLL F1
in the thesis is the `CoNLL score` line of the first block after
`Official result for ...predictions-best.conllu`.

Some logs need a note:

* Czert-B is excluded from the Experiment 1 comparison because of unstable training.
  `train_czert_czech` holds the three earlier attempts on CorefUD 1.0 (encoder learning rates
  1e-5, 5e-6 and 3e-6). Only the first ran to the end; the other two were stopped early. The
  configuration of these runs is no longer in `experiments.conf`, but each log starts with its
  full settings. `train_czert_czech_rr` is the re-run on CorefUD 1.4.
* In the `train_exp3_*` folders, the shorter logs dated `Sep14` are re-runs of the trained
  checkpoints that print the mention recall and precision
  (`analysis/exp3_precision_rerun.py`). The lines start with `Mention recall diagnostics` and
  `Mention precision diagnostics`. The script runs all conditions in one process, so each of these
  logs also contains the output of the conditions run after its own. Only the lines before the
  second `Loaded model` line belong to the folder. The training log of the baseline, `train_exp3_base`, was
  written before the precision output existed. Its precision in the thesis (28.20%) is the
  19,341 gold mentions of the post-pruning recall line, divided by the 68,589 spans kept after
  pruning, a number that is the same in all baseline-type logs.
* The four Experiment 5 feature runs (`train_exp5_pos`, `train_exp5_morph`, `train_exp5_combined`,
  `train_exp5_agreement`) also log `Head ambiguity` lines at every evaluation
  (`log_head_ambiguity = true`). A span is head-ambiguous when more than one of its words has its
  dependency parent outside the span, so the tie-breaking rule of Experiment 5 (closest to the
  root, then leftmost) has to choose. The lines give this share for all candidate spans, for the
  top spans kept after pruning and for the gold mentions (about 0.6% on the Czech-PDT dev set),
  and how many of them would get different features from a different choice. They are a check of
  the design only and do not affect any score; the thesis does not report them.
* `logs/error_analysis/` holds the output of `analysis/error_analysis/error_analysis.py` and
  `visualize_errors.py` for the two models of the Qualitative Error Analysis: the baseline
  (`train_mbert_czech_rr`, best checkpoint at step 99,000) and the final configuration
  (`train_final_xlmr_multilingual`, best checkpoint at step 285,000).
