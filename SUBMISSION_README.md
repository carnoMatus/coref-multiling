# Span-Based Coreference Resolution for the Czech Language

Source code of the thesis. This archive contains **only the code written for the thesis**.
It builds on an existing system, so it does not run on its own; see
[Rebuilding the project](#rebuilding-the-project).

## Origin of the code

The baseline system is [ondfa/coref-multiling](https://github.com/ondfa/coref-multiling)
(Pražák et al., *Multilingual Coreference Resolution with Harmonized Annotations*, RANLP 2021),
which is itself based on [lxucs/coref-hoi](https://github.com/lxucs/coref-hoi) (Xu and Choi,
EMNLP 2020). It is distributed under the Apache License 2.0.

## Contents

| File | Content |
|---|---|
| `changes.patch` | All changes to files of the baseline system |
| `ling_features.py` | New module: linguistic features of Experiment 5 |
| `analysis/` | New scripts for the experiment analyses and the error analysis, see `analysis/README.md` |

`changes.patch` is a standard Git patch. Lines starting with `+` were added, lines starting
with `-` were removed or replaced, and the remaining lines are unchanged code of the baseline
system, included to locate the change.

| Patched file | What changed |
|---|---|
| `experiments.conf` | New options (off by default) and the configurations of all experiments |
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

* Python 3 with `torch`, `transformers`, `numpy`, `scipy`, `pyhocon`, `udapi`, `tensorflow`
  and `tensorboard`. The `requirements.txt` of the baseline system is out of date.
* The official scorer, cloned into the project root:
  `git clone https://github.com/ufal/corefud-scorer`
* [CorefUD 1.4](https://hdl.handle.net/11234/1-6108). The data and the trained models are not
  included.

## Configurations and the thesis

Which configuration in `experiments.conf` produced which row of the thesis tables.

**Baseline.** The baseline reported in the thesis is the mean of five runs of the baseline
setup, the one in `train_exp2_czech_pdt`. The "Baseline" rows of the result tables refer to it.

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
`joined-dev.conllu` is the Czech-PDT dev file. `joined-train.conllu` is a concatenation of
CorefUD 1.4 train files:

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
