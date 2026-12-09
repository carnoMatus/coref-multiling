"""Re-run inference-only evaluation on experiment 3's best checkpoints to print the
per-condition mention-precision diagnostics (candidate-stage and post-pruning-stage
hit rates) that run.py's evaluate() did not yet log when those runs originally trained.
official=False skips the slow external CorefUD scorer, so the MUC/B3/CEAFe/CoNLL scores
already known from the original runs are untouched; this only adds the extra logging.

Thesis: Experiment 3 results, the post-pruning recall and precision columns.
Run (from the repo root): python analysis/exp3_precision_rerun.py <gpu_id>
Reads:  the Experiment 3 checkpoints listed in CONDITIONS (not included in the
        repository) and the dev data of each config.
Writes: nothing; the diagnostics are printed to the console.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run import Runner

# (config_name, best checkpoint suffix) for each experiment 3 condition, recovered from
# that condition's own training log at its "**********Best model evaluation**********" marker.
CONDITIONS = [
    ("train_exp3_base", "Aug23_11-28-31_108000"),
    ("train_exp3_width_small", "Aug24_16-01-21_49000"),
    ("train_exp3_width_extended", "Aug25_13-14-25_119000"),
    ("train_exp3_pruning_tight", "Aug27_13-40-02_119000"),
    ("train_exp3_pruning_loose", "Aug28_00-10-24_120000"),
    ("train_exp3_context_small", "Sep03_00-26-48_114000"),
    ("train_exp3_context_extended", "Sep03_14-22-08_122000"),
    ("train_exp3_context_wide", "Sep04_16-47-58_113000"),
]


def main(gpu_id):
    """Print the mention recall and precision diagnostics of every Experiment 3 condition."""
    for config_name, suffix in CONDITIONS:
        print(f"\n=== {config_name} (checkpoint {suffix}) ===")
        runner = Runner(config_name, gpu_id)
        model = runner.initialize_model(suffix)
        examples_train, examples_dev = runner.data.get_tensor_examples()
        stored_info = runner.data.get_stored_info()
        # official=False skips the slow external CorefUD scorer -- MUC/B3/CEAFe/CoNLL
        # are already known from the original runs and unaffected by this logging-only
        # change. The new mention precision diagnostics print regardless.
        runner.evaluate(model, examples_dev, stored_info, 0, official=False,
                         conll_path=runner.config["conll_eval_path"])


if __name__ == "__main__":
    main(int(sys.argv[1]))
