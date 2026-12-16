"""Run a trained checkpoint on a raw, unlabeled CorefUD .conllu file (no gold
Entity= annotations needed) and write out a .conllu with predicted coreference
entities. Unlike evaluate.py, this does not require a pre-tensorized dev/train
split under the config's data_dir -- it tensorizes the given file on the fly.

Made to produce the prediction files for a Codabench submission (one input file per call).
Thesis: the official CRAC 2026 evaluation of the final configuration.
Run (from the repo root):
    python analysis/predict.py <config_name> <saved_suffix> <gpu_id> <input.conllu> <output.conllu>
    <saved_suffix> is the part of the checkpoint name between "model_" and ".bin".
Reads:  the checkpoint of the config and the input .conllu file.
Writes: the output .conllu file with the predicted coreference entities.
"""
import argparse
import logging
import os
import sys

# This script sits one level under the repo root but needs the core training modules,
# which only resolve if the root is on sys.path.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run import Runner

import torch

import udapi_io
import util
from preprocess import get_document
from tensorize import CorefDataProcessor, Tensorizer

logger = logging.getLogger()


def predict_file(conf, device, model, input_path, output_path):
    """Predict the clusters of every document in input_path and write them to output_path as CoNLL-U."""
    tensorizer = Tensorizer(conf)  # owns the one tokenizer instance, reused for subtokenizing below
    max_sentences = conf['max_training_sentences'] if 'max_pred_sentences' not in conf else conf['max_pred_sentences']

    udapi_docs = udapi_io.read_data(input_path)
    doc_to_prediction = {}
    for doc in udapi_docs:
        document = get_document(doc.meta['docname'], conf['language'], conf['max_segment_len'], tensorizer.tokenizer, udapi_document=doc)
        doc_key, tensor = tensorizer.tensorize_example(document, is_training=False)
        tensor_example = CorefDataProcessor.convert_to_torch_tensor(*tensor)
        # tensorize_example() always appends 3 trailing slots sized for gold clusters (empty
        # here, since this input has no Entity= to begin with); model() would misread a non-None
        # gold_mention_cluster_map as a request to compute loss, so drop them for pure inference.
        tensor_example = tensor_example[:7]
        num_sentences = tensor_example[0].shape[0]
        batch_examples = [tensor_example] if num_sentences <= max_sentences \
            else tensorizer.split_example(*tensor_example)

        predicted_clusters = []
        for j, example in enumerate(batch_examples):
            example_gpu = [d.to(device) for d in example]
            with torch.no_grad():
                _, _, _, span_starts, span_ends, antecedent_idx, antecedent_scores = model(*example_gpu)
            word_offset = tensor_example[3][:j * max_sentences].sum()
            span_starts, span_ends = (span_starts + word_offset).tolist(), (span_ends + word_offset).tolist()
            antecedent_idx, antecedent_scores = antecedent_idx.tolist(), antecedent_scores.tolist()
            tmp_clusters, _, _ = model.get_predicted_clusters(span_starts, span_ends, antecedent_idx, antecedent_scores)
            predicted_clusters.extend(tmp_clusters)

        if conf['filter_singletons']:
            predicted_clusters = util.discard_singletons(predicted_clusters)
        doc_to_prediction[doc_key] = predicted_clusters

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_path, 'wt', encoding='utf-8') as fd:
        udapi_io.write_data(udapi_io.map_to_udapi(udapi_docs, doc_to_prediction, tensorizer.stored_info['subtoken_maps']), fd)
    logger.info('Wrote %s', output_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict coreference entities for a raw CorefUD .conllu file.')
    parser.add_argument('config_name')
    parser.add_argument('saved_suffix')
    parser.add_argument('gpu_id', type=int)
    parser.add_argument('input_conllu')
    parser.add_argument('output_conllu')
    args = parser.parse_args()

    runner = Runner(args.config_name, args.gpu_id)
    model = runner.initialize_model(args.saved_suffix)
    model.to(runner.device)
    model.eval()
    predict_file(runner.config, runner.device, model, args.input_conllu, args.output_conllu)
