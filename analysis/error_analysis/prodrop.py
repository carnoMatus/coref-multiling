"""Shared helper for detecting pro-drop (empty-node) tokens as elided.

Czech is pro-drop; CorefUD reconstructs elided subjects as UD empty nodes
(decimal word IDs, e.g. 13.1) with a real surface FORM but no actual position
in the written sentence. preprocess.py inserts that reconstructed form into
the BERT token sequence exactly like any other word (see its `word = node.form`
loop over `udapi_document.nodes_and_empty`), with nothing in the .jsonlines
output distinguishing it -- so telling a real written word from a
reconstructed one requires cross-referencing the raw .conllu.

Used by: error_analysis.py, visualize_errors.py, dump_cluster_html.py (not run directly).
"""
import html

from udapi.core.document import Document


def load_empty_word_flags(conllu_path):
    """doc_key -> list[bool], one entry per WORD (not subtoken), in the same
    order preprocess.py iterates them (`nodes_and_empty`, per document)."""
    flags = {}
    current_key = None
    for tree in Document(conllu_path).trees:
        if tree.newdoc:
            current_key = tree.newdoc
            flags[current_key] = []
        for node in tree.descendants_and_empty:
            flags[current_key].append(node.is_empty())
    return flags


def span_is_elided(subtoken_map, word_flags, start, end):
    """True if every subtoken in [start, end] traces back to an empty node."""
    return all(word_flags[subtoken_map[i]] for i in range(start, end + 1))


def locate(tokenizer, tokens, text, start, end):
    """Character range of tokens[start..end] within text, the decoded form of all tokens;
    None if it can't be located. Anchored on the decoded length up to the span's end, as
    searching for a short word like "on" would also match inside other words."""
    span_text = tokenizer.convert_tokens_to_string(tokens[start:end + 1]).strip()
    char_end = len(tokenizer.convert_tokens_to_string(tokens[:end + 1]).rstrip())
    char_start = char_end - len(span_text)
    return (char_start, char_end) if text[char_start:char_end] == span_text else None


def elided_char_ranges(tokenizer, tokens, text, subtoken_map, word_flags):
    """Character ranges in text of every elided word."""
    special = set(tokenizer.all_special_tokens)
    words = {}
    for i, (token, word) in enumerate(zip(tokens, subtoken_map)):
        if word_flags[word] and token not in special:
            words.setdefault(word, []).append(i)
    ranges = [locate(tokenizer, tokens, text, ids[0], ids[-1]) for ids in words.values()]
    return [r for r in ranges if r]


def grey_html(text, start, end, elided_ranges):
    """text[start:end] as escaped HTML, with the elided parts wrapped in class="elided"."""
    out = []
    cursor = start
    for s, e in sorted(elided_ranges):
        s, e = max(s, cursor), min(e, end)
        if s < e:
            out.append(html.escape(text[cursor:s]))
            out.append(f'<span class="elided">{html.escape(text[s:e])}</span>')
            cursor = e
    out.append(html.escape(text[cursor:end]))
    return ''.join(out)
