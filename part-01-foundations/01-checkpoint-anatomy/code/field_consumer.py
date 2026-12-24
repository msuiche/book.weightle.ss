#!/usr/bin/env python3
"""Read one frozen field-lab export. Only the lab's single-layer GLP profile is supported."""

import argparse
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import calcsize, unpack
from zipfile import BadZipFile

import numpy as np


VOCAB = ('<start> <end> colon equals : = red blue green pink gold gray black white '
         'cup pen bag hat key book jar box').split()
TOL = 1e-10


def read_plan(raw, base_digest):
    """Parse only the emitted GGUF v3 directory; reject unknown or duplicate fields."""
    f = BytesIO(raw)

    def number(fmt):
        n = calcsize('<' + fmt)
        buf = f.read(n)
        if len(buf) != n:
            raise ValueError('truncated directory')
        return unpack('<' + fmt, buf)[0]

    def string():
        size = number('Q')
        if size > len(raw) - f.tell():
            raise ValueError('truncated string')
        return f.read(size).decode('ascii')

    # GGUF metadata: 4 is UINT32, 6 FLOAT32 and 8 STRING. The tensor uses ggml type 0.
    fields = {
        'general.architecture': (8, 'controlvector'), 'general.alignment': (4, 32),
        'general.base_model.count': (4, 1), 'general.base_model.0.name': (8, 'field-format'),
        'general.base_model.0.version': (8, base_digest), 'glp.spec_version': (4, 1),
        'glp.mode': (8, 'project'), 'glp.hook_point': (8, 'residual_stream_post_layer'),
        'glp.alpha_default': (6, 2.0), 'glp.layer_ids_zero_based': (8, '0'),
        'glp.content_sha256': (8, None),
    }
    if f.read(4) != b'GGUF' or (number('I'), number('Q'), number('Q')) != (3, 1, len(fields)):
        raise ValueError('expected single-tensor field GGUF v3')
    values = {}
    for _ in range(len(fields)):
        key = string()
        if key not in fields or key in values:
            raise ValueError('unexpected or duplicate key: ' + key)
        tag, expected = fields[key]
        if number('I') != tag:
            raise ValueError('wrong type: ' + key)
        value = string() if tag == 8 else number('I' if tag == 4 else 'f')
        if expected is not None and value != expected:
            raise ValueError('mismatch: ' + key)
        values[key] = value
    if string() != 'direction.0' or (number('I'), number('Q'), number('I'), number('Q')) != (1, 24, 0, 0):
        raise ValueError('expected direction.0 F32[24] at relative offset 0')
    padding = -f.tell() % values['general.alignment']
    if f.read(padding) != bytes(padding) or len(raw) - f.tell() != 96:
        raise ValueError('wrong padding or payload extent')
    payload = f.read()
    if sha256(payload).hexdigest() != values['glp.content_sha256']:
        raise ValueError('payload digest mismatch')
    d = np.frombuffer(payload, dtype='<f4').astype(float)
    if not abs(d @ d - 1) <= 1e-6:
        raise ValueError('expected finite unit direction')
    return values['glp.alpha_default'], d


def reject(raw, pin, reason):
    try:
        read_plan(raw, pin)
    except ValueError as exc:
        if str(exc) != reason:
            raise
        print('rejected:', exc)
    else:
        raise ValueError('negative control accepted: ' + reason)


def checkpoint(raw):
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        if archive['vocab'].tolist() != VOCAB:
            raise ValueError('wrong token IDs')
        weights = []
        for key, shape in [('embedding', (22, 24)), ('context', (96, 24)), ('head', (24, 22))]:
            w = archive[key]
            if w.shape != shape or w.dtype != np.float64 or not np.isfinite(w).all():
                raise ValueError('invalid checkpoint array: ' + key)
            weights.append(w)
    return weights


def inputs(weights, ids):
    # Four position-specific products instead of concatenating the embeddings.
    embedding, context, _ = weights
    pre = np.einsum('bpi,pij->bj', embedding[ids], context.reshape(4, 24, 24))
    return embedding[ids[:, -1]], np.tanh(pre)


def check_numeric(folder, weights, matrix, rows):
    prefixes = np.array([row[t:t + 4] for row in rows for t in range(4)])
    carry, write = inputs(weights, prefixes)
    stock = carry + write
    edited = stock @ matrix
    with np.load(folder / 'reference.npz', allow_pickle=False) as ref:
        scope = ref['scope'].item()
        if scope not in ('all', 'colon', 'mark') or not np.array_equal(prefixes, ref['prefixes']):
            raise ValueError('unexpected policy or prefix order')
        for name, h in [('stock', stock), ('edited', edited)]:
            for key, actual in [('input', h), ('logits', h @ weights[2])]:
                expected = ref[name + '_' + key]
                if actual.shape != expected.shape or expected.dtype != np.float64:
                    raise ValueError(f'wrong {name} {key} reference')
                error = np.max(np.abs(actual - expected))
                print(f'{len(prefixes)} fixed prefixes: {name} {key} max error {error:.3g}')
                if not error <= TOL:
                    raise ValueError(f'{name} {key} mismatch')
        # Deliberately transform the write before the residual addition.
        wrong = np.max(np.abs(carry + write @ matrix - ref['edited_input']))
        if not wrong > TOL:
            raise ValueError('wrong site escaped the consumer check')
        print(f'rejected: write-only site, head input error {wrong:.5f}')
    return scope


def decode(weights, prompts, matrix, scope):
    # Same batch sizes for both arms; delimiters and stops come from the model.
    groups = [np.arange(len(prompts))] if scope == 'all' else [np.flatnonzero(prompts[:, 3] == s) for s in (2, 3)]
    answers = [[] for _ in prompts]
    for group in groups:
        window = prompts[group]
        selected = scope == 'all' or window[0, 3] == 2
        for t in range(4):
            carry, write = inputs(weights, window)
            h = carry + write
            if matrix is not None and selected and (scope != 'mark' or t == 0):
                h = h @ matrix
            winners = (h @ weights[2]).argmax(axis=1)
            for i, token in zip(group, winners):
                if not answers[i] or answers[i][-1] != 1:
                    answers[i].append(int(token))
            window[:, :-1] = window[:, 1:]
            window[:, -1] = winners
    return answers


def check_behavior(folder, weights, matrix, rows, scope):
    def render(ids):
        return ' '.join(VOCAB[i] for i in ids)

    prompts = np.array(rows)[:, :4]
    stock = decode(weights, prompts, None, scope)
    live = decode(weights, prompts, matrix, scope)
    with (folder / 'pairs.tsv').open(encoding='utf-8', newline='') as f:
        ledger = list(csv.DictReader(f, delimiter='\t'))
    by_prompt = {entry['prompt']: entry for entry in ledger}
    if len(by_prompt) != len(ledger) or set(by_prompt) != set(map(render, prompts)):
        raise ValueError('missing, duplicate or unexpected prompt')
    targets = kept = copies = stops = original = 0
    for row, before, after in zip(rows, stock, live):
        prompt, gold = render(row[:4]), row[4:]
        entry = by_prompt[prompt]
        if (entry['original reference'], entry['stock'], entry['live']) != (render(gold), render(before), render(after)):
            raise ValueError('answer mismatch: ' + prompt)
        original += before == gold
        targets += row[3] == 2 and after[0] == 5
        kept += row[3] == 3 and after == gold
        copies += after[1:3] == gold[1:3]
        stops += len(after) == 4 and after[-1] == 1
    print(f'{scope}: 32 prompt keys agree; stock {original}/32, targets {targets}/16, '
          f'protected {kept}/16, copies {copies}/32, stops {stops}/32')


def consume(folder):
    base = (folder / 'base.npz').read_bytes()
    raw = (folder / 'format.gguf').read_bytes()
    pin = sha256(base).hexdigest()
    print('base.npz SHA-256:', pin)
    print('format.gguf SHA-256:', sha256(raw).hexdigest())
    alpha, d = read_plan(raw, pin)
    reject(raw, sha256(base + b'\0').hexdigest(), 'mismatch: general.base_model.0.version')
    reject(raw[:-1] + bytes([raw[-1] ^ 1]), pin, 'payload digest mismatch')
    weights = checkpoint(base)
    # Build the whole linear map, independent of the producer's per-row subtraction.
    matrix = np.eye(24) - alpha * np.outer(d, d)
    rows = []
    for offset in (6, 7):
        for color in range(6, 14):
            obj = 14 + (color - 6 + offset) % 8
            for style in (2, 3):
                rows.append([0, color, obj, style, style + 2, color, obj, 1])
    scope = check_numeric(folder, weights, matrix, rows)
    check_behavior(folder, weights, matrix, rows, scope)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='unchanged output directory from field_lab.py --produce')
    args = parser.parse_args()
    try:
        consume(args.folder)
    except (ValueError, OSError, KeyError, BadZipFile, EOFError) as exc:
        parser.exit(1, f'rejected export: {exc}\n')
