#!/usr/bin/env python3
"""Train, trace, edit and package a small causal formatting model. See LAB.md."""

import argparse
import csv
import sys
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from struct import pack
from tempfile import mkdtemp

import numpy as np

# Keep the book tree read-only, including the chapter 33 import.
BOOK = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(BOOK / 'part-06-formats-integration-runbooks/33-glp-file-format/code'))
import glp_record_toy as glp


STAGES = ('checkpoint', 'trace', 'contrast', 'hook', 'weights', 'score', 'artifact', 'release')
COLORS = 'red blue green pink gold gray black white'.split()
OBJECTS = 'cup pen bag hat key book jar box'.split()
SPECIAL = ['<start>', '<end>', 'colon', 'equals', ':', '=']
VOCAB = SPECIAL + COLORS + OBJECTS
ID = {token: i for i, token in enumerate(VOCAB)}
SEED, WIDTH, WINDOW = 37, 24, 4
TOL = 1e-10


def examples(offsets, colors=COLORS, objects=OBJECTS):
    # Split by payload before crossing with style. Each band contains every word.
    ids = {token: i for i, token in enumerate(SPECIAL + colors + objects)}
    rows = []
    for k in offsets:
        for i, color in enumerate(colors):
            obj = objects[(i + k) % len(objects)]
            for style, mark in [('colon', ':'), ('equals', '=')]:
                tokens = ('<start>', color, obj, style, mark, color, obj, '<end>')
                rows.append([ids[token] for token in tokens])
    return np.array(rows)


def windows(rows):
    # Each of four response labels is preceded by exactly four visible tokens.
    chunks = np.lib.stride_tricks.sliding_window_view(rows, WINDOW + 1, axis=1)
    return chunks.reshape(-1, WINDOW + 1)


def text(ids, vocab=VOCAB):
    return ' '.join(vocab[i] for i in ids)


@dataclass
class Model:
    embedding: np.ndarray
    context: np.ndarray
    head: np.ndarray


@dataclass
class Edit:
    direction: np.ndarray
    alpha: float
    site: str = glp.HOOK

    def project(self, rows):
        return rows - np.outer(self.alpha * (rows @ self.direction), self.direction)


@dataclass
class Trace:
    carry: np.ndarray
    write: np.ndarray
    head_input: np.ndarray
    logits: np.ndarray


def forward(model, tokens, edit=None, *, observe=False):
    embedded = model.embedding[tokens]
    carry = embedded[:, -1]
    write = np.tanh(embedded.reshape(len(tokens), -1) @ model.context)
    if edit is None:
        h = carry + write
    elif edit.site == glp.HOOK:
        h = edit.project(carry + write)
    elif edit.site == 'ffn_out_pre_residual':
        h = carry + edit.project(write)
    else:
        raise ValueError(f'unsupported site: {edit.site}')
    logits = h @ model.head
    return Trace(carry, write, h, logits) if observe else logits


def train(rows, vocab_size, seed):
    rng = np.random.default_rng(seed)
    shapes = [(vocab_size, WIDTH), (WINDOW * WIDTH, WIDTH), (WIDTH, vocab_size)]
    params = [rng.normal(0, 0.15, shape) for shape in shapes]
    model = Model(*params)
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    samples = windows(rows)
    x, target = samples[:, :-1], samples[:, -1]
    batch = np.arange(len(x))
    for step in range(1, 151):
        t = forward(model, x, observe=True)
        prob = np.exp(t.logits - t.logits.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        if step in (1, 150):
            print(f'step {step:3}: response cross-entropy {float(-np.log(prob[batch, target]).mean()):.6f} nats/token')
        # Backpropagate through both paths into the shared token embeddings.
        prob[batch, target] -= 1
        dz = prob / len(x)
        dh = dz @ model.head.T
        du = dh * (1 - t.write**2)
        de = (du @ model.context.T).reshape(len(x), WINDOW, WIDTH)
        de[:, -1] += dh
        grad_embedding = np.zeros_like(model.embedding)
        np.add.at(grad_embedding, x, de)
        grad_context = model.embedding[x].reshape(len(x), -1).T @ du
        grads = [grad_embedding, grad_context, t.head_input.T @ dz]
        # Full-batch Adam, with bias correction.
        for p, g, m, v in zip(params, grads, first, second):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g**2
            p -= 0.025 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    return model


def checkpoint(folder, rows, vocab=VOCAB, seed=SEED):
    path = folder / 'base.npz'
    np.savez(path, vocab=vocab, **vars(train(rows, len(vocab), seed)))
    with np.load(path, allow_pickle=False) as archive:
        if archive['vocab'].tolist() != vocab:
            raise ValueError('token order mismatch')
        model = Model(archive['embedding'], archive['context'], archive['head'])
    pin = ('field-format', sha256(path.read_bytes()).hexdigest())
    print('base.npz SHA-256:', pin[1])
    for name, p in vars(model).items():
        print(f'{name:10} {p.shape} {p.dtype} {p.size} parameters')
    return model, pin


def trace_prompt(model, prompt):
    print('prompt:', text(prompt), prompt)
    x = prompt[None, :]
    for step in range(4):
        t = forward(model, x, observe=True)
        scores = t.logits[0]
        winner, other = scores.argsort()[-2:][::-1]
        print(f'{step + WINDOW}: {text(x[0])} -> {VOCAB[winner]} ({winner}) '
              f'{scores[winner]:.4f} vs {VOCAB[other]} {scores[other]:.4f}')
        if step == 0:
            for name in ('carry', 'write', 'head_input'):
                print(f'  {name}[:4] = {getattr(t, name)[0, :4]}')
        x = np.append(x[:, 1:], [[winner]], axis=1)
        if winner == ID['<end>']:
            break


def fit(model, pairs):
    rows = forward(model, pairs[:, :WINDOW], observe=True).head_input
    differences = rows[::2] - rows[1::2]
    mean = differences.mean(axis=0)
    # Round once to the actual F32 payload before any intervention.
    d = (mean / np.linalg.norm(mean)).astype('<f4').astype(float)
    print(f'{len(differences)} matched pairs; mean difference norm {np.linalg.norm(mean):.6f}')
    print(f'd[:4] = {d[:4]}, squared norm = {d @ d:.10f}')
    print('mean h.d, colon / equals:', (rows[::2] @ d).mean(), (rows[1::2] @ d).mean())
    return d


def max_error(x, y):
    return float(np.max(np.abs(x - y)))


def check_hook(model, x, edit, unrelated, selected):
    stock = forward(model, x)
    passive = forward(model, x, observe=True)
    zero = forward(model, x, replace(edit, alpha=0.0), observe=True)
    live = forward(model, x, edit, observe=True)
    wrong = forward(model, x, replace(edit, site='ffn_out_pre_residual'), observe=True)
    control = forward(model, x, unrelated, observe=True)
    d = edit.direction
    # Predict the changes independently from the stock row and the head weights.
    coeff = passive.head_input @ d
    dh = -edit.alpha * coeff[:, None] * d
    dz = -edit.alpha * coeff[:, None] * (d @ model.head)
    for name, t in [('passive', passive), ('armed zero', zero), ('write only', wrong),
                    ('post-layer', live), ('unrelated', control)]:
        margin = t.logits[0, ID[':']] - t.logits[0, ID['=']]
        print(f'{name:10} first head input.d={t.head_input[0] @ d:+.5f}  logit(:)-logit(=)={margin:+.5f}')
    row_err = max_error(live.head_input - passive.head_input, dh)
    logit_err = max_error(live.logits - stock, dz)
    wrong_err = max_error(wrong.head_input - passive.head_input, dh)
    print(f'{len(x)} fixed prefixes: max residual error {row_err:.3g}, logits {logit_err:.3g}, wrong site {wrong_err:.3g}')
    if not np.array_equal(passive.logits, stock):
        raise ValueError('passive observation changed stock logits')
    if not (np.array_equal(zero.head_input, passive.head_input) and np.array_equal(zero.logits, stock)):
        raise ValueError('armed zero changed the passive trace')
    if not (max(row_err, logit_err) <= TOL and wrong_err > TOL):
        raise ValueError('consumer check failed to isolate the post-layer site')
    print('passive and armed zero: identical stock logits')
    h = passive.head_input[selected]
    for name, t in [('live', live), ('unrelated', control)]:
        displacement = np.linalg.norm(t.head_input[selected] - h, axis=1)
        relative = displacement / np.linalg.norm(h, axis=1)
        if not np.all(relative > 0):
            raise ValueError(f'{name}: missing displacement on a selected prefix')
        print(f'{name}: {len(h)} selected reference rows, mean |change| {displacement.mean():.5f}, '
              f'mean |change|/|row| {relative.mean():.5f}')
    return passive, live


def decode(model, prompts, edit=None, *, after_first=None, observe=False):
    # Keep the batch shape even on early EOS. Ignore padding lanes after a stop.
    result = np.full((len(prompts), 4), -1)
    active = np.ones(len(prompts), dtype=bool)
    x = prompts
    for step in range(result.shape[1]):
        out = forward(model, x, edit, observe=observe)
        token = (out.logits if observe else out).argmax(axis=1)
        result[active, step] = token[active]
        active &= token != ID['<end>']
        if step + 1 == result.shape[1] or not active.any():
            break
        x = np.column_stack((x[:, 1:], token))
        if step == 0 and after_first is not None:
            model, edit = after_first, None
    return result


def route(model, prompts, scope, edit=None, *, folded=None, observe=True):
    # The same partition, in the same order, for stock and every comparison.
    selected = prompts[:, -1] == ID['colon'] if scope != 'all' else np.ones(len(prompts), dtype=bool)
    answers = np.empty((len(prompts), 4), dtype=int)
    after_first = model if scope == 'mark' else None
    answers[selected] = decode(folded or model, prompts[selected], edit, after_first=after_first, observe=observe)
    if not selected.all():
        answers[~selected] = decode(model, prompts[~selected], observe=observe)
    return answers


def inspect_copy_error(folder, model, edit, rows, live):
    # First bad copy per prompt. A missing prediction has no rival logit.
    with (folder / 'replay.tsv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(['prompt', 'slot', 'prefix_source', 'operation', 'prefix', 'expected', 'actual', 'margin'])
        for row, answer in zip(rows, live):
            gold = row[WINDOW:]
            bad = np.flatnonzero(answer[1:3] != gold[1:3])
            if not len(bad):
                continue
            step = bad[0] + 1
            expected, actual = gold[step], answer[step]
            prompt = text(row[:WINDOW])
            if actual < 0:
                print('copy missing after early stop:', prompt)
                continue
            print(f'first copy error: {prompt}; logit({VOCAB[expected]}) - logit({VOCAB[actual]})')
            for source, previous in [('reference', gold), ('live', answer)]:
                prefix = np.concatenate((row[step:WINDOW], previous[:step]))
                margins = []
                for name, op in [('stock', None), ('edited', edit)]:
                    z = forward(model, prefix[None, :], op)[0]
                    margin = float(z[expected] - z[actual])
                    margins.append(margin)
                    writer.writerow([prompt, step + 1, source, name, text(prefix),
                                     VOCAB[expected], VOCAB[actual], margin])
                print(f'  {text(prefix)}: stock {margins[0]:+.5f}, edited {margins[1]:+.5f}')


def score(folder, rows, arms, vocab=VOCAB):
    gold = rows[:, WINDOW:]
    target = rows[:, WINDOW - 1] == ID['colon']
    protected = ~target
    print('arm          target =   protected exact   copies   EOS at 4')
    for name, out in arms.items():
        changed = (out[target, 0] == ID['=']).sum()
        kept = (out[protected] == gold[protected]).all(axis=1).sum()
        copied = (out[:, 1:3] == gold[:, 1:3]).all(axis=1).sum()
        ended = (out[:, 3] == ID['<end>']).sum()
        print(f'{name:12} {changed}/{target.sum()}      {kept}/{protected.sum()}              {copied}/{len(rows)}    {ended}/{len(rows)}')
    with (folder / 'pairs.tsv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(['prompt', 'original reference', *arms])
        for i, row in enumerate(rows):
            writer.writerow([text(row[:WINDOW], vocab), text(gold[i], vocab),
                             *(text(a[i][a[i] >= 0], vocab) for a in arms.values())])
    return {'stock matches original task': np.array_equal(arms['stock'], gold),
            'all targets start with =': np.all(arms['live'][target, 0] == ID['=']),
            'all copies and stops intact': np.array_equal(arms['live'][:, 1:], gold[:, 1:]),
            'all protected answers exact': np.array_equal(arms['live'][protected], gold[protected])}


def serialize(path, pin, edit):
    payload = edit.direction.astype('<f4').tobytes()
    metadata = [
        ('general.architecture', glp.STRING, 'controlvector'),
        ('general.alignment', glp.UINT32, 32),
        ('general.base_model.count', glp.UINT32, 1),
        ('general.base_model.0.name', glp.STRING, pin[0]),
        ('general.base_model.0.version', glp.STRING, pin[1]),
        ('glp.spec_version', glp.UINT32, 1),
        ('glp.mode', glp.STRING, 'project'),
        ('glp.hook_point', glp.STRING, edit.site),
        ('glp.alpha_default', glp.FLOAT32, edit.alpha),
        ('glp.layer_ids_zero_based', glp.STRING, '0'),
        ('glp.content_sha256', glp.STRING, sha256(payload).hexdigest()),
    ]
    directory = bytearray(b'GGUF' + pack('<IQQ', 3, 1, len(metadata)))
    for key, tag, value in metadata:
        directory += glp.string(key) + pack('<I', tag)
        directory += glp.string(value) if tag == glp.STRING else pack('<I' if tag == glp.UINT32 else '<f', value)
    # Explicit layer-zero opt-in: this adapter can reach the sole block's output.
    directory += glp.string('direction.0') + pack('<IQIQ', 1, len(edit.direction), glp.F32, 0)
    path.write_bytes(glp.padded(directory, 32) + glp.padded(payload, 32))


def reload_edit(folder, pin, edit, model):
    path = folder / 'format.gguf'
    serialize(path, pin, edit)
    raw = path.read_bytes()
    metadata, tensor, _ = glp.inspect(raw)
    binding = dict(loaded_base=pin, width=model.head.shape[0], depth=1)
    plan = glp.resolve(metadata, tensor, **binding)
    bypass = glp.resolve(metadata, tensor, override=0.0, **binding)
    if bypass is not None:
        raise ValueError('GLP zero override installed an edit plan')
    print(f'{tensor.name} F32[{tensor.width}] at byte {tensor.start}, {plan.hook}, alpha={plan.strength}')
    print('file SHA-256:', sha256(raw).hexdigest())
    print('payload SHA-256:', plan.content_id)
    corrupt = bytearray(raw)
    corrupt[tensor.start] ^= 1
    bad_meta, bad_row, _ = glp.inspect(corrupt)
    try:
        glp.resolve(bad_meta, bad_row, **binding)
    except ValueError as exc:
        if str(exc) != 'GLP: payload identity mismatch':
            raise
        print('one-bit negative control:', exc)
    else:
        raise ValueError('accepted changed payload')
    return Edit(np.array(plan.direction), plan.strength, plan.hook), bypass


def holdout(folder):
    # Fixed before inspection: 60 train, 20 fit, 20 test payloads. No policy search.
    colors = 'teal lilac ivory navy lime coral amber plum mint cyan'.split()
    objects = 'mug ring lamp clock bowl card coin rope sock drum'.split()
    vocab = SPECIAL + colors + objects
    print('separate vocabulary, seed 38, scope mark')
    model, _ = checkpoint(folder, examples(range(6), colors, objects), vocab, seed=38)
    edit = Edit(fit(model, examples(range(6, 8), colors, objects)), 2.0)
    test = examples(range(8, 10), colors, objects)
    prompts = test[:, :WINDOW]
    arms = {'stock': route(model, prompts, 'mark', observe=False),
            'live': route(model, prompts, 'mark', edit)}
    gates = score(folder, test, arms, vocab)
    print('HOLDOUT', 'PASS' if all(gates.values()) else 'FAIL', 'mark')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through', choices=STAGES)
    parser.add_argument('--scope', choices=('all', 'colon', 'mark'),
                        help='all requests (default), colon requests, or only their delimiter prediction')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--produce', type=Path, metavar='NEW_DIR', help='export a complete run for field_consumer.py')
    mode.add_argument('--holdout', action='store_true', help='separate ten-color experiment with fixed mark policy')
    args = parser.parse_args()
    if args.holdout and (args.through or args.scope):
        parser.error('--holdout runs only the fixed experiment')
    args.through = args.through or 'release'
    args.scope = args.scope or 'all'
    if args.produce:
        if args.through != 'release':
            parser.error('--produce requires the complete run')
        folder = args.produce
        try:
            folder.mkdir()
        except OSError as exc:
            parser.error(f'cannot create new output directory: {exc}')
    else:
        folder = Path(mkdtemp(prefix='field-lab-'))
    print(f'output: {folder}')
    if args.holdout:
        return holdout(folder)
    print(f'NumPy {np.__version__}, seed {SEED}, scope {args.scope}')
    train_rows, pairs, test = examples(range(4)), examples(range(4, 6)), examples(range(6, 8))
    model, pin = checkpoint(folder, train_rows)
    if args.through == 'checkpoint':
        return
    trace_prompt(model, test[0, :WINDOW])
    if args.through == 'trace':
        return
    edit = Edit(fit(model, pairs), 2.0)
    if args.through == 'contrast':
        return
    x = windows(test)[:, :-1]
    axis = np.random.default_rng(903).normal(size=WIDTH)
    unrelated = replace(edit, direction=(axis / np.linalg.norm(axis)).astype('<f4').astype(float))
    selected = np.ones((len(test), 4), dtype=bool)
    if args.scope != 'all':
        selected[test[:, WINDOW - 1] != ID['colon']] = False
    if args.scope == 'mark':
        selected[:, 1:] = False
    passive, live = check_hook(model, x, edit, unrelated, selected.ravel())
    if args.through == 'hook':
        return
    d = edit.direction
    baked = replace(model, head=model.head - edit.alpha * np.outer(d, d @ model.head))
    error = max_error(forward(baked, x), live.logits)
    print(f'folded head vs live: max absolute logit difference {error:.3g}')
    if not error <= TOL:
        raise ValueError('folded head disagrees with live projection')
    if args.through == 'weights':
        return
    prompts = test[:, :WINDOW]

    def run(operation=None, **kwargs):
        return route(model, prompts, args.scope, operation, **kwargs)

    arms = {'stock': run(observe=False), 'passive': run(), 'zero': run(replace(edit, alpha=0.0)),
            'write only': run(replace(edit, site='ffn_out_pre_residual')),
            'unrelated': run(unrelated), 'live': run(edit), 'folded': run(folded=baked)}
    gates = score(folder, test, arms)
    inspect_copy_error(folder, model, edit, test, arms['live'])
    if not (np.array_equal(arms['stock'], arms['passive']) and np.array_equal(arms['stock'], arms['zero'])
            and np.array_equal(arms['live'], arms['folded'])):
        raise ValueError('decoded control mismatch')
    if args.through == 'score':
        return
    loaded, bypass = reload_edit(folder, pin, edit, model)
    if not (np.array_equal(forward(model, x, bypass), passive.logits)
            and np.array_equal(run(bypass, observe=False), arms['stock'])):
        raise ValueError('GLP zero bypass changed the stock route')
    print('GLP zero override: no plan, identical stock logits and answers')
    if not (np.array_equal(forward(model, x, loaded), live.logits)
            and np.array_equal(run(loaded), arms['live'])):
        raise ValueError('reloaded plan changed logits or answers')
    print('reloaded plan: identical fixed-prefix logits and routed answers')
    if args.through == 'artifact':
        return
    if args.produce:
        np.savez(folder / 'reference.npz', scope=args.scope, prefixes=x,
                 stock_input=passive.head_input, stock_logits=passive.logits,
                 edited_input=live.head_input, edited_logits=live.logits)
        print('exported fixed-prefix reference and routed pairs for field_consumer.py')
    for label, ok in gates.items():
        print('PASS' if ok else 'FAIL', label)
    print('RELEASE FOR LAB SCOPE' if all(gates.values()) else 'HOLD', args.scope)


if __name__ == '__main__':
    main()
