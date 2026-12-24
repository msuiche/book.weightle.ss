# 7. Hook Sites: What Does the Next Instruction Read?

You want the next normalization to read `[3, 3]`. You stop at the
decoder return, replace `hidden_states` with `[3, 3]` and resume.
The normalization reads `[7, 4]`. Where did the extra `[4, 1]` come from?

[Chapter 2](../../part-01-foundations/02-residual-stream-and-writers/README.md)
showed two ways to return the same state. Here the next kernel first adds
a saved base of `[4, 1]` to whatever you put in `hidden_states`. To get
`[3, 3]`, leave the base alone and write `[−1, 2]` into the pending
update. On [Muse Glimmer](../../appendices/d-artifact-result-catalog/README.md#d8-muse-glimmer)
the layer has already done the addition. Writing `[−1, 2]` there
would pass that value straight through.

A **hook** is the point in execution where an instrument observes or
changes a value. Before installing one, name the operation that produced
the value and the first operation that will read it. A layer number and
a tensor width can be identical on opposite sides of an addition.

## Four worked hook contracts

![NemoChonk learned read, Muse completed output, Inkling normalized MLP input, and DeepSeek fold plus attention writer.](../../figures/05-hook-site-comparison.svg)

*Figure 7.1. In each row, substitute the highlighted tensor for $h$ in the equation. The matrices describe what happens to that tensor, not where to find it. Each row shows one adapter, not every way of serving the model.*

| If execution stops here… | Follow this edge | Check before continuing |
|---|---|---|
| [NemoChonk Nano](../../part-03-model-families/21-nemochonk/README.md) | A post-write learned read enters RMSNorm | Which reader was captured, which readers execute, and which block owns the write? |
| [Muse Glimmer 1.5](../../part-03-model-families/22-muse-glimmer/README.md) | The layer returns its completed hidden tensor | Did the addition already run? |
| [Inkling 2 Small](../../part-03-model-families/14-inkling-hy4/README.md#inkling-2-small) | A normalized block mixture enters the MLP | Is this the MLP’s input or the attention path’s mixture? |
| [DeepSeek V4.1](../../part-03-model-families/10-deepseek-v4-v41/README.md#the-fold-and-its-companion) | A deferred write joins four copies; a separate attention writer also runs | Which layer owns the write, and which site did the artifact specify? |

These four examples show distinct tensor boundaries. Use the
[model hook index](../../appendices/a-architecture-reference/README.md#a6-model-hook-points)
when opening a trace from another checkpoint or adapter. The index keeps
capture and apply separate, and records what the evidence reaches: a
captured value, an implemented edge, or an executed intervention on a
named path. For example, Gemma's completed text row, Qwen Flash-Next's
delayed combine and Nanbeige's visit-specific return need different
coordinates even when a Python API calls all three `hidden_states`.

### A writer is a branch

An attention output projection turns all query-head results into one residual
writer. An FFN down projection turns intermediate channels into another. An
instrument on either writer sees only that contribution, not the existing
state. For a one-feature model with carried state `5`, attention update `2`
and FFN update `3`, zeroing the FFN writer leaves `7`; zeroing the completed
residual leaves `0`. The intervention can touch either number with the same
one-element array. If a direction was measured on the sum and applied to a
writer, the result is transfer between sites. Record it as such, even when
the behavior changes in the expected direction.

The [DeepSeek V4 Flash 0731 shape probe](../../part-03-model-families/10-deepseek-v4-v41/README.md#the-pending-write)
ran real fold kernels with constructed attention and FFN values. The
width-4,096 row supplied by the FFN was folded into four persistent copies on
consumer entry. Replaying that fold locally recovered a 4,096-wide copy
mean by reducing the copy axis. It did not give the pending FFN tensor new
semantics. Check the pending operands and the final flush. A claim about
intermediate calls can be true while the last layer bypasses the tap.

### Keep the two V4.1 sites separate

In the [vLLM 0.35 adapter](https://github.com/msuiche/weightless/pull/45),
`mhc.post` completes the FFN write from the
preceding layer, then Engram (where enabled) and the next mHC read obtain
their values from the resulting stack. The adapter's first edit is computed
on the mean across copies and broadcast back to the copies. In exact
arithmetic that operation leaves the difference between any two copies
unchanged. The attention output projection is a distinct writer on a
different edge. A scale or direction stack shared by both does not imply
the same row, same integer label, or same lifetime. Compare an armed
trace of the two sites to one where only a fold consumer exists. An
auxiliary tap for the draft model can also cache a stale pre-edit value;
check that the drafter reads the intended state, not just that target
decoding produced text.

**Source inspection.** Figure 7.1 shows the later two-site design.
The [December 14 patch](../../part-03-model-families/10-deepseek-v4-v41/README.md#what-the-1214-evidence-establishes)
lacked the attention wrapper. I can't recover the active hooks or
loaded direction bytes from the [1214 scores](../../appendices/d-artifact-result-catalog/README.md#d5-which-1214-file-ran).

## Fused add-and-norm write-back

The [Nemotron serving adapter](https://github.com/msuiche/weightless/blob/5d76c03d217db3669da1f19a22fdc469309442af/plugins/vllm/weightless_steer/archs/nemotron_h.py)
intervenes in the model loop after each local layer. At global index
`start_layer + idx` the layer returns `hidden_states` and `residual`.
The common helper reconstructs `h = hidden_states + residual`, computes a
desired `h'`, and returns `h' - residual` in the original update slot.
The residual object is still the same base. At a pipeline boundary
[the next stage](../../part-03-model-families/20-nemotron/README.md)
must receive both fields. A subsequent fused normalization or the final
`norm_f(hidden_states, residual)` adds that base once.

Predict three outcomes using a base `[4,1]` and a desired complete row
`[3,3]`. Correct write-back is `[−1,2]`; the next add recovers `[3,3]`.
Returning `[3,3]` in the update slot gives `[7,4]`. Replacing only the base
with `[3,3]` while retaining `[−1,2]` gives `[2,5]`. The normalization makes
these three values harder to compare in logs, so instrument the addition
or use an equivalent reconstruction before comparing normalized outputs.

These identities are for exact arithmetic. In BF16, `256 + 1` rounds to
`256` under round-to-nearest-even. Reconstructing and subtracting `256`
does not recover a stored writer of `1`. Some fused add-and-norm paths use
different internal precision than a two-kernel Python reconstruction.
An explicit bypass when disabled is stronger evidence than relying on
`h' = h` in algebra. [Chapter 3](../../part-01-foundations/03-measurement-without-distortion/README.md#capture-an-operation-not-a-python-callback)
explains why the actual kernel belongs in the no-op test.

On [NemoChonk](https://github.com/vllm-project/vllm/blob/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia/wide_residual.py)
a fused read can produce both a normalized float row and an MXFP8
representation. The shortcut router can read the float while an expert
path takes the packed operand. Change only the float *after* packing
and you can change the route without changing the bytes supplied to the
expert. Check the packed values **and** their scales at the consumer.
Inkling 2 Small gives another contrast: the wrapper's input is already
normalized when the MLP consumes it.
Moving the hook backward through the norm changes its meaning. Record
the writer or reader, placement, normalization, and which downstream
consumers see the modification. Never classify these by module name alone.

## When the same hook name needs a different breakpoint

On [Qwen3.8-27B](../../part-03-model-families/11-qwen/README.md#qwen38-27b-two-kinds-of-temporal-memory-one-residual),
a Transformers module hook sees the completed row. In the inspected
vLLM loop, no operand of the return pair is that row on its own. Compare
the Transformers return with the sum that reaches the vLLM norm, and
compare the edited sum at the same consumer. Do not compare the module
returns just because they share a label. On
[Flash-Next](../../part-03-model-families/11-qwen/README.md#flash-next-the-mlp-write-travels-with-its-gates),
the corresponding boundary needs the saved injection gates as well as
the pending write. Replacing the materialized row while leaving those
operands armed can run the combine twice. A receiver-side trace before
the next mix distinguishes that error from a wrong stream stride.

The producer can move without changing its weights. On
[Inkling 2 Mini](../../part-03-model-families/15-looped-transformers/README.md#inkling-2-mini-the-core-restarts),
physical layer 9 participates in three middle-stack visits: execution
IDs 9, 21 and 33. On [Nanbeige](../../part-03-model-families/16-nanbeige/README.md)
the same physical layer has two whole-stack visits at 9 and 31. A log
keyed only on physical layer cannot tell whether an edit reached the
last visit or overwrote an earlier observation. Track the execution ID
through the consumer and, independently, the cache slot it used.

## A shape check that passes for the wrong reason

Take `x = [3, 4]`. Ignore epsilon, use unit gain and call RMS normalization `N`. Let `P` zero the first coordinate. Predict the second coordinate in both orders before doing the arithmetic.

- `N(P(x))` divides `[0, 4]` by `sqrt(8)`. The second coordinate is approximately **1.414**.
- `P(N(x))` first divides by `sqrt(12.5)`. The second coordinate is approximately **1.131**.

Both paths return two numbers, both zero the same coordinate, and both use the same starting vector. A test that checks only width and the removed coordinate accepts either path. Check the value the consumer actually sees.

## What belongs in the trace

**Field lab · Hook.** I deliberately left a second, wrong site in the
[shipping-label experiment](../../LAB.md#hook). On `red jar` both sites
change the first token to `=`. Before looking at the log, predict the
change in the head input from the completed row and compare it with the
change from the write alone. Which implementation leaves the carried
embedding outside the projection?

Record `(request, token position, decoder, physical layer, visit, producer, consumer)`, shape, stride, dtype and whether normalization or a deferred add has already run. Mark capture and application separately. If one read supplied the measurement and several reads received an intervention, label the extra sites as a transfer. An untapped shortcut, a second add and a skipped fused path produce different failure signatures.

## Reject a contract the reader cannot execute

In a runtime that accepts external interventions, check compatibility before
the first token: model identity when required, operation, model-specific
site, version, axes, basis rank, physical or execution-step numbering,
precision and complete per-site coverage. A generic library can validate a
container and its rank-1 values; only the configured model adapter can
check what it will call. After building the engine, prove the selected path
is active on real prefill and decode and preserves request isolation. If a
path is compiled or picked by a fast-path predicate, exercise that predicate.
A valid shape on an eager fallback does not prove a graph-replay site.
If the requested operation is incompatible, reject that operating mode.
Silently running stock or replacing a pre-norm operation with a post-norm
one leaves users unable to interpret the result.

**Reproducible CPU exercise · illustrative rows.** Before running the [CPU check](code/compare_contracts.py),
predict the consumer's row for the three write-backs above and the
second coordinate for the two normalization orders.

```sh
python3 -I part-02-control-geometry/07-hook-sites/code/compare_contracts.py
```

The check constructs all five paths. Neither the width nor the zeroed
coordinate distinguishes the normalized outputs. It also rounds the
add and subtract separately in the BF16 example: the reconstructed
writer is `0`, while the untouched writer is `1`. That failure needs no
model download and does not establish how a particular fused kernel rounds.

**At the breakpoint.** A hook fixes the address of a change. It still leaves two choices: [how far to move the row and how often to intervene](../08-dose-and-coverage/README.md).

[Loop visits](../../part-03-model-families/15-looped-transformers/README.md) · [Format contract](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md) · [Contents](../../README.md)
