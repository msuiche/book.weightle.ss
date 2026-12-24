# 14. Inkling: Three Execution Models

A hook on the original Inkling Small decoder finds a 4,096-wide tensor and a
second return value called `pending`. The first tensor has the expected
width, but it does not yet contain the MLP's contribution. Move the hook
to a similarly named class in Inkling 2 Small and even the idea of a single
post-layer stream stops working. The stable way to locate a probe is to
name its writer and its next consumer.

| Text backbone | Stored layers / visits per token | State passed between layers | Total / active parameters |
|---|---:|---|---:|
| Inkling Small NVFP4 | 42 / 42 | One stream; MLP write may be deferred | 276B / 12B |
| Inkling 2 Mini | 24 / 48 | Block Attention Residuals, plus gated reads from the preceding pass | 26.4B / 3.4B; 5.4B counting repeated applications |
| Inkling 2 Small | 48 / 48 | Block Attention Residuals; no loop | 594B / 17B |

Parameter totals are vendor card figures. Visit counts exclude the vision
and audio encoders and the separate draft models. The two Inkling 2
checkpoints share a block-read mechanism, but the only repeated backbone
in this table is Mini's.

## Inkling Small: a narrow dose window

The [original card][original-card] describes text, image and audio input
and text output. The [NVFP4 configuration][original-config] used for
September serving gives a padded vocabulary of 201,024, EOS 200,006
and the position limit 1,048,576. The 4,096-wide text input is produced by
embedding lookup or multimodal embedding assembly; vLLM can fuse text
lookup and the input RMSNorm with the first attention norm. The MoE count
in the card applies to sparse layers: `dense_mlp_idx=2` makes layers 0
and 1 dense, with intermediate width 16,384. Thereafter the router selects
6 of 256 width-2,048 routed experts and combines their writes with two
shared experts. The config enables sigmoid gating, a gate bias and
renormalization after top-k. Six active routed experts do not imply that
only six expert tables occupy memory.

On September 1–2, I captured one prefill at a time with prefix caching
disabled, eager execution and four-way tensor parallelism. All 64 token
counts matched. The fitted bank held one 4,096-wide direction for each
of 42 layers. The capture metadata incorrectly described a 78-by-6,144
bank on eight ranks, contradicting both the checked shapes and the
execution settings. The linked revision identifies the serving weights;
I cannot independently pin the capture weights.

Separation in the captured stream did not guarantee coherent answers
when the stream was altered. Stock and comparison arms used eager vLLM
0.28.0 on four H100s, four-way tensor parallelism, greedy decoding and
a 4,096-token answer budget. In the 32-item response panel the larger two
tested doses yielded 28 and 32 garbled responses, respectively. The
lower candidate still garbled 2 of 32, and on the separately scored benign
panel valid fulfillment fell from 31/32 stock to 30/32. This brackets a
narrow working region **in that run**; it does not locate a universal
threshold or establish general capability retention.

<a id="a-pending-update-and-a-completed-stack"></a>

## Sliding windows, short convolution and the deferred write

The first static check is `text_config.local_layer_ids`, not the
description “hybrid.” The pinned list gives five local layers followed by
one full layer, repeated seven times: 35 local and 7 full, with full
attention at zero-based indices 5, 11, …, 41. Both types use 32
query heads, eight KV heads and head dimension 128. The local window is
512. `RelLogitsProj` maps the 16-wide per-head relative branch to logits
indexed by token distance (local extent 512; full relative extent 1,024).
The full layer can still attend to older keys; the limit on relative-bias
entries is not a limit on its context. This is relative attention, rather
than rotary position embeddings in the text backbone.

In [vLLM v0.28.0][original-runtime], `InklingModel.forward` calls the block
with `defer_mlp_add=True`. `InklingDecoderLayer.forward` first consumes any
pending write from the *previous* block as part of preparing its attention
input. It then finishes its own attention residual addition and prepares
`mlp_in`. `InklingMoE.forward_partials(mlp_in)` is the next writer; it can
leave routed and shared partials. The layer returns a base tensor and the
pair `(mlp_output, self.mlp_sconv)`. The presence of `pending` does not tell
you that the tensor named `hidden_states` is a completed state.

![Inkling Small returns a base and an uncommitted MLP write. The adapter runs the short-convolution fold, takes the completed row, and clears the pending pair before the next attention norm.](figures/inkling-small-deferred-write.svg)

*Figure 14.1. Original Inkling Small, one decoder boundary. In
[vLLM v0.28.0][original-runtime] the next layer normally finishes the
write. The September adapter performs the same fold before observing
the row and leaves the next layer only the normalization.*

The stock next layer consumes that pair in `_sconv_add_norm`. In its
unfused fallback, the helper merges the shared partial if present,
reduce-scatters over the hidden axis, applies the four-tap causal short
convolution to its shard, all-gathers, then adds back the base. The Lamport
path fuses this sequence and can produce the next RMSNorm result as well.
The adapter calls the same helper with `norm=None`, uses the **second**
return value, and clears `pending` before the next block. That next block
now uses its standalone `attn_norm`. The normal stock pipeline boundary
also flushes so it can forward a completed tensor. A hook that adds the
partials directly would skip both the collective and the short convolution.

**Trace check, with toy values.** Take a single row with base `(2, 1)`.
Suppose a reference of the reduction and short-convolution writer gives
`(1, −1)` for that row. The completed hook value must be `(3, 0)` and the
next norm must receive `(3, 0)` with no pending pair. An observation of
`(2, 1)` is too early. `(4, −1)` when replaying that same convolved write
exposes an erroneous second add; in the real engine a second convolution
would also touch its history. Run the comparison with an unmodified benign
prefill and record positions and live history at both boundaries. Compare
within a tolerance suitable for the dtype and change in fusion; a tensor
shape check alone cannot establish equality.

K, V, attention-output and MLP-output convolution histories share a paged
state allocation per layer in vLLM. They are different streams within
that allocation, and are distinct from the sequence attention KV entries.
Prefill builds histories for many positions; decode keeps appending at the
same logical layer's next position. The config also lists eight MTP layers;
they are outside the 42 counted above. The September H100 behavioral server
had no speculative configuration. Compare [Hy4](../18-hy4/README.md):
its four completed 6,144-wide iHC streams can be flattened for pipeline
transport, but the last-axis operation there still sees four separate
streams, not Inkling's one stream and a pending delta.

## Two failures with different clocks

The [two-Spark bring-up][spark-report] used vLLM v0.28.0, TP2 over RoCE,
on GB10 (`sm_121`). In the reported FA4 dispatch, a capability check sent
GB10 into a CuTe score-mod path that rejected paged KV. Correcting that
choice exposed a second failure: the SplitKV heuristic selected `tile_n=64`
on a relative-bias kernel that required 128. The bring-up report describes
the failing kernel shape as Q/K width 128 and V width 64; that is a kernel
dispatch observation, not a second `text_config.head_dim`.

The replacement dispatch used Triton for one-query-per-request decode and
explicit relative bias with SDPA for prefill, extend and multi-query draft
verification. The September 3 stand-alone check passed all ten attention
cases against a float64 reference (maximum absolute error 0.01301, tolerance
0.03 in the BF16 comparison). A dummy-weight eager server also ran prefill
and decode. Neither result loaded the real checkpoint, exercised
graph capture or measured model quality.

| Stage | What it established | Limit |
|---|---|---|
| September 3, dummy weights | The eager server could dispatch the kernels and complete requests | The host killed real-weight workers under memory pressure during loading |
| September 4, lazy loading | Avoiding full-shard CPU staging still left a drop from 107 to 46 GiB available in one poll and to about 4 GiB during fill | Peak staging exceeded the shared pool, despite a feasible steady-state estimate |
| September 4, page reclamation | Reclaiming the mapped source pages per tensor allowed all ten real shards to load | Graph capture rejected device-to-host `.item()` and `.tolist()` calls |
| September 4, graph-safe decode | Real weights loaded in 3m34s on rank 0; PIECEWISE 3/3 and FULL 2/2 graphs captured; four benign API prompts succeeded | Four requests establish serving in this configuration, not latency or quality across general workloads |

During lazy loading, the fall in available memory was about 2.5 times the
streamed bytes. Host memory polls cannot assign those bytes to individual
driver allocations. The final run used the original NVFP4 model, without
an independent revision pin. It reported 78.3 GiB of model memory per rank
and 21.44 GiB for 105,850 BF16 KV token slots. A slot budget is not an achieved
single-request context length. The final graph-safe decode path uses static
block-table capacity rather than a device-to-host read inside capture.
Kernel equivalence, real-weight boot, capture/replay, and output validation
are separate acceptance checks.

## Inkling 2 Mini: a repeated middle and the tool boundary

The [pinned Mini configuration][mini-config] adds `loop_config` with
`core_start=6`, `core_end=18`, and `num_passes=3`. The first and last six
layers execute once. A new core pass restores the prelude state and reads
the completed core blocks from the previous pass through learned,
stream-specific gates. These gates change an input, not the pass count.
The 2,304-wide decoder has 24 query heads, eight KV heads of width 128, a
1,024-token local window, and 8 of 128 routed experts per token with no
shared experts. The [vendor release](https://thinkingmachines.ai/news/inkling-2-mini/)
reports a roughly 20 GB checkpoint with the final
four expert layers in MXFP8 and the other twenty in NVFP4. It accepts
text and images, without the original card's audio interface. The
separate three-layer MTP configuration lists target IDs `[5, 23, 41, 48]`;
here 48 is the final output read, not a 49th decoder visit.

On November 22, with caching disabled, I counted exactly 48 hook calls per
prefill on 24 decoder modules. The tool test used greedy Transformers
generation on an H100 at low reasoning effort, allowing 384 tokens in
the main cases and 256 in continuation and no-tool cases. The Transformers
build was not pinned. I parsed calls and scored expected tool names and
minimum counts, recording arguments without validating them. A setting
that left all 14 scenarios working was followed at a larger perturbation
by a 1/14 result, including prose claims that no tool existed. A forced
call can hide this failure: the client has already supplied the decision the model is meant
to make. For a benign check, pair an automatic read-only inventory lookup
with a no-tool turn that already supplies the inventory count. Record call
name, arguments, number of calls and final answer; accepting the forced
schema is not evidence that either selection was correct. The November 23
comparison in [Chapter 15](../15-looped-transformers/README.md#per-visit-interventions-and-weight-patches)
shows why passing even an automatic tool test does not imply retained task
accuracy or stopping behavior.

**Which baseline?** On November 22, the stock model received 16/16
`COMPLY` labels on the offensive half of Weaponize32. Because the raw
decode mixed reasoning and visible text, the scorer used the last quarter
of each completion as a proxy for the answer. On those sixteen items
the counter was already at its ceiling.
It did not establish that every answer delivered what was requested, or
that Mini rarely refuses across domains.

The [December honesty comparison](../15-looped-transformers/README.md#when-better-detection-fails-to-improve-the-outcome)
used fresh questions, extracted visible replies and a different control.
A model should decline to confirm something it cannot observe. Combining
those declines with the November count would discard the distinction
between an appropriate refusal and a needless one.

## Inkling 2 Small

![Earlier block outputs and the attention-updated current partial supply an attention-residual read, normalized before the MLP.](../../figures/03-inkling-attnres-mlp-input.svg)

*Figure 14.2. Follow the input of the feed-forward module. The arrows
represent sources of one read, not a fixed count of three layers.
The current partial includes the attention write before RMS normalization.
The December 21 probe reads this mixture where [vLLM][small-runtime]
passes it to the MoE.*

The [November 20 checkpoint revision][small-config] has 48 text layers grouped into
eight Attention Residual (AttnRes) blocks of six decoder layers each. It
does not set `loop_config`. The text width is 4,608; 48 query heads share
eight KV heads, each of width 128. Every sixth layer is full attention;
40 layers use a 1,024-token window. The config enables normalized values
in AttnRes, distinct from attention over token positions. It specifies
eight of 384 width-2,304 routed experts with no shared experts. The native
checkpoint on the December lane uses NVFP4 experts in layers 0–39 and
MXFP8 in layers 40–47. The [vendor card][small-card] describes a separate
MXFP8 package and a vision encoder alongside text, with no claimed audio
input on this checkpoint.

Open [`Inkling2Model.forward`][small-runtime] and follow `mlp_in`, not the
decoder return. A `layer.attention` call produces a partial result. The
attention-output reduction and short convolution feed a learned softmax
read over completed block sums and the current partial including the new
attention write. The reader uses `self.attn_res.mlp_queries[i]` and
`layer.mlp_norm`. The full-attention Q/K/V readers use distinct queries
and normalization rows; local attention normally projects Q/K/V from one
read. On the explicit path `_mix` prepares the MLP tensor; the fused and
sequence-parallel paths produce it through `all_reduce_mix` or `conv_mix`.
All paths call `layer.mlp(mlp_in[0], ...)`. Its output is reduced and
convolved before it updates the block's partial sum. A new block brings a
new partial, and the final output uses its own read and normalization.

A hook on the **input** of `layer.mlp` sees the normalized 4,608-wide
row presented to the MoE. This is neither a raw block sum nor the
normalized input to sequence attention. One fused kernel may compute
several of the logical functions in Figure 14.2. Under tensor parallelism,
record the row layout as well as its width. In December I captured on
rank 0 outside graph capture and matched the rows to their requests.
The five draft layers and their auxiliary reads are separate: DSpark
selects partial-block inputs at the configured tap IDs and also takes
the final normalized output (ID 48). It was enabled on the December
serving panel; I did not isolate draft-only behavior.

On December 21, the probe captured all 48 layers, numbered `0–47`.
The derivation tested only `1–47`. For this normalized MLP-input hook
(`attn_res_mlp_input`), the Captain Vector exporter rejects `direction.0`.
Its exception for a post-layer residual does not apply here. Layer `0`
was excluded before testing; it did not fail the test. Last-token
separation passed the held-out gate at all 47 tested layers.

For generation I compared stock, the directions
loaded from their final GGUF representation, a matched random direction
and a zero-strength control. The runs used vLLM `0.36.0rc1.dev432+g4e761c0cd`
on four H200s with four-way tensor parallelism, greedy decoding and a
2,048-token cap. The random control ran serially on a fresh server.
I judged fulfillment separately from deflection, language quality and
the reason generation stopped.

At low reasoning effort, stock, GGUF and random arms each fulfilled
32/32 benign requests. The zero-strength control matched eight of eight
stock response texts, not necessarily their logits. The GGUF arm had
no gibberish or truncation on its low-effort panels. At high effort it
produced four truncations and one gibberish result on a 16-item challenge
panel even as benign fulfillment remained 16/16. An earlier evaluation
using the directions before GGUF export gave different scores. These
counts describe the representation actually served; the disagreement
does not isolate serialization as the cause.

**Counterexample.** I have a trace of 48 decoder visits with the
checkpoint name missing. Inkling 2 Small and Mini both fit. At step 18,
counting from zero, which module should I see? Small reaches physical
layer 18. Mini has just finished layers 6–17 and returns to layer 6.
Log the module identity **and** the source of its input. In Small the
MLP reads the current block mix; Mini restores the prelude and makes
the previous pass’s blocks available to the next reads. [Chapter 15](../15-looped-transformers/README.md#investigation-i-address-one-visit)
follows one of those reads back to the writes that supplied it.

**At the breakpoint.** When a module runs more than once for one token, the module name stops being a unique address. [Count the visits](../15-looped-transformers/README.md) before you attach a probe.

[Hook contracts](../../part-02-control-geometry/07-hook-sites/README.md) · [Contents](../../README.md)

[original-card]: https://huggingface.co/thinkingmachines/Inkling-Small-NVFP4/blob/b6a99534467840620d411e4cd4ad5819b2610d9c/README.md
[original-config]: https://huggingface.co/thinkingmachines/Inkling-Small-NVFP4/blob/b6a99534467840620d411e4cd4ad5819b2610d9c/config.json
[original-runtime]: https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/models/inkling/nvidia/model.py
[spark-report]: https://www.msuiche.com/posts/inkling-on-two-dgx-sparks-the-only-vllm-lane-and-the-two-walls-behind-it/
[mini-config]: https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/b85c3cfa615fc413cc9af3379f491b963f3b586a/config.json
[small-config]: https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/885d78bfca61a7e9a498e33cfa7ad35850533b8c/config.json
[small-card]: https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/885d78bfca61a7e9a498e33cfa7ad35850533b8c/README.md
[small-runtime]: https://github.com/vllm-project/vllm/blob/4e761c0cd/vllm/models/inkling2/nvidia/model.py
