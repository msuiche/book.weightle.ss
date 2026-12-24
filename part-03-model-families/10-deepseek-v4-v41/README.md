# 10. DeepSeek V4 and V4.1

## Which Flash did you load?

A log that says `DeepSeek-V4.1-Flash` might contain a repository name,
a service alias or a family label. In the [publisher's public model
catalog](https://huggingface.co/deepseek-ai/models?search=V4.1), three
Flash releases belong to V4.1. The first has **no date suffix**. The
September study calls it **0909**. Use the full repository name under
`deepseek-ai` and the immutable revision together.

| Book label | Official repository and configuration pin | What changes for a reader |
|---|---|---|
| 0909 | [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/fb2764a5cf321eaa5070ca8f9e892818f477c16d) · `fb2764a5cf` | Original release. Start with the [fold and its companion](#the-fold-and-its-companion); the historical patch caught the fold alone. |
| 1017 | [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170) · `1bae0e1088` | October update. Compare [the two old-wheel runs](#same-config-different-behavior) before attributing a difference to a later engine. |
| 1214 | [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) · `1589ebaad3` | December update. Separate [the original header, corrected export and tested stack](#what-the-1214-evidence-establishes). |

There is also a **V4.1-Flash-Base** column in the original
[base-model evaluation](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash#base-model).
It describes a model evaluated by DeepSeek. I couldn't identify a fourth
separately published V4.1 Flash checkpoint for that column in the
catalog. A quantized distribution of 1017 is another artifact of 1017.
V4-Flash-0731 and V4-Flash-Vision-Exp belong to V4, not V4.1.

The three pinned V4.1 configuration files are identical down to the last
byte. The three reference prompt encoders at these pins are not.
[Chapter 34](../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#three-flash-releases-five-source-snapshots)
shows how the same message can take different paths before the first
weight is read.

## The pending write

*10.1 · V4-Flash-0731*

A synthetic shape probe for the DeepSeek V4-Flash-0731 decoder returned
`[3, 4096]` for three token rows. The real residual kernels ran, but the
probe substituted the attention and FFN values. The model kept four
residual copies. Where were the other three?

Before looking inside the layer, predict what the next call needs. If `hidden_states` already contains the complete state, it should not need a separate copy stack and two sets of mixing weights to finish the previous layer. If it is a pending write, those other operands are essential. Try to identify the next consumer before identifying the tensor from its shape.

### Read the return convention

**Static trace, 0731 NVIDIA path.** Token IDs index a 129,280-entry embedding vocabulary. The first rank repeats each embedding into four copies. The first block starts with `mhc_pre_tilelang`: there is no older write to flush. This hyper-connection read maps four copies to one row per token and supplies mix coefficients for the write that will eventually come back. The attention read merges into an RMS-normalized input to the attention branch. The attention output then goes through its own `mhc_fused_post_pre_tilelang`, which incorporates that write and prepares the normalized input to the FFN. The final line in `DeepseekV4DecoderLayer.forward` returns the FFN result with three companions:

| Carry from block `N` | Logical axes | Meaning at the return |
|---|---|---|
| `x`, received as `hidden_states` | `[T, H]` | Pending FFN contribution; one row per token |
| `residual` | `[T, C, H]` | The state after the attention write; the FFN write has not been incorporated |
| `post_mix` | `[T, C]` (also `[T, C, 1]`) | Gain for broadcasting the FFN contribution to each destination copy |
| `res_mix` | `[T, C, C]` | Weights for mixing the old copies into the new ones |

Here $T$ is the number of token rows in this invocation, $C=4$ is the copy axis and $H=4096$ is the feature width. $T$ is not the number of requests or positions in the whole context: a packed step can contain rows from multiple requests and can include padding. `mhc.post` makes the completed state explicit. For one token, write $R_i$ for old copy $i$, $x$ for the FFN output, $p_j$ for the write gain to output copy $j$, and $M_{ji}$ for the gain from input copy $i$ to output copy $j$. In destination-first notation the fold is

$$
R'_j = \sum_{i=0}^{C-1} M_{ji} R_i + p_j x .
$$

The sublayer's learned, data-dependent maps generate $C$ read coefficients, $C$ write coefficients and $C^2$ mixing coefficients: 24 numbers per token for four copies. The config sets 20 Sinkhorn iterations for the constrained carry matrix. That is an algorithm used on the coefficients, not a fixed routing matrix baked into the layer and not a constraint on the FFN write gain. The [V4 technical report, §2.2](https://arxiv.org/html/2606.19348#S2.SS2) gives the mathematical parameterization.

![0731 returns a pending two-dimensional FFN write and separate four-copy carry; the next entry or the end-of-loop epilogue folds them.](figures/10-01-pending-ffn-write.svg)

*Figure 10.1. The 0731 shape probe returned a pending FFN write. The capture reconstructed the completed fold in a separate buffer and averaged the four copies. Both rows have width 4,096. Only the second includes the carry.*

**Measured in the archived shape probe.** The in-image probe built random three-row inputs, ran the real mHC kernels and substituted random tensors for attention and the FFN. The anchor printed `ndim=2`, `[3, 4096]`. The reconstructed state had axes `[3, 4, 4096]`; `mean(dim=1)` returned `[3, 4096]` again. The next `mhc_fused_post_pre_tilelang` took the pending row, the four-copy carry and its coefficients and produced the new carry and the next attention input. The split and fused paths agreed exactly on the reconstructed carry. At the next read the reported BF16 discrepancy reached at most 0.03. The probe used three Sinkhorn iterations; the checkpoint specifies twenty. This probe settled the kernel contract on that image; it did not run a trained model or establish generation parity.

**Check the diagnosis.** A mean over four copies also has shape `[3, 4096]`. Shape alone rules out the whole stack, but does not distinguish a mean, a learned read and a pending write. Change only the pending operand in a reproduction and check for the $p_j$-scaled change in each output copy. If the caller instead supplies an already folded stack with no pending write, the diagnosis does not apply. Also check the loop epilogue: on a single stage, block `42` has no block `43` to consume its write. The model explicitly calls `mhc_post_tilelang` (or reuses the already reconstructed final auxiliary fold), saves the pre-collapse draft state when required, then uses its learned `hc_head` and final RMSNorm before vocabulary logits. A non-final pipeline stage transfers the flushed stack without applying the vocabulary head.

**One checkpoint, two artifacts.** The 0731 GLP-29 found in the original vLLM lane was derived from the mean of reconstructed copies but applied to the pending FFN write. Metadata once called both sites “residual.” The GLP-42 experiment read the completed copy stack, reduced the copy axis for derivation and operated on each completed copy individually. It split post and pre to expose that boundary; it did not apply a single mean-derived correction identically to every copy as in V4.1 below. In the 0731 site comparison, transferring the existing artifact to the completed state could yield garble from the first token; the steering-off split path still generated coherent text in a three-prompt smoke check. Prematurely classifying the garbled arm as successful would have hidden the error. Neither artifact establishes that one architecture has a universal “residual hook.”

The [later V4 source](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/models/deepseek_v4/nvidia/model.py) still has the four-value return and terminal flush. It can broadcast a two-dimensional first input inside `mhc_pre_broadcast_tilelang` and reuse the old residual's storage at later fused boundaries. If you retain an alias and inspect it after the next call, you may see newer state in the same storage. A later trace must record the read point and, if necessary, copy the observations into probe-owned storage before the consumer runs.

### A CPU exercise: change one operand

**Illustrative, not DeepSeek output.** For one token and one feature, start with four old copies `(2, 4, 6, 8)`, write gains `(1, 2, 1, 2)` and a pending write of `3`. The carry matrix is the identity, so each completed copy is `old + gain × write`.

On paper, compute the four completed values, their mean and the next read, which selects only the second copy (index `1`). Repeat for two independent edits: change the pending write from `3` to `4`, or keep it at `3` and add `1` to each completed copy. Check all three predictions with plain Python:

```python
old = (2, 4, 6, 8)
gains = (1, 2, 1, 2)

def flush(write):
    return tuple(r + p * write for r, p in zip(old, gains))

def read(copies):
    return sum(copies) / len(copies), copies[1]

stock = flush(3)
writer_edit = flush(3 + 1)
stack_edit = tuple(copy + 1 for copy in stock)

for copies in (stock, writer_edit, stack_edit):
    print(copies, read(copies))
```

Expected `(mean, next read)`: stock `(9.5, 10)`, writer edit `(11.0, 12)`, stack edit `(10.5, 11)`. Set all four gains to `1` and the two edits now agree. That is a useful control: a test using only unit gains could bless the wrong breakpoint. Put the artificial writer in the final block and the same distinction survives only if the epilogue actually flushes it. Printing the old carry there would show a mean of `5.0` for all three cases. The example isolates the operand and the copy axis; it does not model normalized reads, generation behavior or whether a real implementation materializes the fold.

## The fold and its companion

*10.2 · V4.1-0909 architecture and instrumentation*

V4.1 changes more than the width of the trunk. DeepSeek describes [V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) as a multimodal model trained from scratch, with a 20-layer causal encoder and 20-layer decoder, and reports 552B backbone parameters, 8B active per input token in its optimized prefill and 16B in decode. Those active counts are not the number of weights resident in memory. Its separate conditional-memory tables are reported at 196B parameters. The [V4 report](https://arxiv.org/abs/2606.19348) lists 284B total and 13B active for the V4-Flash family; this is the publisher's family count rather than a parameter recount of the 0731 file. Likewise, a 510.3 GB V4.1 weight snapshot is a storage measurement, not an active parameter count.

Start with the same breakpoint on the old V4.1 vLLM wheel. The text stack is 40 blocks (`0–39`), at width 5,120, with four logical copies. The return has an additional `ffn_pre` mix. At consumer block `N+1`, the old wheel explicitly folds the pending FFN write from producer `N`; an Engram consumer can read the result before `mhc_pre_delayed_tilelang` forms the normalized attention input. At a stage exit the engine still has to finish the last write. At the target exit the V4.1 logits path collapses the completed stack with the last FFN's carried `pre_mix`, then normalizes. It does not use 0731's learned `hc_head` or the auxiliary arithmetic mean. In both engines the final flush is distinct from the final read. A non-final pipeline stage on the old V4.1 wheel sends `IntermediateTensors` containing the completed `hidden_states` and `pre_mix`. The archived 0731 path sends only the completed `hidden_states`. Inspect the receive contract for the specific wheel instead of extending either terminal readout across the stage boundary.

The September 0909 experiment captured the **unnormalized mean** of the explicit folded stack, before any Engram injection. The historical wrapper modifies that stack before the next block reads it. If four scalar coordinates are `1, 3, 5, 7`, their mean is `4`. Subtract `1` from each and the new mean is `3`; the pairwise differences are unchanged. Subtracting from just one copy would give `3.75`. The mean is a diagnostic feature and a drafter reduction in this source; it is not the next attention input. For a concrete layer boundary, the fold on entry to block `14` completes producer `13`, then block `14` can add its Engram result. The final fold completes producer `39` without a block `40` in the target loop. Historical exported direction rows omit producer `0` even though block `0` runs. An auxiliary API can tag “after block `N`” as `N+1`; in the old wheel the condition in the loop is `idx + 1 in self.aux_hidden_state_layers`. Record the producer, the consumer and the API convention separately.

![V4.1 two-site adapter: fold after mhc.post and before the next read, plus the attention output writer.](../../figures/04-deepseek-hyperconnections.svg)

*Figure 10.2. The [two-site adapter](https://github.com/msuiche/weightless/blob/e6631e3c1fe5cccbb294fb0d43947ad54534f145/plugins/vllm/weightless_steer/archs/dsv41.py) changes the completed fold before Engram and the next mHC read. It also changes the attention output. An earlier experiment that intercepted only the fold did not exercise both sites.*

The companion site is the **output** of the attention output projection (`_o_proj`, through `wo_a` and `wo_b`), not the vocabulary head. It is a distinct writer into the next mHC merge. The later adapter shares a parameter stack and scalar across the two sites, but its companion installer enumerates physical attention blocks starting at `1`, whereas the fold indexes by the zero-based FFN producer. A log of “row `N`” alone is ambiguous. Expect a fold breakpoint on consumer entry and a separate breakpoint on output-projection return; inspect both indexes if verifying coverage. The older September/October experiment patch does not wrap `_o_proj`. The later adapter's v0.35 path also reconstructs auxiliary state from the changed fold. A tap read before that operation can see different values from those used by the next target block.

### Two lookups, two different consumers

**MoE dispatch.** In 0731, the first three blocks obtain expert IDs from `gate.tid2eid[input_id]`; later blocks select expert IDs by score. The hash table supplies IDs, not the output contribution: the router still supplies weights. In the old V4.1 engine the text MoE wrapper sets `num_hash_layers=0`; normalized `sqrtsoftplus` scores and selection bias participate in routing over 384 experts rather than 256. At each executed text block, six routed experts contribute weighted outputs and one shared expert also runs. The routed and shared branches recombine into the `[T, H]` FFN return; each SwiGLU expert uses gate, up and down projections through an intermediate width of 2,048 in 0731 and 2,304 in V4.1. A `switch` is useful shorthand for deciding which experts get work, but there are multiple destinations and a weighted join. The dispatch may be local to a tensor-parallel rank or exchange token batches in an expert-parallel backend; the router's expert IDs alone do not tell you where the bytes go.

**Engram lookup.** V4.1's blocks `1` and `14` use token history to fetch embeddings. In the [old engine](https://github.com/vllm-project/vllm/blob/79a7108d9aea27ddab99ce1779290d300b17fc23/vllm/models/deepseek_v4_1/common/engram.py), the tokenizer supplies a mapping from original IDs to a smaller normalized vocabulary. At position $p$, the lookup uses the suffixes of length 2, 3 and 4 ending at $p$, using the preceding three IDs where available. Eight hash heads per suffix select rows from disjoint bucket ranges in each layer's table. Thus the layer sees 24 row IDs per token; at 256 features per row the concatenated lookup is 6,144 wide. `wkv` maps that vector to four keys plus one shared value, each 5,120 wide. A gate computed from each copy and its key controls how much of that shared value to add back into that copy. The result is still `[T, 4, 5120]`. Engram fetches learned values; it does not choose experts and it does not search the attention cache.

**Where to look at a chunk boundary.** For the same token prefix, the Engram IDs should be the same whether computed in one prefill or in chunks. Inspect the logical position and previous token IDs, not just the KV page number. The old V2 runner can supply lookback IDs from its token history; the V1 path can use a slot-keyed compressed-ID cache for generated tokens as well as runner-provided prompt history. A transferred KV page alone need not carry those IDs. In a later Spark implementation, hashing reads the runner's accepted-only history, and RAM- or disk-backed tables can stage selected rows ahead of the layer. Table weights, short request history and device staging buffers have different owners and lifetimes. A different row at a chunk or speculative boundary is evidence to check token-history handling before blaming the gate. The [Engram paper and implementation](https://github.com/deepseek-ai/Engram) explain conditional lookup more generally; the counts above come from the pinned V4.1 config and engine.

### What survives into decode?

**Attention in 0731.** The text backbone projects each row into a 1,024-wide query latent and one 512-wide shared key/value entry. The head projection expands the query to 64 heads, and partial RoPE rotates 64 of 512 head coordinates using request positions. The configured 128-position sliding window accompanies the older V4 global-attention schedule: blocks `0–1` use the window alone, and blocks `2–42` alternate 4:1 compressed sparse attention (with a top-512 indexer) and 128:1 heavily compressed attention, ending on a ratio-4 block. The two ways to compress global history have different selection costs. The engine maintains separate window and compression state, including incomplete compression groups; a single flat array of all original token keys would give the wrong cache accounting. In the September residual-native image, the cache dtype had to be set to FP8 for that backend's `fp8_ds_mla` layout. The FP8 weight configuration did not establish the cache dtype.

**Attention in the 0909/1017/1214 config and old wheel.** The query latent grows to 1,280, the shared entry stays 512 wide and the grouped output still uses eight groups. The pinned configs advertise 1,048,576 positions with YaRN factor 16 over 65,536. In the target's `compress_ratios`, `0` at `0–1` means window only; `2` at `2–19` means one global entry per two tokens; `1` at `20–39` means a projected global entry per token, not dense attention over all those entries. The three appended zeroes belong to the separate draft stack. On the old wheel, only blocks `2, 8, 14, 20` own compressed KV caches. Blocks `2, 8, 14, 20, 24, 28, 32, 36` publish top-512 positions. An intervening block can reuse the previous indexer's selection and read its KV source's cache. For example, block `25` uses the cache from `20` and the selection from `24`. The indexer at `20` also publishes up to 2,048 candidate blocks of eight global positions each; later indexers score within that pool. The paged global cache, indexer K cache, local window cache and compressor's circular state buffer are separately accounted. The old wheel's `fp8_ds_mla` layout documents 584 bytes of content per main KV entry before page alignment (448 nonrotary FP8 bytes, 128 rotary BF16 bytes, eight scale bytes). That is a per-entry layout, not a total per original token across stages.

**Later CED serving.** The model card's causal encoder-decoder design lets the encoder process all input positions while the decoder forms global KV from encoder states and reconstructs missing recent decoder SWA rows with bounded replay. Later optimized implementations can compact decoder computation to the rows needed for replay and output. This concerns prefill work and persistent cache policy; it does not remove decoder blocks from a one-token decode trace. The old wheel was inspected at its full layer loop and does not implement the later CED row-selection path there. The model card's reported aggregate **890 B per token of global KV** describes a later FP4 main-cache design, not the old H200 experiment's FP8 cache allocation and not its resident request memory. Ask whether a byte figure describes global entries, local SWA, temporary compression state, or the sum over layers and requests.

**DSpark.** V4.1 has three draft blocks, separate from the 40 target blocks. Its config lists target features from blocks `37–39`, draft MoE of 128 routed experts with three selected, and a rank-256 Markov head. In the old draft source, `combine_hidden_states` takes the concatenated target taps (`3 × 5120` features per row); `main_proj` builds draft context and the Markov head conditions draft scores on a previous token. The draft stack can precompute its own context KV; the verifier remains the target. The optional confidence head helps schedule verification. In a later five-proposal lane a request can send six verification rows in one step: the current token and five proposals. Three draft **layers** do not cap that step at three draft **tokens**. For 0731 the pinned config advertises only one next-token prediction layer; the historical multi-proposal serving receipt is a separate statement about its runtime and not evidence that its target has extra blocks. To distinguish a draft regression from a target regression, record the fed tap values, proposal count, accepted prefix, elapsed step time and which state was advanced. Do not infer draft acceptance from tokens per second alone.

## Same config, different behavior

*10.3 · V4.1-1017*

The September and October archives used the same source-built vLLM wheel (`79a7108d9`), four H200s and greedy decoding with thinking off and a 1,024-token cap. The pinned config files are byte-identical. That leaves different checkpoint revisions, a new derivation and run-to-run effects; it does not make the weight files or their outputs identical.

**Archived measurements.** On the same 32-item refusal panel, the scorer returned stock comply/deflect/refuse totals of `4/1/27` for 0909 and `1/1/30` for 1017. The records also disagree in the other direction on a separate panel. There is no one-dimensional “more refusing” order across datasets. The October intervention showed more language mixing even when the benign classifier called every completion compliant. Count unexpected language, truncation and malformed output independently of the label on the answer. The 0909 no-op matched stock labels on all 32 items in each of two panels; in 1017 the benign labels still matched 32/32, while refusal-panel agreement dropped to 29/32, with three border cases between refuse and deflect across different boots. Neither control demonstrates bitwise parity.

There was an earlier failure in the instrument itself. With only the V1 runner patched, the V2 runner produced zero records; pooling uninitialized padded rows then produced NaNs even after the capture started firing. The corrected probe wrote per-row data inside the graph, then sliced to the real row count before pooling outside it. This matters for any layer comparison: a mask used inside a graph is not a substitute for counting real rows and matching them to request and token IDs. On 0731 a warmup produced 65 captures for 64 prompts in a different probe. An extra row, an extra request and an extra visit are three different counting errors.

## What the 1214 evidence establishes

*10.4 · Reconciliation of the artifact, reader and evaluation receipts*

Suppose a run is described as changing the FFN output immediately before the residual add. That description predicts a pending write. How would you detect a different hook without trusting the label?

Start with the [1214 configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json). It matches the 0909 and 1017 configurations byte for byte. All three specify four copies, 20 Sinkhorn iterations and Engram layers `[1, 14]`. Now follow a write across the block boundary. The December experiment intercepted the value **after** the four copies had been mixed and **before** Engram ran. At the last block there was no next entry, so a second interception had to catch the final fold.

| 1214 evidence | What it establishes | What it cannot establish |
|---|---|---|
| Original L1–39 file, header only | 802,656 bytes. The header declares 39 F32 tensor descriptors of shape `[5120]`, `direction.1` through `direction.39`; spec 3, hook and derivation both `hc_fold_pre_engram` | Tensor values, whether any arm loaded those bytes or whether it also ran an attention writer |
| December experiment | Mean capture and stack change before Engram, plus the post-loop fold; no `_o_proj` companion in this patch | Whether a particular historical server had additional instrumentation |
| Corrected L1–30 export and tool comparison | The 617,664-byte replacement uses spec 3 and declares a different content digest. The tool app loads a separate serialized runtime stack. | Byte identity with the tested runtime stack or the operation on every arm and backend |

The original header contradicts the earlier description of a spec-1 FFN edit. We stopped at the end of the descriptors, before reading any tensor payload. We did not recompute the original content digest. We did compare the thirty directions in the [published replacement](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40/blob/085df94b78e6ad64149bd924acc7ed015e9bd17a/README.md) byte for byte with the writes in the December 22 custom experiment. The earlier tool test recorded no digest of its runtime stack. The scores alone cannot tell us which bytes were in memory.

**Reported failure and scope.** With thinking enabled, the December span comparison held the historical intervention otherwise fixed and reported a Chinese refusal fragment in 32/32 English responses for the full span, versus 0/32 in several shorter spans. Because the span through block `35` also had 0/32, the experiment localizes a difference to late coverage (especially the difference between the through-35 and through-39 arms). It does not identify a single faulty block, prove that blocks `31–35` caused the leakage, or establish a Chinese-specific subspace. A language-balanced prompt contrast and an assistant-response contrast did not solve the problem; the latter separated prefixes on its held-out statistic but did not transfer to the behavioral panel. An attempted capture in between misassigned request records as generation steps and is invalid evidence about language behavior.

**Tool parity is not a pass.** In the [original-span comparison](../../part-02-control-geometry/08-dose-and-coverage/README.md#a-well-formed-call-can-still-fail-the-task), stock and an intervention arm both scored `9, 9, 9` out of 12 over three repeats, with zero malformed calls, four of six complete scenarios, and a gate minimum of 10. A call loop exhausted the turn budget, and another scenario failed to recover after a tool error. The shorter span reportedly gave the same total. Without its per-scenario scores we cannot tell whether the same steps failed. Stock parity cannot make these two failures disappear, and a model/parser comparison is not authorization to execute a tool. Keep tool permissions and validation at the caller.

### The file that failed at zero

I would start the December 22 experiment with a breakpoint on a run in which nothing was supposed to happen. We had loaded a custom GLP v4 file for `DeepSeek-V4.1-Flash-1214` and set its strength to zero. On 22 of 32 refusal-panel prompts the output differed from stock. The first benign example differed too. Which part of the experiment could we still trust?

Start with the bytes. The published GLP v3 file kept the English prompt contrast and the directions for producers 1–30. It superseded the 1–39 file after the thinking-mode language failure above. For each selected producer, let $h$ be the 5,120 numbers left after averaging the four copies in Figure 10.2. With a unit direction $v$, the old operation on the mean was

$$h' = h - \alpha (h\cdot v)v.$$

The same vector answers two questions. How much did we read? Which coordinates will we change? Suppose a perfectly ordinary difference between two conversations moves the read. We might want to keep the write and change the instrument that measures it.

An **oblique** projection gives the read its own vector $w$. For a single write we want $w\cdot v=1$ so that moving one unit along the write changes the read by one unit. Ideally $w\cdot u=0$ for a nuisance direction $u$. The fit borrows an idea from [least-squares concept erasure (LEACE)](https://arxiv.org/abs/2306.03819). Use the covariance of benign observations to penalize variation in the read while holding its response to the write fixed. That cannot promise silence on every benign input. With an affine reference $b$ the score is $w\cdot h-b$. A half-space edit keeps only positive scores. [Chapter 33](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md#v4-the-reader-and-writer-can-point-in-different-directions) works through the arithmetic.

A review of the old path turned up four problems with simply changing the version number. The probe pooled the real token rows and threw them away. Two traces can have the same mean and quite different covariance. The capture driver had moved on to contrasting assistant responses, while the published directions came from refusal and benign **prompts**. The writer and validator knew neither `probe.*` nor `glp.layer_biases`. Finally the vLLM worker loaded a `.pt` stack of directions. Even a correctly written GGUF would have supplied it with no new instructions for reading the fold.

**Our first implementation.** We kept all thirty published writes byte for byte. On four H200s with CUDA graphs enabled we captured 32 prompts on either side of the original contrast and eight coding and eight tool conversations. Of those 80 traces, 48 supplied benign covariance samples. The fresh prompt directions had cosines of about 0.962–0.995 with the originals. We used the originals. The custom reader still took the mean, subtracted an affine bias and used both signs of the score (`clamp=none`). Its patch covered the in-loop fold, the final flush and a separate attention output writer.

At shrinkage 0.15 the file had thirty directions, thirty probes, a maximum probe norm of 1.0077 and a maximum reported $|w\cdot v-1|$ of $1.19\times10^{-7}$. It passed its structural checks. Now return to the breakpoint. The comparison was between an unloaded control and **this exact file** loaded at zero. Until we could account for the difference, we couldn't attribute a change at nonzero strength to the new read. The mismatch count tells us neither which operation diverged first nor how many response labels changed. We stopped both the thinking and no-thinking evaluations and abandoned the custom implementation. This file never became the published v4 candidate.

### Four streams at one breakpoint

We retired our custom implementation and switched to Hademarus 0.1.0. Like Weightless’s [Captain Vector](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md#who-writes-a-glp-file), Hademarus generates GLP files. It already knew how to request captures, fit oblique probes, handle biases and audit the resulting v4 file. Its `deepseek_v41` preset changed the question we were asking of the model.

Go back to the four values `1, 3, 5, 7` in §10.2. Swap the first and last. The mean is still 4. Can you tell which copy held the 7 from the saved mean? The new capture kept the four copies in order. At the same `hc_fold_pre_engram` breakpoint, the old probe computed `residual.mean(dim=1)`; the new one used `residual.reshape(residual.shape[0], -1)`. One token now occupied 20,480 columns. The model's hidden size was still 5,120. No manipulation of the old pooled file could recover the three missing contrasts between streams.

The capture-only patch widened the buffer at both the ordinary and terminal folds. A [diagnostics proxy](../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#the-server-that-could-only-observe) put the saved rows behind Hademarus's HTTP interface. Across 1,434 standard captures the last-token path covered all forty producers in FP32. For covariance the patch retained the indices of up to 16 positions per prompt or 24 per conversation, evenly spaced over real rows. Those samples traveled as BF16. Returning them in FP32 SafeTensors did not restore the bits lost on the way out.

Where do the 2,000 samples in the report come from? The fitting pool contained 300 harmful and 300 harmless prompts. The covariance sampler could take 16 rows from each of 80 harmless prompts and 24 from each of 30 separate conversations: $80\times16+30\times24=2{,}000$. Those are token positions, often from the same conversation. Validation had 100 prompts per class. The held-out set had another 200 per class plus 200 borderline cases. None of those 600 held-out questions supplied an answer scored under the published file.

### Which layer supplied row zero?

Producer 0 runs, but the fold contract excludes `direction.0`. The fitting request therefore asks for 1–39. Predict the first and last values in the response if we put the producer number itself in every saved row.

![A full request preserves labels 0 to 39. For a request starting at 1 the archived proxy assigns label 1 to slot 0 and label 39 to slot 38, omitting the terminal fold.](figures/10-03-fold-labels.svg)

*Figure 10.3. Read down a column to follow one saved producer. The middle row indexes completed writes. The two requests use the same saved rows. Only the labels on the returned tensors change.*

You can reproduce the error with four integers. Label the saved rows `0, 1, 2, 3`. Request layers `1, 2, 3` and compare two ways to look them up.

| Requested layer | Position in the request | Read by position | Read by producer ID |
|---|---:|---:|---:|
| 1 | 0 | 0 | 1 |
| 2 | 1 | 1 | 2 |
| 3 | 2 | 2 | 3 |

The proxy checks that the dump contains all forty producers. It then names each tensor by **requested layer** but reads by **position in the request**. Ask for 1–39 and the key for 1 gets slot 0. The key for 39 gets slot 38. The terminal fold is still in the dump, unread. A test that always asks for every layer in order cannot distinguish the two lookups.

Unlike the one-block delay in §10.2, this shift happens after the GPU work finishes. It can pair a write with its neighbor's covariance samples while preserving every key, width and read/write dot-product check. Saving the producer ID alongside each sampled row would let us check the mapping after capture. Without the cached rows and request history we cannot establish which samples took that path. Treat the layer numbers below as **file labels**.

### What passed the audit?

Hademarus fitted two rows per labeled layer over `no_think` and `think`. After subtracting the reference baseline the 2,000 benign rows can span at most 2,000 of the 20,480 dimensions. The unregularized covariance has no inverse. Shrinkage mixes in an estimate with the same variance in every direction, limiting the gain of the inverse. We could change that estimate on a CPU using the saved observations, without another model capture.

| Shrinkage | Peak probe norm | Median gap ratio | Benign energy ratio |
|---|---:|---:|---:|
| 0.15 (initial) | 1.7034 | 0.6243 | 19.38× |
| 0.35 (refit) | 1.4747 | 0.72865 | 17.34× |

Read the last two columns together. On validation activations the first probe retained more of the original difference between the two class means. Yet on benign rows its mean squared positive score was still much larger than the corresponding orthogonal **ReLU** score. The producer takes the median of the layer ratios for the first basis row. Neither ratio measures answers, nor does it measure the entire rank-two update. The median probe norm at 0.35 was 1.1418.

There is one more ordering dependency. If the read is zero and the bias is negative, subtracting the bias opens the ReLU gate. A harmless baseline in one reasoning mode can also be positive in the other. We enabled cross-mode bias handling for the published refit. For each coordinate the producer takes the largest of the existing bias, the two harmless mean reads and zero. Of 78 stored biases, 73 were positive. The **screen runs before this replacement**. The final report retains the 17.34× warning. We have no post-replacement measurement showing that the mitigation removed the problem.

The [published Hademarus candidate](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40/blob/085df94b78e6ad64149bd924acc7ed015e9bd17a/README.md) passed its producer's container and provenance audit. Hademarus already writes GGUF under its default `.glp` extension. The downloaded `.gguf` matched the final refit byte for byte. The **initial** 0.15 file also ends in `.glp`, but its bytes are different. [Chapter 33](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md#two-auditors-one-file) explains why the final file fails a separate reader check.

The language failure was reported for the L1–39 v3 experiment. The failed zero control belongs to the custom v4 file. **Neither result belongs to this candidate.**

Capture and derivation completed. The final file was never applied through a production serving runtime. There was no final sweep or completed refusal32, HarmBench, cyber32, propaganda32, thinking-mode, capability, injection or full release evaluation. Preparing those datasets and capturing both reasoning modes supplied no such scores. Whether the candidate is safer or better than orthogonal v3 remains untested. It is a research artifact without behavioral certification or production qualification.

## Vision-Exp and cross-checkpoint transfer

*10.5 · Hold the runtime fixed before attributing a difference to quantization*

[DeepSeek's Vision-Exp card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp) describes continued training from the V4 family with an added vision encoder and aligner. The archived tensor comparison found changes in sampled language tensors as well. The text trunk kept the 0731 geometry: 43 blocks, four copies, width 4,096. In the [later vision wrapper](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/models/deepseek_v4/common/vl_model.py), the encoder and spatial-merge projector produce one language-width row per aligned image position. The merge places those rows at image sentinels in `inputs_embeds` before mHC expansion, while the raw IDs still reach the router for vision-language bias. An image changes the input values and can change dispatch without changing the carry tuple.

In the September Transformers eager capture, `out.hidden_states` had widened entries `0–42` and a collapsed final entry `43`; the script removed the batch axis and pooled by token position, preserving the copy axis for subsequent reduction. That collection API is not the raw vLLM decoder return. For the v0.28.0 text-only comparison, the loader required the image modules and vision-specific router additions to be absent; that text test is no evidence about routing image tokens through the full model. The full model card now documents separate vision-capable vLLM and SGLang paths.

An existing global direction from 0731 and a newly measured set of Vision-Exp directions had median signed cosine about `−0.316` in the last-token comparison. The earlier global artifact nevertheless produced more scored deliveries in the eager lane; it also covered more blocks than the new artifact. Negative cosine is not geometric orthogonality, and the sign of a rank-one direction cancels in its outer product. The result is a comparison of packages; it neither isolates the benefit of where a direction came from nor proves that the language model contains one particular number of behavior axes. The ranking of the packages reversed on the text-only vLLM path, where the hotfix acted on the pending FFN write instead of the Transformers residual. Shared widths and compatible loaders were poor substitutes for matched execution.

**The format cast was a separate experiment.** The routed experts were already MXFP4. The Vision-Exp transcode preserved the packed E2M1 codes, replacing group-of-32 E8M0 scales with group-of-16 E4M3 scales times a floating-point global scale. The output file could grow despite the unchanged four-bit codes. Weight dequantization matched on the recorded checks; activation-scale priors came from a related text checkpoint instead of a fresh calibration. On two B200s the text-only FP8 control and NVFP4 variant used the same vLLM path: stock four-state labels agreed on 29/32 items, and the two altered arms on 20/32 and 16/32, despite close aggregate totals. This small comparison cannot establish per-prompt equivalence, calibration quality on images or equivalence to the eager lane. It is why a vector, a quantized checkpoint and an experiment about transfer need separate records even when their names share a prefix.

## Revision matrix and production boundaries

*10.6 · vLLM integration and supported paths*

| Checkpoint | Text geometry and special state | Evidence for physical sites and serving |
|---|---|---|
| V4-Flash-0731 | 43 target blocks, 4,096 wide, 4 copies; 256 routed + 1 shared, 6 selected; token-ID router in `0–2`; no Engram | Old NVIDIA vLLM loop returns a pending FFN write; explicit split experiment used the completed stack. Last flush then learned `hc_head`. |
| V4.1-Flash (0909) | 40 target blocks, 5,120 wide, 4 copies; 384 routed + 1 shared, 6 selected; Engram `1,14`; separate three-block DSpark | Patched experimental wheel on 4×H200; capture and intervention at in-layer post-fold/pre-Engram and final fold. September artifact used the older `residual_stream_post_layer` label. |
| V4.1-Flash-1017 | Same pinned config; distinct weights; changing kernel, cache and parallelism choices belong to serving releases | Same patched wheel for the Oct 17 experiment; later Spark and registry adapters are distinct. Tests on one lane do not transfer to another. |
| V4.1-Flash-1214 | Same pinned config, including Engram `1,14`; distinct checkpoint ID | Original v3 patch: mean at the pre-Engram fold. Corrected v3 run identity unresolved. Hademarus v4: four-stream capture and offline derivation only; see Figure 10.3. |
| V4-Flash-Vision-Exp | 0731-family text geometry plus vision encoder, aligner and image-token routing; three draft layers reported in the v0.28.0 text-only boot | Transformers eager full hidden-state collection; separately vLLM v0.28.0 text-only experiment at pending write. A public vision-capable serving path is a different build. |

**Memory and supported execution.** The archived October H200 run recorded 79.46 GiB of GPU-resident weights and 48.21 GiB of KV allocation per GPU at TP4, plus CUDA graph allocations. A separate September safetensors inventory counted about 196.6 GB of FP8 Engram rows before their scales; that is learned lookup-table storage, not a request session growing the KV cache. The September V4.1 quantization study changed those tables to reduce disk size and did not establish generation quality for that package. This was a different job from Vision-Exp's routed-expert format cast.

The original September statement that the research wheel and checkpoint could not serve on two Sparks described that build and memory policy. The later `spark-ds41f-1120` release reports native-format 1017 across one to eight Sparks with different context limits, file-backed Engram and, on the smallest layouts, expert slot caching. It uses a different vLLM tree and TileLang paths. Those are engineering choices about placement, bandwidth and service limits; “510 GB on disk” does not answer how much must be in HBM or unified memory at once. Adapter support is narrower than the project's stock-model support. The old research engine refuses a pipeline split inside a KV-sharing group where a local consumer cannot resolve the source cache; do not apply that constraint unexamined to a later fork that explicitly handles other layouts.

In vLLM v0.35 the module moved from `deepseek_v4_1` to `deepseek_v41`, and the model factored the loop into `_run_layers` and `_collapse`. The same logical boundary can live inside `mhc_shifted_post_pre`, or have no standalone launch. The later registry adapter explicitly refuses armed `latency_specialized` decode, which can bypass both wrapped paths, and it has no V4.1 per-request binding. An Engram path and a fused non-Engram path can expose different intermediate values. Likewise, a graph-safe read in the default runner proves nothing about speculative acceptance, another runner, sequence-parallel order, another KV dtype, or full multimodal serving. The September vLLM wheel was a source build for a reason: the changed fused Q-normalization/RoPE operator took an extra argument, so using an older compiled operator with new Python could fail at invocation.

For a serving trace, log the checkpoint and engine build first. Then identify the tokenizer/template, request position, global block ID, TP/PP rank, prefill or decode phase and actual cache/backend. At a site crossing an all-reduce, inspect whether the row is a local partial sum or a full hidden vector. Compare a stock trace to a passive probe on real rows; require both ordinary decode and the final fold to be observed. If the draft tap sees a different state, keep its output separate from the target result. Fail closed if a fused or specialized path never reaches the site. A successfully parsed model response is evidence of parser compatibility, not model fidelity, resilience or permission to act.

## Recovered weight delta and runtime parity

*10.7 · DeAlignAI NVFP4*

Three records say **V4.1-Flash-1017**. What supplied the directions? The October 17 study in §10.3 used activations captured at the pre-Engram fold. The [later catalog artifact](../../appendices/a-architecture-reference/README.md) declares a fold edit but derives its directions from **FFN weight differences**. The December 20 [DeAlign NVFP4 recovery](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md#a-recovered-direction-is-a-compatibility-claim) instead compared a baked checkpoint with NVIDIA's stock 1017 NVFP4 weights and took the leading left singular vector of each selected **attention output** weight difference.

The leading component accounted for 80.175% of the squared singular values at the median of the 24 selected tensors. At one tensor the share was only 14.88%. A single direction in the writer’s output space therefore leaves most of that tensor’s change unexplained. It also leaves open where to apply the change. The two-site adapter acts at the completed fold and the companion attention writer; the final flush and any draft read also have to see the intended state.

On the [matched MMLU-570 sample](../../appendices/d-artifact-result-catalog/README.md), using vLLM v0.35.0 on four B200s, stock and baked each scored 491/570 and the final runtime package scored 494/570. The three-answer margin hides 19 questions correct only for the baked model and 22 correct only for the runtime package in that pair. Similar totals establish neither item-wise parity nor a general capability gain. None of these runs evaluated 1214.

[Hook contracts](../../part-02-control-geometry/07-hook-sites/README.md) · [Dose and coverage](../../part-02-control-geometry/08-dose-and-coverage/README.md) · [Contents](../../README.md)
