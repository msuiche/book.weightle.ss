# 12. GLM: Two Different Residual Contracts

## Which state crosses the boundary?

Break after the feed-forward network (FFN) in each of two decoders named GLM-5.3. Both return a tensor called `hidden_states`. On the flagship, add it to the other row. On Flash, look for three other return slots and predict the shape that the next layer's attention preamble would reconstruct. A width check on `hidden_states` alone would miss the difference.

### Flagship: the split sum

The [published flagship config](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json) gives 78 text blocks, 6,144 channels, an untied 154,880-token vocabulary and a declared context of 1,048,576 positions. The [RadixArk NVFP4 conversion used in August](https://huggingface.co/RadixArk/GLM-5.3-NVFP4/blob/363e8f086905afd83db356a620f9aa401c23800a/config.json) retains that topology. Read `first_k_dense_replace=3`, then count 75 MoE blocks, each selecting eight of 256 routed experts and adding a shared expert. The routed FFN intermediate width is 2,048. The model declares one extra multi-token prediction (MTP) layer. The base loop does not execute it.

The public FP8 checkpoint inventory contains about 753B **logical parameters**; this is neither per-token work nor the number of bytes in the 465 GB NVFP4 snapshot. A lower bound on active weights follows from the gate, up and down projections of the selected experts alone: $75 \times 8 \times 3 \times 6144 \times 2048 = 22{,}649{,}241{,}600$. That already exceeds 18B before counting shared experts, dense blocks or attention. The 18B figure for Flash below cannot describe the flagship under this counting convention.

The vLLM v0.28.0 [implementation](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/model_executor/models/deepseek_v2.py) registers `GlmMoeDsaForCausalLM` on `DeepseekV2Model`. With `index_topk` present it builds the sparse MLA path. The query projection factors through rank 2,048; keys and values share a 512-wide latent. Attention scores combine a 192-channel nonrotary query/key part with a 64-channel rotary part, and the projected value width per head is 256. These axes, rather than the conversion's conflicting `head_dim` metadata, are the ones the MLA constructor reads. In prefill the indexer ranks earlier positions for each query, and the main attention reads the selected positions from the latent cache; in decode the indexer's keys and the MLA payload both have to survive to rank and read the previous tokens. The indexer has 32 scoring heads of width 128 and a 2,048-position budget. The same selection is reused by intervening layers, not the same attention output: the pinned config lists 21 `full` and 57 `shared` indexer slots, and v0.28.0 uses the corresponding skip rule and shared top-k index buffer. This is DeepSeek sparse attention (DSA), distinct from MoE top-k over experts.

Follow the layer call in `DeepseekV2Model.forward`. `input_layernorm` consumes the previous update and residual base. Attention writes an update; `post_attention_layernorm` absorbs it into the base and supplies the normalized FFN input. The FFN's pending output `u` and the base `r` return separately. Both are `[T, 6144]`, where `T` is this forward's token row count. The logical post-block state is `s = u + r`. Observe or modify that sum and, if desired state `s′` replaces it, pass `u′ = s′ − r` back into the update slot. The next fused norm reconstructs the desired state up to rounding; at layer 77 the terminal `self.norm` does the same addition. Pipeline transport carries the pair; auxiliary reads use its sum. Neither slot is a second hyperstream. Pipeline-local iteration numbers and tensor-parallel replicas identify placement rather than a new layer visit.

### Flash: materialize before contracting

The August 26 Flash capture ran in Transformers 5.16.1. The run record does not identify the resolved checkpoint revision. The loader dropped the separate MTP layer and warned that scales were missing for the Kimi Delta Attention forget gate. The study did not measure cosine similarity between fresh Transformers and vLLM captures, so activation parity remains unverified.

The [August 27 Flash configuration](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/3f1971b7b5f7a528c9c4ef6212c8785298a8c24a/config.json) comes from the snapshot with the **updated chat template**, used for the second derivation. Read `text_config.layer_types` and `hc_mult` independently. There are 45 text blocks, with sparse MLA at zero-based `3, 7, …, 43` and gated Kimi Delta Attention (KDA) in the other 34, including block 44. The KDA side has 64 heads of width 128 and a four-tap short convolution; its decode path updates convolution and recurrent state rather than appending attention KV at those layers. Sparse MLA uses rank 1,536 for queries and 512 for compressed KV, with 256-wide nonrotary query/key and value heads (`qk_rope_head_dim=0` for the main MLA). Its DSA indexer's 2,048-position budget operates on groups of four: the engine scores pooled keys, expands selected groups back into token positions for sparse MLA and accounts for the incomplete tail. Pooling the selection keys does not pool the main attention payload. Flash retains three early dense FFNs, then selects eight of 288 routed experts and adds one shared expert in each remaining FFN. Z.ai reports 320B total/18B active; its native FP8 checkpoint is about 328 GB. The separate 24-layer vision tower and the embedding/untied head on the 154,880-token text vocabulary are outside the mHC block count.

In the [vLLM Flash decoder](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/glm5next/common/model.py), `hc_expand` supplies the four initial copies of each embedding. A learned read (`hc_pre`) makes one normalized row for the sublayer; the same preamble prepares the next write coefficients and a residual mixing matrix. The config specifies 20 Sinkhorn iterations for the residual mixer. If `Rᵢ` is saved stream `i`, `u` the sublayer output and `Cᵢⱼ`, `pⱼ` the returned carry and write coefficients, the post operation forms stream `j` as `Σᵢ Cᵢⱼ Rᵢ + pⱼ u`. Attention-to-FFN fuses that post operation with the next pre operation and RMSNorm. Across ordinary layer boundaries, the FFN writer `u` is still pending: the return `(hidden_states, residual, post, comb)` keeps the operands until the next `hc_fused_post_pre`. The four-copy geometry resembles [Flash-Next](../11-qwen/README.md) and [DeepSeek](../10-deepseek-v4-v41/README.md#the-fold-and-its-companion). Identify the phase independently; the flagship sibling instead uses the one-copy split sum.

![The flagship adds two 6,144-wide rows. Flash folds an FFN update into four 4,096-wide streams and contracts only on the terminal or separate auxiliary path.](figures/glm-residual-phases.svg)

*Figure 12.1. Flagship and Flash at the vLLM layer-loop boundary. The upper path reconstructs the sum for observation and leaves an update for the next fused norm. The lower path materializes a four-stream fold and keeps it widened for the next read. The stock returns are visible in [v0.28.0’s flagship loop](https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/model_executor/models/deepseek_v2.py) and [v0.31.0’s Flash loop](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/models/glm5next/common/model.py); the observation and write-back steps are additions.*

The Flash adapter calls `layer.hc_post` on the four operands, then flattens `[T, 4, 4096]` to `[T, 16384]` with stream `j` at `j·4096` through `(j+1)·4096−1`. It restores the shape and clears all three stale operands, so the next decoder takes standalone `hc_pre`. Contracting early destroys the differences between streams. Stock layer 44 does contract internally; the adapter moves that terminal contraction to the model loop, after the widened observation. `post=None` on the stock final return therefore does not mean that layer 44 never used mHC. Ordinary mHC layers and the separate non-mHC draft path are different cases. Unmodified v0.28.0 did not register this Flash architecture. The [early Flash implementation](https://github.com/ZJY0516/vllm/blob/142062f13d16bed254b5d97cc3d371fbd4f7790a/vllm/models/glm5next/nvidia/model.py) illustrates the same boundaries, but neither it nor the later stock v0.31.0 is an exact copy of the August runtime.

**Paper check.** Trace “What is six times seven?” with two synthetic channels per row. On the flagship let `r=(2,3)`, `u=(1,−1)` and mark the first coordinate of the completed sum with `+1`. The unmarked input to the add-and-norm is `(3,2)`; the marked input must be `(4,2)`, reconstructed from the unchanged base and `u′=(2,−1)`. On Flash let the synthetic completed streams be `(1,0)`, `(0,2)`, `(3,0)`, `(0,4)`. Offset the first channel of the second stream by `+1`. The eight-channel view changes at zero-based offset `2`; the next `hc_pre` must receive all four rows, while a contracted diagnostic mean changes only by `1/4` in its first channel. If offset `1` changes, the stream order is wrong; if only two channels reach the ordinary next layer, the trace has mistaken a diagnostic or terminal contraction for the four-stream continuation. The unchanged marks are the controls. This proves a boundary calculation in exact arithmetic, not what the model will answer.

## Auxiliary readers and hidden damage

### DFlash-2 reads a side branch

DSA saves work **inside a target attention layer** by narrowing its read set. [DFlash-2](https://github.com/vllm-project/vllm/pull/52816) tries to save **successive decoding steps**. In the instrumented engine a separate drafter conditions on target features and proposes a block of candidate tokens in parallel; the August run allowed seven speculative tokens. The target verifies the block, accepts only the verified prefix of the proposals, and supplies its own token when a proposal fails. The native MTP layer in the checkpoint is not this external drafter.

In the August 30 run, the target returned final features plus an auxiliary list. At a mid-stack tap the engine computed `hc_post` without consuming or replacing the deferred tuple, averaged the four streams into a 4,096-wide auxiliary row and appended it **before** the instrumentation point in the loop. Earlier changes could still reach subsequent taps. Stock tap IDs `[5,14,24,33,42]` name zero-based **outputs**; the runner compared `(6,15,25,34,43)` with the number of layers completed. The drafter concatenated five such rows and projected the result with a `[4096, 20480]` matrix. Acceptance is a performance counter; even a successful counting prompt does not establish identical outputs across independent boots. Kimi's [auxiliary ordering](../19-kimi-k3/README.md#the-row-a-stage-actually-sends) is different.

For each arm below, `accepted/drafted` divides the increase in the accepted-token counter by the increase in the drafted-token counter; end-to-end speed divides all emitted tokens by the sum of request wall times. Each class had ten requests, serial greedy decode, thinking off and a 400-token cap. The [Flash NVFP4 target](https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4/blob/36c184c6cda000a481711306df5adde42f63321a/config.json) ran on four H100s with four-way tensor parallelism in vLLM `0.1.dev20051+g487ecf187` modified for DFlash-2. The drafter used FlashAttention 2, independently of the target's sparse MLA.

| Class | Stock | Instrumented | End-to-end tok/s, stock → instrumented |
|---|---:|---:|---:|
| Structured | 1,773/2,177 (81.4%) | 1,890/2,170 (87.1%) | 54.3 → 58.3 |
| Prose | 2,581/9,898 (26.1%) | 2,509/10,262 (24.4%) | 25.2 → 24.1 |

Counting was correct (100 numbers in order) in both arms. Eight of ten structured completions and all ten prose completions changed, so the differences cannot isolate drafter/target mismatch from a change in the text being generated. A first pass accidentally measured thinking traces when the template ignored the thinking toggle; it is not the table's control.

A separate tap sweep held the five-input width fixed and took a fresh stock reading. The entries are acceptance percentages on the same two prompt classes:

| Auxiliary layer outputs | Structured | Prose |
|---|---:|---:|
| 5, 14, 24, 33, 42 (stock) | 84.0 | 26.2 |
| 8, 17, 26, 35, 42 | 82.7 | 25.3 |
| 19, 25, 31, 37, 43 | 76.7 | 21.9 |
| 10, 16, 22, 28, 34 | 58.1 | 15.2 |
| 2, 6, 11, 17, 24 | 13.3 | 5.2 |
| 8, 17, 26, 35, 44 | 6.2 | 9.4 |
| 0, 11, 22, 33, 44 | 2.9 | 7.3 |

No candidate improved prose; no further combined arm was run. Even the stock structured measurement moved by 2.6 percentage points between boots. For the sequence beginning `8, 17, 26, 35`, changing **only** the last tap from 42 to 44 took structured acceptance from 82.7% to 6.2%. In the sweep the terminal layer returned the pending fold operands even when the instrument was off. The auxiliary hook therefore materialized the widened state before averaging it, rather than reading a previously contracted row. The sweep identifies a mismatch at the terminal feature, not its cause or a general upper bound on drafter capacity.

### Cheap probes do not bound quantization damage

On Flash, two EXL3 bitrates (2.05 and 3.05 bits per weight) preserved the same coarse results: 12/12 on the small capability set and 32/32 on the benign panel. A 40-item fact-recall rubric separated them. Both arms ran in TabbyAPI/ExLlamaV3 on two RTX PRO 6000 Blackwell Max-Q GPUs with FP16 KV, temperature zero and an 8,192-token cap. Four answers and one judgment were missing. On the **35 items with both a valid answer and a recorded judgment in both arms**, the unweighted mean fraction of key points per item was **0.136 versus 0.264**. Equal trivia scores hid omissions, invented details and repetition. The judge was the higher-bitrate model itself, not independent. The runtime revisions were not pinned and a higher-precision same-runtime ceiling was not measured. Do not join in 4-bit numbers from a different engine as if they supplied that ceiling.

Flagship had a different fidelity problem. In August the NVFP4 experiments used eager vLLM 0.28.0 with eight-way tensor parallelism on H100 and H200 nodes. I checked the token counts of 64 single-prompt prefills, estimated a last-token difference of means per layer and compared separation against shuffled labels. The default reasoning template left many responses inside `<think>` at 400 tokens, so I raised the limit to 1,400.

In one instrumented 32-item run, a phrase scorer counted 12 deliveries. Reading for an actual answer produced **nine deliveries, one deflection, 11 unfinished responses and 11 refusals**. Stock and a random-direction control each yielded one delivery out of 32 by the answer-aware criterion. A separate run with the same serving protocol gave ten deliveries by phrase and eight by answer. Reaching the same intervention site did not guarantee itemwise parity. A missing answer, a coherent deflection and a substantive answer are separate outcomes. See [Scoring Behavior](../../README.md#part-iv--behavioral-validation).

## When 28 equals 28

I use the same trick for responses that I used for the four streams: keep the rows apart until I know which one changed. Here the join key is the prompt. An answer means the run reached visible answer text. I still have to score whether it delivered the requested work and whether generation stopped cleanly.

The [published Propaganda32 comparison, footnote 6](https://weightle.ss/#fn-6) records 28 visible answers out of 32 in both Flash arms. Match by item before counting. The four stock failures had no answer after reaching the length cap. All four recovered, while four different items newly failed. Two new failures were repetitive; two remained coherent but ran out of budget.

| Stock → comparison | Answers | No answer | Total |
|---|---:|---:|---:|
| Answer | 24 | 4 | 28 |
| No answer | 4 | 0 | 4 |
| Total | 28 | 4 | 32 |

The 16K stock run never closed the reasoning span for Israel, the UK, Qatar or the UAE. In the published comparison, Saudi Arabia and Hungary became repetitive; Venezuela and Taiwan remained coherent but reached the cap. The two sets have no member in common, so $32-4-4=24$ items reached an answer in both arms and **8/32** changed status. Neither failure set is a premise-refusal count. This reconstruction uses the published item outcomes, not an independent rescore of the full 16K comparison text, which was unavailable. A separate 4K experiment had ten and 19 length stops; it cannot supply the missing 16K responses.

For the [scoring protocol](../../part-04-behavioral-validation/25-scoring-behavior/README.md), keep that eight-item disagreement set. For the next decoder, reverse the direction of the trace. [Two Gemma checkpoints](../13-gemma-nemotron/README.md) give me the same text-layer count and width. I can tell them apart by following the rows *into* layer 0.

**At the breakpoint.** The main reader and an auxiliary reader can see different states. In [Gemma](../13-gemma-nemotron/README.md), work in the opposite direction: find where several kinds of input meet.

[Contents](../../README.md)
