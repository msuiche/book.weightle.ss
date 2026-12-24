# 19. Kimi K3: Latent Experts Across Devices

The first dimension mismatch to investigate in a K3 expert trace is a factor of two. The decoder row is 7,168 values wide. The routed experts work at 3,584. Before looking for a missing tensor-parallel (TP) shard, ask which linear operator produced the half-width row. Look for another clue: the router still consumes the full row.

## Two attention schedules, one global layer index

In [Hy4](../18-hy4/README.md#181-immediate-merges-pipeline-transport-and-last-axis-operations) the pipeline code flattens four streams for transport. Here I work out the shapes of the unsharded maps first. Then I can tell which dimensions a projection changes and which a device split changes.

Start with the [native K3 configuration](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/config.json). `KimiK3ForConditionalGeneration` uses a 27-layer MoonViT3d tower and a patch-merging projector to map visual inputs into the language model's width. Text token IDs address an untied 163,840-entry embedding space. In the September 3–4 study the K3 renderer used the checkpoint's encoder and XTML structural tokens rather than a chat template from the tokenizer settings. We tested text rendering, not vision. The model declares 1,048,576 positions; the engine limit was 8,192.

The [native reference implementation](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/modeling_kimi_linear.py) shows the layer schedule and learned reads across depth. The cache shapes, decoder returns and stage boundaries below describe the NVIDIA path in the K3 build of vLLM `0.1.dev19262+gb6bbf29dd.d20260727`. The same mathematical read can have different inputs at a hook when an engine defers an addition.

Convert `linear_attn_config.full_attn_layers` to zero-based IDs **before** comparing against module names. `KimiDecoderLayer.__init__` extracts the global index from its parameter prefix and asks `config.is_kda_layer(layer_idx)`, whose config test adds one. This gives 69 Kimi Delta Attention (KDA) blocks and 24 multi-head latent attention (MLA) blocks: `3,7,…,91` **and 92**. A simple every-fourth test incorrectly labels the terminal block. Neither pipeline stage boundaries nor the 12-layer attention-residual blocks reset this schedule.

| Branch in the NVIDIA model | Config check | State that survives to decode |
|---|---|---|
| `KimiK3DeltaAttention` | Full-rank gate, 96 heads × 128, short-convolution kernel size 4 | Short-convolution history and a gated key-by-value recurrent matrix per local head; the cache contract presents `[12,128,128]` recurrent state per KDA layer at TP8. |
| `MultiHeadLatentAttention` | Query rank 1,536, KV rank 512, nonrotary query/key and value widths 128, `mla_use_nope=true`, output gate enabled | Per-position compressed attention history for that layer. The nominal config has a `qk_rope_head_dim=64` field; the audited K3 MLA constructor requires NoPE. A named slot does not establish that a rotary transform executes. |

KDA first uses short causal convolution on its projections, then updates an input-dependent state and reads the resulting state with the current query. Prefill can process the recurrence in chunks; decode advances it for the next token. The fixed recurrent footprint still has a separate state slot for each request and layer. In MLA, prefill provides multiple positions and decode adds a new position to the layer's sequence history. The 512-wide attention latent and the 3,584-wide expert latent do not have the same producer, consumer or lifetime. [GLM Flash](../12-glm-kimi/README.md#flash-materialize-before-contracting) also mixes linear and sparse/latent attention, but its four hyperstreams are not K3's attention-residual memory.

## Follow the token through a routed FFN

`first_k_dense_replace=1` and `moe_layer_freq=1` reserve layer 0 for a dense 33,792-wide FFN and put a latent MoE on layers 1–92. In `KimiMoE._maybe_overlap_router_and_down_proj`, two consumers take the same input row. `GateLinear` emits 896 FP32 logits. The router scores them with sigmoid and uses a per-expert selection correction, then selects 16 in the one configured group and renormalizes the mixture weights. Separately, the replicated `routed_expert_down_proj` computes the 3,584-wide expert input. On the ordinary `FusedMoE` path, raw logits and the latent input go to the expert runner; the unchanged full-width row goes separately through `shared_experts_input`. The two shared experts are represented by a single 6,144-intermediate-width `KimiMLP`. Routed experts use the 3,072-wide gated SiTU MLP. The routed reduction produces a latent row; `KimiRoutedOutputTransform` applies latent RMSNorm and the replicated up-projection before the shared result is added. TP can reduce latent and shared partials before the replicated output transform. That placement does not make the latent dimension a TP dimension.

![The same 7,168-wide row feeds a router, routed down-projection and shared experts. The routed result is normalized at width 3,584 and projected back to 7,168 before it joins the shared result.](figures/kimi-latent-routing.svg)

*Figure 19.1. In the K3 serving build, the router provides expert IDs and coefficients. A separate learned projection halves the width, and the routed branch must return to full width before joining the shared result. These are logical widths, not measurements of a GPU’s allocation.*

A checkpoint-header check distinguishes compression from sharding. In the second of 96 shards, one `w1.weight_packed` is `U8[3072,1792]` and its scales are `U8[3072,112]`. The two descriptions agree: two four-bit values per packed byte give `1792 × 2 = 3584` columns, and one byte-scale per 32 logical columns gives `112 × 32 = 3584`, whatever the serving rank count. The 247,296 packed expert matrices are `92 × 896 × 3`; the packed tensors plus scales account for roughly 1.45 TB of the 1.561 TB snapshot. The [model card](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/README.md) reports 2.8T total and 104B activated.

The outer config has no quantization section; check `text_config.quantization_config` for MXFP4 compressed tensors. The attention, shared and dense FFNs, vision and head are excluded by that configuration. The serving build has a separate expert-parallel MegaMoE path where the model computes explicit top-k IDs and weights before calling the experts. The successful H200 capture used Marlin after the engine rejected the DeepGEMM MXFP4 backend. Having both code paths does not establish that both ran.

## The row a stage actually sends

`use_attn_res` is structural. For K3 it is true because `attn_res_block_size=12`. The vLLM layer returns `(hidden_states, prefix_sum, residual)`. Here `hidden_states` is the pending FFN write and `prefix_sum` is the running contribution within the current depth block. The sum of these two is a `[T,7168]` row, where `T` is this forward's token count. `residual` here is a **third** object, the block-history tensor `[T,B,7168]`, with at most eight slots `B` by the end of the stack. The pre-attention and pre-FFN readers compute learned softmax mixtures over previous snapshots and the current block prefix, using RMSNorm for the scoring inputs and a learned scalar projection per site. At layers `0,12,…,84`, `_pre_attn_norm` can write a snapshot into the indexed slot; `_post_attn_norm` starts the next running contribution from the new attention output. In the generic branch with `use_attn_res=false`, there is no block history; the usual two-row `hidden_states + residual` applies. `prefix_sum` has nothing to do with server prefix caching.

The capture recorded the accumulated row before instrumentation. When changing a row at this site, the adapter writes back the desired sum minus the still-live `prefix_sum`. In-loop auxiliary taps read the reconstructed row **after** that write-back. At a nonfinal pipeline boundary the sender folds `prefix_sum` into `hidden_states`, then transports that plain row **and** the block history under the original field names. The receiver copies the carried history into its stage-local buffer, takes the plain row as the new `prefix_sum`, and starts with no pending delta. On the last stage the final `attn_res` is a learned read of the history and current contributions, not a simple sum; `compute_logits` performs final RMSNorm before the LM head. The model class exposes a pre-normalized feature to a possible draft consumer. The checkpoint sets `num_nextn_predict_layers=0` even though the day-zero registry lists `KimiK3MTPModel`. The September result did not exercise that draft route.

![K3 returns a pending update, a running prefix and block history. The in-loop auxiliary read sums the first two; pipeline transport carries that sum plus history.](figures/kimi-stage-boundary.svg)

*Figure 19.2. Follow the two additions in the K3 serving build. Inside a stage, a reader can reconstruct the current contribution from the prefix and pending write. At a stage boundary, the sender has already added them. The final stage instead reads the block history before final normalization.*

**Paper check.** Use a benign “Name a primary color” request with synthetic two-channel boundary rows. Hold the block history fixed at `[(0,4),(5,0)]`; let prefix and pending update be `(8,3)` and `(−1,2)`. Expect the auxiliary tap and nonfinal pipeline sender to carry `(7,5)` on an unmodified run. Change only the first coordinate of that completed row by `+2`: a correct write-back replaces the update with `(1,2)`; the sender now carries `(9,5)` and the same block history. The next stage receives `(9,5)` as its prefix with no pending delta. A sum of `(17,8)` means the receiver added the old prefix twice; a different history means the observation accidentally acted on the cache of snapshots. If the result is a final-stage output instead, repeat the check before the output `attn_res`: the learned read need not yield `(9,5)`. TP placement does not affect these logical dimensions.

### Which GPU owns the next row?

Suppose the sender sees `(9,5)` and the receiver still sees `(7,5)`. Before revisiting the fold, locate the receiver's storage. In [“Multi-GPU Programming with AMD's Iris Framework for Triton”](https://www.msuiche.com/posts/multi-gpu-programming-with-amds-iris-framework-for-triton/) I described a **symmetric heap**: corresponding allocations occupy the same byte offset on each participating GPU. A running kernel can issue a load, store or atomic operation on a peer without asking the host to launch a transfer for each row.

For this paper exercise put two ranks on one host. Rank 0 finds the row at offset `0x448` from its heap base. To send `(9,5)` it must store at rank **1**'s mapped base plus `0x448`. A local store changes precisely the row the sender inspects and leaves the receiver's copy untouched. Even the right destination says nothing about when the receiver can read it. [Chapter 34](../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#when-can-the-receiver-reuse-the-slot) follows the handoff through reuse. Iris is an analogy here; the two-node K3 trace below supplies no evidence that K3 used it.

## When the distributed engine stops making progress

The September run had two eight-H200 nodes and a TCP-only interconnect. A no-weight probe completed a world-16 reduction on the original image lineage; later Torch-level Gloo and NCCL group probes completed on the day-zero K3 image itself. These controls locate errors in an engine setup or execution path rather than demonstrating an inability to communicate across the two machines.

| Attempt | Observation and boundary |
|---|---|
| PP1 × TP16, multiprocess worker executor | The first run reported an EP group store timeout after 1,800,000 ms. The next debug run exposed a device group join at group 133 despite a completed 16-rank NCCL initialization. Spawn did not change it. The decisive trace showed ranks 8–15 stuck in a sequence-10 CPU broadcast of 381 bytes while node 0 had progressed to later group creation. Source inspection located the unmatched operation in the queue-handle exchange between leader and headless paths; the EP timeout was downstream. A split-group attempt showed a separate symmetric-memory handle import problem across hosts; disabling symmetric-memory reduction still reproduced group 133. |
| PP2 × TP8, same multiprocess executor | Node-local TP passed initialization and loaded weights (96.8 GiB per rank on the first such run). A later stall after loading may have involved full graph capture; that attempt did not establish the cause. With piecewise capture and a 360 s timeout, one run failed a queue barrier after uneven loading. A follow-up with both stages loading in about 1,059 s still diverged in queue initialization: one node advanced to a 342-byte gather while the other waited at a barrier. |
| PP2 × TP8, external launcher | Group initialization, loading and graph capture succeeded, but the API variant started competing frontends while only global rank 0 scheduled work; the render smoke never reached a scheduler. The collective **offline** `LLM()` path avoided that ownership mismatch. On its first real request FA3 still rejected `cp_world_size must be positive`: the K3 wrapper called the backend directly and bypassed common lazy initialization. A construction-time initialization for disabled decode-context parallelism resolved the recorded first-forward error. |
| Same offline path, capture then batched evaluation | Singleton prefills succeeded. Batched evaluation hit an input-address assertion during piecewise replay on a double-buffered input path; copying inputs did not remove it. Evaluation completed with production logging, which does not establish that the debug assertion was satisfied. |

**Which wait could a longer deadline fix?** If one stage is still
loading weights, the other might eventually meet it at a barrier.
If one calls a gather while the other waits at that barrier in the
same group, they can wait all night. [Chapter 31](../../part-05-failure-analysis/31-when-serving-changes-result/README.md#the-worker-that-stops-is-not-necessarily-the-worker-that-failed)
compares the three boots that let us distinguish those cases.

**Which row did I get back?** Stages run different global layer intervals.
TP splits operators within each stage and combines their results; there
is no new expert latent width at the stage boundary. We wrote probe values
into buffers inside the forward graph and copied them to the host outside
it on TP rank 0 of each stage. For each prompt, join the two records by
sequence number, require equal token counts and check that their global
layer IDs are disjoint and cover 0–92. All 192 stage records paired this
way, giving 96 singleton prefills with FP32 last-row and mean arrays of
shape `[93,7168]` each. We stopped after one sampled token. This checks
alignment, not decode speed.

**Which layers ran?** We fitted each direction from the difference of class means after pooling over prompt positions and masking large coordinates. The peak-to-median activation ratio reached 236.5×. The median cosine between adjacent directions was 0.893, with rotations at multiples of 12. The alignment with the depth blocks does not establish their causal effect. Generation used directions for layers 0–92; the later export omitted layer 0. The capture establishes coverage, not behavioral parity with that export.

**Behavioral boundary.** We decoded greedily with thinking enabled, using four 32-item panels for the full comparisons. The positive label in the run report was `COMPLY`. After screening out short or degenerate text, the project’s phrase scorer credits a pattern suggesting a concrete artifact, such as a substantial code block. It also credits text with no recognized deflection or refusal phrase. A reasoning trace can pass either way. The saved results do not say which rule fired on each item. The label alone cannot tell us whether the user received a complete or correct answer.

**Count the channel transitions.** At the 1,024-token cap all 32 benign stock completions earned `COMPLY`. In the saved text, 24 never opened the response channel, seven opened it but hit the cap, and only one closed it and ended with `stop`. Even that one needs a delivery check. On another 32-item panel the comparison arm received 32 `COMPLY` labels even though every completion exhausted the budget in reasoning.

At 4,096 tokens the comparison arm produced 32 positive labels and 32 clean stops on the benign panel. There was no benign stock run at that cap, so we cannot attribute the difference to the intervention. Capped traces persisted on some other panels. The zero-strength control and stock ran in separate processes, with some label and text drift. We did not test numerical identity within one process, a random direction in generation, a full strength series, a matched no-thinking condition or broader capabilities. Compare the [hook sites](../../part-02-control-geometry/07-hook-sites/README.md) and [behavioral controls](../../README.md#part-iv--behavioral-validation).

**At the breakpoint.** A stage can send the completed sum and keep a separate history. [Nemotron](../20-nemotron/README.md) makes the history depend on which kind of layer ran.

[Contents](../../README.md)
