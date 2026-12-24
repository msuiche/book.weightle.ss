# 17. ByteDance Ouro: A Gate That Never Exits Early

A visit counter records 192 layer calls in a forward. An offline probe reports an expected depth of 3.386 passes. At 48 layers per pass, why doesn’t the counter report about 163 calls? Trace the exit score until it reaches something that can actually prevent a layer from running.

## 17.1 Four passes over 48 shared layers

The Ouro authors [date the paper and public weight release](https://ouro-llm.github.io/#news) to October 29, 2025, earlier than [Nanbeige4.2](../16-nanbeige/README.md). The [LoopLM paper](https://arxiv.org/abs/2510.25741) describes learning depth allocation with an entropy-regularized objective during pretraining. That is a claim about the trained model and its objective. The execution claim below comes from the pinned code, and concerns the base `ByteDance/Ouro-2.6B`, not its Thinking sibling.

![Ouro-2.6B topology showing four visits to the same stack, an exit-gate readout, and the final output path.](../../figures/ouro-architecture.svg)

*Figure 17.1. The inset marks a learned readout, not a jump out of the serving loop. The stack drawing simplifies the block norms; the gate in the reference code reads the normalized pass end, and vLLM does not call it. Source: [Weightless’s Ouro follow-up](https://weightle.ss/blog/steering-a-loop-control-vectors-meet-the-looped-transformer/#the-day-after-ouro-answers-the-depth-question).*

**Static check.** In the [pinned base config](https://huggingface.co/ByteDance/Ouro-2.6B/blob/1ed04250da1a9936042725d302e81c8fa2ab5abd/config.json), count 48 `full_attention` entries and check `total_ut_steps=4` alongside `early_exit_threshold=1.0`. These fields do different jobs. The dense 2.6B-class checkpoint has a 2,048-wide single stream, 16 query and 16 KV heads of width 128 (full multi-head attention), a dense 5,632-wide SwiGLU MLP and untied 49,152-entry input and output tables. No expert router or widened stream is in this backbone. RoPE uses theta 1,000,000 and the configured context ceiling is 65,536 positions. The base tokenizer uses BOS=EOS=0 (`<|endoftext|>`); the archived ChatML generation prefix opens an assistant turn without a thinking block.

In the [reference source](https://huggingface.co/ByteDance/Ouro-2.6B/blob/1ed04250da1a9936042725d302e81c8fa2ab5abd/modeling_ouro.py), the decoder returns a completed `[B,T,2048]` row per position. The [vLLM v0.26.0 implementation](https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/model_executor/models/ouro.py) packs the Q/K/V and MLP gate/up weights, but does not replicate their parameters across passes. The vLLM block is sandwich-normed: `input_layernorm` precedes attention; `input_layernorm_2` normalizes the attention write before the skip add. `post_attention_layernorm` fuses that add with the MLP input norm. `post_attention_layernorm_2` normalizes the MLP write; the block returns it with the post-attention residual still separate. The next block folds the two in its input norm, or `OuroModel.norm(hidden_states, residual)` does so at the end of the pass. The archived tap materializes the sum immediately after the block, **before** the pass-end norm, and indexes it by visit.

Within each physical attention module, `qkv_proj` computes fresh vectors and RoPE uses the same token positions on every visit. `self.attn[current_ut]` consumes those vectors and writes K and V to the cache identified by prefix `current_ut × 48 + physical_layer`. In the reference source the same arithmetic supplies the slot to `UniversalTransformerCache.update`. Physical layer 9 therefore writes slots 9, 57, 105 and 153. Those histories persist across tokens; they are not four aliases of one cache. At BF16 and TP=1 the 192 slots cost `192 × 2 × 16 × 128 × 2 = 1,572,864` bytes per cached token (1.5 MiB), excluding metadata and page rounding. A 4,096-token sequence costs 6 GiB in payload alone. Prefill and decode use the same visit layout: prefill writes many positions; decode adds a new position to each history. The study did not use a speculative decoder or a separate MTP stack.

## 17.2 Predicted depth versus executed work

Follow the reference caller. `OuroModel.forward` unconditionally iterates `range(self.total_ut_steps)`. At every pass end, it normalizes the row, saves it and evaluates the affine `early_exit_gate` (`2048 → 1`, with bias). Only **after the backbone returns** does `OuroForCausalLM.forward` build the per-position exit distribution and choose what to feed the output projection.

Given gate logit $g_i$ at pass $i$, $\lambda_i=\operatorname{sigmoid}(g_i)$ is the probability of exiting there **given no earlier exit**. This conditional probability is called a hazard. For example, pass 2 gets a fraction $\lambda_2$ of what pass 1 left over: $p_2=(1-\lambda_1)\lambda_2$. In general, $p_i=\lambda_i\prod_{j<i}(1-\lambda_j)$ for passes 1–3. Pass 4 takes the remaining mass, whatever the fourth logit says. The expected depth $\sum_{i=1}^{4}i p_i$ summarizes the distribution. It tells us neither which row the caller selected nor how many passes ran.

An in-range, zero-based `exit_at_step` selects a saved state. Otherwise, a set threshold selects the first state whose cumulative probability reaches that threshold, with a fallback to the last state. The weighted-logit option is reached only when neither selection takes precedence; passing `None` for the threshold uses the configuration value. At the shipped threshold of 1.0 the intended readout is the final pass; even a lower threshold in this source can change the selected state **without shortening the forward**. In vLLM, `OuroModel.forward` defines no exit branch: it loops exactly `total_ut_steps` times, resets the decomposed residual at each pass start, folds and normalizes at each pass end, then returns the final state to `compute_logits`. There is an `early_exit_gate` parameter module in the vLLM model, but no gate call in that forward. Support merged on October 30, 2025 and [was removed from upstream on July 25, 2026](https://github.com/vllm-project/vllm/pull/49786); the study used the last native release, v0.26.0, not the newer Nanbeige nightly.

**Controlled trace.** Use one prompt, “What is two plus three?”, and monitor layer 0, its cache prefix, the gate call and the pass index feeding the head. To check the arithmetic independently of weights, substitute illustrative hazards of 0.5 at the first three decisions in a local reference trace. The masses are `(0.5, 0.25, 0.125, 0.125)` and expected depth is 1.875 passes. At a threshold of 0.75 the cumulative mass first reaches the threshold on pass 2 (`0.5 + 0.25`). The head should read pass 2, yet layer 0 should appear four times with cache slots 0, 48, 96 and 144.

In stock vLLM, predict four appearances, no gate invocation and the pass-4 state at the head. A missing later cache write in the reference trace, or a gate invocation in vLLM, would falsify the corresponding implementation claim. This is an illustrative control, not a measured speed or model-quality result.

## 17.3 What a prefill distribution cannot tell us about decode

In September we ran the BF16 base model on vLLM v0.26.0’s V2 runner, one prompt per forward. We paired stock and perturbed prefills by prompt, 32 in each of three sets. For the perturbation we removed the component of the completed residual along a unit direction fitted separately for each visit. The probe first added the pending update and residual in engine precision, then saved FP32 last-token and mean rows, each pooling giving `[192,2048]` per prompt. **Capture preceded the change at that visit.** A perturbed row therefore includes effects of earlier changes but not the immediate write at that hook.

To reconstruct the gate **offline**, take the last prompt row at visits 47, 95, 143 and 191. Apply the checkpoint’s pass-end RMSNorm in FP32, then the gate weights and bias. Compute each prompt’s four masses and entropy before averaging. These probabilities are not counts of observed exits, and the calculation is neither a gate call inside vLLM nor a bit-for-bit reference trace.

| Prefill condition (96 matched prompts) | $p_1$ | $p_2$ | $p_3$ | $p_4$ | Mean expected passes | Mean entropy, nats |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 0.0007 | 0.0978 | 0.4161 | 0.4854 | 3.3862 | 0.9242 |
| Perturbed | 0.0006 | 0.0890 | 0.4187 | 0.4917 | 3.4015 | 0.9094 |

The paired mean change was +0.0153 passes; the largest absolute prompt-level change was 0.1347. Both captures saw a distribution concentrated late. This bounds what was observed at one position under one perturbation; it does not prove independence, orthogonality, or a zero effect. Stock was captured on L40S and the paired perturbed data on H100, in separate boots. Prompt pairing does not control that hardware difference. The tap excludes decode. A new trace would have to distinguish the first sampled token, whose logits come from prefill, from subsequent generated-token forwards. For each latter position keep the token identity, four pass-end rows, cache writes and readout decision; do not infer an exit from a short completion. A genuinely depth-adaptive engine would additionally need to explain how later-depth queries consume history for earlier tokens whose later-depth KV rows were never produced.

**Does the residual contrast repeat?** We fitted the binary contrast with 32 prompts per class. Unlike [Nanbeige](../16-nanbeige/README.md#163-distinguish-pass-asymmetry-from-a-pooling-artifact), both poolings passed the within-corpus split-half shuffled-label check at all 192 steps. A separate calculation on the full data gave a larger median raw projected gap for the last row than for the mean (2.160 versus 0.646). With last-row pooling the median same-layer direction cosine over 48 pairs was 0.516 for passes 1–2 and 0.976 for passes 3–4. Neither the similarity of late directions nor the gate score tells us what would happen if we skipped a pass.

**Did generation finish?** Stock and the main comparison ran on L40S in separate processes, with greedy decoding and a 4,096-token cap. Both received 32/32 benign answer labels, but clean stops were 28 and 31 respectively. Some stock outputs continued the conversation. The strongest perturbation produced 96/96 degenerate outputs with no clean stops across three panels. A near-stable gate statistic in the paired prefill test says nothing about the quality of those outputs. We did not test the Thinking variant, a random-direction generation control, a broader capability panel or a llama.cpp consumer.

## 17.4 A self-copy that changed the row

The first [register exchange](../15-looped-transformers/README.md#the-same-register-on-nanbeige-and-ouro)
on Ouro failed before we introduced another prompt's state. In this
December 22 experiment we ran the non-Thinking base model on one H100
with piecewise CUDA graphs. We saved
a stock row at visit 47 and copied it back into the same computation.
Of the 6,144 values checked across the two 2,048-wide addends and the
normalized output, 590 differed. The largest absolute difference was
0.015625. A correct-looking answer would have been a poor test of
that copy.

A compiled kernel can carry extra precision between operations that
would otherwise store a BF16 intermediate and load it again. A probe
that writes the intermediate to memory can force a rounding step.
We kept CUDA graphs enabled and asked [TorchInductor](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_inductor/config.py#L2515-L2523)
to preserve intermediate precision casts. With that setting, all
48 self-copies matched stock exactly at every recorded visit and on
every generated token. The result is consistent with cast elimination;
it does not identify a particular fused instruction. We discarded the
failed run and used stock from the corrected run for every comparison.

At each pass end we saved the two addends and the output of the
pass norm. Use the [pre-normalization distances](../15-looped-transformers/data/carry/ouro/distances.csv)
first. Reconstruct each sum from the saved addends, measure its
distance from the corresponding stock sum and compare that distance
with the gap between the clean peers at the same visit.

| Visit | Median distance from stock | Median clean gap | Median ratio |
|---|---:|---:|---:|
| 47 | 0.555 | 0.555 | 100% |
| 95 | 0.208 | 5.025 | 4.26% |
| 143 | 0.157 | 4.131 | 3.79% |
| 191 | 0.155 | 3.418 | 4.63% |

From the third pass to the fourth, the ratio rose in 45 of 48 cases. The
distance from stock rose in only 27. The clean gap shrank in all 48.
That gap is the denominator: a row can move closer to stock and still
cover a larger fraction of the shrinking gap. A rising ratio alone
would be weak evidence that the donor's state was reappearing.

Stock, self-copy and opposite-status exchange each scored 46/48.
All 144 outputs stopped and neither copy changed any output IDs.
All four passes ran even on the two confirmed codes, `501` and `593`,
that Ouro consistently marked `UNKNOWN`. We observed no intermediate
answer and no decision to stop early. A trace of changing distances
cannot tell us whether the fourth pass was necessary to produce the reply.

I had to inspect the consumer of a score to find out whether it changed control flow. In [Hy4](../18-hy4/README.md#182-mla-writers-and-the-missing-linear-attention-target) the same check catches a subtler mistake. A collective runs on every device. Which buffer does the next instruction read?

**At the breakpoint.** Count the calls even when the model exposes a convincing exit score. In [Hy4](../18-hy4/README.md), check the merge itself before trusting a familiar module name.

[Compare Nanbeige’s fixed second pass](../16-nanbeige/README.md) · [Schedules and visit indices](../15-looped-transformers/README.md) · [Contents](../../README.md)
