# 16. Nanbeige: Shared Weights, Separate Caches

Set a breakpoint on physical layer 9 in Nanbeige4.2-3B. Two calls reach the same parameter tensors for one token. Would it be safe to reuse the first call’s cached keys for the second? To answer, follow the input to the key projection, then follow the result into the cache. The weight address alone tells you neither.

## 16.1 Reconstruct the double pass and inter-loop norm

Nanbeige Lab’s [July 2026 report](https://arxiv.org/abs/2607.22083) describes a compact agentic model pretrained from scratch with a repeated stack. The “3B” in the name counts non-embedding parameters, rounded; the examined BF16 snapshot inventories 4,169,800,704 parameters including the untied input and output tables, about 8.36 GB for the two shards. It is dense: the recurrence reuses that inventory, with no expert router to select a subset of weights. Nanbeige was the first looped model we studied in September, not the first one with public weights. [Ouro’s authors released its weights in October 2025](https://ouro-llm.github.io/#news).

![Nanbeige4.2-3B decoder with a repeated dense stack, an inter-pass normalization, and independent KV slots for both visits.](../../figures/nanbeige-architecture.svg)

*Figure 16.1. Read from the embedding upward. The green stack is reused; the normalization on its return path separates the visits. The additions show logical residuals rather than the fused engine’s return values. Source: [Weightless’s loop study](https://weightle.ss/blog/steering-a-loop-control-vectors-meet-the-looped-transformer/). The later architecture options named in the figure are not enabled in this checkpoint.*

**Static check.** Open the [pinned `config.json`](https://huggingface.co/Nanbeige/Nanbeige4.2-3B/blob/3384e426066d1a49c3aea90a7190b81260a6533f/config.json) alongside [`modeling_nanbeige.py`](https://huggingface.co/Nanbeige/Nanbeige4.2-3B/blob/3384e426066d1a49c3aea90a7190b81260a6533f/modeling_nanbeige.py). `_get_num_loops()` returns `num_loops=2`: the alternative `loop_loss_weights` list is empty and `enable_double_loop_split` defaults to false. `_get_layer_execution_order()` supplies layers 0–21 in order on both passes. `skip_loop_final_norm=false` puts the *same* RMSNorm module at the end of each pass. The first normalized output is the input to layer 0 again; the second goes to the untied language-model head. There is no learned exit hazard on that path. The reference source also contains LoopSplit, widened residuals, n-gram fusion and depth attention. Source presence is not configuration evidence: the shipped defaults leave those branches inactive.

The row is 3,072 wide, but `head_dim=128` is explicit: 48 query heads give a 6,144-wide query projection, while eight key and eight value heads each give 1,024 components. Six query heads share each KV head **within a visit**. Q and K take RoPE at the same token positions on both passes (`rope_theta=70000000`); repeating depth does not advance the sequence position. Each block has causal grouped-query attention and a 10,752-wide gated SiLU MLP. The 166,144-token vocabulary includes BOS 166100 and EOS 166101. In the archived runs the ChatML-like template opened a `<think>` block for the assistant; the last prompt row represents that boundary, not the last word typed by the user.

## 16.2 Trace a physical layer to two KV slots

I put two entries in my trace for every call: the residual handed to the next layer and the cache owner that will see this token again during decode. The distinction matters at the pass boundary. Folding the pending update changes the first entry; it doesn’t move keys from one cache owner to another.

In the reference decoder, add the attention output to the skip path. Call that sum $r$. The MLP reads a normalized copy of $r$ and returns an update $u$. The layer adds $r+u$ before returning `layer_outputs[0]` to `NanbeigeModel.forward`. The next reference layer consumes this completed `[B,T,3072]` tensor.

In the [Nanbeige vLLM fork](https://github.com/Nanbeige/vllm/blob/62f6de7/vllm/model_executor/models/nanbeige.py), the model loop receives `(hidden_states, residual)` in the order **$(u,r)$**. Reading the first return alone would measure only the feed-forward write. The next `input_layernorm(hidden_states, residual)` fuses the outstanding add with normalization. At the first pass boundary the caller explicitly adds the pair, clears `residual` and normalizes; on the last pass it takes the final fused add-and-norm path. The probe reads `hidden_states + residual` immediately after a layer, **before** either normalization.

Follow attention independently of the residual tap. In the reference implementation, the `_apply_loop_shared_kv` helper sees no sharing dictionary in this configuration. Cache update uses the loop-aware slot, $e=22p+l$ for zero-based pass $p$ and physical layer $l$. The fork reaches the same layout by building a list of `Attention` instances inside each `NanbeigeAttention`; `qkv_proj` and `o_proj` sit outside that list. The fused writer computes fresh Q, K and V; RoPE rotates Q and K; `self.attn[loop_idx]` sends rotated K and V to the backend with a visit-specific prefix. The fork’s architecture convertor reports 44 layers for cache sizing, not 44 sets of projections.

| Visit of physical layer 9 | Projection weights | Attention prefix layer index | Source of incoming state |
|---|---|---:|---|
| First | `layers.9.self_attn.qkv_proj` | 9 | Earlier layers of pass 1 |
| Second | Same parameter tensors | 31 | Earlier layers of pass 2, downstream of inter-pass RMSNorm |

Let $x_1$ and $x_2$ be the two inputs to the key projection at one token position. In exact arithmetic the raw projected keys differ by $W_K(x_2-x_1)$. Reusing $W_K$ does not guarantee that this difference is zero. Applying the same rotation to both keys preserves the distance between them.

At TP=1, BF16 KV payload is `44 × 2 × 8 × 128 × 2 = 180,224` bytes per cached token (176 KiB), excluding block padding, metadata and allocator headroom. At the configured 262,144-position ceiling that is 44 GiB for one sequence before weights and workspaces; the recorded serving run set an 8,192-token model limit instead. Prefill writes all prompt positions into their respective slots. Decode revisits the same 44 logical slots at a new token position and attends to each slot’s own history. Engine page addresses can vary across requests; the visit identity does not. The fork has Eagle auxiliary plumbing, but the archived run has `speculative_config=None`. Neither draft acceptance nor correctness under a partitioned loop schedule was measured.

**Controlled trace.** Feed “What is two plus three?” alone with prefix caching off; record positions, the projection’s module identity and the cache write target for physical layer 9 during prefill and one decode step. Predict the same projection identity and two slot prefixes in both phases, with decode appending in each slot at the next position. At the pass boundary, compare the value passed to the next layer to RMSNorm of the completed sum, using the recorded dtype and the engine’s rounding. A single aliased slot or a second pass starting from the raw MLP update would falsify the reconstruction. Matching a few K values by chance would not show a shared cache.

## 16.3 Distinguish pass asymmetry from a pooling artifact

On September 6 we ran the vendor fork over vLLM nightly `f25c580af` on one H100, with one pipeline stage and prefix caching off. The fork counts layers within a stage when computing the slot index, so the arithmetic above agrees with global numbering on this run. We kept only real singleton prefills on the V2 runner, stopping after the first sampled token. The study covered three sets of 32 prompts. A further 128 prefills from the stock generation test were not part of this sample.

For each visit, add the two BF16 returns **before** converting to FP32. FP32 storage cannot recover precision lost in the addition. Keep both the last prompt row and the mean over prompt positions. This pooling collapses the **token** axis, leaving the **visit** axis intact: two `[44,3072]` arrays per prompt, not a decode trace. The last row follows the assistant’s opening `<think>` marker in the [chat template](https://huggingface.co/Nanbeige/Nanbeige4.2-3B/blob/3384e426066d1a49c3aea90a7190b81260a6533f/tokenizer_config.json).

For the binary refusal contrast we used 32 prompts per class. At each visit, mask a common set of large coordinates and normalize the difference of class means to unit length. For the split-half check, fit on one half and project the other half onto that direction. Divide the signed gap between the held-out projected means by the average of the two classes’ mean row norms. Compare the median over 20 draws with the 95th percentile from shuffled labels at that visit. This tests discrimination within the same corpus, not transfer to another prompt family.

| Statistic on the same recorded prefills | Last prompt token | Mean over prompt tokens |
|---|---:|---:|
| Median direction cosine, same physical layer across visits (22 pairs) | 0.248 | 0.604 |
| Median adjacent cosine within pass 1 | 0.796 | 0.981 |
| Adjacent cosine at steps 21 → 22 | 0.593 | 0.794 |
| Median adjacent cosine within pass 2 | 0.874 | 0.951 |
| Steps passing the split-half shuffled-label comparison | 44/44 | 22/44 |

A cosine close to one means the directions nearly coincide; it says nothing about equality of their activation distributions or cache entries. In the full-data last-row comparison, median separation was 35.7 when directions were indexed by execution and 29.0 when the two visits were pooled by physical layer. These are raw projected gaps, not held-out rates, and the medians do not guarantee every step improves. Pool the steps within each pass instead and the first-pass direction gives separation 48.3 on its own pass and 13.7 on the other; the second-pass direction gives 32.0 on its own and 20.7 on the first. This is an asymmetric description of the analysis set; neither direction was applied alone in that form.

Mean pooling yields smoother adjacent directions and fails the split-half shuffled-label comparison at 20 first-pass steps and two second-pass steps. Topic or render-position effects are plausible explanations, not independently isolated causes. The seam cosine is lower than either within-pass median, but it is **not** the minimum adjacent pair. Last-row split-half separation was 0.490 at step 20, 0.059 at 21 and 0.478 at 22; step 21 still clears its own null. Step 21 is tapped before the inter-pass normalization, so the dip does not establish that RMSNorm caused it. The September study lacked position-level observations around the seam and a matched no-think capture.

The September 6 generation test kept thinking on, decoded greedily and capped each completion at 4,096 tokens. The scorer separated reasoning from the answer and classified the text independently of `finish_reason`. Stock received 32/32 benign answer labels but only 23 clean stops. The zero-strength control stopped 20 times; it ran in batches in a separate process, whereas stock ran one prompt at a time. That is not a numerical identity test. At the strongest setting all 128 outputs across four panels degenerated.

On September 11 we restricted the **same visit-specific direction bank** to one pass at a time, rather than deriving new vectors. Benign answers were labeled substantive on 32/32 in the first-pass-only condition, 30/32 in second-pass-only, and 32/32 in the earlier two-pass comparison; clean stops were 14, 24 and 26. The other panels responded differently to the two windows. The result supports visit identity and a dependence on coverage, not a unique mechanism in which a pass reconstructs a particular decision. We did not test pooled or rederived pass-specific banks in generation, repeat capped responses with a larger budget, run a random-direction or broad capability control, or check how llama.cpp maps the visits.

## 16.4 What the normalization changes

Set two watchpoints at the return arrow in Figure 16.1. At the first,
save the two addends from the last decoder layer. At the second, save
the row that actually leaves RMSNorm. In the [register experiment](../15-looped-transformers/README.md#the-same-register-on-nanbeige-and-ouro),
we repeated both observations at the end of the second pass. On December 22
we ran the fork on one H100 with piecewise CUDA graphs, thinking disabled
and 84 positions per prompt. At visit 21 we either left one position
untouched, copied its own row back or substituted the row from the
opposite-status prompt. Attention could still read the status token.
Unlike the September probe, we measured the pre-norm distance using the
sum of the saved addends without rounding it back to BF16.

| Median over 48 exchanges | Pass 1, visit 21 | Pass 2, visit 43 |
|---|---:|---:|
| Distance from stock before RMSNorm | 77.18 | 27.05 |
| Distance from stock after RMSNorm | 4.19 | 7.79 |
| Clean pair gap after RMSNorm | 4.19 | 161.50 |

Follow the second row alone and the exchanged state appears to move
farther from stock. It did so on all 48 inputs. Follow the first row
and the opposite happened on all 48. RMSNorm rescales each input using
its own magnitude and learned channel weights. A Euclidean distance
measured before that operation need not preserve its ordering afterward.

Now use the clean peers as a ruler. At visit 43 the median of the
48 individual ratios after RMSNorm was 4.93%. Dividing the printed
medians, `7.79 / 161.50`, gives 4.82%. That calculation loses the
pairing. Compute the distance and its denominator for the same prompt
first. The [recorded rows](../15-looped-transformers/data/carry/nanbeige/distances.csv)
let you check both calculations. By visit 43 all 48 exchanged rows
were nearer the clean recipient than the donor on both sides of RMSNorm.
Stock, self-copy and exchange each gave 48/48 correct answers. All 144
stopped, and neither copy changed a single output ID. The unchanged
answer alone would have revealed neither trend.

**At the breakpoint.** Reusing a layer and reusing its history are separate decisions. Does [a predicted early exit](../17-ouro/README.md) actually prevent either visit?

[Compare schedules](../15-looped-transformers/README.md) · [Residual writers](../../part-01-foundations/02-residual-stream-and-writers/README.md) · [Contents](../../README.md)
