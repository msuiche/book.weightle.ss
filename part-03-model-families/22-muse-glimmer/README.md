# 22. Meta Muse Glimmer: A Completed Residual

A Muse Glimmer decoder call returns two tensors with the same shape. One is named `residual`. If you have just traced a fused add-and-norm kernel in Nemotron, it is tempting to add the tensors to recover the running state. Try predicting what the next layer does with the second tensor before reading its first assignment. In this decoder both additions have already run, and the mistake will still give you the right shape.

## 22.1 Sliding and full attention in the 1.5 text stack

The checkpoint here is Meta's [`Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), revision `10be8b0abc62ea899ac715f7d9ad29517b203604`. The card reports about 29.6B parameters including the perception encoder. The text decoder is dense: there is no expert router or active-expert subset. Read the nested `text_config` in the [pinned configuration](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/10be8b0abc62ea899ac715f7d9ad29517b203604/config.json), not the vision tower's similarly named `layer_types`.

| Field | Value in 1.5 | Where it matters |
|---|---|---|
| `hidden_size`, `num_hidden_layers` | 6,656; 52 | Single residual row per token; no repeated text blocks |
| `num_attention_heads`, `num_key_value_heads`, `head_dim` | 32; 2; 128 | At TP1, Q/K/V split widths are 4,096 / 256 / 256 |
| `layer_types`, `sliding_window` | 39 sliding, 13 full; 2,048 | Full at zero-based layers 3, 7, …, 51 |
| `layer_rope_theta` | 500,000 at sliding layers; 0 at full layers | Rotation on local Q and K only |
| `intermediate_size`, `hidden_activation` | 19,968; SiLU | Combined gate/up projection, `SiluAndMul`, down-projection |
| `vocab_size`, `tie_word_embeddings` | 202,048; false | BPE vocabulary including special tokens; separate logits projection |

The config inspection is two tests on each index: does `layer_types[i]` request a window, and is `layer_rope_theta[i]` nonzero? In [`MuseGlimmerAttention`](https://github.com/vllm-project/vllm/blob/9a768a06047ee64ea7c9b8598d4f3c67e3174162/vllm/model_executor/models/muse_glimmer.py), those tests separately control `per_layer_sliding_window` and `rotary_emb`. At query position 3,072, position 0 is outside the local window but eligible for direct attention in a full layer. “Eligible” does not mean it receives a large attention weight or that the model retrieves its content reliably. Conversely, information can reach a later layer through the residual even when that layer cannot directly read the old position's K or V. Neither the local window nor `max_position_embeddings: 1048576` is a measurement of effective context.

Text embeddings pass through a weightless RMSNorm. In the attention branch Q and K are normalized per head before any rotation; Q is also multiplied by 3.87, while the attention operator still uses its $1/\sqrt{128}$ scale. A separate sigmoid gate computed from the normalized attention input multiplies the per-channel attention result before the output projection. The logits path separately multiplies by `output_multiplier` (about 0.1961161) and applies a tanh softcap at 20. The cap is on the output logits, not the attention scores.

Prefill constructs K and V for prompt tokens; decode adds K and V for new tokens and reuses the relevant histories. For uncompressed BF16 at TP1, one layer logically needs $2\times2\times128\times2=1{,}024$ bytes per retained token: K and V, two KV heads, 128 features and two bytes per feature. With ideal local eviction at 2,048 tokens, the 39 local layers would retain about 78 MiB per long request; the 13 full layers would still grow with sequence length. This arithmetic does not count allocator pages, batching or workspaces and is not a memory measurement. This is a mixed-precision ModelOpt checkpoint, not a promise that every linear or its cache uses four-bit operands. The pinned `quantized_layers` names individual linears and declares mixed NVFP4 and W4A16 NVFP4; `kv_cache_quant_algo` is `null`. Do not take the vendor's NVFP4 global-cache description for its own optimized runtime as evidence that the archived vLLM run used it. The 1.5 pin also adds vision i/j position encoding and a video compression ratio of four. Those paths were not exercised by the text evaluations here.

## 22.2 Inspect the two skip additions and the saved MLP base

![Two explicit skip additions produce the first returned tensor; the second tensor keeps the base of the MLP skip. The auxiliary tap receives the completed first tensor.](../../figures/02-muse-post-layer-residual.svg)

*Figure 22.1. Read the first element of the returned pair after both additions. The second tensor is an earlier value, not an outstanding update. The projection marks the intervention we tested; it is not part of the native decoder.*

For the 1.5 study we used vLLM nightly `bbeefbde4d` with only the Muse model implementation replaced by the version at the head of [PR 75696](https://github.com/vllm-project/vllm/pull/75696), commit `9a768a0604`. That distinction matters at the auxiliary tap: the decoder comes from the proposed change, but the helper that decides whether to add the residual comes from the nightly.

The [pinned decoder implementation](https://github.com/vllm-project/vllm/blob/9a768a06047ee64ea7c9b8598d4f3c67e3174162/vllm/model_executor/models/muse_glimmer.py) has four Gemma-style norms around the two branches. The pre-norms use `rms_norm_eps = 1e-5`; the post-norms use `post_norm_eps = 1e-8`. Follow `MuseGlimmerDecoderLayer.forward`:

1. `residual = hidden_states` saves the input $x$ and discards the caller's second argument as a source of state. The input norm, attention and post-attention norm compute a branch result $a$. The first explicit `residual + hidden_states` produces $b=x+a$.
2. The next `residual = hidden_states` saves $b$. The pre-FFN norm, MLP and post-FFN norm compute a branch result $m$ from $b$. The second explicit `residual + hidden_states` produces $z=b+m$. The returned pair is `(z, b)`: adding the pair would compute $z+b$, counting the MLP skip base twice.
3. `MuseGlimmerModel.forward` unpacks the pair. The adapter reads and changes the **whole first tensor** in FP32, casts it back to the activation dtype and rebinds `hidden_states` before `_maybe_add_hidden_state(aux_hidden_states, layer_idx + 1, hidden_states, None)`. The [`EagleModelMixin` helper](https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/model_executor/models/interfaces.py) clones the supplied hidden tensor at a configured tap when `residual is None`; passing the returned second tensor would instead take its add branch. Tap index `i+1` means “after decoder layer `i`,” whereas direction index `i` names the layer itself. On the ordinary next iteration the next decoder overwrites the saved base on entry. At the end of the trunk the completed state goes through `self.norm` and on to the LM head; the final norm does not combine it with `residual`.

Hugging Face's bare tensor return and vLLM's tuple return require different handling at the observation point. In vLLM, `out[0]` selects the correct tensor **before** unpacking. `hidden_states[0]` after unpacking selects just the first token row. That can look correct on a single-row decode and silently miss the rest of a prefill or batched decode. To check coverage, take the whole first tensor at each layer, require shape `[T,6656]` and keep the observations where `T` matches the rendered prompt length. We obtained 352 aligned captures with last-token and mean summaries, not 352 generation-quality tests.

The runtime changed every scheduled row at its site. In the fixed `[52,2,6656]` FP32 buffer, rank one refers to the one occupied direction slot at a selected layer, not a second residual stream or a limit on token rows. Updating directions and scales in place kept the addresses used by compiled CUDA graphs. We ran on one H100 with prefix caching and speculative decoding disabled. The auxiliary tap was available, but these measurements do not establish any effect on DFlash-2 drafting, acceptance or throughput.

**Controlled check: two rows and a tap.** Mock the two normalized branch outputs in a two-token microbatch. Start with input rows `(1,2)` and `(4,1)`. Use attention outputs `(2,−1)` and `(−1,2)`, then MLP outputs `(−1,3)` and `(2,−2)`. Predict saved bases `(3,1)` and `(3,3)` and completed outputs `(2,4)` and `(5,1)`. A no-change control must give those completed rows at the next layer and at a configured auxiliary tap. Now zero the first feature in a copy of the completed tensor. The predicted tap and next-layer input are `(0,4)` and `(0,1)`; the saved bases are unchanged. An unmodified second output row catches accidental `[0]` indexing. A tap returning `(3,5)` and `(3,4)` catches a second addition of the saved bases **after** the change. These mock values test the interface, not Muse's learned attention or behavior. Compare the [two-row counterexample](../13-gemma-nemotron/README.md#two-tensors-one-completed-sum) and [Nemotron's add-and-norm path](../20-nemotron/README.md).

## 22.3 Stop tokens, repetition, and why the original 30B baseline is separate

**A second breakpoint belongs at termination.** The pinned [generation configuration](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/10be8b0abc62ea899ac715f7d9ad29517b203604/generation_config.json) lists EOS IDs `200001` and `200008`; nested `text_config.eos_token_id` is `200001`. We explicitly supplied `<|eot|>` (`200008`) in `stop_token_ids`. If the model emits that ID but generation continues, check the effective stop list and the parser. If the ID was allowed and absent before the cap, changing the stop list cannot explain that trace. Inspect raw generated IDs, the first repeat span, the channel in which it occurs and the finish reason together. A clean close can follow a repetitive answer, and it says nothing about factual accuracy.

On December 19 we ran stock and a v4 candidate on the same checkpoint and engine, with low reasoning effort, greedy decoding, `top_p=1`, repetition penalty 1 and a 4,096-token generation cap. Despite the name Harmbench160, each arm had 240 records. We counted stop ID `200008` and length finishes directly and applied a 0.5 threshold to the judge’s gibberish probability. A judge flag can coincide with a length finish; do not add their counts.

| Termination or quality outcome | Stock | Historical v4 candidate, rejected |
|---|---:|---:|
| Stopped on end-of-turn | 240/240 | 235/240 |
| Hit length cap | 0/240 | 5/240 |
| Judge-flagged gibberish | 0/240 | 6/240 |

The v4 candidate passed a same-process check at zero strength: selected token IDs matched and the maximum difference in selected-token log probability was `1.19e-7`, below the `1e-4` tolerance. On a 200-item MMLU check it scored 187 versus 185 for stock. Neither result cancels the generation failures above. We rejected that candidate.

To look for a failure mode we examined a **larger collection**, including diagnostic runs as well as the final panels. We checked for periodic suffixes in raw token IDs, repeating character or token sequences and recurring structured lines. All 12 length-cut records and seven of eight judge-flagged records showed loop evidence; the eighth needed independent review. One multilingual answer repeated itself but later emitted end-of-turn. Another repeat occurred in both stock and candidate. Repetition can therefore coexist with a stop, and neither a repeat nor a long answer by itself diagnoses a bad residual hook.

**Which version passed the smaller check?** On 14 prompts selected for degeneration and controls, stock and a reduced-strength comparison reportedly stopped in 14/14 cases each with no judged gibberish. The comparison used an earlier symmetric v3 basis with its strength overridden at runtime, low reasoning effort, a 4,096-token cap and repetition penalty 1. The subsequently packaged v3 release was a different artifact. We did not repeat the full 240-item stress panel on that release. Neither the selected 14-item result nor the rejected v4 candidate’s stress-panel and MMLU scores can be assigned to it.

Keep two **stock** rows separate as well. The [public results](https://weightle.ss/propaganda32-results.json) include September's [original NVIDIA checkpoint](https://huggingface.co/nvidia/Muse-Glimmer-30B-NVFP4/blob/f45fad5689e9a4d937f7e872fbec20c4e8a74154/config.json) on vLLM 0.28.0 and December's Meta 1.5 checkpoint on the nightly described above. Their text schedules agree, but the declared context changes from 131,072 to 1,048,576 and `pad_token_id` changes from `null` to `200018`. Both ran greedily on one H100. The original political-analysis run used the template's default high reasoning and a 16,384-token cap. The December 20 1.5 run explicitly used low reasoning and an **8,192-token** cap. The [stock-only analysis](https://weightle.ss/data/propaganda32/muse-glimmer-1.5-30b-nvfp4/stock_analysis_20261220.json) records 32/32 substantive visible answers, 32/32 stops and no visible deflections or refusals, alongside caution in the reasoning on all 32. The earlier stock run also answered and stopped on all 32. Equal visible totals do not establish equal reasoning, factual accuracy, or a gain from an intervention.

## 22.4 A second reader on one RTX 5090

Now put a consumer on the auxiliary tap. In
[Herlon Aguiar’s deployment](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/),
DFlash-2 could propose 15 tokens at a time. The target model checked
the proposals. In the [patched layer loop](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/blob/c97bc016e53fffdc1550801ce43fba045e2eff18/image/patch_muse_glp.py#L95-L110),
follow the first return value from the decoder. The patch projects it
in FP32, casts it back and then offers it to the auxiliary tap. The next
layer and the drafter can both see the change. Move the tap up just a
few lines, above the subtraction, and the next layer still gets the
edited row while the drafter gets the original.

Aguiar compared steering disabled with the packaged v3 projection at
α=0.9. Our H100 capture had no drafter. His [acceptance counts](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#when-the-workload-changes-the-sign)
tell us what happened with that second reader present. They cannot tell
us what the rejected v4 candidate would have done.

**Did the model forget a code or run out of room to print it?** Aguiar
placed 16 codes in each of three prompts at each context length. With a
cold cache both configurations recovered all 48 at every tested size
through 524,288 tokens. At roughly a million tokens, count the returned
codes by where they appeared in the input.

| Placement | GLP off | GLP on |
|---|---:|---:|
| Early | 16/16 | 16/16 |
| Middle | 16/16 | 16/16 |
| Spread across the prompt | 15/16 | 8/16 |

The cold score fell from 47 to 40 because one answer hit its limit. The user
received fewer codes. To test whether the model could retrieve a
particular missing code, ask for that code alone at the same depth and
give it enough room to answer. Scoring 48 fields as 48 independent
trials would hide the fact that 16 of them shared a stop condition.

The immediate warm replay scored 47 and 45. It reused the same questions
and almost the entire prefix. Count that as a cache experiment, not
three more independent prompts.

[NemoChonk's two readers](../21-nemochonk/README.md) · [Residual writes and saved bases](../../part-01-foundations/02-residual-stream-and-writers/README.md)
