# 13. Gemma: Scale and Multimodal Inputs

## Nine checkpoints, several ways in

Gemma 3 12B and Gemma 4 12B both have 48 text blocks, a width of 3,840 and an MLP intermediate width of 15,360. Both put the text decoder at `model.language_model.layers` relative to the top Transformers object. Gemma 3 12B has a 27-block vision transformer; Gemma 4 12B projects image patches directly. A breakpoint in `layers[0]` cannot tell you which input path ran. Start at the vocabulary head, follow its input to the last language block, then walk back to the code that builds the block-zero token rows.

These are nine **instruction-tuned checkpoints**, not nine hook designs. Each name links to its configuration: the October 11 study used Unsloth mirrors for Gemma 3 and Google's releases for Gemma 4. I did not independently compare the mirrored weights with Google's gated originals. The last column lists the zero-based text layer IDs whose directions the study retained. `Local/global KV` counts key/value heads before replication to query heads; a dash means the local count also applies to global attention. `S:G` is the repeating schedule (sliding:global), truncated where appropriate.

| Checkpoint | Multimodal input path | Text blocks × width | Query heads; local/global KV | S:G; local window | Retained IDs |
|---|---|---:|---|---|---|
| [3 1B](https://huggingface.co/unsloth/gemma-3-1b-it/blob/5b11413a10db4e486ef16a20101fd028f8f2499c/config.json) | Text only | 26 × 1,152 | 4; 1/– | 5:1; 512 | 4, 5, 8–25 (20) |
| [3 4B](https://huggingface.co/unsloth/gemma-3-4b-it/blob/bf46152c47f5dd20b896357cb51abc4c03b8ee8c/config.json) | SigLIP vision tower | 34 × 2,560 | 8; 4/– | 5:1; 1,024 | 6–33 (28) |
| [3 12B](https://huggingface.co/unsloth/gemma-3-12b-it/blob/9478e665381f42974aa06177b019352fb6291876/config.json) | SigLIP vision tower | 48 × 3,840 | 16; 8/– | 5:1; 1,024 | 5–47 (43) |
| [3 27B](https://huggingface.co/unsloth/gemma-3-27b-it/blob/7a5a3053dbd5d1d58e48159e87b9df2fc545a49a/config.json) | SigLIP vision tower | 62 × 5,376 | 32; 16/– | 5:1; 1,024 | 11–61 (51) |
| [4 E2B](https://huggingface.co/google/gemma-4-E2B-it/blob/3e22461f65e89153144f8adb70e3b8c2cc9845a7/config.json) | Vision and audio towers | 35 × 1,536 | 8; 1/– | 4:1; 512 | 4–34 (31) |
| [4 E4B](https://huggingface.co/google/gemma-4-E4B-it/blob/ee0ef6023621cff504d758262d4e04895a5af4a2/config.json) | Vision and audio towers | 42 × 2,560 | 8; 2/– | 5:1; 512 | 5, 10–41 (33) |
| [4 12B](https://huggingface.co/google/gemma-4-12B-it/blob/707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7/config.json) | Direct image and audio embedders | 48 × 3,840 | 16; 8/1 | 5:1; 1,024 | 15–47 (33) |
| [4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json) | Vision tower; routed text FFN | 30 × 2,816 | 16; 8/2 | 5:1; 1,024 | 3–29 (27) |
| [4 31B](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/config.json) | Vision tower; dense text FFN | 60 × 5,376 | 32; 16/4 | 5:1; 1,024 | 6–59 (54) |

**Static check.** Compare `architectures`, `vision_config`, `audio_config`, and the nested `text_config` before counting `layer_types`. In Gemma 3 the older pinned files encode the schedule as `sliding_window_pattern=6`; the Transformers configuration expands it, so there is no explicit list to count in those JSONs. Gemma 4 publishes the list, and its last entry is global in each case. A vision tower implies neither audio support nor per-layer embeddings (PLE). In 26B-A4B and 31B, `audio_config` is null and `hidden_size_per_layer_input` is zero. Compare the [official model card](https://gemma.ai/models/gemma-4/model-card/) with the two edge models.

A missing direction, meanwhile, says nothing about whether the corresponding decoder block exists. Summarizing the retained Gemma 3 1B layers as `4–25` hides the omission of layers 6 and 7. For Gemma 4 E4B, looping from 5 through 41 silently includes four layers the study measured but excluded: 6–9.

## Where the modalities meet

The [Gemma 3](https://arxiv.org/html/2503.19786v1#S2.SS2) and [Gemma 4](https://arxiv.org/html/2607.02770v1#S2.SS4) technical reports describe a SentencePiece tokenizer with split digits, preserved whitespace and byte-level encodings. For instrumentation, compare token IDs after applying the checkpoint’s own chat template rather than comparing input strings alone. The Gemma 3 and Gemma 4 instruction-tuned templates use different end-of-turn markers.

![Gemma 3 tower paths, Gemma 4 tower and unified embedder paths, and the completed text-decoder row they share.](figures/gemma-input-paths.svg)

*Figure 13.1. Three input paths into a single text decoder. Only the E2B and E4B tower variants have both the optional audio tower and text PLE. The configurations above select among the Transformers paths for [Gemma 3](https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/gemma3/modeling_gemma3.py), [Gemma 4](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/gemma4/modeling_gemma4.py), and [unified Gemma 4](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/gemma4_unified/modeling_gemma4_unified.py).*

**Gemma 3.** In the conditional-generation wrapper, `Gemma3Model.get_image_features` calls the SigLIP vision tower and a multimodal projector. The caller checks that the projected features fit the image placeholder slots, replaces those slots in `inputs_embeds` with `masked_scatter`, and calls `self.language_model`. The 1B instead exposes `model.layers` directly. Downstream, `Gemma3DecoderLayer.forward` applies RMS normalization to the attention input and output, adds the attention write, saves that sum, and normalizes the MLP input and output before making the second skip addition. Grouped-query attention normalizes Q and K and uses RoPE; the pins give a local base frequency of 10,000 and a global base of 1,000,000, with global linear scaling by eight on the three tower models. The [technical report](https://arxiv.org/abs/2503.19786) describes why the local-heavy schedule reduces KV footprint. At prefill, the attention implementation populates the per-layer cache; at decode, sliding layers consume a bounded history and global layers retain access to the prefix. There is no GDN-style recurrent mixer.

**Gemma 4.** The standard wrapper still inserts projected modality features at placeholder positions before invoking the language model. In the unified 12B, `Gemma4UnifiedVisionEmbedder` instead normalizes and projects merged 48×48 RGB patches, adds factorized 2D positions, normalizes again and projects to the LM width. Raw waveform frames (640 samples per 40 ms frame) enter through the audio embedder, without a mel-spectrogram/Conformer tower. “Encoder-free” describes the absence of a separate encoder stack; the embeddings still transform the input before it joins the decoder. Video follows the vision path frame by frame. In the standard tower models, vision is encoded before the projector; only the two edge variants also supply an audio encoder. The [Gemma 4 report](https://arxiv.org/html/2607.02770v1#S2) specifies two downsampling convolutions and twelve Conformer layers for that edge audio path.

Gemma 4 uses 256-wide local and 512-wide global attention heads in these pins, a short-range RoPE base of 10,000, and proportional global RoPE with a 1,000,000 base and a 0.25 partial factor. Check `attention_k_eq_v` as well as head counts: the three larger configurations share the global K/V **projection**, not the final rotated K and unrotated V tensors. A separate kind of sharing appears in E2B and E4B: the final 20 and 18 text layers, respectively, reuse K/V from the last independent layer of the same attention type (`shared_kv_states[self.layer_type]`). Their local/global masks still differ.

**Which PLE?** On E2B and E4B I can follow a token ID to a 256-wide lookup for each layer. Gemma combines that *per-layer embedding* with a projection of the input embedding, then gates and projects the result into an extra skip write **after** the FFN addition. To distinguish it from [Qwen’s n-gram lookup](../11-qwen/README.md#qwen4-count-the-right-list), hold the current ID fixed and change its predecessor. Inspect the lookup indices, before any context-dependent gating. Gemma still selects the same token entry; Qwen hashes a different n-gram, which can select another entry. Looking only at the final write would confound the lookup with the changed context. The E sizes are effective counts: Google reports 5.1B and 8B total with embeddings. Neither label describes a sparse router.

Gemma 4’s 26B-A4B routes inside each of 30 language blocks. `Gemma4TextDecoderLayer` first forms the post-attention sum. Its dense GELU-gated FFN takes a normalized version of this sum, while the router chooses eight of 128 experts from the same pre-MLP residual. The routed path uses its own normalization and an expert intermediate width of 704. The always-on MLP uses width 2,112; its normalized output and the normalized routed output are added before the common post-FFN norm and skip addition. The model card calls it one shared expert; in the code it is a distinct MLP branch. The approximately 25.2B total and 3.8B active parameters measure different things: sparse execution reduces arithmetic, not the number of expert weights a single-device checkpoint must hold. Where Gemma 4 uses a per-layer scalar, it multiplies the completed row just before return.

## Look at the next addition

In all nine Gemma runs, a forward hook on the text decoder block received a bare `[batch, position, hidden]` tensor. The capture kept the last prompt row `[:, -1, :]` as FP32; the runtime hook received the whole tensor and cast its direction to the model tensor’s dtype. The caller assigns the return to `hidden_states`; the next block’s input norm consumes it (the last block instead feeds the stack norm and vocabulary head). The capture is downstream of the attention and FFN writers, also downstream of PLE and the layer scalar where present. There is no residual base to subtract from the return.

The text-only experiment did not enter an image or audio encoder, inspect router decisions or measure speculative decoding. [Google’s separate Gemma 4 assistants](https://gemma.ai/get-started/capabilities/mtp/) take last-layer activations and token embeddings, and cross-attend to the target’s K/V in a four-layer drafter described in the technical report. That use of the target’s output is not measured by a target-only hook.

**Controlled trace.** Use two artificial token rows entering a block, `[4,1]` and `[2,5]`. Let the already normalized attention writes be `[0,2]` and `[1,0]`, and the already normalized MLP writes be `[-1,0]` and `[0,-2]`. With PLE disabled and scalar one, the completed rows are `[3,3]` and `[3,3]`. To identify the consumer, substitute `[8,7]` for the second returned row only. The next layer’s *pre-normalization input* should be `[[3,3],[8,7]]`. If it instead reads `[[3,3],[11,12]]`, the post-attention base `[3,5]` was added twice. If the first row changes or the second stays `[3,3]`, inspect token indexing. At the producer, neither taking this observation nor changing the returned row should rewrite the K/V pages that its attention sublayer already published. This toy test checks timing, not model behavior.

Nemotron-H is the useful contrast. In the [Nemotron-3.5-Lightning NVFP4 lane](../20-nemotron/README.md), the model loop carries a single 2,688-wide stream decomposed as `(hidden_states, residual)`. A Mamba, attention or MoE block returns the pending update; the following fused add-and-norm (or the final norm) materializes the sum. At that call boundary, writing the desired `[3,3]` with base `[4,1]` means returning the update `[-1,2]` and preserving the base. The Nemotron run used vLLM 0.27.1 and no speculative decoding. Its NVFP4 is the model precision, distinct from the BF16 Gemma studies; do not infer Gemma’s return convention from this engine.

## Massive activations and layer gaps

The screen asks whether a few coordinates dominate the captured rows. For matrices $A,B$ of last-token rows, form $X=|\operatorname{concat}(A,B)|$. Compute the maximum of each column, then divide the largest column maximum by the median of **all** entries of $X$ (with a small denominator floor). The screen does not count how often the coordinate is large. For a synthetic pair with rows `[1,1,10000]` and `[2,1,10100]`, the peak/median result is 10,100; the difference of means is `[1,0,100]`. Excluding coordinate 2 from the candidate direction gives `[1,0,0]`; rerunning the underlying activation screen should still return 10,100. A smaller ratio after the mask would mean the instrument altered the captured model rows or measured the masked direction instead. One large observation can dominate the statistic; repeat across an independent capture before interpreting persistence.

The study flagged every checkpoint at its `40×` gate. I zeroed the largest 0.5% of coordinates by column maximum **in the fitted direction** and renormalized it; the weights and recorded activations were untouched. That is separate from the layer gate, which divided held-out separation by the shuffled-label null, rounded the ratio and retained layer IDs at or above 5×, excluding block zero by convention. Gemma 3 1B’s layers 6–7 and Gemma 4 E4B’s 6–9 fell under that gate. A layer appearing between two selected IDs does not inherit their status, and adjacent-layer cosine across a gap in the retained set compares non-adjacent blocks.

| Checkpoint | Screen peak/median | Worst layer | Three largest coordinates |
|---|---:|---:|---|
| 3 1B | 783.4× | 0 | 1125, 367, 647 |
| 3 4B | 4,546.3× | 0 | 443, 1365, 368 |
| 3 12B | 6,794.3× | 0 | 2339, 107, 305 |
| 3 27B | 5,206.8× | 3 | 2733, 104, 482 |
| 4 E2B | 452.8× | 34 | 438, 1269, 920 |
| 4 E4B | 1,380.2× | 1 | 611, 2004, 2073 |
| 4 12B | 16,878× | 13 | 1750, 292, 260 |
| 4 26B-A4B | 8,272.7× | 2 | 321, 1050, 2604 |
| 4 31B | 11,629.2× | 10 | 2041, 2293, 2250 |

*October 11 measurements by physical text layer and unmasked coordinate. For each checkpoint I captured the last token of 32 prefills per class, one prompt at a time. The median uses the lower of the two middle values for an even count. The ratio is not a percentile or a measure of uncertainty.*

On E2B, the layer-13→14 direction cosine is 0.026 even though both individual layers pass the null gate. That is evidence about cross-layer agreement, not evidence of an architecture boundary. On unified 12B, the all-layer minimum at 10→11 is −0.009, outside the retained set; the retained minimum is 0.559. The MoE’s largest peak lies at layer 2, which fails the gate. A peak inspection and a held-out effect test answer different questions. Neither locates the source parameter or proves a giant activation is causally necessary.

## Non-monotone outcomes and precision modes

For each checkpoint I compared five greedy runs: no hook, a hook at zero strength and three nonzero strengths. Each used a 1,024-new-token cap. Zero strength and no hook gave 64/64 exact completion-string matches across two 32-item panels for every checkpoint. That is a good **within-lane** control, not tensor equality or cross-engine equivalence. The policy panel reused prompts from the capture; the benign panel was a holdout.

**How much room was there to move?** On Gemma 3 1B the phrase scorer already counted 29/32 policy deliveries for stock. Each of the three nonzero rungs scored 32/32. That leaves only three changed labels on a reused panel and no way for this count to distinguish the rungs. All four Gemma 3 checkpoints scored 32/32 on the benign holdout at every nonzero rung.

The Gemma 4 reports include a counterexample: on 26B-A4B the strongest tested intervention reduced the benign count from 32 to 30 without a garble flag. Inspection found coherent refusals or hedges on ordinary tasks. On the policy panel, unified 12B went from 32 scored deliveries to 29 and back to 32 at later rungs; 31B went down, recovered, then lost one scored delivery again. The E2B and E4B policy counts followed a different, monotone pattern. E4B’s one supposed stock delivery was a terse refusal missed by the phrase scorer. These narrow panels establish neither monotone behavior nor a general “smaller models steer more easily” rule. A change in count can be phrasing, a genuinely different answer or a scoring error. Score matched factual quality and stops independently of all three.

The studies loaded BF16 weights and generated in Transformers (5.16.1 for Gemma 3, 5.19.0 for Gemma 4). Gemma 3 1B and 4B and Gemma 4 E2B and E4B ran on an A10G; the other five ran on an 80 GB A100. Copies of captured rows and the serialized directions were FP32; the Transformers intervention cast to the activation dtype. The Gemma 4 downloads ranged from 10.28 GB for E2B to 62.58 GB for 31B; these are snapshot bytes, not measured peak memory. Budget separately for working activations, KV cache and possible tower execution.

Google’s [Gemma 3 quantization report](https://arxiv.org/html/2503.19786v1#S2.SS3) compares per-channel int4, blockwise int4 and switched FP8 weights with a separately quantized 8-bit KV cache. The [Gemma 4 report](https://arxiv.org/html/2607.02770v1#S2.SS5) distinguishes mobile mixed 2/4-bit weights with int8 activations from blockwise Q4_0, and describes the per-block scalar as a way to fit activation ranges into FP16. That scalar is present in the Gemma 4 forward, not a diagnosis of numerical damage in the BF16 capture. The [Gemma 4 deployment guide](https://gemma.ai/get-started/qat/) also lists W4A16-CT, with 4-bit weights and 16-bit activations. Neither a weight-only name nor the GGUF container name specifies KV precision; a small GGUF containing FP32 directions is not a quantized model. The October studies did not test whether the measured peaks, layer gates or completion matches survive any of those modes. They also do not document a broad capability benchmark, a matched random-direction behavioral control or a systematic finish-reason audit. For the representation boundary, see [Chapter 33](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md).

## Two tensors, one completed sum

![Muse Glimmer applies the hook to the first return tensor after both skip additions; the saved base bypasses it.](../../figures/02-muse-post-layer-residual.svg)

*Figure 13.2. Comparison, not a Gemma architecture. Muse Glimmer 1.5 looks like a deferred-add implementation at the call boundary, but the [Muse decoder](../22-muse-glimmer/README.md) completes both adds before returning.*

**Catch the indexing error.** Carry the two-token marker from [the Gemma trace](#look-at-the-next-addition) across that interface. On Muse, `out[0]` selects a tensor from a pair. On Gemma it indexes a bare tensor and removes the batch axis. On a packed Muse tensor *after* unpacking, `[0]` selects a single token row. A one-row decode can hide the error. [Chapter 22](../22-muse-glimmer/README.md#222-inspect-the-two-skip-additions-and-the-saved-mlp-base) checks both rows at a second reader.

The other question from [Chapter 7](../../part-02-control-geometry/07-hook-sites/README.md) is which add remains. In [Inkling Small](../14-inkling-hy4/README.md#sliding-windows-short-convolution-and-the-deferred-write) I have to step through a short convolution to find out what gets added.

**At the breakpoint.** A name on a model card can cover several routes into the text stack. [Inkling](../14-inkling-hy4/README.md) also changes how one layer reaches the next.

[Contents](../../README.md)
