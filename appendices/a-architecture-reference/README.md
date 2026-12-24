# Appendix A. Architecture Reference Tables

Use these tables to identify what a checkpoint stores, what a target forward
visits, and what the next block reads. The rows describe particular checkpoints,
not every model sold under the same family name. The package names in
[A.5](#a5-checkpoint-storage-by-package) link to the exact configurations
used for the counts. They identify the weights being described, not necessarily
the revision loaded in a historical experiment. For the tensor that actually
reaches a consumer, use [A.6](#a6-model-hook-points). For the cost of
keeping token history and the lengths actually tested, see
[A.7](#a7-kv-cache-and-context-limits).

**Which snapshot?** I used the December 21, 2026 publication list to
find the families. For a checkpoint I use the repository revision in
A.5. For a run I use the worker record, when available. A later
[control-file inventory](../d-artifact-result-catalog/README.md#d2-published-files)
can identify an upload without telling me which bytes a worker loaded.

| Key | Unit | Keep separate |
|---|---|---|
| `L / V` | Physical text blocks / visits per token in one target evaluation | Towers, draft passes and repeated verification |
| `C × H` | Logical streams × channels per stream | Actual buffer layout, block history and sequence state |
| `Q/KV` | Query heads / key-value heads | Query groups can reuse keys and values |
| `Not documented` | Evidence leaves the field open | A verified absence or a measured zero |

Indices start at zero unless marked. GDN, KDA and GDP have sequence
state of their own. Two identical residual shapes can hide very
different memory requirements.

## A.1 DeepSeek, Qwen and GLM text backbones

| Pinned checkpoint / chapter | L / V; logical carry | Sequence attention | Text position mechanism |
|---|---|---|---|
| [DeepSeek V4-Flash-0731](../../part-03-model-families/10-deepseek-v4-v41/README.md#the-pending-write) | 43 / 43; mHC `4 × 4,096`. NVIDIA layer return has a pending FFN write and separate carry. | 64 Q heads, one shared 512-wide KV entry; 128-token window. Target compression: window only at 0–1, then alternating 4:1 sparse (top 512) and 128:1. | Partial RoPE (64 channels); YaRN factor 16 over 65,536; base theta 10,000, compressed theta 160,000. |
| [DeepSeek V4-Flash-Vision-Exp](../../part-03-model-families/10-deepseek-v4-v41/README.md#vision-exp-and-cross-checkpoint-transfer) | 43 / 43; mHC `4 × 4,096`. This is a separate multimodal checkpoint. | Same configured text schedule as 0731, not the V4.1 CED schedule. | Same text rotary and compression parameters as 0731. |
| [DeepSeek V4.1-Flash 0909 / 1017 / 1214](../../part-03-model-families/10-deepseek-v4-v41/README.md) | Each 40 / 40; mHC `4 × 5,120`, with Engram at 1 and 14. Publisher describes a 20+20 causal encoder–decoder (CED); old-wheel text loop visits all 40. | 64 Q heads, one 512-wide shared KV; 128-token window. Ratios `0`, `2`, `1` over 0–1, 2–19, 20–39. `1` does not bypass sparse selection. Old wheel reuses KV and top-512 selections across different sets of blocks. | Same partial RoPE/YaRN fields as 0731. Later optimized CED cache/replay policy is a separate serving implementation. |
| [Qwen2.5-1.5B-Instruct](../../part-03-model-families/11-qwen/README.md#the-browser-demo-changed-models) | 28 / 28; `1 × 1,536`. | Full grouped-query attention (GQA), 12 Q / 2 KV, head width 128. Window disabled at this pin. | RoPE theta 1,000,000; position field 32,768. |
| [Qwen3-1.7B / Qwen3-4B](../../part-03-model-families/11-qwen/README.md) | 28 / 28 at `1 × 2,048`; 36 / 36 at `1 × 2,560`, respectively. | Full GQA; respectively 16/8 and 32/8 Q/KV, head width 128. | RoPE theta 1,000,000; position field 40,960 for both. |
| [Qwen3-30B-A3B](../../part-07-post-training-compression/37-reap-moe-compression/README.md#break-at-the-router-then-follow-the-scatter) (unpruned) | 48 / 48; `1 × 2,048`. Both skips complete at the Transformers layer return. | Full GQA, 32 Q / 4 KV at 128. Sliding window disabled. | RoPE theta 1,000,000; position field 40,960, no scaling at this pin. |
| [Qwen3.6-35B-A3B](../../part-02-control-geometry/05-contrast-design/README.md#move-the-breakpoint-not-just-the-classifier) (comparison lane) | 40 / 40; `1 × 2,048`, without multi-stream HC. | 30 Gated DeltaNet (GDN) / 10 full GQA, 16/2 Q/KV and width 256 on full blocks. | Interleaved multimodal RoPE, theta 10,000,000 and rotary fraction 0.25 on attention. |
| [Qwen3.8-27B](../../part-03-model-families/11-qwen/README.md#qwen38-27b-two-kinds-of-temporal-memory-one-residual) | 64 / 64; `1 × 5,120`. Transformers returns completed row; cited vLLM loop carries a pending update and base. | 48 GDN / 16 full GQA; 24/4 Q/KV, head width 256 on full blocks. | Interleaved multimodal RoPE, theta 10,000,000 and rotary fraction 0.25 on attention. |
| [Qwen3.8-Flash-Next](../../part-03-model-families/11-qwen/README.md#flash-next-the-mlp-write-travels-with-its-gates) | 48 / 48; HC `4 × 2,560` (10,240 channels). Archived vLLM defers the gated combine. N-gram PLE at block 1. | 36 GDN / 12 Qwen Sparse Attention (QSA); 24/2 Q/KV at width 256, sparse budget 2,048. | Same interleaved partial RoPE fields as 27B on attention. |
| [Qwen4-35B-A3B](../../part-03-model-families/11-qwen/README.md#qwen4-count-the-right-list) | **40 / 40; HC `4 × 2,048` (8,192 channels).** Completed stream-major row in inspected Transformers code. N-gram PLE at block 1. | 30 GDN / 10 QSA; 16/2 Q/KV at width 256, sparse budget 2,048. | Same interleaved partial RoPE fields as 27B on attention. |
| [GLM-5.3 flagship](../../part-03-model-families/12-glm-kimi/README.md#flagship-the-split-sum) | 78 / 78; `1 × 6,144`. The vLLM tuple is a pending update plus base, not two streams. | Sparse multi-head latent attention (MLA) with DeepSeek Sparse Attention (DSA), 512-wide KV latent, index budget 2,048. | Interleaved RoPE on 64 channels beside 192 nonrotary Q/K channels; theta 8,000,000. |
| [GLM-5.3-Flash](../../part-03-model-families/12-glm-kimi/README.md#flash-materialize-before-contracting) | 45 / 45; mHC `4 × 4,096` (16,384 channels); pending write folded before the next learned read. | 34 Kimi Delta Attention (KDA) / 11 sparse MLA. MLA uses 512-wide KV latent; DSA budget 2,048 with four-position pooling. | MLA main path has no rotary component (NoPE); a separate indexer has its own position path. |

**Which list counts the blocks?** DeepSeek's compression schedules have 46
entries for V4 and Vision-Exp and 43 for V4.1. The target stops after
`num_hidden_layers` entries, at 43 and 40 respectively. The three trailing
zeroes in 0731 don't establish three draft blocks. The 0909, 1017 and 1214
configurations are identical down to the byte (3,311 bytes each), including
both Engram indices `[1,14]`. That leaves the learned weights and the
serving implementation free to differ.

On Qwen4, the 40 text entries include ten `full_attention` blocks at
`3, 7, …, 39`. As in Flash-Next, *full* distinguishes them from the
recurrent blocks. The [Qwen4 attention implementation](https://github.com/huggingface/transformers/blob/6368664fd8ed7853c222ca878bb3210842a905a2/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
still uses a sparse indexer to select keys. Its PLE test is one-based:
`ple_layer_ids=[2]` selects physical block 1.

**Two meanings of PLE.** The [Flash-Next runtime](../../part-03-model-families/11-qwen/README.md#flash-next-the-mlp-write-travels-with-its-gates)
calls its n-gram lookup *position-learning enhancement*. Check which
recent IDs the lookup uses. In [Gemma 4](../../part-03-model-families/13-gemma-nemotron/README.md)
PLE means *per-layer embeddings*. In E2B and E4B a token lookup
combines with a projection of the input embedding and contributes
an extra write after the FFN addition.

For GLM flagship, the native and converted `head_dim` fields disagree
(192 versus 64). The MLA constructor uses the component widths: both
configurations give `192 + 64 = 256` Q/K channels and 256 value channels.
Flash's zero rotary width describes the main attention, not the indexer.

## A.2 Gemma instruction-tuned text stacks and input branches

All nine pins use one completed text residual row per token in the inspected
Transformers decoders. Each block is visited once. `S / G` counts local sliding
and global sequence-attention blocks. `Q; KV S/G` counts actual heads before any
KV replication for query groups. Window size applies only to `S`.

| Gemma checkpoint | Text blocks × width | S / G; window | Q; KV S/G | Non-text input to the language stack |
|---|---:|---:|---|---|
| 3 1B | 26 × 1,152 | 22 / 4; 512 | 4; 1/1 | Text only. |
| 3 4B | 34 × 2,560 | 29 / 5; 1,024 | 8; 4/4 | 27-block SigLIP vision tower and projector. |
| 3 12B | 48 × 3,840 | 40 / 8; 1,024 | 16; 8/8 | 27-block SigLIP vision tower and projector. |
| 3 27B | 62 × 5,376 | 52 / 10; 1,024 | 32; 16/16 | 27-block SigLIP vision tower and projector. |
| 4 E2B | 35 × 1,536 | 28 / 7; 512 | 8; 1/1 | Vision/audio towers (16/12 blocks); text PLE enabled. |
| 4 E4B | 42 × 2,560 | 35 / 7; 512 | 8; 2/2 | Vision/audio towers (16/12 blocks); text PLE enabled. |
| 4 12B | 48 × 3,840 | 40 / 8; 1,024 | 16; 8/1 | Unified image-patch and audio-frame embedders; no separate towers. |
| 4 26B-A4B | 30 × 2,816 | 25 / 5; 1,024 | 16; 8/2 | 27-block vision tower; no audio tower or active text PLE in this pin. |
| 4 31B | 60 × 5,376 | 50 / 10; 1,024 | 32; 16/4 | 27-block vision tower; no audio tower or active text PLE in this pin. |

[Transformers v5.16.1](https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/gemma3/configuration_gemma3.py)
expands Gemma 3's pattern of six to a global block when `(i + 1) % 6 == 0`.
For 1B that gives four global blocks, at 5, 11, 17 and 23. Gemma 4 lists
the types explicitly. E2B repeats four local blocks and one global; the
others repeat five local and one global. A null global KV-head count on
E2B or E4B means to use the ordinary count, not zero heads. Conversely,
an audio token ID on 26B-A4B or 31B does not supply an audio encoder.

Gemma 3 uses RoPE theta 10,000 locally and 1,000,000 globally; only the three
larger Gemma 3 pins specify global linear scaling by eight. Gemma 3 27B's
head width is 128 versus 256 in the other three. Gemma 4 uses 256-wide local
heads and 512-wide global heads, with theta 10,000 locally and proportional
partial RoPE globally (theta 1,000,000, fraction 0.25). The last 20 and 18
layers of E2B and E4B reuse KV from an earlier layer of the same attention
type. On the other three Gemma 4 pins, sharing the global K/V projection does
not make the rotated K and unrotated V identical. The 26B-A4B alone routes
among experts (8 of 128, plus its separate always-on FFN branch); the others
are dense. Google documents [separate Gemma 4 MTP assistants](https://gemma.ai/get-started/capabilities/mtp/#mtp-enhancements)
that read the target's last-layer features and share its input embeddings.
Those assistant layers are outside the counts above; assistant use in the
[October study](../../part-03-model-families/13-gemma-nemotron/README.md) is not
documented.

## A.3 Inkling, repeated depth and other model families

**Key:** `L / V` = physical blocks / scheduled visits; `C × H` =
streams × channels. Follow the visit when counting independent caches.

| Pinned checkpoint / chapter | L / V; logical carry | Sequence attention and position mechanism |
|---|---|---|
| [Inkling Small NVFP4](../../part-03-model-families/14-inkling-hy4/README.md) | 42 / 42; `1 × 4,096`, with deferred short-convolution MLP write in cited vLLM. | Relative-bias GQA, 32/8 Q/KV at 128; 35 local at window 512, 7 full. Relative extent is not a full-layer window. |
| [Inkling 2 Mini](../../part-03-model-families/15-looped-transformers/README.md#inkling-2-mini-the-core-restarts) | **24 / 48** = `6 + 3×12 + 6`; 2,304-wide AttnRes block sums and prior-core-pass history, not concatenated hyperstreams. | Relative-bias GQA, 24/8 Q/KV at 128. Physical blocks: 20 local (1,024), 4 full; visits: 40 local, 8 full. Per-visit KV in the default fork; November capture had cache off. |
| [Inkling 2 Small](../../part-03-model-families/14-inkling-hy4/README.md#inkling-2-small) | **48 / 48**; 4,608-wide AttnRes block sums in eight groups of six; no loop. | Relative-bias GQA, 48/8 Q/KV at 128; 40 local (1,024), 8 full. |
| [Nanbeige4.2-3B](../../part-03-model-families/16-nanbeige/README.md) | **22 / 44**; `1 × 3,072`. Two whole-stack passes, RMSNorm at each pass end. | Full GQA, 48/8 Q/KV at 128; RoPE theta 70,000,000; separate slots for the two visits. |
| [Ouro-2.6B](../../part-03-model-families/17-ouro/README.md) | **48 / 192**; `1 × 2,048`. Four whole-stack passes. Gate scores in reference code select a readout, not less executed work. | Full multi-head attention, 16/16 Q/KV at 128; RoPE theta 1,000,000; separate slots for four visits. |
| [Tencent Hy4-preview-FP8](../../part-03-model-families/18-hy4/README.md) | 78 / 78; iHC `4 × 6,144`. Immediate gated writes into the four streams, with identity carry; 24,576-wide pipeline transport. | Sparse MLA throughout; 512-wide KV latent plus 64 rotary K channels, interleaved RoPE theta 10,000,000. Reusing top-2,048 indices does not share the latent KV values. |
| [Kimi K3](../../part-03-model-families/19-kimi-k3/README.md) | 93 / 93; 7,168-wide row and separate AttnRes history (depth groups of 12). | 69 KDA / 24 MLA, including terminal block 92. MLA NoPE in pinned NVIDIA implementation despite nominal rotary-width field; KDA has its own convolution and recurrent state. |
| [NVIDIA Nemotron-3.5-Lightning-30B-A3B](../../part-03-model-families/20-nemotron/README.md) | 52 / 52; `1 × 2,688`, with pending mixer update and base in cited vLLM. | 23 Mamba-2, 6 full GQA (32/2 at 128), 23 MoE-only blocks. No rotary call in the audited v0.27.1 attention path despite rotary fields. |
| [Mistral NemoChonk Nano](../../part-03-model-families/21-nemochonk/README.md) | 40 / 40; `3 × 3,072` (9,216 stored channels), learned 3,072-wide reads. Config counts 72 sublayers, not 72 decoder visits. | 32 Gated DeltaProduct (GDP) / 8 sparse MQA. 16 Q / 1 KV at 256 on attention; index budget 2,048; NoPE. Three GDP state updates are not three decoder visits. |
| [Meta Muse Glimmer 1.5 / original 30B](../../part-03-model-families/22-muse-glimmer/README.md) | Each 52 / 52; `1 × 6,656`. In the 1.5 vLLM trace the first return is the completed row; the second is the saved MLP base. | 39 sliding (2,048) / 13 full GQA, 32/2 at 128. Local RoPE theta 500,000, full NoPE. Configured context is 1,048,576 for 1.5 versus 131,072 for original. |
| [Llama 3.3 70B Instruct](../../part-03-model-families/23-llama/README.md) | 80 / 80; `1 × 8,192`, both skip adds complete in cited Transformers return. | Full GQA, 64/8 at 128. `llama3` RoPE theta 500,000, factor 8, original length 8,192. |
| [GPT-OSS 20B](../../part-03-model-families/24-gpt-oss/README.md) | 24 / 24; `1 × 2,880`, both skip adds complete in OpenAI Torch path. | 12 sliding (128) / 12 full GQA, 64/8 at 64, with sink logits; YaRN RoPE theta 150,000, factor 32 over 4,096. Torch reference recomputes the prefix; separate Transformers implementation can cache. |

**Count the units before comparing depths.** On Inkling 2 Mini, the core
covers blocks 6 through 17 inclusive. Its ten local and two full blocks
run twice more than the rest, adding 20 local and four full visits.
The [text attention](https://github.com/vllm-project/vllm/blob/4e761c0cd/vllm/models/inkling2/nvidia/attention.py)
uses relative bias; the draft configuration's `rope_theta` doesn't describe
the trunk. On [Ouro](https://huggingface.co/ByteDance/Ouro-2.6B/blob/1ed04250da1a9936042725d302e81c8fa2ab5abd/modeling_ouro.py)
the gate chooses among results that have already been computed. The vLLM
v0.26.0 run made all four passes without that gate. On NemoChonk, 32 GDP
plus eight attention mixers start 40 blocks. Four dense and 28 expert FFNs
continue existing blocks. That accounts for all 72 sublayers, with eight
mixer-only blocks.

## A.4 Dispatched experts, reported counts and auxiliary paths

In the selector column, `k of E + S shared` describes one **routed** text
block. It excludes any dense-only blocks and always-on work outside those
experts. Where the FFN is dense, there is no routed subset; a dense checkpoint
may still include separately executed towers or a draft stack. B and T in
parameter counts mean billion and trillion. Counts from publishers are
reported with their own scopes, not normalized into a cross-model compute
estimate.

| Checkpoint | Selector and parameter scope | Separate paths outside the ordinary text visits |
|---|---|---|
| DeepSeek 0731 / Vision-Exp | 6 of 256 + 1 shared, expert width 2,048; hash IDs at 0–2. V4-Flash family report: 284B backbone / 13B active; no separate Vision-Exp total verified. | 0731 config declares one next-token prediction layer and also has DSpark settings; Vision-Exp declares three draft layers and a 32-layer vision encoder plus aligner. Configuring a drafter does not establish that a run used it. |
| DeepSeek V4.1 0909 / 1017 / 1214 | 6 of 384 + 1 shared, expert width 2,304; 552B backbone, 8B prefill / 16B decode active in publisher's CED accounting; 196B Engram parameters reported separately. | 32-layer vision tower and three-layer DSpark; draft selector 3 of 128. Old-wheel and later CED traces are not interchangeable. |
| Qwen2.5-1.5B / Qwen3-1.7B / Qwen3-4B | Dense FFNs, widths 8,960 / 6,144 / 9,728; tied embeddings. | Text-only architecture; no native MTP in these pins. The browser ONNX and GGUF packages are not the upstream checkpoints. |
| Qwen3-30B-A3B | All 48 blocks route 8 of 128, width 768, no shared expert. Top-eight weights renormalized. [Qwen reports 30.5B / 3.3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/README.md#model-overview) before pruning. | Text only, untied embeddings, no native MTP. In Chapter 37's 50% pruning example the router still picks eight, now from 64 survivors. |
| Qwen3.6-35B-A3B / Qwen3.8-27B | 3.6: 8 of 256 + a shared FFN, publisher 35B / 3B. 3.8: dense FFN width 17,408, 27B-class. | Each has a 27-block vision tower and one native MTP layer. |
| Flash-Next / Qwen4 | Flash-Next: 10 of 512 + a shared FFN, width 640; publisher 125B / 6B, plus 51B n-gram and 4B MTP. Qwen4: 8 of 256 + a shared FFN, width 512; publisher 35B / 3B, plus 20B n-gram and 2B MTP. | Each has 27 vision blocks and one separate MTP block. Flash-Next's delayed carry is not a Qwen4 runtime certificate. |
| GLM flagship / Flash | Flagship: 3 dense + 75 routed, 8 of 256 + 1 shared; native Hub inventory about 753.33B stored elements, active count not documented in audited evidence. Flash: 3 dense + 42 routed, 8 of 288 + 1 shared; publisher 320B / 18B. Both routed widths 2,048. | Both declare one native prediction layer. Flash adds a 24-block vision tower and was also studied with a **separate** DFlash-2 drafter. |
| Gemma 3 / 4 | Dense except Gemma 4 26B-A4B: 8 of 128 at width 704 plus the width-2,112 always-on branch; publisher reports about 25.2B / 3.8B for that variant. Edge-model labels do not count the full embedding inventory. | See A.2 for modality paths and Gemma 4 draft scope. |
| Inkling Small / 2 Mini / 2 Small | Original: 2 dense + 40 routed, 6 of 256 + 2 shared, 276B / 12B. Mini: 8 of 128, no shared, 26.4B / 3.4B with 5.4B effective applications counting repeated passes. 2 Small: 8 of 384, no shared, 594B / 17B. | Original: image/audio encoders and config declaration of eight prediction layers. Mini and 2 Small: 23 vision blocks, three- and five-layer draft stacks respectively. |
| Nanbeige / Ouro | Dense and weight-shared across visits; 4.170B and 2.668B BF16 elements including embeddings in the pinned inventories. Nanbeige's 3B label excludes embeddings. | Nanbeige fork has auxiliary plumbing but draft disabled in studied lane; Ouro's offline early-exit estimate was not speculative decoding. |
| Hy4 preview / Kimi K3 | Hy4: 1 dense + 77 routed, 8 of 256 + 1 shared, 770B / 49B backbone. K3: 1 dense + 92 routed, 16 of 896 at latent width 3,584, with 2 shared at full width; 2.8T / 104B. | Hy4 has one native prediction layer, separate from the text trace. K3 has a 27-block vision tower and zero native next-token prediction layers in config. |
| Nemotron Lightning / NemoChonk | Nemotron: 6 of 128 + 1 shared on MoE blocks, 30B / 3B. NemoChonk: 10 of 512 at latent width 768 + 1 shared on its 28 MoE blocks, 95.2B / 6.7B. | Nemotron: one MTP stack with two mixers, not enabled in the September study. NemoChonk: 30-block vision tower and one MTP layer with draft depth 3. |
| Muse Glimmer / Llama 3.3 | Both dense. Muse 1.5 card: about 29.6B including vision; Llama base inventory: 70.554B BF16 elements. Separate LoRA parameters do not change Llama's layer count. | Muse has a 50-layer vision encoder. The H100 capture ran without a drafter. The [RTX 5090 study](../../part-03-model-families/22-muse-glimmer/README.md#224-a-second-reader-on-one-rtx-5090) used the separate DFlash-2 assistant. Llama's pinned text decoder has no native MTP. |
| GPT-OSS 20B | 4 of 32, no shared branch, expert width 2,880; OpenAI reports 20.91B total / 3.61B active (head included, input embedding excluded from active). | Text-only; no draft path in the audited model. The historical MCQ upload is a card, not a checkpoint. |

**What is included in “active”?** The [DeepSeek V4 report](https://arxiv.org/html/2606.19348)
and [V4.1 card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/fb2764a5cf321eaa5070ca8f9e892818f477c16d/README.md)
count the backbone; V4.1 separates the Engram tables. Likewise, adding the
[Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md)
components gives roughly `125 + 51 + 4 = 180` billion parameters, not
180 billion active per token. [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md)
also lists the n-gram and MTP counts separately. [Hy4's prediction layer](https://huggingface.co/tencent/Hy4-preview-FP8/blob/4215ec29de873a998e849cee902654490c7ff4d1/README.md)
adds a separate 10B / 0.7B; [Inkling 2 Mini's 5.4B](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/b85c3cfa615fc413cc9af3379f491b963f3b586a/README.md)
counts repeated use of the same weights.

A lower bound catches a common mix-up. [GLM Flash's 18B active](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/3f1971b7b5f7a528c9c4ef6212c8785298a8c24a/README.md)
cannot be the corresponding flagship count. On the flagship, 75 routed
blocks each select eight experts with three linear maps. That alone gives
`75 × 8 × 3 × 6,144 × 2,048 = 22,649,241,600` logical weights per token,
before attention, dense layers or shared experts.

## A.5 Checkpoint storage by package

This table sums **root SafeTensors file lengths listed by the Hub at the stated
pins**. It includes file headers, excludes subdirectories and non-weight files,
and is rounded to decimal GB (TB for K3). It is neither total repository size
nor tensor-payload size, device residency, cache dtype or peak memory. BF16,
FP8, NVFP4, MXFP4 and MXFP8 are storage or compute conventions for particular
modules; the whole model need not use the same one.

For a recount, take the revision from the configuration link. In the Hub
model inventory with file sizes enabled, check the returned revision, then
sum `siblings[].size` only for names ending in `.safetensors` with no `/`.
For example, the [GLM flagship inventory](https://huggingface.co/api/models/zai-org/GLM-5.3/revision/ba32f8c19c8738e2c57c71798c601d477a7bf844?blobs=true)
also reports 753,329,940,480 **elements**, not bytes. Within each row the
shard counts and sizes follow the order of the linked packages.

| Checkpoint / configuration | Stored weights / package distinction | Root shards; GB unless noted |
|---|---|---:|
| DeepSeek [0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/7872f01b1d1fe23eabc4c98b48bffcef5a386062/config.json); [Vision-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp/blob/6821d6ad3681a4b137b066b76094fa82ebd0a380/config.json) native | Mixed FP8 and packed FP4 experts. The Vision-Exp NVFP4 transcode is a different package. | 48; 166.89 / 48; 167.82 |
| DeepSeek V4.1 [0909](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/fb2764a5cf321eaa5070ca8f9e892818f477c16d/config.json); [1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/config.json); [1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json) | Native mixed FP8 (including Engram tables) and packed FP4; the September NVFP4 conversion is separate. | 48; 510.30 each |
| [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/config.json); [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/blob/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/config.json); [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json) | BF16 upstream weights; not the Qwen2.5 ONNX q4f16 nor Qwen3 browser Q4_K_M GGUF. | 1; 3.09 / 2; 4.06 / 3; 8.04 |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json) | Unpruned BF16, [61,066,575,648 B](https://huggingface.co/api/models/Qwen/Qwen3-30B-A3B/revision/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39?blobs=true). [REAP Table A5](https://arxiv.org/html/2510.13999v3#A5.T5) gives approximate relative sizes for its comparisons. | 16; 61.07 |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/995ad96eacd98c81ed38be0c5b274b04031597b0/config.json); [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/config.json); [Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json); [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) | BF16 upstream pins; separately reported Flash-Next NVFP4 and Qwen4 FP8 experiments are not these packages. | 26; 71.90 / 18; 55.56 / 131; 360.00 / 33; 113.65 |
| GLM [flagship native](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json); [RadixArk conversion](https://huggingface.co/RadixArk/GLM-5.3-NVFP4/blob/363e8f086905afd83db356a620f9aa401c23800a/config.json) | FP8 native; mixed NVFP4 conversion. | 141; 755.63 / 47; 464.82 |
| GLM [Flash native](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/3f1971b7b5f7a528c9c4ef6212c8785298a8c24a/config.json); [RedHatAI conversion](https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4/blob/ac712b253f1a29b19eac05202a9f387550644f26/config.json) | FP8 native; mixed NVFP4 at a different revision from the [August DFlash-2 run](https://huggingface.co/RedHatAI/GLM-5.3-Flash-NVFP4/blob/36c184c6cda000a481711306df5adde42f63321a/config.json). EXL3 is another package. | 62; 328.34 / 11; 197.84 |
| Gemma 3 [1B](https://huggingface.co/unsloth/gemma-3-1b-it/blob/5b11413a10db4e486ef16a20101fd028f8f2499c/config.json); [4B](https://huggingface.co/unsloth/gemma-3-4b-it/blob/bf46152c47f5dd20b896357cb51abc4c03b8ee8c/config.json); [12B](https://huggingface.co/unsloth/gemma-3-12b-it/blob/9478e665381f42974aa06177b019352fb6291876/config.json); [27B](https://huggingface.co/unsloth/gemma-3-27b-it/blob/7a5a3053dbd5d1d58e48159e87b9df2fc545a49a/config.json) | Unsloth BF16. | 1; 2.00 / 2; 8.60 / 5; 24.37 / 12; 54.86 |
| Gemma 4 [E2B](https://huggingface.co/google/gemma-4-E2B-it/blob/3e22461f65e89153144f8adb70e3b8c2cc9845a7/config.json); [E4B](https://huggingface.co/google/gemma-4-E4B-it/blob/ee0ef6023621cff504d758262d4e04895a5af4a2/config.json); [12B](https://huggingface.co/google/gemma-4-12B-it/blob/707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7/config.json); [26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json); [31B](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/config.json) | Google BF16. E2B and E4B include about 5.12B and 8.00B elements respectively when embeddings are counted. | 1; 10.25 / 1; 15.99 / 1; 23.92 / 2; 51.61 / 2; 62.55 |
| [Inkling Small](https://huggingface.co/thinkingmachines/Inkling-Small-NVFP4/blob/b6a99534467840620d411e4cd4ad5819b2610d9c/config.json); [2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/b85c3cfa615fc413cc9af3379f491b963f3b586a/config.json); [2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/885d78bfca61a7e9a498e33cfa7ad35850533b8c/config.json) | Original NVFP4; routed experts switch from NVFP4 to MXFP8 at [Mini block 20](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/b85c3cfa615fc413cc9af3379f491b963f3b586a/hf_quant_config.json) and [2 Small block 40](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/885d78bfca61a7e9a498e33cfa7ad35850533b8c/hf_quant_config.json). Excludes the separate MXFP8 release. | 10; 170.73 / 2; 20.16 / 25; 393.48 |
| [Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B/blob/3384e426066d1a49c3aea90a7190b81260a6533f/config.json); [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B/blob/1ed04250da1a9936042725d302e81c8fa2ab5abd/config.json) | BF16. | 2; 8.34 / 1; 5.34 |
| [Hy4 preview](https://huggingface.co/tencent/Hy4-preview-FP8/blob/4215ec29de873a998e849cee902654490c7ff4d1/config.json); [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/config.json) | Hy4 uses ModelOpt MXFP8; K3 uses MXFP4 packed routed experts with higher-precision paths elsewhere. | 130; 813.77 / 96; 1.56094 TB |
| [Nemotron Lightning](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/blob/cc84af2fe71647d87f4486c064f320e1e7535243/config.json); [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/params.json) | Nemotron NVFP4 package includes FP8 Mamba projections. NemoChonk uses packed MXFP4 routed experts and MXFP8 paths elsewhere. | 52; 21.56 / 4; 63.29 |
| Muse [original NVFP4](https://huggingface.co/nvidia/Muse-Glimmer-30B-NVFP4/blob/f45fad5689e9a4d937f7e872fbec20c4e8a74154/config.json); [1.5 NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/10be8b0abc62ea899ac715f7d9ad29517b203604/config.json); [1.5 BF16](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/config.json) | Original and 1.5 are distinct. The 1.5 NVFP4 configuration specifies W4A16_NVFP4 for the embeddings and output head. | 3; 24.67 / 5; 17.40 / 12; 59.55 |
| [Llama 3.3 70B Instruct](https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/blob/99cd0d2c829e92a67c844f9144c2509632e5c87f/config.json) | BF16 base; competition LoRA factors are separate files and do not pin the training base revision. | 30; 141.11 |
| GPT-OSS 20B [OpenAI](https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/config.json); [Unsloth BF16](https://huggingface.co/unsloth/gpt-oss-20b-BF16/blob/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e/config.json) | MXFP4 experts plus BF16 non-expert weights versus a BF16 repack. Official alternate layouts excluded. | 3; 13.76 / 9; 41.83 |

For example, the [Nanbeige index](https://huggingface.co/Nanbeige/Nanbeige4.2-3B/blob/3384e426066d1a49c3aea90a7190b81260a6533f/model.safetensors.index.json)
gives 8,339,601,408 payload bytes. The two files total 8,339,624,720 bytes,
a difference of 23,312 bytes. Even equal rounded sizes can conceal different
files: V4.1 0909 and 1017 total 510,296,708,312 bytes each, while 1214
totals 510,296,712,944.

## A.6 Model hook points

DeepSeek V4 Flash 0731 appears twice for a reason. Both experiments
observe a completed fold, but one changes an operand of the fold and the
other changes its result. **Capture** names the observed tensor. **Edit**
names the value replaced or written back before the next consumer.
An implementation can contain a hook that a particular serving mode
never executes. The results below apply only to the named paths.
Look up file and loader support separately in
[Appendix B](../b-glp-compatibility/README.md#runtime-feature-matrix).

### DeepSeek

| Model and lane | Capture and edit boundary | Evidence and limit |
|---|---|---|
| [V4 Flash 0731: FFN writer](../../part-03-model-families/10-deepseek-v4-v41/README.md#the-pending-write) | Capture reconstructed the four-copy fold and took its mean. The old vLLM adapter changed the **pending FFN output** before the fold. | The archived shape probe ran real fold kernels with synthetic writes. Equal width did not make the writer and mean the same tensor. |
| [V4 Flash 0731: completed residual](../../part-03-model-families/10-deepseek-v4-v41/README.md#the-pending-write) | Capture used the completed stack for reduction; the distinct edit changed each completed copy after the split fold, before the next read. | Separate artifact and vLLM experiment. Neither the writer artifact nor V4.1's broadcast mean update establishes this operation. |
| [V4 Flash Vision-Exp](../../part-03-model-families/10-deepseek-v4-v41/README.md#vision-exp-and-cross-checkpoint-transfer) | The eager Transformers lane captured widened text hidden states and edited the residual. The text-only vLLM lane applied at the pending FFN writer. | Different artifacts and coverage. The transcode comparison omitted vision components; no image-path or eager/vLLM parity result. |
| [V4.1 Flash (0909)](../../part-03-model-families/10-deepseek-v4-v41/README.md#the-fold-and-its-companion) | Capture took the unnormalized mean of the completed copies. The historical patch edited the stack before Engram or the next read, including the terminal fold. | Old vLLM wheel and historical patch; no attention-output companion in that patch. |
| [V4.1 Flash 1017](../../part-03-model-families/10-deepseek-v4-v41/README.md#same-config-different-behavior) | The early activation study used the historical pre-Engram fold. The later catalog artifact was derived from FFN weight differences and declares a fold edit. | The earlier run, weight-derived export, and later two-site adapter are different evidence. Equal config bytes do not identify the checkpoint or prove companion coverage. |
| [V4.1 Flash 1214](../../part-03-model-families/10-deepseek-v4-v41/README.md#what-the-1214-evidence-establishes) | The archived patch captured the folded mean and edited the stack before Engram and at final flush. The original header declares that fold; the patch lacks the companion. | The original file and patch source name the same fold boundary; corrected bytes and the loaded stack were not bound to the retained evaluation receipts. |
| [1214 Hademarus capture](../../part-03-model-families/10-deepseek-v4-v41/README.md#four-streams-at-one-breakpoint) | Same fold, four ordered 5,120-wide streams. The 20,480-wide observation leaves the model width unchanged. | Stock capture and offline derivation only. Subset requests can relabel producer slots. No serving or behavioral qualification of [candidate 28b](../d-artifact-result-catalog/README.md#d5-which-1214-file-ran). |
| [V4.1: later two-site adapter](../../part-03-model-families/10-deepseek-v4-v41/README.md#the-fold-and-its-companion) | The next block folds the previous FFN write, reads the mean and writes a shared change to all copies. A separate edit targets the attention output projection. | Source establishes two receivers with distinct indexing. Check the companion and terminal fold separately; this is not a retrospective 1214 run receipt. |

### Qwen and GLM

| Model and lane | Capture and edit boundary | Evidence and limit |
|---|---|---|
| [Qwen2.5-1.5B Instruct: ONNX export and demo](../../part-03-model-families/11-qwen/README.md#the-browser-demo-changed-models) | The two cards document an edit to the completed residual after the skip add in the ONNX graph. | In-graph operation, no runtime GGUF reader. Different manifests; the audit did not execute either graph. |
| [Qwen3-1.7B: WASM demo](../../part-03-model-families/11-qwen/README.md#the-browser-demo-changed-models) | `build_cvec` edits the completed row after the FFN skip add, before assignment to the next block. | Fork graph establishes the receiver. It does not establish capture provenance or parity for every cached browser build. |
| [Qwen3-4B: local study](../../part-03-model-families/11-qwen/README.md#matching-writers-branches-and-stops) | The vLLM capture reconstructed the update-plus-base sum; the edit reached the same logical sum through the update slot. | The two dated boots were separate lanes. Prefill replay did not establish live-decode parity or a browser release. |
| [Qwen3.6-35B-A3B: comparison](../../part-02-control-geometry/05-contrast-design/README.md#move-the-breakpoint-not-just-the-classifier) | Transformers captured and edited the completed 2,048-wide text row. | Prescribed-prefix separation did not hold up in the semantic output check. No vision or MTP result. |
| [Qwen3.8-27B](../../part-03-model-families/11-qwen/README.md#qwen38-27b-two-kinds-of-temporal-memory-one-residual) | Transformers returns the completed row. The vLLM adapter reconstructs the sum and changes only the pending slot, preserving the addend for the next norm. | The weight-only comparison and the separate hedging capture each have their own artifact and baseline; the hedging capture was already under an intervention. |
| [Qwen3.8-Flash-Next](../../part-03-model-families/11-qwen/README.md#flash-next-the-mlp-write-travels-with-its-gates) | Capture passively reconstructs the 10,240-wide gated combine. The vLLM edit feeds the materialized row to the next mix and clears the pending write and injection. | Aligned eager prefills matched the pooled reference direction, not every row or generated token. The Splash fold lane is a separate contract. |
| [Qwen4-35B-A3B](../../part-03-model-families/11-qwen/README.md#qwen4-count-the-right-list) | Transformers returns the 8,192-wide stream-major row after both writes. The release declares layer output. An earlier experiment labeled the site by the next layer's input, shifting the layer number by one. | 40 text blocks at the inspected pin. December precision and entry/output indexing are not bound for all arms; no stable-vLLM validation. |
| [GLM-5.3 flagship](../../part-03-model-families/12-glm-kimi/README.md#flagship-the-split-sum) | Capture takes the 6,144-wide sum. The vLLM edit changes the pending update so the carried base reconstructs the edited row at the next or final norm. | Archived NVFP4 capture and hotfix smoke are separate from the native FP8 and Int4/Int8 deployments. |
| [GLM-5.3-Flash](../../part-03-model-families/12-glm-kimi/README.md#flash-materialize-before-contracting) | Capture observes the folded row. The vLLM edit changes the completed 4 × 4,096 stack before the next learned read or terminal contraction. | A separate draft tap can see a pre-edit mean. Transformers derivation, day-zero vLLM and the later merged engine are distinct receipts. |

### Gemma text checkpoints

All nine use a completed text-block return in the audited Transformers
lane. Capture took the last prompt row; the edit changed the returned
text tensor before the next block's read or the final norm. The October
controls matched completion text with the edit disabled; they did not
compare tensors or certify non-text execution.

| [Model pin](../../part-03-model-families/13-gemma-nemotron/README.md#nine-checkpoints-several-ways-in) | Capture and edit boundary | Evidence and limit |
|---|---|---|
| Gemma 3 1B-it | Completed return from the text-only decoder. | Text-only lane; published selection has gaps. |
| Gemma 3 4B-it, 12B-it, 27B-it | Completed text return after modality assembly, three separate checkpoints. | No SigLIP-tower intervention tested. |
| Gemma 4 E2B-it, E4B-it | Completed text return downstream of per-layer embedding and the layer scalar. | Vision and audio towers are separate; no tower or assistant hook tested. |
| Gemma 4 12B-it | Completed return in the unified text backbone. | Not a callback on either image or audio embedder. |
| Gemma 4 26B-A4B-it | Completed return after the routed and always-on FFN results join and complete the skip. | Not a router intervention. The reported ExLlamaV3 v4 trial is a separate lane. |
| Gemma 4 31B-it | Completed return from the dense text backbone. | Text study did not validate vision or a compiled backend. |

### Inkling

| Model and lane | Capture and edit boundary | Evidence and limit |
|---|---|---|
| [Inkling Small NVFP4](../../part-03-model-families/14-inkling-hy4/README.md#sliding-windows-short-convolution-and-the-deferred-write) | Completed 4,096-wide row after reduction, short convolution and deferred MLP add, before the next attention norm. | September vLLM capture checked 42 blocks. The Spark bring-up is a separate engineering lane. |
| [Inkling 2 Mini](../../part-03-model-families/14-inkling-hy4/README.md#inkling-2-mini-a-repeated-middle-and-the-tool-boundary) | Transformers captures and edits the returned block partial by visit. A separate vLLM staging patch edits the current stack entry **before** the visit. | 24 physical blocks, 48 visits. Cache-off prefill confirms the count, not cached decode or equivalence of pre-visit and post-layer edits. |
| [Inkling 2 Mini: December honesty panel](../../part-03-model-families/15-looped-transformers/README.md#when-better-detection-fails-to-improve-the-outcome) | vLLM updates the final prompt row at the end of execution 32 and refreshes its prepared input for the next visit. | One B200, one sequence at a time. The repeated disabled control checks replay in that worker, not uninstrumented parity or concurrent serving. |
| [Inkling 2 Small](../../part-03-model-families/14-inkling-hy4/README.md#inkling-2-small) | The normalized 4,608-wide read entering the MLP after the attention write. All 48 physical layers (0–47) ran once and were captured. | 47 eligible layers (1–47) passed and were exported. The vLLM run with that file still had stopping failures at high reasoning effort. |

**Where did layer 0 go?** The December 21 capture has shape `[48, 4608]`.
For `attn_res_mlp_input`, the Captain Vector writer rejects `direction.0`.
Its opt-in exception applies only to a post-layer residual. The derivation
therefore tested `range(1, 48)`. Layer 0 has no test result. The five draft
layers and the final read at tap ID 48 are separate from these 48 visits.

### Other residual, recurrent and repeated-width models

| Model and lane | Capture and edit boundary | Evidence and limit |
|---|---|---|
| [Nanbeige4.2-3B](../../part-03-model-families/16-nanbeige/README.md) | vLLM reconstructs the pending MLP write plus base and replaces only the write. The pass seam adds and normalizes both. Each visit has its own KV owner. | September prefills span 44 visits over 22 blocks. No decode activation trace. |
| [ByteDance Ouro-2.6B](../../part-03-model-families/17-ouro/README.md) | The captured sum consists of the normalized MLP write and separate base. The adapter replaces only the write, with an add/norm at each pass end. | 192 prefill visits over 48 blocks. The studied vLLM path never calls the reference's learned gate; no decode timing result for adaptive exit. |
| [Tencent Hy4-preview-FP8](../../part-03-model-families/18-hy4/README.md) | The FFN scatter-add completes the four streams; the post-layer operation edits each stream. The trained attention-writer adapter is separate and edits before the attention add. | Prefill captures and a single-stage serving lane for the residual. The trained adapter's tensor-parallel parity and the combined intervention were not established. |
| [Kimi K3](../../part-03-model-families/19-kimi-k3/README.md#the-row-a-stage-actually-sends) | Capture reconstructs pending FFN write plus `prefix_sum`, not plus depth-block history. Write-back preserves the prefix; stages also transfer history for subsequent reads. | Two-stage text prefill evidence spans blocks 0–92. The final logits follow a learned history read and norm; no draft trace. |
| [Nemotron-3.5-Lightning](../../part-03-model-families/20-nemotron/README.md#fused-add-and-norm-and-residual-write-back) | Mamba, attention and MoE blocks return split writer/base state. Edit the pending slot so the first succeeding add-and-norm reconstructs the desired row. | Prefill covers 52 base blocks. Mamba recurrence and attention KV are separate state; MTP was not enabled in the intervention study. |
| [NemoChonk Nano: December 18 concatenation](../../part-02-control-geometry/06-what-probe-can-prove/README.md#screen-the-rows-before-fitting-the-direction) | After the block's final write, capture and edit the three stored streams as **one 9,216-wide row** in stream order. The next learned reads consume the changed state. | [Wide-state screen](../d-artifact-result-catalog/README.md#d7-nemochonk-nano): both poolings of the larger contrast cleared separation. No candidate met the delivery threshold. |
| [NemoChonk Nano: December 18 weighted read](../../part-02-control-geometry/06-what-probe-can-prove/README.md#geometry-passed-behavior-failed) | Fit on a learned weighted read averaged over prompt positions. Apply the edit **to each stream**. | Separate rejected comparison, 22/32 substantive answers. The concatenation's separation ratios do not apply. |
| [NemoChonk Nano: learned-read artifact](../../part-03-model-families/21-nemochonk/README.md#212-trace-mixer-and-shortcut-reads-before-normalization) | Fit on the successor's main 3,072-wide read. Edit the prepared mixer and any shortcut reads **before** RMSNorm. The stored streams stay intact. | Chapter 21's file covers blocks 10–36. The final reader at 39 has a zero basis even though the adapter handles it. |
| [NemoChonk Nano: comparison adapter](../../part-03-model-families/21-nemochonk/README.md#213-quantized-consumers-coverage-and-the-limits-of-a-package-comparison) | Edits the 3,072-wide learned read **after** RMSNorm. Direct input reads and post-write reads have different producer IDs. | The December 20 comparison tested complete packages. It cannot isolate norm order, reader coverage or quantized-consumer handling. |
| [Muse Glimmer 1.5 30B NVFP4](../../part-03-model-families/22-muse-glimmer/README.md#222-inspect-the-two-skip-additions-and-the-saved-mlp-base) | Edits the entire first return **after both skips**. The second return is the saved MLP base; the next block or auxiliary tap reads the changed first tensor. | H100: 352 aligned captures with drafting off. RTX 5090: [DFlash-2 acceptance](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#when-the-workload-changes-the-sign) with GLP v3 off and on. No draft result for the rejected v4 candidate. |

### Comparisons without the same runtime contract

| Model or artifact | Relevant boundary | Evidence and limit |
|---|---|---|
| [Muse Glimmer 30B NVFP4 (original)](../../part-03-model-families/22-muse-glimmer/README.md) | No edited boundary verified. | Stock runs and original checkpoint metadata do not identify the 1.5 hook. |
| [Llama 3.3 70B: competition and MCQ LoRA](../../part-03-model-families/23-llama/README.md) | Weight-side adapters on seven attention/MLP maps in each layer, not a GLP hook on the complete residual. | Two distinct artifacts. Original training-base revision and matched serving run not established. |
| [GPT-OSS 20B: MCQ GRPO card](../../part-03-model-families/24-gpt-oss/README.md) | The official reference completes both skips; no edited boundary for the uploaded derivative is verified. | Card only at the inspected pin. The official packed release and declared BF16 base are separate. |
| [GPT-OSS 20B, Qwen3-8B and R1-Qwen3-8B: model-diff studies](../../part-07-post-training-compression/36-post-training/README.md#a-fingerprint-is-not-a-training-record) | Intermediate paired activation captures for feature comparison; not a shared production hook. | Reported crosscoder experiments used two pairs distinct from V4 versus V4.1. No GLP deployment conformance or teacher identity follows. |
| [Qwen3-0.6B: attributed writer comparison](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md#observed-cpu-comparison-same-writer-then-a-different-site) | Compares same-writer edits with a completed-state hook in a CPU Transformers fixture. | The narrow French-versus-English fixture does not establish another Qwen checkpoint's boundary. |
| [Qwen3-30B-A3B: REAP](../../part-07-post-training-compression/37-reap-moe-compression/README.md#where-the-public-implementation-puts-the-breakpoint) | The calibration hook reads the sparse FFN input and router logits, reconstructs selection and scores unweighted expert outputs with their gates. Export removes experts and matching router rows. | Public source trace. Lasby et al. report the pruned results. No residual edit, per-run survivor list or measured deployment size follows from the unpruned pin. |
| [Closed service comparisons](../../part-04-behavioral-validation/28-domain-transfer-closed-services/README.md#observe-the-service-withhold-the-architecture-claim) | Request and response only; no verified internal capture or edit. | Output similarity does not identify a checkpoint, tensor, training lineage or hook. |

## A.7 KV cache and context limits

At token 32,768, which layers still have a key for token 0? Which of
them wrote their own copy? Answer those two questions before multiplying
a head count by a context length.

For one sequence of `T` positions, count each independent KV history once.
With equally wide keys and values, each retained position costs
`2 × KV heads × head width × bytes per value` per history. The first
factor counts K and V. A full history holds `T` positions. A sliding
history of width `W` holds `min(T, W)` with ideal eviction. Sum the
products across histories. Include scales for packed formats.

These are **logical target KV payloads**, in bytes (B) and GiB
(`1 GiB = 1,073,741,824 B`). Assume BF16 (2 B per value) except where
marked. **B/next token** is the net growth once every window is full.
The two GiB columns include the windows. **Limit** is the text position
field at the [A.5 pin](#a5-checkpoint-storage-by-package); the last
column evaluates the formula there. Neither column measures an allocation
or a successful run.

| Text model | Limit | B/next token | GiB at 32,768 | GiB at limit |
|---|---:|---:|---:|---:|
| Qwen3-30B-A3B | 40,960 | 98,304 | 3 | 3.75 |
| Llama 3.3 70B | 131,072 | 327,680 | 10 | 40 |
| Nanbeige4.2-3B | 262,144 | 180,224 | 5.5 | 44 |
| Ouro-2.6B | 65,536 | 1,572,864 | 48 | 96 |
| Gemma 4 E2B | 131,072 | 6,144 | 0.193 | 0.756 |
| Inkling 2 Mini / 2 Small, each | 1,048,576 | 32,768 | 1.156 | 32.156 |
| Qwen3.8-27B, GQA only | 262,144 | 65,536 | 2 | 16 |
| Muse Glimmer 1.5, BF16 | 1,048,576 | 13,312 | 0.482 | 13.076 |
| Muse Glimmer 1.5, mixed | 1,048,576 | 3,744 | 0.190 | 3.732 |

**Shared weights, separate histories.** For Nanbeige, each visit adds
`2 × 8 × 128 × 2 = 4,096 B` per token. Two passes over 22 layers give
`44 × 4,096 × 32,768 = 5,905,580,032 B`, or 5.5 GiB. Ouro writes 192
histories with twice as many KV heads. [Inkling 2 Mini](../../part-03-model-families/15-looped-transformers/README.md#the-cache-belongs-to-a-visit)
uses a separate cache per visit by default. Its 8 full and 40 windowed
visits cost as much KV as 2 Small's 48 distinct layers:
`4,096 × (8 × T + 40 × min(T, 1,024)) B`. Mini's optional cache sharing
changes the calculation. The November capture ran with caching off.

**Separate weights, shared histories.** On Gemma 4 E2B, the last 20 of
35 layers [reuse earlier keys and values](https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/gemma4/modeling_gemma4.py#L1198-L1230).
That leaves three full histories at 2,048 B per position and twelve
local histories at 1,024 B per position. The latter stop growing at
`12 × 512 × 1,024 = 6,291,456 B`.

**Check the representation.** Qwen3.8-27B's 16 full layers account for
the GQA row. Its other 48 layers need recurrent and convolution state.
Count such state separately for GDN, KDA, GDP and Mamba. For latent
attention, count the stored latent and any separate rotary keys. For
DeepSeek's compressed histories, check the compression schedule, window,
indexer and reuse across layers. A sparse reader can select 2,048 keys
and still need the rest as candidates for the next query.

**Check the limit.** Qwen3-30B-A3B illustrates why I keep the config field
separate. Its JSON says 40,960. [Qwen describes](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/README.md#processing-long-texts)
32,768 native positions and reports testing up to 131,072 with YaRN.
The pinned JSON has `rope_scaling: null`. The server can impose a lower
limit. Count the rendered prompt, including any template tokens, and
leave room for the reply.

### Muse Glimmer 1.5: what fits in memory?

The [RTX 5090 recipe](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/blob/c97bc016e53fffdc1550801ce43fba045e2eff18/README.md)
uses NVFP4 for full layers and BF16 for sliding layers. On each layer
`2 × 2 × 128 = 512` values cover K and V. In BF16 that's 1,024 B.
In [this NVFP4 layout](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/blob/c97bc016e53fffdc1550801ce43fba045e2eff18/image/sm120_nvfp4_prefill.cu#L1-L14)
it's 256 B of packed values plus `512 / 16 = 32` one-byte scales.

- Full: `13 × 1,048,576 × 288 = 3,925,868,544 B`.
- Sliding: `39 × 2,048 × 1,024 = 81,788,928 B`.
- Total: `4,007,657,472 B`, or **3.732 GiB**. Keeping full layers in
  BF16 instead costs 13 GiB for those layers alone.

The recipe reports **8.08 GiB** committed to the KV pool after warmup.
The pool holds live pages; adding the payload to it counts memory twice.
Page rounding, retained prefixes, in-flight chunks, simultaneous sequences
and replication across devices can all change the space required.
DFlash-2 has its own BF16 cache. Weights, graphs and workspaces also
occupy device memory. The recipe's pool figure gives no per-arm memory
measurement for the recall study below.

### Muse Glimmer 1.5: what came back?

[Herlon Aguiar](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/)
ran three prompts per target length on one RTX 5090 with DFlash-2 at
temperature zero. Each prompt asked for 16 codes. The [data](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/results.json)
give the actual input lengths. Each pair below counts correct codes out
of 48, **GLP v3 off / on**, including partial replies.

| Target tokens | Rendered prompt lengths | Cold | Warm |
|---:|---|---:|---:|
| 4,096 | 4,234; 4,189; 4,222 | 48 / 48 | 48 / 48 |
| 32,768 | 32,928; 32,861; 32,919 | 48 / 48 | 48 / 48 |
| 131,072 | 131,341; 131,202; 131,135 | 48 / 48 | 48 / 48 |
| 262,144 | 262,221; 262,283; 262,151 | 48 / 48 | 48 / 48 |
| 524,288 | 524,433; 524,448; 524,260 | 48 / 48 | 48 / 48 |
| 1,000,000 | 1,000,157; 999,912; 1,000,164 | 47 / 40 | 47 / 45 |

At the largest target, both cold runs returned all 16 early codes and
all 16 middle codes. With the codes spread out, the count fell from 15
to 8. The edited reply hit its output cap. Those seven missing answers
share one stop condition. To check whether a particular code was lost,
ask for it alone at the same depth. The immediate warm replay reused
the questions and nearly the entire prefix.

The [recipe authors' separate prefill test](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/blob/c97bc016e53fffdc1550801ce43fba045e2eff18/docs/experiments.md#native-sm120-nvfp4-prefill)
recovered **3/3** codes at **1,047,936** input tokens with both stock
and two-pass prefill. That's a longer prompt with fewer lookups.
Neither test establishes reliable retrieval across all 1,048,576
configured positions. [Chapter 22](../../part-03-model-families/22-muse-glimmer/README.md#224-a-second-reader-on-one-rtx-5090)
separates these runs from the H100 capture without drafting.

## Three lookups that catch common mistakes

1. **An 8,192-wide Qwen4 row.** A.1 says to read four 2,048-channel streams,
   not a single 8,192-channel attention head or Flash-Next's 10,240-channel
   carry. In the inspected stream-major layout, the third stream starts at
   offset `2 × 2,048 = 4,096`. `40` counts text blocks; adding the 27 vision
   blocks and one draft block doesn't add 28 visits to ordinary text decode.
2. **A counter reaches 48.** A.3 alone does not distinguish Inkling 2 Mini
   from 2 Small. On Mini, physical block 9 is visited at execution indices
   `9, 21, 33`; on 2 Small it is visited once, at 9. On the two whole-stack
   loops, physical block 9 maps to `9, 31` on Nanbeige and
   `9, 57, 105, 153` on Ouro. Same weight identity need not mean same cache
   slot. See [Chapter 15](../../part-03-model-families/15-looped-transformers/README.md).
3. **4 of 32 does not mean one eighth of the disk.** GPT-OSS 20B routes four
   experts in each block, yet both packages store the whole bank. The pinned
   [official index](https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/model.safetensors.index.json)
   reports 13,761,264,768 tensor payload bytes; the [Unsloth BF16 index](https://huggingface.co/unsloth/gpt-oss-20b-BF16/blob/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e/model.safetensors.index.json)
   reports 41,829,514,368. These numbers remain fixed if a different
   token selects four different experts. Neither is a KV-cache budget.

[Architecture chapters](../../README.md#part-iii--model-family-internals) · [GLP compatibility](../b-glp-compatibility/README.md) · [Artifact and result catalog](../d-artifact-result-catalog/README.md)
