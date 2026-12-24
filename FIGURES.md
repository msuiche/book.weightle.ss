# Figures and Attribution

The page numbers in print locate each drawing, including its repeated
uses. In the companion ZIP, search `SOURCES.tsv` for a figure number
to find its artwork, links and source chapter.
Architectural figures show logical producer–consumer order unless the caption
states that they depict physical storage or a recorded trace. “Original”
means drawn for this manuscript from the cited sources. No figure embeds an
external image or requires a browser to draw it.

The reading PDF includes `Model-Internals-examples.zip` in its attachments.
Extract the archive with its chapter directories intact. Each plotting script
reads the accompanying tables and writes the diagram in its chapter’s
`figures` directory. The online edition links the individual files below.

## Original architecture and method figures

| Figure | Canonical SVG | Source and scope |
|---|---|---|
| 1.1 | [Token and cache loops](part-01-foundations/01-checkpoint-anatomy/figures/token-and-cache-loops.svg) | Synthetic decoder trace; [illustrated chapter](part-01-foundations/01-checkpoint-anatomy/README.md) and [editable flow draft](part-01-foundations/01-checkpoint-anatomy/figures/token-and-cache-loops.mmd). |
| 2.1 | [Logical KV pages](part-01-foundations/02-residual-stream-and-writers/figures/logical-kv-pages.svg) | Original conceptual block table after the PagedAttention paper. Illustrative addresses. |
| 2.4 | [Routed writer](part-01-foundations/02-residual-stream-and-writers/figures/routed-writer.svg) | Synthetic weighted dispatch and skip. [Editable flow draft](part-01-foundations/02-residual-stream-and-writers/figures/routed-writer.mmd). |
| 3.1 | [Three timing windows](part-01-foundations/03-measurement-without-distortion/figures/three-clocks.svg) | Illustrative timelines for [Aguiar’s timing protocols](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/results.json). |
| 3.2 | [Fused add-and-norm traffic](part-01-foundations/03-measurement-without-distortion/figures/fused-add-norm-traffic.svg) | Logical intermediate transfer accounting; no measured GPU traffic. |
| 3.3 | [From scheduled row to recorded copy](part-01-foundations/03-measurement-without-distortion/figures/decode-replay.svg) | Illustrative two-rank replay. Trace a token's request and position through an all-reduce and a device copy. |
| 4.2 | [Probe and output head](part-01-foundations/04-direction-as-object/figures/04-probe-vs-output.svg) | [Two-token decoder](part-01-foundations/04-direction-as-object/code/probe_vs_output.py) with independent patches to the same live row. Illustrative. |
| 9.1 | [Two patches](part-02-control-geometry/09-weight-edits-lora-quantization/figures/two-patches.svg) | Illustrative trace of two fresh calls with a saved weight edit or a one-call activation edit. |
| 9.3 | [Cost of an activation edit](part-02-control-geometry/09-weight-edits-lora-quantization/figures/asp-cost.svg) | [Rank-one arithmetic](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#the-runtime-cost-of-activation-space-programming) on Muse rows. Logical operation count, independent of GPU timing. |
| 9.4 | [Writer, sum or reader?](part-02-control-geometry/09-weight-edits-lora-quantization/figures/writer-sum-reader.svg) | Original rectangular example. Two edits give identical scores but different inputs to the reader. |
| 10.1 | [DeepSeek pending FFN write](part-03-model-families/10-deepseek-v4-v41/figures/10-01-pending-ffn-write.svg) | Historical 0731 shape probe, decoder loop and fold sources. [Editable flow draft](part-03-model-families/10-deepseek-v4-v41/figures/10-01-pending-ffn-write.mmd). |
| 10.3 | [Which producer supplied the row labeled 39?](part-03-model-families/10-deepseek-v4-v41/figures/10-03-fold-labels.svg) | Label each saved row with its producer ID. When the [request starts at 1](part-03-model-families/10-deepseek-v4-v41/README.md#which-layer-supplied-row-zero), the first response still comes from slot 0. |
| 11.1 | [Qwen return contracts](part-03-model-families/11-qwen/figures/qwen-return-contracts.svg) | Qwen3.8 and Flash-Next vLLM source; the two delayed operations have different operands. |
| 11.2 | [Qwen4 text topology](part-03-model-families/11-qwen/figures/qwen4-text-topology.svg) | Pinned config and Transformers implementation; count text, vision and drafter separately. |
| 12.1 | [GLM residual phases](part-03-model-families/12-glm-kimi/figures/glm-residual-phases.svg) | Audited flagship and Flash vLLM loops; split sum versus widened fold. |
| 13.1 | [Gemma input branches](part-03-model-families/13-gemma-nemotron/figures/gemma-input-paths.svg) | Pinned Gemma 3 and 4 configs, tower and unified implementations. |
| 14.1 | [Inkling Small deferred write](part-03-model-families/14-inkling-hy4/figures/inkling-small-deferred-write.svg) | Original Inkling Small serving caller and short convolution, not either Inkling 2 model. |
| 15.1 | [Looped decoder schedules](part-03-model-families/15-looped-transformers/figures/looped-transformer-schedules.svg) | Pinned Inkling Mini, Nanbeige and Ouro execution schedules, not a learned-exit measurement. |
| 15.3 | [Which score changes the row?](part-03-model-families/15-looped-transformers/figures/15-mini-live.svg) | [Paired outcomes](part-03-model-families/15-looped-transformers/data/mini-live.csv). The [separate gate](part-03-model-families/15-looped-transformers/README.md#follow-the-changed-row-to-its-next-reader) can change the decision while the original score still sets the displacement. |
| 18.1 | [Hy4 identity hyper-connections](part-03-model-families/18-hy4/figures/hy4-identity-hyperconnections.svg) | NVIDIA image decoder, scatter-adds and stage transport. |
| 19.1 | [Kimi routed width](part-03-model-families/19-kimi-k3/figures/kimi-latent-routing.svg) | Inspected routed path, shared expert and latent-to-residual projection. |
| 19.2 | [Kimi stage boundary](part-03-model-families/19-kimi-k3/figures/kimi-stage-boundary.svg) | `KimiLinearModel.forward` and auxiliary versus stage boundary consumers. |
| 20.1 | [Nemotron state lifetimes](part-03-model-families/20-nemotron/figures/nemotron-state-lifetimes.svg) | vLLM v0.27.1 recurrent, attention and routed paths; logical state, not allocated storage. |
| 22.2 | [Muse memory layout](part-03-model-families/22-muse-glimmer/figures/muse-memory.svg) | [Pinned RTX 5090 recipe](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/tree/c97bc016e53fffdc1550801ce43fba045e2eff18). Logical cache lifetimes and storage formats. |
| 23.1 | [Llama decoder and adapter](part-03-model-families/23-llama/figures/llama-decoder-lora.svg) | Llama config, PEFT manifests and logical LoRA calculation. No measured activation hook. |
| 24.1 | [GPT-OSS sparse decoder](part-03-model-families/24-gpt-oss/figures/gpt-oss-sparse-decoder.svg) | Official 20B config and audited Torch implementation. No measured derivative. |
| 27.1 | [Token verifier and tool boundary](part-04-behavioral-validation/27-tool-calling-speculative-decoding/figures/token-verifier-and-tool-boundary.svg) | Original logical schematic; verifier vs independent application authorization. |
| 29.1 | [Where did the effect disappear?](part-05-failure-analysis/29-when-direction-is-wrong/figures/failure-decision-tree.svg) | Original diagnostic tree. Each branch names the next observation. |
| 32.1 | [GGUF offsets](part-06-formats-integration-runbooks/32-gguf-model-artifacts/figures/32-gguf-offsets.svg) | Upstream GGUF layout and constructed offsets, not to scale. |
| 33.1 | [GLP read/write](part-06-formats-integration-runbooks/33-glp-file-format/figures/33-glp-read-write.svg) | Original symbolic apply sequence based on the v4 specification. |
| 34.1 | [Two Muse requests](part-06-formats-integration-runbooks/34-runtime-integrations/figures/muse-request.svg) | Illustrative request strengths through the [Muse scheduler and decoder patch](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/blob/c97bc016e53fffdc1550801ce43fba045e2eff18/image/patch_muse_glp.py). |
| 34.2 | [Consumer edges](part-06-formats-integration-runbooks/34-runtime-integrations/figures/consumer-edges.svg) | Logical data flow from each [adapter](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#346-read-the-four-consumers-then-check-replay) to a distinct reader. |
| 34.3 | [Which value reaches the next operation?](part-06-formats-integration-runbooks/34-runtime-integrations/figures/34-replay.svg) | Original replay exercise: current host reference, captured address and frozen constant after a rebind. [CPU example](part-06-formats-integration-runbooks/34-runtime-integrations/code/replay_contract.py). |
| 35.1 | [The policy changed](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/figures/card-policy.svg) | Illustrative executor traces with a local status card. |
| 36.1 | [Post-training inputs and evaluation](part-07-post-training-compression/36-post-training/figures/post-training-dataflow.svg) | Original synthesis of InstructGPT, DPO and DeepSeekMath methods; validation not in the training gradient. |
| 37.1 | [REAP observer and reroute](part-07-post-training-compression/37-reap-moe-compression/figures/reap-observer-and-reroute.svg) | Original schematic from Qwen dispatch and REAP observer/pruner; study design, no local measurement. |
| E.1 | [SuperSONIC control boundaries](figures/supersonic-control-boundaries.svg) | Original redraw from [Luo et al., §5 and Figures 23/28](https://nvlabs.github.io/SuperSONIC/SuperSONIC_v0.pdf). [Editable flow draft](figures/supersonic-control-boundaries.mmd). No NVIDIA artwork or screenshots reused. |

Chapter-local Mermaid drafts with the same basename capture the flow when a
figure was drafted in Mermaid. The final artifact is the SVG.

## Original quantitative figures

| Figure | Data and generation | Evidence scope |
|---|---|---|
| [8.1: 1214 tool-chain gate](part-02-control-geometry/08-dose-and-coverage/figures/08-1214-tool-gate.svg) | [JSON](part-02-control-geometry/08-dose-and-coverage/data/1214-tool-gate.json) · [Python](part-02-control-geometry/08-dose-and-coverage/code/plot_tool_gate.py) | Sum six scores for each of three repeats in four conditions. [The gate](part-02-control-geometry/08-dose-and-coverage/README.md#a-well-formed-call-can-still-fail-the-task) requires 10/12 on every repeat. The figure covers the original layer span only. |
| [15.2: Two gates, one orthogonal edit](part-03-model-families/15-looped-transformers/figures/15-mini-gates.svg) | [CSV](part-03-model-families/15-looped-transformers/data/mini-summary.csv) · [Python](part-03-model-families/15-looped-transformers/code/plot_mini.py) | [Paired distances](part-03-model-families/15-looped-transformers/README.md#which-instruction-reads-the-score) for 32 held-out benign prompts at three visits. Compare the final row with the mean over positions. Negative values mean greater error. |
| [15.4: One exchanged row](part-03-model-families/15-looped-transformers/figures/15-mini-recovery.svg) | [CSV](part-03-model-families/15-looped-transformers/data/mini-recovery.csv) · [Python](part-03-model-families/15-looped-transformers/code/plot_recovery.py) | [Exchange one row](part-03-model-families/15-looped-transformers/README.md#exchange-one-row-at-the-restart) in both directions for each of 24 pairs. Divide each distance by the clean gap at the same visit before taking the median. |
| [15.5: One row exchanged in three looped models](part-03-model-families/15-looped-transformers/figures/15-register-comparison.svg) | [Mini](part-03-model-families/15-looped-transformers/data/mini-recovery.csv) · [Nanbeige](part-03-model-families/15-looped-transformers/data/carry/nanbeige/answers.csv) · [Ouro](part-03-model-families/15-looped-transformers/data/carry/ouro/answers.csv) · [Python](part-03-model-families/15-looped-transformers/code/plot_registers.py) | Same 24 pairs in both directions. The last panel uses each model’s own final observation site. |
| [15.6: After the first-pass exchange](part-03-model-families/15-looped-transformers/figures/15-carry-distances.svg) | [Nanbeige](part-03-model-families/15-looped-transformers/data/carry/nanbeige/distances.csv) · [Ouro](part-03-model-families/15-looped-transformers/data/carry/ouro/distances.csv) · [Python](part-03-model-families/15-looped-transformers/code/plot_carry.py) | [Compare the same token](part-03-model-families/15-looped-transformers/README.md#the-same-register-on-nanbeige-and-ouro) before and after RMSNorm at each pass end. Each circle marks the median of 48 exchanges. |
| [26.1: Paired grades](part-04-behavioral-validation/26-capability-and-fidelity/figures/muse-accuracy.svg) | [JSON](part-04-behavioral-validation/26-capability-and-fidelity/data/muse-accuracy.json) · [Python](part-04-behavioral-validation/26-capability-and-fidelity/code/plot_muse_accuracy.py) | [Aguiar](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/), 7,148 paired grades at each temperature. Count both directions of change. |
| [27.2: Last auxiliary tap](part-04-behavioral-validation/27-tool-calling-speculative-decoding/figures/aux-tap-acceptance.svg) | [CSV](part-04-behavioral-validation/27-tool-calling-speculative-decoding/data/aux-tap-acceptance.csv) · [Python](part-04-behavioral-validation/27-tool-calling-speculative-decoding/code/plot_aux_acceptance.py) | Divide accepted draft tokens by proposed tokens for each prompt class and [tap position](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#target-state-and-the-auxiliary-path). These six ratios describe draft acceptance, not target accuracy. |
| [27.3: DFlash-2 acceptance](part-04-behavioral-validation/27-tool-calling-speculative-decoding/figures/muse-acceptance.svg) | [JSON](part-04-behavioral-validation/27-tool-calling-speculative-decoding/data/muse-acceptance.json) · [Python](part-04-behavioral-validation/27-tool-calling-speculative-decoding/code/plot_muse_acceptance.py) | Aguiar, [draft counters](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/results.json). Recompute acceptance without MMLU-Pro. |
| [31.1: Serving cost](part-05-failure-analysis/31-when-serving-changes-result/figures/muse-throughput.svg) | [JSON](part-05-failure-analysis/31-when-serving-changes-result/data/muse-throughput.json) · [Python](part-05-failure-analysis/31-when-serving-changes-result/code/plot_muse_throughput.py) | Aguiar, [32-slot queue](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/results.json). Divide generated tokens and requests by the same block times. |

## Shared architecture diagrams

| Canonical SVG | In-book figures | Origin and attribution |
|---|---|---|
| [NemoChonk learned reads](figures/01-nemochonk-wide-residual.svg) | 2.3, 4.1, 11.3, 21.1 | Matt Suiche / Weightless. The SDK reads the mixed row before RMSNorm. |
| [Muse completed residual](figures/02-muse-post-layer-residual.svg) | 2.2, 13.2, 22.1 | Matt Suiche / Weightless. The first return already includes the saved base. |
| [Inkling normalized MLP input](figures/03-inkling-attnres-mlp-input.svg) | 14.2 | Matt Suiche / Weightless. Inkling 2 Small AttnRes only. |
| [DeepSeek V4.1 two-site contract](figures/04-deepseek-hyperconnections.svg) | 9.2, 10.2 | Matt Suiche / Weightless. The later adapter has two sites. The diagram cannot establish which sites the 1214 comparison exercised. |
| [Two routes to the same read](figures/05-hook-site-comparison.svg) | 7.1 | Original pending-versus-completed return trace. Compare the four [consumer paths](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#346-read-the-four-consumers-then-check-replay). |
| [Nanbeige architecture](figures/nanbeige-architecture.svg) | 16.1 | Matt Suiche, [*Steering a Loop*](https://weightle.ss/blog/steering-a-loop-control-vectors-meet-the-looped-transformer/), Nanbeige diagram. Optional branches shown are not part of the pinned execution. |
| [Ouro architecture](figures/ouro-architecture.svg) | 17.1 | Matt Suiche, same [Weightless article, Ouro follow-up](https://weightle.ss/blog/steering-a-loop-control-vectors-meet-the-looped-transformer/#the-day-after-ouro-answers-the-depth-question). Gate drawing is a readout description, not evidence of a short circuit. |

The Inkling diagram shows the current partial after attention. In the two
loop diagrams, pass-end normalization lies on the repeat path. Only the
Ouro reference model reads the exit gate.

Matt Suiche’s original text and illustrations are available under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
This license excludes Dark Jensen’s foreword and third-party material.

[Contents](README.md) · [Bibliography](BIBLIOGRAPHY.md)
