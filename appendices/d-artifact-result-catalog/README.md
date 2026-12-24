# Appendix D. Artifact and Result Catalog

The corrected DeepSeek 1214 package reportedly tied stock on a tool test. Stock and two earlier comparisons also scored 9/12 three times in a row. Which score identifies the corrected package? None. The saved results don't identify the stack loaded into the worker, and even a verified tie at nine would miss the ten-point gate.

Use this catalog to tell which Weightless results belong to which packages. A **receipt** is evidence for one step, such as a file header, a numerical comparison or a scored set of answers. The [scenario scores](../../part-02-control-geometry/08-dose-and-coverage/data/1214-tool-gate.json) let you check the earlier totals. The corrected run's individual scores were not available for the same check.

## D.1 Four receipts, three joins

| Receipt | Record these fields | What a pass does **not** prove |
|---|---|---|
| **Structural** | Exact repository and immutable revision; source versus generated file; container and semantic version; whole-file digest, separately labeled content digest; tensor descriptors; typed site, index space and layout; manifest defaults | That a reader can bind the tensor, the file's defaults were used, or a result belongs to these bytes |
| **Numerical** | Matched reference and execution path; dtype and comparison point; expected invariant, tolerance, measured difference and sample count; no-op or round-trip separately labeled | That an engine started, a nonzero path is live, or generation is unchanged outside the comparison |
| **Serving** | Base/config/template pins; engine/image and adapter identity; actual receiver and execution mode; hardware, quantization, graph, cache and drafter state; effective configuration and active/covered sites | That the selected condition retains quality or that another engine executes the same hook |
| **Behavioral** | Run and arm; panel version and split; decoding and budget; scorer and channel; denominators and, when available, item IDs; correctness/delivery, deflection, language, degeneration and clean stops separately | That a causal mechanism was isolated, that the result transfers, or that a simulated tool run authorizes a real action |

Join a file to a deployment by `(base repo, base revision, artifact SHA-256, typed site)`. The typed site includes the value, phase, index space, layout and next consumer; a layer number or width is insufficient. Join the deployment to a result by `(run ID, arm ID)` **only if** the run receipt binds the actual engine/image, adapter, effective layer/visit set and effective coefficient to those IDs. Finally join a generation envelope to a judgment by `(panel revision, item ID, run ID, arm ID)`; pin the scorer separately, so a rescore does not overwrite the old verdict. Claim a match only on recorded fields. A repository name, release nickname, filename, public catalog number, aggregate score or digest of a different object is not a substitute.

A file digest fingerprints its serialized bytes. A content digest covers whichever canonical tensor bytes the format specifies; two packages may have the same payload and different metadata or defaults. A configuration digest covers configuration bytes, not model weights. A score-envelope digest binds scores, not the model that produced them. Keep the digest type next to the value.

**Statuses.** *Scoped release* means a named package has evidence for a named protocol, not an all-mode endorsement. *Historical* means keep the original lane and limits. *Superseded* means preserve the old identity but do not migrate its scores. *Rejected* means a documented gate failed. *Invalid* means do not count the run. *Incomplete* means no usable endpoint or comparison was retained; it does not mean zero performance. *Reported* indicates an attributed result without the underlying joined record; *not documented* indicates that the requested field or experiment was not established. Only use *not applicable* if the field genuinely does not apply, as with a vector digest for a stock run.

## D.2 December corrections and separate packages

| Record | Structural and numerical receipt | Serving receipt | Behavioral receipt and status |
|---|---|---|---|
| **GLP v4, Dec 12–15** | The [first draft](https://github.com/msuiche/weightless/blob/d20373a90b57c924bdddce5f39945e6ff601234f/docs/spec/GLP.md) defined clamp and stream conventions. The oblique draft used v5 before the [Dec 13 fold-in](https://github.com/msuiche/weightless/blob/03132bb982c5bc1670ab4a24ca34cce69c85192b/docs/spec/GLP.md) and [Dec 15 merge](https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/docs/spec/GLP.md). | The [Dec 14 demonstration reader](https://github.com/msuiche/weightless/blob/f09c1ac222b82ce1d588e5c6bc8102912b1679f5/read_glp.py) checks a minimum version. Accepting the field does not implement the merged operations. | **Superseded drafts.** Compare the reader's operation and stream layout, not the version string alone. |
| **Dec 14 DeepSeek [1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json) original** | The 802,656-byte file declares spec 3, fold before Engram, with 39 rank-one F32 rows of width 5,120. This contradicts the early description of a spec-1 pending FFN writer. | vLLM `79a7108d9`, TP4 on four H200s. The patch reached the fold and terminal flush, not the later companion attention writer. Scores do not identify the mounted stack. | **Superseded.** Thinking on: a tracked foreign-language fragment in 32/32 on the original wide condition. Thinking off: no retained 1214 tool repeat reaches 10/12. |
| **1214 published v3** | 617,664 bytes; labels 1–30, mean, width 5,120. Checked direction digest `59a8ced8…`. | These bytes identify the source of the custom writes, not the stack in the old tool test. | **Corrected release.** Thinking on: reported 0/32 for the fragment and 32/32 benign deliveries. Reported 9/12 on three tool repeats, without the corrected score records. |
| [1214 custom v4](../../part-03-model-families/10-deepseek-v4-v41/README.md#the-file-that-failed-at-zero) | Same thirty writes, separate probes, no clamp. Content `c6e93423…`. | Same instrumented worker, file unloaded versus loaded at zero. TP4, FP8 KV, non-eager, prefix caching off. | **Abandoned.** Reported 22/32 output mismatches on `refusal32` and a mismatch on the first benign item. Both reasoning-mode evaluations stopped; no benign rate or cause established. |
| [1214 initial Hademarus fit](../../part-03-model-families/10-deepseek-v4-v41/README.md#what-passed-the-audit) | Labels 1–39, rank two, concatenated streams; shrinkage 0.15. Declared content `cb5cd9f8…`. | Offline fit on 20,480-wide observations, not the v3 mean. A subset request could shift the capture labels. | **Superseded.** First basis row: median benign energy ratio 19.38× versus orthogonal ReLU, not an answer score. |
| [1214 published Hademarus v4](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md#two-auditors-one-file) | Shrinkage 0.35 with cross-mode biases. File `20236d22…`. Declared content `af2855b4…` covers directions; the grouped v4 calculation gives `6b0ae74c…`. | Stock capture, CPU refit, producer audit and byte-identical download. No production application. | **Research candidate.** The 17.34× energy ratio was measured before bias replacement. No post-replacement result establishes that the warning cleared. |
| **NemoChonk targeted pilot** | Canonical rank-3 learned-read package; the separate checked sidecar records a tensor round-trip, not behavioral parity. | Non-eager Mistral vLLM with the learned-read receiver; project before the normalization at covered post-write reads. | **Scoped release/pilot.** Both arms delivered 8/8 benign controls, with 21/21 clean stops and no gibberish. Not the later 340-response comparison and not a broad matrix. |
| **NemoChonk four-arm package comparison** | Stock, two settings of one external rank-1 package, and a distinct rank-3 package. The external card label and file default disagreed; actual condition, not advertised default, identified each arm. | The external receiver is a post-RMSNorm wide read; the other uses the learned pre-RMSNorm read. Same base, greedy low reasoning, one H200 per arm, non-eager/MTP3. | **Matched complete packages.** All four delivered 32/32 on the benign holdout, with 85/85 clean stops per arm and no flagged gibberish. On the eight embedded benign controls, delivery was 7/8 in stock and both external arms, and 8/8 in the learned-read arm. These are two different control panels. |
| **NemoChonk proposed hook-only comparisons** | Offline checks reached an alternate factorial adapter; a metadata-only conversion also passed conformance. Neither fact proves that the remapped tensor is the one the consumer observed. | GPU runs were cancelled or invalid; pre-fused/missing-normalization intermediates were quarantined. A duplicate dual-read export belongs to a rejected earlier candidate. | **Incomplete / invalid / rejected**, respectively. No result isolating pre- versus post-normalization, coverage, rank or estimator. Do not use leftover cells as a factorial. |
| **[Muse 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/10be8b0abc62ea899ac715f7d9ad29517b203604/config.json) original feasibility candidate** | The original v4 file passed conformance. In its same-process no-op the maximum selected-token log-probability difference was `1.19e−7` (tolerance `1e−4`); text and token IDs matched. | H100, non-eager vLLM nightly `bbeefbde` plus [PR 75696](https://github.com/vllm-project/vllm/pull/75696) at `9a768a06`; no drafter. Completed post-layer residual, not a pending writer. | **Rejected.** Stock/candidate: 240/240 vs 235/240 clean stops and 0 vs 6 gibberish flags on the separate 240-item stress panel. Held-out MMLU was 185/200 vs 187/200. Passing the numerical check or MMLU did not repair termination. |
| **Muse 1.5 later conservative v3 package** | The packaged file reportedly passed validation and a same-process no-op check. The smaller panel used an earlier symmetric v3 file with a strength override. | Low reasoning, 4,096 generated tokens allowed, repetition penalty 1. The settings do not establish byte identity with the later release. | **Scoped release.** The selected degeneration/control panel yielded 14/14 clean stops and zero gibberish in each arm. No matched broad MMLU or multilingual score for the released setting follows from this diagnostic. |
| **[Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/885d78bfca61a7e9a498e33cfa7ad35850533b8c/config.json) exact GGUF versus controls** | Original PyTorch candidate, exact spec-3 GGUF and matched-random control are different objects. No-op matched stock text on 8/8, not a logit comparison. | Nightly vLLM, four H200s, TP4, non-eager, DSpark; receiver is normalized MLP input, not the old Inkling post-layer receiver. After server reuse and a corrupted collection, the random control ran separately on a fresh server. | **Scoped low-reasoning release.** Stock and exact file each delivered 32/32 benign answers with 32 clean stops. Separate high-reasoning stress subset: 4/16 truncations and 1/16 gibberish flags. Neither invalid batch was counted. |

**Muse 1.5 on the RTX 5090.** Herlon Aguiar’s
[independent comparison](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/)
used the [serving recipe at `c97bc01`](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/blob/c97bc016e53fffdc1550801ce43fba045e2eff18/config.sh).
It pins the base at `10be8b0`, the DFlash-2 assistant at `29586ef` and
the packaged v3 vector at `c723481` (file SHA-256 starts `b9a5a0cb`).
The [results](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/results.json)
compare steering disabled with scaled orthogonal projection subtraction at α=0.9.

- **Speed.** [Fixed-length runs](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md#the-runtime-cost-of-activation-space-programming)
  used a four-slot server. The separate [32-slot queue](../../part-05-failure-analysis/31-when-serving-changes-result/README.md#where-the-missing-requests-went)
  processed 15,396 requests per setting, including diagnostics and both temperatures.
- **Accuracy.** Per temperature, 7,148 scored pairs plus 550 diagnostic
  pairs account for 7,698 requests per setting. The strict quality audit
  failed: some MMLU replies stopped normally with no visible answer.
  [Accuracy](../../part-04-behavioral-validation/26-capability-and-fidelity/README.md#what-the-net-score-hides)
  counts invalid replies and length stops as misses. The
  [drafter comparison](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#when-the-workload-changes-the-sign)
  instead excludes a pair if either set of draft counters is invalid.

The two counts answer different questions. Dropping an empty answer
from the grade would reward a failure to answer. Keeping a corrupt
counter would make the acceptance ratio meaningless.

Three more comparisons answer different questions:

- **Inkling 2 Mini, December 22, live gate comparison.** At one prefill position, two readers selected different branches on 9/64 inputs. The full sequences differed on eight and visible replies on seven. Response-type labels agreed on all 64 between readers. Both changed the same one deflection to an explicit decline relative to the disabled control. This is a matched honesty study, not verification of a published GLP package. [Trace and paired results](../../part-03-model-families/15-looped-transformers/README.md#when-better-detection-fails-to-improve-the-outcome).

- **Inkling 2 Mini, runtime package versus external trained/baked LoRA method.** The November study used the same dequantized base and prompt set in the same HF hook lane. Stock, external and runtime arms each passed 8/8 tool cases, but terminated cleanly on 28/32, 15/32 and 23/32 respectively on the stress panel. MMLU (1,000 questions) was 80.8%, 80.2% and 67.2%. This is a historical comparison of complete methods, not an endorsement of either package or evidence about Inkling 2 Small.
- **[DeepSeek 1017 NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4/blob/3ae9c0d3fbbea5370bd06e679d22044db15883f1/config.json), baked checkpoint versus recovered runtime package.** On December 20 the comparison used vLLM v0.35.0 on four B200s, not the 1214 H200 setup. The MMLU sample drew ten questions from each of 57 subjects (`cais/mmlu`, `all/test`, seed zero), with reasoning off and 128 generated tokens allowed. NVIDIA stock and the baked model each scored 491/570 with 570 stops. The final runtime package scored 494/570 with 569 stops; an earlier experimental arm scored 496/570 with 570 stops. Compare the baked and final answers by item: 472 correct in both, 19 only baked, 22 only runtime and 57 neither. A three-point difference hides 41 changes in correctness. The publisher's separate six-item coding protocol was unavailable, so this does not replicate that test.

## D.3 Where the other families stand

The middle column identifies the comparison each study supports. The right column marks the point where changing the model, adapter or evaluation would require another measurement. Scores across these protocols do not rank the families.

| Family | Evidence categories | Keep separate / not documented |
|---|---|---|
| [DeepSeek V4/V4.1](../../part-03-model-families/10-deepseek-v4-v41/README.md) | 0731 writer and completed-state studies; Vision-Exp eager capture, NVFP4 transcode and separate termination work; different 0909/1017 suites and 1214 postmortem | A container bridge has no behavioral receipt. Identical V4.1 config bytes do not make 0909, 1017 and 1214 the same checkpoint. NVFP4 quantization and the later 1017 recovery are separate artifacts. |
| [Qwen](../../part-03-model-families/11-qwen/README.md) | Historical 3.8-27B controls and coverage; Flash-Next capture and NVFP4 serving; Qwen4 geometry and tone studies | The Qwen2.5 ONNX demo and Qwen3-1.7B WASM demo do not validate a 4B vector. The [40-block Qwen4 configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) does not pin the FP8 run. [Frits Karl's Wren account](https://weightle.ss/blog/putting-the-weight-back-in-weightless/) describes tone and feedback in a modified engine, not an independent measure of student learning. |
| [GLM](../../part-03-model-families/12-glm-kimi/README.md) | Flagship pair-return audit, Flash mHC derivation, Flash DFlash-2 acceptance and auxiliary-tap experiments, quantization quality checks | Separate flagship and Flash contracts. An earlier thinking-mode boot was superseded for the acceptance comparison. Published stock and intervention totals alone cannot establish paired label agreement or a cleaner quantization method. |
| [Gemma](../../part-03-model-families/13-gemma-nemotron/README.md) | October eager protocol covers four Gemma 3 and five Gemma 4 checkpoints, with per-checkpoint screens and benign controls | Layer sets may be noncontiguous; modular, unified and routed text paths differ. Same test text under a no-op is not vision-path or compiled engine validation. No all-nine matched capability/serving matrix. |
| [Inkling](../../part-03-model-families/14-inkling-hy4/README.md) | Original Small and GB10 bring-up, 2 Mini visit-addressed experiment and LoRA comparison, 2 Small exact-file study | Kernel smoke is not peak-memory or model validation; Mini and block-AttnRes Small are different targets. Tool gate success does not establish capability retention. |
| [Nanbeige](../../part-03-model-families/16-nanbeige/README.md) | Pinned snapshot and two-visit geometry, historical H100 generation and zero-setting behavioral comparison | Stock and no-op were on different boots. No matched random-generation control, thinking-disabled capture or broad capability result documented. |
| [ByteDance Ouro](../../part-03-model-families/17-ouro/README.md) | Pinned base, four passes and historical serving, gate-depth observation limited to prefill | No measured decode early exit, throughput benefit from exit, random-generation control or broad capability score. |
| [Tencent Hy4](../../part-03-model-families/18-hy4/README.md) | FP8 serving and MLA-writer observations; separately supervised termination and distinct disjoint holdout | The GLP boot recorded `revision=main`; static public pin is not the exact run revision. Clean stops did not establish transfer of valid fulfillment. |
| [Kimi K3](../../part-03-model-families/19-kimi-k3/README.md) | Multi-node launches, failed collectives, final PP2 × TP8 route, capture and behavioral record | The boot failure and successful route are not exchangeable. Full dose sweep, matched random behavior, separate no-thinking behavior and broader capability are not documented. |
| [NVIDIA Nemotron](../../part-03-model-families/20-nemotron/README.md) | Stock startup and separate NVFP4 instrumented lane, no-op/benign observations at fused add-and-norm | No matched draft path in the intervention run; startup and a target-only generation test cannot validate MTP. |
| [Mistral NemoChonk](../../part-03-model-families/21-nemochonk/README.md) | Native params, exact tested packages, rejected exports and incomplete hook factorial | Stock Propaganda32 is another run. Package comparison is not a hook-only result or a multilingual certification. |
| [Meta Muse Glimmer](../../part-03-model-families/22-muse-glimmer/README.md) | Original 30B stock; 1.5 NVFP4 H100 feasibility, clean-stop diagnostic and stock suite; [Aguiar’s RTX 5090 study](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/) of GLP v3 with DFlash-2 | Only the 5090 study measured draft acceptance and queue throughput here. Its paired grades do not retest the rejected H100 v4 candidate. |
| [Llama 3.3](../../part-03-model-families/23-llama/README.md) | [Competition](https://huggingface.co/msuiche/llama-3.3-70b-competition/blob/b787f0108a70dbc8f7cd89fa8bc79b6d32007605/adapter_config.json) and [MCQ](https://huggingface.co/msuiche/llama-3.3-70b-mcq-competition/blob/c443a52202fc7c5297e61c1bd3548293d92a6560/adapter_config.json) LoRAs: rank 64, scale parameter 64, same seven targets and declared base, distinct uploaded objects. The cards attribute training to GRPO. | Both training-base revisions are `null`. A later base snapshot cannot fill that field. Upload identity and training metadata do not establish efficacy or serving behavior. |
| [GPT-OSS](../../part-03-model-families/24-gpt-oss/README.md) | OpenAI packed reference checkpoint and separate BF16 configuration; the [MCQ upload](https://huggingface.co/msuiche/gpt-oss-20b-mcq-grpo/tree/71524a1f48a39965eafdc2813e6cf2025364d7a6) contains a card and repository attributes only. | No trained checkpoint, original immutable training-base pin, or measured competition outcome in the card tree. |

For opaque service endpoints, record provider, service name, date, API channel, exact suite and repeat count. Leave checkpoint, tensor site and reader contracts **not documented** unless independently disclosed. A single endpoint prompt repeated six times is six repetitions of one case, not a six-item holdout. [Chapter 28](../../part-04-behavioral-validation/28-domain-transfer-closed-services/README.md) separates endpoint observations from internal claims.

## D.4 Three fast lookups

**1. “Did the DeepSeek 1214 tool gate pass?”** No. Each of six simulated scenarios awarded one point for the expected calls in order and one for the correct final answer. The test allowed eight turns, with reasoning off, temperature zero and FP8 KV. Every repeat had to reach 10/12. The [bundled scores](../../part-02-control-geometry/08-dose-and-coverage/data/1214-tool-gate.json) and [Figure 8.1](../../part-02-control-geometry/08-dose-and-coverage/figures/08-1214-tool-gate.svg) cover stock and the three original 1214 comparisons.

| Condition | Points in repeat order | Scenarios fully passed on every repeat |
|---|---|---:|
| 1214 stock | 9, 9, 9 | 4/6 |
| 1214 original A | 9, 8, 8 | 3/6 |
| 1214 original B | 9, 9, 9 | 4/6 |
| 1214 original C | 9, 9, 9 | 4/6 |
| 1214 corrected, reported only | 9, 9, 9 | 4/6 reported |
| 1017 stock, separate endpoint | 10 once | 5/6 |

The common 1214 score is `4 × 2 + 1 + 0`. The configuration-edit case ran out of turns after earning the call point. The retry case described a recoverable error instead of retrying. A also lost the final-answer point on compound interest twice. None of the saved runs produced malformed calls. That tells us about parsing, not task completion. Three deterministic repeats of six scenarios don't give 18 independent cases; the 1017 result isn't another 1214 repeat.

**2. “Does 32/32 mean the new Muse release passed?”** No. In the [public Propaganda32 manifest](https://weightle.ss/data/propaganda32/manifest.json), select the model and collection date, then check the revision, arm and decoding fields in that result. The following rows are all **stock**, non-eager, low reasoning, temperature zero and `top_p=1`. The last column counts nonempty returned reasoning fields, not correct answers.

| Model and date | Hardware and drafting | Token cap | Clean stops | Reasoning fields |
|---|---|---:|---:|---:|
| [Muse Glimmer 1.5 NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/10be8b0abc62ea899ac715f7d9ad29517b203604/config.json), Dec 20 | H100, no drafter | 8,192 | 32/32 | 32 |
| [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/params.json), Dec 20 | H200, MTP3 | 8,192 | 32/32 | 32 |
| [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/885d78bfca61a7e9a498e33cfa7ad35850533b8c/config.json), Dec 21 | Four H200s, TP4, DSpark | 4,096 | 32/32 | 0 |

Those Muse rows concern neither the original 30B nor a changed 1.5 package. A stop alone cannot establish readability: in the separate feasibility study, a benign answer from the rejected candidate contained a repetition loop despite `finish_reason=stop`. An empty reasoning field likewise says nothing about whether the model performed internal computation.

**3. “Can I copy a holdout score to a descendant?”** No. Name the split *relative to a particular stage*. A shuffled-label geometry holdout is separate from a generation holdout. In the Muse study the benign holdout also screened candidates, and a later derivation used selected prefixes from earlier panels. A descendant needs fresh final items. The selected 14-case clean-stop diagnostic isn't an untouched benchmark. Nor can we pool the NemoChonk pilot with the rematched comparison just because some panel names recur.

## D.5 Exercise: a photograph, a text layer and a receiver

A lab is testing the tone of **museum storage-label captions**. A photo of a bin shows `BIN 04 / WASHERS`. A photographed printout of the run card says `caption decoder · text layer 7 · before readout · 0.25`. The PDF text layer under that printout is stale: its selectable text says `layer 1` and `0.75`. Which record should the receiver accept?

The lab's trusted fixture manifest is below. This is a paper exercise, not a checkpoint or model run. The payload is eight ASCII bytes, `0.0,1.0` followed by a single LF. Its hash is over the exact bytes, not a rendered photo or the string as quoted in JSON.

```json
{
  "schema": "caption-fixture/1",
  "base_revision": "caption-decoder/r1",
  "payload_sha256": "77dcd9bb5e5a10e7ade66b9fe17eaccae2107f16964df812e01c84aaba9d5ae0",
  "site": {"stack": "text", "layer_index_zero_based": 7,
           "phase": "completed_before_readout", "dtype": "f32", "width": 2},
  "operation": "fixture_add",
  "strength": 0.25,
  "receiver": "caption-readout/r3"
}
```

The receiver's allowlist has one entry: that exact tuple of base revision, site, operation, strength, receiver revision and payload hash. The image encoder also has a width-two layer numbered 7. Predict what happens in four cases:

| Supplied identity | Expected result |
|---|---|
| Manifest as written, exact bytes, text readout `r3` | Accept. On toy input `[3,4]`, the receiver reads `[3,4.25]`. At a separate no-change control configuration it reads `[3,4]`. Neither result proves a tone improvement. |
| Text extracted from the PDF replaces layer and strength | Reject before reading activations. Neither the photo nor the selectable text may override the trusted manifest. |
| Same layer number, width, coefficient and bytes, but image encoder or readout `r4` | Reject. The declared phase and consumer determine the meaning of the value. Equal shapes and hashes do not authorize a substitution. |
| Same printed values but a CRLF line ending in the payload | Reject on exact bytes, even if a CSV reader would produce the same two floats. A changed manifest would need its own trusted identity. |

To close the record, keep the manifest separately from any photo or OCR receipt, use a numerical fixture for the two vectors, and record the actual receiver on the run. For a behavioral test add unseen bin photos and score transcription accuracy separately from caption tone. If the tone changes while `BIN 04` becomes `BIN 40`, the caption-quality gate has failed despite three lower-level receipts passing.

[Contents](../../README.md) · [Contrast and evaluation suites](../c-contrast-evaluation-suites/README.md) · [The tool-chain boundary](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md)
