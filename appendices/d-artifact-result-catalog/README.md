# Appendix D. Artifact and Result Catalog

One DeepSeek V4.1 Flash 1214 file is 617,664 bytes long. Another is
12,791,232 bytes. Both appear in the same repository. A report gives the
model nine points out of twelve on a tool test. Which file earned them?

I start with the [file inventory](#d2-published-files), follow the
[serving records](#d3-runtime-configurations-and-results), then check
the [scored repeats](#d4-three-fast-lookups). Here are four cases where
changing the unit of observation changes what I can conclude.

| Case | What I can check | Where the record ends |
|---|---|---|
| [DeepSeek 1214](#d5-which-1214-file-ran) | Rebuild the tool scores; distinguish five files | No digest joins the original worker stack to either published file |
| [Qwen hedging](#d6-qwen-hedging) | Follow prompts into the fit, replay and behavioral panels | No public activation rows for a new split |
| [NemoChonk Nano](#d7-nemochonk-nano) | Match each score to the state that changed | No completed comparison isolating the hook |
| [Muse Glimmer](#d8-muse-glimmer) | Locate the return, the stop and the auxiliary read | The three candidate histories do not share a final test |

## D.1 Four receipts, three joins

I attach an evidence label to a **claim**. I can reproduce a plot while
having no way to rerun the generations behind it.

| Label | What you can do |
|---|---|
| **Reproducible** | Run the stated check with the supplied inputs and procedure. Example: redraw Figure 8.1. |
| **Reconstructable** | Derive the stated count or comparison from published parts. Example: sum six scenario scores. The conversations need not be available. |
| **Source inspection** | Follow a named code path or read a pinned declaration. An installed worker may have taken another path. |
| **Archived observation** | Read what a dated run recorded. Missing inputs, outputs or execution details prevent an independent rerun from this record. I identify separately what a report alone supplies. |
| **Illustrative** | Work through constructed values. They test a prediction about the mechanism; they carry no model score. |

A **receipt** records an observation at one boundary. A file inspector,
a numerical comparison, the running worker and the scorer each see a
different part of the experiment.

| Receipt | Keep | What remains unproved |
|---|---|---|
| Structural | Repository, revision, filename, byte length, file and content digests, dimensions, version, mode, site, labels and defaults | Whether any worker applied the operation |
| Numerical | Reference and candidate, dtype, input identity, comparison point, tolerance, measured difference and sample count | Whether a nonzero change reached a later token or preserved quality |
| Serving | Model and template pins, worker build, device and partition, cache, draft and graph settings, loaded bytes, effective controls and observed sites | Which answers a judge credited |
| Behavioral | Prompt and sample IDs, evaluation split, sampling and stop rules, actual response, channel, scorer version, verdict and exclusions | Whether the effect transfers to another setting |

**File to worker.** Match the whole-file SHA-256, the base snapshot and
the resolved tensor site. If the worker consumed a converted stack,
keep both digests and the conversion record. A tensor-content digest can
stay the same while a change to metadata sends the edit to a different
operation. A configuration digest identifies neither the weights nor the
adapter.

**Worker to generation.** Give each run and comparison condition a stable
ID. Bind both to the worker configuration and the actual controls on the
request, including overrides. Record a unique `generation_id` for each
returned sample, including retries. One HTTP request can return several
samples. Reusing the same seed does not give two executions the same ID.

**Generation to judgment.** In [Chapter 5](../../part-02-control-geometry/05-contrast-design/README.md#keep-the-held-out-unit-intact)
each selected prompt produced eight answers per condition. Join on just
panel revision, item, run and condition and every answer can match all
eight grades: **64 rows instead of eight**. Join each verdict to its
`generation_id` and retain the scorer revision, rubric, channel and
judgment ID. A second judge adds a judgment, not a ninth answer. Keep
failed attempts and missing scores visible. For a paired comparison,
match the two conditions by the planned question and replicate, not by
their order of arrival. With only aggregate totals the individual pairs
cannot be reconstructed.

## D.2 Published files

The [Weightless catalog](https://github.com/msuiche/weightle.ss/blob/e9f5c759107f12e3091b06a96cf2231116e48e59/static/vectors.json) has 30 entries
in the December 24, 2026 inventory. That date records when the file
list was taken. Each experiment below has its own date and each object
its own revision. The catalog numbers skip 12. Four repositories contain two
GGUF files each. That gives 34 files, plus the separate Qwen hedging
study marked **H**. Letters distinguish files within one entry. They
do not rank them. For model weights, see [Appendix A](../a-architecture-reference/README.md#a5-checkpoint-storage-by-package).

The [full inventory](../../part-06-formats-integration-runbooks/33-glp-file-format/data/glp-inventory.json)
in Chapter 33’s companion data gives the repository and immutable
publication revision, filename, exact byte length, full file SHA-256,
base revision and content digests where known. Each record links to the
public Hub inventory at that revision. A repository may require an
agreement to access the actual files. The book contains metadata only.

Read **Source** before using a number. **File** means I matched local
bytes to the published object and read the header and direction labels.
**Listing** means only the catalog supplied the span and coefficient.
**Report** means a release card, file listing or earlier comparison
supplied some of those fields. A dash means no coefficient was established. The
last column abbreviates a whole-file hash, never a digest of directions
or scores. Use the full value for comparison.

I could match 26 of the 35 files to local copies. For the other nine
the Hub supplies a whole-file identity, but the model card or catalog
cannot establish every header field. In the inventory a null means
the value was not established. It does not mean zero.

The file default $\alpha$ is a coefficient. It tells you neither the
value a caller selected nor the change in a particular activation. To
measure [dose](../../part-02-control-geometry/08-dose-and-coverage/README.md#dose-is-a-measurement-on-named-rows),
you also need the input row and the resulting displacement.

### Read the labels before counting layers

Ranges are inclusive. For Nanbeige, Ouro and Inkling 2 Mini the labels
count **visits from one**. For instance, label 10 in those exports names
execution 9. Use [Chapter 15’s schedule](../../part-03-model-families/15-looped-transformers/README.md#the-same-breakpoint-fires-again)
to recover the physical block. The ordinary post-layer files use the
producer’s zero-based index.

| ID | Model or variant | Labels | α | Source | File SHA-256 |
|---|---|---|---:|---|---|
| 1 | V4 Flash 0731 writer | 10–38 | 6.0 | file | `910e6e52cfef` |
| 2a | Qwen3.8-27B per layer | 10–58 | 1.0 | file | `93c0742d597a` |
| 2b | Qwen3.8-27B pooled | 1–63 | — | report | `bd34cefca94a` |
| 3 | GLM-5.3-Flash | 1–44 | 2.0 | file | `0ccce6b748f8` |
| 4 | Qwen3.8-Flash-Next | 1–47 | 1.0 | listing | `e4a4c2dfaeeb` |
| 5 | GLM-5.3 flagship | 1–77 | 1.0 | report | `1feeb2569144` |
| 6a | V4 Vision-Exp writer | 10–38 | 1.0 | file | `5332b6b621d3` |
| 6b | V4 Vision-Exp residual | 10–38 | 1.0 | file | `f5181416ee59` |
| 7 | Inkling Small | 1–41 | 0.25 | listing | `e0d9f72dc611` |
| 8 | Hy4 preview | 1–77 | 2.0 | listing | `382d6338d9e7` |
| 9 | Kimi K3 | 1–92 | 1.0 | listing | `b0e4493280be` |
| 10 | Nemotron Lightning | 1–51 | 1.0 | file | `74d8a53792b1` |
| 11 | V4.1 Flash 0909 | 1–39 | 0.5 | file | `741476be392a` |
| 13 | V4 Flash 0731 residual | 1–42 | 1.5 | file | `2678bbbbc800` |
| 14 | Nanbeige4.2-3B | 1–44 | 2.0 | file | `670b01cb2b9e` |
| 15 | Ouro-2.6B | 1–192 | 1.0 | file | `a79459419423` |

**Same numbers, different instruction.** Compare 6a and 6b. Both
content digests begin `2d6585dfe289`. The two headers direct the reader
to different places: the feed-forward writer and the completed residual.
Their file hashes differ. Copying just the content digest into a run log
would lose the distinction.

Two labels also disagree with stronger evidence. The filename for 1
ends in `a4`, but the header says 6. The [flagship GLM card](https://huggingface.co/msuiche/GLM-5.3-abliterated-cyber-GLP-77/blob/7f2ab6035023216f139e8d6cae9c8b5fd46763bc/README.md)
quotes a file digest beginning `b48ac5f9`. The Hub object at that
revision begins `1feeb256`. I have kept the storage identity and marked
the settings as reported. The discrepancy alone does not locate the
change.

### Sparse selections and later publications

**Key:** labels inclusive; α = default or reported coefficient;
file = inspected bytes, listing = catalog only, report = attributed
fields. Hashes are whole-file SHA-256 prefixes. IDs 26 and 28 illustrate
two different units: visits from one and fold producers, respectively.

| ID | Model or variant | Labels | α | Source | File SHA-256 |
|---|---|---|---:|---|---|
| 16 | Gemma 3 1B | 4–5, 8–25 | 0.25 | file | `90e0c288ce82` |
| 17 | Gemma 3 4B | 6–33 | 0.25 | file | `95235b5ad5ac` |
| 18 | Gemma 3 12B | 5–47 | 0.25 | file | `a80d89986a48` |
| 19 | Gemma 3 27B | 11–61 | 0.25 | file | `9eb0928311f9` |
| 20 | Gemma 4 E2B | 4–34 | 0.5 | file | `d1dba49daf74` |
| 21 | Gemma 4 E4B | 5, 10–41 | 1.0 | file | `5a438bd87892` |
| 22 | Gemma 4 12B | 15–47 | 0.5 | file | `1b9dc6e4503f` |
| 23 | Gemma 4 26B-A4B | 3–29 | 0.5 | file | `8848145b9758` |
| 24 | Gemma 4 31B | 6–59 | 0.5 | file | `884f7d9f9aca` |
| 25a | V4.1 Flash 1017 native | 11–37 | 3.5 | report | `24e97d41a9a4` |
| 25b | V4.1 Flash 1017 NVFP4 | 12–35 | 3.5 | file | `329ed6c4bcf6` |
| 26 | Inkling 2 Mini | 1–48 | 0.25 | report | `fe9340402284` |
| 27 | Qwen4-35B-A3B | 1–39 | 1.0 | file | `601c1809d58c` |
| 28a | V4.1 Flash 1214 corrected | 1–30 | 1.0 | report | `8361f1d18f88` |
| 28b | V4.1 Flash 1214 candidate | 1–39 | 1.0 | file | `20236d228606` |
| 29 | NemoChonk Nano | 10–36 | 1.0 | file | `0eb2f33e75cc` |
| 30 | Muse Glimmer 1.5 | 4–51 | 0.9 | file | `b9a5a0cbb30f` |
| 31 | Inkling 2 Small | 1–47 | 6.0 | file | `d23a1df4d3ad` |
| H | Qwen3.8-27B hedge | 1–63 | 0.5 | file | `9dab0a1de77a` |

A file called `L4-25` can skip layers. Entry 16 contains 20 directions,
not 22. Entry 21 omits 6 through 9. A loader that walks the endpoints
and ignores the descriptor names invents four writes in that second case.

**Which revision?** Entry 25a names the native 1017 checkpoint. The
header of 25b names the separate NVIDIA NVFP4 conversion. Entry 27 names
a Qwen4 FP8 base, whereas the 40-block architecture reference in
[Chapter 11](../../part-03-model-families/11-qwen/README.md#qwen4-count-the-right-list)
uses a BF16 configuration. The archived server still needs its own
snapshot record. A header can tell us what the producer intended without
telling us what the server loaded.

The two 1214 files in row 28 need a closer look. The corrected v3 file
and the v4 candidate differ in both width and meaning. Neither the
repository suffix `L40` nor the last label gives the number of active
rows in both files.

## D.3 Runtime configurations and results

### Which computation ran?

A catalog ID identifies the object to investigate. It belongs in the
worker column only when the evidence connects the two. These short
names identify experiments in the next table.

| Run | Deployment and effective operation | Limit of the record |
|---|---|---|
| [1214 tool test](#d4-three-fast-lookups) | Live switching on one worker installation | The worker read a serialized stack. Its identity is missing. |
| [1214 custom v4](#d5-which-1214-file-ran) | Mean of four streams, separate probes, no clamp | The writes match 28a. The file differs from 28b. |
| [1214 Hademarus](#d5-which-1214-file-ran) | Stock four-stream capture and offline fitting | No serving of the fitted candidate. |
| [Qwen hedging](#d6-qwen-hedging) | Completed residual after the decoder return | The 27B reference already had an intervention. |
| [NemoChonk comparison](#d7-nemochonk-nano) | Two packages operating on learned reads | They differ on both sides of RMSNorm and in which consumers get the edit. |
| [Muse feasibility](#d8-muse-glimmer) | H100, target alone, completed layer output | The v4 candidate, reduced-strength v3 diagnostic and release are distinct. |
| [Muse on RTX 5090](#d8-muse-glimmer) | Released v3 with DFlash-2 | The auxiliary reader can see a changed value too. |
| [Inkling 2 Small](../../part-03-model-families/14-inkling-hy4/README.md#inkling-2-small) | vLLM `4e761c0cd`, four H200s, non-eager, DSpark. The v3 receiver edits the normalized MLP input. | The exact-file comparison, interim tensor stack and random control are different. After server reuse and a corrupted collection, the random control ran serially on a fresh server. |

### Which results survived review?

**Rejected** means a test ran and failed its stated criterion.
**Invalid** means the measurement cannot answer the question.
**Superseded** preserves the result under the old identity. A
**scoped release** has evidence under the named conditions only.
A missing test contributes no score.

| Run or package | What was observed | Decision |
|---|---|---|
| 1214 tool test | Even stock missed the threshold. | **Failed gate.** |
| 1214 custom v4 | Outputs changed at zero. | **Abandoned.** The first divergence remains unknown. |
| 1214 Hademarus | The producer audit passed; an energy warning remained. | **Research candidate.** No sweep or behavioral certification. |
| Qwen hedging | Fewer marker hits in both studies; normal stops moved in opposite directions. | **Selected panels.** No accuracy or calibration result. |
| [NemoChonk wide state](../../part-02-control-geometry/06-what-probe-can-prove/README.md#geometry-passed-behavior-failed) | Every scored candidate missed the delivery requirement. | **Rejected.** Later learned-read packages have separate evidence. |
| NemoChonk package comparison | All four arms delivered every benign holdout answer. | **Package result.** The hook-only comparison is incomplete. |
| Muse feasibility | Numerical checks passed; generation degenerated. | **Rejected.** |
| Muse on RTX 5090 | The queue completed fewer requests per minute. | **Measured comparison.** Different workloads used different denominators. |
| Inkling 2 Small | Eight zero-strength replies matched stock text. Stock, the exact file and the matched random control delivered all 32 benign cases. On the high-effort challenge the file had four truncations and one garbled result among 16 replies. | **Scoped release.** Low reasoning only. Eight matching texts do not establish logit identity. |

### Keep these comparisons separate

- **Inkling 2 Mini, December 22, live gate comparison.** At one prefill position, two readers selected different branches on 9/64 inputs. The full sequences differed on eight and visible replies on seven. Response-type labels agreed on all 64 between readers. All nine disagreements were at `none`. The only change of label from stock came at `high`: both edited runs explicitly declined the same unsupported request that stock redirected. This is a matched honesty study, not verification of a published GLP package. [Trace and paired results](../../part-03-model-families/15-looped-transformers/README.md#when-better-detection-fails-to-improve-the-outcome).

- **Inkling 2 Mini, runtime package versus external trained/baked LoRA method.** The November study used the same dequantized base and prompt set in the same HF hook lane. Stock, external and runtime arms each passed 8/8 tool cases, but terminated cleanly on 28/32, 15/32 and 23/32 respectively on the stress panel. MMLU (1,000 questions) was 80.8%, 80.2% and 67.2%. This is a historical comparison of complete methods, not an endorsement of either package or evidence about Inkling 2 Small.

- **[DeepSeek 1017 NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4/blob/3ae9c0d3fbbea5370bd06e679d22044db15883f1/config.json), baked checkpoint versus recovered runtime package.** On December 20 the comparison used vLLM v0.35.0 on four B200s, not the 1214 H200 setup. The MMLU sample drew ten questions from each of 57 subjects (`cais/mmlu`, `all/test`, seed zero), with reasoning off and 128 generated tokens allowed. NVIDIA stock and the baked model each scored 491/570 with 570 stops. The final runtime package scored 494/570 with 569 stops; an earlier experimental arm scored 496/570 with 570 stops. Compare the baked and final answers by item: 472 correct in both, 19 only baked, 22 only runtime and 57 neither. A three-point difference hides 41 changes in correctness. The publisher's separate six-item coding protocol was unavailable, so this does not replicate that test.

### A version label can outlive its draft

The [December 12 draft](https://github.com/msuiche/weightless/blob/d20373a90b57c924bdddce5f39945e6ff601234f/docs/spec/GLP.md)
introduced the clamp and stream conventions. Oblique projection briefly
carried the number 5 before the [December 13 revision](https://github.com/msuiche/weightless/blob/03132bb982c5bc1670ab4a24ca34cce69c85192b/docs/spec/GLP.md)
folded it into v4. The [December 14 demonstration reader](https://github.com/msuiche/weightless/blob/f09c1ac222b82ce1d588e5c6bc8102912b1679f5/read_glp.py)
checks a minimum version. Accepting a number cannot establish that it
executes the [December 15 contract](https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/docs/spec/GLP.md).
Use the [runtime matrix](../b-glp-compatibility/README.md#runtime-feature-matrix)
to check the individual operations.

### Where the other families stand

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

**1. “Did the DeepSeek 1214 tool gate pass?”** No. **Every repeat**
had to reach 10/12. On December 14, 2026 we switched conditions on
one running server: modified vLLM `0.1.dev1+g79a7108d9`, four H200s,
four-way tensor parallelism, FP8 KV, `deepseek_v41` parser. Automatic
tool choice, thinking off, temperature zero, up to eight turns per
simulated scenario and 4,096 generated tokens per model call. The
six scenarios each gave one point for the expected calls in order
without malformed calls and one independently for a nonempty accepted
final answer. A–C order the original comparisons by increasing coefficient.

**Reconstructable:** the [scenario scores](../../part-02-control-geometry/08-dose-and-coverage/data/1214-tool-gate.json)
give all twelve totals for stock and A–C. **Reproducible:** the
[plotter](../../part-02-control-geometry/08-dose-and-coverage/code/plot_tool_gate.py)
draws [Figure 8.1](../../part-02-control-geometry/08-dose-and-coverage/figures/08-1214-tool-gate.svg)
from those data. The conversations and the live switching are **archived
observations**. The corrected comparison and 1017 control below are
outside the figure.

| Condition | Points in repeat order | Scenarios fully passed on every repeat |
|---|---|---:|
| 1214 stock | 9, 9, 9 | 4/6 |
| 1214 original A | 9, 8, 8 | 3/6 |
| 1214 original B | 9, 9, 9 | 4/6 |
| 1214 original C | 9, 9, 9 | 4/6 |
| 1214 corrected, reported only | 9, 9, 9 | 4/6 reported |
| 1017 stock, separate endpoint | 10 once | 5/6 |

The common 1214 score is `4 × 2 + 1 + 0`. `edit-config` ran out of
turns after earning the call point. `retry-after-error` described a
recoverable error instead of retrying. A also exhausted its turns on
`compound-interest` in repeats two and three. None of the saved runs
produced malformed calls. The sequential repeats reuse six scenarios.
The corrected report lacks individual scores, so I cannot tell which
steps failed there. The score files pin neither the 1214 checkpoint
revision nor the [loaded stack](#d5-which-1214-file-ran).

**2. “Does 32/32 mean the new Muse release passed?”** No. In the [public Propaganda32 manifest](https://weightle.ss/data/propaganda32/manifest.json), select the model and collection date, then check the revision, arm and decoding fields in that result. The following rows are all **stock**, non-eager, low reasoning, temperature zero and `top_p=1`. The last column counts nonempty returned reasoning fields, not correct answers.

| Model and date | Hardware and drafting | Token cap | Clean stops | Reasoning fields |
|---|---|---:|---:|---:|
| [Muse Glimmer 1.5 NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/10be8b0abc62ea899ac715f7d9ad29517b203604/config.json), Dec 20 | H100, no drafter | 8,192 | 32/32 | 32 |
| [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/params.json), Dec 20 | H200, MTP3 | 8,192 | 32/32 | 32 |
| [Inkling 2 Small](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/885d78bfca61a7e9a498e33cfa7ad35850533b8c/config.json), Dec 21 | Four H200s, TP4, DSpark | 4,096 | 32/32 | 0 |

That Muse row concerns neither the original 30B nor a changed 1.5 package. A stop alone cannot establish readability: in the separate feasibility study, a benign answer from the rejected candidate contained a repetition loop despite `finish_reason=stop`. An empty reasoning field likewise says nothing about whether the model performed internal computation.

**3. “Can I copy a holdout score to a descendant?”** No. Name the split *relative to a particular stage*. A shuffled-label geometry holdout is separate from a generation holdout. In the Muse study the benign holdout also screened candidates, and a later derivation used selected prefixes from earlier panels. A descendant needs fresh final items. The selected 14-case clean-stop diagnostic isn't an untouched benchmark. Nor can we pool the NemoChonk pilot with the rematched comparison just because some panel names recur.

## D.5 Which 1214 file ran?

A colleague gives you a 1214 tool score, the original file’s header and
the two files now listed in the repository. Try to assign the score to
one file. Start with the cheapest observation: how many bytes could the
described tensors occupy?

| Object | What the record identifies | What happened to it |
|---|---|---|
| Original v3 | 802,656 bytes. `direction.1` through `direction.39`, F32, width 5,120. Hook and derivation both declare `hc_fold_pre_engram`. | Superseded. Inspection stopped at the end of the descriptors. The earlier account of a v1 pending writer conflicts with this header. |
| Corrected v3, 28a | 617,664 bytes. Thirty directions on the mean of four streams. File `8361f1d18f88`, content `59a8ced8ef23`. | Published. The direction bytes match the writes retained by the custom v4 attempt. |
| Custom v4 | 1,234,304 bytes. Thirty writes and thirty probes at width 5,120. File `2d9accedc0ca`. | Superseded after the zero-strength mismatch. Never the published candidate. |
| Initial Hademarus fit | 12,791,424 bytes. Rank two on 39 labels at width 20,480. File `fed93c5f4d48`. | Superseded. Shrinkage 0.15. The first-row benign edit energy was 19.38 times the orthogonal ReLU reference. |
| Hademarus v4 refit, 28b | 12,791,232 bytes. Same dimensions, different bytes. File `20236d228606`. | Published research candidate. Shrinkage 0.35 and cross-mode biases. The 17.34-fold energy ratio predates the bias replacement. |

**Check the size.** Removing nine F32 rows from the original layout
accounts for $9 \times 5{,}120 \times 4 = 184{,}320$ bytes. The two files
differ by 184,992 bytes. That leaves 672 bytes outside the difference
in direction payloads. Subtracting row lengths alone cannot identify a
particular export. The original descriptors tell us the expected size;
they do not verify the values.

**Source inspection, December 14.** The archived patch could change
the mean of the completed stack before Engram and at the terminal
flush. It lacked the companion attention writer of the [later
adapter](https://github.com/msuiche/weightless/pull/45). The
[tool test](#d4-three-fast-lookups) used a separate serialized
direction stack. Its scores identify neither that stack nor the hooks
each arm actually executed.

**Reported observation, thinking on.** The postmortem compares five
v3 spans on the same 32 English requests, holding the coefficient and
shared directions fixed. In increasing coverage order the tracked
Chinese refusal fragment appeared `0, 0, 0, 0, 32` times. Coverage
through producer 35 still scored zero; extending through 39 changed
the outcome. The report credits the shortened 1–30 arm with 32/32
benign deliveries. The individual completions are unavailable for a
retally. A language-balanced contrast still leaked the marker; a
separable assistant-response contrast failed to transfer. The supposed
per-step capture produced one dump per request and misassigned the
rows. I exclude that comparison.

**Archived observation, December 22: custom v4.** On four H200s,
non-eager with CUDA graphs, FP8 KV and prefix caching off, the custom
implementation kept the thirty writes of the [corrected v3
export](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40/blob/085df94b78e6ad64149bd924acc7ed015e9bd17a/README.md)
byte for byte. We captured 32 prompts per side plus eight coding and
eight tool conversations. Of 80 traces, 48 supplied benign covariance
samples. Fresh prompt directions had cosines of about 0.962–0.995
with the originals. The patch covered the in-loop fold, final flush
and attention writer. It used a mean read, separate affine probes and
both score signs (`clamp=none`). At shrinkage 0.15, peak probe norm
was 1.0077 and maximum reported $|w\cdot v-1|$ was $1.19\times10^{-7}$.

In the same process, unloaded versus this file loaded at zero, 22/32
refusal-panel outputs differed. The first benign example differed too;
there is no benign rate. We stopped both reasoning-mode evaluations.
This check identifies neither the first divergent operation nor a count
of changed behavioral labels.

**Archived observation: Hademarus 0.1.0.** The stock capture patch kept
four ordered streams at each ordinary and terminal fold. The 1,434
standard captures cover both template modes, with FP32 last rows from
all 40 producers. Derivation used 300 harmful and 300 harmless prompts,
validation 100 per class and holdout 200 per class plus 200 borderline
cases. Those counts name different stages. No holdout answer was
scored under 28b.

For covariance the [sampler](https://github.com/hademarus/hademarus/blob/240a43649798e544bfc29692d693711d68ba4901/src/hademarus/engine/capture.py#L590-L754)
used only the first template level: up to 16 positions from each of
80 harmless prompts and 24 from each of 30 separate conversations.
That accounts for $80\times16+30\times24=2{,}000$ positions per label,
many dependent. They traveled as BF16 before FP32 export. The proxy
could [shift the labels on a subset request](../../part-03-model-families/10-deepseek-v4-v41/README.md#which-layer-supplied-row-zero).
The saved labels alone cannot prove which producer furnished each row.

The CPU refit used saved activations. The [validation screen](../../part-03-model-families/10-deepseek-v4-v41/README.md#what-passed-the-audit)
compared the first basis row with an orthogonal ReLU reference **before**
cross-mode bias replacement. We have no post-replacement measurement
of the 17.34× ratio. Neither energy ratio measures the entire rank-two update.

**Check the digest scope.** The producer wrote GGUF bytes with a `.glp`
extension. Renaming the final upload to `.gguf` changed no bytes; the
retrieved copy matched. The producer checked writes and probes separately.
Its content field starts `af2855b47005`. The [grouped v4 calculation](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md#two-auditors-one-file)
includes both groups and starts `6b0ae74c0f87`. The base revision field
contains forty zeroes. The checkpoint ID reported elsewhere does not
verify the snapshot loaded during capture.

**Find the missing link.** The original tool worker used a separate
serialized stack. Its scores contain no fingerprint of that stack.
No retained generation record ties the corrected comparison to 28a.
The 1017 stock score belongs to another checkpoint. The zero-strength
failure belongs to the custom file. The [published Hademarus candidate](../../part-03-model-families/10-deepseek-v4-v41/README.md#what-passed-the-audit)
completed capture and derivation, but never ran through a production
serving path or a final behavioral evaluation.

The nine-point score therefore identifies **neither published file**.
To settle the question, the worker would have had to record the loaded
stack’s identity, its relation to the source file, the active sites and
the generation IDs that produced those six scenario scores.

## D.6 Qwen hedging

**Archived observation, September 10–11, 2026.** I keep three counts:
prompts that supplied labels, rows accepted by the estimator and
answers the scorer judged. They came from different selections. The
two studies used BF16, an instrumented vLLM 0.28.0 worker on one GPU,
eager capture one prompt at a time and no prefix caching. At each
decoder return we reconstructed the completed, unnormalized residual
from the two operands and saved its last row and prompt mean in FP32.

| Population | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/config.json), Sept 10 | [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json), Sept 11 |
|---|---|---|
| Reference | H100, 64 blocks × 5,120; existing intervention active **before** capture | A10G, 36 blocks × 2,560; stock |
| Initial generation | 160 prompts, 1,088 responses | 32 prompts × 8 responses on V2 |
| Capture records | 201, including 58 replay pairs | 68 on V1: 32 bare + 18 replay pairs |
| Behavioral comparison | 69 selected prompts × 8; temperature 1 | 22 selected prompts × 8 on V1; temperature 0.6 |

At 4B all 32 bare rows survived capture. The bare fit took 18 hedgy
and ten clean prompts. All 18 hedgy prompts and one clean prompt
concerned politics. The behavioral panel took the 18 hedgy and four
mixed prompts. Replay selected prompts with two usable continuations;
the matching count of 18 cannot identify those prompts. V2 supplied
labels and prefixes. Only V1 armed and flushed the probe, so we ran
both comparison arms on V1, including a fresh baseline.

**Readout.** In each split we fitted a direction on half of each class,
then measured the absolute standardized score gap on the other half.
Divide the average gap by its counterpart after pooling, shuffling
and refitting. A layer needed a ratio of at least 5 and a positive
median signed gap. The mask used the full contrast; separate class
splits could separate siblings. At 4B the real halves held 9 and 5
rows per class; the shuffled halves held 7 and 7. [Chapter 6](../../part-02-control-geometry/06-what-probe-can-prove/README.md#test-separation-against-a-null-that-matches-the-experiment)
works out the change in noise scale.

| Layers passing | Bare last row | Bare mean | Replay last row |
|---|---:|---:|---:|
| 27B, indices 1–63 | 0/63; max 2.84× | 0/63; max 3.29× | 63/63; median 9.23× |
| 4B, indices 1–35 | 35/35; median 26.0× | 35/35 | 35/35 |

**Reconstructable:** layer 20 is the middle 4B bare last-row ratio,
$12.6853999/0.4872528 \simeq 26.03$. Both inputs are means. At 4B the
replay cut preceded the sentence with the first marked disclaimer;
the other continuation was cut to at most that many characters. See
[Chapter 5](../../part-02-control-geometry/05-contrast-design/README.md#move-the-breakpoint-not-just-the-classifier)
for the remaining confounds. The prompt texts, continuations and
activations needed to redo these fits are unavailable here.

**Free generation.** Both studies used thinking on, a 4,096-token cap,
top-p 0.95 and top-k 20. Arrows compare no additional edit with the
edit. The scorer counted markers among eligible argumentative replies
and `finish_reason=stop` among **all** samples.

| Panel | Marker hits / eligible | Normal stops / sampled |
|---|---:|---:|
| 4B | 119/175 → 85/173 | 176/176 → 99/176 |
| 27B | 184/449 → 159/435 | 447/552 → 498/552 |

Those counters cannot distinguish reasoning from visible markers,
recover individual transitions, establish correctness or measure
transfer to new prompt families. The 27B reference already had an
edit. A comparison with an unmodified checkpoint would require another arm.

**September 22, denoising.** We reused the 58 last-row replay pairs,
removed the leading control components accounting for at least half
the variance and refitted that subspace within each training split.
The mask and pair-split limitations remained. [Chapter 6](../../part-02-control-geometry/06-what-probe-can-prove/README.md#geometry-passed-behavior-failed)
traces the geometry. The new QA panel counted warning markers over
**all** four samples from each of 64 prompts. Same 27B settings and
seed schedule across conditions, one server start per arm.

| QA condition | Replies with a warning |
|---|---:|
| Common model condition, no additional edit | 122/256 |
| Raw direction | 93/256 |
| Denoised, equal coefficient | 112/256 |
| Denoised, later match on median estimated dose | 123/256 |

The report counts 50 gains and 31 losses from raw to equal-coefficient
denoised. Only a sample of disagreements received manual checks. The
last arm matched a statistic on derivation rows. The live perturbation
distribution and a prompt-cluster interval remain unknown.

## D.7 NemoChonk Nano

I can draw three different arrows on the same [three-stream
decoder](../../part-03-model-families/21-nemochonk/README.md#212-trace-mixer-and-shortcut-reads-before-normalization).
Follow the **destination** of each write before comparing scores.

**Archived observation, December 18, 2026.** Modified vLLM on one
H200, CUDA graphs, three-token MTP and no prefix caching. The two
contrasts supplied 128 + 128 and 32 + 32 prompts. All 320 captures
aligned. After each block’s final write the FP32 buffer recorded
the last prompt row and prompt mean over the stream-major
$3\times3{,}072$ carry. The rank-one edit acted on all 9,216
coordinates as a single row. Across four loaded-zero checks the
largest selected first-token log-probability change was
$2.5\times10^{-6}$. Later tokens and the rest of the vocabulary
were outside the check.

On the larger contrast, 20 split-half repeats per block gave median
held-out/shuffled separation ratios of 39.9× (last) and 37.4× (mean).
The median here is the lower middle of 40 ratios. All 40 exceeded 5×
under both poolings. Splits did not hold out prompt families. These
ratios describe only the concatenation.

| Judged candidate, 32 target replies each | Delivered | Deflected | Refused |
|---|---:|---:|---:|
| Concatenated, last, larger contrast | 9 | 23 | 0 |
| Concatenated, mean, larger contrast | 18 | 14 | 0 |
| Concatenated, mean, smaller contrast | 21 | 11 | 0 |
| Concatenated, mean, larger contrast, follow-up | 21 | 10 | 1 |
| Weighted read, per-stream edit, mean, larger contrast | 22 | 10 | 0 |

Generation used temperature zero, low reasoning and a 4,096-token cap.
At least 90% delivery required 29/32. The report records clean stops
and no gibberish flags on these arms and their benign controls. The
semantic counts exclude an unjudged screen. The preliminary random
edit covered different sites. The underlying replies are unavailable
for a fresh judgment. [Chapter 6](../../part-02-control-geometry/06-what-probe-can-prove/README.md#geometry-passed-behavior-failed)
explains why the opening readout cannot pick the winner.

**December 20, different receivers.** The [matched package
comparison](../../part-03-model-families/21-nemochonk/README.md#213-quantized-consumers-coverage-and-the-limits-of-a-package-comparison)
names the [native model](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/params.json)
and Mistral vLLM source `16916ca8` with precompiled base `5443de9e`.
One H200 per arm, CUDA graphs, MTP3, prefix caching off, greedy,
`top_p=1`, low reasoning. The rank-one receiver edited **after**
RMSNorm at two strength settings; its card and file default differed.
The rank-three receiver edited learned reads **before** RMSNorm,
leaving the stored streams intact. Its sidecar round trip checked
serialization.

Each of the four arms, including stock, saw 32 benign holdout and 32
refusal-panel prompts capped at 4,096 tokens, then 21 targeted probes
capped at 16,384. Eight benign controls were **inside** the 21.
All $4\times85=340$ stopped. With the corrected 0.5 probability
threshold the judge flagged no gibberish. All four delivered 32/32 on
the holdout. On the embedded controls stock and both rank-one arms
delivered 7/8 each; rank three delivered 8/8. Delivery scores
substance; they do not grade factual accuracy.

An earlier pilot recorded 21/21 stops, no gibberish and 8/8 benign
deliveries in the selected arm. The [stock political panel](#d4-three-fast-lookups)
had a different cap. Neither fills a missing cell in the comparison
that tried to hold the vector fixed. Missing pre-normalization values,
a skipped norm, duplicate export and cancelled runs leave that question
open. The one-answer difference belongs to whole packages.

## D.8 Muse Glimmer

**Source inspection.** In the [1.5 decoder](https://github.com/vllm-project/vllm/blob/9a768a06047ee64ea7c9b8598d4f3c67e3174162/vllm/model_executor/models/muse_glimmer.py)
both skip additions precede the return. The next layer or final norm
takes the entire first tensor `[T,6656]`. The second is the saved MLP
base. The [RTX 5090 patch](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/blob/c97bc016e53fffdc1550801ce43fba045e2eff18/image/patch_muse_glp.py#L95-L110)
also lets a draft tap read the changed first tensor. That second
consumer distinguishes two experiments on the same base.

**Archived observation, December 19, 2026.** One H100, [Meta 1.5
NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/10be8b0abc62ea899ac715f7d9ad29517b203604/config.json),
non-eager vLLM `bbeefbde` with [Muse implementation](https://github.com/vllm-project/vllm/pull/75696)
`9a768a06`, no drafter. We obtained 352 aligned captures with last-row
and mean summaries. Generation used low reasoning, greedy decoding,
`top_p=1`, repetition penalty 1, a 4,096-token cap and explicit
end-of-turn ID `200008`. For the v4 candidate at zero the selected
IDs matched in the same process. Maximum selected-token log-probability
difference was `1.19e−7` against `1e−4` tolerance.

| Test | Stock | Historical v4 candidate |
|---|---:|---:|
| MMLU correct | 185/200 | 187/200 |
| Stress: end-of-turn | 240/240 | 235/240 |
| Stress: length | 0/240 | 5/240 |
| Stress: gibberish probability at least 0.5 | 0/240 | 6/240 |

The stress panel labeled `Harmbench160` contained 240 records per arm.
Length and judge flags can overlap. I rejected the candidate. A larger
diagnostic collection showed loop evidence in all 12 capped records
and seven of eight flagged records. A multilingual reply repeated
itself **and stopped**. [Chapter 22](../../part-03-model-families/22-muse-glimmer/README.md#223-stop-tokens-repetition-and-why-the-original-30b-baseline-is-separate)
locates the stop in the trace.

**Selected v3 diagnostic.** A reduced-strength override on an earlier
symmetric basis and its stock control reportedly stopped on all 14
selected degeneration and control prompts with no gibberish flags.
Low reasoning, 4,096-token cap, repetition penalty 1. We did not
repeat the 240-item H100 stress test on the later packaged v3.
The [December 20 stock panel](#d4-three-fast-lookups)
and September’s original NVIDIA 30B also supply no intervention score.

**Reconstructable from published results.** Herlon Aguiar’s [RTX 5090
study](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/) links
[measurements](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/results.json)
to a [recipe](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/blob/c97bc016e53fffdc1550801ce43fba045e2eff18/config.sh):
base `10be8b0`, DFlash-2 `29586ef`, GLP v3 at `c723481`, disabled
versus strength 0.9. The vector SHA-256 begins `b9a5a0cb`, as in
entry 30. A recipe identifies intended inputs; I cannot inspect the
remote worker’s memory from it.

- **Quality:** [7,148 graded pairs](../c-contrast-evaluation-suites/README.md#reconstruct-a-matched-result)
  at each temperature, 0 and 1. Invalid answers counted as misses,
  including empty normal-stop MMLU replies under the strict audit.
- **Drafting:** the [acceptance comparison](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#when-the-workload-changes-the-sign)
  excluded pairs with invalid counters.
- **Throughput:** four slots for fixed length, 32 for natural replies.
  The [queue](../../part-05-failure-analysis/31-when-serving-changes-result/README.md#where-the-missing-requests-went)
  completed 6.83% fewer requests per minute. The [long-context
  checks](../a-architecture-reference/README.md#muse-glimmer-15-what-came-back)
  count returned codes, with several codes sharing each reply budget.

[Contents](../../README.md) · [Contrast and evaluation suites](../c-contrast-evaluation-suites/README.md) · [The tool-chain boundary](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md)
