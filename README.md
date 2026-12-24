# Model Internals

**A reverse engineer’s guide to following a model from checkpoint to execution.**

Matt Suiche

[Acknowledgments](ACKNOWLEDGMENTS.md) ·
[Foreword by Dark Jensen](FOREWORD.md) ·
[Preface: Who Is Prompting Whom?](PREFACE.md) ·
[First walkthrough](part-01-foundations/01-checkpoint-anatomy/README.md) ·
[Figure index](FIGURES.md) ·
[Bibliography](BIBLIOGRAPHY.md) ·
[Glossary](GLOSSARY.md) ·
[About the Author](AUTHOR.md)

A decoder returns a tensor called `hidden_states`. Does it contain the whole
state, a write waiting to be added, or just one view of several streams?
Answering that question requires the same skills as debugging a running
operating system: reconstruct the data structures, follow the control flow,
and check what the next instruction actually consumes.

For programmers, security researchers, ML practitioners and curious systems
engineers. Start with arrays, functions and a debugger’s habits. We introduce
the math when it helps predict a value in a trace. Weightless supplies the
instruments for many experiments. A reader who never uses GLP should still
be able to explain a model’s execution, audit a performance claim and
distinguish an endpoint observation from evidence about its implementation.

## Reading paths

**New to model internals?** Start with [Concepts and tools](part-01-foundations/01-checkpoint-anatomy/README.md#concepts-and-tools),
then follow the first token and its cache through Chapters 1–3. Keep
[Appendix E](appendices/e-glossary/README.md) open when a trace names an
object you don't recognize: each entry starts with what you can observe
and points to an explanation or experiment.

- **Follow one token:** 1–3 → 11–12 → 15–17 → 27. Trace attention, routing,
  repeated layers, cache state and speculative decoding.
- **Change one value:** 4–9 → 10 → 18–22 → 25–30. Predict a change,
  instrument it, test a competing explanation, and account for side effects.
- **Inspect a deployed system:** 13–14 → 23–24 → 31–35 → 36–37 → [SuperSONIC](EPILOGUE.md).
  Follow the same model through optimization, data provenance, deployment
  and an action that somebody must authorize.
- **Follow a behavior vector into a runtime:** [Which vector?](part-01-foundations/04-direction-as-object/README.md#what-kind-of-vector-is-this)
  → [Persona and traits](part-02-control-geometry/05-contrast-design/README.md#persona-and-trait-vectors)
  → [Scoring behavior](part-04-behavioral-validation/25-scoring-behavior/README.md)
  → [GLP format](part-06-formats-integration-runbooks/33-glp-file-format/README.md).
  Separate the measured trait, the operation, the on-disk contract and the
  dispatch a backend actually performs.

## Working through an experiment

Start with the observable result. In [Figure 8.1](part-02-control-geometry/08-dose-and-coverage/README.md#a-well-formed-call-can-still-fail-the-task),
for example, two interventions tie the unmodified model. Check the pass
line before calling either one a success. The [scenario scores](part-02-control-geometry/08-dose-and-coverage/data/1214-tool-gate.json)
let you reconstruct each total without the model.

The [figure index](FIGURES.md) pairs each quantitative plot with its data
and plotting script. For a diagram, follow the arrows to the next operation
and predict what it will read. [Appendix A](appendices/a-architecture-reference/README.md#a6-model-hook-points)
compares those operations across model families.

## Part I — Reverse Engineering a Running Model

### [1. Checkpoint Anatomy: Follow One Token](part-01-foundations/01-checkpoint-anatomy/README.md)

- 1.0 Open code, open weights and closed services: what each lets us prove
- 1.1 Config files as architecture maps
- 1.2 Tensor names, shapes, dtypes, and shard layouts
- 1.3 Decoder lists, tuple returns, and bare-tensor returns
- 1.4 MTP heads, drafters, and second layer lists
- 1.5 Vision towers and unified multimodal stacks
- 1.6 Revision identity: same config, different training state
- 1.7 Chat template, tokenizer, special tokens, embedding lookup and positions
- 1.8 One prompt through prefill, logits, sampling and the next decode step
- 1.9 Static weights, transient activations and persistent request state

### [2. The Residual Stream and Its Writers](part-01-foundations/02-residual-stream-and-writers/README.md)

- 2.1 A decoder on paper: matrix products, skip paths, RMSNorm and pre/post-norm
- 2.2 Queries, keys and values: causal masks, RoPE, head sharing, KV reuse and the attention output writer
- 2.3 Inside the MLP: up, gate, nonlinearity and down projection; dense, shared and routed experts
- 2.4 Hyper-connections and widened streams
- 2.5 Deferred residual adds and pending writes
- 2.6 Single-stream, stream-major, and hidden-major conventions
- 2.7 Dispatch as a weighted `switch`: top-k, expert batching, scatter/gather and recombination
- 2.8 What survives a token boundary: KV, convolution history, recurrent state and n-gram lookups
- 2.9 [Muse and NemoChonk side by side](part-01-foundations/02-residual-stream-and-writers/README.md): a completed sum and a learned read

### [3. Measurement Without Distortion](part-01-foundations/03-measurement-without-distortion/README.md)

- 3.0 From static graph to runtime trace: a token ID, layer, visit, tensor stride and device
- 3.1 Activation probes in Transformers and serving engines
- 3.2 CUDA-graph-safe capture
- 3.3 Prefill, decode, and assistant-response capture
  - [Which tokens did the clock count?](part-01-foundations/03-measurement-without-distortion/README.md#which-tokens-did-the-clock-count)
- 3.4 Last-token and mean pooling
- 3.5 Padding, prefix caching, warmup, and probe ordering
- 3.6 Stock controls, α=0, and what a no-op check actually establishes
- 3.7 From PyTorch through Triton to a kernel timeline: fusion, memory traffic and missing intermediates
- 3.8 Trace exercise: [find the deferred DeepSeek write](part-03-model-families/10-deepseek-v4-v41/README.md#the-pending-write)

### [4. The Direction as an Object](part-01-foundations/04-direction-as-object/README.md)

- 4.1 Difference of means
- 4.2 Projection versus addition
- 4.3 Rank-1 and rank-k directions
- 4.4 Per-layer and pooled structures
- 4.5 Unit norms, relative dose, and maximum per-layer dose
- 4.6 `direction.N` indexing and silent off-by-one errors
- 4.7 [NemoChonk’s three streams and rank three](figures/01-nemochonk-wide-residual.svg): separate axes, coincidentally equal counts
- 4.8 [Make the detector and the model disagree](part-01-foundations/04-direction-as-object/README.md#make-the-detector-and-the-model-disagree): what a probe predicts and what a patch changes

## Part II — From Observation to Intervention

### [5. Contrast Design](part-02-control-geometry/05-contrast-design/README.md)

- 5.1 Broad public contrasts before hand-built sets
- 5.2 Form matching and language matching
- 5.3 Broad-to-narrow transfer
- 5.4 Prompt contrasts and assistant-response contrasts
- 5.5 Contamination, in-sample results, and held-out controls
- 5.6 Beyond refusal: [joy, calm and firmness in Wren](https://weightle.ss/blog/putting-the-weight-back-in-weightless/); designing a teaching experiment with a learning outcome

### [6. What a Probe Can Prove](part-02-control-geometry/06-what-probe-can-prove/README.md)

- 6.1 Massive-activation screens
- 6.2 Masking and winsorization
- 6.3 Held-out separation against shuffled-label nulls
- 6.4 Adjacent-layer cosine and null cosine controls
- 6.5 Why gate passage does not prove behavioral transfer
- 6.6 Independent readouts, counterexamples and probes that respond to their own intervention

### [7. Hook Sites: What Does the Next Instruction Read?](part-02-control-geometry/07-hook-sites/README.md)

- 7.1 Attention, FFN, and true-residual measurements
- 7.2 The pending FFN write before the hyper-connection fold
- 7.3 Post-fold pre-Engram steering and companion writers
- 7.4 Fused add-and-norm write-back
- 7.5 Fail-closed readers and hook mismatch
- 7.6 [Four worked hook contracts](part-02-control-geometry/07-hook-sites/README.md#four-worked-hook-contracts): distinguish the value captured, the value changed and the next consumer
- 7.7 [Model-by-model hook index](appendices/a-architecture-reference/README.md#a6-model-hook-points)

### [8. Dose and Coverage](part-02-control-geometry/08-dose-and-coverage/README.md)

- 8.1 Projection, removal, and reflection above α=1
- 8.2 Why α does not transfer across checkpoints
- 8.3 Maximum per-layer dose rather than mean dose
- 8.4 Non-monotonic layer coverage
- 8.5 The 1214 span ladder: what the late-layer comparison can localize
- 8.6 Selecting dose and span jointly
- 8.7 Compare [Qwen’s delayed combine](part-03-model-families/11-qwen/README.md) and the [DeepSeek fold](part-03-model-families/10-deepseek-v4-v41/README.md#the-fold-and-its-companion): what changed besides the scalar?

### [9. Weight Edits, LoRA, and Quantization](part-02-control-geometry/09-weight-edits-lora-quantization/README.md)

- [Weight-space and activation-space programming](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#weight-space-and-activation-space-programming): which value changed, and for how long?
- 9.1 When a weight edit and a runtime projection agree on a linear writer
- 9.2 Where MoE and hyper-connections break the identity
- 9.3 LoRA, additive updates, and projection
- 9.4 Quantization snap-back and directional leakage
- 9.5 Native FP8 and MXFP4 grid-aware edits
- 9.6 Runtime vectors, baked weights, and deployment tradeoffs
- 9.7 [DeAlignAI NVFP4 recovery](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#a-recovered-direction-is-a-compatibility-claim): weight-delta
  SVD and runtime approximation
- 9.8 [DeAlign’s two runtime sites](figures/04-deepseek-hyperconnections.svg): why a recovered direction and a baked checkpoint can give different outputs
- 9.9 [The runtime cost of activation-space programming](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#the-runtime-cost-of-activation-space-programming): one RTX 5090, two clocks

## Part III — Model-Family Internals

**14 families and one comparative chapter.** Use [Appendix A](appendices/a-architecture-reference/README.md)
to match the model on disk to the decoder in memory. [Chapter 15](part-03-model-families/15-looped-transformers/README.md)
compares three models in which one layer executes more than once per token.

### [10. DeepSeek V4 and V4.1](part-03-model-families/10-deepseek-v4-v41/README.md)

- 10.1 V4-Flash-0731: the FFN-writer hook correction
- [Which Flash did you load?](part-03-model-families/10-deepseek-v4-v41/README.md#which-flash-did-you-load) Three V4.1 Flash releases and the Base evaluation
- 10.2 [V4.1 Flash, original (0909)](part-03-model-families/10-deepseek-v4-v41/README.md#the-fold-and-its-companion): hyper-connections, Engram’s n-gram lookup and DSpark
- 10.3 [V4.1 Flash 1017](part-03-model-families/10-deepseek-v4-v41/README.md#same-config-different-behavior): identical config, different refusal behavior
- 10.4 [V4.1 Flash 1214](part-03-model-families/10-deepseek-v4-v41/README.md#what-the-1214-evidence-establishes): reconciling conflicting hook records against the artifact and runtime
  - [The file that failed at zero](part-03-model-families/10-deepseek-v4-v41/README.md#the-file-that-failed-at-zero): from the custom GLP v4 reader to the Hademarus candidate
  - [Which layer supplied row zero?](part-03-model-families/10-deepseek-v4-v41/README.md#which-layer-supplied-row-zero) Four-stream capture and the limits of the offline screen
- 10.5 Vision-Exp and cross-checkpoint direction transfer
- 10.6 vLLM integration and production serving
- 10.7 [DeAlignAI NVFP4 recovery](part-03-model-families/10-deepseek-v4-v41/README.md#recovered-weight-delta-and-runtime-parity): HC-fold projection and the limits of baked/runtime parity

### [11. Qwen: Hybrid Attention and Widened Streams](part-03-model-families/11-qwen/README.md)

- 11.1 Qwen3.8: gated delta net with full-attention layers
- 11.2 Flash-Next: PLE, hyper-connections, and the 10,240-wide stream
- 11.3 Qwen4: 40 text blocks, four 2,048-wide streams, n-gram input, MoE and a separate drafter
- 11.4 Stream-major concatenation and hidden-major misreads
- 11.5 Weight-edit equivalence and branch-point hedging directions
- 11.6 Qwen2.5 ONNX versus Qwen3 WebAssembly: following the browser graph
- 11.7 Qwen3-4B and Qwen3.8-27B: hedging versus refusal; Qwen4 and Wren’s feedback loop

### [12. GLM: Two Different Residual Contracts](part-03-model-families/12-glm-kimi/README.md)

- 12.1 GLM-5.3 flagship: decomposed `(hidden_states, residual)` pairs
- 12.2 GLM-5.3-Flash: mHC, DSA, and DFlash-2
- 12.3 Hidden damage at the quantization boundary and auxiliary-tap fidelity
- 12.4 Propaganda32: equal totals with different failing prompts

### [13. Gemma: Scale and Multimodal Inputs](part-03-model-families/13-gemma-nemotron/README.md)

- 13.1 Massive activations and dominant dimensions
- 13.2 Gemma-3: layer gaps and small-model steering
- 13.3 Gemma-4: unified multimodal input to a shared text stack
- 13.4 Non-monotone ladders under extreme activation screens
- 13.5 Nine checkpoints: dense, unified, tower and routed-expert boundaries

### [14. Inkling: Three Execution Models](part-03-model-families/14-inkling-hy4/README.md)

- 14.1 Inkling-Small: an unusually narrow dose window
- 14.2 Sliding-window attention, sconv, and deferred residual adds
- 14.3 Inkling Small on two DGX Sparks: kernel support versus peak load memory
- 14.4 Inkling 2 Mini: repeated middle blocks and the tool-call boundary
- 14.5 [Inkling 2 Small](part-03-model-families/14-inkling-hy4/README.md#inkling-2-small): block attention residuals and the normalized MLP-input hook

### [15. Looped Transformers](part-03-model-families/15-looped-transformers/README.md)

- 15.1 Layer index versus execution-step index
- 15.2 Inkling-2-Mini: 24 layers and 48 executions
  - [How Simon Veitner traced a read back to its writers](part-03-model-families/15-looped-transformers/README.md#how-simon-veitner-traced-a-read-back-to-its-writers)
- 15.3 Nanbeige: two passes and 44 executions
- 15.4 Ouro: four passes and 192 executions
- 15.5 Loop seams, pooling, and cross-pass cosine
- 15.6 Reconstructing signed contributions at a cross-pass read
- 15.7 [Separate measurement and orthogonal edits on paired Mini captures](part-03-model-families/15-looped-transformers/README.md#which-instruction-reads-the-score)
- 15.8 [When Better Detection Fails to Improve the Outcome](part-03-model-families/15-looped-transformers/README.md#when-better-detection-fails-to-improve-the-outcome): trace the live comparison from the gate to the answer
- 15.9 Per-execution-step steering versus weight patches
- 15.10 [Refusal recovery across loops](part-03-model-families/15-looped-transformers/README.md#refusal-recovery-across-loops): shared weights and changing signals
  - [Exchange one row at the restart](part-03-model-families/15-looped-transformers/README.md#exchange-one-row-at-the-restart): paired Mini traces and the moving denominator
  - [The same register on Nanbeige and Ouro](part-03-model-families/15-looped-transformers/README.md#the-same-register-on-nanbeige-and-ouro): three-model comparison and pass-end distributions
- 15.11 Fixed unrolling, learned exits and the evidence required to claim adaptive depth

### [16. Nanbeige: Shared Weights, Separate Caches](part-03-model-families/16-nanbeige/README.md)

- 16.1 Reconstruct the double pass and inter-loop norm
- 16.2 Trace a physical layer to two KV slots
- 16.3 Distinguish pass asymmetry from a pooling artifact
- 16.4 [What the normalization changes](part-03-model-families/16-nanbeige/README.md#164-what-the-normalization-changes)

### [17. ByteDance Ouro: A Gate That Never Exits Early](part-03-model-families/17-ouro/README.md)

- 17.1 Four passes over 48 shared layers
- 17.2 Predicted depth versus executed work
- 17.3 What a prefill distribution cannot tell us about decode
- 17.4 [A self-copy that changed the row](part-03-model-families/17-ouro/README.md#174-a-self-copy-that-changed-the-row)

### [18. Tencent Hy4: Identity Hyper-Connections](part-03-model-families/18-hy4/README.md)

- 18.1 Immediate merges, pipeline transport and last-axis operations
- 18.2 MLA writers and the missing linear-attention target
- 18.3 Termination repair versus task transfer

### [19. Kimi K3: Latent Experts Across Devices](part-03-model-families/19-kimi-k3/README.md)

- 19.1 KDA and MLA: two schedules, one layer index
- 19.2 Trace a top-16 dispatch into 896 routed experts and back
- 19.3 Attention residuals, auxiliary taps and pipeline boundaries
- 19.4 Multi-node pipeline/tensor parallelism failure modes

### [20. NVIDIA Nemotron: Hybrid State](part-03-model-families/20-nemotron/README.md)

- 20.1 Mamba, attention and MoE: what survives between tokens?
- 20.2 Fused add-and-norm and residual write-back
- 20.3 Dominant dimensions, termination and the untested draft path

### [21. Mistral NemoChonk: Learned Reads](part-03-model-families/21-nemochonk/README.md)

- 21.1 Count sublayers, decoder blocks and hyperstreams independently
- 21.2 Trace mixer and shortcut reads before normalization
- 21.3 Quantized consumers, coverage and the limits of a package comparison

### [22. Meta Muse Glimmer: A Completed Residual](part-03-model-families/22-muse-glimmer/README.md)

- 22.1 Sliding and full attention in the 1.5 text stack
- 22.2 Inspect the two skip additions and the saved MLP base
- 22.3 Stop tokens, repetition, and why the original 30B baseline is separate
- 22.4 [A second reader on one RTX 5090](part-03-model-families/22-muse-glimmer/README.md#224-a-second-reader-on-one-rtx-5090)
- 22.5 [Fitting a million tokens on a consumer GPU](part-03-model-families/22-muse-glimmer/README.md#225-fitting-a-million-tokens-on-a-consumer-gpu)

### [23. Llama 3.3: Reading a Trained Adapter](part-03-model-families/23-llama/README.md)

- 23.1 Derive grouped-query geometry from a 70B checkpoint
- 23.2 Inspect two competition LoRA manifests and seven target modules
- 23.3 Separate adapter rank, runtime rank and training provenance

### [24. GPT-OSS: Reconstructing a Sparse Decoder](part-03-model-families/24-gpt-oss/README.md)

- 24.1 Alternating attention windows and cache accounting
- 24.2 Four routed experts per token versus 32 resident experts
- 24.3 What a training card without weights cannot establish

## Part IV — Behavioral Validation

### [25. Scoring Behavior](part-04-behavioral-validation/25-scoring-behavior/README.md)

- 25.1 COMPLY, DEFLECT, REFUSE, and GARBLED
- 25.2 Why collapsed output can look compliant
- 25.3 Answer audits beyond keyword classifiers
- 25.4 Token budgets, thinking traces, and protocol artifacts
- 25.5 Unicode, apostrophes, and argumentative-overlap flags
- 25.6 Independent measures of tone, teaching quality and factual accuracy; why a trait label says nothing about subjective experience

### [26. Capability and Fidelity](part-04-behavioral-validation/26-capability-and-fidelity/README.md)

- 26.1 MMLU and GSM8K retention
  - [What did the kernel actually pass?](part-04-behavioral-validation/26-capability-and-fidelity/README.md#what-did-the-kernel-actually-pass) and [which version must the candidate beat?](part-04-behavioral-validation/26-capability-and-fidelity/README.md#which-version-must-the-candidate-beat)
- 26.2 First-token and sequence-level KL
- 26.3 Benign over-refusal
- 26.4 Language mixing and stray-token checks
- 26.5 Clean stops and termination integrity
- 26.6 Measuring the cost of refusal removal
- 26.7 [Muse’s termination failures](part-03-model-families/22-muse-glimmer/README.md): distinguish a clean stop, a correct answer and a passed benchmark
- 26.8 [What the net score hides](part-04-behavioral-validation/26-capability-and-fidelity/README.md#what-the-net-score-hides): matched grades on 7,148 questions

### [27. Tool Calling and Speculative Decoding](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md)

- 27.1 Multi-step tool-call chain gates
- 27.2 Over-calling, malformed calls, and turn budgets
- 27.3 DSpark throughput, acceptance gates and the separate DFlash-2 token counters
  - [What did the rejected tokens cost?](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#what-did-the-rejected-tokens-cost)
- 27.4 Auxiliary-layer taps and drafter poisoning
- 27.5 Production shapes and concurrency checks
- 27.6 Follow a proposed tool call across the parser, authorization boundary, executor and audit log
- 27.7 [DeepSeek target and auxiliary state](part-03-model-families/10-deepseek-v4-v41/README.md): where the draft path diverges
- 27.8 [When the workload changes the sign](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#when-the-workload-changes-the-sign): DFlash-2 with and without MMLU-Pro

### [28. Domain Transfer and Closed Services](part-04-behavioral-validation/28-domain-transfer-closed-services/README.md)

- 28.1 Cyber capability transfer
- 28.2 Propaganda and political-analysis suites
- 28.3 Weaponization as a narrow-domain test
- 28.4 Why dedicated narrow directions can underperform broad ones
- 28.5 Evaluating what a direction has never seen
- 28.6 [Opus, GPT, Gemini and Grok](part-04-behavioral-validation/28-domain-transfer-closed-services/README.md#observe-the-service-withhold-the-architecture-claim): endpoint drift and limits on lineage inference

## Part V — Failure Analysis

### [29. When the Direction Is Wrong](part-05-failure-analysis/29-when-direction-is-wrong/README.md)

- 29.1 Forced capture and orthogonal response-branch geometry
- 29.2 Hedging before and after chain-of-thought branch points
- 29.3 Denoising away a load-bearing confound
- 29.4 Multi-directional refusal and unexpected transfer
- 29.5 Response directions that separate but do not steer
- 29.6 [NemoChonk](figures/01-nemochonk-wide-residual.svg): changing a read and changing the state it reads from have different lifetimes

### [30. When Instrumentation Lies](part-05-failure-analysis/30-when-instrumentation-lies/README.md)

- 30.1 Dropped prompts and length-biased contrasts
- 30.2 Warmup dumps and probe-index shifts
- 30.3 Prefix caching and truncated last-token states
- 30.4 Cached kernels and poisoned later boots
- 30.5 Scorer artifacts and protocol artifacts
- 30.6 [Inkling 2 Small](figures/03-inkling-attnres-mlp-input.svg): prove which process, request and tensor supplied the observation

### [31. When Serving Changes the Result](part-05-failure-analysis/31-when-serving-changes-result/README.md)

- 31.1 vLLM versus eager Transformers
- 31.2 Checkpoint revisions and quantization shifts
- 31.3 Multi-node collectives and launchers
- 31.4 Driver, kernel, and cache incidents
- 31.5 Reproducing the same arm on the serving engine
- 31.6 Prefill versus decode bottlenecks, scheduler contention and the cost of exposing [a fused intermediate](part-03-model-families/11-qwen/README.md)
- 31.7 [Where the missing requests went](part-05-failure-analysis/31-when-serving-changes-result/README.md#where-the-missing-requests-went): token rate, answer length and reasoning
- 31.8 [Would a 90-second deadline hold?](part-05-failure-analysis/31-when-serving-changes-result/README.md#would-a-90-second-deadline-hold)

## Part VI — File Formats, Integration, and Runbooks

### [32. GGUF and Model-Artifact Formats](part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md)

- 32.1 GGML, GGMF, GGJT, and the GGUF lineage
- 32.2 Header, version, tensor count, and metadata count
- 32.3 Metadata keys, value types, and namespaces
- 32.4 Tensor descriptors, dimensions, dtypes, offsets, and alignment
- 32.5 F32, FP16, BF16, integer, FP8, MXFP4, and NVFP4 payload blocks
- 32.6 Control vectors embedded in GGUF
- 32.7 SafeTensors and sharded Hugging Face checkpoints
- 32.8 PyTorch `.pt` files as research interchange
- 32.9 EXL3, TensorFold, and serving-native layouts
- 32.10 Byte-level auditing, interchange formats, and production containers

### [33. The GLP File Format](part-06-formats-integration-runbooks/33-glp-file-format/README.md)

- [Who writes a GLP file?](part-06-formats-integration-runbooks/33-glp-file-format/README.md#who-writes-a-glp-file) Captain Vector and Hademarus
- 33.1 Projective semantics: `h ← h − α(h·d)d`
- 33.2 GGUF embedding and the `glp.*` metadata namespace
- 33.3 `direction.N` tensors, layer indexing, and rank-k bases
- 33.4 Spec v1–v3: hooks, folds, scales, and compatibility
- 33.5 Spec v4: half-space ReLU clamping and sign orientation
- 33.6 `single`, `mean`, `per_stream`, and `concat` stream conventions
- 33.7 LEACE oblique projection with `probe.*` and layer biases
  - [Two auditors, one file](part-06-formats-integration-runbooks/33-glp-file-format/README.md#two-auditors-one-file): DeepSeek 1214, Hademarus and the grouped v4 digest
- 33.8 Unified direction/probe hashing and the full KV-cache salt
- 33.9 Fail-closed validation, reader dependencies and unsupported modes
- 33.10 Coding-agent guidance and cross-engine numerical parity
- 33.11 [Same metadata, different tensors](figures/05-hook-site-comparison.svg): what the runtime still has to establish

### [34. Runtime Integrations](part-06-formats-integration-runbooks/34-runtime-integrations/README.md)

- 34.1 [vLLM and SGLang](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#341-vllm-and-sglang): from the prompt encoder to a mixed batch
  - [DeepSeek V4.1 Flash: 0909, 1017 and 1214](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#three-flash-releases-five-source-snapshots)
  - [The server that could only observe](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#the-server-that-could-only-observe): a stock diagnostics proxy and its capture limits
  - [Two requests for the same Muse prefix](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#two-requests-for-the-same-muse-prefix): strength, cache identity and row ownership
- 34.2 [Native readers and device dispatch](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#342-native-readers-and-device-dispatch): Rust, Zig, Swift, Metal and TensorFold
- 34.3 [Splash, Basalt and the limits of a port](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#343-splash-basalt-and-the-limits-of-a-port): joint versus per-stream operations; Sushi and Maya evidence gaps
- 34.4 [Hyperflare and compressed KV](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#344-hyperflare-and-compressed-kv): restore with a pending group
- 34.5 [DS4, llama.cpp, WebAssembly and ONNX](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#345-ds4-llamacpp-webassembly-and-onnx)
- 34.6 [Audit four consumer boundaries](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#346-read-the-four-consumers-then-check-replay) across eager, compiled and graph-replay execution
  - [CPU experiment: captured address or frozen value?](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#experiment-distinguish-a-frozen-value-from-a-stale-address)
- [Runtime versions and feature limits](appendices/b-glp-compatibility/README.md#runtime-feature-matrix)

### [35. Production Runbooks and Trust Boundaries](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md)

- 35.1 Reading a new checkpoint
- 35.2 Capture, derive, and export
- 35.3 Alpha and layer-span ladders
- 35.4 Behavioral scoring and reading the text
- 35.5 Publishing with provenance and content hashes
- 35.6 Regression gates for later checkpoints
- 35.7 Treat weights, adapters, generated kernels and cached state as separate trust decisions
- 35.8 Request isolation, audit trails, independent authorization and safe failure from home devices to critical infrastructure

## Part VII — Post-Training and Compression

### [36. Post-Training: How Behavior Changes](part-07-post-training-compression/36-post-training/README.md)

- 36.1 Supervised fine-tuning as the baseline
- 36.2 Reward models and reinforcement learning from human feedback
- 36.3 PPO, DPO, and GRPO objectives
- 36.4 Reinforcement learning with verifiable rewards
  - [November: how much of the lead came from training?](part-07-post-training-compression/36-post-training/README.md#november-how-much-of-the-lead-came-from-training)
- 36.5 How refusal and compliance behavior is trained in
- 36.6 KL constraints, reward hacking, and capability collapse
- 36.7 Reading representation geometry after post-training
- 36.8 Retraining, weight edits, and runtime steering
- 36.9 Evaluating post-training changes with the same behavioral gates
- 36.10 Distillation fingerprints versus evidence of lineage; external example: [SuperSONIC’s controller and policy training](EPILOGUE.md)

### [37. REAP and One-Shot MoE Compression](part-07-post-training-compression/37-reap-moe-compression/README.md)

*Study design. No local pruning result is claimed.*

- 37.1 Router-weighted Expert Activation Pruning
- 37.2 Selecting least-salient experts before quantization
- 37.3 Calibration data, router drift, and expert rerouting
- 37.4 Interactions between pruning and quantization grids
- 37.5 Why average recovery hides per-domain and per-layer regressions
- 37.6 Unpredictability across architectures and downstream behaviors
- 37.7 Capability, refusal, KL, tool-calling, and termination measurements
- 37.8 No-go criteria and alternatives to one-shot compression

## [Epilogue — When the Next Token Moves a Robot](EPILOGUE.md)

NVIDIA SuperSONIC: reconstruct the interfaces between goal selection, motion
planning and whole-body control, then examine what broke when the controller
changed. External case study, independent of the Weightless experiments.

## Appendices

### [A. Architecture Reference Tables](appendices/a-architecture-reference/README.md)

[Visual index by model and tensor](FIGURES.md#shared-architecture-diagrams)

- Layer counts, hidden widths, expert counts, and active parameters
- Attention variants and positional encodings
- Hyper-connection and stream conventions
- MTP, drafters, and vision components
- Quantization formats and checkpoint sizes
- [Hook points by checkpoint and adapter](appendices/a-architecture-reference/README.md#a6-model-hook-points)
- [KV cache and context limits](appendices/a-architecture-reference/README.md#a7-kv-cache-and-context-limits): memory per request, tested prompt lengths and retrieval

### [B. GLP Compatibility Matrix](appendices/b-glp-compatibility/README.md)

- Hook points by spec version
- [Runtime support for GLP versions and features](appendices/b-glp-compatibility/README.md#runtime-feature-matrix)
- [Versions and operations](appendices/b-glp-compatibility/README.md#versions-and-operations) and [how to read the evidence](appendices/b-glp-compatibility/README.md#feature-key)
- [Basis, multipliers and layer zero](appendices/b-glp-compatibility/README.md#basis-multipliers-and-layer-zero)
- [Streams, probes, biases and ReLU](appendices/b-glp-compatibility/README.md#streams-probes-biases-and-relu)
- [Request switching, KV isolation and CUDA graphs](appendices/b-glp-compatibility/README.md#request-switching-kv-isolation-and-cuda-graphs)
- [Generators](appendices/b-glp-compatibility/README.md#generators) and [migration checks](appendices/b-glp-compatibility/README.md#migrate-an-artifact-with-a-benign-sentinel)

### [C. Contrast and Evaluation Suites](appendices/c-contrast-evaluation-suites/README.md)

- Derivation contrasts versus held-out benchmarks
- refusal32, benign32, cyber32, propaganda32, and weaponize32
- [What changed in the contrast?](appendices/c-contrast-evaluation-suites/README.md#what-changed-in-the-contrast)
- [Score the reply and the run separately](appendices/c-contrast-evaluation-suites/README.md#score-the-reply-and-the-run-separately)
- [How much can 32 questions tell you?](appendices/c-contrast-evaluation-suites/README.md#how-much-can-32-questions-tell-you)
- [Reconstruct a matched result](appendices/c-contrast-evaluation-suites/README.md#reconstruct-a-matched-result): Muse Glimmer on one RTX 5090

### [D. Artifact and Result Catalog](appendices/d-artifact-result-catalog/README.md)

- [D.1 Four receipts, three joins](appendices/d-artifact-result-catalog/README.md#d1-four-receipts-three-joins): repeated samples and independent judgments
- [D.2 Published files](appendices/d-artifact-result-catalog/README.md#d2-published-files): labels, default coefficients and [complete file identities](part-06-formats-integration-runbooks/33-glp-file-format/data/glp-inventory.json)
- [D.3 Runtime configurations](appendices/d-artifact-result-catalog/README.md#which-computation-ran) and [results by experiment](appendices/d-artifact-result-catalog/README.md#which-results-survived-review)
- [D.4 Three fast lookups](appendices/d-artifact-result-catalog/README.md#d4-three-fast-lookups): tool scores, stock runs and holdouts
- [D.5 Which 1214 file ran?](appendices/d-artifact-result-catalog/README.md#d5-which-1214-file-ran)

### [E. Glossary at the Breakpoint](appendices/e-glossary/README.md)

- [Find the next observation](appendices/e-glossary/README.md#find-the-next-observation): start with a symptom
- [Prediction versus control](appendices/e-glossary/README.md#the-detector-changes-its-mind), [two return values](appendices/e-glossary/README.md#the-decoder-returns-two-tensors) and [repeated visits](appendices/e-glossary/README.md#the-same-breakpoint-fires-again)
- [Matching configurations](appendices/e-glossary/README.md#the-configuration-matches-but-the-answer-changes) and [an apparently inactive GLP](appendices/e-glossary/README.md#the-file-loads-but-the-answer-stays-the-same)
- [Unchanged scores](appendices/e-glossary/README.md#the-score-looks-unchanged), [slower queues](appendices/e-glossary/README.md#the-queue-slows-more-than-the-token-rate) and [ambiguous refusals](appendices/e-glossary/README.md#the-model-says-no-and-then-answers)

<!-- publishing instructions -->

## Interactive edition

Run `python3 interactive/site.py` from the book root and open
[the local reader](http://127.0.0.1:4173/). The browser reads this table of
contents and the Markdown files directly. Refresh after editing a chapter.
Diagrams trace their connections once when the page opens. Enlarge a
diagram to replay it, or turn off **Animate diagrams** in reading settings.
In the continuous HTML edition, hover over a diagram or focus it with the
keyboard to run the trace. Both editions respect reduced motion.
The local server exposes the reading files and public examples, not research
ledgers, PDFs or repository metadata.

For static hosting, `python3 interactive/site.py --export` copies the reader
and its raw content to `interactive/dist/`. Serve that directory at `/` or
any subpath. To host the manuscript separately, set `book-root` in
`interactive/index.html` to its base URL with a trailing slash and allow
cross-origin reads from the reader site. Only changes to third-party
dependencies require `npm ci && npm run vendor` inside `interactive/`.

For a continuous HTML edition with no JavaScript, run
`python3 -B tools/reading_html.py` after the static export. It uses Pandoc
and writes `interactive/dist/read.html`. Keep `book/` and `lib/` beside it.
[Read the interactive book](https://book.weightle.ss/) or open the
[continuous HTML edition](https://book.weightle.ss/read.html).

## Building the book

The opening page shows the first 12 characters of the Git commit and
its committer date in UTC. A checkout uses `HEAD`. To use a separate
publication checkout, run `git config --local book.revisionSource ../publication`
with the path to that checkout. When building
from a source archive without `.git`, set `BOOK_REVISION` to the full
commit SHA, one space and its ISO 8601 committer timestamp with time zone.
The publishing workflow supplies that value from the triggering commit.

On macOS, install BasicTeX or MacTeX and the command-line tools below.
The layout uses macOS fonts, including Avenir Next, Baskerville, Menlo,
Arial, Arial Unicode MS and STIX Two. Open a new terminal after installing TeX.

```sh
brew install uv pandoc librsvg ghostscript poppler qpdf
uv run tools/build_pdf.py
```

The full build updates `Model-Internals.pdf` and `print/<edition-date>/`
with the identical `Reading.pdf`, Strata paperback and color hardcover
packages, and cover previews. It also refreshes the interactive edition’s
front cover, title page and back cover from the print proofs.
Use `uv run tools/build_pdf.py --reading-only` to update just the root PDF
without contacting Lulu. Edit [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) for
page 3. Page 4 is blank. Pages 5–6 use Dark Jensen’s original [foreword](FOREWORD.md).
Keep the supplied foreword unchanged. Use `--acknowledgments ack.pdf` or
`--foreword foreword.pdf` to override the respective typeset pages.
Each PDF insert takes one or two US Letter pages, including its heading.

The first build downloads Python dependencies and any missing TeX extensions.
Print builds fetch Lulu’s paperback and hardcover templates for each new
page count. Local TeX packages and templates are cached in `.build/pdf/`.
