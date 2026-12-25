# Model Internals

**A reverse engineer’s guide to following a model from checkpoint to execution.**

Matt Suiche

[Acknowledgments](ACKNOWLEDGMENTS.md) ·
[Foreword by Dark Jensen](FOREWORD.md) ·
[Preface: Who Is Prompting Whom?](PREFACE.md) ·
[How to Use This Book](GUIDE.md) ·
[Field lab](LAB.md) ·
[Subject index](SUBJECT.md) ·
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
the math when it helps predict a value in a trace. Matt Suiche introduces
[activation-space programming](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#weight-space-and-activation-space-programming)
and takes apart the [GLP format he designed for Weightless](part-06-formats-integration-runbooks/33-glp-file-format/README.md).
Run the [field lab](LAB.md) on a CPU to trace a live edit, exchange it as a
file, and decide which claims the evidence supports.

## Reading paths

Start with [How to Use This Book](GUIDE.md#choose-a-first-investigation).
The core route follows one token, then one change to the computation.
Use the [architecture map](MAP.md) to pick a model by the question you're
trying to answer. The [field lab](LAB.md) follows the same change from
a checkpoint on your own machine to an independently read GLP file.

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

- [1.1 Concepts and tools](part-01-foundations/01-checkpoint-anatomy/README.md#concepts-and-tools)
- [1.2 Find the decoder in the checkpoint](part-01-foundations/01-checkpoint-anatomy/README.md#find-the-decoder-in-the-checkpoint)
- [1.3 Establish the first position](part-01-foundations/01-checkpoint-anatomy/README.md#establish-the-first-position)
- [1.4 Three inventories](part-01-foundations/01-checkpoint-anatomy/README.md#three-inventories)
- [1.5 Work the last instruction by hand](part-01-foundations/01-checkpoint-anatomy/README.md#work-the-last-instruction-by-hand)
- [1.6 What would a debugger establish?](part-01-foundations/01-checkpoint-anatomy/README.md#what-would-a-debugger-establish)

### [2. The Residual Stream and Its Writers](part-01-foundations/02-residual-stream-and-writers/README.md)

- [2.1 Skip paths and normalization](part-01-foundations/02-residual-stream-and-writers/README.md#skip-paths-and-normalization)
- [2.2 Attention is a writer](part-01-foundations/02-residual-stream-and-writers/README.md#attention-is-a-writer)
- [2.3 Gated feed-forward writers](part-01-foundations/02-residual-stream-and-writers/README.md#gated-feed-forward-writers)
- [2.4 A completed sum](part-01-foundations/02-residual-stream-and-writers/README.md#a-completed-sum)
- [2.5 A learned read](part-01-foundations/02-residual-stream-and-writers/README.md#a-learned-read)
- [2.6 Dispatch is data dependent](part-01-foundations/02-residual-stream-and-writers/README.md#dispatch-is-data-dependent)
- [2.7 What survives the next token?](part-01-foundations/02-residual-stream-and-writers/README.md#what-survives-the-next-token)

### [3. Measurement Without Distortion](part-01-foundations/03-measurement-without-distortion/README.md)

- [3.1 Give each row a position and an owner](part-01-foundations/03-measurement-without-distortion/README.md#give-each-row-a-position-and-an-owner)
- [3.2 A valid dump with the wrong last token](part-01-foundations/03-measurement-without-distortion/README.md#a-valid-dump-with-the-wrong-last-token)
- [3.3 Reading from outside the worker](part-01-foundations/03-measurement-without-distortion/README.md#reading-from-outside-the-worker)
- [3.4 Capture an operation, not a Python callback](part-01-foundations/03-measurement-without-distortion/README.md#capture-an-operation-not-a-python-callback)
- [3.5 The missing tensor in a fused kernel](part-01-foundations/03-measurement-without-distortion/README.md#the-missing-tensor-in-a-fused-kernel)

[Which tokens did the clock count?](part-01-foundations/03-measurement-without-distortion/README.md#which-tokens-did-the-clock-count)

### [4. The Direction as an Object](part-01-foundations/04-direction-as-object/README.md)

- [4.1 What kind of vector is this?](part-01-foundations/04-direction-as-object/README.md#what-kind-of-vector-is-this)
- [4.2 Estimate a direction before assigning it a meaning](part-01-foundations/04-direction-as-object/README.md#estimate-a-direction-before-assigning-it-a-meaning)
- [4.3 Two operations that fit the same field](part-01-foundations/04-direction-as-object/README.md#two-operations-that-fit-the-same-field)
- [4.4 Rank and displacement](part-01-foundations/04-direction-as-object/README.md#rank-and-displacement)
- [4.5 Three streams and three directions](part-01-foundations/04-direction-as-object/README.md#three-streams-and-three-directions)
- [4.6 Follow the index through two tables](part-01-foundations/04-direction-as-object/README.md#follow-the-index-through-two-tables)
- [4.7 Make the detector and the model disagree](part-01-foundations/04-direction-as-object/README.md#make-the-detector-and-the-model-disagree)

## Part II — From Observation to Intervention

### [5. Contrast Design](part-02-control-geometry/05-contrast-design/README.md)

- [5.1 Start broad enough to expose the shortcut](part-02-control-geometry/05-contrast-design/README.md#start-broad-enough-to-expose-the-shortcut)
- [5.2 Move the breakpoint, not just the classifier](part-02-control-geometry/05-contrast-design/README.md#move-the-breakpoint-not-just-the-classifier)
- [5.3 Keep the held-out unit intact](part-02-control-geometry/05-contrast-design/README.md#keep-the-held-out-unit-intact)
- [5.4 Persona and trait vectors](part-02-control-geometry/05-contrast-design/README.md#persona-and-trait-vectors)
- [5.5 Replies as a contrast: Wren](part-02-control-geometry/05-contrast-design/README.md#replies-as-a-contrast-wren)
- [5.6 A test that ends with the learner](part-02-control-geometry/05-contrast-design/README.md#a-test-that-ends-with-the-learner)

### [6. What a Probe Can Prove](part-02-control-geometry/06-what-probe-can-prove/README.md)

- [6.1 Screen the rows before fitting the direction](part-02-control-geometry/06-what-probe-can-prove/README.md#screen-the-rows-before-fitting-the-direction)
- [6.2 Test separation against a null that matches the experiment](part-02-control-geometry/06-what-probe-can-prove/README.md#test-separation-against-a-null-that-matches-the-experiment)
- [6.3 Read the continuity signal in the right coordinate system](part-02-control-geometry/06-what-probe-can-prove/README.md#read-the-continuity-signal-in-the-right-coordinate-system)
- [6.4 A small decoder you can check by hand](part-02-control-geometry/06-what-probe-can-prove/README.md#a-small-decoder-you-can-check-by-hand)
- [6.5 Geometry passed; behavior failed](part-02-control-geometry/06-what-probe-can-prove/README.md#geometry-passed-behavior-failed)
- [6.6 When the sensor measures the actuator](part-02-control-geometry/06-what-probe-can-prove/README.md#when-the-sensor-measures-the-actuator)

### [7. Hook Sites: What Does the Next Instruction Read?](part-02-control-geometry/07-hook-sites/README.md)

[Optional CPU lab: instrument a GPT-2 block](part-02-control-geometry/07-hook-sites/README.md#follow-a-gpt-2-block-into-layernorm) · [Unfamiliar return challenge](part-02-control-geometry/07-hook-sites/README.md#an-unfamiliar-return)

- [7.1 Four worked hook contracts](part-02-control-geometry/07-hook-sites/README.md#four-worked-hook-contracts)
- [7.2 Fused add-and-norm write-back](part-02-control-geometry/07-hook-sites/README.md#fused-add-and-norm-write-back)
- [7.3 When the same hook name needs a different breakpoint](part-02-control-geometry/07-hook-sites/README.md#when-the-same-hook-name-needs-a-different-breakpoint)
- [7.4 A shape check that passes for the wrong reason](part-02-control-geometry/07-hook-sites/README.md#a-shape-check-that-passes-for-the-wrong-reason)
- [7.5 What belongs in the trace](part-02-control-geometry/07-hook-sites/README.md#what-belongs-in-the-trace)
- [7.6 Reject a contract the reader cannot execute](part-02-control-geometry/07-hook-sites/README.md#reject-a-contract-the-reader-cannot-execute)

### [8. Dose and Coverage](part-02-control-geometry/08-dose-and-coverage/README.md)

- [8.1 What the coefficient changes](part-02-control-geometry/08-dose-and-coverage/README.md#what-the-coefficient-changes)
- [8.2 Dose is a measurement on named rows](part-02-control-geometry/08-dose-and-coverage/README.md#dose-is-a-measurement-on-named-rows)
- [8.3 Isolate a span without moving the hook](part-02-control-geometry/08-dose-and-coverage/README.md#isolate-a-span-without-moving-the-hook)
- [8.4 A well-formed call can still fail the task](part-02-control-geometry/08-dose-and-coverage/README.md#a-well-formed-call-can-still-fail-the-task)
- [8.5 Follow the producer across the call boundary](part-02-control-geometry/08-dose-and-coverage/README.md#follow-the-producer-across-the-call-boundary)

### [9. Weight Edits, LoRA, and Quantization](part-02-control-geometry/09-weight-edits-lora-quantization/README.md)

[Hooks, intervention systems and GLP](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#what-does-a-hook-give-me) · [Writer, sum or reader?](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#which-side-of-the-matrix)

- [9.1 Weight-space and activation-space programming](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#weight-space-and-activation-space-programming)
- [9.2 What can be baked into one writer?](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#what-can-be-baked-into-one-writer)
- [9.3 Hold the gates still before taking them outside the sum](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#hold-the-gates-still-before-taking-them-outside-the-sum)
- [9.4 LoRA is an additive factorization](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#lora-is-an-additive-factorization)
- [9.5 The grid can undo an exact edit](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#the-grid-can-undo-an-exact-edit)
- [9.6 When local equality fails to predict the trace](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#when-local-equality-fails-to-predict-the-trace)
- [9.7 A recovered direction is a compatibility claim](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#a-recovered-direction-is-a-compatibility-claim)
- [9.8 The runtime cost of activation-space programming](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#the-runtime-cost-of-activation-space-programming)
- [9.9 What to validate before calling two deployments equivalent](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#what-to-validate-before-calling-two-deployments-equivalent)

## Part III — Model-Family Internals

[Where Should I Put the Breakpoint?](MAP.md) · **14 families and one comparative chapter.** Use [Appendix A](appendices/a-architecture-reference/README.md)
to match the model on disk to the decoder in memory. [Chapter 15](part-03-model-families/15-looped-transformers/README.md)
compares three models in which one layer executes more than once per token.

### [10. DeepSeek V4 and V4.1](part-03-model-families/10-deepseek-v4-v41/README.md)

- [10.1 Which Flash did you load?](part-03-model-families/10-deepseek-v4-v41/README.md#which-flash-did-you-load)
- [10.2 The pending write](part-03-model-families/10-deepseek-v4-v41/README.md#the-pending-write)
- [10.3 The fold and its companion](part-03-model-families/10-deepseek-v4-v41/README.md#the-fold-and-its-companion)
- [10.4 Same config, different behavior](part-03-model-families/10-deepseek-v4-v41/README.md#same-config-different-behavior)
- [10.5 What the 1214 evidence establishes](part-03-model-families/10-deepseek-v4-v41/README.md#what-the-1214-evidence-establishes)
- [10.6 Vision-Exp and cross-checkpoint transfer](part-03-model-families/10-deepseek-v4-v41/README.md#vision-exp-and-cross-checkpoint-transfer)
- [10.7 Revision matrix and production boundaries](part-03-model-families/10-deepseek-v4-v41/README.md#revision-matrix-and-production-boundaries)
- [10.8 Recovered weight delta and runtime parity](part-03-model-families/10-deepseek-v4-v41/README.md#recovered-weight-delta-and-runtime-parity)

[The file that failed at zero](part-03-model-families/10-deepseek-v4-v41/README.md#the-file-that-failed-at-zero) · [Which layer supplied row zero?](part-03-model-families/10-deepseek-v4-v41/README.md#which-layer-supplied-row-zero)

### [11. Qwen: Hybrid Attention and Widened Streams](part-03-model-families/11-qwen/README.md)

- [11.1 A return with unfinished work](part-03-model-families/11-qwen/README.md#a-return-with-unfinished-work)
- [11.2 Qwen4: count the right list](part-03-model-families/11-qwen/README.md#qwen4-count-the-right-list)
- [11.3 The browser demo changed models](part-03-model-families/11-qwen/README.md#the-browser-demo-changed-models)
- [11.4 Matching writers, branches and stops](part-03-model-families/11-qwen/README.md#matching-writers-branches-and-stops)
- [11.5 NemoChonk as a counterexample](part-03-model-families/11-qwen/README.md#nemochonk-as-a-counterexample)

### [12. GLM: Two Different Residual Contracts](part-03-model-families/12-glm-kimi/README.md)

- [12.1 Which state crosses the boundary?](part-03-model-families/12-glm-kimi/README.md#which-state-crosses-the-boundary)
- [12.2 Auxiliary readers and hidden damage](part-03-model-families/12-glm-kimi/README.md#auxiliary-readers-and-hidden-damage)
- [12.3 When 28 equals 28](part-03-model-families/12-glm-kimi/README.md#when-28-equals-28)

### [13. Gemma: Scale and Multimodal Inputs](part-03-model-families/13-gemma-nemotron/README.md)

- [13.1 Nine checkpoints, several ways in](part-03-model-families/13-gemma-nemotron/README.md#nine-checkpoints-several-ways-in)
- [13.2 Where the modalities meet](part-03-model-families/13-gemma-nemotron/README.md#where-the-modalities-meet)
- [13.3 Look at the next addition](part-03-model-families/13-gemma-nemotron/README.md#look-at-the-next-addition)
- [13.4 Massive activations and layer gaps](part-03-model-families/13-gemma-nemotron/README.md#massive-activations-and-layer-gaps)
- [13.5 Non-monotone outcomes and precision modes](part-03-model-families/13-gemma-nemotron/README.md#non-monotone-outcomes-and-precision-modes)
- [13.6 Two tensors, one completed sum](part-03-model-families/13-gemma-nemotron/README.md#two-tensors-one-completed-sum)

### [14. Inkling: Three Execution Models](part-03-model-families/14-inkling-hy4/README.md)

- [14.1 Inkling Small: a narrow dose window](part-03-model-families/14-inkling-hy4/README.md#inkling-small-a-narrow-dose-window)
- [14.2 Sliding windows, short convolution and the deferred write](part-03-model-families/14-inkling-hy4/README.md#sliding-windows-short-convolution-and-the-deferred-write)
- [14.3 Two failures with different clocks](part-03-model-families/14-inkling-hy4/README.md#two-failures-with-different-clocks)
- [14.4 Inkling 2 Mini: a repeated middle and the tool boundary](part-03-model-families/14-inkling-hy4/README.md#inkling-2-mini-a-repeated-middle-and-the-tool-boundary)
- [14.5 Inkling 2 Small](part-03-model-families/14-inkling-hy4/README.md#inkling-2-small)

### [15. Looped Transformers](part-03-model-families/15-looped-transformers/README.md)

- [15.1 Investigation I: Address one visit](part-03-model-families/15-looped-transformers/README.md#investigation-i-address-one-visit)
- [15.2 The same breakpoint fires again](part-03-model-families/15-looped-transformers/README.md#the-same-breakpoint-fires-again)
- [15.3 Inkling 2 Mini: the core restarts](part-03-model-families/15-looped-transformers/README.md#inkling-2-mini-the-core-restarts)
- [15.4 Nanbeige: two passes and 44 executions](part-03-model-families/15-looped-transformers/README.md#nanbeige-two-passes-and-44-executions)
- [15.5 Ouro: a gate and 192 executions](part-03-model-families/15-looped-transformers/README.md#ouro-a-gate-and-192-executions)
- [15.6 Loop seams, pooling and cross-pass cosine](part-03-model-families/15-looped-transformers/README.md#loop-seams-pooling-and-cross-pass-cosine)
- [15.7 Independently reconstruct a cross-pass read](part-03-model-families/15-looped-transformers/README.md#independently-reconstruct-a-cross-pass-read)
- [15.8 Per-visit interventions and weight patches](part-03-model-families/15-looped-transformers/README.md#per-visit-interventions-and-weight-patches)
- [15.9 Investigation II: Follow the change](part-03-model-families/15-looped-transformers/README.md#investigation-ii-follow-the-change)
- [15.10 Which instruction reads the score?](part-03-model-families/15-looped-transformers/README.md#which-instruction-reads-the-score)
- [15.11 When Better Detection Fails to Improve the Outcome](part-03-model-families/15-looped-transformers/README.md#when-better-detection-fails-to-improve-the-outcome)
- [15.12 Refusal recovery across loops](part-03-model-families/15-looped-transformers/README.md#refusal-recovery-across-loops)
- [15.13 When does an exit actually save work?](part-03-model-families/15-looped-transformers/README.md#when-does-an-exit-actually-save-work)

[How Simon Veitner traced a read back to its writers](part-03-model-families/15-looped-transformers/README.md#how-simon-veitner-traced-a-read-back-to-its-writers) · [Exchange one row at the restart](part-03-model-families/15-looped-transformers/README.md#exchange-one-row-at-the-restart) · [The same register on Nanbeige and Ouro](part-03-model-families/15-looped-transformers/README.md#the-same-register-on-nanbeige-and-ouro)

### [16. Nanbeige: Shared Weights, Separate Caches](part-03-model-families/16-nanbeige/README.md)

- [16.1 Reconstruct the double pass and inter-loop norm](part-03-model-families/16-nanbeige/README.md#161-reconstruct-the-double-pass-and-inter-loop-norm)
- [16.2 Trace a physical layer to two KV slots](part-03-model-families/16-nanbeige/README.md#162-trace-a-physical-layer-to-two-kv-slots)
- [16.3 Distinguish pass asymmetry from a pooling artifact](part-03-model-families/16-nanbeige/README.md#163-distinguish-pass-asymmetry-from-a-pooling-artifact)
- [16.4 What the normalization changes](part-03-model-families/16-nanbeige/README.md#164-what-the-normalization-changes)

### [17. ByteDance Ouro: A Gate That Never Exits Early](part-03-model-families/17-ouro/README.md)

- [17.1 Four passes over 48 shared layers](part-03-model-families/17-ouro/README.md#171-four-passes-over-48-shared-layers)
- [17.2 Predicted depth versus executed work](part-03-model-families/17-ouro/README.md#172-predicted-depth-versus-executed-work)
- [17.3 What a prefill distribution cannot tell us about decode](part-03-model-families/17-ouro/README.md#173-what-a-prefill-distribution-cannot-tell-us-about-decode)
- [17.4 A self-copy that changed the row](part-03-model-families/17-ouro/README.md#174-a-self-copy-that-changed-the-row)

### [18. Tencent Hy4: Identity Hyper-Connections](part-03-model-families/18-hy4/README.md)

- [18.1 Immediate merges, pipeline transport and last-axis operations](part-03-model-families/18-hy4/README.md#181-immediate-merges-pipeline-transport-and-last-axis-operations)
- [18.2 MLA writers and the missing linear-attention target](part-03-model-families/18-hy4/README.md#182-mla-writers-and-the-missing-linear-attention-target)
- [18.3 Termination repair versus task transfer](part-03-model-families/18-hy4/README.md#183-termination-repair-versus-task-transfer)

### [19. Kimi K3: Latent Experts Across Devices](part-03-model-families/19-kimi-k3/README.md)

- [19.1 Two attention schedules, one global layer index](part-03-model-families/19-kimi-k3/README.md#two-attention-schedules-one-global-layer-index)
- [19.2 Follow the token through a routed FFN](part-03-model-families/19-kimi-k3/README.md#follow-the-token-through-a-routed-ffn)
- [19.3 The row a stage actually sends](part-03-model-families/19-kimi-k3/README.md#the-row-a-stage-actually-sends)
- [19.4 When the distributed engine stops making progress](part-03-model-families/19-kimi-k3/README.md#when-the-distributed-engine-stops-making-progress)

### [20. NVIDIA Nemotron: Hybrid State](part-03-model-families/20-nemotron/README.md)

- [20.1 Take the schedule from the checkpoint](part-03-model-families/20-nemotron/README.md#take-the-schedule-from-the-checkpoint)
- [20.2 Three state domains](part-03-model-families/20-nemotron/README.md#three-state-domains)
- [20.3 Fused add-and-norm and residual write-back](part-03-model-families/20-nemotron/README.md#fused-add-and-norm-and-residual-write-back)
- [20.4 Dominant channels, termination and the draft that didn't run](part-03-model-families/20-nemotron/README.md#dominant-channels-termination-and-the-draft-that-didnt-run)

### [21. Mistral NemoChonk: Learned Reads](part-03-model-families/21-nemochonk/README.md)

- [21.1 Count sublayers, decoder blocks and hyperstreams independently](part-03-model-families/21-nemochonk/README.md#211-count-sublayers-decoder-blocks-and-hyperstreams-independently)
- [21.2 Trace mixer and shortcut reads before normalization](part-03-model-families/21-nemochonk/README.md#212-trace-mixer-and-shortcut-reads-before-normalization)
- [21.3 Quantized consumers, coverage and the limits of a package comparison](part-03-model-families/21-nemochonk/README.md#213-quantized-consumers-coverage-and-the-limits-of-a-package-comparison)

### [22. Meta Muse Glimmer: A Completed Residual](part-03-model-families/22-muse-glimmer/README.md)

- [22.1 Sliding and full attention in the 1.5 text stack](part-03-model-families/22-muse-glimmer/README.md#221-sliding-and-full-attention-in-the-15-text-stack)
- [22.2 Inspect the two skip additions and the saved MLP base](part-03-model-families/22-muse-glimmer/README.md#222-inspect-the-two-skip-additions-and-the-saved-mlp-base)
- [22.3 Stop tokens, repetition, and why the original 30B baseline is separate](part-03-model-families/22-muse-glimmer/README.md#223-stop-tokens-repetition-and-why-the-original-30b-baseline-is-separate)
- [22.4 A second reader on one RTX 5090](part-03-model-families/22-muse-glimmer/README.md#224-a-second-reader-on-one-rtx-5090)
- [22.5 Fitting a million tokens on a consumer GPU](part-03-model-families/22-muse-glimmer/README.md#225-fitting-a-million-tokens-on-a-consumer-gpu)

### [23. Llama 3.3: Reading a Trained Adapter](part-03-model-families/23-llama/README.md)

- [23.1 Derive grouped-query geometry from a 70B checkpoint](part-03-model-families/23-llama/README.md#231-derive-grouped-query-geometry-from-a-70b-checkpoint)
- [23.2 Inspect two competition LoRA manifests and seven target modules](part-03-model-families/23-llama/README.md#232-inspect-two-competition-lora-manifests-and-seven-target-modules)
- [23.3 Separate adapter rank, runtime rank and training provenance](part-03-model-families/23-llama/README.md#233-separate-adapter-rank-runtime-rank-and-training-provenance)

### [24. GPT-OSS: Reconstructing a Sparse Decoder](part-03-model-families/24-gpt-oss/README.md)

- [24.1 Alternating attention windows and cache accounting](part-03-model-families/24-gpt-oss/README.md#241-alternating-attention-windows-and-cache-accounting)
- [24.2 Four routed experts per token versus 32 resident experts](part-03-model-families/24-gpt-oss/README.md#242-four-routed-experts-per-token-versus-32-resident-experts)
- [24.3 What a training card without weights cannot establish](part-03-model-families/24-gpt-oss/README.md#243-what-a-training-card-without-weights-cannot-establish)

## Part IV — Behavioral Validation

### [25. Scoring Behavior](part-04-behavioral-validation/25-scoring-behavior/README.md)

- [25.1 What did the reply actually do?](part-04-behavioral-validation/25-scoring-behavior/README.md#what-did-the-reply-actually-do)
- [25.2 Five replies before scoring](part-04-behavioral-validation/25-scoring-behavior/README.md#five-replies-before-scoring)
- [25.3 Separate a trait from an outcome](part-04-behavioral-validation/25-scoring-behavior/README.md#separate-a-trait-from-an-outcome)
- [25.4 Follow the branch in `classify`](part-04-behavioral-validation/25-scoring-behavior/README.md#follow-the-branch-in-classify)
- [25.5 A flag asks someone to read the answer](part-04-behavioral-validation/25-scoring-behavior/README.md#a-flag-asks-someone-to-read-the-answer)
- [25.6 First split the channels](part-04-behavioral-validation/25-scoring-behavior/README.md#first-split-the-channels)
- [25.7 Read the joint outcomes, not just the columns](part-04-behavioral-validation/25-scoring-behavior/README.md#read-the-joint-outcomes-not-just-the-columns)
- [25.8 A calmer reply is not a learning result](part-04-behavioral-validation/25-scoring-behavior/README.md#a-calmer-reply-is-not-a-learning-result)

### [26. Capability and Fidelity](part-04-behavioral-validation/26-capability-and-fidelity/README.md)

- [26.1 A benchmark score belongs to a protocol](part-04-behavioral-validation/26-capability-and-fidelity/README.md#a-benchmark-score-belongs-to-a-protocol)
- [26.2 Four readings often called KL](part-04-behavioral-validation/26-capability-and-fidelity/README.md#four-readings-often-called-kl)
- [26.3 Stop probability, stop IDs and the server](part-04-behavioral-validation/26-capability-and-fidelity/README.md#stop-probability-stop-ids-and-the-server)
- [26.4 Which version must the candidate beat?](part-04-behavioral-validation/26-capability-and-fidelity/README.md#which-version-must-the-candidate-beat)
- [26.5 What a fidelity gate must keep separate](part-04-behavioral-validation/26-capability-and-fidelity/README.md#what-a-fidelity-gate-must-keep-separate)

[What did the kernel actually pass?](part-04-behavioral-validation/26-capability-and-fidelity/README.md#what-did-the-kernel-actually-pass) · [What the net score hides](part-04-behavioral-validation/26-capability-and-fidelity/README.md#what-the-net-score-hides)

### [27. Tool Calling and Speculative Decoding](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md)

- [27.1 A turn ends at a different boundary from a token](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#a-turn-ends-at-a-different-boundary-from-a-token)
- [27.2 Set an absolute task gate before comparing arms](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#set-an-absolute-task-gate-before-comparing-arms)
- [27.3 What the target actually verifies](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#what-the-target-actually-verifies)
- [27.4 Acceptance, speed and state fidelity](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#acceptance-speed-and-state-fidelity)
- [27.5 Reconstruct the production step under load](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#reconstruct-the-production-step-under-load)

[What did the rejected tokens cost?](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#what-did-the-rejected-tokens-cost) · [When the workload changes the sign](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#when-the-workload-changes-the-sign)

### [28. Domain Transfer and Closed Services](part-04-behavioral-validation/28-domain-transfer-closed-services/README.md)

- [28.1 Transfer is a claim about a second population](part-04-behavioral-validation/28-domain-transfer-closed-services/README.md#transfer-is-a-claim-about-a-second-population)
- [28.2 Country labels are paired stimuli, not population estimates](part-04-behavioral-validation/28-domain-transfer-closed-services/README.md#country-labels-are-paired-stimuli-not-population-estimates)
- [28.3 The survey without the probe](part-04-behavioral-validation/28-domain-transfer-closed-services/README.md#the-survey-without-the-probe)
- [28.4 Observe the service; withhold the architecture claim](part-04-behavioral-validation/28-domain-transfer-closed-services/README.md#observe-the-service-withhold-the-architecture-claim)

## Part V — Failure Analysis

### [29. When the Direction Is Wrong](part-05-failure-analysis/29-when-direction-is-wrong/README.md)

- [29.1 Which breakpoint comes next?](part-05-failure-analysis/29-when-direction-is-wrong/README.md#which-breakpoint-comes-next)
- [29.2 Read a branch without forcing the decision](part-05-failure-analysis/29-when-direction-is-wrong/README.md#read-a-branch-without-forcing-the-decision)
- [29.3 Denoise the representation, then recheck the effect](part-05-failure-analysis/29-when-direction-is-wrong/README.md#denoise-the-representation-then-recheck-the-effect)
- [29.4 The measured read may be disposable](part-05-failure-analysis/29-when-direction-is-wrong/README.md#the-measured-read-may-be-disposable)
- [29.5 Exercises: locate the lost effect](part-05-failure-analysis/29-when-direction-is-wrong/README.md#exercises-locate-the-lost-effect)
- [29.6 Solutions to the direction exercises](part-05-failure-analysis/29-when-direction-is-wrong/README.md#solutions-to-the-direction-exercises)

### [30. When Instrumentation Lies](part-05-failure-analysis/30-when-instrumentation-lies/README.md)

- [30.1 Match the dump to independent request metadata](part-05-failure-analysis/30-when-instrumentation-lies/README.md#match-the-dump-to-independent-request-metadata)
- [30.2 When the writer overwrites the evidence](part-05-failure-analysis/30-when-instrumentation-lies/README.md#when-the-writer-overwrites-the-evidence)
- [30.3 A prefix hit changes the observation surface](part-05-failure-analysis/30-when-instrumentation-lies/README.md#a-prefix-hit-changes-the-observation-surface)
- [30.4 Cached code and warm services have identities](part-05-failure-analysis/30-when-instrumentation-lies/README.md#cached-code-and-warm-services-have-identities)
- [30.5 A passing run that looked hung](part-05-failure-analysis/30-when-instrumentation-lies/README.md#a-passing-run-that-looked-hung)
- [30.6 Correct output, missing work](part-05-failure-analysis/30-when-instrumentation-lies/README.md#correct-output-missing-work)
- [30.7 A scorer can become the broken instrument](part-05-failure-analysis/30-when-instrumentation-lies/README.md#a-scorer-can-become-the-broken-instrument)
- [30.8 Exercises: rescue only the observations you have](part-05-failure-analysis/30-when-instrumentation-lies/README.md#exercises-rescue-only-the-observations-you-have)
- [30.9 Solutions to the instrumentation exercises](part-05-failure-analysis/30-when-instrumentation-lies/README.md#solutions-to-the-instrumentation-exercises)

### [31. When Serving Changes the Result](part-05-failure-analysis/31-when-serving-changes-result/README.md)

- [31.1 Recreate the request, not just the prompt text](part-05-failure-analysis/31-when-serving-changes-result/README.md#recreate-the-request-not-just-the-prompt-text)
- [31.2 The worker that stops is not necessarily the worker that failed](part-05-failure-analysis/31-when-serving-changes-result/README.md#the-worker-that-stops-is-not-necessarily-the-worker-that-failed)
- [31.3 Compare the cost of the same operation](part-05-failure-analysis/31-when-serving-changes-result/README.md#compare-the-cost-of-the-same-operation)
- [31.4 Reproduce the arm the operator can actually run](part-05-failure-analysis/31-when-serving-changes-result/README.md#reproduce-the-arm-the-operator-can-actually-run)
- [31.5 Exercises: find the boundary that changed](part-05-failure-analysis/31-when-serving-changes-result/README.md#exercises-find-the-boundary-that-changed)
- [31.6 Solutions to the serving exercises](part-05-failure-analysis/31-when-serving-changes-result/README.md#solutions-to-the-serving-exercises)

[Where the missing requests went](part-05-failure-analysis/31-when-serving-changes-result/README.md#where-the-missing-requests-went) · [Would a 90-second deadline hold?](part-05-failure-analysis/31-when-serving-changes-result/README.md#would-a-90-second-deadline-hold)

## Part VI — GLP and Activation-Space Programming

I designed GLP so a second engine could implement the same intervention.
Follow one record from its byte offset to the next read, then test what
a second request inherits.

### [32. GGUF and Model-Artifact Formats](part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md)

- [32.1 Before the tensor directory: GGML, GGMF and GGJT](part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md#before-the-tensor-directory-ggml-ggmf-and-ggjt)
- [32.2 From `GGUF` to a byte span](part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md#from-gguf-to-a-byte-span)
- [32.3 A type number does not name a hardware instruction](part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md#a-type-number-does-not-name-a-hardware-instruction)
- [32.4 SafeTensors, shard manifests and PyTorch interchange](part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md#safetensors-shard-manifests-and-pytorch-interchange)
- [32.5 The checkpoint as a source for a serving image](part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md#the-checkpoint-as-a-source-for-a-serving-image)
- [32.6 A control-vector file is another consumer](part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md#a-control-vector-file-is-another-consumer)
- [32.7 Exercise: land on the second tensor without a model](part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md#exercise-land-on-the-second-tensor-without-a-model)

### [33. The GLP File Format](part-06-formats-integration-runbooks/33-glp-file-format/README.md)

- [33.1 Why I designed GLP](part-06-formats-integration-runbooks/33-glp-file-format/README.md#why-i-designed-glp)
- [33.2 What the file can describe](part-06-formats-integration-runbooks/33-glp-file-format/README.md#what-the-file-can-describe)
- [33.3 One container, three version fields](part-06-formats-integration-runbooks/33-glp-file-format/README.md#one-container-three-version-fields)
- [33.4 Walk one record from bytes to the next reader](part-06-formats-integration-runbooks/33-glp-file-format/README.md#walk-one-record-from-bytes-to-the-next-reader)
- [33.5 Which operation consumes `direction.3`?](part-06-formats-integration-runbooks/33-glp-file-format/README.md#which-operation-consumes-direction3)
- [33.6 v4: decide the half-space, then decide the streams](part-06-formats-integration-runbooks/33-glp-file-format/README.md#v4-decide-the-half-space-then-decide-the-streams)
- [33.7 v4: the reader and writer can point in different directions](part-06-formats-integration-runbooks/33-glp-file-format/README.md#v4-the-reader-and-writer-can-point-in-different-directions)
- [33.8 Same payload, different cached prefix](part-06-formats-integration-runbooks/33-glp-file-format/README.md#same-payload-different-cached-prefix)
- [33.9 The loader's last success is the adapter's first check](part-06-formats-integration-runbooks/33-glp-file-format/README.md#the-loaders-last-success-is-the-adapters-first-check)
- [33.10 A numerical parity test that can fail for the right reason](part-06-formats-integration-runbooks/33-glp-file-format/README.md#a-numerical-parity-test-that-can-fail-for-the-right-reason)

[Who writes a GLP file?](part-06-formats-integration-runbooks/33-glp-file-format/README.md#who-writes-a-glp-file) · [Two auditors, one file](part-06-formats-integration-runbooks/33-glp-file-format/README.md#two-auditors-one-file)

### [34. Runtime Integrations](part-06-formats-integration-runbooks/34-runtime-integrations/README.md)

- [34.1 vLLM and SGLang](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#341-vllm-and-sglang)
- [34.2 Native readers and device dispatch](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#342-native-readers-and-device-dispatch)
- [34.3 Splash, Basalt and the limits of a port](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#343-splash-basalt-and-the-limits-of-a-port)
- [34.4 Hyperflare and compressed KV](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#344-hyperflare-and-compressed-kv)
- [34.5 DS4, llama.cpp, WebAssembly and ONNX](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#345-ds4-llamacpp-webassembly-and-onnx)
- [34.6 Read the four consumers, then check replay](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#346-read-the-four-consumers-then-check-replay)

[DeepSeek V4.1 Flash: 0909, 1017 and 1214](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#three-flash-releases-five-source-snapshots) · [The server that could only observe](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#the-server-that-could-only-observe) · [Two requests for the same Muse prefix](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#two-requests-for-the-same-muse-prefix) · [CPU experiment: captured address or frozen value?](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#experiment-distinguish-a-frozen-value-from-a-stale-address)

### [35. Production Runbooks and Trust Boundaries](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md)

- [35.1 Read a new checkpoint without launching it](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#351-read-a-new-checkpoint-without-launching-it)
- [35.2 Capture, derive, export, and read the consumer back](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#352-capture-derive-export-and-read-the-consumer-back)
- [35.3 Compare numbers before choosing alpha and layer span](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#353-compare-numbers-before-choosing-alpha-and-layer-span)
- [35.4 Read text and protocol outcomes separately](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#354-read-text-and-protocol-outcomes-separately)
- [35.5 Publish the evidence for a release](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#355-publish-the-evidence-for-a-release)
- [35.6 Admit each deployment separately](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#356-admit-each-deployment-separately)
- [35.7 Separate artifact trust from request-state trust](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#357-separate-artifact-trust-from-request-state-trust)
- [35.8 Authorization, audit, and the safe state](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#358-authorization-audit-and-the-safe-state)

**[The Field Lab: Follow One Edit](LAB.md).** Train a small model on a CPU, trace a wrong label to a particular read and compare three policies on the same GLP file. [Hand the frozen files to an independent consumer](LAB.md#hand-the-files-to-a-second-reader), then [test the procedure on another family](LAB.md#reserve-a-different-family).

## Part VII — Post-Training and Compression

### [36. Post-Training: How Behavior Changes](part-07-post-training-compression/36-post-training/README.md)

- [36.1 Put a watchpoint on one weight](part-07-post-training-compression/36-post-training/README.md#put-a-watchpoint-on-one-weight)
- [36.2 Follow the label into supervised fine-tuning](part-07-post-training-compression/36-post-training/README.md#follow-the-label-into-supervised-fine-tuning)
- [36.3 Which policy produced the sample?](part-07-post-training-compression/36-post-training/README.md#which-policy-produced-the-sample)
- [36.4 What the verifier can tell you](part-07-post-training-compression/36-post-training/README.md#what-the-verifier-can-tell-you)
- [36.5 What the August record says](part-07-post-training-compression/36-post-training/README.md#what-the-august-record-says)
- [36.6 November: how much of the lead came from training?](part-07-post-training-compression/36-post-training/README.md#november-how-much-of-the-lead-came-from-training)
- [36.7 Would I keep the hook?](part-07-post-training-compression/36-post-training/README.md#would-i-keep-the-hook)
- [36.8 Read the checkpoint the way the service reads it](part-07-post-training-compression/36-post-training/README.md#read-the-checkpoint-the-way-the-service-reads-it)
- [36.9 A fingerprint is not a training record](part-07-post-training-compression/36-post-training/README.md#a-fingerprint-is-not-a-training-record)

### [37. REAP and One-Shot MoE Compression](part-07-post-training-compression/37-reap-moe-compression/README.md)

*Study design. No local pruning result is claimed.*

- [37.1 Break at the router, then follow the scatter](part-07-post-training-compression/37-reap-moe-compression/README.md#break-at-the-router-then-follow-the-scatter)
- [37.2 The saliency denominator](part-07-post-training-compression/37-reap-moe-compression/README.md#the-saliency-denominator)
- [37.3 Deleting an expert changes the dispatch table](part-07-post-training-compression/37-reap-moe-compression/README.md#deleting-an-expert-changes-the-dispatch-table)
- [37.4 The precision transition is a separate branch](part-07-post-training-compression/37-reap-moe-compression/README.md#the-precision-transition-is-a-separate-branch)
- [37.5 What survives the aggregate?](part-07-post-training-compression/37-reap-moe-compression/README.md#what-survives-the-aggregate)
- [37.6 The comparison I would accept before promotion](part-07-post-training-compression/37-reap-moe-compression/README.md#the-comparison-i-would-accept-before-promotion)

## [Epilogue — When the Next Token Moves a Robot](EPILOGUE.md)

NVIDIA SuperSONIC: reconstruct the interfaces between goal selection, motion
planning and whole-body control, then examine what broke when the controller
changed. External case study, independent of the Weightless experiments.

## Appendices

### [A. Architecture Reference Tables](appendices/a-architecture-reference/README.md)

- [A.1 DeepSeek, Qwen and GLM text backbones](appendices/a-architecture-reference/README.md#a1-deepseek-qwen-and-glm-text-backbones)
- [A.2 Gemma instruction-tuned text stacks and input branches](appendices/a-architecture-reference/README.md#a2-gemma-instruction-tuned-text-stacks-and-input-branches)
- [A.3 Inkling, repeated depth and other model families](appendices/a-architecture-reference/README.md#a3-inkling-repeated-depth-and-other-model-families)
- [A.4 Dispatched experts, reported counts and auxiliary paths](appendices/a-architecture-reference/README.md#a4-dispatched-experts-reported-counts-and-auxiliary-paths)
- [A.5 Checkpoint storage by package](appendices/a-architecture-reference/README.md#a5-checkpoint-storage-by-package)
- [A.6 Model hook points](appendices/a-architecture-reference/README.md#a6-model-hook-points)
- [A.7 KV cache and context limits](appendices/a-architecture-reference/README.md#a7-kv-cache-and-context-limits)
- [A.8 Three lookups that catch common mistakes](appendices/a-architecture-reference/README.md#three-lookups-that-catch-common-mistakes)

### [B. GLP Compatibility Matrix](appendices/b-glp-compatibility/README.md)

- [B.1 Version means two different things](appendices/b-glp-compatibility/README.md#version-means-two-different-things)
- [B.2 Runtime feature matrix](appendices/b-glp-compatibility/README.md#runtime-feature-matrix)
- [B.3 Migrate an artifact with a benign sentinel](appendices/b-glp-compatibility/README.md#migrate-an-artifact-with-a-benign-sentinel)

[Versions and operations](appendices/b-glp-compatibility/README.md#versions-and-operations) · [how to read the evidence](appendices/b-glp-compatibility/README.md#feature-key) · [Basis, multipliers and layer zero](appendices/b-glp-compatibility/README.md#basis-multipliers-and-layer-zero) · [Streams, probes, biases and ReLU](appendices/b-glp-compatibility/README.md#streams-probes-biases-and-relu) · [Request switching, KV isolation and CUDA graphs](appendices/b-glp-compatibility/README.md#request-switching-kv-isolation-and-cuda-graphs) · [Generators](appendices/b-glp-compatibility/README.md#generators)

### [C. Contrast and Evaluation Suites](appendices/c-contrast-evaluation-suites/README.md)

- [C.1 How the outcome labels line up](appendices/c-contrast-evaluation-suites/README.md#how-the-outcome-labels-line-up)
- [C.2 What this suite answers](appendices/c-contrast-evaluation-suites/README.md#what-this-suite-answers)
- [C.3 What changed in the contrast?](appendices/c-contrast-evaluation-suites/README.md#what-changed-in-the-contrast)
- [C.4 Freeze the protocol as part of the suite](appendices/c-contrast-evaluation-suites/README.md#freeze-the-protocol-as-part-of-the-suite)
- [C.5 Score the reply and the run separately](appendices/c-contrast-evaluation-suites/README.md#score-the-reply-and-the-run-separately)
- [C.6 How much can 32 questions tell you?](appendices/c-contrast-evaluation-suites/README.md#how-much-can-32-questions-tell-you)
- [C.7 Reconstruct a matched result](appendices/c-contrast-evaluation-suites/README.md#reconstruct-a-matched-result)

### [D. Artifact and Result Catalog](appendices/d-artifact-result-catalog/README.md)

- [D.1 Four receipts, three joins](appendices/d-artifact-result-catalog/README.md#d1-four-receipts-three-joins)
- [D.2 Published files](appendices/d-artifact-result-catalog/README.md#d2-published-files)
- [D.3 Runtime configurations and results](appendices/d-artifact-result-catalog/README.md#d3-runtime-configurations-and-results)
- [D.4 Three fast lookups](appendices/d-artifact-result-catalog/README.md#d4-three-fast-lookups)
- [D.5 Which 1214 file ran?](appendices/d-artifact-result-catalog/README.md#d5-which-1214-file-ran)
- [D.6 Qwen hedging](appendices/d-artifact-result-catalog/README.md#d6-qwen-hedging)
- [D.7 NemoChonk Nano](appendices/d-artifact-result-catalog/README.md#d7-nemochonk-nano)
- [D.8 Muse Glimmer](appendices/d-artifact-result-catalog/README.md#d8-muse-glimmer)

[D.3 Runtime configurations](appendices/d-artifact-result-catalog/README.md#which-computation-ran) · [results by experiment](appendices/d-artifact-result-catalog/README.md#which-results-survived-review)

### [E. Diagnostic Lookup at the Breakpoint](appendices/e-glossary/README.md)

- [E.1 Find the next observation](appendices/e-glossary/README.md#find-the-next-observation)
- [E.2 The detector changes its mind](appendices/e-glossary/README.md#the-detector-changes-its-mind)
- [E.3 The decoder returns two tensors](appendices/e-glossary/README.md#the-decoder-returns-two-tensors)
- [E.4 The same breakpoint fires again](appendices/e-glossary/README.md#the-same-breakpoint-fires-again)
- [E.5 The configuration matches but the answer changes](appendices/e-glossary/README.md#the-configuration-matches-but-the-answer-changes)
- [E.6 The file loads but the answer stays the same](appendices/e-glossary/README.md#the-file-loads-but-the-answer-stays-the-same)
- [E.7 The output changes at zero](appendices/e-glossary/README.md#the-output-changes-at-zero)
- [E.8 The score looks unchanged](appendices/e-glossary/README.md#the-score-looks-unchanged)
- [E.9 The queue slows more than the token rate](appendices/e-glossary/README.md#the-queue-slows-more-than-the-token-rate)
- [E.10 The model says no and then answers](appendices/e-glossary/README.md#the-model-says-no-and-then-answers)

<!-- publishing instructions -->

## Contributing

See the [contribution guide](https://github.com/msuiche/book.weightle.ss/blob/main/CONTRIBUTING.md)
for corrections, figures and experimental results. The [book license](https://github.com/msuiche/book.weightle.ss/blob/main/LICENSE)
is CC BY-NC-SA 4.0, excluding Dark Jensen’s foreword and third-party material.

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

Run `uv run tools/build_epub.py` with Pandoc 3.9.0.2 to generate
`Model-Internals.epub` before preview or export. Both readers offer a
[direct EPUB download](https://book.weightle.ss/Model-Internals.epub)
when the file is present. The publication workflow builds it afresh from
the same revision as the website.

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

The `print-1` and `print-1-corrected` tags identify the 410- and 412-page
proofs. `print-1-hardcover` identifies the published color hardcover.
Their QR codes resolve to `read.html#<12-character-revision>`. Each link
downloads a separate ZIP from `lib/` so readers only fetch the examples
for the revision they choose.
For local previews, run `python3 -B tools/examples.py /path/to/print-1.zip`
in the tagged checkout. Set `BOOK_PRINT_ARCHIVE` to the ZIP path or a
path-separated list of ZIPs when generating `read.html` in the newer
checkout. `SOURCES.tsv` maps readings to their
sources. Check extracted files with `shasum -a 256 -c SHA256SUMS`.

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
