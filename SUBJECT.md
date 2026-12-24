# Subject Index

Follow a subentry to the discussion. For a failure you can see but cannot yet name, start in [Appendix E](appendices/e-glossary/README.md).

## A

**Activation-space programming (ASP).** [program and address](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#weight-space-and-activation-space-programming); [interchange](part-06-formats-integration-runbooks/33-glp-file-format/README.md#why-i-designed-glp); [cost](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#the-runtime-cost-of-activation-space-programming); [training alternative](part-07-post-training-compression/36-post-training/README.md#would-i-keep-the-hook).

**Activations.** [completed sums](part-01-foundations/02-residual-stream-and-writers/README.md#a-completed-sum); [large coordinates](part-03-model-families/13-gemma-nemotron/README.md#massive-activations-and-layer-gaps); [screening](part-02-control-geometry/06-what-probe-can-prove/README.md#screen-the-rows-before-fitting-the-direction).

**Adapters.** [LoRA manifests](part-03-model-families/23-llama/README.md#232-inspect-two-competition-lora-manifests-and-seven-target-modules); [runtime binding](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#346-read-the-four-consumers-then-check-replay).

**Alignment, file offsets.** [GGUF](part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md#from-gguf-to-a-byte-span); [SafeTensors](part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md#safetensors-shard-manifests-and-pytorch-interchange).

**Alpha, intervention strength.** [overshoot](part-02-control-geometry/08-dose-and-coverage/README.md#what-the-coefficient-changes); [relative dose](part-02-control-geometry/08-dose-and-coverage/README.md#dose-is-a-measurement-on-named-rows); [prefix reuse](part-06-formats-integration-runbooks/33-glp-file-format/README.md#same-payload-different-cached-prefix).

**Architecture map.** [start from the symptom](MAP.md#pick-the-first-unexplained-value); [model hook index](appendices/a-architecture-reference/README.md#a6-model-hook-points).

**Attention.** [output projection](part-01-foundations/02-residual-stream-and-writers/README.md#attention-is-a-writer); [sinks and windows](part-03-model-families/24-gpt-oss/README.md#241-alternating-attention-windows-and-cache-accounting); [recurrent and latent state](part-03-model-families/19-kimi-k3/README.md#two-attention-schedules-one-global-layer-index).

**Authorization.** [task boundaries](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#a-turn-ends-at-a-different-boundary-from-a-token); [revocation](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#358-authorization-audit-and-the-safe-state); [physical effects](EPILOGUE.md).

## B

**Batching.** [row ownership](part-01-foundations/03-measurement-without-distortion/README.md#give-each-row-a-position-and-an-owner); [mixed strengths](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#two-requests-for-the-same-muse-prefix); [throughput](part-05-failure-analysis/31-when-serving-changes-result/README.md#where-the-missing-requests-went).

**Bias, affine.** [clamping](part-06-formats-integration-runbooks/33-glp-file-format/README.md#v4-decide-the-half-space-then-decide-the-streams); [cross-mode fit](part-03-model-families/10-deepseek-v4-v41/README.md#four-streams-at-one-breakpoint).

**BPE (byte pair encoding).** [merges and token boundaries](part-01-foundations/01-checkpoint-anatomy/README.md#why-two-tokenizers-can-split-the-same-text-differently).

## C

**Cache identity.** [visits](part-03-model-families/16-nanbeige/README.md#162-trace-a-physical-layer-to-two-kv-slots); [keys](part-06-formats-integration-runbooks/33-glp-file-format/README.md#same-payload-different-cached-prefix); [partial restore](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#344-hyperflare-and-compressed-kv); [trust boundaries](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#357-separate-artifact-trust-from-request-state-trust).

**Capture.** [wrong position](part-01-foundations/03-measurement-without-distortion/README.md#a-valid-dump-with-the-wrong-last-token); [overwritten buffers](part-05-failure-analysis/30-when-instrumentation-lies/README.md#when-the-writer-overwrites-the-evidence); [missing rows](part-05-failure-analysis/30-when-instrumentation-lies/README.md#a-prefix-hit-changes-the-observation-surface).

**Checkpoint.** [discovery](part-01-foundations/01-checkpoint-anatomy/README.md#find-the-decoder-in-the-checkpoint); [repacking](part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md#the-checkpoint-as-a-source-for-a-serving-image); [inspection](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#351-read-a-new-checkpoint-without-launching-it).

**Closed services.** [inference limits](part-04-behavioral-validation/28-domain-transfer-closed-services/README.md#observe-the-service-withhold-the-architecture-claim); [human behavior](part-04-behavioral-validation/28-domain-transfer-closed-services/README.md#the-survey-without-the-probe).

**Compression.** [KV state](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#344-hyperflare-and-compressed-kv); [expert pruning](part-07-post-training-compression/37-reap-moe-compression/README.md#the-saliency-denominator); [precision changes](part-07-post-training-compression/37-reap-moe-compression/README.md#the-precision-transition-is-a-separate-branch).

**Contrast design.** [confounds](part-02-control-geometry/05-contrast-design/README.md#start-broad-enough-to-expose-the-shortcut); [held-out units](part-02-control-geometry/05-contrast-design/README.md#keep-the-held-out-unit-intact); [suite design](appendices/c-contrast-evaluation-suites/README.md#what-changed-in-the-contrast); [local fit](LAB.md#contrast).

**Control experiments.** [zero strength](part-03-model-families/10-deepseek-v4-v41/README.md#the-file-that-failed-at-zero); [self-copy](part-03-model-families/17-ouro/README.md#174-a-self-copy-that-changed-the-row); [teardown](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#qualify-the-transition-back-to-stock).

**CUDA graphs.** [capture](part-01-foundations/03-measurement-without-distortion/README.md#capture-an-operation-not-a-python-callback); [replay](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#experiment-distinguish-a-frozen-value-from-a-stale-address); [runtime support](appendices/b-glp-compatibility/README.md#request-switching-kv-isolation-and-cuda-graphs).

## D

**Decode.** [from the selected token to the next call](part-01-foundations/01-checkpoint-anatomy/README.md#run-the-two-routes-to-position-three); [cached invocation](part-02-control-geometry/07-hook-sites/README.md#follow-a-gpt-2-block-into-layernorm).

**DeepSeek.** [releases](part-03-model-families/10-deepseek-v4-v41/README.md#which-flash-did-you-load); [0731](part-03-model-families/10-deepseek-v4-v41/README.md#the-pending-write); [V4.1](part-03-model-families/10-deepseek-v4-v41/README.md#the-fold-and-its-companion); [1214 evidence](appendices/d-artifact-result-catalog/README.md#d5-which-1214-file-ran).

**Diagnostic lookup.** [find the next observation](appendices/e-glossary/README.md#find-the-next-observation); [decision tree](part-05-failure-analysis/29-when-direction-is-wrong/README.md#which-breakpoint-comes-next).

**Direction.** [estimation](part-01-foundations/04-direction-as-object/README.md#estimate-a-direction-before-assigning-it-a-meaning); [rank](part-01-foundations/04-direction-as-object/README.md#rank-and-displacement); [misidentification](part-05-failure-analysis/29-when-direction-is-wrong/README.md#read-a-branch-without-forcing-the-decision).

**Distributed inference.** [stage boundary](part-03-model-families/19-kimi-k3/README.md#the-row-a-stage-actually-sends); [stalls](part-03-model-families/19-kimi-k3/README.md#when-the-distributed-engine-stops-making-progress); [fault location](part-05-failure-analysis/31-when-serving-changes-result/README.md#the-worker-that-stops-is-not-necessarily-the-worker-that-failed).

**Dose.** [coverage](part-02-control-geometry/08-dose-and-coverage/README.md#isolate-a-span-without-moving-the-hook); [sensitivity](part-03-model-families/14-inkling-hy4/README.md#inkling-small-a-narrow-dose-window).

## E

**EOS (end of sequence).** [stop probabilities and IDs](part-04-behavioral-validation/26-capability-and-fidelity/README.md#stop-probability-stop-ids-and-the-server); [length versus completion](part-04-behavioral-validation/25-scoring-behavior/README.md#first-split-the-channels).

**Evaluation.** [delivery](part-04-behavioral-validation/25-scoring-behavior/README.md#what-did-the-reply-actually-do); [paired flips](part-04-behavioral-validation/26-capability-and-fidelity/README.md#what-the-net-score-hides); [uncertainty](appendices/c-contrast-evaluation-suites/README.md#how-much-can-32-questions-tell-you); [reconstruction](appendices/c-contrast-evaluation-suites/README.md#reconstruct-a-matched-result).

**Experts, mixture of.** [routing](part-01-foundations/02-residual-stream-and-writers/README.md#dispatch-is-data-dependent); [resident weights](part-03-model-families/24-gpt-oss/README.md#242-four-routed-experts-per-token-versus-32-resident-experts); [latent experts](part-03-model-families/19-kimi-k3/README.md#follow-the-token-through-a-routed-ffn); [rerouting](part-07-post-training-compression/37-reap-moe-compression/README.md#deleting-an-expert-changes-the-dispatch-table).

## F

**Field lab.** [setup](LAB.md#checkpoint); [consumer](LAB.md#hook); [GLP round trip](LAB.md#artifact); [decision](LAB.md#release).

**File identity.** [provenance](appendices/d-artifact-result-catalog/README.md#d1-four-receipts-three-joins); [digest rules](part-06-formats-integration-runbooks/33-glp-file-format/README.md#two-auditors-one-file); [release evidence](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#355-publish-the-evidence-for-a-release).

**Fusion.** [lost intermediate](part-01-foundations/03-measurement-without-distortion/README.md#the-missing-tensor-in-a-fused-kernel); [write-back](part-02-control-geometry/07-hook-sites/README.md#fused-add-and-norm-write-back); [rounding](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#what-does-a-printed-zero-hide).

## G

**Gate.** [four meanings](GLOSSARY.md#when-a-word-has-two-jobs); [selection versus displacement](part-03-model-families/15-looped-transformers/README.md#which-instruction-reads-the-score).

**Gemma.** [variants](part-03-model-families/13-gemma-nemotron/README.md#nine-checkpoints-several-ways-in); [inputs](part-03-model-families/13-gemma-nemotron/README.md#where-the-modalities-meet).

**GGUF.** [directory](part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md#from-gguf-to-a-byte-span); [encoding](part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md#a-type-number-does-not-name-a-hardware-instruction); [versions](part-06-formats-integration-runbooks/33-glp-file-format/README.md#one-container-three-version-fields).

**GLM.** [state](part-03-model-families/12-glm-kimi/README.md#which-state-crosses-the-boundary); [paired outcomes](part-03-model-families/12-glm-kimi/README.md#when-28-equals-28).

**GLP (GGUF Layer Projection).** [design](part-06-formats-integration-runbooks/33-glp-file-format/README.md#why-i-designed-glp); [generators](part-06-formats-integration-runbooks/33-glp-file-format/README.md#who-writes-a-glp-file); [binary layout](part-06-formats-integration-runbooks/33-glp-file-format/README.md#walk-one-record-from-bytes-to-the-next-reader); [layer IDs](part-06-formats-integration-runbooks/33-glp-file-format/README.md#which-operation-consumes-direction3); [compatibility](appendices/b-glp-compatibility/README.md#runtime-feature-matrix).

**GLP v4.** [stream conventions](part-06-formats-integration-runbooks/33-glp-file-format/README.md#v4-decide-the-half-space-then-decide-the-streams); [oblique read](part-06-formats-integration-runbooks/33-glp-file-format/README.md#v4-the-reader-and-writer-can-point-in-different-directions); [Hademarus candidate](part-03-model-families/10-deepseek-v4-v41/README.md#four-streams-at-one-breakpoint).

**GPT-2.** [install and remove hooks](part-02-control-geometry/07-hook-sites/README.md#follow-a-gpt-2-block-into-layernorm); [diagnose an unfamiliar return](part-02-control-geometry/07-hook-sites/README.md#an-unfamiliar-return).

**GPT-OSS.** [attention](part-03-model-families/24-gpt-oss/README.md#241-alternating-attention-windows-and-cache-accounting); [provenance](part-03-model-families/24-gpt-oss/README.md#243-what-a-training-card-without-weights-cannot-establish).

**Grammar constraints.** [membership](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#membership-and-probability-mass); [enforcement](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#358-authorization-audit-and-the-safe-state).

## H

**Hedging.** [contrast](part-02-control-geometry/05-contrast-design/README.md#move-the-breakpoint-not-just-the-classifier); [agreement](part-05-failure-analysis/29-when-direction-is-wrong/README.md#did-less-hedging-turn-into-more-agreement).

**Hook sites.** [comparison](part-02-control-geometry/07-hook-sites/README.md#four-worked-hook-contracts); [checkpoint index](appendices/a-architecture-reference/README.md#a6-model-hook-points); [inactive edit](appendices/e-glossary/README.md#the-file-loads-but-the-answer-stays-the-same).

**Hyper-connections.** [DeepSeek](part-03-model-families/10-deepseek-v4-v41/README.md#the-fold-and-its-companion); [Hy4](part-03-model-families/18-hy4/README.md#181-immediate-merges-pipeline-transport-and-last-axis-operations); [Qwen](part-03-model-families/11-qwen/README.md#a-return-with-unfinished-work).

## I

**Inkling.** [MLP input](part-03-model-families/14-inkling-hy4/README.md#inkling-2-small); [Mini restart](part-03-model-families/15-looped-transformers/README.md#inkling-2-mini-the-core-restarts); [read geometry](part-03-model-families/15-looped-transformers/README.md#which-instruction-reads-the-score).

**Instrumentation.** [metadata](part-05-failure-analysis/30-when-instrumentation-lies/README.md#match-the-dump-to-independent-request-metadata); [apparent hang](part-05-failure-analysis/30-when-instrumentation-lies/README.md#a-passing-run-that-looked-hung); [grader failure](part-05-failure-analysis/30-when-instrumentation-lies/README.md#a-scorer-can-become-the-broken-instrument).

**Interchange.** [second GLP reader](LAB.md#hand-the-files-to-a-second-reader); [mixed requests in two engines](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#343-splash-basalt-and-the-limits-of-a-port).

## K

**Kimi K3.** [width](part-03-model-families/19-kimi-k3/README.md#follow-the-token-through-a-routed-ffn); [stage transport](part-03-model-families/19-kimi-k3/README.md#the-row-a-stage-actually-sends).

**KL divergence.** [adapter as reference distribution](part-03-model-families/18-hy4/README.md#183-termination-repair-versus-task-transfer); [choice of prefix and direction](part-04-behavioral-validation/26-capability-and-fidelity/README.md#four-readings-often-called-kl).

**KV cache.** [state](part-01-foundations/02-residual-stream-and-writers/README.md#what-survives-the-next-token); [budget](appendices/a-architecture-reference/README.md#a7-kv-cache-and-context-limits); [slot numbering](part-03-model-families/16-nanbeige/README.md#162-trace-a-physical-layer-to-two-kv-slots).

## L

**Layer numbering.** [offsets](part-01-foundations/04-direction-as-object/README.md#follow-the-index-through-two-tables); [visits](part-03-model-families/15-looped-transformers/README.md#the-same-breakpoint-fires-again); [selection](part-03-model-families/10-deepseek-v4-v41/README.md#which-layer-supplied-row-zero); [migration](appendices/b-glp-compatibility/README.md#migrate-an-artifact-with-a-benign-sentinel).

**Llama.** [head geometry](part-03-model-families/23-llama/README.md#231-derive-grouped-query-geometry-from-a-70b-checkpoint); [rank](part-03-model-families/23-llama/README.md#233-separate-adapter-rank-runtime-rank-and-training-provenance).

**LoRA.** [factorization](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#lora-is-an-additive-factorization); [inspection](part-03-model-families/23-llama/README.md#232-inspect-two-competition-lora-manifests-and-seven-target-modules).

**Looped transformers.** [schedules](part-03-model-families/15-looped-transformers/README.md#the-same-breakpoint-fires-again); [Nanbeige](part-03-model-families/16-nanbeige/README.md#162-trace-a-physical-layer-to-two-kv-slots); [Ouro](part-03-model-families/17-ouro/README.md#172-predicted-depth-versus-executed-work).

## M

**Memory.** [lifetimes](part-01-foundations/01-checkpoint-anatomy/README.md#three-inventories); [recurrent state](part-03-model-families/20-nemotron/README.md#three-state-domains); [long context](part-03-model-families/22-muse-glimmer/README.md#225-fitting-a-million-tokens-on-a-consumer-gpu).

**Muse Glimmer.** [residual](part-03-model-families/22-muse-glimmer/README.md#222-inspect-the-two-skip-additions-and-the-saved-mlp-base); [serving](part-03-model-families/22-muse-glimmer/README.md#224-a-second-reader-on-one-rtx-5090); [quality](appendices/c-contrast-evaluation-suites/README.md#reconstruct-a-matched-result).

## N

**NemoChonk.** [learned reads](part-03-model-families/21-nemochonk/README.md#212-trace-mixer-and-shortcut-reads-before-normalization); [delivery](part-02-control-geometry/06-what-probe-can-prove/README.md#geometry-passed-behavior-failed).

**Nemotron.** [schedule](part-03-model-families/20-nemotron/README.md#take-the-schedule-from-the-checkpoint); [residual](part-03-model-families/20-nemotron/README.md#fused-add-and-norm-and-residual-write-back).

**NNsight.** [intervention graphs and ASP](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#what-does-a-hook-give-me).

**Norm preservation.** [which projection identities survive rescaling?](part-06-formats-integration-runbooks/33-glp-file-format/README.md#what-if-the-adapter-restores-the-norm).

**Norms.** [skip path](part-01-foundations/02-residual-stream-and-writers/README.md#skip-paths-and-normalization); [loop seam](part-03-model-families/16-nanbeige/README.md#164-what-the-normalization-changes).

## P

**Performance.** [timing](part-01-foundations/03-measurement-without-distortion/README.md#which-tokens-did-the-clock-count); [projection overhead](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#the-runtime-cost-of-activation-space-programming); [deadline](part-05-failure-analysis/31-when-serving-changes-result/README.md#would-a-90-second-deadline-hold).

**Personality and tone.** [traits](part-02-control-geometry/05-contrast-design/README.md#persona-and-trait-vectors); [Wren](part-02-control-geometry/05-contrast-design/README.md#replies-as-a-contrast-wren); [learning](part-04-behavioral-validation/25-scoring-behavior/README.md#a-calmer-reply-is-not-a-learning-result).

**Post-training.** [gradient](part-07-post-training-compression/36-post-training/README.md#put-a-watchpoint-on-one-weight); [optimization](part-07-post-training-compression/36-post-training/README.md#which-policy-produced-the-sample); [attribution](part-07-post-training-compression/36-post-training/README.md#a-fingerprint-is-not-a-training-record).

**Prefill.** [first prediction](part-01-foundations/01-checkpoint-anatomy/README.md#establish-the-first-position); [prompt versus decode](part-01-foundations/03-measurement-without-distortion/README.md#prefill-and-decode-are-different-experiments).

**Probe.** [causality](part-01-foundations/04-direction-as-object/README.md#make-the-detector-and-the-model-disagree); [circularity](part-02-control-geometry/06-what-probe-can-prove/README.md#when-the-sensor-measures-the-actuator); [transfer](part-03-model-families/15-looped-transformers/README.md#when-better-detection-fails-to-improve-the-outcome).

**Projection.** [addition versus removal](part-01-foundations/04-direction-as-object/README.md#two-operations-that-fit-the-same-field); [equivalence](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#what-can-be-baked-into-one-writer); [composition](part-06-formats-integration-runbooks/33-glp-file-format/README.md#a-list-of-files-is-not-a-stack-of-projectors).

**PyTorch.** [scheduler and device trace](part-01-foundations/03-measurement-without-distortion/README.md#from-a-scheduler-row-to-a-replayed-kernel); [decoder exercise](part-02-control-geometry/07-hook-sites/README.md#follow-a-gpt-2-block-into-layernorm).

**pyvene.** [configuring a model intervention](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#what-does-a-hook-give-me).

## Q

**Quantization.** [rounding](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#the-grid-can-undo-an-exact-edit); [scales](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#a-recovered-direction-is-a-compatibility-claim); [compression](part-07-post-training-compression/37-reap-moe-compression/README.md#the-precision-transition-is-a-separate-branch).

**Qwen.** [Qwen4](part-03-model-families/11-qwen/README.md#qwen4-count-the-right-list); [browser implementations](part-03-model-families/11-qwen/README.md#the-browser-demo-changed-models).

## R

**Random controls.** [live axis versus a shuffled fit](part-01-foundations/03-measurement-without-distortion/README.md#put-the-controls-on-the-same-input); [displacement on the same rows](LAB.md#hook).

**Rank.** [workers versus independent axes](GLOSSARY.md#when-a-word-has-two-jobs); [low-rank edit](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#lora-is-an-additive-factorization).

**Refusal.** [classification](part-04-behavioral-validation/25-scoring-behavior/README.md#first-split-the-channels); [repeated visits](part-03-model-families/15-looped-transformers/README.md#refusal-recovery-across-loops); [review](appendices/e-glossary/README.md#the-model-says-no-and-then-answers).

**Residual stream.** [skip](part-01-foundations/02-residual-stream-and-writers/README.md#skip-paths-and-normalization); [reader](part-01-foundations/02-residual-stream-and-writers/README.md#a-learned-read); [pending write](part-03-model-families/10-deepseek-v4-v41/README.md#the-pending-write); [tuple returns](appendices/e-glossary/README.md#the-decoder-returns-two-tensors).

**RMSNorm.** [normalizing a residual](part-01-foundations/02-residual-stream-and-writers/README.md#skip-paths-and-normalization); [loop seam](part-03-model-families/16-nanbeige/README.md#164-what-the-normalization-changes).

**Robotics.** [SuperSONIC](EPILOGUE.md); [safety boundary](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#358-authorization-audit-and-the-safe-state).

## S

**Softmax.** [attention scores](part-01-foundations/02-residual-stream-and-writers/README.md#attention-is-a-writer); [expert selection](part-03-model-families/24-gpt-oss/README.md#242-four-routed-experts-per-token-versus-32-resident-experts); [training loss](part-07-post-training-compression/36-post-training/README.md#put-a-watchpoint-on-one-weight).

**Speculative decoding.** [verification](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#what-the-target-actually-verifies); [acceptance rate](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#acceptance-speed-and-state-fidelity); [auxiliary tap](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#target-state-and-the-auxiliary-path).

**Stopping.** [EOS and other causes](part-04-behavioral-validation/26-capability-and-fidelity/README.md#stop-probability-stop-ids-and-the-server); [missing answers](part-04-behavioral-validation/25-scoring-behavior/README.md#first-split-the-channels).

## T

**Tokenizer.** [IDs and positions](part-01-foundations/01-checkpoint-anatomy/README.md#establish-the-first-position); [BPE](part-01-foundations/01-checkpoint-anatomy/README.md#why-two-tokenizers-can-split-the-same-text-differently); [templates and release identity](part-06-formats-integration-runbooks/34-runtime-integrations/README.md#three-flash-releases-five-source-snapshots).

**Tool calls.** [failure](part-02-control-geometry/08-dose-and-coverage/README.md#a-well-formed-call-can-still-fail-the-task); [task scoring](part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#set-an-absolute-task-gate-before-comparing-arms); [executor](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#358-authorization-audit-and-the-safe-state).

**TransformerLens.** [named hook points](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#what-does-a-hook-give-me).

**Transpose conventions.** [writer and reader dimensions](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#which-side-of-the-matrix); [fold the edit into the head](LAB.md#weights).

## V

**Validation.** [shuffled labels](part-02-control-geometry/06-what-probe-can-prove/README.md#test-separation-against-a-null-that-matches-the-experiment); [baseline](part-04-behavioral-validation/26-capability-and-fidelity/README.md#which-version-must-the-candidate-beat); [release](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md#356-admit-each-deployment-separately).

## W

**Weight-space programming.** [comparison with ASP](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#weight-space-and-activation-space-programming); [matrix edit](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#what-can-be-baked-into-one-writer); [local experiment](LAB.md#weights).

**Window, sliding.** [mask versus retention](part-03-model-families/24-gpt-oss/README.md#241-alternating-attention-windows-and-cache-accounting); [Muse](part-03-model-families/22-muse-glimmer/README.md#221-sliding-and-full-attention-in-the-15-text-stack).
