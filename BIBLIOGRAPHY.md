# Bibliography

A model card describes a checkpoint. [Appendix D](appendices/d-artifact-result-catalog/README.md)
pairs measurements with the engine, comparison and controls that produced them.

## Quotations in Dark Jensen’s foreword

- Frank Herbert. [*Dune*](https://www.isfdb.org/cgi-bin/pl.cgi?87955).
  Chilton Books, 1965. The epigraph to
  the open letter comes from Paul Atreides’s account of the First Law
  of Mentat in his conversation with the Reverend Mother.
- Arthur C. Clarke. *Profiles of the Future: An Inquiry into the Limits
  of the Possible*. 1962, chapter 2, “Hazards of Prophecy: The Failure
  of Imagination.” The quotation closing the fourth principle became
  known as [Clarke’s Second Law](https://quoteinvestigator.com/2022/06/25/limits/).
  The 1973 revision also includes [Clarke’s Third Law](https://sf-encyclopedia.com/entry/clarkes_laws),
  quoted earlier in the foreword on technology and magic.

## Systems and reverse engineering

- Pavel Yosifovich, Mark E. Russinovich, Alex Ionescu, and David A. Solomon.
  [*Windows Internals, Part 1*, seventh edition](https://www.microsoftpressstore.com/store/windows-internals-part-1-9780735684188).
  Microsoft Press, 2017. The [Sysinternals chapter guide](https://learn.microsoft.com/en-us/sysinternals/resources/windows-internals)
  and [Part 1 preview](https://api.pageplace.de/preview/DT0400.9780133986440_A29779167/preview-9780133986440_A29779167.pdf)
  show how the authors introduce vocabulary and tools before tracing
  implementation objects.
- Andrea Allievi, Mark E. Russinovich, Alex Ionescu, and David A. Solomon.
  [*Windows Internals, Part 2*, seventh edition, publisher sample](https://ptgmedia.pearsoncmg.com/images/9780135462409/samplepages/9780135462409_Sample.pdf).
  Microsoft Press, 2021. Version-scoped implementation descriptions and
  debugger experiments.
- Sebastian Raschka. [*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch).
  Manning, 2024. A constructive introduction; this book starts from an
  existing model and investigates its execution.
- Matt Suiche. [“Gluon: When Triton Isn't Low-Level Enough”](https://www.msuiche.com/posts/gluon-when-triton-isnt-low-level-enough/),
  2025; [“Inkling on Two DGX Sparks”](https://www.msuiche.com/posts/inkling-on-two-dgx-sparks-the-only-vllm-lane-and-the-two-walls-behind-it/),
  2026. Author's accounts of thread/memory layout and of separating kernel
  dispatch from load-time memory pressure.
- [PyTorch tensor strides](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.stride.html),
  [PyTorch CUDA semantics](https://docs.pytorch.org/docs/2.16/notes/cuda.html)
  and [Transformers cache explanation](https://huggingface.co/docs/transformers/main/en/cache_explanation).
  Runtime interfaces used in Chapters 1–3. Read the installed version when
  diagnosing graph capture or model-specific cache dispatch.
- Woosuk Kwon et al. [“Efficient Memory Management for Large Language Model Serving with PagedAttention”](https://arxiv.org/abs/2309.06180),
  2023. The logical-to-physical mapping used in the cache discussion.
- Tri Dao et al. [“FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness”](https://arxiv.org/abs/2205.14135),
  2022. Why a logical attention matrix need not occupy device memory.
- Yaniv Leviathan, Matan Kalman, and Yossi Matias.
  [“Fast Inference from Transformers via Speculative Decoding”](https://arxiv.org/abs/2211.17192),
  2022. Acceptance and correction rule. The [vLLM speculative decoding documentation](https://docs.vllm.ai/en/stable/features/speculative_decoding/)
  separates supported runtime methods, validation and numerical caveats.

- Matt Suiche. [“RustBPE: High-Performance BPE Tokenizer Training in Rust”](https://www.msuiche.com/posts/rustbpe-high-performance-bpe-tokenizer-training-in-rust/),
  2025. Training and export of merge data in Karpathy's nanochat tokenizer.
- Twinkle and Matt Suiche. [“The 1.2 ms Eigensolver That Never Ran”](https://www.msuiche.com/posts/1-2ms-eigensolver-that-never-ran/),
  2026. A timing-protocol failure despite correct numerical outputs.
- Matt Suiche. [“Model Internals, Part 1: Proving LLM Inference on Rust, CUDA, and Lean”](https://www.msuiche.com/posts/model-internals-part-1-proving-llm-inference-on-rust-cuda-and-lean/),
  2026. A scoped exact-integer execution proof; separate from ordinary serving
  and downstream authorization.

- Matt Suiche. [“Subvisor: Reading an OpenVMM Guest Without Asking It Anything”](https://www.msuiche.com/posts/subvisor-reading-an-openvmm-guest-without-asking-it-anything/),
  October 6, 2026, and [“A Windows Kernel in a Browser Tab, Part III”](https://www.msuiche.com/posts/nanokrnl-debugging-crash-dump/),
  July 5, 2026. Reconstructing state from the outside and a dump writer
  that interfered with the data it was recording.
- Matt Suiche. [“Porting CUDA FFT to Mojo”](https://www.msuiche.com/posts/porting-cuda-fft-to-mojo-achieving-bit-exact-precision/),
  October 17, 2025, and [“Multi-GPU Programming with AMD's Iris Framework for Triton”](https://www.msuiche.com/posts/multi-gpu-programming-with-amds-iris-framework-for-triton/),
  September 28, 2025. Operation order, numerical comparison and peer
  memory. The book's small arithmetic and handoff exercises are independent
  of the hardware in the reports.

## Transformer, recurrence and conditional compute

- Ashish Vaswani et al. [“Attention Is All You Need”](https://arxiv.org/abs/1706.03762),
  2017. Scaled dot-product attention and the original encoder-decoder.
- Biao Zhang and Rico Sennrich. [“Root Mean Square Layer Normalization”](https://arxiv.org/abs/1910.07467),
  2019. Normalization without re-centering.
- Noam Shazeer. [“GLU Variants Improve Transformer”](https://arxiv.org/abs/2002.05202),
  2020. Gated feed-forward variants.
- Jianlin Su et al. [“RoFormer: Enhanced Transformer with Rotary Position Embedding”](https://arxiv.org/abs/2104.09864),
  2021. Position-dependent rotations of queries and keys.
- Joshua Ainslie et al. [“GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints”](https://arxiv.org/abs/2305.13245),
  2023. Shared key/value heads and request state geometry.
- William Fedus, Barret Zoph, and Noam Shazeer.
  [“Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity”](https://arxiv.org/abs/2101.03961),
  2021. Routing and the separation of total and active computation.
- Albert Gu and Tri Dao. [“Mamba: Linear-Time Sequence Modeling with Selective State Spaces”](https://arxiv.org/abs/2312.00752),
  2023. Input-dependent recurrent state, distinct from later model-specific
  Mamba-2 layer and cache layouts.
- Zhenda Xie et al. [“mHC: Manifold-Constrained Hyper-Connections”](https://arxiv.org/abs/2512.24880),
  2025. Multi-stream carry, learned mixing and constraints.
- DeepSeek-AI. [“Conditional Memory via Scalable Lookup”](https://arxiv.org/abs/2601.07372),
  2026. Engram lookup mechanism; inspect the checkpoint and runtime to
  determine enabled layers and accepted token history.
- Jonas Geiping et al. [“Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach”](https://arxiv.org/abs/2502.05171),
  2025. Recurrence as an external comparison for repeated depth.
- Rui-Jie Zhu et al. [“Scaling Latent Reasoning via Looped Language Models”](https://arxiv.org/abs/2510.25741),
  2025. Ouro and the training of an exit distribution, not evidence that a
  particular serving engine omits work.

## Checkpoint and implementation sources

- DeepSeek-AI. [*DeepSeek V4* technical report](https://arxiv.org/abs/2606.19348),
  [original V4.1 Flash (0909)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/fb2764a5cf321eaa5070ca8f9e892818f477c16d/README.md),
  [1017 update](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/README.md),
  [1214 update](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md),
  and [Vision-Exp card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp).
  [Chapter 10](part-03-model-families/10-deepseek-v4-v41/README.md) distinguishes
  old-wheel paths from later documented cache and prefill configurations.
- Qwen Team. [Qwen4-35B-A3B configuration at `c93e56b…`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json)
  and [Transformers Qwen4 implementation](https://github.com/huggingface/transformers/blob/6368664fd8ed7853c222ca878bb3210842a905a2/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py).
  The manuscript also names the earlier Qwen series and distinct browser deployments.
- Z.ai. [GLM-5.3 Flash model](https://huggingface.co/zai-org/GLM-5.3-Flash)
  and [DFlash code and paper links](https://github.com/z-lab/dflash).
  The flagship, Flash and DFlash-2 experiments have separate identities and
  source pins in [Chapter 12](part-03-model-families/12-glm-kimi/README.md).
- Google. [Gemma model documentation](https://ai.google.dev/gemma/docs), with
  Transformers [Gemma 3 v5.16.1](https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/gemma3/modeling_gemma3.py)
  and [Gemma 4 v5.19.0](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/models/gemma4/modeling_gemma4.py).
  See [Chapter 13](part-03-model-families/13-gemma-nemotron/README.md) for
  checkpoint-specific tower, unified and routed configurations.
- Thinking Machines Lab. [Inkling-Small](https://thinkingmachines.ai/news/inkling-small/)
  and [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
  [Chapter 14](part-03-model-families/14-inkling-hy4/README.md) distinguishes
  original Inkling, Mini and the separate Inkling 2 Small model.
- Andrew Lee et al., [“Interpreting Inkling 2 Mini”](https://www.goodfire.com/research/interpreting-inkling-2-mini),
  November 20, 2026. Block and sublayer attribution by signed projection.
- Simon Veitner (@Simon_Vt), [depth-wise and cross-loop decomposition](https://pbs.twimg.com/media/HZnKf8UW0AA61w9.png?name=orig),
  December 15, 2026, and [Inkling 2 Mini layer 9 chart](https://pbs.twimg.com/media/HZsDFtsXQAAgnkl.jpg?name=orig),
  December 16, 2026. [Chapter 15](part-03-model-families/15-looped-transformers/README.md#how-simon-veitner-traced-a-read-back-to-its-writers)
  credits Veitner’s application of the Goodfire method and distinguishes
  his per-consumer FineWeb measurements from our paired experiments.
- Alan Đurđević, Petar Štika, Laura Majer, Jona te Lintelo, Pin-Yu Chen
  and Stjepan Picek. [“On Second Thought: Refusal Recovery in Looped Language Models”](https://arxiv.org/abs/2612.26922v1),
  December 16, 2026. [Chapter 15](part-03-model-families/15-looped-transformers/README.md#refusal-recovery-across-loops)
  uses §6 and Figure 4 for recovery, Appendix B for model selection and
  Table 11 for cross-pass overlap.
- [Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B),
  [Ouro-2.6B](https://huggingface.co/ByteDance/Ouro-2.6B), and their linked
  implementations. [Chapters 15–17](part-03-model-families/15-looped-transformers/README.md)
  compare executed visits and cache indexing.
- [Hy4](part-03-model-families/18-hy4/README.md), [Kimi K3](part-03-model-families/19-kimi-k3/README.md),
  and [NVIDIA Nemotron](part-03-model-families/20-nemotron/README.md).
  Compare the four-stream identity path, the block-history read and the
  recurrent state that survives between tokens.
- Christopher Owen and contributors, [spark-ds41f release description](https://github.com/christopherowen/spark-ds41f/blob/2c80ef365df279d6ff1df3d0dfab5a9c454562dd/README.md).
  Compare the checkpoint, serving release and defaults independently.
- Frits Karl. [“One steering file, two engines: GLP on Qwen4”](https://fritskarl.com/posts/glp-steering-qwen4-two-engines/),
  December 16, 2026. Patched Splash and Basalt measurements; the
  [Basalt submission](https://github.com/jesdga95/basalt/pull/2912)
  records subsequent review and a mixed-request caveat.
- [NemoChonk and Muse runtime SDK snapshots](https://github.com/msuiche/weightless/tree/0a86fcf9b29484c726f3b4eea37422cce65ca645/sdk/examples).
  Static code establishing the learned-read boundary and the completed
  single residual, respectively. [Chapter 21](part-03-model-families/21-nemochonk/README.md)
  and [Chapter 22](part-03-model-families/22-muse-glimmer/README.md) separate
  exact runtime paths from behavioral evidence.
- Meta. [Llama 3.3 model card](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct).
  The separately published competition manifests are audited in [Chapter 23](part-03-model-families/23-llama/README.md).
- OpenAI. [GPT-OSS model card](https://huggingface.co/openai/gpt-oss-20b),
  [20B checkpoint and index at `6cee5e8…`](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee),
  and [Torch reference implementation at `2770201…`](https://github.com/openai/gpt-oss/blob/277020131d524f06bed5f66b694a92ed7f6e5224/gpt_oss/torch/model.py).
  The public MXFP4 export, the external BF16 adaptation and the card-only
  derivative are distinct sources.

## Behavior, intervention and evaluation

- Herlon Aguiar. [“How GLP affects accuracy and throughput in Muse Glimmer 1.5.”](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/)
  Weightless, December 21, 2026. [Results and metric definitions](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/results.json)
  and [pinned serving configuration](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/tree/c97bc016e53fffdc1550801ce43fba045e2eff18).
  One RTX 5090, GLP v3, DFlash-2. The timing, scoring and draft-counter
  comparisons use different populations.

- Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab.
  [“Sparks of Weight-Space Programming”](https://rikiyat.github.io/blog/weight-space-programming/),
  2026. Language models directly inspecting and writing network parameters.
- Junru Hu et al. [“Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations”](https://arxiv.org/abs/2611.09382),
  2026. Tests of direct weight editing across tasks and model sizes.
- Alexander Matt Turner et al. [“Steering Language Models With Activation Engineering”](https://arxiv.org/abs/2308.10248),
  2023. Activation addition at inference time.
- Andy Zou et al. [“Representation Engineering: A Top-Down Approach to AI Transparency”](https://arxiv.org/abs/2310.01405),
  2023. Monitoring and intervening on internal representations.
- PyTorch. [`Module.register_forward_hook`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook).
  Placement after the module's forward computation and the callback's
  option to replace its output.
- Fred Zhang and Neel Nanda. [“Towards Best Practices of Activation Patching in Language Models: Metrics and Methods”](https://arxiv.org/abs/2309.16042),
  2023. How corruption and metric choice affect localization experiments.
- TransformerLens contributors. [`HookPoint`](https://transformerlensorg.github.io/TransformerLens/generated/code/transformer_lens.hook_points.html#transformer_lens.hook_points.HookPoint).
  Named attachment points for hooks on intermediate activations.
- Zhengxuan Wu et al. [“pyvene: A Library for Understanding and Improving PyTorch Models via Interventions”](https://aclanthology.org/2024.naacl-demo.16/),
  NAACL 2024. Configurable, shareable interventions, including trainable ones.
- Jaden Fiotto-Kaufman et al. [“NNsight and NDIF: Democratizing Access to Open-Weight Foundation Model Internals”](https://arxiv.org/abs/2407.14561),
  2024. Intervention graphs and deferred remote execution.
  [Chapter 9](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#what-does-a-hook-give-me)
  compares these interfaces and experiments with the scope of a GLP file.

- John Hewitt and Percy Liang. [“Designing and Interpreting Probes with Control Tasks”](https://aclanthology.org/D19-1275/),
  2019. Probe selectivity and controls for what the probe itself can learn.
- Nora Belrose et al. [“LEACE: Perfect linear concept erasure in closed form”](https://arxiv.org/abs/2306.03819),
  2023. Linear erasure and its assumptions. Its guarantees concern linear
  concepts under the stated distribution, not downstream behavior in general.
- Andy Arditi et al. [“Refusal in Language Models Is Mediated by a Single Direction”](https://arxiv.org/abs/2406.11717),
  2024. Historical mechanistic case; the book treats cross-domain transfer,
  policy adherence and reliable inference as distinct questions.
- Zhengxuan Wu et al. [“AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders”](https://arxiv.org/abs/2501.17148),
  2025. Prompting and other baselines under matched detection and steering tasks.
- Nina Panickssery et al. [“Steering Llama 2 via Contrastive Activation Addition,” v4](https://arxiv.org/html/2312.06681v4),
  2024. Paired examples, additive interventions and behavioral evaluation.
- Roee Hendel, Mor Geva, and Amir Globerson. [“In-Context Learning Creates Task Vectors,” v1](https://arxiv.org/html/2310.15916v1),
  2023. Intermediate activation replacement after demonstrations.
- Eric Todd et al. [“Function Vectors in Large Language Models,” v2](https://arxiv.org/html/2310.15213v2),
  2024. Task-conditioned head outputs and limits on composition.
- Runjin Chen et al. [“Persona Vectors: Monitoring and Controlling Character Traits in Language Models,” v3](https://arxiv.org/html/2507.21509v3),
  2025. Reply-derived directions, position comparisons and readouts
  evaluated within as well as across prompt conditions.
- Christina Lu, Jack Gallagher, Jonathan Michala, Kyle Fish, and Jack Lindsey.
  [“The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models”](https://arxiv.org/abs/2601.10387),
  2026. Role-associated activation trajectories and defensive clamping
  experiments; see also the [research report](https://www.anthropic.com/research/assistant-axis).
- Frits Karl. [“Putting the weight back in Weightless”](https://weightle.ss/blog/putting-the-weight-back-in-weightless/),
  2026. Guest account of Wren, probe feedback failure and tone assessments;
  private modified Splash engine, no continuous learning-outcome trial.
- [Propaganda32 released engagement summaries](https://weightle.ss/propaganda32-results.json),
  2026. A navigation source for the linked analyses; study archives and
  chronological protocol corrections are scoped in [Chapter 28](part-04-behavioral-validation/28-domain-transfer-closed-services/README.md).

- Matt Suiche. [“The Teacher's Accent”](https://www.msuiche.com/posts/the-teachers-accent-fingerprinting-deepseek-v41/),
  2026. Output registers, tokenizer alignment and crosscoder replication
  limits. The feature experiments and V4/V4.1 comparison use different pairs.

- Matt Suiche. [“From La Fontaine to Lego”](https://www.msuiche.com/posts/from-la-fontaine-to-lego-characters-as-ideological-delivery-systems/),
  April 9, 2026. Motivation for separating the storyteller from the
  content and measuring a reader's response independently.
- Matt Suiche. [“Fable 5 wrote a Windows kernel in 38 minutes”](https://www.msuiche.com/posts/fable-5-windows-kernel/),
  June 22, 2026, and [“The Token Math and the Boot Count”](https://www.msuiche.com/posts/fable-5-windows-kernel-part-2/),
  June 26, 2026. Scope of the active window, host tests and guest boot.
- Matt Suiche. [“autoextdetector”](https://www.msuiche.com/posts/autoextdetector-a-self-improving-detection-agent-for-supply-chain-attacks/),
  May 26, 2026. The decision rule for successive repairs and the failure
  of comparison with a fixed baseline alone.
- Matt Suiche. [“Membership vs Mass”](https://www.msuiche.com/posts/membership-vs-mass-grammar-constrained-decoding-forced-abliteration-and-one-honest-negative-result/),
  September 9, 2026. Probability before the grammar mask and the
  limitations of a forced-response contrast.

## Formats, post-training and compression

- Matt Suiche. [DeepSeek-V4.1-Flash-1214, “GLP v4 Hademarus candidate”](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40/blob/085df94b78e6ad64149bd924acc7ed015e9bd17a/README.md).
  The December 22 publication distinguishes the orthogonal v3 release
  from the generated v4 research candidate. [File comparison](part-06-formats-integration-runbooks/33-glp-file-format/README.md#two-auditors-one-file).
  [Chapter 10](part-03-model-families/10-deepseek-v4-v41/README.md#what-passed-the-audit)
  explains why Hademarus 0.1.0 could pass the file audit while its
  validation measurements still warned of excessive edits to benign rows.

- Matt Suiche. [“Bleeding Llama: When AI Model Files Become Memory Leaks”](https://www.msuiche.com/posts/bleeding-llama-when-ai-model-files-become-memory-leaks/),
  May 10, 2026. Defensive validation of file metadata against available data.
- Matt Suiche. [“RLVR on Inkling 2 Small”](https://www.msuiche.com/posts/rlvr-on-inkling-2-small-beating-glm-5.3-flash-in-60-steps-for-22/),
  November 6, 2026. Private-panel aggregates, checkpoint selection, billing
  units and the reasoning-mode caveat in the Inkling and GLM comparison.
- [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
  and [SafeTensors format](https://github.com/huggingface/safetensors#format).
  Normative serialization references. Use the installed engine's type tables
  for actual tensor block sizes and backend support.
- Open Compute Project. [*Microscaling Formats (MX) Specification*, v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/),
  2023; NVIDIA [Using FP8 and FP4 with Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html).
  A format value definition and a kernel's storage layout are separate.
- Matt Suiche, original author and editor.
  [*GGUF Layer Projection* specification](https://weightle.ss/spec/).
  The [version history used in Chapter 33](https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md#version-history)
  credits Duncan Ogilvie with the merged v4 revision. The specification
  defines the operation, stream convention, file identity and reader
  contract; check individual implementations for feature coverage.
- Edward J. Hu et al. [“LoRA: Low-Rank Adaptation of Large Language Models”](https://arxiv.org/abs/2106.09685),
  2021. Additive low-rank weight factorization.
- Long Ouyang et al. [“Training Language Models to Follow Instructions with Human Feedback”](https://arxiv.org/abs/2203.02155),
  2022. A published SFT, preference-model and PPO training pipeline.
- John Schulman et al. [“Proximal Policy Optimization Algorithms”](https://arxiv.org/abs/1707.06347),
  2017; Rafael Rafailov et al. [“Direct Preference Optimization”](https://arxiv.org/abs/2305.18290),
  2023; Zhihong Shao et al. [“DeepSeekMath”](https://arxiv.org/abs/2402.03300),
  2024. Primary algorithmic references for three distinct training objectives.
- Mike Lasby et al. [“REAP the Experts: Why Pruning Prevails for One-Shot MoE Compression”](https://arxiv.org/html/2510.13999v3)
  and [Cerebras implementation](https://github.com/CerebrasResearch/reap),
  2026. Chapter 37 uses the cited saliency mechanism and proposes a local
  evaluation; it does not claim local reproduction.
- Luo et al. [*SuperSONIC: Scaling and Unifying Perceptive Skills for Humanoid Loco-manipulation*](https://nvlabs.github.io/SuperSONIC/SuperSONIC_v0.pdf),
  2026. §5.4.1, Figure 28 and Table 11 support the external controller-change
  case. The [project page](https://nvlabs.github.io/SuperSONIC/) describes
  System 0/1/2 interfaces and the 30-object study.

[Contents](README.md) · [Figures](FIGURES.md)
