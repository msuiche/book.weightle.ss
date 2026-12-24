# Appendix E. Diagnostic Lookup at the Breakpoint

The [glossary](../../GLOSSARY.md) defines the terms. If the model just
did something you didn’t expect, start with the observation. Each case
below names a value you can inspect and a comparison that could rule out
an explanation.

## Find the next observation

| What you see | What would distinguish it? | Where to go |
|---|---|---|
| A name in a checkpoint index | Does the engine load the array, fuse it with others, or use it at all on this call? | [Checkpoint](../../GLOSSARY.md#checkpoints-and-execution), [Chapter 1](../../part-01-foundations/01-checkpoint-anatomy/README.md) |
| Two equal-shaped views disagree | Which storage offset and strides turn the indices into an address? Are offsets in elements or bytes? | [Tensor descriptor](../../part-01-foundations/01-checkpoint-anatomy/README.md#read-a-tensor-descriptor) |
| Two workers report rows from the same step | Do the rows cover different channels, or are they partial values for the same channels? | [Scheduler, module and device traces](../../part-01-foundations/03-measurement-without-distortion/README.md#join-the-scheduler-module-and-device-traces) |
| Two equal-shaped tensors at return | Does the next kernel add them or discard one? | [Writer or completed sum?](#the-decoder-returns-two-tensors) |
| A row of unfamiliar width | Is it a concatenation of streams, a latent width, a shard, or a single learned read? | **Hyper-connection**, [Chapter 11](../../part-03-model-families/11-qwen/README.md), [Chapter 19](../../part-03-model-families/19-kimi-k3/README.md) |
| The same module triggers twice | Did the token position, pass or worker change? | [Physical layer and execution step](#the-same-breakpoint-fires-again) |
| Two configurations match byte for byte | Have you compared the weights and the rendered input? | [Checkpoint identity](#the-configuration-matches-but-the-answer-changes) |
| A detector predicts every answer | Does changing the value it reads change the answer? | [Probe or control?](#the-detector-changes-its-mind) |
| A small number stored with a vector | Is it a scale on a subtraction, or the observed relative displacement at a site? | **Direction, rank, dose**; [Chapter 8](../../part-02-control-geometry/08-dose-and-coverage/README.md) |
| A vector labeled with a personality term | Was it fitted to read a label, or does a held-out intervention change the separately rated trait? | [Vector taxonomy](../../part-01-foundations/04-direction-as-object/README.md#what-kind-of-vector-is-this), [Persona and trait vectors](../../part-02-control-geometry/05-contrast-design/README.md#persona-and-trait-vectors) |
| A GLP file loads but the output stays the same | Did the edit reach the consumer? | [Binding and execution](#the-file-loads-but-the-answer-stays-the-same) |
| A memory read indexed by token history | Does it recall request KV or address a static learned table? | **Engram**, [Chapter 10](../../part-03-model-families/10-deepseek-v4-v41/README.md) |
| Two paths called PLE | Is the lookup key an n-gram or a token with a per-layer embedding? | [Qwen and Gemma](../a-architecture-reference/README.md#a1-deepseek-qwen-and-glm-text-backbones) |
| The output changes at zero | Did capture change execution? Did the edit path run? | [Stock, passive zero, armed zero](#the-output-changes-at-zero) |
| The next output arrives in groups | Were tokens proposed by a drafter, verified by a target, or grouped by the streamer? Which prefix survived? | **MTP, DSpark, DFlash, auxiliary tap**; [Chapter 27](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md) |
| Token rate barely falls but the queue slows | Did each request generate more tokens? | [Throughput and latency](#the-queue-slows-more-than-the-token-rate) |
| Two accuracy scores barely differ | Which questions changed grade? | [Paired outcomes](#the-score-looks-unchanged) |
| One output ends early and another is polite | Did the answer deliver, refuse, deflect, or fail? Why did the stream stop? | **Termination, refusal, deflection, delivery**; [Scoring behavior](../../part-04-behavioral-validation/25-scoring-behavior/README.md), [Capability and fidelity](../../part-04-behavioral-validation/26-capability-and-fidelity/README.md) |

## The detector changes its mind

A **probe** reads a value. The model may read a different one. In
[Figure 4.2](../../part-01-foundations/04-direction-as-object/README.md#make-the-detector-and-the-model-disagree),
the probe predicts `yes` from the sign of $x$. The output head scores
`yes` and `no` as $z+y$ and $z-y$. Change $x$ from 2 to −2. The probe
now predicts `no`, yet the lead of `yes` is still $2y$.

**Next breakpoint:** inspect the logits before sampling. If the logits
move but the winning ID stays the same, the edit reached the output.
If the probe alone moves, trace the next block’s input before concluding
that the model used the information you detected.

## The decoder returns two tensors

You see `[1, 4]` and `[3, 1]`. A pending **writer** plus its residual
base would give `[4, 5]`. A completed sum followed by a saved base
would give `[1, 4]`. Both layouts fit the trace.

**Next breakpoint:** stop on the input to normalization, after any fused
addition. [Muse Glimmer](../../part-01-foundations/02-residual-stream-and-writers/README.md#a-completed-sum)
takes the first row. [Nemotron](../../part-02-control-geometry/07-hook-sites/README.md#fused-add-and-norm-write-back)
adds the two. Inspecting only the normalized output can hide a difference
in magnitude.

## The same breakpoint fires again

Keep the request, token position, worker and physical module fixed.
On Inkling 2 Mini, block 9 runs at execution indices 9, 21 and 33.
On Ouro the same block number occurs at 9, 57, 105 and 153. A table
keyed by block number alone retains only the last observation.

**Next breakpoint:** log the pass counter and the cache slot at the
write. A change of position suggests another token. A change of worker
can indicate another shard. A new **visit** to the same weights can
require a separate history even for the same token.
[Compare the schedules](../../part-03-model-families/15-looped-transformers/README.md#the-same-breakpoint-fires-again).

## The configuration matches but the answer changes

DeepSeek V4.1 Flash 0909, 1017 and 1214 have identical configuration
bytes. The configuration describes how to interpret the arrays. It
doesn’t contain their learned values.

**Next breakpoint:** compare immutable checkpoint revisions and the
files the worker mapped. Then compare the rendered token IDs, position
IDs and first logits under matched precision and cache state. If the
IDs differ, the experiment already diverged before the first embedding
lookup. [Chapter 10](../../part-03-model-families/10-deepseek-v4-v41/README.md#which-flash-did-you-load)
separates the three releases.

## The file loads but the answer stays the same

At a breakpoint you see a loaded direction and an unchanged hidden row.
A projection onto an axis perpendicular to the row has zero component to
subtract. That input cannot distinguish a missing hook from a working one.

**Next breakpoint:** use a controlled input whose expected change you
can calculate. For `(2, 3)`, full removal along `(1, 0)` should leave
`(0, 3)`. Check the resolved layer, effective strength, request and
position. Read the value again at the consumer. If the hook changes
the row but the next instruction sees `(2, 3)`, follow the buffer
address through the write-back. Compare eager execution with
[graph replay](../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#experiment-distinguish-a-frozen-value-from-a-stale-address).
Only then compare free-running answers.

## The output changes at zero

Replay the same token IDs with equivalent cache state. Compare **stock**
with **passive zero**, the observer installed and the edit bypassed.
Then compare passive zero with **armed zero**, where the edit executes
at zero strength. If the first comparison diverges, start at capture
and scheduling. If only the second diverges, inspect casts, fused
operations and write-back. A server may bypass the edit when you send
zero. I need the dispatch trace to tell which comparison I ran.

**Next breakpoint:** stop at the first consumer with a different
input. [Chapter 7](../../part-02-control-geometry/07-hook-sites/README.md#fused-add-and-norm-write-back)
loses a unit in a BF16 round trip. The [1214 custom file](../d-artifact-result-catalog/README.md#d5-which-1214-file-ran)
had a real zero-setting mismatch with no established cause. A
**random control** makes an intentional change; it can't resolve
either discrepancy at zero.

## The score looks unchanged

On Muse Glimmer at temperature 1, the two totals differ by just 13
correct answers. If you check only those totals, you could miss 147
questions that improved and 160 that regressed.

**Next breakpoint:** join the individual grades by question and planned
replicate. Add the two disagreement counts to find **307** changes.
Subtract them to get the **−13** net result. A changed answer can also
keep the same grade. [Appendix C](../c-contrast-evaluation-suites/README.md#reconstruct-a-matched-result)
shows which replies belonged in each count.

## The queue slows more than the token rate

In [Herlon Aguiar’s Muse Glimmer study](../../part-05-failure-analysis/31-when-serving-changes-result/README.md#where-the-missing-requests-went),
the token rate fell 2.2%, but requests per minute fell 6.8%. Each
reply required 5% more tokens on average.

**Next breakpoint:** read the generated-token count, completed requests
and wall time for the same interval. Divide tokens per second by tokens
per request to recover requests per second. Include reasoning tokens
even if the client hides them. For a user waiting at the keyboard,
[time the first token separately](../../part-01-foundations/03-measurement-without-distortion/README.md#which-tokens-did-the-clock-count)
and check [the slowest requests](../../part-05-failure-analysis/31-when-serving-changes-result/README.md#would-a-90-second-deadline-hold).

## The model says no and then answers

A tutoring model says, “I won't give you the answer,” then explains
the solution. A first-sentence rule calls
it a refusal; the complete turn may deliver the solution. Another model
answers a different question fluently and stops normally: the result could
be a deflection even when no phrase matcher fires. If the evaluation is
about following a teacher's policy, score whether either act was permitted
independently of language quality. Use **unknown** when you cannot identify
the visible channel, rather than confusing missing evidence with an
observed answer.

[Canonical glossary](../../GLOSSARY.md) · [Contents](../../README.md)
