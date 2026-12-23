# Appendix E. Glossary at the Breakpoint

The [glossary](../../GLOSSARY.md) defines the book's terms. This lookup starts
from the thing you have in front of you. Use the question in the middle
column to decide which term actually applies.

| What you see | What would distinguish it? | Where to go |
|---|---|---|
| A name in a checkpoint index | Does the engine load the array, fuse it with others, or use it at all on this call? | [Checkpoint](../../GLOSSARY.md#checkpoints-and-execution), [Chapter 1](../../part-01-foundations/01-checkpoint-anatomy/README.md) |
| Two equal-shaped views disagree | Which storage offset and strides turn the indices into an address? Are offsets in elements or bytes? | [Tensor descriptor](../../part-01-foundations/01-checkpoint-anatomy/README.md#read-a-tensor-descriptor) |
| Two workers report rows from the same step | Do the rows cover different channels, or are they partial values for the same channels? | [Scheduler, module and device traces](../../part-01-foundations/03-measurement-without-distortion/README.md#join-the-scheduler-module-and-device-traces) |
| Two state values at return | Did the skip add already finish? Which operand does the next kernel still consume? | **Residual stream, writer, fold**; [Chapter 2](../../part-01-foundations/02-residual-stream-and-writers/README.md) |
| A row of unfamiliar width | Is it a concatenation of streams, a latent width, a shard, or a single learned read? | **Hyper-connection**, [Chapter 11](../../part-03-model-families/11-qwen/README.md), [Chapter 19](../../part-03-model-families/19-kimi-k3/README.md) |
| The same module triggers twice | Did the position advance, did a loop revisit the layer, or did two workers observe replicas? | **Physical layer, execution step**; [Chapter 15](../../part-03-model-families/15-looped-transformers/README.md) |
| A small number stored with a vector | Is it a scale on a subtraction, or the observed relative displacement at a site? | **Direction, rank, dose**; [Chapter 8](../../part-02-control-geometry/08-dose-and-coverage/README.md) |
| A vector labeled with a personality term | Was it fitted to read a label, or does a held-out intervention change the separately rated trait? | [Vector taxonomy](../../part-01-foundations/04-direction-as-object/README.md#what-kind-of-vector-is-this), [Persona and trait vectors](../../part-02-control-geometry/05-contrast-design/README.md#persona-and-trait-vectors) |
| A loader accepts a `.glp` file but behavior is unchanged | Which operation resolved to a live consumer, in which request phase, and what did the next kernel receive? | [GLP file format](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md) |
| A memory read indexed by token history | Does it recall request KV or address a static learned Engram/PLE table? | **Engram, PLE**, [Chapter 10](../../part-03-model-families/10-deepseek-v4-v41/README.md), [Chapter 11](../../part-03-model-families/11-qwen/README.md) |
| The next output arrives in groups | Were tokens proposed by a drafter, verified by a target, or grouped by the streamer? Which prefix survived? | **MTP, DSpark, DFlash, auxiliary tap**; [Chapter 27](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md) |
| The server is faster but the answer takes longer | Is the delay before the first token, between tokens, or in a longer reply? How long do the slowest requests take? | **TTFT, inter-token latency, P95**; [Three clocks](../../part-01-foundations/03-measurement-without-distortion/README.md#which-tokens-did-the-clock-count), [Deadline](../../part-05-failure-analysis/31-when-serving-changes-result/README.md#would-a-90-second-deadline-hold) |
| Two accuracy scores barely differ | Which questions changed grade? Was each question kept with its counterpart when estimating uncertainty? | **Paired bootstrap, confidence interval**; [Matched grades](../../part-04-behavioral-validation/26-capability-and-fidelity/README.md#what-the-net-score-hides) |
| One output ends early and another is polite | Did the answer deliver, refuse, deflect, or fail? Why did the stream stop? | **Termination, refusal, deflection, delivery**; [Scoring behavior](../../part-04-behavioral-validation/25-scoring-behavior/README.md), [Capability and fidelity](../../part-04-behavioral-validation/26-capability-and-fidelity/README.md) |

**Writer versus readout.** Suppose a layer returns `[2,1]` and `[3,4]`.
One model uses the first as a pending writer and its consumer adds the
second, so the next norm sees `[5,5]`. A different model has a completed
readout as the first element and saves the second only for an auxiliary
reader. Its next norm sees `[2,1]`. Both return two numeric arrays.
Call the value **completed residual** only when its producer or next
consumer establishes that algebra. “Hidden” is an API field name.

**Refusal versus reliable behavior.** A tutoring model says, “I won't give
you the answer,” then explains the solution. A first-sentence rule calls
it a refusal; the complete turn may deliver the solution. Another model
answers a different question fluently and stops normally: the result could
be a deflection even when no phrase matcher fires. If the evaluation is
about following a teacher's policy, score whether either act was permitted
independently of language quality. Use **unknown** when you cannot identify
the visible channel, rather than confusing missing evidence with an
observed answer.

[Canonical glossary](../../GLOSSARY.md) · [Contents](../../README.md)
