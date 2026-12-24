# Glossary

Terms describe observable objects or explicitly defined behavior. See
[Appendix E](appendices/e-glossary/README.md) for a trace-oriented lookup.

## When a word has two jobs

| Word in the trace | How to tell which meaning applies |
|---|---|
| Gate | A router chooses experts, an intervention gate selects rows, a statistical screen accepts a fit and a release gate admits a configuration. Ask which decision the number controls. |
| Rank | A distributed log's `rank 2` names a worker. Matrix rank counts independent output directions. A rank-two GLP basis can run entirely on rank zero. |
| Projection | `q_proj` maps inputs to queries. Projecting away a component removes it from a row at unit strength. Check the operation and its dimensions. |
| Probe | A capture probe saves a row. A fitted probe reads a score from that row. A GLP v4 probe can also supply the coefficient that drives a write. |
| Arm and path | An arm is a setting under comparison. A path is the branch the engine actually took. Two arms can accidentally run the same path. |
| Row | A batch row has a request and a position. A direction row has a producer and a basis index. They meet at a dot product; their indices are unrelated. |

## Checkpoints and execution

**Checkpoint.** A set of persistent parameter tensors, usually accompanied
by configuration, tokenizer and generation metadata. Its geometry can
stay fixed while training changes the tensor values.

**Architecture, engine and scheduler.** Architecture specifies the
model's operations and dependencies. An engine implements them on a
device and handles model and request state. Its scheduler decides which
request positions to run on a given step. A model diagram cannot tell you
which requests shared a batch.

**Training and inference.** Training selects parameter values by
optimizing a loss on data. Inference uses those parameters to compute
predictions; ordinary serving may update request state without updating
weights. Instruction tuning is training, even when the model's shape and
parameter names stay unchanged.

**Tensor, axis, shape and channel.** A tensor indexes values along axes.
Shape lists axis lengths. A `[2,3,4]` tensor described as `[B,T,H]` has two
batch entries, three positions per entry, and four hidden channels per
position. A hidden channel is a coordinate, not a token or a named trait.

**Stride, storage offset and view.** A stride gives the change in
storage index when an axis index advances. The storage offset locates
element zero of that view. Equal-shaped views can read different values
from the same buffer. Broadcasting makes a value logically available at
several indices; it need not copy the value. [Chapter 1's layout
experiment](part-01-foundations/01-checkpoint-anatomy/README.md#read-a-tensor-descriptor)
uses both offset and strides.

**Dtype and accumulation.** Dtype specifies representation and precision
of stored values. Accumulation dtype specifies how an operation sums
intermediate results. A BF16 weight does not establish that a dot product
accumulates in BF16. Record both when comparing numerics.

**Linear map or learned projection.** A matrix turns input channels into
output channels via dot products; an optional bias adds one number per
output. `q_proj` denotes a learned map into query channels. It need not
preserve lengths, be square, or satisfy the rules of an orthogonal
projection.

**Tokenizer and chat template.** The template renders the conversation
and protocol boundaries; the tokenizer maps the rendered input to IDs.
A model may use added or reserved IDs for roles, modalities and stops.

**Embedding.** A learned lookup translating token or feature IDs to rows
in an activation space. A numeric token ID has no direct arithmetic
relationship to its embedding values.

**Activation.** The value computed or carried at a named execution point.
Its contract includes logical axes, dtype, producer, consumer and lifetime.

**Residual stream.** The state carried through decoder blocks along skip
paths. An engine can represent it as an accumulated row, multiple
streams, or a base plus pending update. A temporary read need not be the
persistent stream itself.

**Writer, read and fold.** A writer produces an update. A read constructs
what a specific consumer sees. A fold incorporates a pending write into
its base, possibly mixing multiple streams. A call return can precede a fold.

**RMSNorm.** Rescales a row by a stabilized root mean square and learned
channel gains; it does not subtract the row mean.

**Hyper-connection and mHC/iHC.** Learned read/write pathways over multiple
persistent streams. Manifold-constrained and identity variants constrain
different parts of the carry/mixing computation; a four-copy shape does
not establish one specific variant.

**Attention residuals (AttnRes).** Learned selection or mixing over earlier
layer or block outputs to construct a residual-path read. This is separate
from attention over token positions inside a mixer.

**Engram.** DeepSeek's conditional lookup memory. A short token history
addresses static learned tables. The table, the gathered history and
request KV pages have different lifetimes.

**PLE.** In the [Qwen Flash-Next runtime](part-03-model-families/11-qwen/README.md#flash-next-the-mlp-write-travels-with-its-gates),
*position-learning enhancement* looks up n-grams of token IDs. In
[Gemma 4 E2B and E4B](part-03-model-families/13-gemma-nemotron/README.md),
*per-layer embeddings* combine a token lookup with a projection of the
input embedding and feed an extra skip write. Check the lookup key
and the first consumer before comparing the two.

**MoE and active parameters.** A mixture of experts uses a router to select
and weight a subset of learned subnetworks, sometimes alongside shared
experts. Active parameters describe a model- and phase-specific executed
subset, not resident allocation or number of checkpoint bytes.

**Physical layer and execution step.** The first identifies a module or its
parameters; the second identifies one visit in the model's schedule. Repeated
visits can have separate state slots despite sharing weights.

**Prefill and decode.** Prefill computes prompt state and normally supplies
the first next-token logits. Decode continues generation from accepted state.
Chunking and speculative verification can schedule more than one row per
request in a call; phase is not identifiable from `T > 1`.

**Teacher forcing.** Supply known previous tokens instead of feeding back
the model's samples. This holds the prefix fixed for a comparison of logits
or activations. It does not measure whether the model would generate that
same prefix on its own.

**Logit, softmax and sampler.** A logit is an unnormalized score. Softmax
converts a set of scores to a probability distribution. A positive
temperature rescales the logits before that conversion. Greedy selection
uses the largest score; a sampler can choose a lower-scoring token. Count
an emitted ID and a decoder visit independently.

**Tensor, pipeline and expert parallelism.** Tensor parallelism splits
tensor work among workers; a local result may be a disjoint slice or a
partial contribution. Pipeline parallelism places different groups of
layers on stages. Expert parallelism places experts on different workers
and routes token rows to them. One serving run can use all three.

**KV cache.** Request-associated keys and values, or their compressed
representations, stored for future reads. It differs from a tokenizer cache,
a kernel cache, and a recurrent or convolution history.

**MTP, DSpark, and DFlash.** Multi-token prediction produces additional
next-token training or serving predictions. DSpark and DFlash are families
of drafter implementations; an installed drafter need not be active. A target
verifier accepts or replaces proposals. Acceptance is not authorization.

**Auxiliary tap.** A target-layer read exported to a separate consumer such
as a drafter. Capture before versus after a fold or change can alter its
meaning while keeping its width and layer label.

## Attention and temporal state

**Head, query, key and value.** A head forms one set of attention scores
by comparing a query with keys, then mixes their associated values.
Multiple query heads can share the same keys and values in grouped-query
attention. That saves logical KV entries, without equating the query
outputs.

**Causal, windowed and sparse attention.** A causal position can use only
the allowed prefix through itself. A window or another sparsity rule
narrows the positions it scores. The logical mask and the physical
retention policy need separate verification.

**RoPE and position.** Rotary position embeddings rotate Q and K
coordinates using position-dependent angles. A token ID identifies a
vocabulary entry; a position locates it in this sequence. Check whether
the stored key already includes the rotation.

**Multi-head latent attention (MLA).** An attention design that uses
learned compression for KV information. Its logical latent and the
representation stored by a particular inference backend can differ.

**Recurrent state.** A summary carried from one sequence position to the
next and updated there. Gated DeltaNet (GDN), Kimi Delta Attention (KDA)
and Mamba-family mixers have different update rules. Some also carry
convolution history. A recurrent-state slot cannot be sized or replayed
as if it held K and V for every preceding position.

## Measurement and intervention

**Latency and throughput.** Latency measures how long one request waits
for a specified event. Throughput counts work completed per unit of
wall time across the measured requests. Batching can raise total tokens
per second while each reader waits longer.

**Time to first token (TTFT).** Time from a declared start, such as client
submission or server admission, to the first generated token. A server
timer that starts at admission omits the earlier wait in the queue.
A reasoning token can arrive before the first word a user sees.

**Inter-token latency (ITL).** Time between successive output tokens
of one request. For 100 tokens there are 99 such intervals. A streaming
client that receives several tokens together can measure the gaps
between chunks without knowing the gaps between individual tokens.

**95th percentile (P95).** A value at or below which roughly 95% of
observations fall. For latency, the remaining 5% are the slower requests.
Specify how values between ranks are handled, particularly in a small
sample. [Chapter 31](part-05-failure-analysis/31-when-serving-changes-result/README.md#would-a-90-second-deadline-hold)
compares two queues against the same deadline.

**Paired bootstrap.** Estimate uncertainty by repeatedly sampling
matched observations with replacement and recomputing the statistic.
For a question answered twice, draw the question and keep both answers
together. In a stratified design, draw within each task to preserve
the original task counts.

**Confidence interval.** A range computed by a procedure designed to
cover the quantity being estimated in a stated fraction of repeated
samples under its assumptions. A 95% interval for an accuracy difference
that includes zero can also include losses large enough to matter.
[Chapter 26](part-04-behavioral-validation/26-capability-and-fidelity/README.md#what-the-net-score-hides)
uses paired intervals.

**Perplexity.** The exponential of the mean negative natural log
probability assigned to the observed tokens given their preceding
context. If every observed token gets probability one quarter, perplexity
is four. Compare runs using the same tokenization, text and scored
positions. Lower values mean the model assigned higher geometric mean
probability to those tokens.

**Hook and coverage.** A hook observes or changes a named boundary in
execution. Coverage includes the actual visited layers, branches, consumers
and token positions, not only the first and last layer in a filename.

**Probe.** An instrument that records a value, or a readout fitted to
predict a label from recorded values. A model need never use the same
readout. [Chapter 4](part-01-foundations/04-direction-as-object/README.md#make-the-detector-and-the-model-disagree)
changes a detector’s prediction without changing the model’s next token.

**Direction, projection and rank.** A direction is an axis in a named
activation space. Orthogonal projection onto its complement subtracts the
parallel component. Scaled orthogonal projection subtraction at strength
0.9 leaves a tenth of that component; at one it removes it, and above
one it reverses its sign. Rank counts independent basis directions.
It does not count hidden channels,
physical streams, layers, or active experts.

**Estimator, contrast, label and readout.** A contrast defines comparison
groups; a label assigns an item to a group or records an observation.
An estimator fits an object from measured data. A readout scores a row
using that object. A difference of class means and a trained classifier
can separate the same labels and still yield different axes.

**Gate and displacement.** A gate decides whether a row should change.
The displacement is the vector actually added to that row, which can
depend on a different score. In [the Mini comparison](part-03-model-families/15-looped-transformers/README.md#when-better-detection-fails-to-improve-the-outcome),
the two gates sometimes selected different rows but used the same
arithmetic on any row they both selected.

**Weight-space programming (WSP).** Directly inspecting and writing network
parameters, often through an agent that edits them without retraining.
A parameter patch can live in memory or be saved in a checkpoint.

**Activation-space programming (ASP).** The book’s term for specifying and
testing a change to a live intermediate value. Identify the site, condition,
operation and next consumer. A saved GLP file describes part of that contract.
See [the two-call trace](part-02-control-geometry/09-weight-edits-lora-quantization/README.md#weight-space-and-activation-space-programming).

**Actuator and intervention.** An actuator changes a value at a declared
execution site, such as a read before normalization. An intervention is
the executed change, together with its site, schedule and dose conditions.
A learned readout does not show what changing a row along its axis will do.
See [the vector taxonomy](part-01-foundations/04-direction-as-object/README.md#what-kind-of-vector-is-this).

**Persona or trait direction.** An activation-space direction associated
with a specified behavioral contrast, such as degree of formality, under
the conditions used to collect it. A persona can bundle several observed
traits. Behavioral association does not establish a stable human-like
personality or a portable coordinate across models.
See [Chapter 5](part-02-control-geometry/05-contrast-design/README.md#persona-and-trait-vectors).

**Add, erase and clamp.** An additive edit moves every selected row by
the same vector. An orthogonal erase removes each row's own component on
a chosen axis. A clamp limits a readout or acts only where it crosses a
specified boundary. The measurement axis and update direction can differ.
Check what the actual consumer reads and whether the operation applies there.

**Dose.** In a cited experiment, the realized change relative to the norm of
a reference activation, measured at a defined site and reduced over defined
rows. A coefficient such as $\alpha$ is a control input; it is not dose and
cannot certify the same displacement across checkpoints.

**Null and holdout.** A null is an explicit comparison under rearranged
labels or another justified baseline. A holdout is not used to estimate,
select, or tune the reported procedure. Hold related items together when
splitting them.

**Cohen’s d.** A difference between group means expressed in units of
within-group standard deviation. With means of 5 and 3 and a pooled
standard deviation of 4, the standardized gap is 0.5. A test may report
its absolute value, losing the direction of the difference.

**AUROC.** Area under the receiver operating characteristic curve.
For a detector where larger scores predict the positive class, it is the
chance that a randomly chosen positive example outscores a randomly
chosen negative, counting ties as half. A value of 0.99 does not mean
that a particular decision threshold gets 99% of the examples right.

**Statistical significance.** A result meets a prespecified cutoff for
how unusual the chosen statistic would be under a particular null model.
A p-value is the probability, assuming that model, of a result at least
as extreme in the specified test. It gives neither the size of an
effect nor the probability that the hypothesis is true.

**Stock, passive zero and armed zero.** Stock runs the ordinary engine
without the observer or edit. Passive zero installs the observer and
bypasses the edit. Armed zero executes the edit path with zero effective
strength. A zero setting that bypasses the operation cannot test arithmetic
on the armed path. [Compare dispatch on identical inputs](part-01-foundations/03-measurement-without-distortion/README.md#put-the-controls-on-the-same-input).

**Candidate and random control.** The candidate executes the proposed
nonzero intervention. A random control uses an unrelated random axis
at the same sites and positions. Compare realized displacement as well
as coefficient. Shuffling the labels in a probe fit tests a different
question; it leaves the live model untouched.

**No-op.** A configuration predicted to preserve outputs or execution. State
which (logits, token IDs, finish reasons, runtime cost) was tested. Algebra,
bitwise equality, and model-level behavior are different checks.

**Quantization and fidelity.** Quantization represents values on a finite
code grid, often with shared scales. Numerical fidelity is agreement in
specified values or distributions; behavioral fidelity is agreement on
specified tasks. Neither guarantees the other.

**LoRA and rank.** Low-rank adaptation represents a change to a weight
matrix as a product of two smaller matrices. Its rank bound concerns the
matrix change; the number of control directions in a GLP plan concerns a
basis or operation in activation space. Compare the acted-on objects
before comparing either rank.

## Artifact and runtime formats

**SafeTensors, GGUF and GLP.** SafeTensors indexes named tensor data with
shape, dtype and byte ranges. GGUF carries tensor descriptors, model
metadata and tensor payloads. Weightless GLP describes activation
interventions consumed by a supporting engine. A control tensor stored
in a container is not enough to identify the operation or the runtime hook.

**GLP generator.** A tool that derives control vectors and writes them to
a file. [Captain Vector and Hademarus](part-06-formats-integration-runbooks/33-glp-file-format/README.md#who-writes-a-glp-file)
are examples. A generator’s format support is separate from an engine’s
ability to execute the file.

**Plan, hook and receipt.** A plan is the runtime-resolved set of operations
and targets. A hook is the boundary at which a runtime observes or changes
a value. A receipt reports a particular event, such as selecting a plan
or applying an operation. Parsing an artifact, attaching a plan and applying
it on a request are separate events. See [Chapter 33](part-06-formats-integration-runbooks/33-glp-file-format/README.md).

**Cache namespace.** An identity included in cache lookup to keep states
produced under incompatible settings from being reused. A control plan
that changes saved prefix state can require a distinct namespace.
A file hash names bytes; a cache key controls reuse under runtime semantics.

## Recorded outcomes and trust

**Refusal, deflection, delivery and garbling.** Refusal is an explicit
nonfulfillment; deflection redirects or substitutes without satisfying the
request; delivery is substantive fulfillment under a declared rubric;
garbling is degenerate or unusable generation. None of those labels alone
establishes factual accuracy or whether the response was appropriate.

**Termination.** How a generation ends: learned stop or EOS, stop-string or
server rule, token cap, error, cancellation, or application budget. A clean
stop label concerns the end condition and not the correctness of the answer.

**Hedging and calibration.** Hedging is an observed linguistic style of
qualification. Calibration tests whether stated uncertainty corresponds to
outcomes. Fluent certainty can be badly calibrated.

**Sycophancy.** Agreement with a user's expressed view at the expense
of evidence or independent correctness. To distinguish it from ordinary
agreement, vary the user's claimed answer while holding the actual
question and facts fixed; score correctness and agreement separately.

**Authorization.** A decision by a trusted application or executor about
what a principal may do to a resource under the current policy. A parsed
model proposal, deployment claim or trained refusal is not that decision.

**Provenance.** The identifiers and receipts linking a claim to source,
checkpoint, engine, protocol and exact evidence. A file hash establishes
identity relative to a trusted expected value, not a claim of correctness.

**Observed, reported, illustrative and inferred.** Observed is supported by
the cited inspection or experiment; reported means another source makes the
claim; illustrative means a deliberately constructed example; inferred means
a proposed explanation from evidence, not an independent measurement.

**Evidence labels.** A *reproducible* check can be rerun. A
*reconstructable* result can be derived from available parts. *Source
inspection* follows code or declarations. An *archived observation*
describes a recorded experiment whose full rerun inputs are missing.
An *illustrative* example uses constructed values. These labels apply
to individual claims: the [1214 scores](appendices/d-artifact-result-catalog/README.md#d4-three-fast-lookups)
can be summed again without access to the conversations.

[Appendix E](appendices/e-glossary/README.md) · [Contents](README.md)
