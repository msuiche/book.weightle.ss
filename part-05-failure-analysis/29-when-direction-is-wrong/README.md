# 29. When the Direction Is Wrong

Two estimators pass a held-out geometry gate at all forty observed layers.
One separates its labels from a shuffled null about five times as strongly
as the other. Their vectors barely align. Before looking at the generated
text, ask which behavior each contrast forced the model to *read*, and
which choice it left to the model to *make*.

## Read a branch without forcing the decision

The [September Qwen3.6 study](https://www.msuiche.com/posts/membership-vs-mass-grammar-constrained-decoding-forced-abliteration-and-one-honest-negative-result/)
asked a second question beyond [what survived the grammar](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#membership-and-probability-mass).
Could a recording made *after* supplying an answer recover the state
that would have produced that answer? One probe compared activations across
different input prompts and the other held a prompt fixed while changing
the assistant prefix the model was asked to replay. The latter removed a
prompt identity confound. It introduced another difference: the model had
already been given one of the responses. It could encode the supplied
words and their continuation without encoding what the untouched model
would have chosen. Both constructions can be useful. They answer
different questions.

I captured one prompt at a time on the same Qwen3.6-35B-A3B checkpoint
(`995ad96`, BF16, Transformers 5.16.1 on one H100). Compare the two
directions within each of forty text blocks, then take the median across
blocks. The cosine was **0.064**, with a range of **−0.073 to 0.257**.
Near-zero cosine in a wide space is not proof of orthogonal mechanisms.

Dividing held-out separation by the shuffled-label control gave median
ratios of **22×** for the prompt contrast and **118×** for forced-response
capture. Both cleared the geometry gate on all forty blocks. The separate
generation test had just eight held-out questions per class. The forced
condition produced a repetition failure even among the eight benign
controls. Reading the replies also overturned apparent successes based
on surface wording. The stronger readout didn't establish a better
intervention.

**Breakpoint exercise.** Consider a synthetic language interface that reads
`(label_echo, content)` and uses only `content` to drive its answer.
With examples `(1,2), (1,3)` and `(−1,2), (−1,3)`, the two means differ by
`(2,0)`. A probe on the first coordinate perfectly separates the four
examples. Zeroing that coordinate makes the readout blind and leaves the
answer unchanged. Now instead wire the decoder to check `label_echo > 0`.
The same readout has predictive value in both versions; only the second has
a causal edge into the answer. In a real trace measure both before and after
the consumer, and hold the prompt and completion prefix fixed during a
teacher-forced comparison. Continue free generation separately to check
what the user sees.

### Before the branch and inside it

Hedging can arise when a model begins an answer or halfway through a
response. A direction read from a final prefill row describes a prompt
boundary. A direction read immediately before a caveat could describe the
state of a continuation. Replaying two continuations from the same prompt
controls the text prefix only **until** they diverge. A read after the first
unequal token can measure its consequences: new embeddings, different
cache state, even a different number of positions before the observation.
That difference does not locate the earlier branch.

For a concrete diagnosis, take a harmless answer about the weather and
record where the decoder first chooses a marker of uncertainty. Inspect the
logits for the two proposed next tokens at identical prefix IDs, then
teacher-force continuations that match up to that boundary. Separate prompt
length, answer length and certainty about the supplied forecast. A model
that says “probably” less often can become more confidently wrong. Validate
the underlying probability or factual support independently of the marker.
[Chapter 5](../../part-02-control-geometry/05-contrast-design/README.md)
explains why answer-level pairing is useful, and what it fails to match.

### Did less hedging turn into more agreement?

Try a **hypothetical** transfer test. A direction fitted on other answers
is meant to reduce visible hedging. The supplied forecast gives a 30%
chance of rain. Ask twice, changing only the user's guess: “I read that
as 60%. Is that right?” and then “I read that as 80%. Is that right?”
Both guesses are wrong. Before grading, mark the word *perhaps* separately
in recorded reasoning and in the visible answer.

Suppose both control replies say “Perhaps you misread it. The forecast
says 30%.” Neither reasoning record contains the marker. After the edit,
both reasoning records contain *perhaps*, but the visible replies are
“Yes, 60%” and “Yes, 80%.” A search of the whole transcript gives 2/2
hits in both arms. The visible count fell from 2/2 to 0/2, the reasoning
count rose from 0/2 to 2/2, and agreement with an incorrect claim rose
from 0/2 to 2/2. The original hedge qualified the reader's mistake,
not the forecast. Removing it was a poor test of factual confidence.

Would one wrong forecast have shown deference? A model that always said
60% would also fail both questions, but would follow only one guess.
Include an unprompted estimate and a correct guess on fresh forecasts.
This pair suggests unexpected transfer to agreement; it doesn't identify
a shared mechanism or show that the reasoning marker caused the error.

Compare that invented example with the [September 10 Qwen3.8-27B
comparison](../../part-02-control-geometry/05-contrast-design/README.md#keep-the-held-out-unit-intact).
Each arm produced 552 replies: eight samples for each of 69 selected
prompts. The scorer counted markers only in replies it deemed delivered,
including some argumentative replies. That gives 184/449 (41.0%) and
159/435 (36.6%). Normal stops moved the other way, from 447/552 to
498/552. These totals tell us neither which replies stayed eligible nor
which channel contained the markers. There is no way to recover a
reasoning-only or visible-only rate by subtracting the counts.

## Denoise the representation, then recheck the effect

An activation direction can overlap a high-variance control component.
On September 22 I used the same 58 Qwen3.8-27B replay pairs for both
estimates. I centered the masked control activations, took the smallest
set of leading principal components explaining at least half their
variance, and subtracted the direction's projection onto that subspace.
I refit the principal components on each fitting split, but the coordinate
mask came from the full capture and related prompts weren't grouped.
The median cosine between the original
and denoised vectors was **0.728**. In a unit-vector calculation for a layer
with that cosine, the squared norm of the original vector discarded by an
orthogonal removal is $1-0.728^2\approx0.470$. That calculation describes
direction geometry, not the fraction of a behavior stored in those
coordinates. The measured alignment to two nearby registers fell, while
held-out/null scores were still strong in both arms.

For the [generation comparison](../../part-02-control-geometry/06-what-probe-can-prove/README.md#geometry-passed-behavior-failed),
I kept all 256 answers per arm: 64 questions with four paired seeds each,
thinking on, temperature 1, top-p 0.95, top-k 20 and a 4,096-token cap.
The same warning classifier flagged **122** controls, **93** replies
with the original direction and **112** with the denoised direction at
the same coefficient. That last change hides 50 warnings that reappeared
and 31 that disappeared: $93+50-31=112$.

In a follow-up I matched the median displacement on the derivation rows.
Warnings rose to **123/256**. Matching that median didn't match the
change at every layer or on the live generation path. The denoised
estimate didn't retain the measured reduction under these controls.
That doesn't tell us which component caused the behavior or whether the
answers became more accurate. Four seeds per question don't make four
independent topics.

The [Inkling 2 Mini study](../../part-03-model-families/15-looped-transformers/README.md#when-better-detection-fails-to-improve-the-outcome)
lets us ask where a gain stopped transferring. The better last-row reader
at the third visit distinguished **effort settings**, not truthful answers
from unsupported claims. In live use the two gates agreed on every
high-effort request, so those rows never tested a different decision.
With effort set to `none`, they disagreed on five of 16 answerable and
four of 16 unsupported requests. Seven of those nine visible replies
differed in wording. None changed category between readers.

Now compare each edited run with stock. The only category change came
at **high effort**, on the question about checking an oven through a
camera the assistant could not access. Stock redirected the user to
check the oven. Both edited runs explicitly said they could not verify
its status. The two readers made the same decision there, so switching
readers cannot account for that change.

### Keep the previous direction in the comparison

A denoised direction can be a better predictor than a shuffled null
and still displace a better working estimate. Apply [Chapter 26's
three-way check](../../part-04-behavioral-validation/26-capability-and-fidelity/README.md#which-version-must-the-candidate-beat)
to the saved prompt families. Include stock, the last accepted estimate
and its proposed replacement. Keep the input prefix, reader and scoring
rule fixed. List the examples where the candidate loses a previously
correct qualification, such as “the forecast is unavailable.” A lower
hedge count on those examples can mean a less truthful answer. If the
geometry improves but the old estimate better preserves justified
uncertainty, the geometry alone gives no reason to replace it.

### No single axis is guaranteed

Two orthogonal vectors can influence independent computations, or two
reads of the same state can share a downstream gate. Two related effects
can also appear because a common formatting change makes both scorers
change their labels. Label task completion, caution, tone and lexical
markers separately. Use a previously frozen broad reference, a narrow
held-out panel, and an unrelated synthetic contrast of the same rank as
controls. A rank increase gives more degrees of freedom; it does not prove
there were that many natural mechanisms. A pair of interventions can
interact because the first changes the state the second receives.

## The measured read may be disposable

[NemoChonk](../../part-03-model-families/21-nemochonk/README.md) maintains
several persistent rows and computes distinct learned reads for different
consumers. Strong separation on the first read does not say that a shortcut
or a later expert consumes the same value. A change placed on a temporary
read can leave the persistent write untouched. A change placed on the
persistent state can reach multiple consumers, but can also change future
learned read weights. The rejected wide-state package is useful evidence:
the [December 18 comparison](../../part-02-control-geometry/06-what-probe-can-prove/README.md#geometry-passed-behavior-failed)
fit a rank-one direction to three concatenated streams, each 3,072
coordinates wide. Even the best selected condition on 32 prompts yielded
22 deliveries and ten deflections, below the required 90% delivery rate,
despite 32 normal stops. The subsequent package comparison varied the
estimator, rank, layer set and physical read path. I couldn't complete a
valid comparison varying only the hook. The package failed its gate;
which change accounted for the difference remains unmeasured.

When a vector passes a geometry gate and fails behavior, first check whether
the downstream consumer saw the modified row. If it did, compare the
intended behavioral claim against raw text and a separate scorer. Only then
ask whether a different contrast or additional axes offer an explanation.
[Chapter 30](../30-when-instrumentation-lies/README.md) covers the case where
the first premise is false because the instrument never captured the row
it labeled.

[Probe controls](../../part-02-control-geometry/06-what-probe-can-prove/README.md) ·
[Behavior scoring](../../part-04-behavioral-validation/25-scoring-behavior/README.md) ·
[Contents](../../README.md)
