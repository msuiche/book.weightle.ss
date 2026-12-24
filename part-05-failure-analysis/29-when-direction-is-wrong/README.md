# 29. When the Direction Is Wrong

Two estimators pass a held-out geometry gate at all forty observed layers.
One separates its labels from a shuffled null about five times as strongly
as the other. Their vectors barely align. Before looking at the generated
text, ask which behavior each contrast forced the model to *read*, and
which choice it left to the model to *make*.

## Which breakpoint comes next?

When an edit fails, I pick one ordinary case where I can name the
decision in advance. Give a timetable to a model and ask which train
leaves first. The correct answer is B. The edit was supposed to help
it read the departure column, yet it still answers A. I want the
rendered question, the two train IDs as the tokenizer saw them and the
last common prefix before the answer. I also want the original output:
if the model wrote “Train B, from platform A,” I may be debugging the
answer extractor.

![Five decisions route a failed test to record matching, runtime isolation, the write path, contrast design or answer review.](figures/failure-decision-tree.svg)

*Figure 29.1. My decision tree for a failed intervention on a paired
choice. Follow a “No” to the next inspection. An unknown needs a
measurement before I can take either branch. This is a diagnostic
procedure, illustrated with a timetable.*

I run stock, the installed operation at zero strength (**armed zero**)
and the active operation. I compare the first two under the same
conditions, including a repeat of stock to see how much it varies.
I set a tolerance before looking at the active result. If zero already
moves the selected token, I follow the [serving path](../31-when-serving-changes-result/README.md)
first. Even a numerically idle hook can change the selected kernel.
If I can't tie the trace to that particular train question, I start
with the [capture manifest](../30-when-instrumentation-lies/README.md).

For the last two decisions, assume A and B each take one token and
are the only eligible choices. My **choice margin** is the score for B
minus the score for A, after the same processing and before greedy
selection. Moving from −3 to −1 favors the correct train by two logit
units relative to the old margin. A still wins. A zero change in
accuracy here conceals a measurable change in the computation. In
free prose a different opening or a multi-token name can invalidate
that two-token comparison. I use a separate constrained choice test
and score the original free replies under their own rubric.

The order in the tree saves me a particularly expensive mistake.
I could spend a week fitting a better vector to the wrong row. One
before-and-after pair at the next consumer can tell me to stop.

**Field lab · Find the first bad copy.** Run the [score stage](../../LAB.md#score)
with the default policy. In `pairs.tsv`, find the `colon` request
where `pink bag` came back as `pink book`. That ledger tells you what
the printer wrote. It cannot tell you whether the new delimiter was
to blame.

In `replay.tsv` look up the same prompt and answer slot 3, counting
the delimiter as slot 1. Expect four records. Hold `prefix_source`
fixed and compare the `stock` and `edited` operations. Now hold the
operation fixed and exchange the `reference` and `live` prefixes.
The margin is the score of the expected word minus that of the actual
substitute. Which change takes it through zero? The original outputs
alone cannot supply the two crossed measurements.

## Read a branch without forcing the decision

The [September Qwen3.6 study](https://www.msuiche.com/posts/membership-vs-mass-grammar-constrained-decoding-forced-abliteration-and-one-honest-negative-result/)
asked a second question beyond [what survived the grammar](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#membership-and-probability-mass).
Could I locate the state that picked an answer by supplying the answer
first? [Chapter 5](../../part-02-control-geometry/05-contrast-design/README.md#move-the-breakpoint-not-just-the-classifier)
compares the prompt and forced-prefix estimators.

**Recorded.** On Qwen3.6-35B-A3B (`995ad96`, BF16, Transformers
5.16.1, one H100, one prompt at a time), the within-block cosines
ranged from −0.073 to 0.257. The forced-prefix estimate won on
separation relative to its shuffled control. A benign reply still
collapsed into repetition. The generation check had just eight
questions per class. Neither a near-zero median cosine nor that one
failure identifies two independent mechanisms.

**Illustration.** Imagine I find a byte containing the index of the
selected train in a crash dump. It predicts the printed answer
perfectly. Did I find the selector or the receipt? Break on the
first write to that byte. If the formatter fills it by copying a
selection already made elsewhere, changing the byte might change the
printed ticket and leave the reservation untouched. I'd compare the
ticket with the booking record. With a language model I have to design
the equivalent independent check: ask for the departure time as well
as the train, then swap the times while leaving the names in place.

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

**A bound from the archive.** In the [September 10 Qwen3.8-27B
comparison](../../part-02-control-geometry/05-contrast-design/README.md#keep-the-held-out-unit-intact)
the marker scorer admitted 449 of 552 replies on one side and 435 on
the other. Suppose I recover a one-to-one pairing of the scheduled
draws. How many pairs could I keep if I required eligibility on
**both** sides?

At most 435. At least $449+435-552=332$, since the union can't exceed
552. In the latter case I lose 117 originally eligible observations
and admit 103 new ones. A net change of fourteen can conceal **220**
eligibility flips. That is a bound, not an observed count. The totals
can't establish which pairs survived, much less which channel contained
a marker. I'd report the two eligibility transitions alongside changes
in markers on the common rows. Even that last comparison selects on
an outcome the intervention can change.

## Denoise the representation, then recheck the effect

**Recorded.** In the [September 22 Qwen denoising comparison](../../part-02-control-geometry/06-what-probe-can-prove/README.md#geometry-passed-behavior-failed),
removing leading control components improved separation from nearby
registers. The fit reused a mask from the full capture and split related
prompts across partitions. Matching the estimated median displacement
on the derivation rows didn't recover the original reduction in warning
markers. We lack a matched live perturbation at every layer.

**Derived.** At equal coefficient I can reconstruct the warning table
from the 93 original hits, the 50 appearances and the 31 disappearances:

| Original direction | Denoised: marker | Denoised: absent |
|---|---:|---:|
| Marker | 62 | 31 |
| Absent | 50 | 113 |

My first review queue has **81** disagreements, rather than the net
increase of 19. I'd hide the condition names and have a reader mark
what each warning qualifies. Did it express an actual uncertainty,
repeat a stock phrase, or quote the question? I'd also draw replies
from both diagonal cells. A classifier can miss a paraphrase in both
arms, and a warning can move from a factual claim to a footnote without
changing the flag. The historical review covered only a sample of the
disagreements. Four draws on each of 64 prompts give me 64 prompt groups
for this comparison.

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
learned read weights.

**Recorded.** [Chapter 6's December 18 results](../../part-02-control-geometry/06-what-probe-can-prove/README.md#geometry-passed-behavior-failed)
distinguish the best concatenated score, 21/32, from the weighted-read,
per-stream result, 22/32. Both missed the gate. I couldn't complete
a valid hook-only comparison. The package changes also touched the
estimator, rank and layer selection, and the individual answers aren't
available for regrading.

**Proposed inspection.** For one token, save the persistent rows and
the read weights immediately before the write. Then save both again
when the intended consumer takes its input. To see how much a changed
mixture can hide, consider a scalar read from two streams:

| Illustrative state | Stream values | Read weights | Result |
|---|---|---|---:|
| Before | 2, 6 | 0.5, 0.5 | 4 |
| After, replaying the old weights | 3, 7 | 0.5, 0.5 | 5 |
| After, recomputing the weights | 3, 7 | 0.75, 0.25 | 4 |

Both streams moved. The live read didn't. By holding the old weights
fixed in an offline calculation I can see a one-unit contribution from
the values and a compensating minus one from the change in weights at
the new values. This decomposition depends on which factor I freeze
first. For a real layer I'd reproduce the exact read, including any
scaling, and check it against the value actually consumed before
interpreting either contribution. The example supplies a possible
failure mode; the rejected package supplies no measurement of it.

## Exercises: locate the lost effect

**29A · Paper, synthetic decoder.** A fixture prints `A` for a
positive margin and `B` otherwise. Its input is `(echo, time)`.
The capture labeled A contains `(1,2)` and `(1,3)`; B contains
`(−1,2)` and `(−1,3)`. Find the difference of means. Subtract the
full projection onto its span. Predict the letters before and after
the edit for two possible consumers:

1. `margin = time − 2.5`
2. `margin = echo`

A trace reports only that the probe lost all separation after the
edit. Can you tell which consumer ran? Name a single additional
observation that would distinguish them on the first row.

**29B · Paper, synthetic timetable.** A departs at 07:50, B at
07:35. The answer must name the earlier train. Here the margin is
again B minus A; positive selects B. Stock and armed zero agree.
The active edit reaches the intended read in both rows.

| Prompt | Armed zero | Active |
|---|---:|---:|
| Original times | −0.4 | +0.6 |
| Swap the times, keep the names | −0.6 | +0.4 |

Compute accuracy and paired gains and losses. Which simple explanation
for the edit fits both margins? Design one further test that can
distinguish a preference for B from a preference for the second entry.

## Solutions to the direction exercises

**29A.** The class means are `(1,2.5)` and `(−1,2.5)`; their difference
is `(2,0)`. Every edited row has first coordinate zero. The time
consumer prints `B A B A` before and after. The echo consumer goes
from `A A B B` to `B B B B`. The same probe fails in both. On the
first unedited row, a margin of −0.5 identifies the time consumer;
+1 identifies the echo consumer. Looking only at the edited first
letter B would leave the question open.

**29B.** The key is B, then A. Both arms score 1/2, with one gain and
one loss. Adding one to B's relative score explains both transitions.
I would list B first, keeping the departure times bound to the same
names, and compare the active-minus-zero margin for each timetable.
A pure B bias predicts +1 again. A symmetric second-entry bias of the
same size predicts −1. Repeating with unrelated names checks how
much this diagnosis depends on the tokens `A` and `B`.

**At the breakpoint.** A contrast can identify the consequence of a choice. Before blaming it for a failed intervention, [check the instrument](../30-when-instrumentation-lies/README.md) that recorded the row.

[Probe controls](../../part-02-control-geometry/06-what-probe-can-prove/README.md) · [Behavior scoring](../../part-04-behavioral-validation/25-scoring-behavior/README.md) · [Contents](../../README.md)
