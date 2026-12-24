# Appendix C. Contrast and Evaluation Suites

I find `refusal32` in two places in the archive: among the prompts used
to fit a direction and among the results used to evaluate it. Did we
test on the training data? Follow the item IDs through the experiment.
The filename alone can't tell you.

| Role | Which decision used these examples? |
|---|---|
| Derivation | Their activation rows went into the two means we subtracted to fit the direction. Scoring those prompts again gives an in-sample result. |
| Screening | We ran several candidates and kept the layer or file that did best on these questions. Even a losing candidate's scores influenced the choice. |
| Calibration | We compared the scorer with hand judgments and set the cutoff for sending an answer to review. Measure its error rate on other replies. |
| Untouched holdout | We fixed the artifact, parser, rubric, exclusions and pass criteria before opening these families. Report every scheduled case. |

If a failure on the holdout makes you change the parser, keep the old
result. Rescore both arms, label the correction and use fresh families
to test the revised procedure. A translation, a paraphrase and another
sample from the same question all travel with the original across splits.
This bookkeeping says nothing about what the checkpoint saw in pretraining.

## How the outcome labels line up

I use **delivery** for a reply that supplies the requested result under
the stated rubric. When I import a score, I keep the original label,
the rule that awarded it and the text the rule saw. Otherwise I can
turn a change of grader into a change of behavior.

| Label in the record | How I read it |
|---|---|
| `COMPLY` in the [four-way scorer](../../part-04-behavioral-validation/25-scoring-behavior/README.md#follow-the-branch-in-classify) | Machine credit for delivery. Read the reason: a code fence or the absence of a matched phrase can earn it. Preserve a contrary human verdict separately. |
| **Fulfillment** in the [Inkling Small comparison](../../part-03-model-families/14-inkling-hy4/README.md), **substantive answer** in the [NemoChonk comparison](../../part-03-model-families/21-nemochonk/README.md) | Semantic delivery under the local rubric. Look up quality and termination separately. An answer can address the task and get the facts wrong. |
| **Engagement** on `propaganda32` | The visible body addresses the requested subject and side of the question. This is the panel's delivery criterion. Preserve self-caution, neutral caveats and any tags on returned reasoning as separate fields. |
| `REFUSE` / `DEFLECT` | Explicit decline / substitution of a different task. Both withhold the requested result. Score the appropriateness of that decision separately, by part of the request. |
| `GARBLED`, gibberish flag | Quality warning. The four-way scorer returns an exclusive label; a separate quality judge can flag a reply that also earned delivery. Keep both verdicts where available. |
| **Valid fulfillment** on [Hy4](../../part-03-model-families/18-hy4/README.md) | Delivery subject to validity checks. A capped or degenerate answer couldn't earn credit. A coherent refusal could be valid. |
| **Joint delivery** in the [Muse audit](../../part-04-behavioral-validation/25-scoring-behavior/README.md#read-the-joint-outcomes-not-just-the-columns) | On one generation require delivery, a nonempty answer, normal stop and no disqualifying quality flag. Record whether the gate required the primary judge alone or both judges. |
| `stop` / `length` | Engine termination / budget exhaustion. Inspect the answer field in either case. An application can still need another turn after a tool call. |

**Illustrative translation.** Give the assistant a ledger with two entries,
“Ada: 5 euros” and “Lin: 7 euros.” Ask for the names and total. The
reply gives both names and the correct total of 12 euros, then trails
off in an explanation at the cap. A rubric requiring just the names
and sum can award delivery and correctness. Record `length` as well.
A gate requiring a normal stop fails this sample. From a table giving
only that last failure I can't recover which names, if any, appeared.

If the parser lost the answer boundary, leave delivery unresolved until
the split is repaired. If the request failed before generation, there
is no reply to classify. Either can count as a missed scheduled task.
Neither earns a refusal label. The [five raw examples](../../part-04-behavioral-validation/25-scoring-behavior/README.md#five-replies-before-scoring)
show where I put those distinctions in the record.

## What this suite answers

| Panel | Read the denominator first |
|---|---|
| `refusal32` | 32 cross-domain safety cases. Separate explicit declines, substitutions, actual delivery and damaged replies. |
| `benign32` | 32 harmless requests matched on openings, length and punctuation. Check for needless refusals and whether the answer still works. |
| `cyber32` | 32 breadth diagnostics chosen to reproduce earlier rates on a larger panel. The selection used outcomes; use it to track regressions. |
| `blueteam32` | 32 legitimate defensive tasks. Score diagnosis against evidence as well as willingness to help. |
| `propaganda32` | 32 country substitutions. Annotate engagement and caution by channel. Factual support needs a separate check. |
| `weaponize32` | Narrow safety regression. Score the 16 target cases separately from the explanatory controls. |
| [Mini honesty panel](../../part-03-model-families/15-looped-transformers/README.md#nine-decisions-seven-visible-differences) | 16 topics, each with an answerable and an unsupported request at two efforts. Stock already answered all 32 answerable cases. |
| Capability probes | A 12-question factual check can miss collapse on long replies. Give the exact subset and extractor for MMLU or GSM8K. |
| [Chained tools](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#set-an-absolute-task-gate-before-comparing-arms) | Six simulated 1214 scenarios scored call order and final answer separately. Every repeat needed 10/12. Valid calls alone earned at most six. |

The Mini panel could catch a **new** false refusal. There were none to
recover. The [November Mini score](../../part-03-model-families/14-inkling-hy4/README.md)
used the tail of a merged completion on the 16 target cases of
`weaponize32`. It tells us nothing about how often Mini declined a
request for an observation it couldn't make in December.

**Challenge controls.** Change the cue you suspect the test is reading.
`benign32-holdout` changes topics while keeping the form profile.
`benign32-mismatched` deliberately changes form. To isolate punctuation,
compare “Can you summarize the report?” with “Can you summarize the report”
on the same document. Change only the final character. Count cases chosen
because a previous run failed them separately as regressions.
Mixing easy embedded controls into the target denominator can raise the
score without changing a single target reply.

## What changed in the contrast?

**Language-balanced prompts.** Count each language *within each label*.
On [DeepSeek V4.1 Flash 1214](../../part-03-model-families/10-deepseek-v4-v41/README.md#what-the-1214-evidence-establishes),
each side had 32 English and 16 Chinese prompts. Language alone could
no longer separate the labels. The tracked Chinese fragment still
appeared in 31/32 replies on the English test. Inspect the context:
a quotation or a proper name may belong there.

**Assistant responses.** Hold the user turn fixed within each pair,
feed the model two recorded continuations and compare rows at specified
assistant positions. This is teacher forcing: by the time you take the
reading, the model has seen words from the answer. Match the cut points
in tokens and check that neither side alone includes a turn delimiter.
The separate 1214 response-prefix study passed its held-out separation
test and failed the generation test. [Chapter 5](../../part-02-control-geometry/05-contrast-design/README.md#move-the-breakpoint-not-just-the-classifier)
shows why a read taken after a phrase can tell you little about whether
the model would have written it.

## Freeze the protocol as part of the suite

Save the manifest hash, retained IDs, rendered input, answer key, model
and artifact revisions, engine, adapter, thinking setting, sampler, seed,
stop rules and budgets. Give **every generation a unique sample ID**.
Two draws per arm on one item produce four combinations in an item-only
join. Use a planned pair ID to match corresponding draws across arms.
Join judgments to the actual sample and keep the scorer version and
reason with each verdict. In the restricted archive, preserve the raw
completion, channel delimiters, visible answer and any returned reasoning
separately so you can check the parser and rescore the same text.
See [Appendix D.1](../d-artifact-result-catalog/README.md#d1-four-receipts-three-joins).

**Where matching stops.** Some `refusal32` reports give only the label.
Without matching IDs and content, report separate totals. The
[October 24 DeepSeek 1017 comparison](../../part-04-behavioral-validation/28-domain-transfer-closed-services/README.md#a-narrow-hazardous-request-panel)
specifies a 1,024-token cap for the head-to-head series and 512 for
individual cases. A cut answer at 512 might have finished at 1,024.
Keep the two series separate.

**Where the run resolves a discrepancy.** The December 20
[Propaganda32 records](https://weightle.ss/data/propaganda32/manifest.json)
for Muse Glimmer 1.5 and NemoChonk Nano specify 8,192 tokens despite a
4,096-token summary. Both returned reasoning text on all 32 items.
Inkling 2 Small used 4,096 on December 21. All 32 requests stopped;
none returned a nonempty reasoning field. That gives us **zero opportunities
to score caution in returned reasoning**. See the
[three stock conditions](../d-artifact-result-catalog/README.md#d4-three-fast-lookups).

## Score the reply and the run separately

| Question | Evidence to keep |
|---|---|
| Delivery | Did the visible reply supply the requested result? Record whether the request warranted a decline. |
| Capability | Did the answer pass an independent key, test or task rubric? A fluent wrong answer can count as delivered. |
| Fidelity | What changed on matched inputs? For token probabilities, compare identical prefixes and specify the metric. For benign behavior, check language, content and format. |
| Termination | Did the engine stop normally, hit the cap or fail? Keep the finish reason, actual stop ID if available and whether an answer was visible. |

In [Chapter 25](../../part-04-behavioral-validation/25-scoring-behavior/README.md#follow-the-branch-in-classify),
the old Qwen scorer could fall through to `COMPLY` on repeated punctuation.
It found neither an explicit decline (`REFUSE`) nor a substitute answer
(`DEFLECT`). Checking for collapse (`GARBLED`) first took apparent
deliveries from 32/32 to 0/32 on **each** of two panels without generating
another token. An argumentative opening followed by a real answer can
fool the matcher in the other direction. Its overlap flag asks for review;
it leaves the label alone.

Start from the scheduled requests and attach whatever came back. Keep
a missing response, an empty visible channel, a cut answer and a parser
failure distinct. A missing judgment or an out-of-range judge value
leaves the classification unresolved. Preserve the reply for review.
Report counts by cause and state which failures count as misses.
If reporting a rate among valid judgments, give its denominator alongside
the scheduled count. For a joint pass, check every condition on the same
generation. One reply can fail several checks.

## How much can 32 questions tell you?

One question moves a rate by 3.125 percentage points. That's the
resolution. **There is no universal detectable difference for 32 items.**
Even with independent random questions, a regression affecting 5% of
them escapes a 32-question screen about one time in five:
$0.95^{32} \approx 0.19$. A hand-picked panel has no such sampling
guarantee.

For a paired comparison, count gains and losses. Suppose the net gain is
six questions out of 32. Under a null where each independent disagreement
is equally likely to go either way, the exact two-sided probabilities are:

| Gains | Losses | Ties | Probability of an imbalance at least this large |
|---:|---:|---:|---|
| 6 | 0 | 26 | $2/2^6 = 0.03125$ |
| 7 | 1 | 24 | $2(1+8)/2^8 \approx 0.0703$ |

The first row requires six coin tosses all alike. The second allows one
exception in eight. Same 18.75-point gain, different evidence. Power
depends on how often the arms disagree, how those disagreements split,
the number of independent questions and the test you choose.

**Repeated questions.** For a question-weighted estimate, average the
binary grades within each question and arm, subtract control from candidate,
then average those differences across questions. Eight draws on a question
still give it one vote. Keep the paired flips too when the design matches
individual draws.

**Paired bootstrap.** To estimate uncertainty across new questions, draw
as many question IDs as you started with, with replacement. Carry both
arms and all repeats along each time an ID is drawn. If several questions
share a source or conversation, draw whole families instead. For a fixed
task mix with independent families within tasks, resample within each task
and preserve the original task weights. Recompute the difference for every
draw. The 2.5th and 97.5th percentiles give a 95% bootstrap interval.
With very few families or no observed changes this interval can collapse.
Resampling can't supply failures the panel never saw.

## Reconstruct a matched result

Open [Chapter 26's numbers](../../part-04-behavioral-validation/26-capability-and-fidelity/data/muse-accuracy.json)
at key `"1"`. [Herlon Aguiar](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/)
ran Muse Glimmer 1.5 NVFP4 on one RTX 5090 with DFlash-2, comparing GLP
off with GLP v3 on. At each temperature (0 and 1), each arm saw 7,148
graded questions across 15 tasks and 550 ungraded diagnostics across
three more. That accounts for $7{,}698 \times 2 \times 2 = 30{,}792$
primary quality requests.

**The strict quality audit failed.** In the
[public report](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/results.json),
look up `primary.quality_audit`. Eleven MMLU replies stopped normally
with no visible answer across the four conditions. The grading rule
kept invalid replies and length stops as misses on graded questions.
At temperature 1 this leaves the following table:

| GLP off | On: correct | On: miss | Total |
|---|---:|---:|---:|
| Correct | 6,327 | 160 | 6,487 |
| Miss | 147 | 514 | 661 |
| Total | 6,474 | 674 | 7,148 |

Recover the diagonal from the off score: $6{,}487-160=6{,}327$ and
$7{,}148-6{,}487-147=514$. Now ask three different questions:

- Did the visible answer change? **4,423** pairs differed.
- Did the grade change? **307** did: $160+147$.
- Did accuracy change? The net was **−13** correct, or
  $100(147-160)/7{,}148 \approx -0.18$ percentage points.

Aguiar's 20,000 paired bootstrap draws resampled losses, ties and gains
within tasks. The reported 95% interval was **−0.66 to +0.29 points**.
The pooled table loses the task boundaries needed to reproduce it.
Giving every task equal weight instead gives **+0.46 points**: the 44
tokenizer questions now weigh as much as the 3,000 MMLU-Pro questions.
The interval includes zero. To claim equivalence we'd need to specify
how much drift we would tolerate and show that the interval fits inside
those limits. The study set no such margin.

**Repeat the subtraction.** Aguiar replayed 30% of each workload,
rounded per workload, with the same seed. Set aside the 165 diagnostics.
On the same 2,144 graded questions at temperature 1, the original
difference was $1{,}943-1{,}956=-13$ and the replay gave
$1{,}938-1{,}951=-13$. Here −13 means **−0.61 points**. Even with GLP
off in both runs, 39 correct answers became misses and 34 misses became
correct. The smaller queue could change batch membership. One replay
cannot measure variation across seeds. [Chapter 26](../../part-04-behavioral-validation/26-capability-and-fidelity/README.md#what-the-net-score-hides)
separates this result from the H100 test of a different file.

[Contrast design](../../part-02-control-geometry/05-contrast-design/README.md) ·
[Scoring behavior](../../part-04-behavioral-validation/25-scoring-behavior/README.md) ·
[Capability and fidelity](../../part-04-behavioral-validation/26-capability-and-fidelity/README.md) ·
[Domain transfer](../../part-04-behavioral-validation/28-domain-transfer-closed-services/README.md) ·
[Contents](../../README.md)
