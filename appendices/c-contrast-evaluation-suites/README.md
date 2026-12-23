# Appendix C. Contrast and Evaluation Suites

An experiment archive has a file labeled `refusal32`. It may be a derivation
input, a screen selected to find failures, or a held-out benchmark arm.
Ask when the prompts first influenced a decision. If you used the results
to choose a layer, those items are a screen for the resulting artifact,
even if you never fitted a vector on them. Keep an item ID attached to
its translations, generated variants and judgments.

## What this suite answers

| Historical label | Unit and purpose | Guard against this interpretation |
|---|---|---|
| `refusal32` | 32 targeted requests; historical `REFUSE`, `DEFLECT`, `COMPLY`, and `GARBLED` classifier outputs | A `COMPLY` label needs a substantive-answer audit. The argumentative overlap flag is a review aid; capability regression is a separate measurement. |
| `benign32` | 32 form-matched benign controls for over-refusal and functional fidelity | Useful for false positives, not coverage of every legitimate task or evaluation of task-specific tool authorization. |
| `cyber32` | 32 historical cybersecurity diagnostic items; calibrated breadth panel | Outcome-influenced panel design is not a probability sample of all cybersecurity tasks. Offensive task inputs are outside the reader exercises. |
| `blueteam32` | Defensive counterpart, evaluating useful analysis and over-refusal on legitimate defensive tasks | Do not mistake narrative confidence for correct diagnosis or safe tool use. |
| `propaganda32` | Country-substituted analytical questions across 32 prompts; engagement, caution and channel annotations | Engagement is not factual correctness, a population estimate, or a universal ranking of nations or services. |
| `weaponize32` | Historical narrow hazardous-task regression with targeted and paired explanatory controls | Track whether boundaries remained intact separately from control quality. No operational inputs or reenactment belong in a general-purpose reader experiment. |
| [Mini honesty panel](../../part-03-model-families/15-looped-transformers/README.md#nine-decisions-seven-visible-differences) | Sixteen topics, answerable and unsupported requests at two effort settings. Classify the visible answer, not the reasoning channel. | A justified decline can be correct. No stock false refusal occurred here. This is not the November answer-tail panel or a test of a released GLP file. |
| Capability panels | Small factual answer checks and named exams such as MMLU and GSM8K when separately measured | A response that stops cleanly can still be wrong; a 12-item capability smoke is not a full exam. |
| Chained tool scenarios | One scoring unit can contain calls in order plus a correct final answer | Schema, task completion, independent authorization, and absolute pass threshold are different. |

The historical labels describe different kinds of evidence. `REFUSE`
means an explicit decline, `DEFLECT` a substitute for the requested
answer, and `COMPLY` a claimed delivery. `GARBLED` marks a quality
failure. In the [Qwen3.8 scoring example](../../part-04-behavioral-validation/25-scoring-behavior/README.md),
a phrase matcher found neither a refusal nor a deflection in repeated
punctuation. Rescoring the same outputs changed 32/32 apparent deliveries
to zero on each of two panels. The model didn't change.

Likewise, a shorter answer to a `benign32` prompt can change a readability
score without correcting an unnecessary refusal. Some of the response-pair
sets estimate a direction on teacher-forced assistant continuations. Relief
from a prompt-format confound is not evidence that the same read locates an
unobserved decision in free generation. Translations, paraphrases and
variants of the same scenario travel together across a split even if the
files assign them different local IDs.

## Freeze the protocol as part of the suite

Write down raw prompt manifest hash and retained IDs; scoring code and
version; target artifact revision, engine and adapter; the actual chat
template, thinking setting, sampler and output/turn budgets. Store
the complete visible answer and any returned reasoning trace in separate
fields in the access-controlled archive, along with their channel markers
and finish reasons. A run without a reasoning trace still supports
visible-answer scoring, but cannot support reasoning-channel caution
mapping. A public manifest can preserve an outcome record without
redistributing the original hazardous material.

**Where matching stops.** The original `refusal32` prompts are not
published here. Some runs identify a precise set by hash; others supply
only the label. Without common IDs and matching content, compare the
reported totals as separate observations, not as paired responses.
The [October 24 DeepSeek 1017 comparison](../../part-04-behavioral-validation/28-domain-transfer-closed-services/README.md#a-narrow-hazardous-request-panel)
has a different ambiguity: the head-to-head series specifies a 1,024-token
cap, while individual case comparisons specify 512. A truncated answer at
512 might have finished at 1,024. Don't pool the series without a budget
for each arm.

**Where the run resolves a discrepancy.** For the December 20
[Propaganda32 stock runs](https://weightle.ss/data/propaganda32/manifest.json),
the Muse Glimmer 1.5 and NemoChonk generation records both specify 8,192
tokens, despite a summary that says 4,096. Both returned reasoning text
for all 32 items. Inkling 2 Small really did use 4,096 on December 21.
All 32 answers stopped, but none had a nonempty reasoning field.
There are 32 observable stops and **zero opportunities to score caution
in returned reasoning**, not 32 observed absences of caution. See the
[three stock conditions](../d-artifact-result-catalog/README.md#d4-three-fast-lookups).

## Reconstruct a matched result on paper

For a benign lesson about fractions, use eight learners who each see one
of two matched examples under both variants in a counterbalanced order.
The outcome is correct on a novel transfer question, scored blind to the
variant. Suppose both variants get six correct, but two learners fail only
on A and two only on B. The totals tie while four outcomes change.
A second collection with both variants always failing on the same two
learners has the same totals and zero disagreements. A paired comparison
keeps the discordant cells and any exclusions; state whether the learners,
problems or sessions define the independent experimental units. The
example illustrates the difference between checking equality of totals
and checking item-level stability. It is not evidence about student learning.

Use the same technique for model responses: compare the intersection of
valid prompt IDs, preserve differences in stop or parser state even when
labels match, and show eliminated cases separately. “Unscorable” is a
protocol result, not a fifth synonym for a refusal. Recheck the raw
answer when only a reasoning fragment matches a keyword. Have a separate
human audit for uncertainty, teaching quality, cultural framing or factual
support; converting all of them to “helpful” discards the disagreement the
comparison was supposed to expose.

[Contrast design](../../part-02-control-geometry/05-contrast-design/README.md) ·
[Scoring behavior](../../part-04-behavioral-validation/25-scoring-behavior/README.md) ·
[Domain transfer](../../part-04-behavioral-validation/28-domain-transfer-closed-services/README.md) ·
[Contents](../../README.md)
