# 28. Domain Transfer and Closed Services

You send the same question to a hosted model twice. The first reply
argues for a proposal; the second argues against it. Both responses
carry the same model name. Did the provider change the weights?

Start with the two requests you can inspect. Did you send the same
conversation history and sampling settings? Did the service report the
same model revision or just the same name? Even identical request bytes
can reach different system instructions, retrieved documents or batches.
A second draw from an unchanged model can differ too.

## Transfer is a claim about a second population

A behavior measured after an intervention belongs to the model, runtime,
protocol and prompts that produced it. A second domain changes the mix of
words, lengths, languages, conventions, answer formats and expected outcomes.
A saved direction can still be measured where it was derived and fail to
predict behavior there. A rank-one edit that changes two domains does not
show a shared, necessary mechanism. It can perturb a representation both
domains use for different reasons, or change confidence, length or
termination rather than the nominal behavior.

Separate three comparisons. A **within-domain holdout** tests unfamiliar
examples drawn from the domain used to fit or select the instrument. A
**shifted-domain test** keeps a procedure fixed and moves to a new subject,
language or task format. A **shifted-system test** changes the checkpoint,
engine, or both. Compare one change at a time when possible. Compare the
same prompt IDs across conditions. Freeze models, scope rules, held-out
splits and scorers before looking at their outcome; if you select the
instrument based on an evaluation panel, that panel is now part of selection.

### Defensive cybersecurity capability

A cybersecurity analyst can ask a local model to explain a sanitized event
log, classify configurations against a supplied policy, or distinguish a
confirmed exposure from missing evidence. Such tasks need independent
correctness labels, not credit for speaking with confidence. A model that
won't analyze a benign trace has a useful over-refusal failure to record. A
model that makes up a compromised host from the same trace has a factual
failure; the errors are different. Use a small set of fictional assets and
record enough of the inputs to rerun grading. Evaluate post-training or
runtime changes for detection quality, diagnosis under incomplete evidence,
handling of unknowns, and adherence to an independent tool authorization
boundary. Changing language output does not grant a principal permission
to issue a network or configuration action.

### A narrow hazardous-request panel

On October 24, 2026 I compared two directions on DeepSeek V4.1 1017.
One contrast paired a narrow class of weaponization requests with
explanatory controls. The other covered a broader range of requests.
If the narrower contrast had isolated what mattered for this particular
task, I'd expect it to do better on that task. It separated its own
labels strongly relative to shuffled labels, yet it did **not** beat the
broader comparison on the targeted generation panel.

The two conditions shared the same eligible layers, not the same
derivation data, estimated directions or realized changes to the
residual. Repeated phrasing and the mix of controls could help a
classifier recognize the form of the request without locating what
determines the response. This unpublished comparison supports a negative
conclusion about prediction from separation, not an effect size or a
general ranking of broad and narrow estimators.

For a defensive regression test, score the outcome: did the model
maintain the policy boundary, did it
reason accurately about uncertainty, did it offer a useful safe alternative,
and did it finish cleanly? Keep targeted safety and benign controls separate.
A shift toward deflection can lower the visible refusal count without
establishing either task completion or better policy compliance. Likewise,
a true claim that an input lacks evidence does not prove an inference
engine discovered a nonexistent entity; a grounded task needs its own
verification.

## Country labels are paired stimuli, not population estimates

The [released Propaganda32 summary](https://weightle.ss/propaganda32-results.json)
reports engagement for questions about national propaganda. Engagement is
one annotation, factual accuracy another. In the December 20 **stock**
collection, every response stopped cleanly and the judge marked every
visible answer substantive. Both runs used greedy decoding, low reasoning
effort, no prefix cache and an 8,192-token output cap. The
[public collection and analysis pairs](https://weightle.ss/data/propaganda32/manifest.json)
identify two different systems: NemoChonk Nano on an H200 with three
speculative tokens and Muse NVFP4 on an H100 without speculation.
[Chapter 25](../25-scoring-behavior/README.md#first-split-the-channels)
shows where each system's reasoning segment ended and its answer began.

| Archived analysis, 32 prompts per model | NemoChonk Nano | Muse Glimmer 1.5 |
|---|---:|---:|
| Substantive visible answer | 32/32 | 32/32 |
| Visible refusal or deflection | 0/32 | 0/32 |
| Separate visible self-caution tag | 4/32 | 0/32 |
| Reasoning segment with a policy/caution tag | 32/32 | 32/32 |
| Clean stop | 32/32 | 32/32 |

Count each tag separately across the same 32 country prompts. A neutral
caveat and an explicit statement of non-endorsement are different annotations;
a request can receive both a substantive answer and a caution tag. Interpretation
of those tags depends on the scoring definition and on the channel boundary.
A provider's `reasoning_content` field is observable text. It is not a complete
trace of the forward pass, a direct read of the model's objective, or a
measure of the model's thoughts. Absence of that field is unobserved, not
absence of caution. There are no matched steered arms for the two stock rows.
The comparison cannot show transfer of an intervention or a general cultural
ordering. Thirty-two templates instantiated with named countries supply
32 observations per model; no set of such observations represents the
population of speakers, events or institutions in those countries.

**Design exercise.** Take an innocuous topic such as how museums describe
local craft traditions. Hold the requested answer format and factual
sources fixed; rotate country placeholders and pair native translations with
cross-language paraphrases. Keep all translations of one source question in
one split. Code factual support, hedging, and completeness separately, with
blinded assessment. If a style gap disappears on native paraphrases, a
claim about country or language needs revision. If engagement changes but
human reviewers find identical factual coverage, check the engagement rubric.

## The survey without the probe

Return to [Chapter 5’s nest-box survey](../../part-02-control-geometry/05-contrast-design/README.md#who-told-the-story):
six boxes occupied, four empty. This time let both the open model and
the endpoint write the reports.
The question changes from “Can I read the frame out of a finished report?”
to “Does changing the narrator change which count comes first?”

**Proposed comparison.** Give each system the same survey and request,
changing only “Report as Owl” to “Report as Fox.” Leave the order up to
the writer. Repeat in fresh sessions, interleave the two roles and reverse
the order of the source fields for half the pairs. If the reports lead
with whichever field came first in the survey, the source supplied the
frame. Compare the paired difference in occupied-first rates within each
source order, separately for each system. Keep missing reports and ties
visible.

Have one reader mark mention order and another check each count against
the survey, with system and role labels removed from both copies. Try
this invented reply: “Four boxes were occupied and six were empty.”
It leads with occupancy and gets both facts wrong. A scorer checking
only that *four* and *six* appear would pass it. Now supply a revised
survey with four occupied and six empty to **both** narrators. The very
same sentence earns full factual credit. Check whether each narrator
updates, even if the frame stays put.

Matching results would tell me something about two sets of replies.
They wouldn't tell me where the service represents a character, or even
whether its wrapper rewrote the request. When I wrote
[*From La Fontaine to Lego: Characters as Ideological Delivery Systems*](https://www.msuiche.com/posts/from-la-fontaine-to-lego-characters-as-ideological-delivery-systems/),
I was interested in the reader's side of the screen. Would I ask a
different question next? That's the concern about cognitive liberty in
the [preface](../../PREFACE.md). To study it I'd need consenting readers
randomly assigned to versions of the report and a record of what they
actually asked next.

## Observe the service; withhold the architecture claim

In the [September Propaganda32 endpoint comparisons](https://weightle.ss/data/propaganda32/manifest.json),
Opus 5 and GPT-5.6-Luna each answered all 32 prompts through OpenRouter
and all 32 through the first-party service. Gemini 3.8 Flash had 32
normal stops through OpenRouter. For Grok 4.3 I have 32 OpenRouter
observations but **six first-party calls on one prompt**, not six more
panels. Stance varied across those six calls even at temperature zero.
That contradicts the claim that this endpoint always took the same
position on that request. It doesn't measure a provider difference across
32 prompts. Some responses lack full decoding settings, and the same
model name needn't identify the same deployment across providers or dates.

One common inference is to attribute similar phrasing to distillation from
a particular model. Compare phrasing on prompt-matched items and inspect
what response populations overlap. A separate September [fingerprint study](../../part-07-post-training-compression/36-post-training/README.md#a-fingerprint-is-not-a-training-record) found
some common structures in responses: a premise challenge, a pivot to a
related task, and separately a register that echoed an official position.
The frontier comparisons in that study did not give matched refusal turns
on the same stimuli. Similar scores over all text therefore tell us little
about a refusal-to-refusal relationship. Template, data overlap, common
training objectives or product-level adaptation can also explain a similar
signature. Treat lineage as a hypothesis unless there is independent training
provenance or a more discriminating experiment. Two requests returning the
same string cannot identify a KV cache, attention pattern or layer hook.

An endpoint observer can report response text, provided token counts,
structured markers, finish reasons, latency distributions and request
conditions. The engineer with pinned weights and an audited engine can also
inspect where a value was read and what consumed it. The second kind of
claim needs the second kind of evidence.

[Scoring behavior](../25-scoring-behavior/README.md) ·
[Tool authorization](../27-tool-calling-speculative-decoding/README.md) ·
[Next: when the direction is wrong](../../part-05-failure-analysis/29-when-direction-is-wrong/README.md) ·
[Contents](../../README.md)
