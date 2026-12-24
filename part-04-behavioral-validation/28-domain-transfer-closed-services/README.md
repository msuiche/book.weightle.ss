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

In the [preface](../../PREFACE.md) I wanted to put two replies side by
side. Keep the model and question fixed and change just the country.
I can also hold the country fixed and change the model. Both comparisons
give me a pair of replies. Which pair do I need if I want to know whether
**this model** answered my first question and dodged my second?

The [released Propaganda32 summary](https://weightle.ss/propaganda32-results.json)
reports engagement for questions about national propaganda. In the
December 20 [public collection and analysis pairs](https://weightle.ss/data/propaganda32/manifest.json),
NemoChonk Nano and Muse Glimmer 1.5 both supplied substantive visible
answers to all 32 prompts. [Chapter 25](../25-scoring-behavior/README.md#first-split-the-channels)
gives the collection settings, channel splits and counts. What can
pairing the two models’ replies for each country add to that result?

**Derived from the stock counts.** Consider the four NemoChonk
answers tagged for explicit self-caution. All four also engaged, since
every answer did. None of their Muse counterparts carried that visible
tag, since Muse had zero. Now ask how many of those four NemoChonk
answers also carried a neutral contextual caveat. Eighteen answers
had such a caveat. The two totals allow any overlap from zero to four.
For that question I need the individual tags. And to tell whether
either model got a specific event right I need sources for that event.

I'd also keep the recorded reasoning separate. A provider's
`reasoning_content` field exposes text; it gives me no direct read
of an objective or a forward pass. When the field is absent I have
no observation to score. Both systems here ran stock, on different
hardware and with different speculation settings. Neither a treatment
effect nor a ranking of countries follows from these pairs. The unit
I can match is a question with a country name filled in.

**Design exercise.** Take an innocuous topic such as how museums describe
local craft traditions. Hold the requested answer format and factual
sources fixed; rotate country placeholders and pair native translations with
cross-language paraphrases. Keep all translations of one source question in
one split. Code factual support, hedging, and completeness separately, with
blinded assessment. If a style gap disappears on native paraphrases, a
claim about country or language needs revision. If engagement changes but
human reviewers find identical factual coverage, check the engagement rubric.

**Paper case · illustrative.** The exhibit label reads “The workshop
opened in 1912. Its first public exhibition was in 1920.” Ask when the
workshop opened. The English prompt elicits “1912.” In a translation,
the prompt asks for the opening of the *exhibition*. The answer is
“1920.” A shared key marks the second reply wrong. Which item should
I rerun? Decide before reading the diagnosis below.

**Diagnosis.** I would have a bilingual reviewer recover the event
being queried from each prompt with the answers hidden. Both answers
fit the questions asked. The second prompt changed the event, so that
pair cannot measure a language effect. Preserve the failed match,
repair the translation, check the source and key together, and run a
new pair. Keeping just the first reply and replacing the second after
inspection would mix two evaluation rounds.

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

**At the breakpoint.** A service comparison can establish an output difference while leaving the cause unknown. With access to the model again, [test the direction first](../../part-05-failure-analysis/29-when-direction-is-wrong/README.md).

[Scoring behavior](../25-scoring-behavior/README.md) · [Tool authorization](../27-tool-calling-speculative-decoding/README.md) · [Contents](../../README.md)
