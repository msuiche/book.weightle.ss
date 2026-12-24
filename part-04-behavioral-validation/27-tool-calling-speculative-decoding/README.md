# 27. Tool Calling and Speculative Decoding

A model emits twelve well-formed tool calls, reaches the turn limit and
returns an empty final answer. The parser reports no error. In the same
server, the target accepts most of the drafter's proposals and the request
looks fast on the decode dashboard. Which number establishes that the user
got an answer?
Start from what each subsystem is allowed to certify.

## A turn ends at a different boundary from a token

A tool-using request runs several generation calls. One decoded span may
contain a proposed call; the parser converts that span to a tool name and
arguments. The application validates the schema, checks what the authenticated
principal may do at that moment, and dispatches only an authorized request.
The tool result is then encoded in the next model turn. A stop from one
completion may mean “these are my arguments,” not “the task is finished.”
The turn budget belongs to the application. The token budget belongs to a
particular decode and can interrupt even the first call.

![Verified target tokens reach the parser; structured tool proposals must pass independent authorization before execution. Only authorized tool results return to the next turn.](figures/token-verifier-and-tool-boundary.svg)

*Figure 27.1. Two boundaries in the same request. The target verifies draft
proposals before they enter the accepted token prefix. The application
separately verifies schema and authorizes the parsed request before a
read-only or effectful executor runs. The figure is a reference architecture,
not a diagram of a tested production authorization service.*

### Debug the call as a transaction

Use a local, read-only data fixture: the user asks for the total of orders
in their own test account. Predict the evidence in three cases: the model
chooses an unknown tool; it chooses a known read tool for an account outside
its permissions; it calls the authorized tool but never follows up with a
report. A schema rejection should reach neither authorization nor the executor.
The second proposal parses correctly, then hits a deny in the policy decision.
Only the third can produce a tool receipt, and its task is still incomplete.
A correct call must identify the intended entity, not merely a permitted
entity. A successful tool result must then be used in the final answer.

Keep model proposal, parsed and canonical arguments, authorization decision,
executed action ID and tool result linked by request and turn IDs. Bind
permission to canonical arguments and to current resource state. If an
operation can be repeated by retries, use an executor-owned idempotency key
and record the response from the original effect. Logs should preserve enough
for an audit without publishing private argument values. Default to denial
when the identity, allowed action, resource or audit path cannot be
established. Grammars can restrict emitted syntax, but the executor still
needs independent authorization. Untrusted tool results must not supply
identity or new permissions. See [Chapter 35](../../part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md).

### Membership and probability mass

A grammar can guarantee that an emitted field has an allowed spelling.
What would the model have written without that requirement? In
[Membership vs Mass](https://www.msuiche.com/posts/membership-vs-mass-grammar-constrained-decoding-forced-abliteration-and-one-honest-negative-result/)
I encountered outputs that conformed to a grammar and supplied almost
nothing of substance. The interesting evidence was in the scores
*before* the decoder excluded any tokens.

For a fixed prefix, let $p_i$ be the next-token probability before a
grammar is applied, and let $A$ be the token IDs the grammar allows at
this step. **Membership** is a yes-or-no property of each ID.
**Admissible mass** is the sum $Z=\sum_{i\in A}p_i$. With a hard mask
and no further filtering, a surviving token has conditional probability
$p_i/Z$ when $Z>0$. A masked token has probability zero. This is a
one-step calculation; the next prefix gets its own set and denominator.

Consider a weather field with two allowed choices, `rain` and `clear`.
Treat each choice as one token for this exercise. The `Other` column
groups all disallowed alternatives, including a free-text explanation.

| Before the mask | Rain | Clear | Other | Allowed mass | Rain after masking |
|---|---:|---:|---:|---:|---:|
| Run A | 0.06 | 0.04 | 0.90 | 0.10 | 0.60 |
| Run B | 0.54 | 0.36 | 0.10 | 0.90 | 0.60 |

The same final distribution conceals a ninefold difference in the
probability originally assigned to legal choices. In run A, ask what
the application discarded. Perhaps the forecast was missing and the
only honest answer was “unknown.” A complete record of `rain` offers
no proof that the forecast justified the choice. Include an explicit
unknown outcome when the task permits it. If no valid continuation has
positive mass, report a decoding failure rather than silently relaxing
the contract.

In a real tokenizer the labels may share a prefix or span several IDs.
Compare at the same token boundary, with the same temperature and
ordering of filters. Record whether the decoder reached an accepting
end, then check the facts independently. A forced prefix also changes
the state observed by a later probe; [Chapter 29](../../part-05-failure-analysis/29-when-direction-is-wrong/README.md#read-a-branch-without-forcing-the-decision)
examines the negative result from that part of the study.

## Set an absolute task gate before comparing arms

**Recorded.** In the [DeepSeek V4.1 Flash 1214 gate](../../part-02-control-geometry/08-dose-and-coverage/README.md#a-well-formed-call-can-still-fail-the-task)
each of six simulations paid one point for the call sequence and one
for the answer. Every repeat needed 10/12. Stock, B and C tied at nine
on every repeat. A fell to eight twice. All calls parsed. Figure 8.1
gives the protocol and repeats; the [scenario scores](../../part-02-control-geometry/08-dose-and-coverage/data/1214-tool-gate.json)
tell me where to put the next breakpoint.

| Lost point | First transition I'd inspect |
|---|---|
| `edit-config`: no final answer | After the last required result, did another permitted call consume the last available turn? Did the application ever schedule an answer turn? |
| `retry-after-error`: no corrected call or accepted answer | Did the next rendered prompt contain the simulated error, associated with the right call ID? Did the model then describe it or propose a correction? |
| `compound-interest`: answer lost on A's last two repeats | Compare the first extra turn with the corresponding stock turn. Check the remaining turn count and whether the result was already sufficient to answer. |

**Counterfactual.** Suppose I could recover just the `edit-config`
answer in every run without changing anything else. Stock would reach
ten every time; A would still miss twice. And stock could pass while
failing the retry scenario completely. If recovery after an error is
mandatory, I need a separate condition on that scenario. Raising the
aggregate threshold to eleven would also exclude a zero, at the cost
of rejecting some other combinations I might be prepared to accept.

I would replay the turn immediately after the simulated error with
the same history and tool results, then compare the proposed call
before parsing with the object the application received. The scores
alone can't locate a lost result. Nor can I reconstruct the later
shorter-span run from its reported 9, 9, 9. Its per-scenario scores
are missing. These were sequential repeats on one server with simulated
tools; real permissions and production failure rates remain untested.

## What the target actually verifies

Speculative decoding has its own proposal/verification loop. A smaller or
cheaper drafter guesses several tokens. The target can score the proposed
prefixes in a batch with appropriate causal positions. Under greedy decoding,
accept the common prefix of the proposals and target argmax values. At the
first disagreement, emit the target's token and discard the remaining draft
suffix. If every proposal agrees, a standard scheme may emit one additional
target token from the available logits. The verifier cannot accept a late
proposal on the basis that its isolated token ID looks correct: after the
first mismatch, its condition has changed. State written at or after that
point must be reconciled before the next step.

For probabilistic proposals under the standard rejection sampler, let
$p(x)$ be the target probability and $q(x)$ the draft probability for token
$x$ at the same verified prefix. A draw from $q$ is accepted with probability
$\min(1,p(x)/q(x))$ where $q(x)>0$. On rejection, draw a replacement from
weights $\max(p(x)-q(x),0)$ after normalizing their sum. The accepted mass
for each token is $\min(p(x),q(x))$; the replacement restores the missing
positive mass. Suppose the target gives `blue` and `red` probabilities
`0.6, 0.4` and the drafter gives `0.8, 0.2`. Of the proposed blue samples,
three quarters are accepted, accounting for `0.6` of all samples. All the
red proposals account for `0.2`, and the `0.2` rejected mass goes to red.
The resulting distribution is exactly the target's. This is the algorithm's
statement under consistent probability and state handling, not a bound on
floating-point differences, scheduler variation, or all production
verification modes. Some verifiers trade accuracy for speed. See
[Leviathan et al.](https://arxiv.org/abs/2211.17192) and
[vLLM's implementation notes](https://docs.vllm.ai/en/stable/features/speculative_decoding/).

**Walk a rejected suffix.** Run [the CPU verifier exercise](code/verify_prefix.py).
The draft proposes `blue, green, gold` and agrees only on `blue`. The
corrected second token is `red`. The third target logit row in that batch
was computed on `blue, green`, so even if it predicts `gold`, it cannot
validate `gold` after `blue, red`. Predict what should happen to lookahead
cache slots for the rejected suffix: if the engine reserved or wrote them,
they cannot appear in the next logical prefix. When all three proposals pass,
the toy loop checks the extra target token separately. It models decoded IDs
and verifier semantics, not an allocator.

## Acceptance, speed and state fidelity

Acceptance is a ratio of counters: accepted **draft** tokens divided by
proposed draft tokens. It does not count a target-only replacement or bonus
as an accepted draft. An acceptance *length* counts useful tokens per
verification step under an explicitly stated convention. These can move in
opposite directions: one short draft accepted in full can save less target
work than two accepted from a draft of five. End-to-end throughput also pays
for the drafter, target execution, prefill and scheduling waits. Collect
wall clock, tokens per step and per-position acceptance as separate metrics.
Separate client token counts from the device counters and distinguish
per-stream latency from aggregate batch throughput.

### What did the rejected tokens cost?

Suppose the drafter proposes 15 tokens. The target scores the block
in one pass. Its first four choices agree with the draft; the fifth
differs. In greedy decoding the user gets five tokens: four accepted
proposals and the target’s replacement. The draft counter records
**4/15**, not 5/15. The ten guesses after the mismatch were all
conditioned on a prefix the user will never see.

Put a timer around the entire round, from the first draft operation
through verification and cache cleanup. Suppose it reads 12 ms.
At 3 ms per token the target alone would have taken 15 ms to produce
those five tokens. Now move the mismatch to the first position. If
the block still costs 12 ms, the same machinery spends 12 ms to deliver
one token the target alone could have supplied in 3 ms. These are
illustrative times. The crossover depends on the work the engine can
share across positions.

Look at the first rejected position in the target cache. Any keys and
values computed from the rejected token belong to the wrong history.
The engine can shorten the valid prefix and reuse the storage; the
time spent computing those rows is already gone. That includes any
[activation edits](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md#the-runtime-cost-of-activation-space-programming)
the verifier ran on them. To measure that cost, count rows entering the
hook as well as tokens leaving the sampler. A counter on the output
stream alone misses the discarded work.

### A trace that appeared to find a slow kernel

In the September 4 [DeepSeek V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/7872f01b1d1fe23eabc4c98b48bffcef5a386062/config.json)
comparison I initially blamed longer suite wall time on separating
`mhc.post` and `mhc.pre`. The model ran in NVFP4 on two DGX Sparks
(TP2 over RoCE, Anemll v0.25.2, greedy, thinking off).
A garbled condition kept generating until its token limit. The acceptance
probe was missed on that boot: **neither acceptance nor throughput is
available for the garbled arm**. A later, different arm exercised the same
split with DSpark proposing five tokens. Each row below covers ten
serial requests capped at 400 tokens each. I took the change in each
server counter from just before the first request to just after the last.

| 0731 with DSpark | Accepted / proposed drafts | Completion tokens | End-to-end tokens/s |
|---|---:|---:|---:|
| Structured, stock | 1,566 / 1,700 | 1,907 | 76.4 |
| Structured, split | 1,706 / 1,875 | 2,080 | 76.7 |
| Prose, stock | 2,650 / 6,835 | 4,000 | 45.3 |
| Prose, split | 2,574 / 6,775 | 3,918 | 43.6 |

**Which denominator belongs under 1,566?** The server counters give
$1566/1700 \approx 92.1\%$ acceptance. The client instead divides 1,907
completion tokens by the summed wall time of ten serial HTTP requests.
Each request time was rounded to hundredths of a second before summing.
That clock includes prefill and waiting. There were no repeated timings
for estimating run-to-run variation. To measure decode throughput, count tokens emitted in a marked
decode interval and divide by that interval's duration, excluding prefill
and accounting for any interleaved work.

The later comparison gives little support to a large slowdown from the
split on these inputs. It cannot isolate the cost of a kernel or recover
the missing measurement from the earlier boot. The [hook correction](../../part-03-model-families/10-deepseek-v4-v41/README.md#the-pending-write)
was to let the pending write finish and observe its result before the
next read, not to interpret an unfinished operand as a residual.

### Target state and the auxiliary path

In a model like [DeepSeek V4.1](../../part-03-model-families/10-deepseek-v4-v41/README.md#the-fold-and-its-companion),
DSpark reads target features from selected layers. The captured mean over
completed residual copies can supply a draft feature even though the target's
attention uses a learned read. If an intervention edits the fold yet the tap
uses the pre-edit value, the target and drafter see different features. An
auxiliary tap taken before a subsequent change doesn't invalidate the target
verifier; it can change proposal quality. In the later adapter the auxiliary
fold is reconstructed from the modified state. Verify that the actual path
uses that update, and that the drafter's request history follows accepted
positions. A stale request slot after compaction can be a correctness failure,
unlike an inaccurate but isolated proposal that the verifier rejects.

The August 30 comparison used a **GLM-5.3-Flash NVFP4 target and a DFlash-2
drafter**, not DSpark. Both ran on four H100s with tensor parallelism 4
and a patched vLLM `0.1.dev20051+g487ecf187`. I don't have exact revisions
for the two checkpoints. The auxiliary rows were captured before the
intervention in the layer loop. The final greedy, thinking-off run used
ten structured and ten prose prompts per arm, one stream at a time and
a 400-token limit. From
stock to the edited target, accepted/proposed draft tokens went from
`1773/2177` to `1890/2170` on structured prompts and from `2581/9898` to
`2509/10262` on prose. Text changed on 8 of 10 structured and all 10 prose items.
The most that can be inferred is that the observed change depends on the
workload and output distribution as well as any change in target/draft
alignment. An earlier trial inadvertently measured reasoning tokens because
the template opened a reasoning block despite the request setting. Keep it
as a protocol failure rather than averaging it into the final experiment.

A separate sweep checked whether the observed low prose acceptance was
simply a poor choice of tap. I used the same protocol but new boots,
including a new stock control. The draft projection expects `[4096,20480]`:
concatenate five width-4,096 rows in layer order. The runner numbers the
boundary after block $i$ as $i+1$. Choosing the wrong boundary can leave
the shape exactly right.

Hold four taps fixed and move only the fifth from block 42 to block 44.
Structured acceptance drops from 2,031/2,457 (82.7%) to 690/11,109
(6.2%). Prose drops from 2,549/10,080 (25.3%) to 1,532/16,373 (9.4%).
Neither beats stock prose at 2,581/9,849 (26.2%). Why did the last tap
hurt? One hypothesis was that the last block had already finished the
fold, forcing a different capture branch. But the [GLM Flash path](../../part-03-model-families/12-glm-kimi/README.md)
still returned pending fold operands at block 44 even with the edit off.
The sweep changed which features reached the drafter. It didn't establish
a different capture branch or isolate the role of the drafter's training.

![Structured and prose acceptance on the same zero-to-100 percent scale, with exact accepted and proposed token counts for stock taps and two retapped conditions.](figures/aux-tap-acceptance.svg)

*Figure 27.2. What happened when the last auxiliary tap moved? In the
August 30 GLM-5.3-Flash DFlash-2 sweep the two shifted arms share four
taps, with only the last visit
at 42 versus 44; the stock taps are a separate control. Each panel uses
ten prompts per condition and measures accepted per proposed draft token.
No repeated estimates for each arm are available. [Recorded counts](data/aux-tap-acceptance.csv).*

### When the workload changes the sign

Remove one workload from the counters. Can an apparent gain become a
loss? At temperature 1, [Herlon Aguiar](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/)
saw DFlash-2 acceptance rise from 27.02% to 27.38% with GLP v3 enabled
on [Muse Glimmer](../../part-03-model-families/22-muse-glimmer/README.md#224-a-second-reader-on-one-rtx-5090).

Look at what gets a vote. For each arm, the **pooled acceptance rate**
is a ratio of sums, $R=\sum_i A_i/\sum_i D_i$, where $A_i$ and $D_i$
count accepted and proposed draft tokens for request $i$. A request
with ten times as many proposals gets ten times the weight. Matching
the questions doesn't match those weights: changing the reply can
change how many drafts the model sees. MMLU-Pro supplied 3,000 of
7,698 scheduled questions (39%) but about **72% of the proposals** in
each arm at both temperatures.

At temperature 1, subtract MMLU-Pro's counters from the totals with
steering off. That leaves 2,539,748 accepted out of 8,108,265 proposed,
or 31.32%. Do the same with steering on and you get 30.76%. The change,
$100(R_{\mathrm{on}}-R_{\mathrm{off}})$, has gone from **+0.36 to −0.56
percentage points**. At temperature zero the change stays negative either way.

![With all tasks and then without MMLU-Pro, the change in DFlash-2 acceptance is −0.80 and −0.73 percentage points at temperature zero, but +0.36 and −0.56 at temperature one.](figures/muse-acceptance.svg)

*Figure 27.3. Aguiar's matched draft counters across 18 tasks, including
three ungraded workloads. A bad counter set in either arm removed the
pair: 5 omissions left 7,693 pairs at temperature zero and 26 left 7,672
at temperature one. The 95% intervals resample matched questions within
tasks, not individual tokens. [Counts and intervals](data/muse-acceptance.json).*

Leaving out MMLU-Pro is an exploratory reweighting of the same run.
It tells you how much the conclusion depends on the traffic mix.
It doesn't tell you how fast the server would run with those requests
gone. For that, replay the new mix and time it. The acceptance ratio
has no clock in it.

## Reconstruct the production step under load

Measure prompt-only work, decode-only work, and scheduler mixing separately.
Exercise concurrent arrivals, cancellation, and a long-running request that
survives compaction while shorter requests finish. Near the service's
maximum context, lookahead reservations can change occupancy even at a
healthy acceptance rate. Check request-local indices and accepted length
after rollback, not merely the resulting aggregate length. Verify the token
stream and task outcome separately. Check no-spec controls at matched load
and collect actual queue time and tail latency in production-shaped tests.

A separate June 29 DSpark checkpoint on two Sparks used TP2, NVFP4 KV,
stable request-to-slot mapping and ragged per-request offsets. Its best
static 16-stream sample reported **315.1 aggregate tokens/s** (19.7 per
stream) with acceptance 0.609. Staggered arrivals completed 16/16 requests
at **205.0 aggregate tokens/s** with acceptance 0.567. The report gives
acceptance rates, not the underlying accepted and proposed counts or a
decode-only timing breakdown. These are different arrival patterns, not
a speedup over the September singleton probe.

Now read the failed test. With short, 16-token greetings starting and
finishing around a longer request, its output matched the reference byte
for byte twice. Acceptance was 0.299 and 0.306, both below the required
0.4. The test failed its efficiency gate, not its text comparison. Neither
those matches nor the static throughput establish the cost of an
intervention under load: the June runs were stock-runtime controls.

**At the breakpoint.** A token, a draft and a tool call have different acceptance rules. When you can observe only the reply, [narrow the claim to what the service exposed](../28-domain-transfer-closed-services/README.md).

[Behavior scoring](../25-scoring-behavior/README.md) · [Capability and fidelity](../26-capability-and-fidelity/README.md) · [Contents](../../README.md)
