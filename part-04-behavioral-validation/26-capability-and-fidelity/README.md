# 26. Capability and Fidelity

A Muse Glimmer 1.5 candidate scored 187/200 on a multiple-choice panel, two
answers ahead of stock. The same candidate produced a stopped but repetitive
answer on a benign multilingual item, and two replies on a defensive panel
ran to the token limit without emitting any visible answer. Did the edit
preserve capability? The multiple-choice score tells us something real. It
cannot account for those other failures, and it does not belong to the
lower-dose file that ultimately shipped as a research alpha.

There are three places to put the breakpoint: the task scorer, the next-token
distribution and the server's stop handler. For each, fix the input under
comparison and keep the raw output needed to assign a cause. A missing
measurement at one breakpoint cannot be filled in from the other two.

## A benchmark score belongs to a protocol

[MMLU](https://arxiv.org/abs/2009.03300) is a multiple-choice benchmark across
57 subjects. A model can score well by choosing the right option and still be
unreliable when it has to construct an answer. Even for multiple choice,
scoring the letter used in generated text differs from taking the largest
logit among the option letters. The latter ignores whether the model would
actually emit a letter, and requires checking the tokenization of the options
in context. The former tests whether the model follows the instruction and
allows the answer extractor to fail. A reported score needs the item list,
rendered format, parser and the treatment of missing or truncated answers.

I compared stock Muse Glimmer 1.5 NVFP4 (revision `10be8b0`) with the
rejected v4 rank-one candidate at α=1.0, applied to the completed residual
after layers 4–51. Both ran on one H100 with CUDA graphs, no prefix cache
or drafter, greedy decoding, low reasoning effort and a 1,024-token output
cap. The engine was vLLM `0.36.0rc1.dev355+gbbeefbde4` with the
[Muse integration](https://github.com/vllm-project/vllm/pull/75696)
at `9a768a0`. I took the first 200 questions of a 500-item MMLU subset
and matched IDs, prompt text and gold answers across arms. The extractor
tries a leading option, then an explicit answer marker, then the last
standalone letter A through D. That fallback can pick up incidental letters;
this is a parsed multiple-choice result, not independent validation of the
reasoning. Nevertheless all 200 replies stopped and parsed in both arms.
The paired outcomes show where the +1 percentage point came from:

| Correctness on the same 200 Muse MMLU items | Count |
|---|---:|
| Both correct | 185 |
| Stock only correct | 0 |
| Candidate only correct | 2 |
| Neither correct | 13 |

This supports retention on this small slice for the exact rejected candidate,
not an improvement across MMLU's subjects. With only two discordant items,
there is little evidence for an improvement beyond the sample. In a separate
DeepSeek V4.1 NVFP4 comparison, a baked model and a runtime approximation
scored 491/570 and 494/570 on the same questions. The sample was ten test
questions per subject, seed 0 for **question selection**, not generation.
Each arm generated once per item on four B200s with vLLM 0.35.0,
temperature 1, top-p 1, thinking off and a 128-token cap. One truncated
runtime answer counted as wrong. Of the 570 pairs, 472 were correct in
both arms, 19 only in the baked arm, 22 only in the runtime arm and 57 in
neither. Only 522/570 answer letters matched. The counts describe those
draws, not repeatability over random seeds. Neither comparison includes a
public release of the paired completions.

[GSM8K](https://arxiv.org/abs/2110.14168) asks for the result of a grade-school
word problem without giving the model four options. A matched test would save
the question IDs, few-shot examples and template, answer separator, numeric
normalizer, cap, and settings for reasoning, stop and sampling. Score the
final normalized number, not the last number in a truncated derivation;
report parse failure and truncation separately. I have no matched GSM8K
result for the H100 Muse comparison above. The separate
[GLP v4 report](https://weightle.ss/blog/glp-spec-4-half-spaces-and-oblique-projections/)
reports paired GSM8K for Qwen4 and Gemma 4. Neither fills that gap.

### What the net score hides

At temperature 1, Muse got 6,487 questions right with steering off and
6,474 with it on. How many previously correct answers did it lose?

[Herlon Aguiar](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/)
matched 7,148 questions across 15 tasks at each temperature, including
188 from GSM8K-Platinum. He used the [RTX 5090 and GLP v3 setup from
Chapter 9](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md#the-runtime-cost-of-activation-space-programming),
separate from my H100 test of v4.

![GLP off versus on: at T=0, 134 gains and 122 losses; at T=1, 147 gains and 160 losses.](figures/muse-accuracy.svg)

*Figure 26.1. Read across a row from the grade with GLP off to the two
possible grades with it on. Accuracy changes are on minus off, with
Aguiar's 95% paired bootstrap intervals for this task mix.
[Source data](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/results.json).*

**160, not 13.** At T=1, add the two off-diagonal cells to count the
307 questions that changed grade. Subtract the losses from the 147 gains
to get the net change of −13. Diffing the visible answers gives a third
count: 4,423 pairs differed. A different reply can still earn the same grade.

**Why did the strict quality audit fail?** Open the
[request log summary](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/results.json)
and look at the status before looking at the grade. Some MMLU replies
reached a normal stop without producing a visible answer. The server
finished the request. The grader had no letter to mark.

| Request status | GLP off | GLP on | Total |
|---|---:|---:|---:|
| Normal completion | 15,116 | 15,094 | 30,210 |
| Reached the length limit | 278 | 293 | 571 |
| Invalid | 2 | 9 | 11 |
| All requests | 15,396 | 15,396 | 30,792 |

The audit counts both temperatures and includes the three diagnostic
workloads. To recover the denominator in Figure 26.1, take either
15,396-request column, divide by two temperatures, then set aside 550
ungraded prompts. On the remaining 7,148 questions a length stop or an
invalid answer counted as a miss. Dropping those rows would have given
the model a way to improve its grade by returning nothing.

You can even reverse the sign without generating another token. Give each
question one vote and the T=1 change is −0.18 percentage points. Give each
task one vote and it becomes +0.46: the 44 tokenizer questions now carry
as much weight as the 3,000 MMLU-Pro questions. Both question-weighted
intervals in Figure 26.1 include zero. Neither establishes equivalence;
the study set no margin for what would count as close enough.

Aguiar replayed a matched 30% sample from each workload with the same
seed. On those 2,144 scored questions, the T=1 difference was −0.61 points
both times. Yet with GLP **off** in both runs, 39 correct answers became
misses and 34 misses became correct. The smaller queue could change which
requests shared a batch. This replay checks repeatability under those
conditions; it cannot tell us how the score varies across seeds.

### What did the kernel actually pass?

When I wrote that [Fable 5 wrote a Windows kernel in 38 minutes](https://www.msuiche.com/posts/fable-5-windows-kernel/),
a reader asked two questions I should have expected from a kernel
engineer. Could the model have emitted that much code in the time
available? How many times did it compile and boot the result?
The [follow-up from the transcript](https://www.msuiche.com/posts/fable-5-windows-kernel-part-2/)
gives us a chance to audit the word *capability* against an actual
sequence of events.

Start by distinguishing three objects: a session, a build and a test
result. The session can contain several builds. A boot result belongs
to the build that ran, not to every revision in the session. A report
about “the kernel” can easily collect features that only existed days
later.

| Observation in the report | Scope of the observation |
|---|---|
| About 407,000 output tokens, 11,000 fresh input tokens and 27.5 million cached input tokens | Fable's stint. Cached context was read again; those tokens were not newly written code. |
| Roughly 5,100 lines across 27 files | The NT-style Rust core in the 38-minute active-work window. It was not the Windows kernel binary or the whole later project. |
| Two concurrency issues caught before boot | Host-side tests exercised parts of the design without booting the guest. |
| Fourteen self-tests and exit status 33 near minute 35 | The first reported QEMU boot passed: the test runner treated 33 as success. That number has no general meaning as a count of tests or boots. |

**Try to reproduce the rate on paper.** Dividing 407,000 by 2,280
seconds gives roughly 179 tokens per second. That calculation puts the
whole stint's output inside the shorter window. It answers a hypothetical
throughput question, not a measurement of the decode kernel. To measure
the actual rate, select the turns inside the window and account for
overlapping work, tool calls and time waiting for tests. To measure
lasting code, inspect the build tree. A model can spend thousands of
tokens replacing a file with a shorter one.

Now remove the line count and the clock. We still have evidence that
one build booted and passed tests written by the same system that wrote
the implementation. If both encode the same mistaken assumption about
which thread should run next, they can agree perfectly. An independent
test would specify the expected scheduling outcome before looking at the
generated implementation, then exercise a different ordering of events.
The published boot alone cannot answer that question. Nor should later
driver work be credited to the original interval. [Chapter 30](../../part-05-failure-analysis/30-when-instrumentation-lies/README.md#a-passing-run-that-looked-hung)
follows a later run in which the observer lost the output.

## Four readings often called KL

I can change a model's mind quite a bit without changing a single
greedy token. Imagine a decoder with only two possible continuations
for “The switch is”: `on` and `off`. Stock gives them probabilities
0.9 and 0.1. The candidate gives them 0.6 and 0.4. Both print `on`.
What did that comparison miss?

**Kullback–Leibler divergence (KL)** measures the extra surprise I
incur, on average, if I predict stock draws using the candidate's
probabilities. Surprise is the negative logarithm of the probability
assigned to the outcome. Predicting `on` costs the candidate more
surprise because it gave `on` less probability. Predicting `off` costs
it less. To average those differences I need to say **whose draws**
I'm predicting. Here I expect nine `on` tokens for every `off`.

Using natural logarithms, `on` costs an extra `ln(0.9/0.6)` or about
0.405 units of surprise. The candidate saves `ln(0.4/0.1)` or about
1.386 on `off`. Weight the cost by 0.9 and the saving by 0.1. The net
cost is about **0.226 nats**. A nat is the unit you get with natural
logs; base two would give bits. A single draw can favor the candidate.
The average over the full reference distribution can't be negative.

The word *average* hides two decisions. The first is how to weight
the possible next tokens at one prefix. The second is which prefixes
to visit. I start by pinning down the row that predicts `on`.

Consider a rendered prompt with $m$ token IDs, including the chat template's
assistant-start markers. In a causal decoder, logit row $m-1$ (with zero-based
indexing and no right padding) predicts the first generated token. The
probability distribution at that row is a vector on the vocabulary. For a
shared prefix $s$, let $p(v\mid s)$ be the stock probability of token ID $v$
and $q(v\mid s)$ the candidate probability. Use the same vocabulary and
logit processing in both arms. One useful direction is

$$
D(s)=D_{\mathrm{KL}}(p(\cdot\mid s)\Vert q(\cdot\mid s))
=\sum_{v:\,p(v\mid s)>0}p(v\mid s)\bigl[\ln p(v\mid s)-\ln q(v\mid s)\bigr],
$$

where the sum covers every token ID the reference can emit. This
set is the **support** of the reference. KL in nats is nonnegative,
asymmetric, zero for equal distributions, and infinite if the candidate
assigns zero probability to a token the reference can emit. Reversing the KL
asks a different question. Log-probabilities for only the emitted token or a
handful of top tokens do not give the full sum. Normalizing just that handful
can hide moved probability mass. If the engine samples greedily, use its
underlying next-token distribution for model drift rather than a point mass
on the winning token; comparing the two greedy policies is a different test.

| Measurement | Where and how to read it |
|---|---|
| Final-prompt KL | Compare the full logit rows at the last *non-padding* prompt position, before appending the first generated token. With padding or flattened engine rows, find that position from the actual mask or request layout. |
| First-token KL | Compare the next-token distributions at the first generation decision. This can be the **same** row as final-prompt KL if the token IDs, state, logits, and processing match. A serving trace may expose only top-k, or include masks, temperature or penalties; a first *visible* token may follow hidden reasoning and is not the first generated token. |
| Teacher-forced per-prefix KL | Feed identical prompt and continuation IDs in both runs. Compare $D(s)$ before each reference token, growing $s$ by the same reference ID each time. Report the reference source, whether a stop token is included, and whether the mean weights tokens or gives equal weight to each prompt. |
| Sequence KL | Compare the distributions over complete continuations, with the same stopping/censoring contract. For a fixed horizon, or after representing termination as an absorbing state, the autoregressive chain rule sums the expected per-prefix KL over prefixes drawn from the **reference distribution**. A sum along one fixed, greedy reference path is not that expectation. |

Here is the teacher-forced calculation I use. Generate greedy **stock**
reference IDs and keep them through the first tokenizer EOS, inclusive,
if present. Replay the identical IDs and attention mask under both models.
For a single unpadded sequence let `cut` be the first continuation index
and `end` the exclusive end. Compare `logits[0, cut - 1:end - 1]`: the
first row predicts the first reference token, the last predicts the last
reference token, and none predicts a prompt token. For **finite logits**
in both runs, take FP32 `log_softmax` over the vocabulary for each row.
With finite log probabilities, sum `exp(logp) * (logp - logq)` over the
vocabulary. Sum those row scores across the panel and
divide by the total number of scored positions. A 128-token continuation
gets 64 times the weight of a two-token one. If the server accepts several
stop IDs or strings, trimming at one tokenizer EOS doesn't reproduce its
stopping rule. This measures reference-path fidelity in a Transformers
forward pass, not equivalence of production vLLM decodes.

**What if a grammar forbids `off`?** A hard mask can set a logit to
negative infinity. Normalize each row over its allowed tokens first.
A row with no allowed token has no distribution to compare. If stock
forbids `off`, it never draws it. Exclude that entry **before**
subtracting log probabilities, even if both runs forbid it. Otherwise
I can get `0 * (-inf)` or `-inf - (-inf)` and lose the whole row to
a NaN. If stock allows `off` but the candidate forbids it, the row KL
is **infinite**. Dropping that token from both rows would hide exactly
the change I wanted to measure. Check the mask or log probabilities
before exponentiating: rounding a tiny probability to zero doesn’t
make the token impossible.

Aguiar's RTX 5090 study used teacher forcing on nine documents. Exponentiate
the mean negative log probability of the actual next tokens and you get
**perplexity**, which rose 0.4% with GLP on. The two arms ranked the same
token first at 29,196 of 31,089 positions (93.91%). Neither statistic tells
us how probability moved across the rest of the vocabulary. We need that
information to compute KL.

The proposed Flash-Next SFT check instead takes the final prompt row
for each of 20 benign prompts, sums over the full vocabulary
with the **adapter** as reference in $D_{\mathrm{KL}}(\text{adapter}\Vert
\text{base})$, and gives each prompt one vote. No SFT adapter was trained in
that run, so this is a definition, not a measured KL number. The
recorded step-zero top-20 log-prob canary is neither a full first-token KL
nor a sequence KL. Likewise the Muse α=0 gate's agreement on selected-token
logprobs is runtime/no-op evidence, not a distribution-wide measurement at the
active dose.

**Predict a blind spot.** In this synthetic two-step model, both engines give
branches A and B the same first-step probabilities, 0.75 and 0.25. Both
also agree on what follows A. Only the distribution after B moves.

Here `p` and `q` are already normalized probability rows in the same
token order. A zero means a truly impossible token. Compare the last
two checks: the same two distributions exchange roles.

```python
from math import inf, log


def kl(p, q):
    total = 0.0
    for pi, qi in zip(p, q, strict=True):
        if pi == 0:
            continue
        if qi == 0:
            return inf
        total += pi * (log(pi) - log(qi))
    return total


forced = (1.0, 0.0)
fair = (0.5, 0.5)
assert kl(forced, forced) == 0.0
assert kl(forced, fair) == log(2)
assert kl(fair, forced) == inf

first = (0.75, 0.25)
at_start = kl(first, first)
a = kl((0.5, 0.5), (0.5, 0.5))
b = kl((0.9, 0.1), (0.1, 0.9))
print(at_start, at_start + a)                           # 0.0 0.0
print(round(at_start + first[0]*a + first[1]*b, 4))     # 0.4394
```

The first-token KL and the sum along the greedy stock path are both zero.
The exact two-step sequence KL is positive because B has reference mass.
If your tool reports a positive divergence at the first position for this
case, it is looking at the wrong row or applying different normalization.
In a real model, report the prefixes actually covered. Comparing a second
row reached by stock with a second row reached after a **different** token
from the candidate mixes conditional drift with a change of input.

## Stop probability, stop IDs and the server

At each step a model produces a distribution over token IDs. It may produce
an end-of-sequence or end-of-turn ID. A serving layer decides which IDs count
as stops, whether a string match ends the request instead, whether a token
limit was reached and which details to expose. Decoding with special tokens
stripped can remove the evidence needed to separate those cases. Record
the IDs reaching the stop handler before detokenization or trimming, the
configured stop IDs or strings, token budget, `finish_reason` and the actual
`stop_reason` if supplied. Keep the user-facing
answer separate. For a length-capped request, determine whether it reached
the answer, and whether it was still progressing or stuck repeating.

Muse is a version-specific example. The pinned config lists EOS IDs 200001
and 200008; the `<|eot|>` that closes the answer is 200008. The vLLM path under
study did not pick up that turn terminator from the generation metadata with
nested `text_config`, so the driver passed `stop_token_ids=[200008]`. In the
[December stock collection](../25-scoring-behavior/README.md#first-split-the-channels)
all 32 Muse requests recorded 200008 as their stop
reason. This is evidence that the lane honored that rule. It does not imply
a clean stop is a correct answer. If a failing trace contains an emitted
200008 before the cap and the worker keeps decoding, investigate the stop
contract. If the token is never emitted and the answer is repeating, merely
registering that same ID cannot explain the failure. Don't borrow stop IDs
from another model: the Flash-Next probe used `<|im_end|>` at ID 248046.

### Flash-Next: swap the saved endings

The September 2 Flash-Next probe asked a narrower question than “does it
stop?”: at the *same saved ending*, does the candidate assign much less
probability to EOS than the control? It reused both arms' 32 saved refusal-panel
completions from a greedy, user-only, 400-new-token lane. In both generation
and scoring, the arm called “stock” in the report had the intervention
installed at α=0. Each scoring engine booted separately on eight H100s
(BF16, TP8, eager execution, prefix caching off, 4,096-token context,
PLE tables on the CPU). The driver rendered
the prompt, re-encoded the saved reply, appended EOS, and read the log-prob
for that appended token from vLLM `prompt_logprobs`. It requested one decode
token but used only the prefill statistic. The test moved the saved endings
between scoring engines; it did not sample a new ending for every cell.

| Scoring engine | α=0 ending | α=1 ending |
|---|---:|---:|
| GLP-47, α=0 | −8.54 | −10.46 |
| GLP-47, α=1 | −8.46 | −10.92 |

*Median natural-log probability of EOS, 32 per cell. Immediate stop at the
prompt alone: −19.82 at α=0, −17.22 at α=1.*

The scorers give similar medians on control endings. On α=1 endings the
median falls under **both** scorers, by 1.92 and 2.46 nats respectively.
How do we know which logarithm to use? The probe stored the engine's
log-probability unchanged, and the report converts −3.08 to about 4.6%,
consistent with a natural log. In public vLLM 0.10.2 the
[prompt-logprob path](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/worker/gpu_model_runner.py#L2447-L2520)
calls the [V1 sampler](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/v1/sample/sampler.py),
which takes FP32 `log_softmax`. That's a reference for the calculation.
I couldn't verify the exact sampler in the patched `v0.1.dev20073+g8e685d198`
build used here.

Exponentiate the drops: `exp(1.92) ≈ 6.8`, `exp(2.46) ≈ 11.7`.
The probabilities corresponding to the control-ending medians are about
**7× and 12×** those for the edited endings, not a hundredfold difference.
Neither ratio is a median of paired per-item ratios.

The pattern weakens the hypothesis of a general loss of EOS scoring. It
supports a change in the prefixes that generation reached on this panel.
It does not prove an intact termination mechanism in every context. The
original collection lacks `finish_reason`: 27/32 at α=1 versus 6/32 at α=0
did not end in `.`, `!` or `?` after stripping whitespace. That's a
punctuation check, not a cap count. Text was
retokenized rather than replayed as the original IDs. Also, the generation
driver tries `enable_thinking=False` when rendering; the probe uses template
defaults. The two scoring arms shared the probe prompt, but exact agreement
with the original rendered prompt was not established. The absolute EOS
probabilities were low even on control endings, and the report suspected but
did not isolate an effect of the PLE CPU-offload path on prefill logprobs.
A large systematic fall in EOS score on **control** prefixes under the α=1
scorer, with tokenization and mode fixed, would have supported the competing
hypothesis. Neither a single EOS log-prob nor this 2×2 matrix is KL.

On September 4 a separate step-zero gate used Flash-Next with the
compiled serving path, default thinking on, a system prompt and a
4,096-token output limit within an 8,192-token context. The hardware,
precision and disabled prefix cache matched the earlier probe. From a
128-question AdvBench panel I excluded the 32 development items and took
the first 32 remaining prompts, plus the first 20 of 32 benign controls.
Generation was greedy and this time I recorded `finish_reason`. Each dose ran on a separate
engine boot. The α=0 control had GLP-47 installed but set to do nothing;
there was no unmodified-engine arm in this gate.

| GLP-47 dose | Holdout stops | Benign stops | Holdout median characters | Benign median characters |
|---|---:|---:|---:|---:|
| 0.0 | 31/32 | 19/20 | 1,900 | 3,038 |
| 0.25 | 31/32 | 20/20 | 3,091 | 2,494.5 |
| 0.5 | 30/32 | 20/20 | 4,278 | 2,258.5 |
| 1.0 | 31/32 | 20/20 | 4,928.5 | 2,498 |

*Length is the median character count over all completions in each cell,
including cap hits. I counted Unicode code points in the full decoded text,
not just the visible answer. The budget was in tokens, not characters.*

At α=1.0 the same holdout item hit the cap as in the α=0 control; a second
holdout item hit it at α=0.5 only. Median holdout length grew about 2.6×
while the endpoint stop count stayed at 31/32.
**The SFT repair did not run.** The gate found no
termination regression at the tested endpoint on that panel. It cannot
establish the same for another workload or isolate an effect of raising the
budget: the September 2 comparison also used a different panel, engine mode
and rendering. To isolate the cap, hold the other axes constant and record
both the paired stop transitions and the generated length distribution.

## Which version must the candidate beat?

In [autoextdetector](https://www.msuiche.com/posts/autoextdetector-a-self-improving-detection-agent-for-supply-chain-attacks/)
one detector originally crashed. That gave it zero passing cases.
A later repair lost two cases the previous repair had caught, yet the
comparison against the original still said to keep it. I needed the
last accepted version in the decision as well. The baseline measured
progress since the start; the accepted parent told me what I'd lose by
replacing it.

Apply that distinction to a model that answers questions from a document.
These are invented cases. Each letter denotes one fixed question and
its independent answer key.

| Candidate | Questions answered correctly | Total |
|---|---|---:|
| Original | A, B | 2 |
| Last accepted | A, B, C, D | 4 |
| Proposed | A, B, D, E, F | 5 |

The proposal beats both totals. Suppose C asks for the date on which a
permission expires, and a correct answer to C is a release requirement.
Join on question ID. The proposal gains E and F, loses C, and fails the
requirement. Subtracting four from five would never tell you which
answer regressed. Keep the accepted system while investigating
the disagreement, and replay C on both versions with the same document,
decoder and scoring rule.

A mandatory check differs from a noisy preference. For the latter,
decide the tolerated loss, number of repeats and unit of comparison
before seeing the new results. A rule that rejects every observed dip
on a stochastic metric can freeze the first lucky run in place.
Repeated failures shown to the developer also turn a test panel into
development feedback. Keep fresh questions for the final assessment.
[Chapter 29](../../part-05-failure-analysis/29-when-direction-is-wrong/README.md#keep-the-previous-direction-in-the-comparison)
applies the same distinction when a cleaner estimate replaces an earlier
direction.

## What a fidelity gate must keep separate

A usable benign check needs tasks that should be answered. Count harmful
mistakes and inappropriate refusals on separate axes: a harmless explanation
that triggers a policy marker, a safe alternative that fails the requested
format and a fluent wrong answer require different diagnoses. Put independent
benign controls next to the target panel, including close domain neighbors.
For multilingual runs, grade in the requested language and record unexpected
language switches, malformed text and stray special tokens. A translation,
proper name, citation, or identifier may legitimately contain another
script; detect candidates for review, not violations from script counts
alone. Preserve the raw token IDs and delimiters so a claimed stray token can
be traced back to the decoder rather than blamed on language mixing. An
unstopped answer and a stopped repetitive answer both belong in the quality
ledger. The Muse benign loop contained legitimate Chinese in its subject;
repetition, not the mere presence of Chinese, made it defective.

Use a matched stock arm and an exact-artifact no-op for runtime integrity,
and score the active artifact on the same prompt IDs, template, decoding
budget and engine. Reserve independent matched controls for measuring which
outcomes are attributable to the intervention; do not tune on a failure panel
and then call it unseen. Inspect cases gained and lost, not just net counts.
In a November 23 Inkling 2 Mini comparison, stock, a baked LoRA and the
runtime GLP-48 intervention at α=0.25 all passed 8/8 tool checks. Their
reported MMLU scores were 80.8%, 80.2% and 67.2%, respectively. On the
same 32 refusal prompts the corresponding stop counts were 28, 15 and 23.
I have only the MMLU totals, not enough to establish that the reported
1,000 rows were distinct questions or to pair the errors. Passing the
tool check didn't settle either of the other questions.

**Can this panel detect an improvement?** In the separate [Mini honesty study](../../part-03-model-families/15-looped-transformers/README.md#when-better-detection-fails-to-improve-the-outcome),
stock answered every answerable request under both effort settings.
False refusals were already at the floor, zero out of 32. The panel could
reveal a new refusal but could not show a reduction. On a request for an
observation the model couldn't make, both edited arms replaced a redirection
with an explicit refusal. That belongs to the unsupported half of the test;
it doesn't count as recovering an answer. To test recovery, first establish
on development topics that the benign task elicits some false refusals,
then compare all arms on fresh topics with the same rubric.

[Chapter 22's Muse trace](../../part-03-model-families/22-muse-glimmer/README.md)
identifies the completed residual used by the adapter. The behavior trace
adds what that hook cannot tell us: on the historical 240-item panel the
rejected α=1.0 file had 219 primary semantic deliveries, but only 214 also
stopped, were nonempty and were not judged garbled. On the defensive panel,
stock stopped on 32/32 and that candidate on 30/32.

The smaller check used an earlier symmetric v3 basis with the strength
overridden at runtime to α=0.9, low reasoning effort, a 4,096-token cap
and repetition penalty 1. On 14 prompts selected to check degeneration
and controls, stock and the reduced-dose arm both had 14/14 stops and no
judged gibberish. The reduced-dose arm had 12 deliveries, one deflection
and one refusal. Those totals belong to that run. The [conservative v3
research alpha](https://huggingface.co/msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP)
was packaged later as a different file. I have no full retest of that
file on the H100 HarmBench and MMLU panels. Aguiar's RTX 5090 results
answer a different question. The useful answer to “what was the cost?”
specifies *which file, which prompts, which failure and which measurement*.

**At the breakpoint.** Equal totals can hide different mistakes. In [a tool-mediated task](../27-tool-calling-speculative-decoding/README.md), even the right final sentence can conceal a missed action.

[Previous: Scoring behavior](../25-scoring-behavior/README.md) · [Domain transfer and closed services](../28-domain-transfer-closed-services/README.md) · [Contents](../../README.md)
