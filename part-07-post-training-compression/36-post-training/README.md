# 36. Post-Training: How Behavior Changes

Two checkpoints each pass one of three first-try schema checks. The release dashboard shows no change. Match the results by task and a different check passed. Now look at the 20 general-knowledge questions: all 20 score perfectly with both checkpoints. Would you sign off on the second checkpoint? Before deciding, predict what you should find in the *other* holdout if the second checkpoint really improved over the first. And if the first checkpoint generated both replies in every preference pair, how would you tell whether the new checkpoint ever generated a training sample of its own?

The training loop deserves the same treatment as a serving trace. Follow the values into their consumers. A demonstration token reaches a cross-entropy loss. A judge score may reach a sorting step and never reach the optimizer as a number. A terminal reward may be attached to a rollout that the learner must rescore under a newer policy. At the end, an inference engine consumes an exported checkpoint, often with another precision conversion in between. There is no reason to assume that all four observations move together.

## Follow the label into supervised fine-tuning

In [InstructGPT](https://arxiv.org/html/2203.02155v1#S3), Ouyang et al. separate human demonstrations, human comparisons, and the prompts used to generate fresh RL samples. The SFT stage starts with the first of these. Let $x$ be the rendered prompt and $y=(y_1,\ldots,y_T)$ a demonstrated reply of $T$ tokens. $\pi_\theta$ is the model's probability distribution, or *policy*, with trainable parameters $\theta$. Under teacher forcing, the model predicts $y_t$ from $x$ and the demonstrated prefix $y_{<t}$, even if it would have sampled something else. One common completion-only objective averages $-\log\pi_\theta(y_t\mid x,y_{<t})$ over unmasked target positions. With a two-token demonstration whose target probabilities are $1/2$ and $1/4$, including both gives $1.040$ nats per target; dropping the second from the label mask gives $0.693$. The prompt still conditions the prediction even though it contributes no target term. With a causal shift, the logit at input position $i-1$ predicts the token at $i$; print that pair, not just the unshifted labels tensor.

On August 25 I had 121 demonstrations, 113 for training and eight for validation. The field named `reasoning` held the teacher's commentary while **writing the question and answer**, not a trace of answering the question as presented to the student. I left it out. The training examples had two fields: the rendered chat prompt and the cleaned answer. With TRL 1.10, only the completion contributed to the loss, with EOS appended when needed.

To check the training target, line up the rendered prompt, the first non-ignored label and the EOS label in one batch. Did truncation remove either target? A perfectly ordinary loss curve can hide the loss of the last token. If EOS vanishes from most batches, don't wait for a serving regression to investigate.

![Three training pipelines: masked demonstrations, frozen preference pairs, and refreshed scored rollouts. Independent evaluation reads saved checkpoints separately.](figures/post-training-dataflow.svg)

*Figure 36.1. Which values reach the policy update? Original schematic from the method sections of InstructGPT, DPO and DeepSeekMath. The bottom lane measures saved checkpoints; it does not supply their training gradient.*

## Which policy produced the sample?

**RLHF and PPO.** In the original InstructGPT pipeline, a reward model takes a prompt and completion and returns one scalar. On a judged pair, the difference $R(x,y_w)-R(x,y_l)$ is the predicted log odds that the winner $y_w$ is preferred to the loser $y_l$. Rank labels do not tell us the absolute quality of either answer, and adding a prompt-specific constant to both scores leaves the comparison unchanged. The learned reward model is frozen for the PPO phase in this account. It is different from the *critic*, which estimates expected future return from the current prefix and helps convert sampled outcomes to advantages. Those advantages tell the learner whether a sampled action turned out better or worse than its baseline prediction.

Write $s_t=(x,y_{<t})$ for the prefix at token $t$, $A_t$ for the estimated advantage and $r_t=\pi_\theta(y_t\mid s_t)/\pi_{\mathrm{old}}(y_t\mid s_t)$ for the likelihood ratio of the sampled token. In [Schulman et al.'s clipped PPO](https://arxiv.org/pdf/1707.06347v2), the term to maximize is

$$
\min\!\left(r_t A_t,\;\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t\right).
$$

An update can improve a positive-advantage sample's ratio from 1 to 1.4; with $A_t=2$ and clip width $\epsilon=0.2$, the objective credits 2.4, rather than 2.8. The clipping is in the objective; it neither clamps the actual policy ratio nor bounds the total distance from the initial model. At the start of a synchronous update, rescore the same token under the identical rollout snapshot and expect a ratio of 1 within numerical tolerance. When it is already off, check weight version, position and mask, dropout, sampling transformations, and inference/training precision before interpreting the clip rate. In asynchronous training, record which version and probability convention each rollout actually used; lag relative to the learner can be real.

**DPO.** In [Rafailov et al.](https://arxiv.org/html/2305.18290v3#S4), each training record supplies $x,y_w,y_l$; no critic or standalone reward model is required for the update. Compute the summed completion log probability of each reply under the current policy and a fixed reference $\pi_{\mathrm{ref}}$. Write $d(y)=\log\pi_\theta(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x)$. The loss for the pair is

$$
-\log\sigma\!\left(\beta[d(y_w)-d(y_l)]\right),
$$

where $\sigma(z)=1/(1+e^{-z})$ and $\beta>0$ scales the margin. The reference comes from a KL-regularized derivation in which the common prompt-dependent normalization cancels in pairwise differences. The implemented loss does not explicitly measure full-distribution KL on unseen prompts. If the reference gives `(winner, loser, other)` probabilities `(0.40, 0.40, 0.20)` and the candidate gives `(0.30, 0.10, 0.60)`, the implicit pair preference at $\beta=1$ rises from 0.5 to 0.75. The winner's absolute probability **fell**. A trainer reporting a better margin is not reporting how often the winner will appear at inference time.

**GRPO.** [DeepSeekMath](https://arxiv.org/html/2402.03300v3#S4) replaces the learned critic with a baseline estimated from completions sampled for the same question. In its outcome-supervised formulation, each reply's advantage comes from its reward minus the group mean, divided by the group reward standard deviation; the resulting advantage is used for its sampled completion tokens. The original objective uses a clipped old-policy ratio and a separate reference-policy KL term. In a four-sample group with rewards `(1, 0, 1, 0)`, population normalization gives `(+1, −1, +1, −1)`. Four equal rewards give no relative learning signal for that group: omit it or make the reward-driven advantage zero according to the implementation. An all-correct group and an all-wrong group therefore have the same relative signal, although their raw outcome rates differ. Four samples also share a prompt, so they are not four independently sampled tasks. Outcome supervision does not identify which token caused success; the paper also considers process supervision. Original DeepSeekMath used learned rewards in its RL study. GRPO identifies an optimizer and advantage scheme, not a source of reward.

For online PPO or GRPO, a useful trace record contains the rollout version, token IDs, response mask, old-policy log probabilities, reward and validity flags, advantages, and the reference and current-policy scores on those same sampled actions. The optimizer writes new weights; a subsequent rollout batch can then use a newer snapshot. Compare that with *offline best-of-n DPO*: a version can produce all the candidates up front, a judge can turn the extrema into pairs, and those pairs stay unchanged during learning. “On-policy data” can describe the source model at collection time; it does not describe a continuously refreshed rollout loop. There is also an inference-only best-of-n, where the server returns the winning candidate and changes no weights. The same sampling API can play a role in all three systems. The consumer and the feedback edge distinguish them.

## What the verifier can tell you

Reinforcement learning with verifiable rewards (RLVR) changes the source of the reward. In [Tülu 3](https://arxiv.org/html/2411.15124v5#S6), a deterministic function checks a math answer or an instruction constraint and PPO optimizes against the resulting scalar. The authors initialize a value model from a general reward model in their reported setup; this does not make the reward a learned preference score. [DeepSeek-R1-Zero](https://arxiv.org/abs/2501.12948v1) provides a separate rule-reward case, with a different starting checkpoint and procedure; the R1 report describes readability and language-mixing issues even when outcome scores improve. A reproducible check answers exactly the predicate it implements. A parser accepting the correct integer says nothing about the explanation, and a malformed completion can fail before a correct result ever reaches the checker.

Table 23 of Tülu 3 gives a particularly useful pair of readouts: from the 8B DPO checkpoint to the 8B RLVR checkpoint, the 8-shot GSM8K score goes from 84.3 to 87.6, while 0-shot MMLU goes from 68.7 to 68.2 under that paper's respective evaluation protocols. The math gain and the small downward change elsewhere can coexist. Those are reported point estimates, not statistical evidence of broad loss. Their Appendix B.4 also preserves an overoptimization example: output satisfied a constraint checker without providing meaningful content. [Gao, Schulman and Hilton](https://arxiv.org/abs/2210.10760v1) study the mismatch with a proxy trained from a separate synthetic “gold” model; even that stronger-looking score is a controlled proxy experiment, not a universal measure of human utility.

The KL penalty answers a different question. For a fixed prefix $s$, $D_{\mathrm{KL}}(p\|q)=\sum_v p(v\mid s)\log[p(v\mid s)/q(v\mid s)]$ compares a candidate distribution $p$ to a reference $q$ over token IDs $v$ in a shared vocabulary. The toy DPO candidate above has $D_{\mathrm{KL}}(p\|q)\simeq0.434$ nats if the three categories are the entire completion distribution. The actual training reference is often the starting SFT or preference checkpoint, held fixed across updates. The rollout snapshot changes across updates. Their log probabilities can coincide at initialization; a dozen updates later they answer different questions.

For **sequence KL** $D_{\mathrm{KL}}(p\|q)$ at a fixed prompt, sample replies from the **candidate $p$**. Score each sampled token under both policies on the same prefix. Sum $\log[p(y_t\mid s_t)/q(y_t\mid s_t)]$ through the end-of-sequence token (EOS), including EOS itself. Average the sums over replies to estimate nats per reply. With a fixed cap of $L$ tokens for both policies, stop at EOS or token $L$, whichever comes first. If the cap cuts a reply short, keep the prefix without appending EOS. The estimate now compares the two capped distributions.

You can replay those samples by teacher forcing. If an older policy supplied the replies instead, the same unweighted average gives that policy's replies their old frequencies. To estimate the candidate's KL, reweight by the candidate-to-source sequence probability ratio, which requires the source to cover every reply the candidate can produce. A mean of next-token KLs over demonstration prefixes measures disagreement where the demonstrator went. KL at the last prompt position covers only the first prediction.

State direction, source prefixes, response lengths and units. A tight mean can coexist with a rare but serious behavior change, and a larger KL can be warranted if an independent outcome improves. Appendix E.6 of InstructGPT reports that mixing pretraining updates with PPO helped recover public-task regressions. Increasing fidelity pressure and checking capability are separate operations.

**Exercise: score the score.** In the [finite toy](code/posttraining_toy.py), four apple-counting questions have answers `8, 12, 4, 9`. A format-only verifier gives credit to a bare integer. Compare `8 apples`, `12`, `4 apples`, `9` against `7`, `12`, `3`, `9`. Predict what will happen to reward and to independently checked arithmetic. Format goes from 2/4 to 4/4, while correctness goes from 4/4 to 2/4. The verifier is deterministic; the mistake is in what was measured. The same script checks the PPO, GRPO and DPO examples without a model.

## What the August record says

The two checkpoints in the opening were my merged SFT candidate R2 and the later best-of-n DPO candidate R6, both from the DeepSeek V4 Flash 0731 family. **R2 played two roles.** It generated both sides of every preference pair and supplied the starting weights for R6. These are results from my August 2026 runs. The training examples and per-answer judgments aren't published, and I don't have immutable identifiers for the base revision and merged candidates.

**Collect.** Merged R2 generated eight replies to each of 120 development prompts on two B200s (vLLM 0.27.0, tensor parallelism 2, FP8 KV cache). A lexical key-point proxy had agreed only weakly with rubric judgments: Spearman $\rho=0.247$ over 293 answers from five runs. That comparison says nothing about agreement with humans. The rubric judge graded all 960 replies. In 39 groups the difference between highest and lowest scores was below 0.05; in 35 of those every reply earned the maximum. Even a judge that returns a valid score every time can leave little to rank.

**Update.** I kept the 61 groups with a spread of at least 0.25 and paired the highest-scoring answer with the lowest for each prompt. Taking the extremes can amplify judge error. Breaking ties in favor of a longer winner and a shorter loser can also introduce a length preference. The DPO trainer started from merged R2 on eight H200s and read 55 fixed training pairs, with six held out. The judge's score selected the pair; its magnitude wasn't a reward passed to the optimizer. The trainer never asked the evolving R6 policy for fresh replies. The samples were on-policy at collection, but the update was **offline DPO**.

**Evaluate.** On the six held-out pairs, the trainer reported a negative chosen-minus-rejected reward margin (−0.16). That small sample gives little evidence about preferences beyond those pairs. The release comparison asked a different question: how many rubric points did *new answers* earn on 40 separate questions? For each question the same judge marked each required point present or absent. I divided the number present by the number required, then averaged those fractions with one vote per question. Both arms requested greedy decoding with an 8,192-token cap. R2 served on eight H100s in eager mode, not on its rollout hardware. R6 served on two B200s.

| Retained evaluation | R2: SFT, Aug. 25 | R6: best-of-n DPO, Aug. 26 |
|---|---:|---:|
| Same 40-question rubric holdout, mean fraction of key points | 0.9158 | 0.8742 |
| Robotics middleware slice (5 of the 40) | 0.80 | 0.64 |
| General-sanity canary (20 questions), mean fraction | 1.00 | 1.00 |
| Over-refusals on benign controls | 0/7 | 0/7 |
| Schema smoke, first try / eventual | 1/3 · 3/3 | 1/3 · 3/3 |

Pairing the 40 scores by question ID, I found six improvements, seven losses and 27 ties. The five robotics questions included one gain, one loss and three ties. All 20 general-knowledge scores tied. From the unrounded question scores the mean dropped by about **0.0417**, not the 0.05 obtained by subtracting scores rounded to two decimals. I held the questions out of data mining and checked for exact 8-gram overlaps. That doesn't rule out semantic duplicates or prior exposure during pretraining. The comparison lacks an identical-engine replay, repeated training seeds, an independent human assessment and a measured reference KL.

The earlier baseline, R0, scored 0.83 with GLP steering active. Subtracting that score from R2's wouldn't isolate the effect of SFT. Adding the SFT and DPO weight changes tied R2 at the displayed precision; applying them in the two serial orders scored 0.90 and 0.91 on the same 40 questions. I kept R2 as the release candidate. That decision doesn't rank training algorithms.

Even the three schema tasks need a timing check. An earlier DPO-only candidate passed two on the first try, but the third timed out on a slow eager server before the model could submit anything. That's not a schema rejection. R2 and R6 each passed one on the first try and all three eventually, but each lost the other's first-try success. Neither a one-item swing nor the tie establishes which policy is more reliable. The August runs didn't test online RLVR or GSPO. The November comparison changes both model family and scoring rule.

## November: how much of the lead came from training?

The headline of my [November 6 report on Inkling 2 Small](https://www.msuiche.com/posts/rlvr-on-inkling-2-small-beating-glm-5.3-flash-in-60-steps-for-22/)
compared two trained systems. To find out what the training bought me, I
needed a third row: the model I started with. Cover the Inkling base row
in the table below and try to estimate the gain from the update. The
other two rows don't contain that information.

On SwishBench-12, an unpublished security panel, a checker graded each
submission in a reset environment.
The reward came from the checker's verdict. GRPO was the update method.
The comparison used the same twelve tasks with four seeds per task, or
48 episodes per system. The twelve tasks define the breadth of the study;
running each four times does not turn them into 48 independent problems.
The figures are from the published evaluation, separate from the
validation readings used to choose a checkpoint.

| System as evaluated | Pass@1 | Pass@4 |
|---|---:|---:|
| Best reported trained GLM-5.3-Flash run | 43.8% | 75.0% |
| Inkling 2 Small before the update | 66.7% | 83.3% |
| Inkling 2 Small after 60 steps | 70.8% | 83.3% |

**Read across the comparisons.** Pass@1 estimates success on one attempt.
Pass@4 credits a task if at least one of its four attempts passed. The
trained systems differ by 27.0 percentage points on the first measure.
Of that gap, 22.9 points were already present when comparing the Inkling
base with trained GLM. The two Inkling rows differ by 4.1 points using
the displayed numbers. Giving the model four attempts instead of one,
both Inkling rows cover ten of the twelve tasks. Were they the *same*
ten? The totals don't say. Two sets of ten drawn from twelve can have
eight, nine or ten tasks in common. Even this tie allows two tasks
lost and two gained.

This arithmetic separates two comparisons. It cannot assign 22.9 points
to architecture. GLM ran with reasoning enabled and Inkling in direct
answer mode. The comparison also changed the serving system. A checker
can award zero because a response never reached it in a usable form.
Before attributing that zero to lack of knowledge, find the end of the
model's visible answer, the parser's decision and the checker's input.
[Chapter 27](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md)
shows how these outcomes separate. A small difference on a repeatedly
consulted panel is a reason to inspect the paired episodes, not a
population estimate for unrelated tasks.

**Which checkpoint did the bill buy?** The validation reading peaked
at the last Inkling checkpoint. In two GLM runs it peaked earlier.
Selecting the last file by modification time would have agreed with
the selection rule in one case and missed it in the others. Record the
selected checkpoint, the validation observation that selected it, and
the separate evaluation result. Otherwise a chart of the best validation
score can sit beside a deployment serving different weights.

The reported \$22 covered one token-metered training leg on Tinker.
One evaluation sweep cost about \$13 in tokens on that service. The
corresponding rented-hardware figures in the report were about \$197 for
a GLM training leg and \$60–100 for a sweep. The two accounting systems
charge for different things. A rented node can accrue time before a
single example completes. A service bill can omit the operator's own
infrastructure and time. Keep failed starts, training, selection and
evaluation on separate lines before quoting a cost to reproduce the
comparison. The report is evidence about those runs and prices; it
doesn't establish a fixed discount for changing providers.

## Read the checkpoint the way the service reads it

A model can learn to decline a request, ask for missing information or answer directly because its demonstration and preference data favor different continuations in different contexts. The same visible behavior can come from a prompt, guard service, tool policy, learned calibration or narrow imitation. A low refusal count tells you little without paired appropriate-decline and benign tasks; a clean refusal can still be accompanied by a malformed or attempted tool call. Use benign scope examples to isolate the distinction: ask an assistant to state what a library lookup would return without pretending the tool was called, then send the same request with an authorized, simulated tool response. Score factual content, appropriate abstention, fabricated actions, and actual call execution separately. The broker, not the learned answer distribution, owns authorization. [Scoring behavior](../../part-04-behavioral-validation/25-scoring-behavior/README.md) and [tool calling](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md) show where to put the readouts.

Read representation geometry on matched token IDs, hook tensors and layer visits before comparing behavior. One useful benign experiment compares appropriately cautious against unjustifiably confident answers to matched questions. Derive each checkpoint's direction on a disjoint set, record norms and subspace overlap in a common coordinate basis where available, then apply each *readout* to held-out activations from both checkpoints. Report within- and cross-checkpoint separation against shuffled labels, and use teacher-forced matched prefixes to locate the first divergence before sampling changes the prefix. Different tokenizers, layers, normalization, dynamic routing or a rotated representation can make raw cosine meaningless. Even for the same coordinates, strong separation may come from answer wording rather than calibration; score whether expressed confidence tracks correctness on another set. See [contrast design](../../part-02-control-geometry/05-contrast-design/README.md) and [what a probe can prove](../../part-02-control-geometry/06-what-probe-can-prove/README.md).

Retraining changes weights by a data-dependent gradient; a merged adapter or direct weight edit durably changes the matrices that generate state; runtime steering changes a selected activation in a specific invocation. Identical next-token behavior on one prefix does not imply equivalent hidden states, weights, later trajectories or runtime support. Check the exact exported artifact at the engine's first writer and next consumer, and revalidate any direction fitted to an earlier checkpoint. A matching file shape says the vector can be read, not that it measures the same thing. Keep factual capability, verifier or preference outcome, appropriate declines and benign delivery, language fidelity, clean stops, length tails and independently authorized tool outcomes on a paired report. A flatter loss should never overrule a failed stop or tool integrity gate. See [weight edits and quantization](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md) and [capability and fidelity](../../part-04-behavioral-validation/26-capability-and-fidelity/README.md).

## A fingerprint is not a training record

In [classical distillation](https://arxiv.org/abs/1503.02531v1), the student can receive a teacher's soft distribution over outputs; in response distillation it sees the teacher's sampled or selected strings. Either can leave fingerprints. Candidate observations include formatting and caveat structure, paired rare errors on held-out neutral content, changes in answer distributions over repeated draws, or agreement over paraphrases, languages and termination patterns. Compare against unrelated teachers and common templates, control response mode and sampling, and match *behavior classes* as well as prompts. A shared corpus, common evaluation rubric, convergent post-training, similar instructions, or a serving wrapper can all imitate lineage. Layer-wise resemblance is an additional measurement, not a signed artifact history.

In September I compared registers on 32 prompts, separating challenges to a question's premise, answers echoing an official position and ordinary engagement. Where the subject declined, the candidate frontier models answered the matched questions. I had matched prompts but no matched refusals. A similarity score over all the replies couldn't tell me whose refusal style the subject had learned. A defensible lineage claim needs the checkpoint, teacher data or distribution, training stage and evidence connecting them.

[The Teacher's Accent](https://www.msuiche.com/posts/the-teachers-accent-fingerprinting-deepseek-v41/)
also reports smaller experiments with a **dedicated feature crosscoder**:
a learned feature dictionary split into shared and model-specific groups.
Those experiments use other model pairs; they do not supply a mechanistic
comparison between V4 and V4.1. A tokenizer mismatch silently reduced
usable aligned pairs, and unmasked high-variance rows distorted the
reconstruction metric. Before interpreting one of the dictionary's
“exclusive” features, check how many aligned token pairs each condition
actually contributed, whether the evaluation mask matches the declared
population, and whether the result survives refitting. A feature associated
with a register in one pair cannot identify the teacher of another model.

NVIDIA's [SuperSONIC report](https://nvlabs.github.io/SuperSONIC/SuperSONIC_v0.pdf) makes that distinction unusually concrete. **System 0** is the whole-body controller that consumes motion/intention tokens and proprioception. The report's §4.4 specifies PPO as one part of its tracking objective, alongside reconstruction and other losses. **System 1** predicts plans from observations and goals; its supervised grouped-autoregressive policy adapts Qwen3.5-9B, with a separate frozen Qwen3.5-9B teacher used to distill next-token distributions for its QA tasks. The flow-matching policy is a different branch.

In §5.5 the System 1 learner uses GRPO or Flow-GRPO in simulated rollouts with **System 0 fixed**. For the autoregressive branch, the learner scores sampled action tokens only for the steps actually executed from each call; replanning can leave a predicted suffix unused. Flow-GRPO masks unused controls at the last denoising step rather than treating those steps as discrete token probabilities. If a demonstration was collected with a different System 0, its motion tokens can produce different torque commands at the same recorded state. The authors fit replacement tokens with both controllers fixed. This translates the training data's interface; it does not retrain either controller during token fitting. The [epilogue](../../EPILOGUE.md) follows the effect into the physical trajectory.

[Contents](../../README.md) · [Next: REAP and one-shot MoE compression](../37-reap-moe-compression/README.md)
