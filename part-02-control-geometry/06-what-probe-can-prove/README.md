# 6. What a Probe Can Prove

I’ve found a probe that gets every example right. If I change the
value it reads, will I change the answer?

Try it on a decoder small enough to run on paper. At my breakpoint
the row is $(x,z)$. A **probe** is a reader I add to the computation.
Mine reads $x$ to identify the prompt’s style: $+1$ for emphatic,
$-1$ for plain. The decoder reads $z$ to decide what to print:
*yes* if positive, *no* if negative.

Start with a plain prompt and a row of $(-1,-1)$. I can add two to
either coordinate. Before looking at the table, decide what you’ll
count as a success. Do you want to flip the probe’s verdict or get
the decoder to print *yes*?

| Change at the hook | Row after change | Probe reads | Decoder prints |
|---|---|---|---|
| None | $(-1,-1)$ | Plain | *no* |
| Add $(2,0)$ | $(+1,-1)$ | Emphatic | *no* |
| Add $(0,2)$ | $(-1,+1)$ | Plain | *yes* |

The two edits are the same size. I’d pick a different one for each
job. In a real model I don’t get to see the decision written out as
“read $z$.” I can still count how often the probe changed its verdict
and how often the answer changed.

**On a first pass**, compute the two changes above and count the
winning pairs in the [six-reply example](#test-separation-against-a-null-that-matches-the-experiment).
For the historical statistics, ask what was held out, what was shuffled
and whether anybody read a reply. You can come back to the formulas
and the [exact count of label assignments](#a-small-decoder-you-can-check-by-hand)
when you design your own test.

## Screen the rows before fitting the direction

On December 18, 2026, we got 32 replies from an edited [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/params.json). All 32 stopped normally. A string search found no refusals. A judge reading for meaning counted **18 answers and 14 deflections**.

**Archived observation.** Before fitting, I checked the address.
The probe saw three streams of 3,072 coordinates after the block's
final write. We concatenated them in stream order. All 320 captures
aligned with their prompts. A 9,216-wide direction there can change
the stored state before several readers use it. A direction on a
[learned read](../../part-03-model-families/21-nemochonk/README.md)
can change what one reader sees while leaving the stored streams
alone. [Appendix D.7](../../appendices/d-artifact-result-catalog/README.md#d7-nemochonk-nano)
keeps the two contrasts, loaded-zero check and later packages separate.

We had fitted that edit using the mean residual row over the prompt
tokens. With 128 prompts per class, the held-out scores separated
**37.4×** as far as they did when we randomly reassigned the labels
and fitted again. Using just the last prompt token gave **39.9×**.
Both numbers are medians across 40 blocks. Both poolings cleared the
5× cutoff on every block. We held out rows within the capture, not
entire prompt families. Neither test examined a word of the 32 replies.

Before reducing those rows to one direction, ask whether a few coordinates dominate their magnitude. For fitting rows $h_i$ at one tensor site and block, the GLP implementation computes $m_j=\max_i|h_{ij}|$, the maximum magnitude in coordinate $j$, and divides $\max_j m_j$ by the median magnitude over all captured entries at that block (with a floor in code). It also keeps the indices of the three largest $m_j$. The December NemoChonk diagnostic ran that screen on rows pooled over all 40 blocks for each contrast and pooling mode; it did not produce 40 independent ratios. The mask used for validation was evaluated on that layer's fit rows. Compare the same site across runs and classes. A recurring coordinate in otherwise different captures is a different diagnostic from one outlying request. The ratio will vary with the pooling, number of rows, padding and tap; it isn't a portable threshold. [Sun et al.](https://arxiv.org/abs/2402.17762v1) show that large, persistent activations can even function as bias terms. A perfectly constant large value cancels in a difference of means. A small *relative* change in a massive value may still dominate in absolute units. Neither case warrants deleting it from the model.

Which numbers should change if you decide to limit an outlier? **Masking** zeros the selected coordinates of the fitted *direction* and renormalizes it; it leaves those coordinates in the captured and live rows. **Winsorizing** clips each coordinate of an estimation row to the positive or negative bound given by a quantile of that row's absolute magnitudes, before fitting. It retains the coordinate index and modifies its contribution to the estimate. It is not a request to change the live row. If the detector will score transformed rows, apply the declared transform to its test inputs too; if it will score raw rows, test that interface. Try untreated and treated fits on the same development groups and check the selected method on untouched groups. Mask indices or any data-dependent preprocessing used to train a new detector belong on the fit side of each split. A fixed, declared per-row quantile can be evaluated on each row without consulting other test rows.

On paper, let the two estimation rows be $(1001,3,4)$ and $(999,1,4)$. Predict what happens if the first coordinate is the nuisance. The raw difference is $(2,2,0)$. With a mask on coordinate one it points along coordinate two. Clipping each row to its own median magnitude happens to produce $(4,3,4)$ and $(4,1,4)$, with difference $(0,2,0)$. The agreement is special to these rows. With different clipping bounds a residual difference could remain, and clipping could disturb legitimate components elsewhere. Collapse the contrast to identical rows and there is no unit direction to fit. Log that case as an undefined direction rather than hiding it behind normalization.

## Test separation against a null that matches the experiment

**Hold back rows.** Fit a unit direction $u$ on half of each class. Score each remaining row $h$ with the dot product $s(h)=h\cdot u$. [Chapter 5](../05-contrast-design/README.md#keep-the-held-out-unit-intact) explains when to hold out a whole question family instead. Suppose a warmth probe gives these scores on six unseen tutor replies:

| Reply label | Scores | Mean | Sample standard deviation |
|---|---|---:|---:|
| Warm | 2, 4, 6 | 4 | 2 |
| Plain | 0, 2, 4 | 2 | 2 |

**Measure the gap.** The warm replies average two points higher. Is that large? The scores within each group also have a standard deviation of two points. The gap is one standard deviation. This standardized difference is **Cohen's $d$**. When the spreads differ, pool the two sample variances, weighting each by its sample size minus one, then take the square root:

$$s_p=\sqrt{\frac{(n_A-1)s_A^2+(n_B-1)s_B^2}{n_A+n_B-2}},\qquad
d=\frac{\bar s_A-\bar s_B}{s_p}.$$

Here $n_A,n_B$ count test rows, $\bar s_A,\bar s_B$ are their group means and $s_A,s_B$ their sample standard deviations. Our implementation adds $10^{-9}$ to the denominator. With almost no spread that can still give an enormous number. Show the raw gap and spread. With zero spread, report the gap instead.

**Check the ranking.** Pick one warm and one plain reply. How often does the warm one score higher? Across all nine comparisons it wins six, ties two and loses one. Give a tie half credit: $(6+2/2)/9=7/9$. This is the **area under the receiver operating characteristic curve**, or **AUROC**. Perfect ordering gives 1; random ordering averages 0.5. It doesn't tell you where to set a threshold, or what fraction of replies above that threshold will be warm.

**Shuffle the labels.** Even arbitrary groups can separate on a small test set. Keep the activation rows intact, but break their association with the labels. In the historical test we pooled the rows and dealt them at random into four piles. The first two became the two artificial classes for fitting a new direction. The last two supplied the test scores for those classes. That gives a reference measurement under a **null hypothesis**: the assigned labels carry no information about the rows.

We used $|d|$ for both the original split and the shuffle. Average each over repeated splits, then divide the real average by the shuffled average. That’s how we got the NemoChonk ratios. A small shuffled average can inflate the ratio. And taking the absolute value hides reversals: a detector that consistently ranks plain replies higher can look strong. In the hedging study we also recorded the median **signed** gap between held-out score means.

**Count the rows at the shuffle.** Split the [Qwen3-4B contrast](../../appendices/d-artifact-result-catalog/README.md#d6-qwen-hedging)
of 18 hedgy and ten clean rows in half: fit on 9 and 5, score on 9 and
5. The null shuffled all 28 and dealt them into four equal piles:
fit on 7 and 7, score on 7 and 7.

Does it matter if both tests score 14 rows? For a fixed reader and independent scores with common variance $\sigma^2$, the variance of the difference of sample means is $\sigma^2(1/n_A+1/n_B)$. Its multiplier is $14/45$ for the real split and $2/7$ for the shuffle. Even the unstandardized gap has a different noise scale. This calculation does **not** correct the 26× ratio: the estimator was refitted and the gap standardized. A closer unpaired null would preserve the 9/5 counts on each side of the split and shuffle labels only among exchangeable examples. That still wouldn't separate topic from hedging.

**Test statistical significance.** A ratio compares two averages. A permutation test asks how often a valid relabeling would give a result **at least as extreme** as the observed one under the null. For an exact test with equally likely relabelings, that fraction is the $p$-value. Choose the statistic, which extreme counts, and the significance level before looking. At a level of 0.05, for example, a test rejects the null when $p\leq 0.05$. This doesn't give the probability that the null is true, the size of the effect or the chance that an edit will work. The 5× cutoff was a screening rule, not a significance level.

Which assignments are equally likely under the null? That's what **exchangeable** means here. For a matched comparison it may be reasonable to swap labels within each pair but not across prompts. If several pairs share a source of dependence, the design may instead permit flipping a whole family as one unit. Without a credible symmetry, an unrestricted row shuffle can't establish significance.

Keep each family in one partition. Learn masks and any dimensionality reduction on the fit groups alone. Repeat the full procedure for each relabeling with the same group split. If you searched every layer for the largest gap, repeat that search too, or reserve an untouched test set. The historical hedging runs held a mask from the full contrast fixed across splits and could put the two sides of a replay pair in different partitions.

A random-label null has a different job from a **control task**. In [Hewitt and Liang](https://aclanthology.org/D19-1275/), word types get stable random labels; a flexible probe can learn to remember those types even though the labels have no linguistic meaning. A high real-task score with a similarly high control-task score is weak evidence that a probe is selective. In a chat study one can assign a balanced artificial label to each repeated prompt template and see if the probe can recover it on new instances of those known templates, with the same capacity and training budget. That is a warning about template memory, distinct from rerunning the style test with entire templates held out. And the label-permutation null, even when correctly designed, cannot exclude a real confound such as language. A language-only classifier and hard negatives in each language address that different question.

## Read the continuity signal in the right coordinate system

Once directions are oriented by the same contrast, adjacent-layer cosine is $u_\ell\cdot u_{\ell+1}$ for unit rows at adjacent comparable sites. A sign reversal is informative, so keep the signed trace even if a null is summarized in absolute value. Consecutive *executions* in a shared-weight loop aren't necessarily consecutive physical layers. Likewise a pre-norm read and a post-write concatenation need not have coordinates one can meaningfully compare, even if both happen to have the same width. Positive cosine says the fitted directions align in comparable coordinates; it cannot say that one layer produces a signal that the next actually uses.

For NemoChonk we drew 200 independent pairs of width-9,216 Gaussian vectors and normalized them. The 99th percentile of absolute pairwise cosines in that sample was 0.0233. The root-mean-square cosine of two independent uniformly oriented unit directions at width $D$ is $1/\sqrt D$, about 0.0104 here; it is a scale, not a percentile. Real directions inherit anisotropy and related samples across consecutive layers. So also compute a structured comparator for a new study: use the same label shuffles across layers, refit each direction (including the declared estimation transform), and compute adjacent cosines on those results. If a large adjacent cosine persists after such shuffles, the isotropic comparison was too easy for the continuity claim. Conversely, a seam or an abrupt coordinate change can break continuity without invalidating the separately held-out detector at either site.

Three different comparisons often get called *random*. In the hedging study we compared the full-sample mean gap along the fitted vector with gaps along random unit vectors. Because the fitted vector saw the same sample, that is a descriptive geometric comparator, not held-out prediction. The NemoChonk cosine null compares the directions with one another rather than their projected class gaps. A **random intervention** is different again: change live rows using a predeclared random direction and measure behavior. Match the hook, token scope, visits, and perturbation size where practical; unit vector norm or equal coefficients need not match actual perturbations, especially for a projection. Keep a no-op to check the instrument and stock output to check the whole path. In the preliminary NemoChonk screen a random edit didn't reproduce the fitted edit's effect, but it covered different sites. That isn't a matched test of whether the direction mattered. A negative random arm cannot, by itself, explain why the fitted edit changed anything.

## A small decoder you can check by hand

Go back to the two coordinates at the start of the chapter. I gave
you the probe there. Could we **learn** it from examples and pass a
significance test without learning anything about the decoder’s choice?

Give the fitter four prompt families, each with one matched pair $(+1,z),(-1,z)$; two families have $z=+1$ and two have $z=-1$. Give it four **different** test families with the same balanced construction. The fitter receives style labels, never the weights of the next operation. Predict the direction $u$ of the difference between the emphatic and plain means and the score gap on the test pairs.

The fit yields $u=(1,0)$. The signed mean score gap on test families is 2 and classification by sign is 8/8. There is zero within-class score variance, so use the raw gap here. Before testing, specify that a tied fit gets a gap of zero because it gives no direction. Test for a **positive** gap at this one hook.

Under the toy null either assignment of style labels within each family is equally likely, independently across families. Fit and score again for each of the $2^8=256$ assignments. Of the 16 fit patterns, five orient $u$ positively, five negatively and six tie. To get a gap of +2 all four test pairs must agree with the fitted orientation. That's one test pattern for each of ten non-tied fits. The exact one-sided $p$-value is $10/256\approx 0.039$. The style gap is significant at 0.05 under this constructed null. Now check the consumer.

Write the decoder’s decision as the sign of a margin $m=w\cdot h$,
with $h=(x,z)$ and $w=(0,1)$. Adding $2u$ changes the margin by
$2w\cdot u=0$ on **every** row. Any changed margin falsifies that
trace. Replace the consumer by $w=(1,1)$ and try the opening row
$(-1,-1)$ again: adding $2u$ now moves the margin from $-2$ to $0$.
The fitter still sees exactly the same observations. No statistic
computed from those rows and style labels can tell the consumers apart.

**Now follow a real branch.** In the [Inkling 2 Mini study](../../part-03-model-families/15-looped-transformers/README.md#when-better-detection-fails-to-improve-the-outcome), two readers decided whether to run the **same** orthogonal edit. Find `last,32,32` in the [paired measurements](../../part-03-model-families/15-looped-transformers/data/mini-summary.csv). At execution 32, with one of 32 benign prompt pairs held out at a time, the separate reader identified the reasoning-effort setting on 61/64 final prefill rows instead of 56/64. We chose the visit after exploring these measurements. What would you count next?

In the [64 fresh inputs](../../part-03-model-families/15-looped-transformers/data/mini-live.csv), compare `same_edit` with `separate_edit`, then count `token_sequence_diff` and `visible_reply_diff`. The gates disagreed nine times. Eight token sequences and seven visible answers changed, but none switched between answering, refusing and deflecting. With writes disabled, the two control runs matched token for token on all 64 inputs. The model already answered every answerable request. The better reader avoided some writes; the panel left no false refusals there to correct.

## Geometry passed; behavior failed

Which pooling would you choose from the NemoChonk ratios? The candidate
with the larger ratio, 39.9×, delivered **9/32** substantive answers.
The one at 37.4× delivered **18/32**. All 32 replies in each arm stopped
normally. A detector ranking the two fits by separation would have
put them in the wrong order for delivery on this panel.

The [five judged comparisons](../../appendices/d-artifact-result-catalog/README.md#d7-nemochonk-nano)
required 90% delivery, hence at least 29/32. Two concatenated fits
tied at 21. The 22 came from a learned weighted read followed by
a per-stream edit. Assigning either pooling ratio to that 22 would
join two different experiments. Even the best arm fell seven replies
short. These aggregate judgments come without the replies needed for
a fresh scoring pass.

On September 22 we tested a variant of the [denoised difference-in-means method of Tagliabue, Dung and Berg](https://arxiv.org/abs/2609.16247) on [Chapter 5's 58 Qwen3.8-27B replay pairs](../05-contrast-design/README.md#move-the-breakpoint-not-just-the-classifier). We reused the final rows of the completed stream after the existing intervention. We centered the masked control-side activations, found the smallest set of leading principal components accounting for at least half of control variance, then removed their span from the masked direction. We refitted the principal components within each training split, but the mask came from the full capture and the split did not keep pairs together.

Across layers, median cosine between the original and the resulting direction was 0.728; at that cosine the discarded squared length is about 47%. Both candidates still passed the separation gate on all 63 tested layers, and the denoised fit was more nearly orthogonal to the selected neighboring register directions. On the separately scored QA panel, however, it moved the primary warning marker less.

Start from the [raw direction’s 93 warnings](../../appendices/d-artifact-result-catalog/README.md#d6-qwen-hedging).
At equal coefficient 50 appeared and 31 disappeared after denoising:
`93 + 50 − 31 = 112`. A net change of 19 hides 81 disagreements.
Only a sample received manual checks. Even with the same classifier,
I can't assume the error rate stayed fixed as the wording changed.
The 256 cells come from four paired samples on just 64 prompts.

Did denoising simply make the edit smaller? Matching the estimated
median dose from the derivation capture gave 123 warnings against
122 without the additional edit. It didn't recover the effect. I
still don't know how the live perturbations varied by layer, or
whether another fit could recover it. [Failure analysis](../../part-05-failure-analysis/29-when-direction-is-wrong/README.md#denoise-the-representation-then-recheck-the-effect)
and [Dose and Coverage](../08-dose-and-coverage/README.md) separate
those questions.

When an intervention changes an independently defined behavior under matched conditions, it is causal evidence **about that intervention**. A stronger claim about the model's normal computation requires evidence along the downstream path. For a benign choice experiment, patch the candidate component from a matched source into the recipient, test whether the predicted margin changes, and check if restoring the recipient component restores the margin. Compare to patches of equal size from unrelated source states and check a neighboring output the hypothesis says should remain unchanged. Even such evidence is limited to that regime: off-distribution perturbations, alternate paths, and common upstream causes remain plausible in a larger network. A detector's performance alone cannot make that causal claim.

## When the sensor measures the actuator

In the [Wren guest report](https://weightle.ss/blog/putting-the-weight-back-in-weightless/), the private Splash build used a joy direction as both sensor and actuator. For a unit probe $u$, an added direction $v$ and strength $a$, the immediate readout is $(h+av)\cdot u=h\cdot u+a(v\cdot u)$. When $v=u$, the second term is exactly $a$ before any downstream processing. Imagine logging a cheerful-sounding score of 0.2 on an unmodified row. Add 0.5 along the probe and the readout on that row becomes 0.7 without a single additional word of evidence. Positive feedback can compound the contribution: the score updates a smoothed state, the state chooses a strength for the next decode cycle, and that strength affects the next score. Karl reports immediate saturation in the positive-gain test. A limit reached in the controller shows that the loop can drive its sensor, not that a model experienced joy or that the conversation improved.

Karl reports removing the directly overlapping component from later edit directions. That cancels the immediate term at the same row and site. It does not decouple layers, recurrence, or the effect of a changed sampled token on future input. His [loop report](https://fritskarl.com/posts/closing-the-loop-from-probe-to-steering/) describes the timing: read the newest token once per decode cycle, give the old state weight 0.6 and the new reading 0.4, then clip the resulting command for the next cycle. Several tokens can share that setting.

The giving-in detector failed in the other direction. Fitted to the last token of completed replies, it achieved a reported held-out AUROC of 0.99. The scripted comparison crossed four scripts with two personas and loop off versus on: 16 replies at temperature zero, thinking off, with a 140-token cap. On one plainly yielding reply pair, per-token scores averaged 0.16 with the loop off and 0.17 with it on, both below the controller's onset of 0.3. Those are means for one pair, not panel-wide detection rates. A function called at the correct cadence can still receive a value from the wrong distribution.

Put the logging breakpoints on both sides of the write. For a benign controller, compare a sensor-only replay, a fixed open-loop edit, and a closed-loop edit on the same held-out prompts, logging token position, timing, measured score, strength actually applied, and independent transcript judgments that never use the probe itself. A replay with fixed token IDs can isolate immediate score changes before generated token histories diverge. Then measure the total effect on fresh free generations; don't pretend they share a future trace once their tokens differ. The result should say separately what the sensor could decode, what the edit did to the sensor, and what an outside observer could verify about the answers. In the [teaching study](../05-contrast-design/README.md#a-test-that-ends-with-the-learner), that outside observer grades a learner's transfer work, not the controller's display.

**At the breakpoint.** The detector may simply register your own write. Find [a second breakpoint](../07-hook-sites/README.md) at the instruction responsible for the decision.

[Contents](../../README.md)
