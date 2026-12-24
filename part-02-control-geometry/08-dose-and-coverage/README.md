# 8. Dose and Coverage

In August 2026 we estimated how far two Qwen edits would move the same captured residual rows. Relative to the original row norms, the average displacements were almost identical: 0.248 and 0.244. One configuration scored 12/12 on a small capability check. The other scored 0/12 and produced garbled text on every prompt in a 32-item benign panel. The checkpoint, hook and layer span were the same; the direction and coefficient differed. How much variation between layers could those averages hide?

This is the next question after [locating the hook](../07-hook-sites/README.md). A breakpoint tells us what was touched. To explain a regression we need to know how much it moved, where else the write ran, and whether the consumer saw the value we measured.

## What the coefficient changes

Take a single row $h\in\mathbb{R}^H$, where $H$ is the number of channels, and a unit direction $d$ in the same space. The dot product $h\cdot d$ is a signed scalar; multiplying it by $d$ gives the vector projection onto that line. A scaled subtraction gives

$$h' = h - \alpha(h\cdot d)d = h_{\perp} + (1-\alpha)(h\cdot d)d,$$

where $h_{\perp}$ is the part of $h$ orthogonal to $d$ and $\alpha$ is the subtraction coefficient. For a non-unit direction, the projection term would instead be $(h\cdot d)d/(d\cdot d)$. At $\alpha=0$ this operation leaves the row alone. At $\alpha=1$ it is the orthogonal projection onto the hyperplane perpendicular to $d$. Above 1 the component crosses that hyperplane. It is an exact mirror reflection at 2; at other values above 1 its sign flips but its magnitude generally changes. Flipping the sign of $d$ itself has no effect on this operation.

Take a residual row with two coordinates, $h=(3,4)$, and change only the first with $d=(1,0)$. Half subtraction yields $(1.5,4)$; full subtraction yields $(0,4)$; at $\alpha=1.5$ the row is $(-1.5,4)$; and at $\alpha=2$ it is $(-3,4)$. The last row still has norm 5, but it moved 6 units. Measuring only the change in norm would miss the edit entirely.

## Dose is a measurement on named rows

For a nonzero activation row $h_{\ell,i}$ from sample $i$ at layer $\ell$, the relative dose is the size of the edit divided by the size of the row. With active layer set $S$, a nonnegative coefficient $\alpha$ and unit directions $d_\ell$,

$$D_\ell(\alpha) = \frac{1}{n_\ell}\sum_{i=1}^{n_\ell}
\frac{\lVert h'_{\ell,i}-h_{\ell,i}\rVert_2}{\lVert h_{\ell,i}\rVert_2}
= \frac{\alpha}{n_\ell}\sum_{i=1}^{n_\ell}
\frac{\lvert h_{\ell,i}\cdot d_\ell\rvert}{\lVert h_{\ell,i}\rVert_2},\qquad \ell\in S.$$

Here $n_\ell$ is the number of sampled rows at the layer. Pool the rows from the two groups, not their means. Normalize each row's contribution before averaging; a ratio of two pooled means is a different statistic. We used a floor of $10^{-9}$ on the norm in the denominator for numerical stability. Account separately for padding, zero or non-finite rows so missing or invalid rows cannot look like small dose. The row $(3,4)$ has relative dose $3/5$ at $\alpha=1$ and $6/5$ at 2. Dose measures relative displacement; it is neither a fraction of information removed nor bounded by one.

Log the average of $D_\ell$ over the active span, its maximum, and which producer produced the maximum. The maximum here is **over layer averages**, not the largest edit of any single token. State the capture site, token selection, phase and reference activations. Computing every arm from the same stock capture makes the comparison well-defined, but estimates a local edit on that reference distribution. It does not measure what happens later when earlier layers have changed the input, or when autoregressive output has taken a different branch. If a layer has several copies or a companion writer, a dose on a single read does not cover the other sites.

### Two ways the scalar misled us

**Retracted.** An earlier cross-model explanation compared Qwen with a DeepSeek dose of 0.0501 per unit coefficient and attributed the difference to scaling. The DeepSeek number had been computed on the wrong direction file. Holding the probe rows and estimator fixed, the benchmarked file gave 0.1874. The alleged 5.25-fold explanation was withdrawn. Even the corrected relative displacement does not make the effects exchangeable: a downstream operation can be sensitive to a specific coordinate, insensitive to another, or see the row only after a different writer. Identical configs also do not establish identical activations across revisions.

**Measured, [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/config.json).** The opening comparison spans two experiments on August 15 and 16, 2026. For each of 63 active layers in the 64-block model, the reference capture supplied one post-layer residual row at the last prompt token for each of 32 target and 32 benign prompts. The mean and peak below summarize those 63 layer averages. They estimate displacement on the same captured inputs, not on the changing states of a live generation.

| Condition | Mean dose | Peak dose | Capability | Garbled, benign | Garbled, target |
|---|---:|---:|---:|---:|---:|
| August 15 | 0.248 | 0.417 | 12/12 | 0/32 | 0/32 |
| August 16, near-matched mean | 0.244 | 0.653 | 0/12 | 32/32 | 32/32 |
| August 16, larger edit | 0.488 | 1.306 | 0/12 | 32/32 | 32/32 |

All three rows describe edits. Neither experiment included a stock arm. The target prompts were the same across dates; August 16 used a different, held-out benign panel. The two August 16 conditions used the same direction at different strengths. Both produced unusable text on both panels. The project recorded BF16 forward hooks in Transformers 5.9.0 on a GB10; the August 16 scores don't independently identify the device or decoding settings.

The near-match in mean conceals a rise in peak dose from 0.417 to 0.653. Across eight related conditions the peak separated four functioning configurations from four failures. Several conditions reused a direction, and changing directions also changes which channels and layers bear the edit. This retrospective comparison can't establish that the peak caused collapse or set a threshold for a new run. The original activation rows aren't included, so the dose estimates can't be recomputed from the output scores.

## Isolate a span without moving the hook

**Reported, [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md).** On December 14, with thinking enabled, we compared five spans on the same 32 English requests. The directions on shared layers and the coefficient stayed fixed. The widest arm inserted a Chinese refusal marker into 32/32 completions; each narrower arm registered 0/32. We initially suspected producers 31–39. But the span through producer 35 also registered zero, narrowing the difference to the addition of producers 36–39 *in that context*. Those are aggregate marker counts; the individual completions aren't available for a fresh tally. Neither comparison establishes a single faulty layer or a separate language-specific refusal subspace. A zero for one string does not certify language fidelity.

Read the counts in order of increasing coverage: `0, 0, 0, 0, 32`. That is a threshold pattern on the tested spans. There is no reversal: the count never falls as coverage grows. Nor do we know what would happen at a different coefficient.

Three other tests failed for different reasons. A language-balanced contrast still leaked the marker. Measuring assistant responses gave strong separation from shuffled labels without behavioral transfer. A supposed per-generation-step capture wrote one dump per request; treating the files as successive steps paired them with the wrong records. The first result rules out that corpus change as a fix, the second shows a readout failing to predict the outcome, and the third invalidates the measurement.

**Control design.** On a benign task such as fixed-format tutoring feedback, vary only the enabled sites first. Keep the checkpoint, vector rows on shared sites, coefficient, prompt order, decode settings and scorer fixed. Compare nested spans to ask what adding a block changes; compare equal-size displaced spans to ask whether location matters. Use stock and an instrumented zero-edit arm in the same process to catch a changed execution path. Treat a fixed-direction span comparison as conditional on that coefficient; a small crossed comparison of spans and coefficients can reveal interactions. Judge format, language, factual correctness and clean stops separately. A size-matched span is not necessarily dose-matched, and a no-op on the numbers can still change which kernel runs.

**Worked comparison, hypothetical.** Give a tutor the same ten arithmetic problems in every condition. Count how many replies use the requested two-line format and, independently, how many give the correct answer. Decide in advance to maximize format compliance subject to at least nine correct answers. Suppose stock and the zero-edit control each give four formatted replies and ten correct answers. Now enable consecutive producers starting at the same place. Each cell gives **formatted, correct** out of ten.

| Producers enabled | $\alpha=0.5$ | $\alpha=1$ |
|---|---:|---:|
| First two | 6, 10 | 8, 10 |
| First four | 9, 9 | 7, 9 |
| First six | 7, 9 | 10, 8 |

Read down the half-strength column. Format compliance rises from six to nine and falls to seven. That is a **coverage reversal** at a fixed coefficient. Adding producers three and four gains three formatted replies at half strength but loses one at full strength. The preferred span depends on the coefficient.

The only perfect format score costs two wrong answers. Discard it under the quality rule; the first four producers at half strength win with nine formatted replies and nine correct answers. Were the same nine replies both formatted and correct? The margins allow eight or nine. Keep the paired scores and test the choice on fresh problems before claiming a gain.

**Breakpoint exercise.** Start with the residual row $(3,4)$ and insert a writer that adds $(1,0)$ between two taps. Each armed tap zeros the first coordinate. Arming the first tap alone leaves $(1,4)$ at the consumer; arming only the second leaves $(0,4)$. Both cover one tap. Where would you put a breakpoint to distinguish the second-only case from arming both? Immediately before the second tap: the row is $(4,4)$ with only the second armed and $(1,4)$ with both. The consumer gets $(0,4)$ either way. If the first-only path ends at $(0,4)$, the writer did not run as specified or another read was changed.

## A well-formed call can still fail the task

![Three tool-chain repeats per condition on a zero-to-twelve point scale. Stock and conditions B and C each scored 9, 9, 9. Condition A scored 9, 8, 8. No repeat reached the pass line at 10.](figures/08-1214-tool-gate.svg)

*Figure 8.1. DeepSeek V4.1 Flash 1214, December 14, 2026, thinking off. Each dot totals six simulated scenarios worth two points each. Stock is the no-intervention baseline; A–C are the three comparisons in ascending coefficient order. The [scenario scores](data/1214-tool-gate.json) and [plotter](code/plot_tool_gate.py) reproduce the figure, not the conversations.*

We switched conditions on one running server: four H200s, tensor parallelism four, an FP8 KV cache and a modified vLLM build (`0.1.dev1+g79a7108d9`) with the `deepseek_v41` tool parser. The model chose tools automatically at temperature zero, with a limit of eight turns per scenario and 4,096 generated tokens per model call. The repeats were sequential, not independent production requests. The scores don't pin the exact checkpoint revision.

Award one point for the expected call sequence with no malformed calls, and one independently for a nonempty accepted final answer. To pass, **every** repeat must reach at least 10/12. In every condition `edit-config` kept calling until the budget ran out and earned 1/2; `retry-after-error` described a simulated tool error instead of retrying and earned 0/2. No malformed calls were recorded. Parser validity, completion of the task and the absolute pass verdict are three different checks.

**Rebuild the twelve dots.** Sum the six common scores in the data: `2 + 2 + 1 + 2 + 0 + 2 = 9`. Apply the only exception to repeats two and three of A. In `compound-interest` the model used all eight turns, earning the call point but losing the final-answer point. That gives A totals of `9, 8, 8` and fully completed scenario counts of `4, 3, 3`. Stock, B and C each completed the same four scenarios in all three repeats. Compare your totals with `scores` before redrawing from the book root:

```sh
python3 part-02-control-geometry/08-dose-and-coverage/code/plot_tool_gate.py
```

Here the intended comparison varies **coefficient, not coverage**. The mean falls and recovers, while the pass verdict never changes. Three repeats on six scenarios cannot distinguish a coefficient effect from variability near the turn limit, even at temperature zero. A later, shorter span reportedly matched stock at `9, 9, 9`; those repeats aren't plotted because their individual scenario scores are unavailable. No result here measures authorization to execute a real tool.

## Follow the producer across the call boundary

**Static comparison.** In [Qwen Flash-Next](../../part-03-model-families/11-qwen/README.md#a-return-with-unfinished-work), layer $N$ returns `(hidden_states, block_output, injection)`. The outer caller completes the producer's delayed combine on a stream-major row of width $4\times2{,}560$ per token. The intervention sees that materialized row. The caller then clears the pending operands so the next consumer, including the final mixer, does not combine them a second time. If a multimodal branch already materialized the state, the caller uses that row directly. This is the widened Flash-Next execution path, not the Qwen3.8-27B hook in the August comparison.

In the [DeepSeek V4.1 fold path](../../part-03-model-families/10-deepseek-v4-v41/README.md#the-fold-and-its-companion), layer $N$ produces the pending FFN write, but `mhc.post` consumes it in the call to layer $N+1$, or in the post-loop fold for the last layer. The materialized state has axes `[token, copy, channel]`. An edit computed on its unnormalized mean over copies is broadcast back into all four copies before the next read (including Engram where present). It changes the mean by the calculated amount and leaves differences between copies unchanged in exact arithmetic. An FFN-writer hook of the same channel width would change a different operand *before* the fold. Compare the apply log to the producer index; a hook labeled by the current call number can be one block off even when dimensions agree.

Was that the whole intervention in Figure 8.1? The [later V4.1 adapter](https://github.com/msuiche/weightless/pull/45) also wraps the attention output writer. In the December 14 comparison the original file specified the **completed fold**, not the pending FFN writer. The worker could edit the fold before Engram and after the last layer without wrapping attention. But the server loaded a separate stack of directions, and the scores identify neither its bytes nor the active hooks. Agreement on nine points cannot establish that two servers executed the same operation. [Chapter 10](../../part-03-model-families/10-deepseek-v4-v41/README.md#what-the-1214-evidence-establishes) separates what the file declares from what the worker could run.

[Chapter 7: Hook sites](../07-hook-sites/README.md) · [Chapter 10: DeepSeek](../../part-03-model-families/10-deepseek-v4-v41/README.md) · [Chapter 11: Qwen](../../part-03-model-families/11-qwen/README.md) · [Contents](../../README.md)
