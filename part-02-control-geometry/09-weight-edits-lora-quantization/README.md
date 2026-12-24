# 9. Weight Edits, LoRA, and Quantization

At a breakpoint in a decoder, the feed-forward network adds `(4, 2)`
to a residual row of `(3, 5)`. You edit the network’s weights to zero
the first channel of its output. The writer now emits `(0, 2)`, exactly
as intended. At the next breakpoint the first channel still reads 3.
Which operation would you have to change to get `(0, 7)`?

Now try to remove a component along a diagonal direction. The edit works
in memory. You save the checkpoint, reload it and the old component
reappears. This time the first discrepancy is already visible at the
writer, before the residual addition.

There are three comparisons here: applying a transform to a writer versus changing the matrix that produces it; applying the same transform to the sum coming out of the block; and storing edited values on a grid that might not represent them. Each comparison needs its own reference value. A successful boot tells you almost nothing about the difference between them.

## Weight-space and activation-space programming

You have two copies of a program. Both return 4 when you give them 2. The original returned 6. Did somebody change a weight or the result of the multiplication?

In [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/), Takehi and colleagues asked a language model to inspect and write another network’s parameters without a training loop. [Hu and colleagues](https://arxiv.org/abs/2611.09382) studied how well such edits generalize. In this example of **weight-space programming (WSP)** the agent edits a parameter. Saving a new checkpoint distributes the change.

I propose **activation-space programming (ASP)** as a field of systems
engineering. The object I want to program is a value computed during
inference. Give the operation an address in the computation, a rule for
when to run, a transformation and a condition I can check at the next
read. Can somebody who has never seen my code implement that description
and catch me if I put the operation in the wrong place?

[Activation engineering](https://arxiv.org/abs/2308.10248) and
[representation engineering](https://arxiv.org/abs/2310.01405) already
give us ways to change live activations. My proposal concerns the work
between getting a change in one experiment and making it reproducible
in another program. Start with two programs small enough to trace by hand.

**Watch one multiplication.** Let the only weight be 3. The input is 2 on each call. In the first experiment, replace the weight with 2 and save the checkpoint. In the second, keep the weight at 3 and subtract a third of the output on just the first call. Put one breakpoint on the multiplier and another on the value handed to the consumer.

| Experiment | Weight | Raw product | First call | Next call |
|---|---:|---:|---:|---:|
| Original | 3 | 6 | 6 | 6 |
| Load edited checkpoint | 2 | 4 | 4 | 4 |
| Intervene on the first call | 3 | 6 | 4 | 6 |

Run the second call with fresh state. The last column differs because we chose a one-call rule. Leave the rule enabled on every call and both experiments will keep returning 4. Only the first breakpoint distinguishes them. This is why I ask **what did the program write?** before asking where the file lives.

An in-memory patch to a weight is still a weight edit, even if the process exits without saving it. Conversely, a Weightless GLP file can sit on disk for years. Its target is a live activation. Both the parameter and the activation can occupy the same GPU memory during a request. They differ in who produced them and which future operations will read them.

**Try a loop.** The same matrix runs three times. Change its stored coefficient and every visit reads that coefficient. Ask for a change only on visit two and the engine must distinguish visits. After the intervention, visit three can still receive a different input. Turning off the hook cannot undo the previous visit, any more than it can retract an emitted token or repair a cached prefix. [Chapter 15](../../part-03-model-families/15-looped-transformers/README.md#follow-the-changed-row-to-its-next-reader) follows such a value across a real invocation boundary.

![A saved weight edit changes both calls. A GLP operation bound to the first call changes only its product.](figures/two-patches.svg)

*Figure 9.1. Two patches, one answer. The numbers are illustrative. Each call starts with fresh state. The engine selects the first call; a GLP reader alone cannot choose the request.*

### What belongs in an activation-space program?

The second patch says “subtract a third of the product on the first
call.” I can check the arithmetic without knowing who made the call.
I can't check the word *first* that way.

I designed the [**GGUF Layer Projection (GLP)** format](https://weightle.ss/spec/)
for Weightless to carry the part of an activation-space program two
implementations can agree on before either has seen a request. GLP names
specific model boundaries, not arbitrary multiplications. Take the
[field lab's shipping label](../../LAB.md#hook). I want `: red jar` to
become `= red jar`. Here are the three records I'd ask you to send me.

| Record | What I can check | What I'd still like to know |
|---|---|---|
| **File** | On the pinned model, reflect the completed layer-zero row along the supplied direction (`project`, strength 2). I can calculate the expected head input. | Did the worker edit the sum or just the last write? |
| **Worker trace** | Match the request, position and visit to the row. Compare the actual head input and scores with my calculation. Check that the next call went back to stock when required. | Did the label keep both words? |
| **Evaluation** | Compare generated labels with the originals, including requests that already used `=`. Count changed objects and missing stops as well as correct delimiters. | Would that result hold on new labels? |

The [separate lab reader](../../LAB.md#artifact) gets the checkpoint and
the operation, not the producer's live objects. At the
[release decision](../../LAB.md#release), keep those files fixed and
change which calls the worker selects. Even perfect agreement on the
arithmetic leaves room for a broken label.

**Paper exercise.** Go back to the one-call multiplication patch.
Two requests, A and B, run together. The engine packs B first and A
second. Both products are 6. Only A asked for the edit.
Predict the ordered pair of values at the consumer. Now predict it again
after B finishes and A moves into the first slot for its second call.
Write down the request and visit beside each answer.

A correct trace reads `(6, 4)` and then `(6)`. An implementation that
edits slot zero on every invocation gives `(4, 6)` and then `(4)`.
Testing A alone on its first call would have passed in both programs.
That is the kind of bug I want the field of ASP to make easy to describe,
reproduce and catch. [Chapter 34](../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#two-requests-for-the-same-muse-prefix)
takes the same problem into a serving engine.

### What does a hook give me?

Suppose I've found the right row in Python. Why write a file at all?
It depends on what I want the next investigator to reproduce.

| Starting point | What I can give the investigator |
|---|---|
| [PyTorch forward hook](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook) | A callback on a particular module. It can return a replacement output after `forward()` runs. If the caller adds the skip, the callback hasn't seen the sum. |
| [Activation patching](https://arxiv.org/abs/2309.16042) | An experiment. For example, copy a value from a clean run into a corrupted one at a chosen position and measure how much of a score gap closes. The corruption and the score matter. |
| [TransformerLens](https://transformerlensorg.github.io/TransformerLens/generated/code/transformer_lens.hook_points.html#transformer_lens.hook_points.HookPoint) | A named `HookPoint` inside an instrumented model. I can attach a function to an intermediate value even if the surrounding module returns something else. |
| [pyvene](https://aclanthology.org/2024.naacl-demo.16/) | A configuration for interventions on PyTorch models. Interventions can be static or trainable and can be shared. |
| [NNsight and NDIF](https://arxiv.org/abs/2407.14561) | An intervention graph that separates the experiment from model execution. A remote service can run it. |

I can do a patching experiment with a hook. I can also use that hook to
check a GLP implementation. But suppose the other investigator has a
C++ decoder with no Python modules. For the operations GLP covers, the
[specification](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md#what-the-file-can-describe)
defines how to identify the base, address a logical site, decode the
operands, compute the update and reject an unsupported combination.
It doesn't serialize my callback, fetch a donor activation or tell a
scheduler which customer asked for the edit. The C++ author still has
to find the right edge. I'd ask for the trace even if we both wrote
the loader.

Now replace the multiplication with the writer from the opening trace.
Under what conditions could we compile the intervention into its weights?

## What can be baked into one writer?

**From one number to a row.** A matrix is a collection of writers, one
per output coordinate. Multiply each row by the same input and add its
bias. To halve the first output for every input, halve the first row
*and* the first bias. To halve it for A alone, keep both intact and
scale the value after the computation. The [field lab](../../LAB.md#weights)
lets you inspect the two ways of computing a score on identical inputs.

A matrix has **rank one** if its outputs all lie on one line and at
least one output is nonzero. For instance, the rule that maps `(x, y)`
to `(x + y, 2x + 2y)` always returns a multiple of `(1, 2)`. Two output
coordinates, one independent direction. A correction can have rank one
even when the matrix it changes has thousands of independent directions.

Treat activations as column vectors in this section. An affine writer $w=Wz+b$ reads $z\in\mathbb{R}^{M}$, has weight $W\in\mathbb{R}^{H\times M}$ and bias $b\in\mathbb{R}^H$, and emits a width-$H$ update. Let $d$ be a unit vector in that output space and set $P=I_H-\alpha dd^\top$, where $\alpha$ is the projection-subtraction strength. In exact arithmetic,

$$ P(Wz+b)=(PW)z+Pb,\qquad \Delta W=-\alpha d(d^\top W),\qquad \Delta b=-\alpha d(d^\top b). $$

Both sides use the same input at the same call, and the hook is on the writer output before other arithmetic. The bias contributes to that output. Leaving it unedited produces an error of $(I_H-P)b$ even if the weight update is exact. Conversely, applying the projection to an unnormalized writer and moving it past a normalization or a nonlinear gate needs a new proof. In floating point, the two evaluation orders also round differently.

**Illustrative trace.** For $z=(2,1)$, take $W$ with rows `(1, 1)` and `(0, 2)`, and $b=(1,0)$. The stock writer emits `(4, 2)`. To remove the first channel, zero the first row of $W$ and the first coordinate of $b$; this yields `(0, 2)`, matching the hook. Zero only the row and the writer still emits `(1, 2)`. The saved residual $r=(3,5)$ enters on a different edge, so a merge consuming the edited writer receives $r+Pw=(3,7)$. A projection on the completed residual sees $P(r+w)=(0,7)$. The difference, writer-only minus completed-sum, is $(I_H-P)r=(3,0)$, regardless of the current $z$. These forms agree if the preexisting residual is already in the fixed subspace of $P$. If two requests give the same writer input but different carried components along $d$, no single edit to that writer alone can account for both completed-state projections.

[“The Stream, Its Writers, and the Assumption in Appendix E”](https://www.msuiche.com/posts/the-stream-its-writers-and-the-assumption-in-appendix-e/)
applies this condition to the decoder's first carried state. A proof
that assumes the input is already in the projection's fixed subspace
must account for the embedding and any other contributions already
present. A writer-only adapter that leaves those paths alone has no
such guarantee. Compare the actual carried input in both runs before
interpreting a mismatch as a broken matrix update.

The [field lab folds an edit into a matrix](../../LAB.md#weights) and
still gets the scores from the **completed** row. Look at which matrix
it changes. We'll [work that case in both conventions](#which-side-of-the-matrix)
before deciding whether the two deployments are equivalent.

## Hold the gates still before taking them outside the sum

For a mixture of experts, let expert $e$ emit $f_e(z)$ with token-dependent scalar weight $g_e(z)$, and let $s(z)$ be a shared writer. If the same token has the same dispatch, the same weights and the same expert inputs in both arms, then

$$ P\left(\sum_e g_e(z) f_e(z)+s(z)\right)
   =\sum_e g_e(z)P f_e(z)+P s(z). $$

Sparse routing alone does not defeat linearity. When the last operation in each branch is an affine writer, you can sometimes fold $P$ into all those writers, including the shared branch, and match a projection of this particular **combined update**. Editing just one contributing branch leaves the others' components in place. Editing the router or gating input is different: the active experts and their coefficients may change. That change can persist downstream even if the coordinate on the final row is later zeroed.

The same qualification applies to a hyper-connection. A fixed scalar mixture of streams commutes with a common channel projection. A mixing map recomputed from the current streams need not. For example, let a toy reducer read coordinates `3` and `−1`, choosing the first when its value is positive and the second otherwise. Its stock read is `3`. Removing the two-copy mean from both copies leaves `(2, −2)` and a mean of zero, yet the reducer reads `2`. A gate that switches on whether the **mean** is positive would also change branches, reading `−2` after the edit rather than `2`. The first gate bypasses the mean. The second consumes it as a branch condition, then reads one copy rather than returning the mean as its output. Working on a pending writer changes one operand of the fold; working on a completed fold may change the inputs to its next gate. Read the route, carried state, and the next mix separately. [Chapter 10](../../part-03-model-families/10-deepseek-v4-v41/README.md#the-fold-and-its-companion) follows those different operands in an actual engine.

## LoRA is an additive factorization

In [Hu et al.'s LoRA paper, §4.1](https://arxiv.org/html/2106.09685v2#S4.SS1), $W_0$ is frozen during training and an additive update is represented by $BA$ with $B\in\mathbb R^{H\times r}$ and $A\in\mathbb R^{r\times M}$. The paper multiplies the update by an adapter scale divided by $r$. That scale does not have the meaning of the subtraction coefficient above. At inference you can add $B(Az)$ to $W_0z$ with the appropriate scale, or merge the matrix update into $W_0$ before inference. The paper's no-additional-latency argument is for the merged dense operation, not a guarantee about a separate side branch or a quantized merge.

The isolated-writer update fits that parametrization: with scales absorbed into the factors, $B=d$ and $A=-\alpha d^\top W$ give the same rank-at-most-one update. For the two-channel writer with first-channel removal and $\alpha=1$, the input-side factor is `(-1, -1)` and the output-side factor is `(1, 0)`. Their contribution on $z=(2,1)$ is `(-3, 0)`. Editing the bias separately supplies `(-1, 0)`, for total change `(-4, 0)`. An ordinary matrix-factor LoRA does not by itself change an unmodeled bias. For $k$ orthonormal directions, the writer correction factors as $-U A_d U^\top W$, where $U$ holds the directions in columns and $A_d$ is the diagonal matrix of projection strengths. Its matrix rank can be lower than $k$ if the writer never emits some basis components.

A trained adapter with rank one only promises a factorization, not this relation between the two factors. It can change a writer on inputs whose original output was already perpendicular to its output direction. A constant activation add is different again: it has no input factor unless an always-on bias or constant input is present. Likewise, a conditional projection whose coefficient changes via a clamp or a request gate is generally piecewise, and one fixed affine matrix does not represent it over all inputs. Keep the LoRA rank, runtime basis rank and number of modified sites as separate inventory fields.

### Observed CPU comparison: same writer, then a different site

Phillip Weinstock's [`projectionist`](https://github.com/phillipweinstock/projectionist/tree/5f5200870e5946c325e6188fa1690a6199772c9e) first tests the narrow claim. The runtime projects selected attention outputs and MLP down-projection outputs, optionally including the token embedding. The baked reference projects the corresponding weight rows or columns and any affine bias. It unties a shared output head so editing the embedding doesn't also edit the unembedding.

The [equivalence test](https://github.com/phillipweinstock/projectionist/blob/5f5200870e5946c325e6188fa1690a6199772c9e/tests/test_equivalence.py) uses two prompts and three cases: all writers, a subset, and mixed strengths with an embedding edit. For each prompt, the largest absolute logit change from stock must exceed 0.5; two no-ops would otherwise pass. Write $L$ for the largest absolute stock logit at the final prompt position. The largest runtime-to-baked difference there must be below $0.002\max(1,L)$, and the greedy token lists must match. Removing the hooks must restore the first prompt's stock logits exactly.

**How much does moving the hook cost?** I repeated [Weinstock's site comparison](https://github.com/msuiche/weightless/issues/11) on Qwen3-0.6B with Transformers on CPU in FP32. The [measurement script](https://github.com/phillipweinstock/projectionist/blob/5f5200870e5946c325e6188fa1690a6199772c9e/scripts/measure_site_gap.py) takes the final token from `hidden_states[14]` for eight French and eight English sentences. Subtract the English mean from the French mean, normalize, and remove that same component at every selected site. The reference projects every writer and the embedding in the weights. The six evaluation prompts are separate from the fit sentences, with a budget of 24 greedy new tokens each. Take the largest absolute logit difference over the vocabulary at the final prompt position, then the maximum over the six prompts. The last column counts matching continuations. The comparison didn't pin the exact model revision or Transformers build.

| Runtime form | Max absolute logit gap to baked | Full greedy agreement |
|---|---:|---:|
| Post-layer, layers 1–27 | 1.179 | 4/6 |
| Post-layer, layers 0–27 | 0.650 | 6/6 |
| Post-layer, layers 0–27 plus embedding | 0.556 | 5/6 |
| Per-writer, including embedding | 0.000 at printed precision | 6/6 |

Moving closer in a last-prompt logit metric need not increase greedy agreement; the next token depends on which logit wins, and changing that token changes the next input. The per-writer comparison is the numerical positive control, not proof that layer-boundary projection can replace it. In the post-layer arms the MLP had already read the attention contribution. The experiment changes coverage and site under a fixed direction, and only measures this checkpoint and prompt panel. It does not give a universal fraction of error attributable to layer zero. The [layer-zero contract](../../part-01-foundations/04-direction-as-object/README.md#follow-the-index-through-two-tables) addresses whether a file can express the site, not whether the site should be edited.

### What does a printed zero hide?

The `0.000` in the table leaves a question open even before we quantize a single weight. A tolerance test accepts differences within a stated error budget. A **bit-exact** comparison requires every bit of the corresponding output values to agree. To see how far apart those tests can be, work through one multiply and add in a writer.

Take FP32 inputs $a=1+2^{-13}$, $b=1-2^{-13}$ and $c=-1$. Round to nearest, ties to even. The exact product is $1-2^{-26}$. The FP32 number immediately below one is $1-2^{-24}$, so a separate multiply rounds the product to one. Adding $c$ gives zero. A fused multiply-add rounds only once, after the subtraction, and returns $-2^{-26}$ exactly. Both results print as zero in magnitude to three decimal places and pass an absolute comparison at $10^{-3}$. No thread scheduling or change of weights was needed to make their bits disagree.

I ran into the larger comparison in [“Porting CUDA FFT to Mojo: Achieving Bit-Exact Precision”](https://www.msuiche.com/posts/porting-cuda-fft-to-mojo-achieving-bit-exact-precision/). The fast Fourier transform uses sines and cosines to rotate complex values. In the GPU code I inspected, Mojo used approximate instructions where CUDA's libdevice reduced the angle and evaluated a polynomial. Reworking those functions brought the reported maximum absolute spectrum difference down from `0.023` to `0.001953125`. A later FP32 hardware FMA trial also missed by $2^{-9}$ at 262,144 points, on a different signal. That number alone cannot identify a reduction order.

I reported a bit match with FP64 intermediates and FP32 output. Two wider results can still straddle the midpoint between adjacent FP32 values. For a baked writer and a hook, save the same input and compare the accumulator and the cast output separately. If only the latter agree, the cast hid the difference on that input. It need not do so on the next one.

## The grid can undo an exact edit

Use $Q$ to mean encode onto a specified grid **and decode back to numbers** for inspection. Take an already decoded stock matrix $W_q$, with no activation quantization in this comparison. A runtime writer projection can yield $P W_q z$. A merged edit stored back in the format yields $Q(P W_q)z$. These differ if the projected weights do not fit the chosen grid. At full removal, $d^\top P W_q=0$; directional leakage is the remaining $d^\top Q(PW_q)$, which depends on the rounding error's overlap with $d$. Looking only at per-element error or an overall norm can miss it. A smaller storage error need not mean less leakage.

For a concrete grid choose the signed E2M1 levels with fixed scale 1: magnitudes `0, 0.5, 1, 1.5, 2, 3, 4, 6`. Take $d=(3/5,4/5)$ and inspect two representable writer columns. Project onto the perpendicular line, then round each entry to its nearest representable value. No element below lands on a tie.

| Stock column $w$ | Exact $Pw$ | Reloaded $Q(Pw)$ | Stock $d^\top w$ | Reloaded $d^\top Q(Pw)$ |
|---|---|---|---:|---:|
| `(3, −2)` | `(72/25, −54/25)` | `(3, −2)` | `1/5` | `1/5` |
| `(4, −1)` | `(76/25, −57/25)` | `(3, −2)` | `8/5` | `1/5` |

The first column **snaps back** completely. In the second case its codes change, yet the returned column still leaks. The representable column `(2, −1.5)` has zero leakage, but for the first target its squared error is `121/100` instead of `1/25` for nearest rounding. That tradeoff is why checking only whether codes changed, whether an edit passed a norm threshold, or whether the target dot reached zero in the temporary FP32 tensor is inadequate. Run [the exact arithmetic fixture](code/writer_and_grid.py) from the book root with `python3 part-02-control-geometry/09-weight-edits-lora-quantization/code/writer_and_grid.py`. Its grid is illustrative; it does not emulate a production quantizer, physical block arrangement or GEMM.

### Inspect both the data and the scale

In a low-bit checkpoint the code need not be the real number consumed by the matrix multiply. Let $p_i$ denote the unscaled value encoded at element $i$, and $s_b$ the decoded scale shared by its block $b$. The reader reconstructs $w_i=s_b p_i$; formats can add another scale. Changing $s_b$ moves every **nonzero** code point for that block. If the repacker refits scales, entries whose codes did not change can still move. If it preserves scales, requested changes can round back into the original cells, or newly large values can saturate. Inspect code occupancy and scale changes separately.

| Representation | Element grid | Scale contract |
|---|---|---|
| Native scaled FP8, [DeepSeek attention example](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4/raw/3ae9c0d3fbbea5370bd06e679d22044db15883f1/config.json) | E4M3 | Separate UE8M0 scale for each `32 × 32` weight block in the inspected tensors; native FP8 alone does not prescribe those blocks |
| OCP MXFP4 | E2M1 | An exponent-only E8M0 scale per group of 32 elements |
| NVIDIA NVFP4, standard one-dimensional layout | E2M1 | An E4M3 scale per 16 elements, with an additional per-tensor FP32 multiplier |

**Which weight changed?** Take a 32-element block with the MXFP4 value grid. The first two element values are `(6, 0.5)` and the other thirty are zero. With scale 2 the writer reads `(12, 1)`. Ask for `(32, 1)`: only the first weight should change. Divide by the scale, round to the nearest E2M1 level, saturating at magnitude 6, then multiply back. For the refit, choose the smallest power of two that fits the largest magnitude without clipping. This is an illustrative packing rule, not a claim about a checkpoint converter.

| Policy | Target ÷ scale | E2M1 values | Decoded weights | Decoded minus target |
|---|---|---|---|---|
| Keep 2 | `(16, 0.5)` | `(6, 0.5)` | `(12, 1)` | `(−20, 0)` |
| Refit to 8 | `(4, 0.125)` | `(4, 0)` | `(32, 0)` | `(0, −1)` |

Why skip scale 4? Its largest weight is $4\times6=24$. At scale 8 the smallest positive weight is $8\times0.5=4$, so the untouched neighbor rounds to zero. Put both weights in one writer row and check it twice, first with only the first input set to one, then with only the second. The refit gives the requested 32 on the first check and loses the entire contribution on the second.

Now put the same two weights in an otherwise zero `32 × 32` block using the FP8 layout above. At scale 2, E4M3 represents **both** 16 and 0.5 exactly. Reloading gives `(32, 1)` with error `(0, 0)`. That is a calculation on a different element grid, not a measured FP8 conversion or a reason to assume a real packer keeps the scale.

See the [OCP MX specification v1.0, §§5.1–5.4](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/) and [NVIDIA's published NVFP4 definition](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/#what_is_nvfp4). The code values are spaced by exponent and mantissa, not by a uniform four-bit step. E4M3 block scales can represent fractional significands; E8M0 block scales are powers of two. Just counting scale bits in a fully occupied block gives `4 + 8/32 = 4.25` bits per element for MXFP4 and `4 + 8/16 = 4.5` for NVFP4 before the tensor-wide multiplier, padding and container metadata. The formats need not use the same grouping axis or packed layout in an engine. Neither arithmetic identity nor the format table tells you how an engine rounds, clips, or quantizes activations at the next boundary.

A defensive check for a benign weight modification compares the intended high-precision result with the **reloaded dequantized result**. Inspect off-direction error as well as the remaining directional component. Keep an unchanged encode/decode control to separate packer drift from the edit. In native FP8, inspect the payload and scale siblings together; a loader that multiplies by an old scale after you already rounded a dequantized value to FP8 is not implementing either comparison. Check one small block against the actual kernel's interpretation before extrapolating to an entire shard.

In our [Vision-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp) conversion, one MXFP4 group of 32 became two NVFP4 groups of 16. Where a power-of-two shift made the scale representable in E4M3, we gave both halves the shifted scale and compensated with the inverse shift in the tensor multiplier. The same E2M1 bytes then represented the same tested weights. The activation scales came from a different calibration. In the text-only comparison the stock models agreed on 29/32 response labels, not 32/32. Those labels measure agreement, not accuracy; the comparison didn't isolate the source of disagreement or test image inputs. [Chapter 10](../../part-03-model-families/10-deepseek-v4-v41/README.md) separates that conversion from the runtime experiment.

## When local equality fails to predict the trace

**Reported negative trace, October 27, 2026.** On DeepSeek V4.1-1017 we followed stock, a baked FP8 edit and a runtime projection through the same 16-token input and one greedy output token. The vLLM run used H200s with tensor parallelism four. On one selected hidden coordinate the median per-layer coverage of the baked movement was 4.7%, against a reported median boot-to-boot noise floor of 0.5%. Seven of the 17 layers with substantial baked movement differed in sign. At one boundary, the measured component nearly vanished on entry, but the coordinate after mixing was unchanged.

That sign disagreement rules out a simple positive rescaling of the baked movement on this trace. The per-layer activations aren't included, and the statistic is neither a full-vector distance nor a behavioral success rate. Input-dependent mixing and later writes could both explain a discrepancy. One coordinate on one prompt doesn't identify the cause at each layer or set a bound on other hooks.

Moving a scalar or choosing more sites does not repair a mismatch in the state each operation can reach. Reuse of an earlier cache, a write after the tap, or a gate that consumes the unedited copies can change the result independently of the measured dose. As [Chapter 8](../08-dose-and-coverage/README.md) shows, a maximum over measured layer doses still describes only the sites and reference activations used to calculate it. A large dose can explain why a local value moved; it does not show that the next stage consumed that value.

## A recovered direction is a compatibility claim

Try recovering the change from two checkpoints. Suppose the difference
between the matrices sends `(x, y)` to `(3x, y)`. On a circle of unit
inputs the longest result has length 3, along the first axis. The other
axis gives length 1. These stretches are the **singular values**.
A **singular value decomposition** (SVD) finds the corresponding
perpendicular input and output axes even when the matrix rotates them.

Keeping just the first stretch accounts for $9/(9+1)=0.90$ of the
squared size of this matrix. Now feed it only `(0, 1)`. The approximation
returns zero on every call and misses the entire change. Which inputs
does your model actually send through this writer?

An SVD of a matrix difference $\Delta W$ writes it as $U\Sigma V^\top$. The leading left-singular vector identifies an output-space axis; the corresponding right-singular vector describes which inputs drive that component. With singular values $\sigma_i$, $\sigma_1^2/\sum_i\sigma_i^2$ is the share of squared Frobenius norm explained by the best rank-one matrix approximation. It is not the share of activation movement explained on a request distribution. A runtime direction alone does not carry the right-side factor. Even a truly rank-one difference need not have the special input factor $d^\top W$ imposed by the isolated-writer identity. High energy earns a candidate to test, not a replacement checkpoint.

**Which matrix did we subtract?** In the December DeAlign NVFP4 comparison, recovery covered 24 selected attention-output tensors. The median leading-component energy was `0.80175` (range `0.1488–0.8911`). The [stock configuration](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4/raw/3ae9c0d3fbbea5370bd06e679d22044db15883f1/config.json) excludes attention from the NVFP4 expert recipe. To check one writer, I located `layers.11.attn.wo_b` in each shard index, read the first eight bytes of the indicated shard for the header length, then read just that many header bytes. Both stock and baked headers describe an E4M3 `.weight` of shape `[5120, 8192]` and an E8M0 `.scale` of shape `[160, 256]`. Divide the corresponding dimensions: each scale covers `32 × 32` elements. The headers establish neither the scale values nor the layout of every other tensor.

Recovery cast the stored `.weight` elements to FP32 and subtracted them **without applying the scales**. On block $b$, call those element arrays $p_0$ and $p_1$. The SVD saw $p_1-p_0$; the decoded operator changed by $s_{1,b}p_1-s_{0,b}p_0$. Even if both checkpoints used the same scale in each block, scales that vary across blocks could reweight the difference and change its singular vectors. The energy figure describes the stored elements, not a measured rank-one fit to the dequantized operator.

![DeepSeek V4.1 fold projection and separate attention output writer, with the completed stream read before the next memory injection.](../../figures/04-deepseek-hyperconnections.svg)

*Figure 9.2. Logical sites in the V4.1 two-site adapter. The fold changes accumulated state; the companion changes an attention write. This is not a picture of the October negative trace or proof of the separate 1214 evaluation path. See [Chapter 10's physical mapping](../../part-03-model-families/10-deepseek-v4-v41/README.md#the-fold-and-its-companion).*

**Follow row 12.** The [vLLM 0.35 adapter](https://github.com/msuiche/weightless/pull/45) materializes the fold at the next layer boundary, computes a projection from the unnormalized mean over four copies and sends the correction to every copy before the next read. It also wraps the attention output writer, which can deposit a component even when the incoming fold is clean. Recovery labeled the direction from `layers.11.attn.wo_b.weight` as row 12. The attention installer counts from one, so that row reaches physical attention block 11. The fold indexes by FFN producer, so the same row reaches the fold completing producer 12, normally on entry to block 13. The final producer instead needs a post-loop flush. These counters belong to this adapter, not a general rule for renumbering GLP files. DSpark's auxiliary read must see the changed state too. The adapter rejects an armed specialized decode path that bypasses those hook methods.

**Where the first run stopped.** The folded values were BF16. We promoted their mean to FP32, but the registered direction and coefficient were still BF16. The dot product failed before we could compare outputs. The corrected fold computes the coefficient and correction in FP32, then converts the correction to the folded stream dtype before subtraction. The companion instead subtracts on FP32 operands and casts its return. A later failure came from converting CUDA scalars in the captured writer; moving those checks to installation kept the host reads outside graph capture. Even on CPU we had to check that loading the plugins selected the intended model class, not just that the engine could discover the plugin. None of those checks establishes output parity.

**Reported matched fidelity.** The [serving comparison](https://github.com/msuiche/weightless/pull/45) used vLLM 0.35 on four B200s, temperature 1, top-p 1, reasoning off, no system prompt and no injected seed. We took ten public MMLU items from each of 57 subjects, sampled once per item per arm with a 128-token cap, and graded by answer letter. Stock NVFP4 and the baked checkpoint each scored `491/570`; the selected recovered arm scored `494/570`. Equal totals don't tell you whether the same items failed.

| Baked versus recovered | Recovered correct | Recovered wrong |
|---|---:|---:|
| Baked correct | 472 | 19 |
| Baked wrong | 22 | 57 |

The paired exact McNemar test uses the 41 discordant correctness judgments, 19 versus 22. Its two-sided $p=0.7552$ means no detected accuracy difference here, not demonstrated equivalence. The letters agreed on 522/570 items: two wrong answers need not be the same wrong answer. Baked stopped cleanly on all 570; the recovered arm hit the length cap once, counted incorrect. On a separate 52-item panel with a 4,096-token cap both arms stopped cleanly but manual review found different caveat counts. I couldn't independently check a six-item executable coding claim without the full inputs and harness. These comparisons don't establish same-token or safety parity, or transfer to another checkpoint revision or decode path.

## The runtime cost of activation-space programming

How much time do I buy by doing the arithmetic once, when I save the
weights? First I need to know what I pay to do it at run time.

[Herlon Aguiar](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/)
ran Muse Glimmer 1.5 30B NVFP4 on a single 32 GB RTX 5090. He kept the
weights and the DFlash-2 drafter in place and compared steering disabled
with GLP v3 **scaled orthogonal projection subtraction** at $\alpha=0.9$
on layers 4–51. For a post-layer residual row $x$ and a unit direction
$d$, compute $c=0.9(d^\top x)$, then return $x-cd$. This subtracts 90%
of the component along $d$. A coordinate of 10 becomes 1, not zero.

**Count one row.** We never need the $H\times H$ matrix $P$. At
$H=6{,}656$, one FP32 direction takes $6{,}656\times4=26{,}624$ bytes,
or 26 KiB. One per layer for 48 layers gives **1.21875 MiB** of direction
payload, excluding file metadata. Now count a multiply and an add or
subtract as one FLOP each, even when fused. The dot takes $H$ multiplies
and $H-1$ adds. Scaling by $\alpha$ takes one more multiply. Forming and
subtracting $cd$ takes another $2H$ operations. That's $4H$ per layer,
or **1,277,952 FLOPs (about 1.28 million) per evaluated token** across
the 48 layers in this ideal rank-one calculation.

![A row with coordinate 10 along the unit direction loses 9. The dot and scale and the subtraction each cost 13,312 FLOPs at width 6,656.](figures/asp-cost.svg)

*Figure 9.3. My calculation using the dimensions of Aguiar's Muse setup. The left bracket counts stored directions; the right counts work repeated for each row. As a control, put zero in place of 0.9. The output should equal the input even if the engine still runs both operations.*

**Follow the dispatch.** The Muse loader pads the FP32 direction stack
to `[52, 2, 6656]`: two slots for every layer, with zeros in unused
slots. That's 2,704 KiB for the stack alone. The runner fills a strength
buffer by token before each forward pass or CUDA graph replay. With
steering loaded, the layer loop issues two matrix products at **every**
layer, even where the directions are zero. It casts the row to FP32,
computes the coefficients and correction, subtracts and casts back.

Those calls don't tell you how many GPU kernels ran. Fusion can keep
intermediates on chip; separate kernels can add launches and write a
temporary row to memory just to read it back. A small decode batch has
few rows over which to spread dispatch costs. And if the target evaluates
a draft token and then rejects it, the work still counts even though
the token never reaches the user.

**Read the clock.** In Aguiar's fixed-length comparison each stream
generated exactly 1,024 tokens. Here are his
[pooled rates](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/results.json)
in generated tokens per second, with the change relative to disabled.

| Timed work | GLP off | GLP on | Change (95% interval) |
|---|---:|---:|---:|
| One stream, greedy | 245.0 | 239.4 | −2.3% (−7.9 to +3.7%) |
| One stream, sampled | 240.2 | 225.3 | −6.2% (−8.7 to −3.1%) |
| Four streams, greedy | 711.4 | 674.1 | −5.2% (−7.4 to −2.6%) |
| Four streams, sampled | 696.0 | 666.5 | −4.2% (−6.9 to −1.8%) |

For one sampled answer, divide 1,023 by each rate. From the first token
to the last, the wait grew from 4.26 to 4.54 seconds. The four-stream
clock includes prefill, as [Chapter 3](../../part-01-foundations/03-measurement-without-distortion/README.md#which-tokens-did-the-clock-count)
explains. Sampling used temperature 1, top-p 0.95 and top-k 64. Greedy
decoding used temperature zero. The paired bootstrap resampled three
prompts each for prose, code and reasoning, keeping both runs of each
prompt together. The first interval spans zero. None of the intervals
measures variation across cards.

Fixing the length still lets the two runs generate different text and
accept different numbers of [draft tokens](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#when-the-workload-changes-the-sign).
To isolate the cost of keeping the projection path active, replay the
same token rows and batch shapes with steering disabled and with the
vector loaded at zero strength. Aguiar didn't time that control. The
table prices the whole configuration, not a projection kernel or a
GLP v4 oblique reader.

**Would baking recover that time?** There was no baked arm, and we
can't assume an equivalent one. Muse adds the normalized feedforward
update to the carried state **before** the hook reads the row. Even if
we could project that update exactly, we'd still have $r+Pw$ instead
of $P(r+w)$. The missing correction to $r$ is the discrepancy at the
opening breakpoint.

## What to validate before calling two deployments equivalent

Suppose two clients want different behavior from one server. What must
you keep on disk, what runs again and which saved prefix can you reuse?

| Method | What persists; extra work | Request choice and rollback | Prefix cache must match |
|---|---|---|---|
| Saved WSP edit | Edited weights; no extra op for a same-shape edit | Route to a checkpoint; restore original | Weight revision |
| Merged LoRA | Merged weights; no side branch | Route to a merge; reload base | Merged revision |
| Separate LoRA | Base plus factors; compute and add $B(Az)$ | Select or detach adapter if supported | Adapter revision and scale |
| ASP | Base plus rule and directions; edit live rows | Set strength or disable hook if supported | Rule, sites, directions and strength |
| Prompting | No weight change; added tokens cost prefill and cache space | Change or omit text per request | Identical token prefix up to the edit |

Read the last column in addition to the usual base model, token and
position checks. For example, the Muse recipe includes the request's
effective strength in the prefix cache key to separate 0 from 0.9 on
one loaded model. Switching back doesn't repair a prefix computed under
the other setting. Recompute from the first affected state. For a looped
model, a saved edit affects every visit to that weight; a runtime rule
can target just one visit if the engine exposes it.

### Which side of the matrix?

Go back to the writer that emitted `(4, 2)`. This time I'll give it
three inputs and put a three-score reader on the other side of the
addition. With a square matrix I can put a multiply on the wrong side
and still get a program that runs.

Read these matrices one row at a time. The **writer** $W$ has two rows,
`(1, 2, 0)` and `(0, 1, 1)`. Feed it $z=(1,1,1)$ and add $b=(1,0)$.
Its two dot products are 3 and 2, so the write $w$ is again `(4, 2)`.
Add the carry $r=(3,5)$ to get $h=(7,7)$. The **reader** $R$ has
three rows, `(1, 0)`, `(0, 1)` and `(1, −1)`. It reports the two
coordinates and their difference. Before the edit I expect `(7, 7, 0)`.

Let $P$ zero the first of the two channels. Predict the third score if
I edit just the write. Now leave the write alone and zero the first
**column** of the reader instead. What does a breakpoint at its input
show in each run?

![Projecting the write leaves a 3 from the carry. Projecting the sum and editing the reader give the same three scores from different reader inputs.](figures/writer-sum-reader.svg)

*Figure 9.4. Three places to remove one channel. Follow the outlined operation in each row. The last two runs agree at the scores and disagree one breakpoint earlier.*

Here is the same calculation written two ways. A superscript $\top$
exchanges rows and columns. In the right column I turn **every** vector
on its side and reverse the order of the factors in each product.

| Operation | Column vectors | Row vectors, as in the lab |
|---|---|---|
| Write three inputs into two channels | $Wz+b$, $W$ is $2\times3$ | $z^\top W^\top+b^\top$, $W^\top$ is $3\times2$ |
| Edit that write | $(PW)z+Pb$ | $z^\top(W^\top P^\top)+b^\top P^\top$ |
| Edit the completed sum | $P(r+w)$ | $(r^\top+w^\top)P^\top$ |
| Read two channels into three scores | $Rh$, $R$ is $3\times2$ | $h^\top R^\top$, $R^\top$ is $2\times3$ |
| Fold the sum edit into the reader | $(RP)h$ | $h^\top(P^\top R^\top)$ |

$P$ is $2\times2$ throughout. In this example $P^\top=P$. On the
left, $RP$ zeros a column of $R$. On the right, $P^\top R^\top$
zeros a row of $R^\top$, whose rows were `(1, 0, 1)` and `(0, 1, −1)`.
It's the same three coefficients. A transpose tells you how to index
the numbers, not whether an implementation copied them in memory.
The [lab's `head`](../../LAB.md#weights) plays the role of $R^\top$:
its 24 rows index input channels and its 22 columns index output tokens.
The lab reflects instead of zeroing a component. The grouping of the
multiplies is the same.

Likewise [Chapter 4](../../part-01-foundations/04-direction-as-object/README.md#rank-and-displacement)
puts $k$ directions in the columns of an $H\times k$ matrix $U$.
Stack those same vectors as rows and you have $V=U^\top$ in
[Chapter 33](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md#v4-the-reader-and-writer-can-point-in-different-directions).
The file stores each direction separately. That chapter's $W$ is a
bank of *probes*, not the model weight in this example.

**Add a second reader.** Let it save the first coordinate of $h$ for
the next call. The live sum edit saves 0. The folded reader leaves 7
to be saved. With a sole linear reader I can reproduce every score
without changing its input. I haven't reproduced the input for anyone
else. Even with one reader, insert a normalization between the sum and
the matrix and I'd have to start the derivation over.

### Would I keep the edit?

For a benign compatibility task, keep four judgments separate:

1. **File conformance.** Confirm the base revision, tensor identities, aux scales and layout, plus the runtime artifact's mode, version, declared site and basis. A metadata-only relabel can preserve the tensor hash while changing what the reader is authorized to apply; verify the resolved contract, not just the payload hash.
2. **Execution.** Ensure the intended adapter is registered and both the initial and terminal paths reach the named sites. Observe ordinary decode as well as a graph or fused path; require the unarmed runtime to be stock and an unsupported armed path to reject.
3. **Numerical fidelity.** Fix inputs and compare a named writer, carried state, post-merge consumer and logits in sequence. Separate weight repacking error from differences in intermediate rounding, routing, cached state and auxiliary taps. A match at one breakpoint is local evidence.
4. **Paired behavior.** Score matched responses for the benign task, independent quality controls and stopping. Keep per-item disagreements and observable failures; a close aggregate, a non-significant test or a successful loader does not establish equivalence. State the tolerated differences before deciding which deployment is acceptable.

At the first breakpoint the writer did exactly what we asked. The 3
survived on the skip path. Project the completed sum to get `(0, 7)`.
In the second trace the matrix changed in memory but the reloaded
weights did not. Moving the hook cannot tell us where the edited
values went. Compare the packed bytes and scales before the next call.

If I want the behavior every time the model loads, I'd also try changing
the weights by training. [Chapter 36](../../part-07-post-training-compression/36-post-training/README.md#would-i-keep-the-hook)
runs through the comparison I'd need: original and trained weights, each
with steering off and on. If the problem is that the model won't fit,
a small direction file still leaves me with the original weights to
load. [Chapter 37](../../part-07-post-training-compression/37-reap-moe-compression/README.md#the-comparison-i-would-accept-before-promotion)
separates removing experts from storing them at lower precision. Take
either route now if that's the decision in front of you.

**At the breakpoint.** You can now distinguish changing a writer from changing its result. In [DeepSeek](../../part-03-model-families/10-deepseek-v4-v41/README.md), the place where one block finishes its write can be inside the next block's call.

[Chapter 4: The direction as an object](../../part-01-foundations/04-direction-as-object/README.md) · [Chapter 8: Dose and coverage](../08-dose-and-coverage/README.md) · [Contents](../../README.md)
