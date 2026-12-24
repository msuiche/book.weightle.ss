# 4. The Direction as an Object

Suppose you stop a language model at layer 20 as it processes the
last token of a prompt. You save the activation row at that breakpoint,
let the model finish and record whether it refused to answer. After a
few hundred questions you build a detector. On every new question in
your test set, it correctly predicts whether the model will refuse
before the model writes a word.

Have you found what makes the model refuse?

If I find a flag in a Windows application that tells me a document is
open, I can clear it in the debugger. The application may still have
a handle to the file. I want to know who reads that flag and what the
program does next.

In a model I can ask the same question about a **direction**. It gives
me a way to read one number out of thousands of activations. I can
also change the live activations along that direction, resume execution
and watch what happens to the answer. The distinction matters even in
a model with only two possible next tokens.

**Try it at the output head.** In this example the last hidden row
contains three numbers, $(x,y,z)$. My detector predicts `yes` when
$x>0$ and `no` otherwise. The model gives `yes` a score of $z+y$ and
`no` a score of $z-y$. The higher score wins. Start with `(2, 2, 4)`.
Both predict `yes`: my detector sees 2 and the model’s scores are 6
and 2. Now change only the first number to −2. My detector switches to
`no`. The model still gives `yes` a four-point lead. You can see why
just by looking at which numbers the two calculations read.

I chose those three coordinates so we could inspect the entire
calculation. In a real decoder we have to discover which combinations
of numbers matter. How would we find one in a set of saved rows?

## What kind of vector is this?

A **vector** is an ordered list of coordinates. At my breakpoint it's
a row of numbers. A **direction** tells me which way to move through
those coordinates. `(1, 0, 0)` and `(2, 0, 0)` point the same way.
If I add them to a row in separate runs, the second edit moves twice
as far. I want a way to specify the distance separately.

Take $h=(3,4,0)$. I use three short loops:

1. **Dot product.** Multiply matching entries and accumulate. With
   $d=(1,0,0)$, the score $h\cdot d=3\cdot1+4\cdot0+0\cdot0=3$.
   The notation $h^\top d$ means the same thing with column vectors.
2. **Norm.** Dot a vector with itself and take the square root. Its
   Euclidean length is $\lVert h\rVert_2=\sqrt{9+16+0}=5$. Divide
   each coordinate by that length to get a **unit vector** along $h$:
   `(0.6, 0.8, 0)`. The direction $d$ already has length one.
3. **Orthogonal projection.** For unit $d$, the score is a signed
   distance along the axis. Multiply it by $d$ to recover the part of
   $h$ along that axis: $p=(h\cdot d)d=(3,0,0)$. The remainder
   $h-p=(0,4,0)$ is perpendicular to $d$: their dot product is zero.

I check both `p + remainder == h` and `dot(remainder, d) == 0`,
allowing for rounding. Reverse $d$ and the score changes sign. So does
the vector I multiply it by. The projected part stays the same.
A learned map like `q_proj` in [Chapter 2](../02-residual-stream-and-writers/README.md)
has no such perpendicular-remainder requirement.

**Try a direction between channels.** Let $a=(3/5,4/5,0)$ and take
a different row $u=(5,0,0)$. The score $u\cdot a$ is `3`, the projected part
is `(1.8, 2.4, 0)` and the remainder is `(3.2, −2.4, 0)`. Removing
a component has put a **negative** value into a channel that was zero.
Check the remainder: `3.2 × 0.6 − 2.4 × 0.8 = 0`. Clearing one
array element would have done something quite different.

**Cosine similarity** divides the dot product by both lengths:
$\cos(h,d)=(h\cdot d)/(\lVert h\rVert_2\lVert d\rVert_2)$.
It measures alignment: $1$ for the same orientation, $0$ for a right
angle and $-1$ for the opposite orientation. Doubling the row to
`(6, 8, 0)` doubles the detector score but leaves the cosine at $3/5$.
The row `(3, 0, 0)` has the original score of 3 but a cosine of 1.
A zero vector has a dot product with every direction, but no defined
cosine or unit direction. Neither the score nor the cosine is a probability.

The coordinates might refer to a [residual stream](../02-residual-stream-and-writers/README.md)
at a named layer, the input embedding space, or the much larger space of
all checkpoint weights. A useful detector can combine many channels.
Before treating a file of numbers as a control, identify what produced
them and where the engine will use them.

| Role | Operation | Evidence I want |
|---|---|---|
| Activation | A lookup or computation produces a row $h$. | Identify the token, site and next reader. |
| Detector or linear probe | Read $w\cdot h+b$. A learned probe fits weights $w$ and bias $b$ to labels. | Predict independent labels on held-out rows at the intended token boundary. |
| Contrast direction | Subtract two group means. | Test whether the gap survives changes in wording or token identity. |
| Actuator | Change a live row, for example by adding a displacement. | Trace the next read and grade generated answers against controls. |
| Conditional control | A policy decides when or how strongly to edit. | Test the detector, policy and write separately. For feedback, trace how an earlier edit alters a later decision. |
| Task or function vector from demonstrations | Transfer an activation or sum of head outputs into a new run. | Check answers on new inputs, against competing tasks and ordinary prompting. |
| Soft prompt or weight delta | Supply learned input embeddings or change checkpoint parameters. | Match positions or parameter layout; compare with text prompting or the original checkpoint. |

One array can play several roles. In [Panickssery et al.,
*Contrastive Activation Addition*, v4 §3](https://arxiv.org/html/2312.06681v4#S3),
the authors append opposing answers to the same multiple-choice question,
take activation differences at the answer letter and add a scaled vector
during generation. A detector could simply distinguish *A* from *B*.
[Chapter 5](../../part-02-control-geometry/05-contrast-design/README.md#persona-and-trait-vectors)
compares that design with fitting over full replies.

When I see *task vector* in a paper, I look for the destination of
the copy:

- [Hendel, Geva and Globerson, v1 §§2–3](https://arxiv.org/html/2310.15916v1#S2)
  copy a response-delimiter activation from a demonstration prompt
  with a dummy query into a real query without demonstrations. They
  recover much of the original accuracy on 18 single-token-output tasks.
  Other routes for the same information remain possible.
- [Todd et al., v2 §§2–3](https://arxiv.org/html/2310.15213v2#S2)
  identify heads by recovering correct-answer probability after
  shuffling demonstration labels. They add a sum of mean head outputs
  in residual coordinates. Their main transfer table conditions on
  success with demonstrations; the appendix also examines unfiltered
  queries. On GPT-J, composing vectors worked better for *Last-Capitalize*
  than *Last-English-French*. Transfer and composition need separate tests.
- [Lester, Al-Rfou and Constant](https://aclanthology.org/2021.emnlp-main.243/)
  train a sequence of input embeddings with the model frozen.
  [Ilharco et al.](https://arxiv.org/abs/2212.04089) subtract the original
  checkpoint's weights from the fine-tuned weights. [Chapter 9](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md)
  follows that parameter-space edit.

## Estimate a direction before assigning it a meaning

Take activations from the same site and the same execution phase. Let $h_i\in\mathbb{R}^H$ be the width-$H$ vector selected for example $i$. For groups with $n_+$ and $n_-$ examples, compute each group's mean, then subtract:

$$
\mu_+=\frac{1}{n_+}\sum_{i\in +} h_i,\qquad
\mu_-=\frac{1}{n_-}\sum_{i\in -} h_i,\qquad
v=\mu_+-\mu_-,\qquad d=\frac{v}{\lVert v\rVert_2}.
$$

If $v=0$, the estimator gives no line. If $v$ is small, normalizing it can make noise look like a perfectly respectable unit vector. Preserve the unnormalized gap and record how the rows were selected. A last-nonpad-token vector and an average across content tokens can differ even for the same prompt. So can two read sites with the same width. In a matched design with one vector from each condition for each document, averaging the within-document differences equals the difference of the two means. Pairing still matters: it tells you which differences belong together and which documents must stay together when holding examples out.

**Fit a direction to four answers.** Suppose we saved the following
rows just before the two-token head ran. Group them by the token the
model actually chose.

| Next token | First row | Second row | Mean |
|---|---|---|---|
| `yes` | `(2, 2, 3)` | `(2, 2, 5)` | `(2, 2, 4)` |
| `no` | `(−2, −2, 3)` | `(−2, −2, 5)` | `(−2, −2, 4)` |

Subtract the second mean from the first. The difference is $v=(4,4,0)$,
so the unit direction is $d=(1,1,0)/\sqrt{2}$. Its scores are
$2\sqrt{2}$ for `yes` and $-2\sqrt{2}$ for `no`. Reading $x$ alone
would also get all four answers right. So would reading $y$ alone.

Look at the actual weights of the output head. The rows for `yes` and
`no` are `(0, 1, 1)` and `(0, −1, 1)`. Subtracting those rows gives
`(0, 2, 0)`: only $y$ affects the difference between the logits. The
fitted direction picked up $x$ because $x$ and $y$ always moved together
in the capture. A hundred more rows with that same property would leave
us with the same problem.

I record two reductions. First, how did several tokens turn into one
example row? Second, did I fit a separate direction at each layer or
pool the layers? Suppose two layers give raw gaps of `(4, 0)` and
`(0, 1)`. Averaging gives `(2, 0.5)`. Normalize each gap **first** and
the average is `(0.5, 0.5)`. The weak layer now has equal influence,
even if its gap came from noise. Neither layer produced the diagonal
on its own. Test a shared axis on held-out examples at each site.
If the same layer runs several times, keep the visit number too.

## Two operations that fit the same field

Use a unit vector $d$ and call the scalar strength $\alpha$. Addition writes $h'=h+\alpha d$. Scaled projection subtraction writes

$$ h'=h-\alpha(h^\top d)d. $$

The first operation writes a constant displacement. The second reads a component of the input before deciding what to write. For $h=(3,4)$ and $d=(1,0)$ at $\alpha=1$, addition returns `(4, 4)` and projection returns `(0, 4)`. Supply $h=(-3,4)$ instead: addition moves by the same `+1`; projection moves by `+3`. A row already orthogonal to $d$ is untouched by projection but still changes under addition. These three inputs distinguish the operations without inspecting the implementation.

I can predict the score after the write without recomputing the whole
row. Dot both sides with $d$. Since $d^\top d=1$, addition increases
the score by $\alpha$; symmetric projection subtraction multiplies
it by $1-\alpha$. At strength `1` the score becomes zero. Repeating
the removal does nothing in exact arithmetic. At `2` the score changes
sign with the same magnitude: a reflection.

If I use a nonzero axis $v$ of arbitrary length, the projected part is
$(h^\top v)v/(v^\top v)$. The denominator compensates for using $v$
twice. Omit it and doubling the axis quadruples the displacement.
Passing `(2, 0)` off as a unit direction turns intended removal at
strength `1` into multiplication by `−3` along that coordinate.

**Field lab · A direction with a sign.** Use the [paired label rows](../../LAB.md#contrast)
to write down two predictions. Reverse the direction: what changes in
the signed reading? What changes in an ordinary projection? Check the
two appearances of the direction in the subtraction before you answer.
Keep the predictions for Chapter 8, where strength can exceed one.

## Rank and displacement

How many independent directions can the edit reach? That's its
**rank** when all the selected strengths are nonzero. Start with
`(3, 4, 12)`. Remove the first coordinate and I get `(0, 4, 12)`.
Remove the second as well and I get `(0, 0, 12)`. Repeating the first
removal twice could never have reached that row.

For $k$ mutually perpendicular unit directions $d_j$, I can do the
same thing in a loop: read each score from $h$, scale it by its
strength $\alpha_j$, multiply by its direction and subtract the
accumulated update. Put the directions in the columns of $U$ and
their strengths on the diagonal of $A$. The dot products of every
pair of columns form the identity matrix, $U^\top U=I_k$. The matrix
expression and the loop give the same result:

$$ h'=h-UAU^\top h=h-\sum_{j=0}^{k-1}\alpha_j(h^\top d_j)d_j. $$

With all strengths `1`, rotating the perpendicular axes within the
same span leaves $UU^\top$ unchanged. With unequal strengths the
choice of axes matters. And if the axes aren't perpendicular, adding
their projections can double-count a component. Trying to fix this
by making the edits in sequence can restore a value I just removed.
Start at `(1, 1)` and remove along `(1, 0)` to reach `(0, 1)`.
Removing along `(1, 1)/√2` now leaves `(−1/2, 1/2)`. The first
coordinate is back.

For nonzero $h$, the relative dose on that row is

$$ D(h)=\frac{\lVert h'-h\rVert_2}{\lVert h\rVert_2}
     =\frac{\sqrt{\sum_j\alpha_j^2(h^\top d_j)^2}}{\lVert h\rVert_2}. $$

The rank-two example has displacement `5` and relative dose `5/13`, though the norm fell by only `1`. Measure the relative dose on each sampled row before averaging at the layer. Then report the maximum **of those layer averages** and its producer, as well as the mean across layers. If the per-layer values are `1/10`, `1/10` and `7/10`, a mean of `3/10` hides the `7/10` site. Record what happened to zero or missing rows rather than assigning them a dose. The same coefficient can give a very different displacement on a different reference capture. [Chapter 8](../../part-02-control-geometry/08-dose-and-coverage/README.md) follows that distinction into a measured failure.

## Three streams and three directions

![Three stored NemoChonk streams feed learned reads. Each read has one stream's width; a separate basis projects the read before normalization.](../../figures/01-nemochonk-wide-residual.svg)

*Figure 4.1. NemoChonk's learned-read contract. Three labels at the left count persistent streams, while rank three counts axes in a read of width 3,072. The same architecture diagram is read from the consumer side in [Chapter 21](../../part-03-model-families/21-nemochonk/README.md).*

A token's persistent wide state can be written as $X\in\mathbb{R}^{S\times H}$: $S$ copies, $H$ channels per copy. [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/params.json) stores three 3,072-wide streams and forms a learned width-3,072 read. Rank three at that read means three length-3,072 directions at a producer, not one row per stream. A rank-one intervention on the same read would still have three input streams. A stream-major concatenation uses a different feature space of width 9,216; it cannot be obtained by reinterpreting the three basis rows of the learned-read file.

One reader supplied the contrast. In the [published adapter](https://github.com/msuiche/weightless/blob/0a86fcf9b29484c726f3b4eea37422cce65ca645/sdk/examples/nemochonk/read_project_patch.py), **each** eligible reader forms its own weighted combination after the write, projects that value and then normalizes it. A shortcut can use different gates despite sharing the stored streams. The adapter subtracts one basis component at a time from a working row. For symmetric projection on orthonormal axes this agrees with the simultaneous sum above in exact arithmetic: subtracting along one axis doesn't change the score on the others. That argument need not hold with separate read vectors. The final read is keyed by block 39, beyond the released file's active span; reaching that hook is not evidence of a nonzero update.

For a smaller example, take scores `3` and `−1` along one axis in
two streams. Remove their mean by subtracting `1` from each: the
result is `(2, −2)`. Remove each score independently and the result
is `(0, 0)`. Both means are zero. A reader that uses only the first
stream sees `2` in one run and `0` in the other.

## Follow the index through two tables

If a saved direction misses its target, I follow the [loader](https://github.com/msuiche/llama-wasm-glp/blob/97e0b4978c8f7572a407fc29ba22456616ff7d36/common/common.cpp)
and [adapter](https://github.com/msuiche/llama-wasm-glp/blob/97e0b4978c8f7572a407fc29ba22456616ff7d36/src/llama-adapter.cpp)
to the first changed row. A [reported single-row test](https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md#the-layer-mapping-stated-flatly-because-we-got-it-wrong)
found that `direction.3` changed graph layer 3 even though storage
began counting at a different offset. At the post-layer site, a
reader unable to apply layer zero must reject it. The [sparse-coverage
review](https://github.com/msuiche/llama-wasm-glp/pull/2) raised a possible
duplicate write from that slot; it didn't measure one.

[Chapter 33](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md)
traces both tables, deferred writes and the [GLP format's stream and clamp rules](https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md#half-space-clamping-spec_version-4).
Check the actual reader's scope: the [Rust reader](https://github.com/msuiche/weightless/blob/e6631e3c1fe5cccbb294fb0d43947ad54534f145/weightless-glp-rs/src/lib.rs)
rejects v4; the [Python helper](https://github.com/msuiche/weightless/blob/4d3ff2216c83cd5fb1aece33a50ed742fcb1417c/sdk/python/weightless-glp/README.md)
can locate a fold without installing it.

## Make the detector and the model disagree

Return to `(2, 2, 4)`. This row did not appear among the four examples
we fitted. Put a breakpoint just before the output head. Take another
row, `(−2, −2, 4)`, from a run that answered `no`. Copy the first
coordinate from that donor into the live row. Then start again and
copy only the second coordinate.

![The detector reads x. The two token scores depend on y and z. Replacing x flips the detector alone; replacing y flips the model’s choice alone.](figures/04-probe-vs-output.svg)

*Figure 4.2. Two interventions at the same breakpoint in an illustrative
decoder. Each starts from the original row. The detector observes a copy;
the output head reads the live row.*

| Change | Live row | Detector | Logits: yes, no | Model |
|---|---|---|---|---|
| None | `(2, 2, 4)` | yes | 6, 2 | yes |
| Copy $x$ | `(−2, 2, 4)` | no | 6, 2 | yes |
| Copy $y$ | `(2, −2, 4)` | yes | 2, 6 | no |
| Remove the fitted direction | `(0, 0, 4)` | no | 4, 4 | tie |

The last row is the trap. Subtracting the component along the fitted
direction removes `(2, 2, 0)`. The model loses its preference for
`yes`. If we had run only that test, we might have credited both
coordinates. The two single-coordinate replacements tell us which
one mattered. A tie leaves the choice to the decoder’s tie rule.

**Check the mechanism.** Restore $y$ after the second patch. The
four-point lead returns. Next add `10` to $z$ alone. Both logits
rise by `10` and the margin stays fixed. I would miss this distinction
if I logged only the `yes` score. For this head I can prove the result
for every input: $(z+y)-(z-y)=2y$. The patches check that the live
calculation obeys the formula at the breakpoint.

At layer 20 the next instruction is rarely an output head. Other
layers can amplify the change, cancel it or recover the same information
from a different path. To investigate the refusal detector, keep new
questions out of the fit. Record a baseline answer, change the live
row and follow it into the next block. Check the answer independently
of the detector. If its score fell, did the model answer the question,
change the subject or stop early?

A **probe** tests what we can read. An **ablation** tests what changes
when we remove something. A **patch** tests what transfers when we
substitute a value from another run. Even a successful patch can
create a state the model rarely visits on its own. [Chapter 5](../../part-02-control-geometry/05-contrast-design/README.md)
shows how the choice of examples can make a detector look convincing
for the wrong reason.

### Challenges

**Paper.** Start from `(4, −2, 7)`. Predict the detector label and
the `yes` minus `no` margin. Remove the component along the fitted
axis `(4, 4, 0)`, accounting for its length. Does that removal move
the margin toward a tie? Does it change the detector label?

**CPU.** With Python 3.10 or later, [run the two-token head](code/probe_vs_output.py)
from the book root. Then find a donor for which copying **only**
$x$ into `(2, 2, 4)` makes full removal of the fitted axis leave the
patched row unchanged. Predict both labels before running the code.
Replace `donor` below with your own choice and repeat.

```sh
python3 -I part-01-foundations/04-direction-as-object/code/probe_vs_output.py
```

```python
from runpy import run_path

m = run_path("part-01-foundations/04-direction-as-object/code/probe_vs_output.py")
donor = (0, 0, 0)
row = m["patch"]((2, 2, 4), donor, 0)
after = m["remove"](row, (4, 4, 0))
print(row, after, m["observe"](row), m["observe"](after))
```

### Answers

**Paper.** The detector says `yes`; the margin is `−4`. The dot
product with the raw axis is `8` and the squared axis length is `32`.
Subtract `(8/32) × (4, 4, 0) = (1, 1, 0)`. On `(3, −3, 7)` the
detector still says `yes` and the margin is `−6`. Removing the fitted
component strengthened the model's preference for `no`.

**CPU.** The patched row is `(x, 2, 4)`. An unchanged row requires
`4x + 8 = 0`. Any donor starting with `−2` works. The detector
says `no`, the head scores `6, 2` and the model chooses `yes`.
This disagreement survives complete removal because the edited row
was already perpendicular to the fitted direction.

**At the breakpoint.** A prediction can change while the answer stays fixed. Before fitting another axis, [look for the shortcut](../../part-02-control-geometry/05-contrast-design/README.md) the first one could have learned.

[Chapter 2: Residual writers](../02-residual-stream-and-writers/README.md) · [Chapter 7: Hook sites](../../part-02-control-geometry/07-hook-sites/README.md) · [Chapter 9: Weight edits](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md) · [Contents](../../README.md)
