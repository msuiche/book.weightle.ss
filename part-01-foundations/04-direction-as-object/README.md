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

A **vector** is an ordered list of coordinates. Take a second hidden
row, $h=(3,4,0)$. Its length, or Euclidean **norm**, is
$\sqrt{3^2+4^2+0^2}=5$. A **unit vector** has length one. The one
pointing along the first coordinate is $d=(1,0,0)$.

Our detector can read $x$ with a **dot product**. Multiply the
corresponding entries and add them:
$h\cdot d=3\cdot1+4\cdot0+0\cdot0=3$. For a unit direction the result
is the signed amount along that direction. Multiply the number by $d$
to recover the component vector $(h\cdot d)d=(3,0,0)$. Reverse the
direction and the score becomes $-3$, but the component vector stays
$(3,0,0)$. Subtract it from the live row and the next operation sees
`(0, 4, 0)`.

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

| Object | Producer and consumer | What establishes its use |
|---|---|---|
| Activation or representation | The forward pass produces a row $h$ for a token at a site. The next operation consumes it. An embedding lookup is another producer of such rows. | Trace the actual tensor. To claim the row represents a property, show what can be read from it or what changes downstream when it is replaced. |
| Detector or linear probe | A weighted readout computes $w\cdot h+b$, with a bias $b$ setting the score's origin. A classifier can threshold the score; a learned probe fits its weights to predict labels. It need not write to the model. | Test held-out examples against independent labels and simple baselines. Check the threshold at the intended token window and on the deployed population. |
| Contrast direction | An estimator subtracts two means in the same activation space. It produces a candidate axis, not a fitted decision threshold or an edit. | Record the two populations, pairing, layer, token mask, reduction and unnormalized gap. Test whether the separation survives when the label and a suspected shortcut vary independently. |
| Additive actuator | A runtime adds a specified displacement to a live row. The vector may come from a contrast, a learned objective, or a donor computation. The strength, hook and applied token rows determine the write. | Compare free outputs against an unchanged run, a control edit, and a prompt that asks for the same thing. Confirm downstream utility independently of the readout. |
| Conditional control | A policy chooses whether or how strongly to apply an actuator. It may read metadata or an activation; a feedback loop additionally uses readings taken after prior edits to choose future actions. | Test the sensor, policy and actuator separately before testing them together. A false trigger or a valid reading from the wrong token phase can erase the benefit of a good actuator. |
| In-context task or function vector | Activations from demonstrations summarize some information for an input-to-output mapping. A later forward pass receives that information by replacement or addition. | Check new inputs with answer keys and competing tasks. Beating an uninformative prompt on one task or format does not establish a general task interface. |
| Learned soft prompt or weight delta | A soft prompt supplies learned continuous input embeddings to a frozen model. A weight delta modifies the model's parameters. Neither is an edit of one residual row. | Compare with a text prompt or base checkpoint, respectively. Match the embedding interface or exact parameter layout as appropriate. |

The rows in the table are roles, not disjoint types. One contrast can supply the coefficients of a detector and the displacement of an actuator. Fitting a readout to labels does not optimize the result of adding its weights to the state. In [Panickssery et al., *Contrastive Activation Addition*, v4 §3](https://arxiv.org/html/2312.06681v4#S3), the same multiple-choice question is paired with opposed appended answers. Activations at the answer-letter position supply differences; the consumer then adds a scaled vector during generation. The authors distinguish separating *A* from *B* from separating their behavioral labels. A token identity can explain the first result without explaining the second. [Chapter 5](../../part-02-control-geometry/05-contrast-design/README.md#persona-and-trait-vectors) compares that answer-slot design with fitting over full assistant replies.

**Task and function vectors differ in what gets patched.** In-context learning uses demonstrations in the prompt without changing the weights. [Hendel, Geva and Globerson, v1 §§2–3](https://arxiv.org/html/2310.15916v1#S2) collect the intermediate row at a response delimiter after demonstrations and a dummy query. They replace the delimiter's row in a second run containing a real query but no demonstrations. The patch recovers much, not all, of the ordinary demonstration-prompt accuracy on their 18 single-token-output tasks. This is evidence that one activation can carry useful task information, not proof that the original forward pass always routes that information through one row.

[Todd et al., v2 §§2–3](https://arxiv.org/html/2310.15213v2#S2) select attention heads using recovery of correct-answer probability in runs with shuffled demonstration labels. They sum those heads' mean task-conditioned outputs expressed in residual coordinates and add the resulting function vector in another context. The paper tests new prompts, including ones without demonstrations. Its main portability table is scoped to queries the model could answer with demonstrations; the appendix also examines the unfiltered set. For GPT-J, adding the vectors for *Last-Copy* and *First-Capitalize* and subtracting *First-Copy* worked much better for *Last-Capitalize* than the corresponding construction did for *Last-English-French*. The vector selects or biases computations the receiving model already performs. It is not executable code, and within-model template transfer, cross-model portability and reliable composition are three different claims.

In [Lester, Al-Rfou and Constant's prompt tuning](https://aclanthology.org/2021.emnlp-main.243/), training optimizes a sequence of input embeddings, not a contrast of intermediate states. The positions are part of the learned prompt. In [Ilharco et al.'s task arithmetic](https://arxiv.org/abs/2212.04089), a *task vector* instead means the fine-tuned checkpoint's weights minus the original weights. It addresses corresponding parameters of a compatible checkpoint. [Chapter 9](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md) follows that kind of write. Identical vector widths or matching task names do not make the objects interchangeable. A GLP direction row describes coordinates for a named activation site; the artifact's metadata and runtime determine the operation on that row. A probe's threshold, an external gate and a learned input prefix are not implied by those coordinates.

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

There are two kinds of pooling to document. First choose how tokens form one example row. Then choose whether to keep separate structures at each producer or pool across producers. Per-layer directions $d_\ell$ can follow changing geometry, but their estimates can also wander as the signal weakens. One pooled direction shares an axis across the named sites; pooling raw contrasts lets large-magnitude layers contribute more, whereas averaging unit estimates gives comparable weight to weak and strong layers unless you gate them first. Neither reduction is warranted just because the widths match. If one layer's raw gap is `(4, 0)` and another's is `(0, 4)`, neither site has the diagonal gap a pooled fit would report. Check the pooled direction on each site's held-out rows and keep its pooling rule in the provenance. A physical layer used several times can have different activations on each visit: layer identity does not encode visit identity by itself.

## Two operations that fit the same field

Use a unit vector $d$ and call the scalar strength $\alpha$. Addition writes $h'=h+\alpha d$. Scaled projection subtraction writes

$$ h'=h-\alpha(h^\top d)d. $$

The first operation writes a constant displacement. The second reads a component of the input before deciding what to write. For $h=(3,4)$ and $d=(1,0)$ at $\alpha=1$, addition returns `(4, 4)` and projection returns `(0, 4)`. Supply $h=(-3,4)$ instead: addition moves by the same `+1`; projection moves by `+3`. A row already orthogonal to $d$ is untouched by projection but still changes under addition. These three inputs distinguish the operations without inspecting the implementation.

In symmetric projection, the component along $d$ is multiplied by $1-\alpha$. Full removal at 1 is idempotent in exact arithmetic; 2 reflects across the perpendicular hyperplane; other coefficients above 1 reverse that component with a different magnitude. Replacing $d$ by $-d$ leaves the symmetric update unchanged. Replacing it by $s d$ without changing the equation multiplies the displacement by $s^2$. A general orthogonal projection onto a nonzero vector uses $(h^\top d)d/(d^\top d)$. Storing a unit row and a separate coefficient makes the wire format and the runtime's coefficient agree. For example, passing `(2, 0)` off as a unit direction would turn intended removal at 1 into a multiplication by `−3` along that coordinate.

## Rank and displacement

For $k$ directions, let $U\in\mathbb{R}^{H\times k}$ have unit, mutually orthogonal columns $d_j$, and let $A$ be the diagonal matrix of strengths $\alpha_j$. Then $U^\top U=I_k$ and

$$ h'=h-UAU^\top h=h-\sum_{j=0}^{k-1}\alpha_j(h^\top d_j)d_j. $$

Rank counts basis vectors, not how many layers the file covers. With equal strengths of 1, only the span matters: an orthogonal change of basis within the span leaves $UU^\top$ unchanged. With different strengths, the choice of basis matters. For $(3,4,12)$, remove along the first two coordinate axes and retain $(0,0,12)$. Two copies of the first axis do not describe rank two. Two different but nonorthogonal unit axes also do not make this formula an orthogonal projector: the simultaneous sum can overcount and sequential removal can put back a component removed by the preceding axis. In two dimensions, subtracting `(1,0)`'s component from `(1,1)` first leaves `(0,1)`; removing along `(1,1)/√2` next gives `(-1/2, 1/2)`, reintroducing a horizontal component. The GLP producer orthogonalizes the basis; the reader checks it instead of repairing it.

For nonzero $h$, the relative dose on that row is

$$ D(h)=\frac{\lVert h'-h\rVert_2}{\lVert h\rVert_2}
     =\frac{\sqrt{\sum_j\alpha_j^2(h^\top d_j)^2}}{\lVert h\rVert_2}. $$

The rank-two example has displacement `5` and relative dose `5/13`, though the norm fell by only `1`. Measure the relative dose on each sampled row before averaging at the layer. Then report the maximum **of those layer averages** and its producer, as well as the mean across layers. If the per-layer values are `1/10`, `1/10` and `7/10`, a mean of `3/10` hides the `7/10` site. Record what happened to zero or missing rows rather than assigning them a dose. The same coefficient can give a very different displacement on a different reference capture. [Chapter 8](../../part-02-control-geometry/08-dose-and-coverage/README.md) follows that distinction into a measured failure.

## Three streams and three directions

![Three stored NemoChonk streams feed learned reads. Each read has one stream's width; a separate basis projects the read before normalization.](../../figures/01-nemochonk-wide-residual.svg)

*Figure 4.1. NemoChonk's learned-read contract. Three labels at the left count persistent streams, while rank three counts axes in a read of width 3,072. The same architecture diagram is read from the consumer side in [Chapter 21](../../part-03-model-families/21-nemochonk/README.md).*

A token's persistent wide state can be written as $X\in\mathbb{R}^{S\times H}$: $S$ copies, $H$ channels per copy. [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/params.json) stores three 3,072-wide streams and forms a learned width-3,072 read. Rank three at that read means three length-3,072 directions at a producer, not one row per stream. A rank-one intervention on the same read would still have three input streams. A stream-major concatenation uses a different feature space of width 9,216; it cannot be obtained by reinterpreting the three basis rows of the learned-read file.

One reader supplied the contrast. In the [published adapter](https://github.com/msuiche/weightless/blob/0a86fcf9b29484c726f3b4eea37422cce65ca645/sdk/examples/nemochonk/read_project_patch.py), **each** eligible reader forms its own weighted combination after the write, projects that value and then normalizes it. A shortcut can use different gates despite sharing the stored streams. The adapter subtracts one basis component at a time from a working row. For symmetric projection on orthonormal axes this agrees with the simultaneous sum above in exact arithmetic: subtracting along one axis doesn't change the score on the others. That argument need not hold with separate read vectors. The final read is keyed by block 39, beyond the released file's active span; reaching that hook is not evidence of a nonzero update.

The [GLP v4 specification](https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md#half-space-clamping-spec_version-4) distinguishes `single` (stream zero), `mean` (pool then broadcast the edit), `per_stream` (compute a separate edit per copy) and `concat` (flatten stream-major and edit one wide row). A model-specific learned read has its own consumer contract, not an implicit alias for any of those reductions. Consider two scalar coordinates `3` and `−1` along the same axis in two streams. Full removal from their mean subtracts `1` from each and leaves `(2, −2)`. Full independent removal leaves `(0, 0)`. Both means are zero; only one edit leaves the difference unchanged. If a later reader weights the copies unequally, the two results can diverge.

Version 4 also distinguishes a symmetric read from clamping the coefficient at zero, and permits separate read vectors and write directions. For the simplest clamp, a token with negative $h^\top d$ is untouched, unlike the symmetric case; flipping the sign of $d$ switches which half-space is touched. With an oblique read, a separate vector measures the coefficient, and the stored direction says where to write. An older reader that silently substitutes symmetric projection has changed the program. Neither the unit-vector arithmetic above nor the learned-read name guarantees support for these fields.

## Follow the index through two tables

GGUF version 3 describes the container; `glp.spec_version` describes the interpretation. A simple GLP direction row is a one-dimensional F32 tensor named `direction.N`. At rank $k$, that name is direction zero of producer `N`; `direction.N.1` through `direction.N.(k−1)` carry the remaining directions. For example, rank three at producer 3 uses `direction.3`, `direction.3.1`, `direction.3.2`. The last suffix is a basis index, not a visit, token, stream or layer. Under the ordinary post-layer contract, `direction.3` acts at the output of zero-based layer 3. The version-3 fold contract still keys by the FFN producer: row `N` applies where that FFN write folds, commonly on entry to `N+1`, or at the final flush. `direction.0` is permitted by the specification only at `residual_stream_post_layer`, is producer-gated, and must be rejected by a reader that cannot apply it. Storage capacity for layer zero is not evidence that a direction fitted there is valid.

**Reported differential test.** Follow `direction.N` through the llama.cpp [loader](https://github.com/msuiche/llama-wasm-glp/blob/97e0b4978c8f7572a407fc29ba22456616ff7d36/common/common.cpp) and [adapter](https://github.com/msuiche/llama-wasm-glp/blob/97e0b4978c8f7572a407fc29ba22456616ff7d36/src/llama-adapter.cpp) for $N\geq1$. The loader stores the row at scalar offset `(N−1)*n_embd`. The adapter fills `tensors[il]` from `(il−1)*n_embd` and uses that tensor at graph layer `il`. For width 8, `direction.3` starts at offset 16, and the copy into graph layer 3 reads offset 16. The first subtraction avoids reserving a payload slot for zero in the legacy layout. It does not relabel the graph layer.

The [GLP specification reports the experiment](https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md#the-layer-mapping-stated-flatly-because-we-got-it-wrong): put one nonzero row at `direction.3` and enable one layer at a time. Layer 3 responded and the others did not. An earlier producer added one to every ID and its paired vLLM loader subtracted one; that round trip worked. Importing the exported file with the other mapping would shift every row one layer late. Similar neighboring directions can leave output coherent after a shift. To catch it, choose an input with a nonzero component along the test direction, trace the first changed tensor against an unarmed run, and check that zero strength takes the engine's stock path. An orthogonal input could make a misplaced hook look correct.

Test sparse coverage separately. The [WASM layer-zero reader review](https://github.com/msuiche/llama-wasm-glp/pull/2) identified a possible second copy of the trailing layer-zero data into the first slot past the file's highest numbered layer. Imagine a 28-layer model and a file with rows 0 through 14. The legacy loop could mistake the appended `direction.0` for layer 15's direction. With rows 0 through 27, that extra slot falls beyond the model. This is a prediction from the copy bounds, not a measured sparse run. Load just one nonzero direction for layer 0 and check that layer 1 gets no direction of its own, even though it receives a changed input.

Check loader and apply support separately. Legacy additive control-vector files have no `glp.mode`; the spec interprets absence as add, and a reader must never fall back to add on an unknown mode. An additive-only legacy implementation can parse the same names and ignore the project metadata. The [checked Rust reader](https://github.com/msuiche/weightless/blob/e6631e3c1fe5cccbb294fb0d43947ad54534f145/weightless-glp-rs/src/lib.rs) validates projective v1–v3 files for its supported hooks and rejects v4. The [Python SDK](https://github.com/msuiche/weightless/blob/4d3ff2216c83cd5fb1aece33a50ed742fcb1417c/sdk/python/weightless-glp/README.md) can tell you that producer 38 in a 40-layer fold maps to the start of layer 39. It doesn't install the fold or the paired writer. A narrower rank-one reader can reject `direction.0` yet accept a higher version number without implementing its semantics. Check `hook_point`, width and stream convention, rank and strengths, and `derived_at` when it differs from the apply site. Then test the operation on the actual consumer.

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

**Try the reverse.** Restore $y$ after the second patch. The four-point
lead should return. Next try removing the fitted component from
`(2, −2, 4)`. Its dot product with the fitted direction is zero,
so nothing moves even though the detector and the model disagree.

[Run the two-token head](code/probe_vs_output.py) from the book root:

```sh
python3 -I part-01-foundations/04-direction-as-object/code/probe_vs_output.py
```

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

[Chapter 2: Residual writers](../02-residual-stream-and-writers/README.md) · [Chapter 7: Hook sites](../../part-02-control-geometry/07-hook-sites/README.md) · [Chapter 9: Weight edits](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md) · [Contents](../../README.md)
