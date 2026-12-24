# 2. The Residual Stream and Its Writers

Stop at the return from a [Muse Glimmer decoder layer](../../part-03-model-families/22-muse-glimmer/README.md#222-inspect-the-two-skip-additions-and-the-saved-mlp-base).
The caller gets two tensors, `hidden_states` and `residual`. The next
layer starts by assigning `residual = hidden_states`. Why would it
throw away the second tensor?

Follow one token through the last addition. Suppose the layer has
accumulated `[4, 1]` and its feed-forward network contributes `[−1, 2]`.
I’ve reduced the width to two numbers so we can keep the whole trace
in view. The accumulated row is the **residual stream**. The operation
that supplies the update is a **writer**. The next operation that
reads the result is its **consumer**.

Muse adds the two rows before returning. Its caller receives
`([3, 3], [4, 1])`: the finished sum and the saved input to that
addition. Another implementation can defer the addition and return
`([−1, 2], [4, 1])`. In both cases the next computation needs `[3, 3]`.
If your debugger adds the two fields unconditionally, one trace will
look right and the other will show `[7, 4]`.

## Skip paths and normalization

In a simple pre-norm block, call the incoming token row `x`. Attention
reads a normalized view of `x` and writes an update. The feed-forward
network reads a normalized view of the resulting sum and writes another
update.

```text
a = x + attention(norm1(x), cache)
y = a + mlp(norm2(a))
```

The skip paths carry `x` and `a` around the sublayers. A writer produces an
update. A read creates a value for a consumer; it may be a distinct tensor
or a register-only intermediate, rather than an alias of the stream. An
engine can keep an update and its base apart until the next kernel needs
their sum.

**Which side of the add?** For width $H$, an RMSNorm transforms channel
$j$ of a row $x$ into

$$
\mathrm{RMSNorm}(x)_j =
g_j x_j \Big/ \sqrt{\epsilon + H^{-1}\sum_{k=1}^{H}x_k^2}.
$$

$g_j$ is a learned gain and $\epsilon$ is the stabilizer at small
magnitudes. With unit gains and negligible $\epsilon$, `[3, 4]` becomes
`[0.8485, 1.1314]`. Both outputs depend on both inputs. RMSNorm does not
subtract a mean; LayerNorm does. In pre-norm, the original `x` remains
the base of the addition; in post-norm the sum itself is normalized.
Sandwich designs can normalize before the sublayer and normalize the writer
before adding the skip. All three may return the same shape. See
[the RMSNorm paper](https://arxiv.org/abs/1910.07467) for the normalization
and [the original Transformer](https://arxiv.org/abs/1706.03762) for a
post-norm reference.

### What a projection does to a row

Treat a hidden row of width $H_{\mathrm{in}}$ as a column vector $x$ for
the calculation. A linear map uses a weight matrix with logical shape
$[H_{\mathrm{out}},H_{\mathrm{in}}]$: row $j$ of the matrix supplies the
coefficients for output $j$. Add a bias at each output if the module has
one. For $x=[2,-1]^\top$ and weight rows `[1,3]`, `[2,0]`, `[0,4]`, the
three dot products are `−1`, `4`, `−4`. A runtime can store weights
transposed or packed and compute many token rows in one matrix multiply.
Changing the stored layout doesn't change the dot products the operation
owes its consumer.

Separate maps can read the same input and return equal-shaped vectors;
they still do different jobs. For attention, the **query** is compared
against **keys**, and the scores weight the **values**. A **head** is one
such comparison-and-mixing computation. A feature channel inside a head
is not itself a head. Likewise, a learned projection such as `q_proj`
need not be the orthogonal projection of [Chapter 4](../04-direction-as-object/README.md).

## Attention is a writer

In one head, let $q$ be the query at the current position. The layer
retains a key $k_i$ and a value $v_i$ for each admissible position $i$.
Start from the normalized input; each of Q, K and V is a different learned
map of that input. The head compares $q$ with each key using
$s_i=q^\top k_i/\sqrt{d}$, where $d$ is the query and key head dimension.
Causality or a window can exclude a position; assign it logit $-\infty$
before softmax. For the nonexcluded set $I$, with at least one key, the
head returns

$$
z=\sum_{i \in I}w_i v_i,\qquad
w_i=\frac{\exp(s_i)}{\sum_{j \in I}\exp(s_j)}.
$$

With two equal finite scores and values `[2, 0]` and `[0, 4]`, the result
is `[1, 2]`. Hide the second position with the mask and the result becomes
`[2, 0]`. Simply setting its score to zero would still let it contribute.
The engine concatenates query-head results, applies the attention output
projection (`o_proj` in many implementations), and adds or defers that
writer. The tensor containing individual head outputs is not the residual
update; a single head coordinate can write into many residual channels.

Rotary embeddings rotate pairs of coordinates in Q and K at the current
position. With the same frequency for both operations, a dot product
depends on the difference between their rotation angles. Check whether
the cache contains keys already rotated; rotating them again on decode
changes the scores while preserving shapes. Grouped-query attention shares
KV heads among several query heads. The original [GQA paper](https://arxiv.org/abs/2305.13245)
defines that design. With 64 Q heads and eight KV heads, there are eight Q
heads per group, not 64 KV rows. A broadcast view in a reference implementation
is not evidence that production stores eight physical copies.

### Read the slab, then find the allocator

![One query reads a logical sequence of key/value slots through a block table; different slots map to pages in a different physical order.](figures/logical-kv-pages.svg)

*Figure 2.1. Illustrative paged attention for one layer and one KV head. Pages
hold adjacent logical positions, but their physical order need not follow the
sequence. A solid arrow means position lookup; dashed means data read.*

With full attention and no prefix sharing, the uncompressed logical KV
payload at one layer is $2BTKd\,b$ bytes: $B$ requests of equal length $T$,
$K$ KV heads, head width $d$ for each of K and V, $b$ bytes per scalar,
and the factor of two for keys and values. With one request, four positions,
two KV heads, width eight and two-byte scalars, the payload is `256` bytes.
The estimate excludes allocator slack, scale arrays, block tables and
replication. A sliding layer may retain fewer live positions, and an MLA
implementation can retain a compressed latent rather than the expanded
K/V tensors. An inference trace should record the sequence-to-slot map
and the length the kernel can see. A storage dump alone cannot tell you
which entries are logically live. The mapping is derived from the design
in the [PagedAttention paper](https://arxiv.org/abs/2309.06180).

### Classify the mixer by what survives

Attention lets tokens exchange information. A pointwise MLP reads one row
at a time; it can change that row without looking up another position.
A recurrent mixer passes a summary to the next position, sometimes with
a separate short convolution history. These operations can all write the
same width into the residual stream. For cache work, ask what each one
will read the next time it runs.

| Operation or design choice | What a later position can read | What to check first |
|---|---|---|
| Full causal attention | A key and value for each retained earlier position and the current one | Whether the logical length matches the live positions in the block table |
| Grouped-query attention (GQA) | Shared K/V heads; the position policy is a separate choice | The Q-to-KV head mapping and whether any expansion is materialized |
| Sliding-window or sparse attention | An allowed subset of positions, which can vary by layer or query | The mask or selection rule, then whether excluded entries were physically discarded |
| Multi-head latent attention (MLA) | Information represented through a learned compressed KV latent | Which representation the implementation actually records; [Chapter 19](../../part-03-model-families/19-kimi-k3/README.md) |
| Recurrent mixers, including delta-rule and state-space designs | A state updated by each position; any local history the mixer additionally carries | Update order, state slot and reset policy; [Kimi K3](../../part-03-model-families/19-kimi-k3/README.md) and [Nemotron](../../part-03-model-families/20-nemotron/README.md) |
| Pointwise dense or routed feed-forward work | No temporal state of its own in the usual token-wise implementation | The selected writer and whether its output was folded |

These categories can coexist in one model and are not alternative names
for a cache allocator. Grouping by head says nothing about the window;
a sparse compute mask doesn't prove that the cache allocates less. Try
two prompts with the same suffix and different prefixes. A trace of the
first decode call can establish whether that layer looks up old positions
or reads an already updated state. Matching suffix tokens alone do not
make either state identical.

## Gated feed-forward writers

A dense gated MLP often has `up_proj`, `gate_proj` and `down_proj`. Denote
the corresponding weight matrices by $W_u$, $W_g$ and $W_d$; the normalized
input column is $h$. If the intermediate width is $M$, the first two
outputs have $M$ entries and the last has $H$. For SwiGLU,

$$
f(h)=W_d\big((W_u h)\odot\mathrm{SiLU}(W_g h)\big),
\qquad \mathrm{SiLU}(z)=z/(1+\exp(-z)).
$$

$\odot$ multiplies channels independently. An up coordinate of `2` and
a gate logit of `0` give `0` before the down projection. If the logit is
`1`, that channel contributes about `1.462` before the down projection.
Tensor-parallel engines may shard the intermediate dimension, fuse the up
and gate matrices, or reduce partial down-projection results. The residual
addition must see the logically complete writer, even when no one kernel
materializes it on every worker. See [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202).

## A completed sum

![Muse decoder: both adds finish before the caller receives the hidden tensor and the saved MLP base.](../../figures/02-muse-post-layer-residual.svg)

*Figure 2.2. In this Muse Glimmer 1.5 decoder, both additions have already happened at return. The second field saves the state just before the MLP write.*

In the [pinned Muse implementation](https://github.com/msuiche/weightless/blob/0a86fcf9b29484c726f3b4eea37422cce65ca645/sdk/examples/muse-glimmer/muse_glimmer_pr75696.py),
`MuseGlimmerDecoderLayer.forward` overwrites the incoming `residual` local,
runs `input_layernorm` and `self_attn`, normalizes the attention output,
then adds its base. It saves that sum again, runs the pre-FFN norm and
the MLP, normalizes the writer and adds the saved sum a second time.
The tuple is `(complete_state, saved_mlp_base)`. At the next block,
watch the first assignment: it takes the **first** field as the new base,
discarding the old second field. That is where you can rule out a deferred
addition in this implementation.

That first assignment explains the opening trace. The `[4, 1]` row has
already contributed to `[3, 3]`. Overwriting the local name `residual`
doesn’t subtract its contribution. To distinguish the two implementations,
break at the next normalization and inspect the row it normalizes.
[GLM's decomposed pair](../../part-03-model-families/12-glm-kimi/README.md)
and [Nemotron's fused path](../../part-03-model-families/20-nemotron/README.md)
show why a universal tuple rule would also fail in the other direction.

## A learned read

![Three NemoChonk streams feed a weighted read; the selected read changes before normalization.](../../figures/01-nemochonk-wide-residual.svg)

*Figure 2.3. [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/params.json) keeps three rows per token. A particular consumer sees a weighted sum as wide as one row.*

Take a single coordinate from the three rows: `2, 4, 8`. If the read weights are `0.5, 0.25, 0.75`, the consumer sees `8`. The arithmetic mean would be `14/3`. Those weights need not sum to one. Another consumer can learn different weights and see a different number at the same instant.

**Prediction.** If you change only the local read, can an independent second
reader see the change? No, provided it reads the original rows before any
downstream write. Change the stored rows instead and both readers may see it.
The [NemoChonk adapter](https://github.com/msuiche/weightless/blob/0a86fcf9b29484c726f3b4eea37422cce65ca645/sdk/examples/nemochonk/read_project_patch.py)
makes the distinction concrete: it calls `read.readout.read(streams)` for a
post-write consumer and normalizes that consumer's value. The code can
transform that value and still return `streams` unchanged. Separate reads
can route to the next mixer or a shortcut. A final readout can be a
different caller altogether.

### Wider state and deferred folds

Let $X$ be an $S\times H$ persistent array per token, with $S$ streams of
width $H$. A read might be $r=a^\top X$, where $a$ is a length-$S$ vector of
read coefficients. A possible write is $X'=MX+b u^\top$, with $M$ an
$S\times S$ retention and mixing matrix, $u$ a width-$H$ writer and $b$
a length-$S$ distribution of that writer. These equations describe one
family of hyper-connections; they do not prescribe gate normalization.
If $M$ is the identity and $b=(1,0,0)$, a write affects only the first
stream. A reader with $a=(0,1,0)$ sees no immediate change. Other gates can
depend on the very state they are reading.

Storage can be `[T,S,H]` or `[T,H,S]` for $T$ token rows;
a flat last dimension of size $SH$ encodes either order. Given two streams
`[1,2]` and `[3,4]`, stream-major flattening gives `[1,2,3,4]`;
hidden-major gives `[1,3,2,4]`. Select stream zero by indexing before
flattening or prove the stride convention. A norm or vector length will
not reveal a transpose. In [DeepSeek](../../part-03-model-families/10-deepseek-v4-v41/README.md),
the writer and coefficients can travel separately until a fold combines
them, with the final outstanding write drained after the last iteration.
At the breakpoint, ask which layer **produced** the writer and which call
**applies** it. Those labels can differ by one.

## Dispatch is data dependent

![Selected experts transform the token row; the router weights their outputs before the skip addition.](figures/routed-writer.svg)

*Figure 2.4. A toy top-two mixture. The token row is also the input to each selected expert; the router supplies choices and weights.*

For expert outputs `[2, 0]` and `[0, 4]` and weights `0.75, 0.25`, the update is `[1.5, 1]`. Following only the highest-scoring branch loses the entire second coordinate. Across a batch, the engine can gather tokens by expert, run several experts together and scatter the answers back. A kernel launch count won't tell you which two experts this token visited.

A router usually scores all candidate experts, selects its top $k$, and
computes coefficients either from the selected logits or from a normalized
set of scores. Verify the order in the implementation; selecting top-$k$
and applying softmax over the whole list are different from normalizing
the selected $k$ alone. A *shared expert* can run regardless of the route
and contribute through a separate branch. With expert parallelism, the
route indexes a distributed owner: dispatch sends token rows to the
selected GPUs, and a combine sends the weighted results to the workers
responsible for the residual rows. Compare sender token IDs, receiver
expert offsets, and inverse-scatter positions. A correct set of expert
IDs and a wrong inverse permutation can still generate an output of the
right width. [GPT-OSS](../../part-03-model-families/24-gpt-oss/README.md)
and [Kimi](../../part-03-model-families/19-kimi-k3/README.md) give distinct
examples of routing and transport.

## What survives the next token?

The residual usually lives for a token's trip through the stack. A later
token starts from its own embedding. It inherits **effects** from the
earlier positions through the cache or another request-owned state.
A causal convolution may retain a ring of recent inputs. A recurrent
mixer retains an evolving state that summarizes prior inputs; counting
its slots as KV positions doesn't make sense. An n-gram lookup can also
carry short token history for forming addresses into a static table.
That table is checkpoint state, whereas the token history is request
state. A reset between independent requests must clear or partition the
request state even when the parameters remain loaded.

**Trace exercise.** The [CPU probe](code/read_and_write.py) compares a
completed return against a deferred writer plus base. Both should deliver
`[3, 3]`. Then it gives a second reader the weights `(0, 1, 0)`. Predict
what that reader sees if you first zero the **first reader's** weight on
stream zero, then try changing the stored middle stream instead.

```sh
python3 -I part-01-foundations/02-residual-stream-and-writers/code/read_and_write.py
```

Changing the first read from `8` to `7` leaves the second at `4`;
changing the middle stream from `4` to `3` changes the second reader
to `3`. If the second read moved
in both experiments, look for in-place storage aliasing or a write
between the two observations. The exercise controls call order; it does
not establish the actual learned gates of any model.

[Next: measuring these values](../03-measurement-without-distortion/README.md) · [Hook-site guide](../../part-02-control-geometry/07-hook-sites/README.md) · [Contents](../../README.md)
