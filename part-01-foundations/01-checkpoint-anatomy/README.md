# 1. Checkpoint Anatomy: Follow One Token

A model has just returned its first token. How many tokens has the decoder processed? If the prompt occupied three positions, a conventional cached decoder can already choose that first output after processing **three**, before it runs the fourth position. The distinction shows up in every timing trace.

I keep two counters at that breakpoint. A **token** is one entry in
the model's vocabulary. Its **ID** selects the entry; its **position**
counts where it occurs in this request. The same ID can occur twice.
For the prompt `[7, 2, 9]`, the last position already processed is `2`,
counting from zero. Position `3` belongs to the ID we just chose. If
generation continues, processing that ID produces the **next** scores.

The first pass over the prompt is **prefill**. In the cached decoder
I'll use below, each attention layer saves two arrays per position:
a **key** for matching a later query and a **value** for that query to
retrieve. Together they form the **KV cache**. A one-token **decode**
step can consult those arrays without processing the prompt again.

## Concepts and tools

A checkpoint supplies **parameters**, the numbers learned during training.
An **activation** is a value computed as the model reads an input; a change
to an activation need not change any parameter. During training, a loss
compares predictions to targets, and an optimizer can use the resulting
gradients to update parameters. During ordinary inference, the parameters
stay fixed. Activations change as the engine scores each new prefix, and
some survive as **request state** for the next call.

The **architecture** describes how to turn those parameters and inputs into
outputs. The **serving runtime** loads the artifact, schedules work, manages
request state, chooses kernels and reports outputs. Two runtimes can
implement the same architecture with different buffer layouts and call
boundaries. A decoder-only Transformer uses a stack of repeated blocks
to transform token rows, letting each position consult its allowed prefix.
The original encoder–decoder Transformer first produced a source
representation in the encoder, which the decoder consulted through
cross-attention. Check which path is present before looking for a cache
or assuming every row can attend to every other row.

### Read a tensor descriptor

A **scalar** is one numeric value. A **tensor** is indexed along zero or
more axes: a vector has one axis, and a matrix has two. A common decoder
layout is `[B,T,H]`: `B` batch entries, `T` token positions per entry, and
`H` hidden channels per position. The channel numbers index learned
coordinates, not words or named features. A packed serving call can replace
the first two axes with one scheduled-row axis. You then need the
runtime's row map to recover request and position.

Shape gives the extents of those axes. A **dtype** gives the representation
of a scalar; FP32 uses four bytes and BF16 uses two, with different
precision. A **stride** is the increment in storage when one index advances
by one. [PyTorch expresses strides in elements](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.stride.html), while a file descriptor
may use byte offsets. A **view** can change indexing without copying
storage. Record the units, the storage offset and the shape before matching
a flat memory dump to a tensor row.

**Experiment: Same shape, different row.** A memory dump contains five
consecutive FP32 values: `[-99, 10, 20, 30, 40]`. The first is padding.
Two `[2,2]` views both start at storage index 1, the value `10`. Their
strides are `(2,1)` and `(1,2)` in elements, ordered as row, column.

Before running the [layout probe](code/tensor_layout.py), predict the
two numbers in the second row of each view. Add the row stride to the
starting index to find the first number. Add the column stride to that
index to find the second.

```sh
python3 -I part-01-foundations/01-checkpoint-anatomy/code/tensor_layout.py
```

The first view reads indices 3 and 4, giving `[30, 40]`. The transposed
view reads indices 2 and 4, giving `[20, 40]`. Both begin four bytes
into the buffer. If a dump shows
padding first or gives both rows as `[30, 40]`, check whether the reader
discarded the offset or assumed contiguous row-major storage. This CPU
experiment supplies the layout; it cannot establish the layout of a live
attention kernel.

### Choose an observer

| Question | First observer | What it cannot establish |
|---|---|---|
| What arrays were shipped? | Configuration, shard index and format header | Which branch uses each array on a particular request |
| Which operation consumed a value? | Model entry point, decoder loop and a module hook at the consumer | Whether an optimized kernel materializes the same intermediate |
| Which request owns this row? | Scheduler and cache/block-table trace | Which fields a fused kernel actually loaded |
| What ran on the device? | Device profiler joined to the host trace | A request's token identities without the row map |
| What did the caller see? | Request and response log, including finish reason | The architecture, physical layout or intervention site of a closed service |

Start with the cheapest observer that can answer the question. Use
[Chapter 3](../03-measurement-without-distortion/README.md) to join evidence
across these boundaries and [Chapter 32](../../part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md)
when names and byte ranges stop agreeing.

## Find the decoder in the checkpoint

An executable image has sections, symbol names and an entry point. A typical
checkpoint has a configuration, a tokenizer and an inventory of parameter
arrays. The entry point lives outside those arrays, in the engine. Loading
an array called `model.layers.0.self_attn.q_proj.weight` won't tell you
which function calls it or how often. It does tell you what to look for when
you open the implementation.

I start with the sizes I expect to find. A **projection** here is a
learned map from an input row to an output row. Attention splits its
work among **heads**, each comparing a query (Q) with keys (K) to
mix values (V). Multiply head count by channels per head to get the
output width of each map. Several query heads can share the same keys
and values.

Read a concrete package without loading its weights. The official
[gpt-oss-20b configuration][gpt-config] declares
`GptOssForCausalLM`, 24 decoder layers, hidden width 2,880,
64 query heads, eight key/value heads and `head_dim=64`.
The [shard index][gpt-index] puts the first layer's `q_proj.weight` and
`k_proj.weight` in the shard whose name ends `00000-of-00002.safetensors`.
For a conventional separate projection, predict `[4096, 2880]` for Q and
`[512, 2880]` for K: `Linear` stores output rows first. These are logical
shapes derived from the configuration; the index gives names and shard
assignments, not shapes. The [OpenAI reference code][gpt-code] instead uses
one QKV map, with output width `4096 + 512 + 512 = 5120`, then slices it.
Finding one matrix in memory where the checkpoint named three is consistent
with that implementation, though it does not prove any particular server
used it.

### Read the first shard header

I requested bytes `0–131071` of the [pinned first shard][gpt-shard].
The server returned `206` and `Content-Range: bytes 0-131071/4792272488`.
The first eight bytes encode `22240` as an unsigned little-endian
integer. That many bytes of JSON follow. I can discard everything from
file offset `8 + 22240 = 22248` onwards for this inspection.

**Header plate.** Selected fields from that JSON, with the common
prefix `model.layers.0.self_attn.` removed. Each row has `dtype=BF16`.
The last column is my annotation.

| Entry | `shape` | Begin | End (exclusive) | What I check |
|---|---|---:|---:|---|
| `k_proj.weight` | `[512,2880]` | `749888` | `3699008` | Eight groups of 64 outputs |
| `o_proj.weight` | `[2880,4096]` | `3704768` | `27297728` | Maps combined heads back to model width |
| `q_proj.weight` | `[4096,2880]` | `27305920` | `50898880` | 64 groups of 64 outputs |
| `v_proj.weight` | `[512,2880]` | `50900032` | `53849152` | Same extents as K, separate bytes |

The two numbers in `data_offsets` give a half-open interval.
In the companion's `SOURCES.tsv`, look up *Read the first shard header*
to find the exact object. The configuration, index and reference code
are under *Find the decoder in the checkpoint*.
Subtract: `3699008 − 749888 = 2949120` bytes. Multiply:
`512 × 2880 × 2 = 2949120` bytes. The shape prediction checks out.
Where would a hex editor find the first weight? The offsets count
from the **payload**, so seek to `22248 + 749888 = 772136` in the file.
The ranges above omit other entries, including biases. The header
establishes neither the numerical weights nor their addresses after loading.

The index also lists both `model.embed_tokens.weight` and `lm_head.weight`.
Here `tie_word_embeddings` is false. In other packages a loader may reuse
embedding storage for the output head. Sharing a shape doesn't imply sharing
bytes. In a [SafeTensors shard](https://github.com/huggingface/safetensors#format), the descriptor gives stored `dtype`, `shape`
and a half-open byte range relative to the end of the header. A quantized
matrix may be represented by multiple packed arrays and scales: the physical
shapes then differ from the dimensions of the logical matrix. Check
[Chapter 32](../../part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md)
before adding tensor sizes or interpreting file length as a parameter count.

A base checkpoint and its instruction-tuned successor can have the same
configuration and names while producing different answers. Record the
repository revision and identify the file actually loaded, along with the
engine version, dtype and quantization. Pin the tokenizer, template and
generation configuration separately if they came from another package. Think
of this as a dump manifest: enough identifiers to reopen the same program,
data and runtime conditions.

### Follow the call, not the list

Start in the generation entry point and follow the selected model wrapper
to its decoder loop. In OpenAI's simple gpt-oss Torch reference the
transformer embeds the input, calls its block list, normalizes, and applies
the unembedding. Its generator recomputes the prefix rather than saving
the keys and values for the next call. Another engine
may return an object with `logits` and a cache, pass a tuple of tensors
between blocks, or thread a bare tensor with an in-place cache update.
Never unconditionally index `output[0]`: that selects the first element
of a tuple, but the first token or batch row of a bare tensor.

Find the call sites for the other plausible block lists. A vision tower
can consume image patches and send its projected features into the text
decoder. A unified multimodal stack can share the text blocks after the
input-specific transforms instead. A multi-token-prediction (MTP) head
can be trained alongside the main model; a serving drafter can run on a
different schedule or not at all. A tensor name can prove that parameters
were serialized under a prefix, but can't show that a branch ran for
your text-only request. [Chapter 27](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md)
follows the drafter's output into verification.

## Establish the first position

The prompt in an API request is usually a list of messages, not an array
of embedding indices. A chat template turns those messages into the model's
conversation representation, including role delimiters and, where needed,
the prefix that opens the assistant's turn. The tokenizer maps pieces to
integer IDs. Check the IDs directly: a decoded string may obscure special
tokens, invisible separators, or distinct tokenizations of the same text.
Adding a beginning-of-sequence token twice or leaving off the assistant
prefix changes the sequence the model sees. Neither is a layer bug.

If the embedding is $E$ with shape $[V,H]$ ($V$ vocabulary entries, $H$
hidden channels), token ID $i$ starts as row $E[i,:]$. A position is a
separate input to the attention machinery in many current decoders. For
[rotary position encoding](https://arxiv.org/abs/2104.09864), the Q and K produced from a row are rotated
according to its position; the integer token ID remains an index into
$E$. The same ID with a different position can reuse the same embedding
and nevertheless produce a different rotated key. When continuing a prompt,
start position accounting from the accepted prefix, not the number of new
rows in the current batch.

### Why two tokenizers can split the same text differently

A common tokenizer uses **byte pair encoding** (BPE). Training counts
adjacent symbols within pre-tokenized pieces and repeatedly adds a
frequent pair as a new symbol. Encoding a request uses the saved merge
priorities; it does not learn new merges from the request. If the input
piece is `abc` and the merge table prefers `(a,b)` to `(b,c)`, the
result starts with `ab`; reverse the priorities and the first piece is
`a`, followed by `bc`, assuming no further merge applies. Both segmentations
spell the same text. They can select completely different embedding rows.
A vocabulary inventory alone does not give the merge priorities or
pre-tokenizer rules. [The RustBPE write-up](https://www.msuiche.com/posts/rustbpe-high-performance-bpe-tokenizer-training-in-rust/)
follows the training side from splitting and pair counting to exported
merge data. A serving trace should record the actual rendered token IDs,
not just the tokenizer family name.

**Field lab · Checkpoint.** A shipping label gives us a model small enough
to keep open in a debugger. In the [first stage](../../LAB.md#checkpoint),
find the table with 22 rows. The last matrix also has a dimension of 22.
Which array can change the value read for a particular word without
changing the weight that scores it? Keep your inventory for Chapter 2.

## Three inventories

Take a decoder-only transformer with causal self-attention, batch one, no padding, no sliding window and no speculative decoding. Use three token IDs, `[7, 2, 9]`, and a hidden width of four. These are illustrative values. The tokenizer and chat template have already done their work.

![Token IDs enter the decoder; the chosen ID loops to the embedding and per-layer cache pages loop to attention.](figures/token-and-cache-loops.svg)

*Figure 1.1. Follow the loop once. The selected ID returns through the embedding table; the cache returns to attention.*

| Where to look | Before the first choice | While processing the chosen ID |
|---|---|---|
| Checkpoint | Embedding table `[vocabulary, 4]` | Same table, one new lookup |
| Working activations | Three rows of width four at the block boundary | One new row of width four |
| Request state | Three positions of keys and values per attention layer | Four positions, including the new one |

A checkpoint inventory lists parameters, including the matrices that produce queries, keys and values. The cache holds the **results** of applying two of those maps to this request. The cache need not be a contiguous array. With [PagedAttention](https://arxiv.org/abs/2309.06180), a server can share pages across requests until their prefixes diverge. Count logical positions before interpreting an allocation trace.

## Work the last instruction by hand

The **output head** maps the decoder's last row to vocabulary scores.
For each candidate, walk its weight row and the decoder row in parallel.
Multiply the entries at each index and accumulate the products. That
loop computes a **dot product**. A bias, if present, adds a constant
to the result.

Take just three candidates. The decoder has rescaled its last row to
`[1, 0, −1, 0]`. Suppose the head has no bias and its three weight rows
are `[1, 0, 0, 0]`, `[0, 0, 1, 0]` and `[1, 0, −1, 0]`. The first two
scores are `1` and `−1`. For the third, the products are `1, 0, 1, 0`,
which sum to `2`. **Greedy** selection takes the highest score. The
third candidate's ID selects the embedding for the next call.

**Change one thing.** Replace the last row with `[1, 0, 1, 0]` while leaving the head alone. The scores become `1, 1, 0`. Now your prediction needs a tie rule. The weight file didn't change. Neither did the keys and values already saved before this readout. If the selected ID changes, the next pass starts to build a different continuation.

The scores are **logits**, one real number per candidate before softmax.
Softmax exponentiates each scaled score and divides by the sum. For
logits `[0, ln(3)]`, the unnormalized weights are `[1, 3]` and the
probabilities are `[1/4, 3/4]`. At temperature two the relative weights
become `[1, sqrt(3)]`: the second ID remains the most likely, but less
so. A sampler can draw the first ID in either case. Top-p can narrow
the candidate set before the draw; greedy argmax needs no probability
conversion. An EOS token, stop string or exhausted budget can
end generation before another decoder call. A streamer can also buffer
output until tokens form a valid text fragment. The time a character appears
isn't a reliable timestamp for when its token entered the scheduler.

### Run the two routes to position three

[The CPU trace](code/trace_token.py) runs one deliberately small causal
attention head. An embedding contributes one scalar to Q, one to K and one
to V. The attention-weighted value writes to channel zero; the skip path
carries the original row. The head reads that result after an RMS
normalization with a fixed unit gain. Here are the four embedding rows
the script uses. The first three IDs are the prompt, in order.
For this one-dimensional head the attention score for a position is
just `Q × K` there, using the **current** query and that position's key.
Softmax supplies the fractions of each V to add together.

| Token ID | Q | K | V | Unused channel |
|---|---:|---:|---:|---:|
| 7 | 0 | 0 | 1 | 0 |
| 2 | 0 | 1 | 2 | 0 |
| 9 | 0 | 2 | 3 | 0 |
| 6 | 1 | 1 | 0 | 0 |

For a normalized row `(a, b, c, d)`, the output head assigns scores
`(a, c, −a, b)` to IDs `(2, 6, 7, 9)` respectively. The lowest ID wins
a tie. Normalization here divides all four entries by the same positive
number, so you can predict the winner before doing that division.

```sh
python3 -I part-01-foundations/01-checkpoint-anatomy/code/trace_token.py
```

On prefill, the last query is zero, so all three allowed positions have
equal attention score. The cached V rows are `1, 2, 3`; their mean `2`
is written to channel zero. The resulting row `[2, 2, 3, 0]` gives
the highest logit to ID `6`. Position `3` isn't in the cache yet.

| Call | New IDs | Q positions | K/V used by last query | Next ID |
|---|---|---|---|---:|
| Prefill | `7, 2, 9` | `0, 1, 2` | `0, 1, 2` | 6 |
| Cached continuation | `6` | `3` | `0, 1, 2, 3` | 2 |
| Replay without the saved prefix | `7, 2, 9, 6` | `0, 1, 2, 3` | `0, 1, 2, 3` | 2 |

At the second call the new query is `1`. The four keys are `0, 1, 2, 1`
and the new value is `0`. Their softmax-weighted sum is
$(1+2e+3e^2)/(1+2e+e^2)$, with $e$ the base of the natural logarithm.
Add it to the new embedding's first channel, `1`, and that channel now
wins. Compare full logits, not just the winning token: identical winners
can conceal a mask or position bug. The script also runs ID `6` alone
without the prefix. Its scores differ even though the winning ID still
agrees under the tie rule: the lowest tied ID wins.

In a real multi-layer stack, the cache update belongs to each attention
layer. The [Transformers cache interface](https://huggingface.co/docs/transformers/main/en/cache_explanation) gives a reference shape for K and V:
`[batch, kv_heads, sequence, head_dim]`; kernels can store it in tiles
or pages in a different order. Batch shape may be flattened into scheduled
token rows. A layer that uses recurrent state instead of attention needs
a different invariant. Chapter 2 separates those state lifetimes.

## What would a debugger establish?

Inspect the template, token IDs and positions. Check the embedding and output shapes, whether weights are tied, and which decoder list runs. Trace a single prompt through one block, then through one decode step. A vision tower or a draft model can own a second list with plausible names. Record the caller and the consumed value before naming a tensor.

An API can return the same three scores without exposing the checkpoint, cache or scheduler. You can measure the scores if the service exposes them. You cannot infer the physical cache layout from those three numbers.

With open weights you can compare a parameter inventory with a compatible
runtime even if its training data is unavailable. With open code and no
weights you can test the implementation on constructed arrays, but cannot
reproduce the released model. A hosted service can expose behavior without
either. Its tokenizer, batch schedule, precision, retrieval and moderation
layers may all be hidden; distinguish an observed boundary from a proposed
internal mechanism.

### Challenges

**Paper.** In the header plate, find the file interval occupied by
output row **1** of `v_proj.weight`, counting from zero. Give both
endpoints in bytes with the end excluded. Which number would you
subtract from both to use a payload-relative reader?

**CPU.** Feed `[7, 2]` to the toy head. Ignore the sampled choice and
force `9` next. Predict the winning ID with the prefix intact and
with it lost. Which case needs the tie rule? From the book root, use
the existing functions on this new input:

```python
from runpy import run_path

m = run_path("part-01-foundations/01-checkpoint-anatomy/code/trace_token.py")
forward, greedy = m["forward"], m["greedy"]
cache = []
forward([7, 2], cache)
for state in (cache, []):
    scores = forward([9], state)
    print(state, scores, greedy(scores))
```

### Answers

**Paper.** Row zero starts at `22248 + 50900032 = 50922280`.
Each row spans `2880 × 2 = 5760` bytes. Row one occupies
`[50928040, 50933800)`. Subtract `22248` for payload-relative offsets.

**CPU.** Query zero averages the available values. With all three
positions the mean is `2`; with only the last it's `3`. Before the
common rescaling, the scores in ID order `(2, 6, 7, 9)` are
`(2, 3, −2, 2)` and `(3, 3, −3, 2)`. The intact run chooses `6`.
The lost prefix produces a tie that goes to `2`.

**At the breakpoint.** A sampled token can still be absent from the cache. In [the residual stream](../02-residual-stream-and-writers/README.md), a function can return while its write is still pending. In both cases follow the next read.

[Contents](../../README.md)

[gpt-config]: https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/config.json
[gpt-index]: https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/model.safetensors.index.json
[gpt-shard]: https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/model-00000-of-00002.safetensors
[gpt-code]: https://github.com/openai/gpt-oss/blob/277020131d524f06bed5f66b694a92ed7f6e5224/gpt_oss/torch/model.py
