# 33. The GLP File Format

The file inspector says `GGUF 3`. The server says `unsupported GLP version 4`. Both have read the file correctly. Now substitute one that the server will accept: a single F32 tensor named `direction.3`. Will it run at layer 2, at layer 3, or at the start of layer 4? Predict the answer for a conventional residual output and then for a deferred hyper-connection fold. If all you have is the tensor name, there is not enough evidence to answer the second question.

[Chapter 32](../32-gguf-model-artifacts/README.md) followed a descriptor to a byte span. Here the span carries an operation's data, not the model's parameters. Follow it through three boundaries: from the file into a typed apply plan, from that plan onto the tensor the next operation consumes, then from that tensor into request state another token may inherit. The [Weightless specification](https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md) is the format authority; the examples below use invented coordinates, not model-derived directions.

## Why I designed GLP

If I give you a core dump, I can point at a register and tell you what
I found there. If I give you a patch, you need to know where it goes
and what the program will do with it. A steering vector has something
of both about it. It comes from an observation. The moment you try to
use it, somebody has to choose an instruction.

I designed the **GGUF Layer Projection (GLP)** format for Weightless
because I wanted to send you the patch without sending you a second
copy of the model. I also wanted you to be able to disagree with my
implementation. A file that only my own loader could interpret would
make a poor test of either of us.

Take the pair of numbers `(1, 0)`. Save them, checksum them, load them
into two engines and give both engines the activation `(2, 3)`. One
engine adds the vector. The other removes the component along it.
At strength one you read `(3, 3)` on one machine and `(0, 3)` on the
other. Both engines loaded every bit I sent you. I left out the verb.

Now specify projection. Give each engine a skip value `(2, 1)` and
a pending write `(0, 2)`. The first engine projects the write and then
adds the skip. The second adds them and projects the result. You'll read
`(2, 3)` and `(0, 3)`. This time I left out the address. A tensor name
in one implementation makes a lousy address in another.

Those two mistakes explain a good deal of the format. In
[Chapter 9](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md#what-does-a-hook-give-me)
I proposed **activation-space programming (ASP)** as a field and
compared the tools I can use to run an intervention. GLP is my answer
to a narrower question. What part of the intervention can you implement
without running my code?

I reused the [llama.cpp control-vector convention](https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md#why-this-needs-a-spec-at-all)
for the directory and direction names. The GLP fields give you the
verb, its operands and the logical address. The adapter resolves that
address. The scheduler decides which calls belong to your request.
You can check the next read against the file before looking at a
single generated answer. As we'll see with [two auditors](#two-auditors-one-file),
even a file my own tools accept can fail that first handoff.

### A port that passes its first test

**Paper investigation.** The two engines above agree when you change
the skip to `(0, 1)`. Could a test suite containing ten thousand such
rows establish that they use the same site? Find the smallest change
to the input that would distinguish them. Keep the write fixed.

Your control left the skip perpendicular to the direction. Neither
order changes its contribution. Put a one in the skip's first coordinate
and the engines disagree by one there. A useful conformance test excites
the path that a plausible incorrect implementation would miss.

**Try it across processes.** In the [field lab](../../LAB.md#artifact),
export the checkpoint and GLP file, then run the separate consumer.
It loads the files with its own reader. Predict where a changed payload,
a different base revision and a wrong hook site should stop it.
For the accepted pair, compare the input to the vocabulary head
before you compare the winning token. The
[wrong write](../../LAB.md#hook) and the right sum can both give you `=`.
This checks one v1 handoff, not the v4 feature set.

## What the file can describe

[GGUF](https://github.com/ggml-org/ggml/blob/57e2c2ca2a7cae756b1c4dfafa0cdfef9051d234/docs/gguf.md#file-structure) is a typed directory with an aligned data section. The metadata type selects how to read the next value; a tensor descriptor gives a name, extents, storage type and an offset relative to the data section. In a model file those names normally bind weights to operations. A control-vector file reuses the same directory but contains operands for an activation edit. There is no executable graph in either kind of directory. In particular, the bytes behind `direction.3` are neither a replacement weight nor an instruction to subtract anything.

Call the result of validation and binding an **apply plan**. It identifies the version and mode, checkpoint and tensor site, layer and row coordinates, verified payloads, resolved strengths and other parameters. The reader constructs this object in memory. An adapter still has to turn the logical site into a graph edge and place the operands where the backend can read them. A GGUF inspector, a GLP loader and an adapter can therefore give three different answers about the same file.

In [Chapter 5’s grounded-tutor exercise](../../part-02-control-geometry/05-contrast-design/README.md#grounded-tutor-cross-the-label-with-the-shortcut),
a warm reply and a plain reply report the same occupancy counts. Open
a GLP file derived from pairs like these. You can check which checkpoint,
layers and sites the producer named. You cannot recover the example
pairs or tell whether the direction distinguished tone from topic.
There is no “warm” mode in the file. Test the effect on new questions
and check the counts independently of the tone.

### Who writes a GLP file?

[Captain Vector](https://github.com/msuiche/weightless/tree/8639160180e6dc3a758c27f8262ddf23822af378/tools/captain-vector) (`captain-vector`) and Hademarus are two tools for generating GLP files. Start with observations from the model, derive directions, then serialize the operands and their intended use. The pinned Captain Vector release writes and validates v1–v3 files. Hademarus 0.1.0 also generates the newer oblique v4 files, including separate read probes and affine biases. [The 1214 study](../../part-03-model-families/10-deepseek-v4-v41/README.md#four-streams-at-one-breakpoint) used Hademarus to produce the published candidate.

Where does the program in [activation-space programming](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md#weight-space-and-activation-space-programming) live? Part of it travels in the file. A layer ID, a hook name and a projection describe where and how to change a value. The engine must find that value, decide when the operation applies and deliver the result to the next consumer. A generator can finish its work after the model server has stopped. You still need a compatible runtime to execute the edit.

## One container, three version fields

GLP v1–v4 use GGUF v3. The 32-bit version after the magic is the *container* version. The metadata key `glp.spec_version` is a GGUF `uint32` selecting the application rules. `general.version` identifies a publisher's particular vector build. It can change without either of the other two changing. GGUF controls the wire tag; the `glp.*` schema controls what that typed value means. Keys in other namespaces are not aliases.

| GLP version | Specification date | New apply meaning |
|---|---|---|
| 1 | 2026-08-22 | Explicit `project` or `add`, one direction per layer, named hook site |
| 2 | 2026-09-11 | Orthonormal rank-$k$ basis and layer/direction strength multipliers |
| 3 | 2026-10-29 | Deferred `hc_fold_pre_engram` site, mean-and-broadcast rule and companion writer; retains v2 scaling |
| 4 | 2026-12-15 | Explicit stream convention, half-space clamp, optional separate read probes and biases; extends content and cache identity |

The [Weightless project README](https://github.com/msuiche/weightless/#featured-projects)
still describes v3 as current in its featured-projects section. Its
spark-ds41f example describes a v3 integration. For the file's meaning use
the [canonical version history](https://weightle.ss/spec/#version-history);
use the named adapter's code to establish what it can execute.

Each direction is a separate one-dimensional F32 tensor of the same width. `direction.N` is row 0 of layer $N$; additional rows are `direction.N.1` through `direction.N.(k-1)`, not an appended `.0` or a rank-two tensor. `glp.rank` is a `uint32`; ordinary rank-1 readers treat an absent rank as one. `glp.layer_ids_zero_based` is a redundant comma-separated set of IDs, useful precisely because it can be cross-checked against the names. The base model belongs in GGUF's `general.base_model.*` family of metadata, with `.0.version` pinning the checkpoint revision. Equal width is not revision compatibility.

### Legacy input is additive, not an approximate projection

A legacy control vector without `glp.mode` means **add**. A project-only consumer must reject it; it must also reject an explicit but unsupported operation rather than fall back. For a new GLP file the operation and specification version are declared. In the opening example both results have the right shape and finite values. No downstream type check will catch a loader that silently chooses the wrong verb.

More generally $h'=h-\alpha(h\cdot d)d$ scales the component along a unit $d$ by $1-\alpha$ while preserving the perpendicular component. Strength one removes that component; a strength greater than one overshoots and reverses its sign. Scaling the stored $d$ by $\alpha$ would scale the update quadratically, so the projective path keeps strength separate. The ordinary additive path can put strength into the increment.

For rank $k$, the file specifies a sum of $k$ updates evaluated against the original input. If $d_{L,j}$ is basis row $j$ of layer $L$, its ordinary coefficient is $h\cdot d_{L,j}$. Its effective strength is the resolved base strength times `glp.dir_scales[j]` times `glp.layer_scales[L]`. The file's `glp.alpha_default` is F32; the optional scale lists are strings (comma-separated floats and comma-separated `L:m` pairs, respectively). Missing multipliers are one. Under rank greater than one, `glp.orthonormal=true` is a claim to verify against the Gram matrix, not permission to accept nonorthogonal rows. Orthonormal rows do not change one another's linear readout when updated; that is why separate row multipliers have a clear meaning. A producer writes the final basis. A conforming reader verifies it rather than changing its gain or dropping a row it cannot use.

### Which parts of the program can travel?

Suppose you want the assistant to use short answers only on the small
screen in a car. Two displays share a server. The car requests a
particular intervention; the desk does not. At the first shared prefix
both displays send the same text. You need three independent records.

| Record | Example of what travels in it | What an independent reader can check |
|---|---|---|
| GLP file | A named site, operation and direction for a pinned base | Reconstruct the update on a supplied input row without access to the server. |
| Request and worker trace | Effective strength, token positions, graph, batch owners and cache generation | Identify the first changed read for the car and check that the desk got its own state. |
| Evaluation | Pairs of answers, units, omissions, lengths and a fixed rubric | Check whether shorter answers still give the correct distance and unit. |

A change from “Turn in 500 metres” to “Turn now” saves characters and
fails the task. No new field called `concise` in a GGUF header could
settle that question. Conversely, a reviewer who only reads the replies
cannot tell which graph ran. This is why I want independent tools for
reading the format, tracing execution and grading the result.

### A list of files is not a stack of projectors

For compatible additive files, scale each input increment by its own strength, then sum the increments at each common logical site. If one file has no increment at that site it contributes zero. Compatibility means the same checkpoint, the same activation coordinates and apply site, and an additive operation the adapter implements. Equal width is the cheapest check, not the full test. On paper, $(2,3)+(1,0)+(0,2)=(3,5)$ in either order. For bitwise comparisons, keep the order of floating-point accumulation fixed; regrouping rounded additions need not give the same bits. A settings panel's ordered list can have a different meaning again: the spec's [settings-surface contract](https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md#settings-surface-contract-consuming-uis) uses the first entry as the default selection, not as the first operation in a chain.

The spec rejects merging **any** `project` file with another control vector, including another `project` file. On paper, removing the first and second coordinate of $(2,3)$ separately leaves $(0,0)$. Projecting along their normalized sum instead leaves $(-0.5,0.5)$; without normalization the sum is not even a unit row. For nonorthogonal rows, sequential application also changes what the later row reads. A specified rank-$k$ basis is part of one checked operation, not what the loader gets by concatenating independent files. Chapter 5's joint warm-and-concise arm is an experimental design, not a license to merge two projective artifacts. The [historical fork's multi-file loop](https://github.com/msuiche/llama-wasm-glp/blob/97e0b4978c8f7572a407fc29ba22456616ff7d36/common/common.cpp#L2145-L2185) rejects differing widths and modes, then sums matching mode arrays. There is no project/project rejection in that loop. Use the fork to understand the legacy mechanism, not to establish conformance to the current merge rule.

### Match the format to the runtime

Use the [runtime feature matrix](../../appendices/b-glp-compatibility/README.md#runtime-feature-matrix)
to check the file version, rank, scale fields, operation and hook as a
combination. For example, the shared vLLM/SGLang reader can parse a
rank-k v2 file whose generic serving core rejects it. A reported v4
kernel fixture shows that a particular operation ran; it need not show
that the engine accepts every v4 field. The
[model hook index](../../appendices/a-architecture-reference/README.md#a6-model-hook-points)
identifies the consuming tensor once those gates pass.

## Walk one record from bytes to the next reader

The [record exercise](code/glp_record_toy.py) runs with `python3 code/glp_record_toy.py` from the chapter directory. It assembles one little-endian GGUF v3 with actual GLP v1 metadata and one rank-one direction in memory. The checkpoint name and revision are fictional, the coordinates are invented and no file is saved or loaded into a model. The script reads just this GGUF subset. Compare the walk with the pinned [Rust reader's `read_glp()`](https://github.com/msuiche/weightless/blob/e6631e3c1fe5cccbb294fb0d43947ad54534f145/weightless-glp-rs/src/lib.rs#L716-L963): it computes the absolute span from the descriptor and alignment, checks the raw bytes against the declared digest when present, and associates the decoded row with its numeric keys. It does not instantiate a model.

| Stop | What to predict before running |
|---|---|
| Header and metadata | Bytes `[0,24)` say `GGUF`, container version 3, one tensor, 12 metadata pairs. `glp.spec_version` is `uint32` tag 4 with value 1; `glp.mode` and `glp.hook_point` are string tag 8; `glp.alpha_default` is `float32` tag 6 with bytes `00 00 00 3f` for 0.5. |
| Descriptor | The directory ends at byte 683. `direction.3` has one extent, 2, and **tensor** type 0 (`F32`). Its relative offset is 0. Alignment 32 rounds 683 up to 704, so the data span is `[704,712)`, not `[0,8)`. |
| Payload identity | `00 00 80 3f 00 00 00 00` decodes to $(1,0)$. The SHA-256 of those eight bytes begins `434b26042aff`. Neither the name nor the following 24 padding bytes enter this digest. |
| Apply plan | Check that the fictional checkpoint pin matches the supplied model description, width is 2 and zero-based layer 3 exists in a depth-five stack. Resolve `project`, `residual_stream_post_layer`, coordinate `(3,0)`, direction $(1,0)$ and strength 0.5. There is no graph lookup in the file. |
| Consuming tensor | For the invented post-layer row $(2,3)$, the dot is 2 and the update to subtract is $(1,0)$. The toy layer 4 receives $(1,3)$ and reads $x+2y=7$, not the stock value 8. Visiting layer 2 instead must leave the input alone. |

Repeat with the same fixture repackaged under a different creation date. The file digest changes, but the payload digest and resolved plan do not. Now keep the bytes and descriptor of `direction.3` and change only the redundant `glp.layer_ids_zero_based` record to `2`. It still opens as GGUF, has the same F32 width and values, and carries the correct payload digest. GLP validation must reject it **before** publishing any plan. Otherwise a reader that uses the list to choose a hook and the name to choose a row can send valid floats to the wrong block. This exercise distinguishes byte identity, semantic validation and a downstream observation without inferring any model behavior from the synthetic score.

## Which operation consumes `direction.3`?

For `residual_stream_post_layer`, follow [`common_control_vector_load_one()`](https://github.com/msuiche/llama-wasm-glp/blob/97e0b4978c8f7572a407fc29ba22456616ff7d36/common/common.cpp) into [`llama_adapter_cvec::apply()` and `apply_to()`](https://github.com/msuiche/llama-wasm-glp/blob/97e0b4978c8f7572a407fc29ba22456616ff7d36/src/llama-adapter.cpp). For layers at least one, the loader puts `direction.N` at `(N-1) * n_embd` in a compact array. The adapter reads `(il-1) * n_embd` when filling the runtime tensor for graph layer `il`. Setting the two offsets equal gives `N = il`. The old producer and one companion reader once made opposite off-by-one mistakes that cancelled in their own runs but failed interchange. Weightless's spec records a differential test that varied the layer range around a single `direction.3`: only graph layer 3 responded. Checking array arithmetic in one function would have predicted the wrong answer. Layer zero is expressible **only** at the post-layer residual site, and a consumer without a layer-zero apply path must reject the file rather than drop that row.

Chapter 7's [hook comparison](../../part-02-control-geometry/07-hook-sites/README.md) gives the tensor names their necessary context. `ffn_out_pre_residual` and `attn_out_pre_residual` edit the corresponding pending writes. Neither names the completed accumulated residual, even when the vectors and writes have the same width. `glp.derived_at` describes the capture site if different from the apply site; omission means the same site, a mismatch is a provenance warning, and `glp.hook_point` remains the apply contract. A reader without the declared hook refuses it.

For v3's `hc_fold_pre_engram`, `direction.3` belongs to **layer 3's write**, but the physical breakpoint is the fold at the start of layer 4. The last layer's write goes through a fold after the decoder loop; at this site `direction.0` is invalid. Let the fold materialize an array `[T,S,H]` for $T$ token rows, $S$ streams and hidden size $H$. Read each token's mean over $S$, compute one $H$-wide update, and subtract it from every copy. That shifts the mean by exactly the update while leaving differences between copies unchanged, in exact arithmetic. The site also requires the companion attention output writer (`o_proj` / `wo_b`) with the same stack and strength. Implementing only the fold changes the contract; the consumer must support both or reject.

In the [pinned V4.1 Weightless adapter](https://github.com/msuiche/weightless/blob/e6631e3c1fe5cccbb294fb0d43947ad54534f145/plugins/vllm/weightless_steer/archs/dsv41.py), `_tag_layers()` sets the start-fold direction at loop position `i` from stack row `i-1`. The armed layer loop calls `_steer_fold()` with the pending write, residual copies and mix coefficients. The helper returns the projected stream with the deferred state cleared; the next `layer(...)` then consumes a completed stream instead of interpreting the write a second time. After the loop, the final fold uses `end_layer - 1`. `_arm_companion_writer()` binds to `layer.attn._o_proj`, but independently enumerates `model.layers` from one. Log the physical module and selected row there too; the fold-side mapping is not a proof of the writer mapping. The unarmed path can leave the fold fused. This is source evidence for a specific adapter and branch, not evidence that every build materializes the same intermediate or applies to draft state. See the [DeepSeek trace and its revision caveats](../../part-03-model-families/10-deepseek-v4-v41/README.md).

If the op is in a compiled graph, inspect the value read by the real call, not just an eager hook with the same name. In the llama.cpp fork's ordinary projection branch, `mul_mat(direction, cur)` reduces `[H,T]` to one coefficient per token, broadcasts the direction back into an outer-product update and subtracts it. The [pinned Llama graph builder](https://github.com/msuiche/llama-wasm-glp/blob/97e0b4978c8f7572a407fc29ba22456616ff7d36/src/models/llama.cpp#L204-L227) calls `build_cvec(cur, il)` **after** adding the FFN write to the carried residual. It traces the result as `l_out` and assigns that tensor to `inpL`, the next block's input. At the last block the edited value instead feeds the output norm and, for the causal graph, the vocabulary projection. This describes the graph edge the toy fixture models, not a claim that the historical fork validates every field in the fixture. At a fuse boundary only the next consumer may tell you whether the result was written back, recomputed or discarded. At recurrent sites record the visit as well as the physical layer; the v1 name is not a portable encoding of a loop's execution schedule (see [Chapter 15](../../part-03-model-families/15-looped-transformers/README.md)).

## v4: decide the half-space, then decide the streams

Read four choices separately. **Which signs** trigger an update?
**Which direction** do I write along relative to the probe?
**Where is zero** for that probe? **Which streams** contribute to one
read? Changing one answer needn't change any of the other three.

In project mode `glp.clamp=none` (the default) means **two-sided**:
use the signed coefficient, positive or negative. `relu` means
**one-sided**: replace a negative coefficient with zero. Neither setting
tells you whether the projection is orthogonal or oblique.

Start with a unit direction $d$ used for both reading and writing,
and no bias. The unclamped coefficient is $h\cdot d$. Negate $d$ and
both the coefficient and the write direction change sign, leaving the
update unchanged. With ReLU the coefficient is $\max(0,h\cdot d)$.
For $h=(-2,3)$ and $d=(1,0)$ it leaves $h$ alone; with $-d$ it gives
$(0,3)$ at strength one.

The spec requires an oriented contrast row for ReLU, with the target class having the larger mean read; `glp.orientation_margin`, when present, records strictly positive per-layer or per-row margins (`L:m` or `L.j:m`). A reader verifies those numbers and warns when a ReLU file lacks the attestation. It cannot infer class orientation from tensor bytes alone. Nonzero `glp.clamp_tau` / `glp.layer_taus` thresholds are experimental, not core v4. A core-only runtime rejects them rather than counting a threshold as ordinary metadata. Negative thresholds must fail closed.

What gets handed to the clamp depends on `glp.stream_convention`. For a token with $S$ streams of width $H$:

| Convention | Direction width | Coefficient read and update destination |
|---|---:|---|
| `single` | $H$ | Read stream 0 and edit stream 0 only. For $S=1$ this is the sole stream. |
| `mean` | $H$ | Reduce over streams first, compute the coefficient once per basis row, apply the same update to every stream. |
| `per_stream` | $H$ | Compute and clamp one coefficient per basis row **in each stream**; each update stays in that stream. |
| `concat` | $SH$ | Flatten stream-major (`s*H + h` for stream `s` and channel `h`), compute and clamp one coefficient per row over the flattened token, then reshape the update back. |

With two scalar streams `(+3, -3)` and a positive scalar direction, a mean read is zero. In `per_stream` the first read activates and the second does not. In `concat`, a direction with equal components produces cancellation before clamping. Shape tests miss another error: stream-major and hidden-major flatten both have size $SH$. A one-hot array with distinct values in channel 0 and stream 1 detects that permutation. The spec requires the v4 field for widths other than $H$, and defines a legacy v1–v3 $H$-wide multi-copy default of `mean` when the convention is absent. A historical engine can have its own wider residual contract; e.g. the [Splash v1–v3 documentation](https://github.com/msuiche/splash/blob/832cacbb613bab47ff701c52ee98631b03f109dd/docs/server.md) calls its earlier wide post-layer site a concatenated residual. Record that as an engine-specific contract, not a portable rule to guess from width. Likewise v4 stream choices do not license changing the v3 fold site's specified mean and companion writer. A reader that cannot resolve the complete combination should refuse it.

**What if the field is missing?** Take a v4 file of width $H$ for a
model with several streams. `single`, `mean` and `per_stream` all fit.
The [reader rules](https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md#reader-conformance)
give the legacy default to v1–v3 only. They specify no corresponding
default for this v4 case. I would reject the file at load time and
ask the producer to state the convention. Choosing `mean` silently
would turn the two independent reads above into one and change which
tokens receive an edit.

## v4: the reader and writer can point in different directions

Use a column $h$ of width $D$ for the selected token representation:
$D=H$ for a single stream or a mean, $D=SH$ for concatenation. For
`per_stream` repeat the calculation separately at $D=H$. Stack the
$k$ orthonormal write directions $v_j$ as rows of $V$ and the $k$ read
probes $w_j$ as rows of $W$. Both matrices are $k\times D$. These are
the operands of the edit, not the weights of the network's
[writer or downstream reader](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md#which-side-of-the-matrix).
For one token the operation is

$$h'=h-\sum_{j=0}^{k-1}\alpha_{L,j}\,\phi(w_j\cdot h-b_j)\,v_j,$$

where $b_j$ is the reference bias and $\phi$ is identity or ReLU.
First compute the dot, then subtract the bias, then clamp, then scale
the coefficient and write along $v_j$. A zero bias puts the boundary
through the origin. A nonzero bias shifts it to the affine plane
$w_j\cdot h=b_j$. A write along the plane's normal is orthogonal;
a write at a slant is oblique. The distinction between what we read
and where we write is the connection to
[Belrose et al.'s LEACE](https://arxiv.org/abs/2306.03819).

**Put a breakpoint immediately after subtraction.** With no clamp and
all effective strengths one, the update in column notation is
$h'=h-V^\top(Wh-b)$. Read it again. If $WV^\top=I_k$ exactly, then

$$Wh'=Wh-WV^\top(Wh-b)=b.$$

Each write changes its own probe by the requested amount and leaves the
others alone. This works even when $I_D-V^\top W$ is **not** a symmetric
matrix. With ReLU, an active row at strength one reaches its bias;
an inactive row keeps its original read. A strength of 0.65 removes
only 65% of an active row's excess. These are exact-arithmetic checks
on the result of the subtraction, before any rescaling or cast.

For a benign numerical example, $v=(1,0)$, $w=(1,0.5)$, $b=1.5$ and $h=(2,4)$. The read is $4-1.5=2.5$. Subtracting $2.5v$ gives $(-0.5,4)$, whose read before the bias is exactly 1.5. An implementation that uses the write direction for the dot would subtract just 0.5 and return $(1.5,4)$. Both write the first coordinate and leave the second untouched, so check **what the next reader sees**. Conversely $h=(0,2)$ reads below the bias and must remain unchanged under ReLU. Clamping before subtracting the bias can change it. For a ReLU oblique row the sign is the sign of the **read** contrast. Flipping orientation requires $(v,w,b)\mapsto(-v,-w,-b)$ together; this preserves $w\cdot v=1$ while selecting the other half-space. Flipping only the write row breaks the pairing.

![Two inputs to the affine projection: a stream-selected token feeds a probe and a bias before the clamp; the scaled result multiplies a separate direction and is written back before the next consumer](figures/33-glp-read-write.svg)

*Figure 33.1. The v4 apply boundary. The dot, bias, clamp, scaling, accumulation and subtraction are evaluated in FP32 for the v4 operation before casting back. The drawing is per token and per basis row; sum the row updates before write-back. Source: Weightless v4 specification.*

The file names probes `probe.N` and `probe.N.j`, F32 and 1-D like the direction rows. Probes are optional as a group: their `(layer,row)` set and width must exactly match the directions if any are present. The reader checks finite, nonzero probes and fails when $\max|WV^\top-I_k|>10^{-3}$. Probes are **not** normalized; the read gain is allowed to exceed one, and the spec asks readers to warn for $\|w_j\|>4$. `glp.layer_biases` is a string of `L:b` or `L.j:b`; values must be finite and address existing rows, and a listed rank-$k$ layer must specify all $k$ biases. Unlisted layers default to zero. Bias without probes is valid (affine orthogonal, $W=V$); without either, $W=V$ and $b=0$. Do not “repair” a mixed set by guessing missing probes, whitening at load or zeroing a supplied bias.

### What if the adapter restores the norm?

In the example above, $\|h\|^2=20$ but $\|h'\|^2=16.25$. Suppose the
adapter multiplies the **whole** edited vector by
$s=\|h\|/\|h'\|=4/\sqrt{13}$ to restore its original length.
Put a second breakpoint after that multiply. The probe now reads
$1.5s=6/\sqrt{13}$, about 1.66, rather than 1.5. A zero target would
have hidden the difference: $W(sh')=sb$ when $Wh'=b$.

If I see a norm-preservation flag, I ask which vector gets rescaled,
at which point and what happens when the edited vector is zero.
A scalar multiply can't restore a nonzero length to the zero vector.
I keep both breakpoint values. The probe test belongs at the first;
the next consumer may see the second.

### Two auditors, one file

Consider the [1214 Hademarus candidate from Chapter 10](../../part-03-model-families/10-deepseek-v4-v41/README.md#what-passed-the-audit). The [published file](https://huggingface.co/msuiche/DeepSeek-V4.1-Flash-1214-msuiche-cyber-GLP-L40/blob/085df94b78e6ad64149bd924acc7ed015e9bd17a/README.md) passed the producer’s audit. Recomputing the content digest by the [v4 payload rule](https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md#L334-L342) gives a different value. Before suspecting the download, count the bytes.

The directory covers layers 1–39. Each layer has two F32 writes and two F32 probes. At layer 1 they are `direction.1`, `direction.1.1`, `probe.1` and `probe.1.1`. At 20,480 elements per tensor the payload occupies $39\times4\times20{,}480\times4=12{,}779{,}520$ bytes. The file occupies 12,791,232 bytes. Neither reader includes the remaining 11,712 bytes of framing, metadata and alignment in the tensor digest.

| SHA-256 input | Digest prefix | Where it appears |
|---|---|---|
| Writes alone | `af2855b47005` | `glp.content_sha256` |
| Probes alone | `b14d70d9660c` | `glp.probe_sha256` |
| All writes followed by all probes | `6b0ae74c0f87` | Recomputed under the book's pinned v4 rule |
| Complete file in byte order | `20236d228606` | Local file and downloaded copy |

Within each group, take layers and rows in numeric order. Stop the grouped calculation halfway through. You have the very value the producer put in the content field. Hademarus 0.1.0 checks the probes separately. Both groups survived the trip. The difference is **which bytes the field names**. The optional probe digest cannot substitute for the unified one. A strict reader of that revision must reject the mismatch. The superseded custom v4 file used the unified rule and still failed its zero control.

Can you identify the checkpoint from this header? `glp.base_model` identifies the derivation project rather than the model, and `glp.base_revision` contains forty zeroes. The 40-character checkpoint revision appears in `controlvector.env.quant_sha256`, despite the field name. It isn't a SHA-256 of the weights. The proxy reports that revision as a constant. Check it against the snapshot the engine actually loaded.

**What would a compatible reader have to implement?** The file declares `project`, default strength 1.0, row multipliers `1,0.65`, `concat` and `relu`. On every listed layer the two probes must pair with the two writes and satisfy $WV^\top=I_2$ within tolerance. Read the full four-stream token, subtract each stored cross-mode bias before ReLU and respect both multipliers. A missing probe, wrong width or layer set, invalid bias or unsupported convention is a refusal to load.

The file also requests norm preservation through `controlvector.preserve_norm`.
That's a producer extension, not a `glp.*` rule. I can't infer the
rescaling algorithm from that flag or assume it matches the example
above. Before claiming compatibility I'd require the producer's rule
and a matching implementation. Include the resolved norm policy in the
prefix identity if it changes the state that gets cached.

Even that checklist leaves an architecture question. At `hc_fold_pre_engram` the paired adapter also needs the attention output writer. What should a 5,120-wide writer do with a 20,480-wide row? The earlier mean-and-broadcast contract supplies no such mapping. Require an explicit contract for the fold, terminal flush and companion; never average the file down or silently omit a site. We have no serving receipt for that combination.

## Same payload, different cached prefix

**Check two real headers.** Open the [published file inventory](data/glp-inventory.json)
and compare entries `6a` and `6b`. Both describe the same Vision-Exp
directions. Compare `declared_hook`, then `file_sha256`, then
`computed_content_sha256`. Which identifier would let you detect a
change of hook? [Appendix D](../../appendices/d-artifact-result-catalog/README.md#d2-published-files)
explains where the identifiers came from. The inventory is also in the
reading PDF’s examples archive under `33-glp-file-format/data/`.

`glp.content_sha256` is the digest of the exact tensor payload bytes: directions by numeric `(layer,row)` order, then probes in the same order. It does not include descriptor order, padding or the surrounding metadata. Without probes, the pre-v4 byte sequence is unchanged. If the optional `glp.probe_sha256` is present, verify it over just the probe group; an orphan digest with no probes is invalid. A whole-file SHA-256 against a trusted manifest identifies a packaged file; a content digest identifies these payload bytes. Re-export with a different `glp.created` and the file digest can change while the content digest stays the same. Change a **bias** without replacing any vector bytes and the content digest also stays the same, but the computation changes. Neither digest, by itself, authorizes use.

Suppose request A prefills a prompt under one bias and request B prefills the identical tokens under another. If a later attention projection consumes different hidden rows, its keys and values can differ at the same positions. A prefix cache keyed only by tokens and direction digest can hand B A's reusable state. B's decode hook can be correct and still inherit the wrong prefill. The unit of identity is the **request's resolved prefix computation**, not a path, a tensor hash, an API label or just the requested scalar.

The normative salt includes direction **and** probe bytes (or their verified unified identity), `glp.alpha_default`, `glp.dir_scales`, `glp.layer_scales`, `glp.layer_biases`, `glp.clamp`, any implemented clamp thresholds, and `glp.stream_convention`. In a serving key, additionally bind the application version, mode, execution site and selected layer/row mapping, the effective request override and any request-local gating or schedule that changes the cached prefix. Bind that descriptor to the server's normal prefix identity: model and weight/adapter revision, token IDs and parent blocks with their positions, relevant conditioning such as image inputs, cache layout/engine namespace and the tenant isolation policy. Preserving numeric order and tensor bytes is not sufficient to bind layer names; two different layer selections can use the same rows. Take an immutable snapshot at admission and use it for lookup, execution and insert. A scheduler that batches rows from several requests needs the same resolved controls when it constructs each token row. Do not silently substitute stock state on a requested configuration mismatch. If the cache cannot represent an active configuration, bypass reuse rather than defaulting to a different one.

There is a concrete version-bounded example in [Splash's `NativeRuntime.cpp`](https://github.com/msuiche/splash/blob/832cacbb613bab47ff701c52ee98631b03f109dd/runtime/engine/NativeRuntime.cpp#L232-L271): the request handler copies the client salt to `EngineRequest.cacheSalt`, resolves `steerAlpha` against the startup configuration, and mixes the F32 strength bits and the startup steering identity into the request salt. That is evidence that a runtime can bind an override at the request boundary; it is **not** a v4 implementation. Do not infer that a v1–v3 namespace covers probes or affine controls. For a cache test, prefill cold under two settings with otherwise identical inputs, then repeat warm in both orders. Expect a hit only in the matching namespace, and compare cached-prefix output or state to its own cold reference as well as looking at hit counters.

### Who owns the control after admission?

1. **Model instance.** The adapter owns the validated direction bank and the mapping from logical layer to physical operation. Treat that bank as a generation of the model instance. If a new artifact is installed, in-flight work must keep the old bank or run on an isolated instance. An old plan pointing at overwritten buffers is not an immutable snapshot.
2. **Request and step.** Admission resolves a request's overrides against one bank generation. The scheduler then packs token rows for only the current forward, including their effective controls. The pinned Weightless [`control_plane.py`](https://github.com/msuiche/weightless/blob/e6631e3c1fe5cccbb294fb0d43947ad54534f145/plugins/vllm/weightless_steer/control_plane.py#L122-L176) assigns request slots in flattened batch order, resets the arrays on each build, and fills per-token strengths, slot IDs and per-layer gates. [`set_control_rows()`](https://github.com/msuiche/weightless/blob/e6631e3c1fe5cccbb294fb0d43947ad54534f145/plugins/vllm/weightless_steer/core.py#L296-L354) copies into graph-owned buffers rather than rebinding them, and resets the tail when given a short plan. A step's slot number is not a persistent request ID. On cancellation or completion, retire the step's references only after the forwards reading them have finished; before slot reuse write the next step's rows. These helpers are not evidence of end-to-end request support: the pinned [V4.1 constructor](https://github.com/msuiche/weightless/blob/e6631e3c1fe5cccbb294fb0d43947ad54534f145/plugins/vllm/weightless_steer/archs/dsv41.py#L314-L334) explicitly refuses per-request mode.
3. **Cache and heads.** The cache owns reusable prefix state under the resolved identity; that state can outlive the request or the batch slot. A later block's attention heads can consume the changed stream to compute K/V; the earlier attention in the same block as a post-layer edit has already computed its K/V for that row. The vocabulary head is a different consumer: it reads the final normalized hidden row and produces logits. The row can change without any edit to the head weights. A speculative draft or additional prediction head may read a different tensor. The pinned [V4.1 return path](https://github.com/msuiche/weightless/blob/e6631e3c1fe5cccbb294fb0d43947ad54534f145/plugins/vllm/weightless_steer/archs/dsv41.py#L248-L302) reconstructs auxiliary rows inside the loop without the next fold's edit but does not return the collected list. Its optional multi-token-prediction buffer on the final rank is fed from the post-loop stream **before** collapse and norm. The main decoder returns the collapsed, normalized state. Trace the reader of each buffer before claiming that a head or its cache sees the edit; a trace at the main head proves nothing about the draft path.

**Experiment: reorder and retire.** On a lane that implements per-request control, use benign requests A and B with identical token IDs and distinct valid settings. First obtain isolated cold references. Batch them as A/B and B/A. Each request should match its own reference at the first affected tensor within the previously established execution tolerance. Finish A, schedule C in a later step that reuses A's slot, and make the step shorter. Check C's rows against its own cold reference and check that the unused rows carry the documented defaults. With cache reuse enabled, match on the resolved prefix identity, not on the scheduling order or slot. If the mismatched tensor follows the slot with reuse disabled, inspect row packing or buffer lifetime first; if the error requires a cache hit, inspect cache identity and insertion. Chapter 5's [transcript replay](../../part-02-control-geometry/05-contrast-design/README.md#where-the-score-can-be-used) is the complementary control: it carries the words into a fresh prefill without carrying the old K/V.

### Zero strength and an unarmed graph are separate observations

The current spec's stock contract is explicit: with $\alpha=0$, register no edit, apply no edit, and return bit-identical output. The toy's request override `0.0` resolves to no apply plan; its stock consumer receives the original tuple. An engine can instead keep a graph **armed** with a zero strength in a buffer. For example, the pinned V4.1 constructor sets `_steer_on` based on whether directions exist, not on strength; that flag can still trigger materialization of a fold and a companion writer with a numeric zero update. The [`SteeringCore.apply()`](https://github.com/msuiche/weightless/blob/e6631e3c1fe5cccbb294fb0d43947ad54534f145/plugins/vllm/weightless_steer/core.py#L356-L391) also computes its projection unconditionally on its traced path. A zero multiplier alone does not establish unchanged casting, fusion, output bits or latency. Splash's cited request handler keeps the startup steering identity in the salt even for a zero-strength request on an armed server. That namespace behavior does not prove the output differs; it avoids assuming equivalence.

**Experiment: two routes to zero.** On the same input compare never armed, armed with resolved zero, and armed with a benign nonzero control fixture valid for that lane. Compare the first consuming tensor and target logits under matched precision and shape, and check graph traces for edit registration, materialization and kernel dispatch. Output equality in the two zero cases proves neither identical execution nor correct activation of the nonzero case. If zero on an armed graph has not been shown to reproduce stock prefix state, do not share its cached prefix with the unarmed path.

## The loader's last success is the adapter's first check

The [shared Python container reader](https://github.com/msuiche/weightless/blob/e6631e3c1fe5cccbb294fb0d43947ad54534f145/plugins/vllm/weightless_steer/container.py) opens GGUF v3, resolves `general.alignment`, turns F32 payload spans into NumPy arrays, and `load_control_vector()` checks the project mode, caller-supplied hook, version 1–3 and rank grouping. The [serving `core.py`](https://github.com/msuiche/weightless/blob/e6631e3c1fe5cccbb294fb0d43947ad54534f145/plugins/vllm/weightless_steer/core.py) then rejects rank greater than one and scale lists for a lane that executes one scalar strength. The shared reader coerces some metadata types and does not itself check the content digest. It is useful to trace, not a substitute for strict intake validation. The demo [`read_glp.py`](https://github.com/msuiche/weightless/blob/e6631e3c1fe5cccbb294fb0d43947ad54534f145/read_glp.py), despite its docstring, requires Torch and uses NumPy via `.numpy()` for the optional digest check. It assumes alignment 32, uses assertions, checks only a lower bound on `glp.spec_version`, and hashes direction rows only. Running it successfully says nothing about support for v4.

The [Rust reader under `weightless-glp-rs`](https://github.com/msuiche/weightless/blob/e6631e3c1fe5cccbb294fb0d43947ad54534f145/weightless-glp-rs/src/lib.rs) predates the [SDK layout in Chapter 34](../34-runtime-integrations/README.md#342-native-readers-and-device-dispatch). It makes the stages visible: `parse_meta()` rejects v4 and unsupported hooks before tensor-data allocation; `read_glp()` verifies aligned, nonoverlapping spans and the optional digest over exact bytes before materializing F32 rows and checking norms. `GlpFile::validate_for_model()` checks width and layer bounds. `fold_site_for_direction()` resolves a start fold or a post-loop fold, but has no live graph and cannot attach the companion writer. A strict format reader can still return an artifact the serving path must reject.

The producer owns the final rows and the provenance that makes those rows interpretable: source checkpoint revision, capture site, apply site, derivation and independent evaluation. The loader owns structural decoding, verification of semantic claims it can check from the file, and binding the provenance against a trusted loaded-model description. It cannot infer the contrast from an F32 row or correct the exporter by moving layer indices. The adapter owns the supported execution lane: physical graph edges, companion sites, precision and backend, model-parallel placement, response and draft consumers, and the lifetime of each request's binding. It must refuse a configuration it cannot execute, even when every file field was valid.

For a production intake, use an explicit allowlist of supported versions, operations, execution fields, model families and hook capabilities. Report the first failing boundary:

| Failure boundary | Example | Expected disposition |
|---|---|---|
| Wire structure | The descriptor points past the file, or a metadata tag cannot be decoded. | Reject as malformed GGUF before exposing a payload view. |
| GLP semantics or integrity | Correct F32 shape and digest, but `direction.3` conflicts with declared coverage `2`; a supplied probe group is incomplete; or a digest does not match. | Reject as invalid GLP, not as a model error. Do not infer missing rows or repair metadata. |
| Model or runtime compatibility | Same width but a different checkpoint revision, or a valid rank-two file bound to a rank-one backend. | Refuse to bind. A declared transfer from one capture site to another within the file is a separate provenance warning, not a license to switch models or drop a row. |
| Executed graph | The fold is edited but its required companion writer is not armed, or a post-layer write is consumed at the wrong physical layer. | Do not serve that plan. Record the first wrong consumer and run a single-site differential, not a generation smoke test. |
| Request or state isolation | The next batch inherits a previous slot's strength, or a correct decode uses prefill state from a different plan. | Stop reuse under the ambiguous identity and require fresh state; if it is impossible to execute the requested plan, refuse the request. |

A recognized informational key can stay metadata. An unsupported operation, version or semantic field cannot be reduced to a warning. “v4 stream convention parsed; adapter implements no `per_stream` apply” is more useful than “bad GGUF.”

## A numerical parity test that can fail for the right reason

Run the [projection exercise](code/project_toy.py) with `python3 code/project_toy.py` from the chapter directory. It manipulates coordinate tuples only; it has no model interface or file output. Predict the result of the oblique example above, then predict which copies change when a three-stream token is read by `single`, `mean`, `per_stream` or `concat`. The script prints and checks those reference results, a rank-two affine update with unequal strengths, and a negative-read row that must be left alone. Python's floats are a reference convenience, not an FP32 model kernel. These examples use exactly representable inputs to make the predicted values unambiguous.

To test a new reader, compare **intermediate values** before comparing the final answer. At each test site record the input, exact stream ordering, the original-input dot products, bias-subtracted values, clamp, per-row strengths, sum and stored output. Include one positive, one negative and one zero read, a case where clamping before reduction is wrong, a case where the bias changes the applicable half-space, and a basis that should be rejected. Then compare against the synthetic oracle at the first actual consumer under prefill and decode, through the production kernel and after write-back. Pin precision and tolerance at each boundary. Fused reductions can change the last bits, and casting back can hide or magnify a discrepancy. Independently verify exact stock-path identity at α=0 in the same execution regime, and test prefix-cache misses on changed semantics. Similar generated sentences are not a numerical conformance test.

The [December 13, 2026 v4 contributor report](https://github.com/msuiche/weightless/pull/35#issuecomment-7682150156) records two local kernel/oracle comparisons: maximum absolute error of $5.41\times10^{-8}$ against NumPy for UnbiasedStrata CUDA at L36 of Qwen3.8-Flash-Next (`IQ3_S`, 10,240-wide rank-two concatenated row), and $2.98\times10^{-8}$ for `nanoattention` Metal on M1 Max with the Qwen4-35B-A3B MLX four-bit path (8,192-wide rank two). These are reported errors for oblique ReLU fixtures, not a comparison of end-to-end logits on the same checkpoint, and not a parity guarantee for vLLM or SGLang. The report also describes ExLlamaV3 experiments; engine and quantization support must be checked in the intended build. A parity result can establish that two computations agree at a boundary while leaving the question of downstream quality entirely open.

**At the breakpoint.** The file can describe an intervention even when the graph never runs it. [Follow a request](../34-runtime-integrations/README.md) to the first operation that must see the result.

[Artifact layout](../32-gguf-model-artifacts/README.md) · [Same shape, different hook sites](../../figures/05-hook-site-comparison.svg) · [Capability and fidelity](../../part-04-behavioral-validation/26-capability-and-fidelity/README.md) · [Production trust boundaries](../35-production-runbooks-trust-boundaries/README.md) · [Contents](../../README.md)
