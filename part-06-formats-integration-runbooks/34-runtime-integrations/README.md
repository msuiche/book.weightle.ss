# 34. Runtime Integrations

An inference worker loads a direction file, prints its width and starts serving. An eager run shows the expected change. On the same request the production graph leaves the activation alone. Did the graph record the old computation, or is the new computation reading an old buffer? Both failures can produce the same output. To tell them apart, follow a value from the request all the way to its first reader.

Treat the attachment as an interface with four obligations: parse and bind the file, place the edit on a live edge, keep its inputs valid for the execution mode, and account for any state the computation leaves behind. A program can meet the first obligation while failing all the others. A decoder can contain a perfectly good projection routine that a request never reaches. Follow one request from admission to the next token and check each handoff.

Use the [runtime feature matrix](../../appendices/b-glp-compatibility/README.md#runtime-feature-matrix)
to check the file-facing interface first. The
[model hook index](../../appendices/a-architecture-reference/README.md#a6-model-hook-points)
then gives the capture and apply boundaries for the checkpoint and adapter.
The four consumer examples in this chapter show how to check graph replay;
they are not the full model inventory.

## 34.1 vLLM and SGLang

A **worker** owns a model instance or a shard of it. A **runner** turns
scheduled work into calls to that instance. A **backend** implements
operations on the device. An integration can change any of the three.
Start by finding out which one made the decision you are trying to observe.

Suppose the application asks for the total of two orders. The server
accepts a message, converts it to token IDs, packs some positions beside
another request, executes a graph and streams the answer. I want four
records from this one request:

| Stop | Record | A mismatch here can explain |
|---|---|---|
| Before the first embedding lookup | Resolved checkpoint revision, prompt encoder, actual token IDs and positions | Different answers before any control can act |
| At worker construction | Resolved class, global layer ownership, operation and installed buffers | One worker running stock while another runs the requested path |
| At the first changed row | Step, request, position, effective controls, operands and next read | A correct calculation applied to a neighbor or discarded by a fused reader |
| On the next call | Accepted tokens, cache owner and prefix identity, including draft state where applicable | A correct isolated step followed by a divergent continuation |

The first stop is easy to skip. A message is a structured object. The
model consumes an ordered sequence of numbers. The program between those
interfaces can change independently of the checkpoint.

### Three Flash releases, five source snapshots

Consider the three [DeepSeek V4.1 Flash releases](../../part-03-model-families/10-deepseek-v4-v41/README.md#which-flash-did-you-load).
In all five snapshots below the text and vision configuration occupies
the same 3,311 bytes. The [message encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py) can still render the same conversation differently. The source IDs in the third column are the first twelve
hexadecimal digits of the SHA-256 of **that file**. The final column
records whether the tree also contains `chat_template.jinja`.

| Release | Repository revision | Encoder source ID | Jinja file |
|---|---|---|---|
| Original (0909), study pin | [fb2764a5cf](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/fb2764a5cf321eaa5070ca8f9e892818f477c16d) | `f64a67e5680a` | No |
| Original, later snapshot | [314113f8a7](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6) | `13231c592e95` | Yes |
| 1017, study pin | [1bae0e1088](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170) | `13231c592e95` | No |
| 1017, later snapshot | [08c8657f02](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) | `13231c592e95` | Yes |
| 1214, December pin | [1589ebaad3](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) | `bd194ea0bb5f` | Yes |

Read the middle three rows in both directions. Two different releases
ship identical Python encoder bytes at those snapshots. One release can
gain a template without changing its Python encoder. A runtime that
automatically selects an available template can therefore change its
input path when a repository moves, even if neither the model class nor
the application changed. The original and 1017 model cards still describe
the earlier absence of a Jinja template. Check the pinned tree when
reconstructing the files on disk.

**Trace a tool name.** Take a previous call with function name `total`,
a separate namespace `orders`, and empty arguments. At the
[original study pin](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/fb2764a5cf321eaa5070ca8f9e892818f477c16d/encoding/encoding.py#L89),
`tool_calls_from_openai_format` copies the name and arguments. It does
not carry that separate namespace into the returned dictionary. The
[1017 converter](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/encoding/encoding.py#L101)
retains it; its name formatter can render `orders::total`. If you
started with a qualified name already in the string, the older copy
would also keep those characters. A test using only qualified strings
would miss the difference. This is a source-level example, not a claim
about which template a historical server selected.

**Trace a literal.** The [1214 reference tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py#L156)
distinguishes markers inserted by the template from identical text quoted
by a user or returned by a tool. Its prompt object carries the character
spans of the inserted markers. Flatten it into a plain string and the
printed prompt can look identical, but `tokenize_prompt` rejects the
string because the span information is gone. The publisher designates
the Python encoding as authoritative over its example template. For a
cross-engine comparison, retain both the message structure and the IDs
actually handed to the worker. Neither screen text nor a configuration
hash can settle this comparison.

### What ran on each release?

Suppose a reviewer hands you a log with only a model name, a count of
forty blocks and a report that the controls passed. Which controls?
For the first two releases the comparison below concerns the effect of
loading an inactive edit. For the third it concerns the ability to finish
a tool task. Those measurements cannot be combined into a single trend.

| V4.1 Flash release | Evidence tied to this release | What would be an overclaim? |
|---|---|---|
| 0909 | September vLLM study on four H200s: the patch observed the completed fold before the next read and handled the final fold. Stock and zero-change labels agreed on both 32-item panels. | That the later attention writer ran, or every logit matched. |
| 1017 | October study on the same wheel: the benign labels still agreed, but only 29 of 32 labels agreed on the other panel across boots. Later DGX Spark releases and a separate NVFP4 comparison used different builds. | That reusing the same wheel reproduced September behavior, or that a result for one weight representation covers all of them. |
| 1214 | The original header and archived patch identify the fold. The tool test records 9/12 on each original repeat against a 10/12 gate. The corrected export could not be tied to the loaded runtime buffers. | That matching the stock score qualified the corrected package, or established the two-site path. |

The [December model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md)
attributes shorter task times in part to parallel tool calls. Check the
number of round trips and the time spent waiting for results before
crediting a faster decoder. That publisher comparison and the six
simulated scenarios in [Chapter 10](../../part-03-model-families/10-deepseek-v4-v41/README.md#what-the-1214-evidence-establishes)
answer different questions.

### The server that could only observe

The [1214 oblique experiment](../../part-03-model-families/10-deepseek-v4-v41/README.md#four-streams-at-one-breakpoint) had a working vLLM server and a working HTTP endpoint named `control_vectors`. Ask the endpoint which vector it loaded. It returns an empty list and no default. Pass a vector to the capture endpoint and the proxy rejects the request.

A 4,096-token prompt fits comfortably in the server’s 8,192-token context. Can the probe retain a row for every position? Its buffer holds only 2,048 rows. Even with prefix caching disabled, the engine can compute twice as many rows as the probe can save in one pass. Follow one prompt through the adapter.

1. `GET /v1/diagnostics/info` reports forty layers, width 5,120 and four streams. The only advertised site and stream convention are `hc_fold_pre_engram` and `concat`.
2. For `POST /v1/diagnostics/capture` the proxy records the existing probe filenames. It sends the prompt to the stock model through the OpenAI-compatible completions interface with a one-token budget. That token gets the worker to execute. It isn't an answer scored under a candidate.
3. The runner flushes real rows outside the graph. The proxy expects exactly one new dump. It selects `last` or `last_prompt_token` for a last-row request, or `sample_16` or `sample_24` for sampled positions. It returns named FP32 tensors and token counts, then removes the dump. [Figure 10.3](../../part-03-model-families/10-deepseek-v4-v41/README.md#which-layer-supplied-row-zero) shows why counting the returned keys misses a layer shift.
4. Ordinary API traffic goes to the local server. `GET /v1/control_vectors` describes the empty state. This Tier-2 diagnostics interface has no Tier-1 path to bind the generated file to a request.

The worker could already have shut down when a CPU process fitted the final probes from the cache. A completion in the capture log cannot establish that a later artifact ever reached a GPU. The [file inspection](../33-glp-file-format/README.md#two-auditors-one-file) and the [runtime matrix](../../appendices/b-glp-compatibility/README.md#runtime-feature-matrix) answer different questions.

### Find the code the worker calls

Start with an eager reference. In the [Transformers apply tool](https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/tools/captain-vector/apply_transformers.py#L240-L340),
the loader assembles the basis, checks its dimensions against the decoder
and registers hooks on the selected modules. At zero base strength this
path installs no hooks. Exiting its context removes the handles, including
on an exception. This gives a useful control for a completed residual:
run once before entry, observe the next module's input inside the context,
then repeat after exit with fresh request state. A result that persists
after exit calls for a check of both the hook list and cached prefix.
This particular adapter doesn't supply a V4.1 fold reference.

**vLLM replaces the class that gets constructed.** vLLM's [plugin interface](https://docs.vllm.ai/en/latest/design/plugin_system/) discovers `vllm.general_plugins` through package entry points. Weightless's [`register`](https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/plugins/vllm/weightless_steer/plugin.py) supplies lazy module/class names to `ModelRegistry.register_model` under selected stock architecture names. The worker resolves an architecture through the registry and constructs the steered subclass. A multimodal wrapper can instantiate its language model directly instead of resolving it again; shadowing only the causal-LM entry then misses that route. The plugin has separate wrapper entries for such cases.

The adapter constructs `SteeringCore` and validates the operation, hook, width, layer coverage, finite values and supported representation. Validation belongs in the constructed model: the generic plugin machinery can log entry-point failures and continue. With no vector configured, the plugin leaves the registry alone. With a vector configured but an architecture outside the registry shadows, this checkout can still serve stock; an absent or filtered plugin can do the same. Conversely, INFO filtering can hide a successful activation message. Require a known resolved class and a positive per-worker binding receipt at readiness; neither the environment variable nor the absence of a log is evidence enough.

The [serving core](https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/plugins/vllm/weightless_steer/core.py) uses non-persistent module buffers, with a dense `[L, 1, H]` direction stack (`L` global layer slots, `H` feature width) and a scalar alpha. Non-persistent means the buffers move with the model without becoming checkpoint keys. The core looks up the owning module's buffers after device placement; holding the original tensor through a `.to()` that rebinds it can leave a stale reference. Some subclasses replace the backbone class after its constructor. They rebind the compile wrapper because it saved the original bound `forward`. The fix is upstream of graph capture: replay cannot discover a Python override added later. Once capture records device addresses and kernel launches, in-place data copies into stable buffers are different from assigning a new tensor. Even an in-place change cannot alter a branch or scalar that Python resolved at capture time. The V4.1 companion writer in the audited checkout, for example, closes over a host scalar at install time. Treat a new launch profile as a new qualification unit.

Unselected rows in the generic vLLM stack are zero vectors; the projection still executes. It is a numerical no-op on ordinary finite inputs, not a stock execution path or a bitwise promise for arbitrary values. The shared reader admits v1–v3 format structures, but the generic serving core refuses rank greater than one and per-direction or per-layer scales. The checkout contains pinned-host staging and a device row/slot/layer-mask planner, but the general plugin has no serving-runner binding for those request controls and rejects its per-request enable gate. Do not confuse a pinned host staging buffer with a retained device address in a graph, or either with a pinned build revision. The generic trunk adapter is not a guarantee that MTP or a specialized decode path implements the same contract.

**SGLang mounts the edit on the loaded model.** Its [general plugin loader](https://github.com/sgl-project/sglang/blob/15aa0b5a/python/sglang/srt/plugins/__init__.py) discovers `sglang.srt.plugins` and applies `HookRegistry` registrations. The [Weightless entry](https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/plugins/sglang/weightless_sglang/plugin.py) registers an `AFTER` hook on `ModelRunner.load_model`. Each scheduler rank resolves its real backbone **after** weights load, **before** pools are sized and graphs captured. The installer chooses a forward hook, a `forward` wrapper, or a specific inner call by model class and observed layer layout. A direct `layer.forward(...)` call is one reason to wrap instead of using an ordinary module forward hook. Binding and validation at load time can abort the boot; validating only in `register()` would risk having a logged-and-ignored failure. A worker that never loaded the entry point still needs a readiness check outside the plugin.

Consider Qwen3.8-27B. In the older layout the boundary owns a returned `(hidden, residual)` pair. With stage boundaries, the return can be only the FFN output while `forward_batch.residual_stream` owns the side state. The adapter first identifies the value actually owned by that stream and makes the edited row available to its next consumer. DeepSeek V4.1 instead binds the FFN boundary's `HcUpdate.post`, invalidates the already-prepared next input when necessary, and lets the next read rederive it from the edited copies; spec 3 also requires the attention-writer companion. The recorded fired counts cover Python forwards, including graph capture, not each replay. Check replay separately using consumer values, not the Python counter. The [SGLang validation matrix](https://github.com/msuiche/weightless/tree/8639160180e6dc3a758c27f8262ddf23822af378/plugins/sglang#architectures) reports identical stock and zero-dose greedy sequences on 64 matched prompts for the older Qwen layout on one RTX 5090 (`2f5c9ac4`). The later stage-boundary boot and capture evidence is not that same no-op check; the V4.1 fold and writer in the examined tree have CPU structural evidence, not a GPU parity result. The installer refuses unsupported layouts and the affected DeepSeek decoder-tail replay route rather than guessing.

A custom SGLang build can bind `glp_alpha_rows` and `glp_any_steered` from `ForwardBatch`; this is not a stock upstream request interface. In the audited mode, the server scalar must be zero, prefill graphs are excluded, and verify widths must be uniform. An eager all-zero row batch can skip the edit, but mixed batches and captured decode/verify still execute it. A zero row is explicitly selected back bit-for-bit at the projection boundary. That does not prove whole-engine stock parity: for example, rebuilding the DeepSeek next input can choose different operations. The draft remains stock, and replacing the loaded model loses the registered sites. Qualify reload, or start fresh workers instead of assuming the attachments follow the weights.

### Two requests for the same Muse prefix

Two requests start with the same document and the same caller salt,
`doc`. A sets `"vllm_xargs": {"glp_alpha": 0.0}`. B omits the field.
With the [pinned vector](https://huggingface.co/msuiche/Muse-Glimmer-1.5-30B-NVFP4-msuiche-steered-GLP/blob/c72348103e287d70f35e64d849e06422a8857d64/README.md)
loaded and no server override, B gets 0.9. The first edit comes **after**
layer 4. It cannot change the keys and values layer 4 just wrote, but it
can change the input from which layer 5 makes its own. A prefix hit
could skip precisely the computation that should distinguish A from B.

**Check what the worker loaded.** This is a [Muse-specific vLLM patch](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/blob/c97bc016e53fffdc1550801ce43fba045e2eff18/image/patch_muse_glp.py),
not the generic plugin above. The release uses GLP v3, one direction
of width 6,656 per layer on layers 4–51. The [reader](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/blob/c97bc016e53fffdc1550801ce43fba045e2eff18/image/muse_glp.py#L190-L386)
requires a GGUF v3 container with F32 tensors, the expected base model
and revision, and `project` at `residual_stream_post_layer`. It accepts
GLP v1 at rank one; v2–v4 allow rank one or two and per-direction
scales. It checks orthogonality for rank two. GLP v3 must omit
`glp.stream_convention`; v4 must say `single`. Even for v4 the reader
rejects oblique probes, clamps, per-layer scales and layer biases.

**Follow the strength twice.** The [request helpers](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/blob/c97bc016e53fffdc1550801ce43fba045e2eff18/image/muse_glp.py#L448-L539)
resolve a finite `glp_alpha` or its alias `steering_scale` before falling
back to the server setting, then the file default. Conflicting aliases
fail. **Before prefix lookup**, the input processor extends the caller’s
salt to `doc|glp:0` for A and `doc|glp:0.9` for B. The runner independently
resolves the strength from the sampling parameters, stores it by request
ID and removes it when the request leaves. It never parses the salt.

![A and B use distinct KV salts. The scheduler assigns two rows to A at zero and three to B at 0.9. The decoder edits only the first returned tensor before the auxiliary tap and the next layer or final norm.](figures/muse-request.svg)

*Figure 34.1. Illustrative batch traced through [Aguiar’s Muse integration](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/tree/c97bc016e53fffdc1550801ce43fba045e2eff18). The salts separate cached histories; the row strengths control fresh work. Schedule B first with the same row counts. Row 0 should now read 0.9, while the salts stay with their requests.*

For the illustrated step, `req_ids = [A, B]` and
`query_start_loc_np = [0, 2, 5]`. Those offsets count query rows in
**this call**, not positions in the original document. A owns `[0, 2)`,
B owns `[2, 5)`. Before a forward or CUDA graph replay the runner writes
`[0, 0, 0.9, 0.9, 0.9]` into `_glp_token_alpha` **in place**, zeroing
any padding in this batch. The model owns three non-persistent FP32
buffers: that row array, the direction stack `_glp_steer` and the scales
`_glp_dir_scales`. Replay keeps the captured addresses. Replacing the
array in Python can leave the graph reading the previous batch’s strengths.

**Stop at row 2 of layer 4.** The [decoder](https://github.com/vllm-project/vllm/blob/bbeefbde4d0914d96e92674cce4458e0bcce4b22/vllm/model_executor/models/muse_glimmer.py#L1176-L1270)
returns `(hidden_states, residual)`. Call them $(h,r)$. The second
tensor is the input to the feed-forward block’s skip connection.
The first already includes that skip. Adding $r$ again would count it
twice. For B, scaled orthogonal projection subtraction at $\alpha = 0.9$
gives $h' = h - 0.9(h \cdot d)d$. This subtracts 90% of the component
along the unit axis $d$. The patch computes in FP32, casts back to the
activation dtype and leaves $r$ alone. Any selected DFlash-2 auxiliary
tap sees the new $h'$ before the next layer reads it. After layer 51,
follow $h'$ to the final norm instead.

**Separate three checks.** First warm the cache at zero, request 0.9,
then reverse the order. Inspect hits and compare each continuation with
its own cold reference. The tag uses six significant digits; two finer
strengths can share a tag yet differ in the FP32 buffer. Preserve the
effective value in the key or round consistently, and invalidate old
entries if the vector or layer selection changes. Next, swap the packed
order as in Figure 34.1 and inspect the first consumer on replay.

Finally compare A with a fresh worker started with steering disabled.
At zero the loaded graph still computes the projection and scales its
contribution to zero for ordinary finite inputs. Disabled, the worker
allocates no steering buffers, adds no GLP salt and rejects a nonzero
override. [Aguiar’s timings](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/)
in [Chapter 9](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md#the-runtime-cost-of-activation-space-programming)
compare disabled with enabled at 0.9. They establish neither the cost
of loaded zero nor correct mixed-strength serving.

### Two names on one Spark deployment

The [October dual-serving experiment](https://github.com/christopherowen/spark-ds41f/tree/2c80ef365df279d6ff1df3d0dfab5a9c454562dd/experiments/2026-10-28-glp-dual-serving)
is a useful counterexample to treating every vLLM deployment as the
generic plugin. The application selected a profile by served name. The
scheduler separated the first cached prefix block and the runner expanded
the request mark to token rows. Sequence sharding and the causal
encoder–decoder's row compaction had to move that mark with its row.
The experiment's opening status still lists a run as queued. Read
through to the [recorded runs](https://github.com/christopherowen/spark-ds41f/blob/2c80ef365df279d6ff1df3d0dfab5a9c454562dd/experiments/2026-10-28-glp-dual-serving/README.md#runs).
The authors used a synthetic file in image `glp-1` and a published file
in `glp-3`. They report that the latter passed the mixed-batch,
per-name repeat and prefix-isolation checks on that four-way setup.
The labels identify build attempts, not GLP versions. The early
per-copy computation is not evidence of the later paired fold contract.

Work through the scheduler on paper. The first batch contains three
positions for A and one for B. Only B has the test mark. The physical
buffer begins `[0,0,0,1]`. Suppose the next operation takes source rows
`[3,1]` in that order. Its marks must be `[1,0]`. Reading the first two
entries of the old buffer gives `[0,0]`. Every address was valid and a
pure A batch would have passed the check. Reverse the request order and
repeat; the source indices, not the previous slot numbers, own the marks.

Now change the release. The [December Spark manifest](https://github.com/christopherowen/spark-ds41f/blob/2c80ef365df279d6ff1df3d0dfab5a9c454562dd/README.md)
names `spark-ds41f-1209` as the last release that enabled the extra
profile by default for **1017**. `spark-ds41f-1214` loads **1214** at
`8108c1f4` and omits that profile from its default recipe pending
qualification. It also identifies older 1209 performance figures retained
as references. A feature present in a fork, a default in an earlier
recipe and a benchmark printed on the current page are three separate
claims. The number `1209` is a serving release, not another DeepSeek
checkpoint.

### When can the receiver reuse the slot?

Take [Chapter 19's two-rank exercise](../../part-03-model-families/19-kimi-k3/README.md#which-gpu-owns-the-next-row). A graph can keep the right address and read the wrong request. Using the device-side atomics described in [“Multi-GPU Programming with AMD's Iris Framework for Triton”](https://www.msuiche.com/posts/multi-gpu-programming-with-amds-iris-framework-for-triton/), give rank 1 a single receive slot and two atomic counters, `ready` and `done`. Both ranks address the **same** counters on rank 1. Assume one producer, one consumer and system-scope atomics supported across these GPUs.

1. The slot holds `(7,5)` from request 41. Rank 0 waits until an acquire read of `done` returns `41`. Only then may it overwrite the slot.
2. Rank 0 stores `(9,5)` remotely, then publishes `42` to `ready` with release ordering. Rank 1 waits for an acquire read of `ready` to observe that publication. Its subsequent local read must see `(9,5)`.
3. After its last read, rank 1 releases `42` to `done`. Rank 0 must acquire that acknowledgment before writing request 43.

Delay the consumer after it sees `ready = 42`. If the producer treats publication as permission to reuse the slot, the consumer can get request 43 instead. A fresh address trace would still look correct. Conversely, a flag left at “ready” from request 41 can admit a reader too early. The request number distinguishes publications; the release and acquire order the data accesses. With several writers, the publisher must first synchronize with every contributor, including whoever filled the accompanying history.

## 34.2 Native readers and device dispatch

In a native runtime I start with the lifetime of the data. The reader
owns a view of serialized bytes. A binding turns those bytes into typed
arrays. An adapter maps a global layer to an operation on this machine.
A command encoder records the resources a kernel will use. A successful
return from the reader precedes all the interesting failures.

**Follow the last two rows.** The [Weightless SDK](https://github.com/msuiche/weightless/tree/4d3ff2216c83cd5fb1aece33a50ed742fcb1417c/sdk/python/weightless-glp)
exposes one useful distinction through `fold_site_for_direction`.
For a forty-block target, producer 38 maps to `StartFold(39)`. Producer
39 maps to `PostLoop()`. Both are real operations. Treating the second
as `StartFold(40)` can lose the final write without ever tripping an
array bounds check: there is no next iteration. Verify the terminal
consumer independently of the number of loop visits.

| Boundary | Question for the implementation | Evidence to keep |
|---|---|---|
| Rust to Python | Did the reader return a basis for the requested global layer, or no entry? | Layer ID, rank, width and effective scales before transfer |
| Zig loader to model plugin | Does the selected plugin support this representation and hook? | Resolved target, accepted operation and rejection reason on an incompatible fixture |
| Swift request to native queue | Which rows of this command belong to the request? | Request generation, row map and the submitted buffer range |
| Device queue to next reader | When may the caller recycle the resource? | Completion dependency and the value observed by the consumer |

These are inspection points across different implementations, not four
libraries that every request passes through.

The Weightless [Rust SDK](https://github.com/msuiche/weightless/tree/4d3ff2216c83cd5fb1aece33a50ed742fcb1417c/sdk/rust/weightless-glp) and its [PyO3 package](https://github.com/msuiche/weightless/tree/4d3ff2216c83cd5fb1aece33a50ed742fcb1417c/sdk/python/weightless-glp) are file and numerical interfaces. These paths refer to the December 21 repository snapshot. The earlier `e6631e3c` snapshot used in Chapter 33 kept the Rust reader at the repository root as `weightless-glp-rs`. `read_glp` returns checked v1–v3 directions indexed by layer. `validate_for_model` checks width and depth; `alpha_for` combines scales. The Python helper can compute a folded mean edit or a rank-k projection on an array, with an explicit zero-scale path. Neither library finds an engine's consumer or installs a graph edge. A separate Rust integration, [hf2q](https://github.com/robertelee78/hf2q/blob/ad6b040dde14a19ff158eb5994364b08d6696672/src/inference/glp/reader.rs#L424-L468), checks v1 and rank 1 in its own reader and leaves the hook match to model binding. Its acceptance rules are not the SDK's. [spark-ds41f #738](https://github.com/christopherowen/spark-ds41f/pull/738) is another adapter, for the v1 residual or the paired v3 fold path; its merge is not evidence for independent engines' acceptance, graph modes, or request controls.

### From Swift to a Metal command

**Splash** separates its Swift server from its native C++/Objective-C++ Metal runtime. The server request's strength reaches `NativeRuntime`, which sets `EngineRequest.steerAlpha` and mixes the installed steering identity and effective strength into the cache salt. `GlpVector` validates the file, the Qwen target binds the geometry, and native `Steering` adds projection or fold dispatches to a Metal command graph. The runtime feeds strengths by lane, so a mixed step can carry different strengths for different requests at the same installation. This is a command-graph interface, not CUDA graph replay. A Qwen4 concatenated residual needs `S × H` coordinates for `S` stream copies of width `H`; its fold hook takes `H` coordinates, computes one delta from the mean, and also binds the companion writer. The audited build supports rank and scales under the corresponding v2/v3 contracts, rejects v4, and rejects the fold on targets that cannot bind both halves. Inkling 2 Mini's block residual stack is not this multi-copy geometry. Zero-strength rows preserve their values at the edit, but mixed lanes still share the armed route; Splash deliberately salts even the zero-strength requests of that installation. To see why, compare two requests with the same prompt, one at zero strength and one with no steering installation. The [request handler](https://github.com/msuiche/splash/blob/832cacbb613bab47ff701c52ee98631b03f109dd/runtime/engine/NativeRuntime.cpp#L232-L271) includes the installed vector’s identity in the first cache key. Equality at the edit does not imply a cache hit.

### A Zig loader behind a Swift interface

**MLX Serve** is independent of Splash. Its [Zig reader](https://github.com/ddalcu/mlx-serve/blob/35019141c536556fb87dd2fc0f629fba5cd22d01/src/sdk/weights/glp.zig#L67-L108) checks a rank-one v1/v2 residual contract, one strength and no scale multipliers. The `qwen4_exp` plugin applies the operation on the completed residual; the Swift settings UI arms a model load rather than putting its own projection in the UI. The [merged PR](https://github.com/ddalcu/mlx-serve/pull/1700) records a Qwen4-35B-A3B pack check: the reviewer's synthetic test vector changed log probabilities when active; alpha zero matched the stock tokens and log probabilities. The receipt covers that pack and backend, not arbitrary accepted files or Metal implementations. A model binding and its absence of extra MLX operations when unarmed are different claims from a running server's cache isolation.

### TensorFold on the 1017 release

The separate [TensorFold dual-Spark patch](https://github.com/msuiche/DeepSeek-V4.1-Flash-1017-Dual-Spark/blob/3aa6c88a8a0c63eeefc1e80ecaf6df9ea28286ce/patches/tensorfold-glp.patch) fingerprints the loaded vector and effective scalar strength at startup and includes that identity in persisted sessions. It projects the attention writer **after** rank reduction, including overlapped prefill: a mathematically linear operation still need not agree on rounded BF16 partials. The proposal refuses DSpark while the vector is armed and excludes the final fused-normalization site. The [November 9 PR](https://github.com/x00byte/DeepSeek-V4.1-Flash-1017-Dual-Spark/pull/1) reports CPU/PyTorch fallback and synthetic TP2 checks; GB10 CUDA and dual-Spark serving qualification were not established by those checks.
 
## 34.3 Splash, Basalt and the limits of a port

**Which operation did the port preserve?** In [Frits Karl's two-engine
account](https://fritskarl.com/posts/glp-steering-qwen4-two-engines/),
the first Splash experiment converted the input to a different format.
The first Basalt path treated it as an ordinary control vector. Both
could exercise a wider operation before either test established that
the engine understood the GLP fields. A kernel comparison and a reader
conformance test can fail independently.

Qwen4 makes the distinction visible. Each token carries four streams
of width 2,048. For a joint direction the reader has 8,192 values. One
dot product spans the entire token; four independent dot products do
not implement the same operation. Reduce the example to two streams
with one coordinate each. Let their values be `(3,1)` and take a unit
direction proportional to `(1,1)`. Removing the joint component subtracts
`(2,2)`, leaving `(1,−1)`. Independently removing the component along
each stream's own scalar axis leaves `(0,0)`. Both results have mean
zero. A test that logs only the mean would approve the wrong kernel.

### Read the same request beside a different neighbor

Karl reports two failures while bringing up request-specific controls on
Splash. One implementation switched the path for the whole batch when
any row needed the operation. Another chose a different kernel for a
row depending on its neighbors, changing the rounding. The reported
correction used one kernel with a separate strength per row. His test
held the row's input and strength fixed and changed the neighboring
rows. He also saw different generated text for stock requests alone and
in a batch. That's why a token comparison alone could not locate either
defect.

Repeat the test at two boundaries. First compare the exact input and
output of the operation on a fixed row. Then compare the entire request
alone and in mixed traffic, keeping a stock-versus-stock comparison
under the same batch change. If the input already differs at the first
boundary, work backward to the preceding reduction, row mapping or
cache lookup. If the input matches but the output differs, the
operation or its dispatch is implicated. If both match, follow the next
reader. A local success cannot explain away a failed service check.

### Separate a submitted patch from a shipped feature

[Basalt PR 2912](https://github.com/jesdga95/basalt/pull/2912) describes
a rank-one v1 reader and a joint Qwen4 operation. Its author reported
89 bit-identical logit rows for a zero-strength comparison, but also
recorded differences for a zero request sharing a two-slot window with
drafting enabled. The review closed without a merge in the inspected
record. Treat the measurements as evidence for the described builds.
The reader's interpretation of a legacy wide row does not imply v4
support.

For a different class of evidence, the [GLP v4 report](https://weightle.ss/blog/glp-spec-4-half-spaces-and-oblique-projections/)
describes oblique and clamped operations on ExLlamaV3, UnbiasedStrata
and nanoattention. To compare a port with those operations, use a
fixture where the read and write axes differ and inputs lie on both
sides of the clamp. A symmetric example with a positive read exercises
neither distinction. Check file acceptance separately from that
arithmetic; [Appendix B](../../appendices/b-glp-compatibility/README.md#runtime-feature-matrix)
keeps reported experiments separate from available readers.

**Sushi and Maya.** The word `sushi` occurs in [Splash's documentation](https://github.com/msuiche/splash/blob/832cacbb613bab47ff701c52ee98631b03f109dd/docs/models.md#L1288-L1294)
for a *loop adapter*. The documented path rejects a manifest with
`sushi_compat` enabled. That says nothing about a GLP reader called
Sushi. I could not tie either name to a separate GLP implementation
with a verifiable loader and consumer. Mark those names **unverified**.
They do not inherit the behavior of Splash, and a missing record does
not establish that support is impossible.

## 34.4 Hyperflare and compressed KV

Can a worker that opens a GLP file change a token? A loader test on DeepSeek 1214 ended after parsing the file. A separate SafeTensors path changed attention and shared-expert outputs. Neither observation answers the question for a GLP fold: the shared expert and the completed residual have different consumers.

The DeepSeek development adapter we examined takes a third path. It checks the v3 hook, model width, depth, fold sites and basis rank (one through three). It keeps the basis and effective strengths in persistent tensors. At block entry it completes the preceding write. After the last block it flushes the remaining write. The attention output of layer $k$ uses row $k+1$; the shared expert passes through unchanged.

To test the batch mapping, give two requests different strengths, then swap their positions. Each token row must follow its request. Inactive rows receive zero. At zero the fold explicitly selects the original stream, so a nonfinite intermediate cannot leak through a multiplication by zero.

To check replay, change a scale **in the captured buffer**. Compare both the fold and the attention output with their eager results. Repeat with the layer split across devices and check that no allocation moved. The development adapter defines this test, but we have no measured parity result for the deployed worker. Full and staged execution on SM121 still require separate checks. The reference path did not support SM103.

**Compressed KV is a different compatibility axis.** The vector describes an activation operation. The cache stores the history needed by future attention. Compression can change what a row represents, how many positions it summarizes, or which dtype/scale layout stores it. A Q4 weight file, FP8 KV page, and a learned compressed-history row encode three independent choices. Two engines can execute the same GLP operation on freshly computed state yet be unable to read each other's cache bytes. Conversely, a matching cache format and geometry do not make a prior prefix valid after a change to the effective hook, direction, dose or layer window. Check both the reader/writer ABI and cache lineage. A compressed-KV throughput result without a matched steering-on/off comparison proves neither parity nor safe sharing.

### Resume in the middle of a compression group

Consider a toy cache that stores the mean of each consecutive pair of
values. After `2,6,8` it holds one completed row, `4`, and one pending
value, `8`. A worker restores the completed row, sees that it matches
the source, and declares the restore successful. Append `12`. A correct
continuation now has rows `[4,10]`. A worker that discarded the pending
value can instead have `[4]` and a pending `12`. It passed the test at
restore and failed at the first write.

Repeat at an even boundary, after `2,6`. Both implementations can agree
there. A meaningful restore test has to cross every relevant partial
group boundary and compare the *next* index selection as well as the
restored rows. A prefix hit with a different control history should be
rejected before this arithmetic is attempted. The toy's mean is invented;
the model's compressor can have learned state and several consumers.

For the [old V4.1 loop](../../part-03-model-families/10-deepseek-v4-v41/README.md#what-survives-into-decode),
block 25 reads global KV owned by 20 with a selection supplied by 24.
A dump at 25 can therefore omit the writer of both things it consumes.
On the optimized causal encoder–decoder path, also distinguish the
encoder-derived global cache from local rows reconstructed by bounded
replay. A count of saved bytes per global token is not a restoration
recipe. Identify the owners of the positions, selected indices, local
window, incomplete groups and token history needed for the next Engram
read. A backend may choose to reconstruct some of these instead of
storing them. Compare the first continuation against a cold computation
of the same prefix either way.

## 34.5 DS4, llama.cpp, WebAssembly and ONNX

**DS4** can read a flat F32 row per layer or read a rank-one GLP GGUF (spec v1 reader) into the same dense layer buffer. The latter can name the operation and site; it maps `direction.N` to row `N`, rejects a layer-zero direction in this checkout, and leaves uncovered rows zero. The raw blob has a row for layer zero but names neither operation nor site. The inspected DS4 source has separate attention and FFN writer hooks before the hyper-connection fold, and a post-layer option that edits each copy after the FFN fold. The latter is not a v3 projection of the mean; it can change differences between copies. Distinguish the local post-layer path from the narrower [DS4 upstream submission](https://github.com/antirez/ds4/pull/970), and from an older offline `.f32` bridge that demonstrated packing, not serving. Treat a hook mismatch as incompatible. Do not infer a weight revision from a correctly sized blob.

At the state boundary DS4's disk `KVC` wrapper carries the rendered prefix, a model-specific engine payload, and possibly a tool-ID mapping. The engine retains the last logical raw sliding window, live compressed KV and index rows, and compressor/indexer frontier state. On restore it puts bytes back into allocated backend buffers. A valid wrapper or a rendered-text lookup match does not establish the payload's semantic identity. For example, copying raw rows alone and discarding the compressor frontier does not reconstruct the next compressed row. Likewise, a valid DS4 payload is no receipt for reuse on a differently configured worker. Where the cache namespace cannot express the complete identity, keep it private to the exact deployment or switch that cache off.

**llama.cpp and WASM.** Stock additive control-vector semantics are different from the projective mode of the [audited fork](https://github.com/msuiche/llama-wasm-glp/blob/8efe83c732b904366d43dd7ce304845d73017ee0/src/llama-adapter.cpp). In the Qwen3 graph, `build_cvec` gets the row after the FFN skip add; on the projective path, GGML builds dot, multiply and subtract operations and sends the result to the following layer or output norm. The fork's common loader checks mode and hook but does not enforce the full modern GLP spec. Its browser binding reads via that loader, installs the vector on the llama context and clears context memory before each fresh generation. The documented Qwen3-1.7B WASM build has CPU and WebGPU variants and requires a matching loader/binary pair. It is distinct from the earlier Qwen3-4B research lane. A WASM build, a desktop CPU math check and a compatible browser session are three different receipts; none gives a full-size DeepSeek Metal result.

**ONNX/WebGPU.** In the separate [Qwen2.5-1.5B-Instruct export](https://huggingface.co/msuiche/Qwen2.5-1.5B-Instruct-GLP/blob/a8740a981078fab0f0c56f92421529c398c6e7ad/README.md), the `q4f16` graph contains the direction columns/rows as initializers. `MatMul` makes the scalar coefficient, `Mul` builds and scales the component, and `Sub` produces the row that replaced the old residual input to downstream nodes. Transformers.js passes `glp_alpha` through the generation loop; there is no GGUF loader changing a native context on that path. Matching labels in the two demos do not equate precision, tensor site, checkpoint, or cache lifetime. Alpha zero in an instrumented graph also need not select the stock graph or preserve exceptional values. Qualify prefill and each generated step on the actual execution provider.

### The browser has two independent version boundaries

In the WASM build the binding must agree with the compiled module about
which exported functions exist. The module's reader must then agree
with the file about the operation. In the ONNX build the graph already
contains the operation. Its caller must bind the declared input on
*each* invocation, including a decode invocation that reuses past state.

Take a short, ordinary prompt. Record the asset identities, the actual
execution provider for the operation, the prompt IDs and the first
returned scores. Then supply a known next token and compare a cached
step with a fresh evaluation of the extended prefix. Feeding the same
token avoids comparing different conversations after two independent
samples. If prefill agrees but decode diverges, inspect the second
invocation's inputs and the provenance of its past state. If the call
never reaches a device, check the JS binding and exported functions
before investigating the math. A WebGPU-capable browser is not evidence
that a particular operation ran on WebGPU.

An old loader and a new module could each be valid with their original
partners. A browser cache that serves them together
can assemble a combination that was never released. Record the pair
the client actually fetched rather than the version of the web page.

## 34.6 Read the four consumers, then check replay

![Four paths from a GLP installation to the first live read. The DeepSeek path has two independent branches.](figures/consumer-edges.svg)

*Figure 34.2. Place the second breakpoint at the right end of each arrow. These are logical paths in the adapters below. [Figure 7.1](../../part-02-control-geometry/07-hook-sites/README.md#four-worked-hook-contracts) shows why writing the same numbers at two decoder returns can give different results.*

| Adapter | Value the runtime changes | Use this observation to distinguish the path |
|---|---|---|
| NemoChonk Nano | `wide_residual_write_and_read` materializes a learned width-3,072 read after the selected write. The patch projects each eligible read before its own RMSNorm, leaving the three persistent copies untouched. | Observe the normalized result handed to the named downstream consumer. The patch opens the fused read and makes the read results anew; a tap on an unfused helper alone would not prove the stock fused path was edited. The final reader uses `end_layer - 1` (39), outside the release's 10–36 window. |
| Muse Glimmer 1.5 | The engine loop unpacks `(hidden_states, residual)`. Both skips already ran, so the patch replaces the whole width-6,656 first tensor before auxiliary taps and the next layer, and before final norm on the last layer. | Do not add the saved residual again. The graph contains FP32 projection and cast-back; the loader fills graph-visible buffers with `copy_`. Compare loaded-zero and stock as well as checking that the next layer sees the intended row. |
| Inkling 2 Small | The wrapper intercepts `layer.mlp.forward` with a normalized width-4,608 row originating in a learned block-attention-residual mixture. | Follow the argument into the original MLP, not an attention q/k/v mix or a fictitious post-layer sum. The selected-layer and alpha checks are resolved for that installation; the research capture path and the non-eager serving path are separate evidence. |
| DeepSeek V4.1, later two-site adapter | The pending FFN write first joins the copies at `mhc.post` (or the equivalent fused boundary). The adapter projects the unnormalized mean and subtracts the same delta from every copy before Engram/next `pre`. Layer `k`'s separate attention `_o_proj` uses direction `k+1`. | Check the transition across the loop and the final flush into collapse/norm; check the companion independently. With fused post/pre, discard the stale prepared pre-read and recompute it from the changed state. The v0.35 adapter rejects the latency-specialized decode bypass when armed. None of this reconciles the historical 1214 file/arm conflict. |

**Paper trace.** Imagine a compiled operation returns `2 * (x - a * x)` for the harmless scalar `x = 3`. At capture the scalar buffer contains `a = 0`. Both the stock graph and the graph with the edit return `6`. Change the contents at that buffer's address to `1/2`: a graph that captured the edit and reads the buffer now returns `3`. If Python instead read `a` into a constant before launch, or the graph never recorded the edit, it still returns `6`. Rebinding `a` to a different buffer can also leave replay at `6`. To separate the cases, inspect the recorded consumer edge and capture a fresh graph against the new address. Even a correct replay at `3` says nothing about the prior cache, later token choices, or action authorization. In a real qualification, repeat this distinction at each consumer in the table and at every enabled execution mode, then apply the [release runbook](../35-production-runbooks-trust-boundaries/README.md).

### Experiment: distinguish a frozen value from a stale address

The distinction becomes observable with two writes. Treat the original
allocation as A and a replacement as B. Capture with A at zero, change A
in place, then point the host variable at B. Leave A alive for the test.
The numerical operation is the one in the paper trace above.

![A captured reader keeps its link to allocation A after the host switches to allocation B.](figures/34-replay.svg)

*Figure 34.3. Two live allocations can have the same shape and still
provide different values. The arrow records which allocation the
operation reads; it does not track the variable's current name.*

Run the [CPU exercise](code/replay_contract.py) from the Chapter 34 directory:

```sh
python3 -I code/replay_contract.py
```

| Change | Follow the host reference | Read captured A | Read frozen zero |
|---|---:|---:|---:|
| Capture A at zero | 6 | 6 | 6 |
| Write one half to A | 3 | 3 | 6 |
| Rebind the host to B at one quarter | 4.5 | 3 | 6 |
| Restore A to zero, leave B alone | 4.5 | 6 | 6 |

A computation that never contained the edit also returns `6` throughout.
Inspect the recorded operations or recapture with a nonzero input to
distinguish omission from a frozen zero. The exercise uses ordinary
Python references to isolate this part of replay. It also checks the
packed-row permutation and partial-group restore from earlier in the
chapter. It cannot certify a compiler, GPU or live server.

### Qualify the transition back to stock

**Field lab · Same file, three programs.** Compare the
[three scopes](../../LAB.md#release) with the same `format.gguf`.
A log of file opens and content digests cannot distinguish them.
Add the request ID, the position being predicted and the effective
strength. For a `colon` request, at which prediction can you first
distinguish the delimiter-only rule from the rule that edits every
token? For an `equals` request, which two policies remain identical?

A useful final test starts with two requests and ends with a new worker
or a reloaded model. Use the same harmless prefix for both requests.
Keep one profile unchanged and let the other carry a nonzero test value.
Interleave prefill chunks, a decode step and, where supported, a
verification step. Record the target's accepted prefix separately from
draft guesses. Cancel one request, admit a fresh request into its former
slot and check the first read *before* the new request writes anything
that could conceal stale state.

| Transition | Required observation |
|---|---|
| Cold start to first request | Every participating worker resolved the intended class, profile and layer ownership. |
| Eager execution to compiled replay | The actual consumer saw the expected value on the same logical row, including at the stage exit. |
| Single request to mixed batch | Moving a neighbor did not move the row's controls; measure stock batching variation separately. |
| Cancellation to slot reuse | The new generation cannot consume the old control row, scratch state or an incompatible prefix. |
| Reload to stock | The old hooks, cached callables and graph references are gone; a fresh stock comparison uses the intended cache namespace. |

A framework that cannot safely detach a compiled path should retire the
worker rather than advertise an in-place reset. Stop new admissions,
drain outstanding device work, and discard the graph and its referenced
buffers together. Record which teardown was tested. Replacing the
checkpoint file on disk alone does none of this.

**At the breakpoint.** A correct first read leaves a second obligation: isolate what the request leaves behind. [The release decision](../35-production-runbooks-trust-boundaries/README.md) also has to account for who may act on the answer.

[Measurement without distortion](../../part-01-foundations/03-measurement-without-distortion/README.md) · [Hook-site walkthrough](../../part-02-control-geometry/07-hook-sites/README.md) · [DeepSeek fold and companion](../../part-03-model-families/10-deepseek-v4-v41/README.md#the-fold-and-its-companion) · [Contents](../../README.md)
