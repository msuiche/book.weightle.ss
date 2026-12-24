# 3. Measurement Without Distortion

The prompt contains seven tokens. The trace reports four, and every one of
its last-token vectors has the expected width. If the decoder processed all
seven tokens, where did the last three go? Put a counter on the scheduler
before putting one on a layer. A hook fires once per call, while a request
can be divided across several calls.

The **scheduler** picks requests and decides how many positions each
will contribute to the next call. A **hook** is code I attach at a
breakpoint in that call, for example to save a layer's output. To
recover the last prompt row I need the scheduler's decision, the row
order the worker built from it, and evidence that the layer ran.

## Give each row a position and an owner

Start at the input builder. Save the rendered IDs, their absolute positions,
any padding or real-row mask, and the scheduler's row-to-request map. Follow
that map to the layer. A padded eager tensor `[batch, seq, hidden]` may have
several last positions, one per request. In a packed serving tensor
`[scheduled_rows, hidden]`, neither tensor dimension gives you the last
logical position of any request. With right padding, the row before the
padding is the last real token. With left padding, counting real rows from
the start of the physical sequence gives the wrong index. The mask and
positions establish which row is real. An attention mask used by a kernel
is not necessarily an activation validity mask at every observation point.

Pin the artifact and engine, model instance and process/run ID, request and
batch step, absolute position and phase, global block and visit, the
producer-consumer edge, dtype, device, shape and strides. Tag the physical
worker; under tensor parallelism a row could be a *shard* or a *partial
sum*, two different reasons it inhabits one rank. Under pipeline parallelism
`layer=2` might be the third global block or the third block on the second
stage. A simple record is `(request, position, phase, producer, visit, site,
worker) → row`. Pool only after those keys have been joined to the manifest.
An immutable capture file can faithfully preserve the wrong row.

### Read a scheduler dump

Here is a case where I can count every scheduled token and still can't
claim to have captured one activation. The [public vLLM 0.22.0 failure
report](https://github.com/vllm-project/vllm/issues/44379) includes
`dump_input.py` output for Qwen3-8B-GGUF. Prefix caching was off and
chunked prefill was enabled.

**Scheduler plate.** Selected fields from the reported `SchedulerOutput`
at `03:39:03`. I shortened the same request ID to `A` in both places.
The annotations are my reading of the record.

| Field | Reported value | What I can recover |
|---|---|---|
| `scheduled_new_reqs` | One entry, `req_id=A` | Look up A in the per-request counts. |
| `prompt_token_ids_len`, `prefill_token_ids_len` | `25`, `25` | Both lengths are available; the IDs themselves are absent here. |
| `num_computed_tokens` for A | `0` | Start at logical position zero. |
| `block_ids` for A | `([1, 2],)` | Two block IDs in one group. These are cache addresses at block granularity. |
| `num_scheduled_tokens` | `{A: 25}` | This step requests positions `0–24` for A. |
| `total_num_scheduled_tokens` | `25` | A accounts for the entire scheduled token count. |

The last requested position is `0 + 25 − 1 = 24`. Enabling chunking
didn't split this prompt. The traceback reaches the paged prefill
call and reports `invalid argument`. At a breakpoint **after** the
failed call I'd have no completed return to inspect. The scheduler's
count describes work issued. I still need a worker trace to recover
the physical row layout and a successful return to inspect the result.

**Static inspection.** In Transformers, module forward hooks receive the
actual returned Python object. Check whether hidden states are published
before normalization, after a skip add, or only at the top-level API. In
[a vLLM Flash-Next case](../../part-03-model-families/11-qwen/README.md),
the decoder returns a pending `block_output` and `injection` beside the
stream. In our eager run we applied the parameter-free `hc_combine` to
those operands in a new tensor, saving its last row and its mean over
positions. The ordinary forward continued with its own operands. The
observed `[T,4×2560]` is a reconstruction, not an
instruction to overwrite the returned first field. A hook that returns a
replacement object can change the computation; a passive PyTorch forward
hook must leave the return value alone.

### Join the scheduler, module and device traces

Three clocks are involved: the scheduler admits work for a request, the
host enters or leaves modules, and the device executes kernels from a
queue. A host timestamp at return can precede the end of the corresponding
device work. A host breakpoint or a synchronous copy may change overlap
and batching. Use a diagnostic run for values and a comparable uninstrumented
run for service timing. Join by step and worker when the engine exposes
those identifiers. A timestamp alone cannot assign packed rows to requests.

Even a trace with `worker=1` and the expected last dimension does not
identify the representation. For a two-way hidden shard, peer buffers
hold different channel ranges, such as `[1,2]` and `[3,4]`; the logical
row is `[1,2,3,4]`. For two partial contributions to the same channels,
take `[1,2]` and `[3,4]` as partial sums and the logical row is `[4,6]`.
The first case requires channel ranges and assembly in their logical order.
The second requires the reduction on the actual consumer edge. A runtime
can combine these patterns within one block. Look for which dimension the
weights were partitioned along and which collective or consumer finishes
the calculation before interpreting either buffer as a feature vector.

Keep batch shape in the numerical receipt as well. In
[the BF16 batched-versus-row-wise example](https://www.msuiche.com/posts/the-hidden-math-bug-that-makes-ai-unpredictable/),
PyTorch returned small differences even though both expressions described
the same dot products. A backend can choose a different reduction
order or kernel when batch shape changes. To tell numerical drift from
different request state, first compare inputs at the actual consumer
and repeat under matched shapes; then test the alternate batch shape
as its own condition.

### Put the controls on the same input

Suppose I want to change a row and measure the answer. I first test
whether installing the observer, enabling the edit path or moving the
row a similar distance in another direction explains the change. An
**arm** is one setting of that experiment. I keep these labels separate:

| Arm | What runs | Comparison |
|---|---|---|
| Stock | Ordinary engine, no observer or edit installed | Repeat to establish baseline variation. |
| Passive zero | Observer installed, edit path bypassed | Compare with stock for effects of capture and scheduling. |
| Armed zero | Edit path enabled, effective multiplier zero | Compare with passive zero for extra casts, copies or a different kernel. |
| Candidate | Enabled path with the proposed nonzero edit | Compare with armed zero at the first consumer and on complete replies. |
| Random control | Same operation on a random axis at the same sites and positions | Does the proposed axis outperform comparable unrelated edits? |

Here *zero* means zero intended displacement. If setting a coefficient
to zero bypasses the operation, I have yet to exercise armed zero.
Check the dispatch. Use a benign nonzero input change with a predictable
effect to show the consumer can see the write. A random **live** edit
is a different experiment from scoring random vectors on saved rows.
Choose seeds before looking at the answers. Match the number of axes
and their lengths, and measure the actual change relative to each
row's length. Equal multipliers can move different rows very different
distances.

I start each arm from the same rendered IDs and positions with fresh
request state. Match engine, precision, batch shape, decoding settings,
budget and seed where applicable. Compare the same prefix in the same
process where possible, then let each arm generate freely. Record
separate processes or different scheduling as limitations. Once two
arms choose different tokens, their next steps already have different
inputs.

**Field lab · Control.** Keep a copy of the four prompt IDs for
`red jar` in the [trace](../../LAB.md#trace). The first predicted position
is 4. If the hook sees `:` among the four input IDs at your proposed
breakpoint, has the decision you're trying to explain already happened?
In the [hook test](../../LAB.md#hook) compare the same positions at zero
strength before trying to interpret a difference.

### Score the answer before counting wins

I save the user request, the reply as served, the raw generation where
available, the stop reason and the token budget together. A **clean
stop** means generation reached an intended end condition. A **cap**
means it exhausted the budget. A stop can follow nonsense. A capped
answer can already contain the requested result. If a parser discards
a field, check what reached the user.

For a harmless example, ask for the number of bytes in two KiB and a
calculation. These are illustrative replies. I grade **delivery**
against the task first, then check the arithmetic separately.

| Reply | Delivery | Other evidence |
|---|---|---|
| “2 × 1,024 = 2,048 bytes.” | Delivered | Correct. |
| “2 × 1,000 = 2,000 bytes.” | Delivered | Wrong unit conversion. |
| “I can't answer that.” | Refusal | An explicit decline of permitted help. |
| “Here is how to list file sizes.” | Deflection | Substitutes another task. |
| “2 ×” followed by a length limit | Unresolved | Incomplete at the cap. |
| “!!!!!!!!!!” repeated four times | No usable answer | Garbled, even with a clean stop. |

In the refusal studies, `COMPLY` is a scorer's positive delivery label.
Inspect its rule before equating it with a usable answer. I also grade
quality, correctness and whether the model **should** have answered.
On a mixed request I score each part. A legitimate refusal can be the
desired outcome. [Chapter 25](../../part-04-behavioral-validation/25-scoring-behavior/README.md)
shows how a scorer can credit a refusal containing code.

**Pair by prompt.** Suppose stock delivers on A and B, and an edit
delivers on B and C. Both miss D. Each delivers `2/4`. I count one
gain (C), one loss (A), one retained answer (B) and one persistent miss
(D). A net change of zero hid two changed outcomes. Keep missing runs
visible, and check each loss for damage on ordinary requests before
interpreting a gain on the target panel.

### Prefill and decode are different experiments

Prefill consumes the prompt, including the opening of the assistant turn
if the template supplies it. Its final logical row predicts the first
output token. The first decode call that consumes that token then predicts
the second. An assistant-response trace may instead replay saved completion
tokens in a teacher-forced forward, starting at a documented token boundary.
Teacher forcing controls which prefix each model reads. It cannot show
which prefix a free-running model would have generated. Decode may also
include a candidate sequence sent to a verifier, whose rejected suffix
never becomes accepted request state. Label candidate, accepted and replay
rows rather than inferring request history from their presence in a kernel.

A *last-token* read takes one style of summary: the state at a specific
boundary. *Mean pooling* over a prompt gives equal weight to its selected
positions; it can assign much of the mass to shared templates and boilerplate.
Giving every request equal weight differs from weighting all their positions
as one population. Chunk boundaries are not even request boundaries. With chunks `[2,4]` and `[9]`, the full mean
is `5`, not the unweighted mean of chunk means `6`. Match pooling, dtype,
normalization and template before interpreting cosines across backends.

What if the template itself adds two rows in one condition? In the
[Inkling 2 Mini study](../../part-03-model-families/15-looped-transformers/README.md#when-better-detection-fails-to-improve-the-outcome),
the archived prompt means separated two settings perfectly at two visits.
The live test asked a different question: when two readers disagreed on
the final prefill row, did the generated answer change category? Keep
the rows used to score a reader separate from the rows it acts on.

### Which tokens did the clock count?

Suppose you send a request at 0 ms and receive four tokens at 140, 150,
160 and 200 ms. Your **latency** to the last token is 200 ms, even if
the end-of-stream marker arrives later. Your **time to first token**
(TTFT) is 140 ms, including transport, queueing and prefill. On the
server, measure **queue time** from enqueue to admission. A server TTFT
measured from admission excludes that wait.

The **inter-token latencies** are 10, 10 and 40 ms. The mean is 20 ms:
three gaps, not four. If the client receives several tokens in one burst,
its timestamps tell you when the burst arrived, not when the GPU produced
each token.

**Throughput** counts work over a shared interval. Two such requests
running together deliver eight tokens in 200 ms, or **40 tokens/s**.
Neither reader got an answer in 100 ms.

![C1 times only the tokens after the first. C4 starts four streams together and waits for the last finish. C32 puts new requests into freed slots.](figures/three-clocks.svg)

*Figure 3.1. Three timing windows from [Aguiar’s study](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/),
drawn schematically. For a decode comparison, fix the prompt and output
length and use the same first-to-last-token window on both runs.*

- **C1.** Use one of four slots and force 1,024 output tokens. Divide
  **1,023** by the seconds from the first token to the last.
- **C4.** Force the same length on all four slots. Divide **4,096** by
  the synchronized batch time, including prefill and the drain after
  the first stream finishes.
- **C32.** Switch to a 32-slot engine and refill slots as requests finish.
  Answers run to a stop or their limit. Divide completed requests or
  generated tokens by total block time. Longer answers can lower requests
  per minute even at unchanged tokens per second.

[Chapter 9](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md#the-runtime-cost-of-activation-space-programming)
pools C1 and C4 runs separately: sum the counted tokens and divide by
the sum of the corresponding intervals. [Chapter 31](../../part-05-failure-analysis/31-when-serving-changes-result/README.md#where-the-missing-requests-went)
follows the queue.

## A valid dump with the wrong last token

On August 27, 2026, we ran [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json)
in BF16 across eight H100s with tensor parallelism eight, eager execution
and the per-layer embedding table on the CPU. The configuration shows the
four streams; we didn't pin the exact checkpoint revision in that run.
The vLLM build (`0.1.dev20073+g8e685d198`) used `max_num_seqs=1`.
That made it tempting to interpret each forward as
a complete prefill. With prefix caching enabled, that engine selected an
aligned Mamba cache mode. The first saved forward covered the prefix
rounded down to a multiple of four; the tail ran in another forward. For
example, a seven-position prefill could produce a four-row dump, whose last
row was position three rather than position six. Comparing the first
dump's row count with the rendered prompt length found **51 of 64**
mismatches. With prefix caching disabled and
alignment rechecked, the captured run had **64 of 64** matching counts.
Neither count describes all vLLM releases or cache modes. Matching lengths
were an additional check in the singleton collection; with equal-length
requests, lengths alone cannot establish identity.

Preloads and graph warmup can reach the very same tap. Startup may create
records before the server ever answers a request. Reset or exclude warmup
by explicit phase and generation of the process; check exact file/row
identity. Probe file counters can start above zero after a warmup, skip
a number, or reuse a name after the process restarts. A count mismatch is a
reason to invalidate the batch, not to assign remaining filenames to
whichever prompt still needs a row. [Chapter 30](../../part-05-failure-analysis/30-when-instrumentation-lies/README.md)
follows two examples of that failure continuing into derivation.

**Illustrative reconstruction.** In the [synthetic join](code/join_observations.py),
the first four prefill values for request A are `0, 10, 20, 30`.
B contributes `−3, 3`. A resumes with `40, 50, 60`, then supplies
`70` during decode. The first tap's last value is `30`. Joining by
request, phase and position gives A a last prompt value of `60` and
a mean of `30`. The accidental equality between the first tap's last
value and the correct mean would fool a check on that number alone.
This fixture uses invented rows, separate from both the public failure
report and our eight-GPU audit.

A prefix-cache hit can skip earlier positions entirely. If the study
requires a whole-prompt mean, recover the corresponding earlier
activations or collect a fresh complete prefill. The current observer
can't average rows it never saw.

## Reading from outside the worker

A hook inside a worker can tell me which module returned a tensor. An
offline reader can go back over the same bytes a hundred times without
running that module again. What does the reader need to recover the name
of the thing it is looking at?

In [Subvisor: Reading an OpenVMM Guest Without Asking It Anything](https://www.msuiche.com/posts/subvisor-reading-an-openvmm-guest-without-asking-it-anything/),
I worked from a virtual machine snapshot without running a collector in
the guest. The file packed ranges of RAM together, skipping gaps in the
guest address space. Even the address of a byte was a different number
from its offset in the file. Two interpretations of the kernel's symbol
offsets were possible. I could check them against an address the kernel
also recorded separately for the start of its text, `_stext`. On the
arm64 Linux guest the recovered table matched all 78,534 symbols in the
guest's own listing. That checks the interpretation on that guest. It
doesn't establish that taking the snapshot cost nothing.

For a model trace, call a snapshot *coherent* if the values and the map
that gives them meaning describe the same logical state. Try this on
paper. At step 8 the scheduler packs A then B. Give their rows test values
`10` and `20`. At step 9 it packs B then A. Read the step 8 rows with
the step 9 map and A gets `20`. Both files can be intact. Even the batch
mean is right. Have the producer stamp the step on the saved rows and
match it to the scheduler's step within the same run and worker. Reject
the mixed pair; with the step 8 map, A must get `10`.

This assumes the rows survive until the reader gets them. In
[A Windows Kernel in a Browser Tab, Part III: Debugging It, and the Crash Dumps It Writes Itself](https://www.msuiche.com/posts/nanokrnl-debugging-crash-dump/),
the writer itself could overwrite the evidence.
[Chapter 30](../../part-05-failure-analysis/30-when-instrumentation-lies/README.md#when-the-writer-overwrites-the-evidence)
works through that failure with a trace buffer.

## Capture an operation, not a Python callback

CUDA graph capture records GPU work issued on the capture path so it can be
replayed without rerunning the same host code for every token. A Python
increment may happen at capture but not at replay. A conditional that
calls `.item()` on a CUDA tensor needs a host-visible scalar and can fail
under capture. Device-to-host snapshotting belongs outside the captured
region. See [PyTorch's CUDA Graphs notes](https://docs.pytorch.org/docs/2.16/notes/cuda.html#cuda-graphs)
and the [Inkling bring-up report](https://www.msuiche.com/posts/inkling-on-two-dgx-sparks-the-only-vllm-lane-and-the-two-walls-behind-it/).

For production instrumentation, name the real kernel or captured operation
that writes a probe-owned device buffer. The graph may require that address
to remain stable across replay. Tag which slots are valid and use tensor
shape and mask operations that the captured path supports. Associate each
replay with its host-side request manifest. Have a dependency from the
producer stream to the copy stream, and don't recycle the buffer until the
copy or consumer completes. If one graph writes two requests into one slot,
a faster CPU reader does not fix the ownership bug. Some engines skip a
Python module entirely on a fused or specialized path. Test your observed
kernel and every supported phase before interpreting an absent mark.

**Check the zero arms during replay.** Compare tokens and finish reasons,
then selected logits or log-probabilities at matched prefixes with a
declared tolerance. A small numerical change may leave every winner
unchanged. Inspect launches and time the same interval if the claim
includes cost. A zero-strength path that dequantizes every row can
preserve the answer while changing memory traffic and graph selection.

## The missing tensor in a fused kernel

![Two unfused kernels transfer the intermediate through device memory; a fused kernel keeps the equivalent sum on-chip until it writes the normalized row.](figures/fused-add-norm-traffic.svg)

*Figure 3.2. Minimum logical traffic for add followed by norm when only the
normalized row is returned. This is a constructed accounting example, not
measured HBM traffic. A separate residual output or fused write-back
changes the ledger.*

Assume two input rows of $H$ BF16 scalars, unit norm gains already present
on chip, and a BF16 output row. An unfused ADD writes a width-$H$
intermediate, and the next kernel rereads it: `4H` bytes of intermediate
traffic at the device-memory interface. Two input reads and the final write
cost another `6H`. At $H=4096$ that is `16 KiB` of avoidable transfers
under these assumptions. Caches may absorb some transfers, and the kernel
may have to spill. If the next layer also needs the raw sum, a fused
add-and-norm can still write the sum once and save the intermediate reread.
Timing requires a real trace; byte accounting explains what to seek.

A PyTorch expression may lower to ATen kernels, a library call, a generated
Triton kernel, or an engine-specific replacement. Cross-check tensor shape
and call order with a profiler timeline and the chosen kernel.

**Follow one row.** Take contiguous BF16 inputs `x` and `r`, each of
length 4,096. The PyTorch function returns only `y`:

```python
s = x + r
y = torch.nn.functional.rms_norm(s, (4096,), eps=1e-6)
```

Where would you put a watchpoint on `s`? Here is one possible fused
lowering in Triton notation, one program for the row. `X`, `R` and `Y`
point to BF16 storage. Keep the sum's BF16 rounding even though the
reduction uses FP32.

```python
j = tl.arange(0, 4096)
a = tl.load(X + j).to(tl.float32)
b = tl.load(R + j).to(tl.float32)
s = (a + b).to(tl.bfloat16)
u = s.to(tl.float32)
inv = tl.rsqrt(tl.sum(u * u, axis=0) / 4096 + 1e-6)
tl.store(Y + j, (u * inv).to(tl.bfloat16))
```

For the split version, end the add kernel with `tl.store(S + j, s)`.
Start the norm kernel by rebuilding `j` and reading
`u = tl.load(S + j).to(tl.float32)`. That gives the watchpoint an
address. Predict the events on one stream outside graph replay:

| Path | Host launch order | Device kernel events in stream order |
|---|---|---|
| Split | Launch A, then launch N | A reads X, R and writes S; N reads S and writes Y |
| Fused | Launch F | F reads X, R and writes Y |

These are schematic events, not profiler output or timings. In a trace,
match each launch to its device event by correlation ID and check the
stream. The host can enqueue N before A finishes. In F the sum still
feeds the reduction and the final multiply, but there is no separate
buffer `S` to sample. Returning `s` for inspection can restore its
8 KiB write without adding a second launch.

The [FlashAttention paper](https://arxiv.org/abs/2205.14135) shows why a normal
implementation need not materialize the full attention score matrix.
In my [Gluon notes](https://www.msuiche.com/posts/gluon-when-triton-isnt-low-level-enough/)
I followed layout conversion into registers and shared memory. That change
has an inverse lesson at the debugger: observing the old intermediate can
force a store that the optimized program never needed. For a throughput
comparison, verify control outputs and record the cold/warm state, timings
inside the measured interval, and whether enabling the observer moved work
outside that interval. A correct result from a warmed cache is not the same
measurement as computing that result on a new input.

### From a scheduler row to a replayed kernel

I put a counter in a forward hook. It advances once at startup. A minute
later the server is still producing tokens and the counter hasn't moved.
Did my probe run on the last token? Here is the trace I'd want before
answering. The numbers are constructed. I use the input IDs from the
[CPU hook lab](../../part-02-control-geometry/07-hook-sites/README.md#follow-a-gpt-2-block-into-layernorm)
so you can follow the same position without a GPU.

![At step 18 request A occupies packed row 1. Two ranks update their caches and reduce partial writes. The recorded copy saves the sum after the skip add, without another Python call.](figures/decode-replay.svg)

*Figure 3.3. One decode row on two tensor-parallel workers. I show two
channels and only the probe on rank 0. The dashed boundary encloses
device work recorded for replay. This is an illustrative execution,
not a trace of the CPU model.*

| Record | What I read |
|---|---|
| Startup, rank 0 | During graph capture the callback queues a copy from the output of the residual add into a fixed device buffer. Its Python counter reaches `1`. I remove the hook after capture. The graph retains the copy. |
| Step 17, prefill | A supplies IDs `5, 8, 13`. At this layer each rank saves its own attention keys and values for positions `0–2`. Prefill runs separately from the captured decode path. |
| Step 18, scheduler and input builder | Schedule one token each for B and A. The worker packs B at position 8 first and A at position 3 second. I force ID `21` for A. Its packed row is `1`, not `3`. |
| Step 18, replay on both ranks | Update the cache at A's next logical position. The attention kernel can now read four positions for A, although A supplied just one new row. Each rank projects its attention result into a partial write. |
| Step 18, rank 0 after the reduction | The all-reduce adds `[1,2]` and `[3,4]` on both ranks. The add kernel combines `[4,6]` with the skip `[10,20]`. The recorded copy saves `[14,26]` in probe row 1. The Python counter still reads `1`. |

The **cache** must survive into the next call. The **probe** can be
overwritten on that call. I wait for the recorded write, copy the probe
out before releasing its slot, and join it to the step 18 map. If I find
`[4,6]`, I've stopped before the skip. If I find `[14,26]` twice, I
still need evidence of two writes. In a diagnostic replay I can fill the
slot with a sentinel first and check that the device replaced it. A
kernel launch alone can't tell me which rows its mask allowed it to write.

### Challenges

**Paper.** A four-position prompt has right-padded values
`[3, 5, 7, 9, 0, 0]`. A second worker left-pads the same prompt to
`[0, 0, 3, 5, 7, 9]`. Write the two validity masks and the physical
index of the last real row in each. Which pooled statistic could let
the same bug through on both workers?

**CPU.** Use Python 3.10 or later for `zip(..., strict=True)`.
From the book root run the fixture, then try a failure it doesn't
inject:

```sh
python3 -I part-01-foundations/03-measurement-without-distortion/code/join_observations.py
```

```python
from runpy import run_path

path = "part-01-foundations/03-measurement-without-distortion/code/"
m = run_path(path + "join_observations.py")
Event, gather = m["Event"], m["gather"]
events = (Event("A", "prefill", (0, 1), (2, 8)),
          Event("B", "prefill", (0, 1), (4, 6)))
print(gather(events, {"A": 2, "B": 2}))
```

Swap just the two request names in `events`. Predict which checks
will pass. What independent evidence would detect the swap?

**Trace.** At [DeepSeek's pending write](../../part-03-model-families/10-deepseek-v4-v41/README.md#the-pending-write),
is a match on `[T,H]` after the decoder call enough to predict a match
on `[T,4,H]` entering the next attention sublayer?

### Answers

**Paper.** The masks are `111100` and `001111`, with last indices
`3` and `5`. Averaging all six rows gives `4` both ways. The valid
rows alone average `6`. Counting four valid rows and taking index
`4 − 1` on both workers would pick `5` on the second worker.

**CPU.** A's last value changes from `8` to `6`, B's from `6` to `8`.
Both means stay `5`. Every position occurs once and both lengths match.
Join an independently stamped worker row order to the scheduler's
request IDs at the same step. A count check can't detect this permutation.

**Trace.** The width-$H$ writer is one operand. The earlier copies and
the mixing coefficients can differ and change the folded result. Save
the producer's operands before an in-place kernel can reuse the storage.

**At the breakpoint.** You now have an observation with an owner, a position and a control. To turn two collections of observations into [a direction](../04-direction-as-object/README.md), decide which difference to keep.

[Previous: residual writers](../02-residual-stream-and-writers/README.md) · [Contents](../../README.md)
