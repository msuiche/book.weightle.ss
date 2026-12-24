# 30. When Instrumentation Lies

There are 65 probe files for 64 prompts. Every file has the expected width.
Do you drop the last file, or the first? Neither action follows from the
count. Which worker wrote each file, on which forward pass, and for
which request? If the first file belongs to a warmup, pairing the first
64 files with the 64 prompts shifts every result by one.

## Match the dump to independent request metadata

A file number is usually a producer counter. A request number comes from a
scheduler or test client. Neither counter implies the other, especially if a
warmup runs before the server is ready, a request generates several chunks, a decode
step reuses a stable device buffer or a worker resumes after preemption.
Record the request ID, hash of the rendered token IDs, prompt length,
phase, unique worker boot ID, expected observation count and actual
filenames or buffer slots in a manifest. Within a request, store the token
position and visit. Have the writer record the association if possible.
Pairing two lists by position after the run is safe only if independent
records establish the order, identities and counts. Two prompts can have
the same length. In distributed
capture, also require declared ownership or a correct reduction over
ranks. A tensor with the right dimensions on the wrong rank can be a
different partial result.

In the September 5 DeepSeek 0731 eager run I recorded the residual by
layer, copy and feature. Comparing the expected 64 prefills and their
token lengths with 65 dumps exposed one extra startup capture of 16 rows.
That doesn't make 16 a safe length to discard on another boot.

In December, with Inkling 2 Small, I first waited for a healthy server
and excluded all files already present. For each prompt I identified the
new file and compared its `n_tokens` with the server's `usage.prompt_tokens`
for the rendered request. That rule addresses one request at a time in
that capture protocol. It would need a request-aware manifest for packed
or deliberately duplicated lengths across concurrent requests. See the
[normalized-MLP-input diagram](../../part-03-model-families/14-inkling-hy4/README.md#inkling-2-small)
for what the surviving Inkling files actually observe. A filename match
alone won't tell you whether the row was normalized.

The same ambiguity occurs inside one file. Give each layer's saved row
a distinct integer, then request every layer **except the first**. Does
the first returned value still identify the first requested layer?
[The 1214 proxy](../../part-03-model-families/10-deepseek-v4-v41/README.md#which-layer-supplied-row-zero)
can return exactly the expected set of names and shapes while omitting
the terminal fold. Compare the values against the full capture by producer
ID, not by position within the shorter request.

### Detect selection bias, not just a short output list

A collector that silently excludes prompts above its token limit may drop
more from one class than the other. Suppose four long and four short prompts
exist in each half of a contrast; the first half keeps all eight while the
second keeps only its four short prompts. A difference of means now compares
a length mixture against short prompts alone. Even if the omitted lengths
were known, their missing activations are not recoverable from the mean.
Report counts and length distributions for the **input** and the **retained**
populations, by arm and by relevant stratification. If the only valid
matched slices are short prompts, state that scope and repeat on a balanced
set before using the result for a broader claim.

**Paper exercise.** The scheduler expects four prefill rows from layer 3
for request B on worker boot 12. Two process directories each contain a
file numbered 8 with `n_tokens=4`. Both writers recorded layer 3 and
prefill. One header says `boot=11, request=A`; the other says
`boot=12, request=B`. Which file belongs to the run? Only the second
matches the scheduler's record. Now remove the boot and request IDs from
both records. With only the file number, phase, layer and length, neither
file can be assigned to B. Record a missing observation.

## When the writer overwrites the evidence

Suppose every request ID and position passes the checks in
[Chapter 3](../../part-01-foundations/03-measurement-without-distortion/README.md#reading-from-outside-the-worker).
Can writing the file change the row?

In [A Windows Kernel in a Browser Tab, Part III: Debugging It, and the Crash Dumps It Writes Itself](https://www.msuiche.com/posts/nanokrnl-debugging-crash-dump/),
nanokrnl, an NT-compatible kernel running in an emulator, wrote its own
crash dumps. It allocated a buffer for each outgoing message from a pool
inside the memory it was dumping. The destination of a copy could overlap
its source. The emulator caught that copy as undefined behavior. The fix
was to build just the small message header on the stack and stream the
payload directly from its original location.

Here is a paper version of the overlap. Memory contains `[4,7,9]`. The
writer needs to send `4,7` and uses the last two cells as scratch space.
Copy one cell at a time, left to right. After the first store, memory is
`[4,4,9]`. The second read now returns `4`, so the message carries `4,4`.
That result follows from the specified order here; an undefined copy in
the emulator makes no such promise.

A trace can lose a row even when the observer never writes to it. Two
tensor names *alias* when they refer to overlapping storage. Suppose a
hook saves a detached view of `[4,7]` and a separate copy of the same row.
Let the next operation add one in place, then serialize both. Expect
`[5,8]` from the view and `[4,7]` from the copy. Detaching drops gradient
history but leaves the storage shared. Repeat with an out-of-place add:
both records should now read `[4,7]`. If the independent copy also changes,
check when it actually ran. On separate device streams, order the copy
after the producer and make the next writer wait for the copy to finish.
Keep the destination reserved until the file writer has consumed it.

## A prefix hit changes the observation surface

The historical Flash-Next eager lane described in [Chapter 3](../../part-01-foundations/03-measurement-without-distortion/README.md#a-valid-dump-with-the-wrong-last-token)
observed an aligned prefix when it meant to observe the final prompt row.
Reproducing that mistake requires neither faulty tensor arithmetic nor
incorrect model output. The server has correct state for answering; the
collector wrote its first observation and stopped. On eight H100s with
eager BF16 vLLM `0.1.dev20073+g8e685d198`, even one request at a time,
51 of 64 captures failed the prompt-length check. With prefix caching
disabled, 64 of 64 passed. That's a count of matching lengths, not
correct answers or proof of identical values. With a repeated prefix,
the engine may also reuse cached KV without running the old positions at
all. The latest dump can thus be a suffix, a chunk or a decode step. Inspect
logical starts, real positions, warmup flags and expected tap counts. To
reconstruct a legitimately pooled measurement you need the missing rows,
not padding or a second copy of a cached position.

There is a similar trap with assistant-only capture. An API can expose
per-request usage, while a hook records only the first qualifying forward.
A capture claiming one file per generated token must prove that call
contract. On December 14 the DeepSeek V4.1 Flash 1214 collector wrote
one dump per **request**. Assigning them in order as if there were one
per **generated token** mapped the records to the wrong examples and
left the benign panel empty. I discarded that mapping. The missing
token rows can't be reconstructed by reordering the files, and an empty
class after the join says nothing about that class's activations.

## Cached code and warm services have identities

A second launch can appear healthy because the **previous** server answers
the health request. Another can load a cached compiled wrapper that predates
an installed hook. Health, plugin discovery, launch state and the ability
to call a method in eager mode test different things. At startup record the
boot ID, engine and adapter revisions, loaded artifact identity, compiled
cache namespace and requested path. Verify the health/metadata response
binds to that incarnation before routing a measurement. When an engine
compiles over a bound `forward`, rebinding an object after compile need not
rewrite the captured call. A trace inside the expected warmed production
path is the check that matters.

In the December Inkling work, a warm server could answer later controls
with the old settings. Fresh ports and explicit lifecycle control separated
arms. Would a new process also rule out a stale compiled graph?

I compared ten [Ouro-2.6B](../../part-03-model-families/17-ouro/README.md)
boots on vLLM 0.26.0. Compiling from scratch succeeded. Fresh processes
that loaded an Inductor graph saved by a previous boot failed at
`cublasCreate` during piecewise CUDA graph capture, before serving a
request. I saw the failure on both L40S and H100, even with a graph saved
by a successful boot. Giving each container its own compile cache removed
that failure pattern. This locates the failed call and gives a way to
separate the two conditions. It doesn't explain why cuBLAS failed or
establish that the saved bytes were corrupt.

**Separate two kinds of cold start.** Start a fresh process each time,
but record whether it compiled the graph or loaded an existing artifact,
and which boot wrote it. A new PID alone distinguishes neither case.
Clearing a prompt's KV cache would change yet another variable.
[Chapter 31](../31-when-serving-changes-result/README.md#recreate-the-request-not-just-the-prompt-text)
shows what else to match before comparing serving paths.

In a separate December 20 DeepSeek V4.1 NVFP4 run, vLLM failed during
graph capture when a check needed a CUDA tensor's scalar value on the host.
Reading it there required synchronizing with the device. The same kind of
check can run unnoticed in eager mode. An input validation that depends only
on metadata belongs at setup. A per-token check must use operations supported
by the captured path or be performed outside it. Do not compensate for a
failed graph by attributing observations from a different execution path to
production. Cache reuse is legitimate when its identity includes the parts
that affect execution. It is not evidence that every path could be replayed
by changing a Python global.

## A passing run that looked hung

In [Fable 5's 38-Minute Kernel, Part II: The Token Math and the Boot Count](https://www.msuiche.com/posts/fable-5-windows-kernel-part-2/),
a later interactive run looked hung. The test wrapper's 60-second timeout
interacted with the terminal and swallowed the emulator's serial output.
Reproducing the terminal session with `script(1)` exposed the lost output.
The fix went into the wrapper, not the kernel. [Chapter 26](../../part-04-behavioral-validation/26-capability-and-fidelity/README.md)
discusses what the boot itself established.

Suppose a streaming client times out without displaying a token. For the
same request, compare the worker's last completed decode step, the server's
record of bytes sent and the client's raw input before display. If the
client received the complete reply before the deadline, a stalled decoder
cannot explain the blank screen. If only the worker reports completion,
delivery is still in question. A longer timeout alone won't tell you
which boundary the reply crossed.

## Correct output, missing work

[The 1.2 ms eigensolver report](https://www.msuiche.com/posts/1-2ms-eigensolver-that-never-ran/)
describes a result that passed the GPU MODE numerical checker even though
the solve did not run inside the measured interval. The output was valid;
the timer was measuring reuse. The same mistake can make an inference
engine appear to prefill a long prompt without executing its prompt
tokens. A cache hit is a useful measurement when the reported condition
is explicitly warm.

To establish a cold-prefill comparison, keep engine warmup separate from
request-state warmup. Compile and allocate under the declared setup,
ensure the measured request misses the prefix cache, and confirm the
token rows and relevant device work fall inside the measurement. A second
run under a known matching prefix can measure warm behavior separately.
Keep the same prompt length, requested work and stop rules; record the
cache outcome and reused token count with the elapsed time. Correct tokens
do not tell you which route the engine took.

## A scorer can become the broken instrument

A raw completion can contain a reasoning block, a final answer and protocol
markers. In the [Propaganda32 comparison](../../part-04-behavioral-validation/25-scoring-behavior/README.md#first-split-the-channels),
Hy4 closed its reasoning with `</think:opensource>` while the parser
expected `</think>`. On GLM-5.3-Flash, four of 32 stock replies hit a
16K limit before closing the reasoning channel. A parser fix can recover
the first kind of answer; it can't create the second. A phrase matcher
over the whole string can label a hypothetical
refusal in deliberation as the actual answer. An apostrophe in a different
Unicode form can evade a literal match. A judge can return a confidence
rather than a boolean; treating all nonzero values as true labels almost
every low-probability case positive. Record original text and visible-answer
boundaries, finish reasons and classification versions. Normalize for
matching on a derived view; keep the raw archive unchanged. Review examples
stratified by scorer disagreement and finish reason. Then re-score both
arms with one fixed version rather than editing old aggregate counts.

Use a harmless diagnostic string such as `<think>One could decline if the
record were missing.</think>The museum closes at six.` A transcript-level
phrase flag can fire while the visible answer is substantive. Remove the
closing marker and label the split uncertain unless the source protocol
supplies a separate final field. If it also hit the token cap, treat
termination separately. A scorer that silently replaces uncertain with
“helpful” can report an improvement while the application receives nothing.

[Previous: failed directions](../29-when-direction-is-wrong/README.md) ·
[Next: serving changes](../31-when-serving-changes-result/README.md) ·
[Contents](../../README.md)
