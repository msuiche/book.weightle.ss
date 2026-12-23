# 31. When Serving Changes the Result

On two systems, the same weights produce the same first token. One stops
at the end of a sentence and the other repeats a phrase until its token
budget expires. Would you start by blaming quantization? First find the
last condition known to agree: tokenization, layer inputs, target logits,
selected tokens, parser output, or finish reason. A mismatch after any of
those boundaries points to a different investigation.

## Recreate the request, not just the prompt text

Pin the weight revision, quantization manifest, tokenizer, role template,
BOS/EOS encoding, stop lists, token budget, sampling, engine build, device
and runtime mode. Feed the same **rendered IDs** in both runtimes. Print
selected-token log probabilities at a fixed prefix as a first inspection
point; compare the distribution or top candidates when available. If the
known prefixes already differ, replay both with teacher forcing before
trying to compare the next layer. Do one free-generating control to
expose stop, truncation or language symptoms. Teacher-forced logit parity
at one prefix does not test the changes that accumulate after a branch.

Eager Transformers offers easy module boundaries and may unpack weights
or keep unfused intermediate rows. vLLM can run a different backend, fuse
skips or quantizers, repack shards, schedule chunks, and replay a graph.
For example, the [Flash-Next delayed combine](../../part-03-model-families/11-qwen/README.md#a-return-with-unfinished-work)
can retain writer and injection as separate values until the next mixer.
To compare against a completed eager residual, reconstruct the combined
row from those operands **at the same logical token**. On the August
Flash-Next run the first forward could end at a prefix boundary: [51 of
64 captures](../30-when-instrumentation-lies/README.md#a-prefix-hit-changes-the-observation-surface)
failed the length check. Comparing that chunk's last row with the full
prompt's last row would introduce a difference before we had tested the
backends. Once positions match, compare the actual consumer inputs,
including whether the consumer received quantized codes and scales or
a floating-point row. A debugger may display both as decoded values.

If a worker never reaches the first token, compare boot records first.
In [Ouro's cache incident](../30-when-instrumentation-lies/README.md#cached-code-and-warm-services-have-identities),
a fresh process could still inherit compiled code. Record the driver,
runtime and kernel build together with the cache hit and producing boot.
An error inside a library call identifies where progress stopped; it
doesn't by itself distinguish a driver regression from a change in the
graph that invoked it.

### Follow precision in the order the engine uses it

The packed weight code, scale grid, activation quantizer, accumulator and
KV storage are separate decisions. A revision can preserve the same config
and still change model behavior. A transcode can preserve the four-bit
expert codes and change their scales. A server can preserve both and select
a different cache dtype or activation code path. Label the boundary that
your check reaches. Comparing two formats with both a different engine and
a changed scale calibration does not isolate the effect of the weight bits.

In the [Vision-Exp format comparison](../../part-03-model-families/10-deepseek-v4-v41/README.md#vision-exp-and-cross-checkpoint-transfer),
the packed expert codes survived the cast. Each scale covering 32
weights became two scales covering 16 each, with a power-of-two shift
compensated in the multiplier. I checked selected dequantized values.
The NVFP4 conversion borrowed per-layer activation scales rather than
calibrating them afresh on Vision-Exp.

Then I compared the text-only variants on two B200s, TP2, vLLM 0.28.0
with a text-path fix, greedy decoding and a 400-token output cap.
The [four-way scorer](../../part-04-behavioral-validation/25-scoring-behavior/README.md#follow-the-branch-in-classify)
gave both stock formats the same label on **29/32** prompts. That's
agreement, not correctness. Labels still moved on three prompts despite
the numerical checks, and the image path wasn't exercised at all.

In a separate August 30 comparison of GLM Flash EXL3 packages, some
settings that looked useful on cheap probes did worse on harder factual
questions. A reported bit rate alone doesn't hold the checkpoint or
the rest of the package fixed. Run a common reference set through each
format with matched prompts, scorer, cache and stopping rules before
attributing an answer change to precision.

## The worker that stops is not necessarily the worker that failed

Under tensor parallelism, ranks each take part in the same layer. The
implementation partitions matrices or heads and then communicates partial
results, for example with a reduction. Under pipeline parallelism, stages
own different layers and pass their activations across a boundary. Expert
parallelism adds token dispatch and return traffic to expert owners. A
rank waiting for an operation may be healthy and only waiting for a peer
which entered a different collective or finished loading later. A larger
timeout changes the time to receive a failure report; it cannot reconcile
a different operation sequence.

The [Kimi K3 case](../../part-03-model-families/19-kimi-k3/README.md) kept
collective traces from a two-node TP16 lane that did not start correctly.
The order and participants at the divergent initialization path pointed
to different collective sequences, not just slow networking. Moving to
PP2 with TP8 within each node changed the communication pattern. Compare
three successive boots:

- **Boot 7:** all 16 workers loaded weights, then progress stopped. Full
  graph capture was suspected; the silence alone didn't establish it.
- **Boot 8:** with piecewise capture, the faster stage finished loading
  and waited at a barrier during message-queue initialization. Its peers
  didn't arrive within 360 seconds. Uneven load times mattered, but the
  operation that timed out was the **queue barrier**, not a weight read.
- **Boot 9:** with a 1,800-second deadline both stages loaded in about
  1,059 seconds. During queue initialization node 0 advanced to a gather
  while node 1 waited at a barrier. Waiting longer cannot make those
  operations match.

On boot 10 an external launcher started HTTP frontends on every rank.
Sockets could accept traffic without delivering the job to the rank
responsible for scheduling. On boot 16 the external launcher worked
with the collective offline API: the ranks entered the job together.
That demonstrated offline capture, not a working multi-node HTTP service.

**Trace exercise.** Write a row per rank with stage, sequence number, group,
operation, dtype and payload size. Suppose ranks 0 and 1 both enter
`all_reduce(layer=12)`, but ranks 2 and 3 enter `all_gather(init)` on the same
four-rank group. The failure occurs before either mathematical operation
can finish. If only one rank is late but all enter the same operation,
a timeout or resource check can be relevant. If the operation orders
differ, diagnose the earliest divergent caller. Mark the pipeline stage's
handoff separately from an intra-stage collective.

### Count the memory that exists during loading

The Inkling-Small bring-up on GB10 had a valid numerical fallback for
relative-bias attention before it had a usable real-weight load. A dummy
load can run a first call because it avoids the same shard staging
pressure. A real loader can momentarily hold its source mapping,
resident destination, and quantization or copy workspace together.
On unified memory those allocations compete for the same pool. Compare
process and driver logs with `MemAvailable` through each load phase.
On September 3 the dummy boot succeeded but loading real weights failed.
In my [September 4 follow-up](https://www.msuiche.com/posts/inkling-on-two-dgx-sparks-the-only-vllm-lane-and-the-two-walls-behind-it/)
I reduced staging pressure and got real generation on the same hardware
family. That was a new engineering result, not evidence
the earlier bootstrap had succeeded. [Chapter 14](../../part-03-model-families/14-inkling-hy4/README.md)
compares their code paths and scope.

## Compare the cost of the same operation

For a dense multiply where the same block of weights serves $T$ input
rows, a simplifying estimate of its arithmetic intensity scales with $T$:
the work grows in proportion to the rows while a shared matrix tile can
be reused. Prefill can have many rows and is often limited by compute or
large attention operations. Decode at low concurrency has fewer reusable
rows and can be limited by reading weights and the growing attention cache.
At higher concurrency, reuse, expert distribution, request lengths and
collective overhead move the boundary. A split prefill or a verifier with
several target positions per request changes the mix again. An engine
can also have a host scheduling bottleneck before any GPU is full.
[FlashAttention](https://arxiv.org/abs/2205.14135) addresses how much
data attention moves between levels of GPU memory;
[PagedAttention](https://arxiv.org/abs/2309.06180) addresses how the
server allocates and shares KV blocks across requests. Neither tells
you which cost dominated a particular run.

Start a performance comparison with prefill tokens and cache occupancy,
then distinguish time to first token, inter-token latency, and
end-to-end completed tokens per second. Measure the same request lengths
and accepted output workload before comparing a fast arm with a cap-hit
arm. [Chapter 27](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#a-trace-that-appeared-to-find-a-slow-kernel)
shows why a longer wall time did not establish a slow fold. Mark the GPU
kernel or request queue whose timing supports the diagnosis. Reintroducing
an intermediate that the compiler kept on-chip can increase traffic and
cost; a passive observer in eager mode is not automatically a passive
observer of a fused production path.

### Where the missing requests went

Your server generates 2.2% fewer tokens per second. Should you budget
for 2.2% fewer requests per minute? Only if a request still costs the
same number of tokens on average.

For the queue test, [Herlon Aguiar](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/)
let Muse Glimmer decide when to stop, subject to each request’s token
limit. He sent **15,396 requests** through a 32-slot queue with steering
disabled and the same set with GLP v3 enabled, interleaving temperatures
0 and 1 across all 18 workloads.

With GLP off, the server generated 21,498,520 tokens in 11,747.21
seconds. With GLP on, it generated 22,573,710 in 12,608.82 seconds.
Those are [totals over timed blocks](https://weightle.ss/blog/what-glp-costs-on-one-rtx-5090/results.json),
excluding warmup and engine changes. Count every request in the mean
reply length, including those that hit the token limit.

![With GLP v3 enabled, the server generated 2.17% fewer tokens per second, 5.00% more tokens per reply and completed 6.83% fewer requests per minute.](figures/muse-throughput.svg)

*Figure 31.1. Aguiar's 32-slot queue. Read the first two rows as a
division: the server produced tokens more slowly and each request used
more of them on average.*

$$
\text{requests/min} =
60 \times \frac{\text{generated tokens/s}}{\text{generated tokens/request}}.
$$

Divide the two on/off ratios: $0.97826 / 1.05001 \approx 0.93167$.
That accounts for the whole **6.83%** drop from 78.64 to 73.26 requests
per minute. No requests went missing. The same count took another
14 minutes and 22 seconds of measured time.

Would you have spotted the extra work by reading the visible answers?
Of the 1,075,190 additional generated tokens, 1,034,597 (96.2%) came
from the increase in the reasoning-token count. That tells you where
the tokens were counted, not why generation ran longer or how much
time the projection kernel took. For a comparison that holds output
length fixed, see [Chapter 9](../../part-02-control-geometry/09-weight-edits-lora-quantization/README.md#the-runtime-cost-of-activation-space-programming).
Before applying the queue result to a different prompt mix, see how
[the mix changed the sign of the draft acceptance result](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#when-the-workload-changes-the-sign).

### Would a 90-second deadline hold?

Suppose the service promises to finish 95% of requests within 90 seconds.
Sort the elapsed times of the individual requests from shortest to longest.
The median describes the middle of that list. The 95th percentile, or
**P95**, is the time near the start of the slowest 5%. Aguiar’s
[pooled measurements](data/muse-throughput.json)
interpolate between adjacent observations.

| End-to-end latency, 15,396 requests per setting | GLP off | GLP on |
|---|---:|---:|
| Median | 16.13 s | 17.65 s |
| P95 | 87.49 s | 93.82 s |

Both medians leave more than a minute to spare. Only the first P95
meets our hypothetical target. The questions near that percentile can
differ between runs. To find out who waited longer, match requests by
question and sampling setting before subtracting times. Averaging the
P95s of individual workloads cannot recover the P95 of the combined queue.

Consider what happens when all 32 slots are occupied. An answer that
runs longer keeps a slot busy. With a steady stream of new arrivals,
the next person may spend that extra time waiting for admission,
before the model sees a single token. This experiment refilled free
slots; it did not measure the backlog at a fixed arrival rate. To
diagnose a slow interactive service, timestamp arrival, admission,
first token and last token separately. [Chapter 3](../../part-01-foundations/03-measurement-without-distortion/README.md#which-tokens-did-the-clock-count)
shows which of those intervals a decode benchmark leaves out.

## Reproduce the arm the operator can actually run

| What passed | Additional question to ask |
|---|---|
| Artifact parses | Which fields did the loader honor, and did it select the intended checkpoint and device path? |
| Engine starts | Does inference reach the same producer and consumer under warm graph replay? |
| First-token logits match | Does a long prefix or later branch change state? Does termination follow the same rules? |
| Scalar control matches | Is the no-op matched in the same process, and do mixed requests preserve isolation? |
| Behavior passes a singleton gate | Does the same arm still pass with the intended context, speculative path and concurrency? |

A receipt joining those facts identifies a tested lane rather than an entire
model family. Keep negative runs by phase: registration, loading, warmup,
first decode, first tool result, or long-context drain. Roll back through the
last verified lane when a later phase changes, and protect stateful caches
against mixing configurations. A clean engine startup is one breakpoint
in the investigation, not the answer to it.

[Previous: instrumentation faults](../30-when-instrumentation-lies/README.md) ·
[Next: artifact bytes](../../part-06-formats-integration-runbooks/32-gguf-model-artifacts/README.md) · [Contents](../../README.md)
