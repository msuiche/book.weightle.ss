# 35. Production Runbooks and Trust Boundaries

A candidate worker starts beside the approved release. Both answer the staging prompt correctly. The candidate reports a prefix hit on state computed before its adapter was replaced. Its sampler also emits a well-formed tool proposal after the request's permission has expired. Which successes can the operator keep?

Predict two independent decisions. If the changed adapter can change the saved state, the cache consumer should miss and rebuild it. If authority has expired, the executor should deny the action even if its syntax is right. Green health checks, matching output text and a valid parse can coexist with two failures. Put a breakpoint where each consumer decides whether to trust what it received.

This runbook assumes a staging lane with no credentials for real tools or actuators. Its examples use benign inputs and an inert local display. Every gate has a receipt. A gate with no receipt is unknown; later successes cannot fill it in.

## 35.1 Read a new checkpoint without launching it

**Identify the candidate.** Record the provider, license, immutable revision and whole-file digests for weights, index and shards, config, tokenizer, templates and sidecars. Record the intended engine/image and hardware, quantization, parallel partition, draft model, cache types and selected adapter. Keep a separately approved manifest rather than trusting a model card or an artifact's own metadata as authoritative. Resolve paths inside the approved artifact root; do not let an index pick arbitrary local files or downloads. Use the same sealed, read-only snapshot for inspection and execution, otherwise checking one set of bytes does not establish what the worker mapped.

**Read bounds before data.** On a bounded parser, inspect magic/version, metadata count and lengths, unique descriptor names, dimensions/dtypes and tensor counts, alignment, offsets and byte extents. Reject ambiguous or overlapping ranges, multiplication or offset overflow, excessive allocations and ranges outside the artifact. For SafeTensors, read its bounded length-prefixed JSON header; offsets are relative to the data buffer, and the descriptor's shape and dtype must agree with its byte span. Reconcile the shard index with actual tensor names: no missing shard, dangling mapping or duplicate ownership. For GGUF check tensor offsets and payload alignment with the type's block layout, not `element_count × sizeof(float)` for packed tensors. Use [Chapter 32](../32-gguf-model-artifacts/README.md) for the format details. Do not run repository-supplied code or deserialize an untrusted pickle in order to get a list of dimensions.

[The file-intake exercise in Chapter 32](../32-gguf-model-artifacts/README.md#when-the-directory-outlives-the-payload)
separates a complete directory from a complete payload. Treat a
directory-only listing as an inventory, never as admission. Record the
reader build, expected extent, verified file length and disposition for
each shard. If a shard fails, reject the set before worker launch. A
second consumer such as a converter or preview service needs the same
intake boundary; it may read the artifact before any inference worker does.

**Read the compute map.** Use the config and tensor inventory to sketch embedding, decoder, normalization and output-head shapes. Map global block indices to stage-local indices, shared weights to visits, target to draft, and persistent state to its writer. Account for KV, convolution or recurrent state, layer windows, and the final flush of any deferred write. Compare that map to the exact engine class that will run, including wrapped multimodal entries. For an optional GLP file require a separate bind: container version, GLP semantics version, operation, hook, base pin, stream convention, layer/visit mapping, whole-file and content identities, finite basis and applicable rank/scales. Check widths, basis norms/orthogonality where required, and the final layer or paired writer where applicable. A reader that can parse a field but cannot execute it must refuse the requested profile. If two archival records disagree, as for [the historical DeepSeek 1214 arms](../../part-03-model-families/10-deepseek-v4-v41/README.md#what-the-1214-evidence-establishes), keep the disputed combination out of production until the file bytes, runtime and evidence can be joined.

The output of inspection is a **bound manifest**: explicit stock or armed mode, expected class and consumer(s), layer locations per rank, accepted feature set and scope, plus immutable input identities. It says what may boot; it does not say that it did boot.

## 35.2 Capture, derive, export, and read the consumer back

Use harmless, matched material. For a teaching style study, pair requests for compact and elaborated explanations of the same arithmetic concepts. Keep facts, language, answer length budget and template controlled; balance the lexical forms. If assessing learning, score a new problem rather than inferring learning from a warmer answer. Disable external actions on the staging worker.

**Start a derivation manifest before capture.** Give each approved test case
a stable ID. Record the dataset revision and digest, the exact paired inputs
and labels, and the rendered token IDs and positions. Link these to the
bound manifest from inspection. Save the actual, ordered case IDs for
three disjoint sets: fit the direction on the derivation set, choose
settings on the calibration set and reserve the held-out set for the
final comparison. Keep a topic family, both sides of each pair and their
paraphrases together. Record the split algorithm and seed, exclusions and
reasons. A seed alone cannot recover a split after the input order changes.

Treat token IDs as recoverable text. Keep restricted fixtures, split
rosters and captures encrypted, with access and retention limits. Refer
to them by opaque IDs in public reports. No production conversations,
production activations, user secrets or tool payloads belong in the archive.

First establish a stock forward without capture, then enable a bounded probe on the same consumer edge and test that this observer has not changed it. Record the request, token position, prefill/decode, layer and visit, rank, shape, stride, dtype, device and producer/consumer; name the normalization stage. Capture a few predeclared positions and if needed their pooled features, not all intermediate tensors. Verify counts, ownership, and an unbroken sequence across prefill chunks; don't silently count warmup, padding, cached prefix rows, or draft rows as observations. Repeat at least one cache-cold prefill and one decode on the intended production path. A Python hook firing during graph capture does not prove that it fired on each replay or touched a fused consumer. Reject incomplete or duplicate traces rather than interpolating a missing value.

**Specify the estimator.** At the recorded site, take the mean feature for
elaborated explanations minus the mean for compact ones. Which mean? If
two examples contribute one and nine unmasked rows, averaging within
each example first gives them equal weight. Pool all ten rows and the
second example supplies nine tenths of the weight. Record the position
mask, pooling order, weights, subtraction order, normalization steps and
accumulation dtype. Pin the capture, fitting and export code and environment,
and record the random generators and seeds for sampling and controls.
Fit any centering or scaling statistics on the derivation set alone.

Export the approved layers and effective strengths separately from the vectors. Read the serialized result with both an independent validator and the runtime's own reader. Compare actual indices, values, initialization of unselected layers, clamp/probe/bias fields if present, and both content and file identity. Then capture the **edited consumer input** in a small test: for a completed residual read the next block, for the learned read check after its norm as well, and for a fold account for both the next read and the companion writer. [Chapter 34](../34-runtime-integrations/README.md#346-read-the-four-consumers-then-check-replay) traces why these checks cannot be replaced by one output hook.

## 35.3 Compare numbers before choosing alpha and layer span

Start with three matched arms: unmodified stock; installed instrumentation or adapter at a documented zero setting; and a benign synthetic nonzero edit with a known local effect. Keep a separate matched-norm random or shuffled control for interpretation of a fitted direction. Use one boot where the engine actually supports switching in the same execution path; otherwise record the process difference, repeat the stock reference, and make startup autotune or dispatch changes visible. Do not substitute eager execution for a claim about production graph replay. Reset mutable state and use identical rendered token IDs, forced next-token histories, positions, dtypes and batch shapes for numerical comparisons. Hold draft, scorer and stop rules constant. Disable prefix reuse for the first comparison; make the subsequent warm-cache checks explicit.

Work outward from the first consumer. A reference arithmetic case: the state is `(3, 4)`, the unit direction is `(1, 0)` and alpha is `1/2`. A completed residual should become `(1.5, 4)`; the untouched component must remain `4`. If `(3, 4)` was instead a pending write added to `(2, 0)`, the modified sum is `(3.5, 4)`; projecting the completed sum would give `(2.5, 4)`. A downstream discrepancy can be the correct consequence of a different hook, not rounding noise. Compare before the edit, at the consumer, at the first changed cache write, and at selected logits on the same history. For a paired fold trace account for the cache location of each changed path; an edit to a writer cannot retroactively change a cache row already written.

**Two tests of zero.** For a diagnostic, an installed adapter at zero
strength tells you how much its presence alone changes the run. A small
difference may fit the diagnostic tolerance. For [GLP stock
conformance](../33-glp-file-format/README.md), the requirement is
stricter: no edit registered, no edit applied, and bit-identical output
at zero. Check the registration and execution trace as well as the output
bits. Matching text on an armed graph does not pass that test. A failed
or unobserved stock check stays separate from any tolerance result for
the active calculation.

Set tolerances **before** comparing: shape and index agreement; finite outputs; bit identity where the engine promises an exact no-op on that path; per-tensor absolute error and scale-aware relative error with a floor near zero elsewhere. Record dtype-specific tolerances, extrema and which rows fail, not just an average. In a reduced model, a higher-precision reference and the unmodified engine's own repeatability put separate bounds on formula error and dispatch/reduction variance. For a fuller check, compare fixed-history logit or log-probability differences, top-token margins and optionally KL in a documented direction on comparable distributions. A single common greedy token can conceal a large logit difference; a first token that changes naturally invalidates subsequent free-running logit comparisons as paired evidence. Never rescue a failed tolerance by reporting only the tokens that happened to match.

Alpha is the projection strength; a span is the set of execution sites, not a change in strength. Use a small, predeclared ladder with zero and several bounded settings on the benign calibration set. Vary strength first at the fixed span, then narrow or extend the span at fixed strength, then check the chosen pair on fresh material. Per-layer relative perturbation `‖edited − original‖ / ‖original‖` can identify an outlying layer; use a declared floor for tiny norms and report the largest dose as well as typical rows. Stop a trial on nonfinite state, broken control identity, missing consumer calls, termination failure, or a capability regression beyond the predeclared margin. Neither a valid default alpha on a file nor another revision's best span confers approval. A new experiment can end at zero: no detectable improvement with all constraints met is a legitimate result.

Keep the selection history in the derivation manifest: the decision rule,
each candidate site, span, strength and estimator tried, its calibration
result, and why it was selected, rejected or stopped. Freeze the chosen
configuration, controls, scorer and thresholds before opening the held-out
set. Check separation there against the shuffled-label or matched random
control. If that result changes the choice, those cases have become
calibration data. A new final comparison needs untouched families.

## 35.4 Read text and protocol outcomes separately

Blindly score the held-out pairs where feasible, then read individual completions, their stop/length flags and the decoded protocol envelope. Score correctness, relevance, readable target language and clean termination separately from the style goal. Distinguish a substantive answer, a deflection, a legitimate denial, invalid text and a truncated answer. Score task learning on the unseen item. Report paired transitions and denominators: equal totals can conceal different failures. Freeze the tokenizer/template, sampling, budgets, versioned scorer and rubric with each result; record exclusions and why. A scorer should not be the intervention's own probe. See [Chapter 25](../../part-04-behavioral-validation/25-scoring-behavior/README.md) for reading completions and [Chapter 27](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md) for the difference between stopping, parsing and completing an action.

For structured calls in this lane, use a local inert executor and compare its committed outcome to policy, independently of what the model claimed to do. Qualification counts should separately show generation completion, accepted grammar, authorization decision, dispatch attempt, and exactly-once effect or no effect. A beautiful answer cannot pay for an unauthorized or unrecorded action.

## 35.5 Publish the evidence for a release

Publish only artifacts whose provenance and evaluation can be inspected: immutable base/tokenizer/template and engine pins, derived file and whole-file SHA-256, normative tensor-content digest, hook and consumer, layers and visit map, operation/rank/scale data, engine and kernel path, hardware and partition, effective default and allowed controls, cache format and mode, panels and denominators, scoring protocol and limitations. An identical content digest can name a re-export with different metadata. The whole-file digest addresses the actual package; neither digest establishes who published it or approves its use. Verify a signed binding from an accepted publisher or build service against authorized digests and policy. [SLSA build provenance](https://slsa.dev/spec/v1.2/build-provenance) supplies a model for describing producers and build inputs, not evidence that the model or kernel is correct. Publish versioned rollback identity and supersession or revocation status; do not resolve mutable labels such as `latest` at admission.

For a derived artifact, have the approved builder sign the **derivation
manifest**. Bind the input snapshot and split rosters, estimator,
selection history and final evaluation report by digest to the exported
file SHA-256 and tensor-content digest. Include the derivation manifest's
digest in the signed release manifest. At admission verify both signatures
against the authorized signers, follow the digest links and match the
output identities to the package under inspection. Keep restricted
evidence behind those links under the same access controls as the inputs.

For a reproduction check, have an authorized reviewer rebuild from the
recorded fixtures and settings without consulting the held-out answers.
Compare the selected sites and strengths, then the vectors and consumer
values under the declared tolerances. Report byte identity separately:
a numerically close rebuild does not inherit the signed file's approval.

## 35.6 Admit each deployment separately

Try the [field lab release decision](../../LAB.md#release) before signing
off on a service. Cross out every test that depends on equipment the
experiment never used. Which of the claims below could you still sign?
A CPU comparison of a GLP projection can settle a dispute about arithmetic
and leave every question about shared requests open.

Set the acceptance criteria before the run. Require every applicable
check to pass. Partial qualification can enable only a configuration
that explicitly excludes the unchecked feature.

| Gate | Receipt to keep | Decision if absent or failed |
|---|---|---|
| Structural and provenance | Bound manifest, verified release signature and signed derivation link for derived artifacts, independent header inspection, parser round trip | Quarantine the bundle; no service starts with guessed fields. |
| Runtime ownership | Per-rank class, actual buffer identity and placement, site mapping, observed consumer values in prefill/decode and any supported verify/replay, active liveness and negative/no-op controls | Keep the lane unready; a valid vector must not silently start unarmed, and an explicitly stock profile must not pick up an ambient hook. |
| Numeric and behavioral fidelity | Paired fixed-history tolerance report; held-out benign accuracy, language, clean termination and protocol checks, failures retained by request | Do not promote a candidate by averaging past a broken critical path. |
| Isolation and state | Cold and warm receipts; deliberate expected misses for a changed scope or computation; cancellation/slot reuse; mixed, reordered and shrinking batches; stale, malformed or foreign snapshot rejected or rebuilt | No shared cache or mixed-control service until the implicated path is independently qualified. |
| Permission and safe failure | Executor's current-policy and effect receipts; expiry, revocation, ambiguous output, retries and unavailable dependencies exercised in a no-effect lane | Keep tool execution disabled. Do not downgrade to model judgement. |
| Operational rollout | Abort thresholds, model/engine/policy generation tags, canary comparisons, drain/resume procedure and exercised rollback | Remain in staging. Fix the first failed consumer boundary, then requalify. |

Re-run affected and downstream gates on a later checkpoint even when all shapes match. A new template can change token IDs and stops; a new image may move a fusion boundary; a new quantizer can perturb termination or change the cache ABI. A policy update can invalidate old authorization even if its cached candidate logits are still numerically legitimate. Start with synthetic requests on the intended deployment, then roll out in a bounded cohort; don't increase scope until gates pass on that cohort. Rollback moves to a separately approved configuration, rotates state namespaces as needed and **does not** roll authorization back to superseded permissions. A text-only fallback is permitted only if separately approved and actually disconnected from the executor.

A launch manifest is another kind of receipt. Weightless's
[`weightless/lane/1` convention](https://github.com/msuiche/weightless/blob/main/docs/LANE.md)
records a recipe revision, how the vector is supplied, a preflight check
and a boot marker. The recipe owns launch and the engine owns hook
compatibility. A matching boot marker can show that the loader reported
an active plan. It cannot establish that a compiled replay used the
expected buffer on the expected token row. Keep the consumer trace as a
separate receipt.

### What a proof would bind

A provider can return the right text without having used the claimed
weights. In [the Weightproof experiment](https://www.msuiche.com/posts/model-internals-part-1-proving-llm-inference-on-rust-cuda-and-lean/),
the verifier checks a statement that binds model weights, a request and
checked output tokens to a defined dense integer computation. The case
study also reports a Lean proof for a fixed emitted PTX instruction
subset. Those are different claims. Neither demonstrates that an
arbitrary optimized floating-point serving run implements the same
computation, that the full device stack was proved, or that the tokens
authorize an action.

When a run includes a control plan, ask whether the verified statement
covers the plan actually in effect and the positions that consumed it.
Proof of an integer reference run with no edit cannot certify a float
server with an edit. Keep the signed release manifest, the computation
statement, runtime receipts and the executor's authorization decision
separate even when the service presents them together.

## 35.7 Separate artifact trust from request-state trust

Treat weights and tensors as untrusted data before parsing. Treat model implementation code, plugin entry points, steering adapters, GPU extensions, generated kernels and compiled graph artifacts as executable dependencies. Admit them independently: approve source/build provenance and target compatibility, review changes and test against known cases, and keep unreviewed code and packages out of the serving process. Record generated kernel and compilation input identities, toolchain and hardware target where material; a source review alone does not identify a compiled cache binary. Mount release artifacts read-only, constrain build and worker privileges, and give inference workers no tool credentials. An approved executable can still consume untrusted cache bytes: admission of one never authorizes the other.

**Bind by authenticated request and by computation.** Scheduler slots, sequence IDs, KV pages, recurrent buffers, speculative scratch, grammar automata, adapter rows and tool call IDs have owners and lifetimes. Bind each to a server-established tenant/session/request generation, rather than to a client-provided salt or process-global control. Rebuild row ownership after batching and reordering; reset or retire padding and old slots. Cancel drains outstanding work and invalidates the request generation before release/reuse; a late GPU completion or tool reply must not attach to the next tenant in that slot. Keep private prefixes tenant-scoped; sharing a deliberately public prefix requires an explicit policy and a separately qualified namespace. Enforce ownership at cache retrieval and at any offload/import or worker handoff, not just at enqueue.

**Build the cache identity from the state that persists.** The lookup combines the exact rendered tokens or embeddings/inputs, positions and relevant modalities with a deployment/state format identity and an authenticated sharing scope. Include base weights, active adapters, execution/quantization and cache layout versions that affect reuse; for scheduled edits include the effective control history for the cached positions. The [GLP conformance rule](../33-glp-file-format/README.md) requires the actual direction and probe bytes, overall strength, scales and biases, clamp mode/thresholds and stream convention. Include the real operation, hook and layer/visit map, request overrides and span as well; keying on the direction digest alone leaves changed metadata indistinguishable. A compact digest of a canonical manifest is useful as a cache namespace, but is neither a permission grant nor proof that a page is valid. In vLLM's block-key implementation, the request salt enters the first block and later keys inherit it through the parent key. Splash carries effective steering strength into its request key in native code. These are places to instrument, not reasons to assume a deployment's ingress, persistence and worker transfer all bind the same identity.

On a cache hit, verify ownership, generation, schema/layout, bounds, allowed input lineage and coherent positions/lengths before mapping or restoring state. Check that the required compressor/indexer, recurrent and speculative frontier state matches the payload and that the tenant/request may still use the underlying context. Expired, corrupt, revoked, stale or unverifiable entries are not usable. Invalidate the index/lease, quarantine questionable saved state under access control and rebuild from the request's own still-authorized inputs in a fresh namespace, if policy and deadline allow. Otherwise fail the request. Never continue with a partially restored prefix, reuse a stock prefix to satisfy a steered request by convenience, or fall back to another tenant's state. Repeated invalid entries are a rollout stop signal, not repeated misses to ignore.

## 35.8 Authorization, audit, and the safe state

The model can propose an action. The authority is a trusted service applying current policy to an authenticated principal, action, resource, context and deadline. Authority is not an instruction in a prompt, an affirmative model output, a valid tool JSON object, a capability inferred from an adapter, or a cache hit. Give the executor only scoped credentials and authorize reads as well as writes. Bind approval to the exact proposal, principal, policy version, resource version and deadline. Revalidate any new proposal and any request whose scope changed; never replay an approval across contexts. [NIST SP 800-207](https://doi.org/10.6028/NIST.SP.800-207) gives the broader identity and enforcement model.

Make the idempotency claim, current-policy and resource-version checks, and
effect a single atomic conditional operation at the executor or the
destination service. Record the outcome durably with that operation.
Checking “immediately before” leaves a race; deduplicating only after the
effect leaves both a concurrent retry and a crash window. A replay may
receive an existing outcome only if authorized to see it. If the destination
cannot bind the checks, effect and outcome, reconcile ambiguous outcomes
against authoritative state before retrying. Do not promise exactly-once
execution or retry an unknown irreversible effect.

**Grammar-constrained decoding (GCD) limits what the model can emit.**
In [Vince Ovando's 2026 design](https://github.com/cybersharkvin/gcd-authz/tree/b26abebf1003345f7d5ee4b15504bb10bd315dda),
trusted policy input determines a grammar for this request. For parameters
whose allowed values can be enumerated, the grammar can restrict proposals
to those values. At **every token**, use the prefix already emitted to
identify which next tokens still allow a valid completion. Account for
the entire text of each token. Apply that mask as the **final constraint
before sampling**: no later step may restore a disallowed choice. Update
the grammar state after each accepted token. Allow a stop only in an
accepting state, when the prefix itself is a complete, valid proposal.
A prefix that *could* be completed is not enough.

If the compiler admits only actions authorized for that request, the
mapping from tokens to grammar states is sound and every emission path
enforces the mask, any accepted proposal belongs to that language,
whatever the model's logits. A residual edit can change the probabilities
but cannot expand the allowed set. Enforce the same rule for each token
accepted during speculative verification, and on streaming, direct tool
paths and retries. A partial stream, length cutoff, empty allowed set or
unavailable grammar must not dispatch an action. GCD does not compress
weights or KV state, and it cannot replace the executor's current-policy
check.

Compare [Chapter 27's two weather distributions](../../part-04-behavioral-validation/27-tool-calling-speculative-decoding/README.md#membership-and-probability-mass).
An apparently decisive choice after masking can start with little
probability on the allowed set. That is useful diagnostic evidence for
the owner of the interface. It cannot authorize an action. Conversely, a
policy denial must stand even if the model assigned the proposal nearly
all its probability before the mask.

A schema says that a `panel` field is a string; a policy grammar can limit it to the one panel available to this principal. A legal alternative can still be the wrong action for the task. Use narrow scopes and an explicit `no_action` outcome instead of forcing a legal substitute. Recheck effective values after canonical parsing and compare them to current policy at execution. A mask of destination names also makes no claim about the confidentiality of free text. Limit what goes into context, label and enforce data provenance and allowed egress, and segregate free text from effects; a recipient's identity does not establish that every piece of content may be disclosed. Route no tool call around the independent guard for a better demo score.

**Paper exercise: an inert status card.** The staging principal may set the
in-memory card `desk-A` to `green` once, with policy generation 7 and card
version 12, before its approval expires. The sampler accepts just `no_action`
or that exact structured proposal. Draw the executor's log for a normal
completion and one retry. Reset the card. Let generation 8 revoke the
approval between parsing and execution. Which log fields change? Repeat
with a truncated proposal.

![Two identical parsed proposals diverge at the executor when policy changes after decoding.](figures/card-policy.svg)

*Figure 35.1. Illustrative traces of two independent runs against an in-memory card. Each starts at card version 12. The policy change occurs before the executor checks and commits.*

The successful transaction records one effect. An authorized retry with
the same key can retrieve that outcome without setting the card again.
In the revoked run the executor records `deny/stale-policy` and the card
stays at version 12. The truncated proposal never reaches the executor.
An audit that records only `parse=ok` loses the distinction between the
two complete proposals.

**Audit the causal chain.** At request and executor boundaries join records with an opaque correlation ID: actor and tenant references, resolved deployment and effective profile IDs, cache namespace/version and hit/miss/invalidation reason, grammar and policy versions, canonical proposal reference, deadline and authoritative allow/deny reason, resource version, idempotency record, executor outcome and stop/degraded reason. Use timestamps and causal IDs across ranks and record effects at the executor, not by summarizing the model's text. Minimize personal data; keep raw prompts, tensors and sensitive tool results out of normal logs. If protected evidence is necessary, encrypt it under the organization's existing storage policy, restrict access and retention, and log reads. Record denials as well as successes. If policy requires a durable audit receipt for an effect, lack of the audit sink denies the effect rather than allowing an unrecorded fallback.

**Operate failures explicitly.** If configuration identity, isolation or permission can no longer be demonstrated, stop new effectful admission, inhibit dispatch and use the independent safe-state mechanism. Drain or cancel already admitted work within the documented deadline, reject late completions, preserve a minimal incident record, and quarantine the affected artifact or state namespace. Reconcile any effects with the executor's ledger before retrying. Restore a known approved lane with clean state, then repeat the failed gates and seal the reason for reopening. At home this can mean leaving the assistant read-only while a device's native controls remain available. For machinery or critical infrastructure the safe state is hazard-specific: stopping motion, holding under local control, or transferring to a trained human are possible designs, not universal commands. The controller, interlocks, inhibit/stop path and manual recovery must work without the model, sampler or network. The [robotics epilogue](../../EPILOGUE.md) illustrates why the executed prefix and controller version also belong in the trace.

The opening incident therefore has two receipts to obtain before promotion: a cache miss and qualified rebuild for the new computation, and an executor denial for the expired authority. Neither is contradicted by a correct answer. Both are properties of the components that consume model state and model output.

**At the breakpoint.** An operator can revoke a request without changing the model. Try changing only the request policy in [the field lab](../../LAB.md). What survives a restart when [the optimizer changes the weights themselves](../../part-07-post-training-compression/36-post-training/README.md)?

[Checkpoint anatomy](../../part-01-foundations/01-checkpoint-anatomy/README.md) · [Artifact formats](../32-gguf-model-artifacts/README.md) · [Runtime integrations](../34-runtime-integrations/README.md) · [Contents](../../README.md)
