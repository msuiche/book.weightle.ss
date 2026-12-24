# Appendix B. GLP Compatibility Matrix

Start with the consumer. A file opens as GGUF and its vectors have the right
width, yet the runtime reports an unsupported version. That failure is
preferable to accepting the file and treating its vector as a constant
addition. Metadata describes an operation on a particular live value.
The container alone cannot guarantee that value exists.

## Version means two different things

GLP v1–v4 use the [GGUF v3 container](https://github.com/ggml-org/ggml/blob/57e2c2ca2a7cae756b1c4dfafa0cdfef9051d234/docs/gguf.md#file-structure).
In the [normative GLP specification](https://weightle.ss/spec/),
`glp.spec_version` identifies the *apply contract*, while the binary container
version identifies how to read lengths, types and offsets. `general.version`
can identify an artifact build and is neither of those values. The table
gives the version at which a feature was defined; don't infer that every
reader implementing a later version implements every combination.

| GLP contract | Introduced operation or site | Reader checks that matter |
|---|---|---|
| v1 | Additive or projective operations, original single-direction convention, explicit hook | Missing mode in a legacy control vector means additive; unknown explicit mode is fatal. Confirm actual physical site and tensor width. |
| v2 | Multi-direction basis and per-layer/per-direction strength multipliers | Basis slots, shapes, unit norms, orthogonality, supported scale fields and effective strength. A first-row-only controller cannot claim parity. |
| v3 | Multi-copy post-fold, pre-Engram contract with companion attention writer | Contraction/mean convention, correct producer mapping, terminal flush, companion and downstream tap coverage on the intended branch. |
| v4 | Half-space clamp, stream conventions, oblique projection with read probes and biases | Width and stream layout, orientation, direction/probe parity and applicable norms or biorthogonality, exact required bias shape, effective cache identity. |

A symmetric projection and an additive edit are different operations even
if each uses one unit vector. With a half-space clamp, a sign reversal
changes which side of the hyperplane is affected. For oblique projection,
normalizing the separate read vector would generally change its gain and
violate the declared relation with the write basis. Compare [Chapter 4's
worked example](../../part-01-foundations/04-direction-as-object/README.md)
and [Chapter 33](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md).

On a multi-stream model, the legacy `mean` default for a hidden-width
direction applies to v1–v3. For a hidden-width v4 file that omits the
convention, [Chapter 33](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md#v4-decide-the-half-space-then-decide-the-streams)
recommends rejecting the ambiguity instead of guessing from shape.

## Runtime feature matrix

Use the row for the exact implementation you run. The
[December 16, 2026 spec snapshot][published-matrix] lists implementations.
A reader can accept a version that the serving path cannot apply. For
example, the generic vLLM controller has one direction slot per layer;
parsing a two-row basis does not give it a second slot. The
[dedicated NemoChonk adapter](../../part-03-model-families/21-nemochonk/README.md#212-trace-mixer-and-shortcut-reads-before-normalization)
instead edits learned reads before RMSNorm. Its rank-three result does
not extend the generic controller. **One strength** means the path does
not serve the file's per-direction or per-layer strength multipliers.
The [three V4.1 Flash releases](../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#three-flash-releases-five-source-snapshots)
share configuration bytes. An adapter for the family is not a test on
each of the three checkpoints.
**Reported** means the cited experiment exercised the named operation;
installation or conformance on arbitrary v4 files is unverified.

| Runtime and lane | GLP coverage | Rank and scales | Hook, feature and status |
|---|---|---|---|
| [Transformers + Weightless adapter][hf-apply] | v1–v2 | Rank-k and scales in the apply tool | Projects the completed post-layer residual. No v3 fold hook in this adapter. |
| [vLLM + Weightless plugin][vllm-plugin] | Reader v1–v3; rejects v4 | Generic core: rank 1, one strength | Model-specific projective hooks. V4.1 adds the v3 fold and companion writer. Dedicated patches are separate lanes. |
| [Muse vLLM patch, `c97bc01`](../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#two-requests-for-the-same-muse-prefix) | Project only. Reader accepts v1–v3 and restricted v4 `single`. | v1: rank 1. Later: rank 1 or 2, per-direction scales. Request strength override. | Completed post-layer residual. [Reader](https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/blob/c97bc016e53fffdc1550801ce43fba045e2eff18/image/muse_glp.py#L235-L270) rejects per-layer scales, biases, probes and ReLU. The RTX 5090 study exercised v3 only. |
| [SGLang + Weightless plugin][sglang-plugin] | Same v1–v3 reader; rejects v4 | Generic core: rank 1, one strength | Most adapters use the residual, V4 uses the pending FFN writer, and V4.1 can use the v3 fold and companion. |
| [Splash Swift/Metal][splash-docs] | v1–v3; rejects v4 | Rank-k and scales from v2 | Projects the post-layer residual; Qwen3.8-Flash-Next and Qwen4 also implement a mean fold plus companion writer. Model binding can refuse a valid file. |
| [MLX Serve Zig/Metal][mlx-reader] | v1–v2 subset | Rank 1, one strength | Post-layer residual projection in the Qwen4 lane; [merged upstream][mlx-pr]. No v3 fold or v4 in this reader. |
| [llama.cpp / WASM GLP fork][llama-fork] | v1-style; version field not enforced | Rank 1, one strength | Additive or projective post-layer path in this fork. Opening a newer file does not establish that its features ran. Stock legacy control vectors are additive. |
| [DS4 PR #970][ds4-pr] | v1 | Rank 1, one strength | Projects the attention or FFN writer before the fold. The separate post-fold residual hook is outside this proposal. |
| [spark-ds41f][spark-pr] | v1 or v3, per spec matrix | No scale multipliers reported | Residual or paired fold. [1209 served 1017; the default 1214 recipe omits GLP](../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#two-names-on-one-spark-deployment). |
| [TensorFold 1017 proposal](https://github.com/x00byte/DeepSeek-V4.1-Flash-1017-Dual-Spark/pull/1) | 1017-specific patch | Startup scalar; no general version guarantee | Post-reduction writer; CPU and synthetic TP2 checks, not a qualified dual-Spark GPU run. |
| [Basalt PR 2912](https://github.com/jesdga95/basalt/pull/2912) | v1 proposal | Rank 1, one strength | Joint Qwen4 residual; [reported tests and shared-draft limitation](../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#separate-a-submitted-patch-from-a-shipped-feature). Closed without merge at review. |
| [hf2q][hf2q-reader] | v1 | Rank 1 | Native projective reader; model binding checks the hook. No v3 fold in this reader. |
| [Hyperflare DeepSeek V4.1 recipe](../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#344-hyperflare-and-compressed-kv) | v3 fold only in this recipe | Rank 1–3; resolves effective basis strengths | Fold, terminal flush and companion writer in the December 19 development branch. Exported native serving not established there. |
| [ExLlamaV3 CUDA/PyTorch][v4-report] | v4 operations reported | No general rank/scale guarantee | Oblique projection with ReLU in Qwen4 `concat` and Gemma 4 `single` experiments. Upstream release coverage unverified. |
| [UnbiasedStrata CUDA/C++][v4-report] | v4 operations reported | Rank-2 fixture | Oblique ReLU on Flash-Next, layer 36, `4 × 2,560` concatenated. Reported maximum absolute error versus NumPy: `5.41e−8`. |
| [nanoattention Zig/Metal][v4-report] | v4 operations reported | Rank-2 fixture | Oblique ReLU on Qwen4, `4 × 2,048` concatenated, on an M1 Max. Reported maximum absolute error versus NumPy: `2.98e−8`. |

The two NumPy comparisons were reported on December 13, before the
[December 15 v4 merge](https://github.com/msuiche/weightless/pull/38).
They compare one operation on different inputs. Neither maximum is a
general tolerance, a full-model comparison or a test of the merged
metadata, digest and cache rules.

**GLP generators.** [Captain Vector and Hademarus](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md#who-writes-a-glp-file)
both derive and write control vectors. The pinned `captain-vector` writes
and validates v1–v3, including rank-k. Hademarus 0.1.0 generated and
audited the rank-two v4 candidate in the [1214 study](../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#the-server-that-could-only-observe).
The vLLM process supplied stock captures. This adds no v4 serving support
to the vLLM row. See [the digest and companion checks](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md#two-auditors-one-file).

The [Rust reader](https://github.com/msuiche/weightless/blob/4d3ff2216c83cd5fb1aece33a50ed742fcb1417c/sdk/rust/weightless-glp/src/lib.rs)
with its [Python interface](https://github.com/msuiche/weightless/blob/4d3ff2216c83cd5fb1aece33a50ed742fcb1417c/sdk/python/weightless-glp/README.md)
covers v1–v3 file or numerical operations, including
rank-k; it does not install serving hooks. The
[ONNX browser export](../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#345-ds4-llamacpp-webassembly-and-onnx)
embeds the operation in the graph, with no runtime GLP/GGUF loader. Use
[the model hook index](../a-architecture-reference/README.md#a6-model-hook-points)
to check which tensor a listed adapter actually consumes. Neither table
certifies request isolation, cache reuse, graph replay or draft-state
coverage on an untested lane.

## Migrate an artifact with a benign sentinel

Suppose a local layout model uses directions at decoder blocks 2 and 4.
A three-slot reader buffer covers physical blocks 2, 3 and 4, so the middle
row must be a correctly disabled slot, not an accidentally shifted active
row. A filename with endpoints `2–4` does not prove three active rows.
Record the layer ID of the **producer** and the precise consumer. If the
runtime shifts a fold into the next iteration, its execution time changes
while the producer label can remain the same. At a looped layer, physical
ID and execution step are separate. A terminal read may access a valid
but zero row outside the file's active layer set.

Round-trip the metadata and the small control tensor, then instrument one
physical or logical position so a known sentinel changes only the expected
consumer. Repeat with the operation disabled; an extra add/norm round trip
can change floating-point arithmetic despite a nominal zero. Compare
prefill, decode and any fused, quantized or speculative path actually used.
Bind the exact version, scales and consumer contract to the request's cache
identity. Moving a fixed rank-one tensor into another container with new
metadata can leave the tensor digest unchanged and still alter behavior.
In [Chapter 33's two-coordinate example](../../part-06-formats-integration-runbooks/33-glp-file-format/code/glp_record_toy.py)
changing the build date changes the file digest without changing the
operation. Changing the declared layer list leaves the tensor bytes
intact but causes rejection: the names and declared layers disagree.
The example checks file binding, not engine execution. [Appendix D](../d-artifact-result-catalog/README.md)
shows what evidence would tie the file to an actual run.

[Format chapter](../../part-06-formats-integration-runbooks/33-glp-file-format/README.md) ·
[Hook sites](../../part-02-control-geometry/07-hook-sites/README.md) ·
[Contents](../../README.md)

[published-matrix]: https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md#compatibility-matrix
[hf-apply]: https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/tools/captain-vector/apply_transformers.py
[vllm-plugin]: https://github.com/msuiche/weightless/tree/8639160180e6dc3a758c27f8262ddf23822af378/plugins/vllm
[sglang-plugin]: https://github.com/msuiche/weightless/tree/8639160180e6dc3a758c27f8262ddf23822af378/plugins/sglang
[splash-docs]: https://github.com/msuiche/splash/blob/832cacbb613bab47ff701c52ee98631b03f109dd/docs/server.md#glp-steering
[mlx-reader]: https://github.com/ddalcu/mlx-serve/blob/35019141c536556fb87dd2fc0f629fba5cd22d01/src/sdk/weights/glp.zig#L67-L108
[mlx-pr]: https://github.com/ddalcu/mlx-serve/pull/1700
[llama-fork]: https://github.com/msuiche/llama-wasm-glp/blob/97e0b4978c8f7572a407fc29ba22456616ff7d36/common/common.cpp#L2028-L2060
[ds4-pr]: https://github.com/antirez/ds4/pull/970
[spark-pr]: https://github.com/christopherowen/spark-ds41f/pull/738
[hf2q-reader]: https://github.com/robertelee78/hf2q/blob/ad6b040dde14a19ff158eb5994364b08d6696672/src/inference/glp/reader.rs#L410-L468
[v4-report]: https://github.com/msuiche/weightless/pull/35#issuecomment-7682150156
