# Appendix B. GLP Compatibility Matrix

Can vLLM use a rank-two GLP v2 file? The shared Weightless reader can
return both rows. The generic serving core has **one slot per layer**
and refuses the file. The Muse patch has two slots, but refuses a
per-layer multiplier. All three answers matter if you intend to move
the file.

## Version means two different things

GLP v1–v4 use the [GGUF v3 container](https://github.com/ggml-org/ggml/blob/57e2c2ca2a7cae756b1c4dfafa0cdfef9051d234/docs/gguf.md#file-structure).
The header tells you how to read the bytes. `glp.spec_version` tells
you what to do with them. `general.version` can identify a particular
build of the artifact. Here is what changed in the [GLP specification][spec].

| GLP | First defined | Example of a wrong result |
|---|---|---|
| v1 | `add` or `project`, one direction, named hook | Adding a constant in place of subtracting a component |
| v2 | Rank-k basis and two kinds of multiplier | Applying only row zero of a two-row basis |
| v3 | `hc_fold_pre_engram`, mean over copies, paired attention writer | Losing the final write when the loop exits |
| v4 | Explicit stream convention, ReLU, separate read probes and biases | Clamping each copy before taking the mean |

A legacy control vector without `glp.mode` means `add`. A project-only
reader must refuse it. To see why, take input `(2,3)`, direction `(1,0)`
and strength one. Addition gives `(3,3)`; projection gives `(0,3)`.
No shape check will catch the substitution.

## Runtime feature matrix

### Feature key

Read across **one path**. A reader row describes the file it can
interpret. An adapter row describes the operation it can place on the
named model. An experiment covers only the stated build and input.
The [December 16, 2026 inventory][published-matrix] dates the source
matrix. I list later adapter checks under their own revisions. Neither
date fixes the version installed on your machine. [Chapter 33][format]
follows the operands and [Chapter 34][runtime] follows the request.

| Key | Evidence |
|---|---|
| `I` | Implemented in the cited source. |
| `E` | Exercised in the cited experiment, within the scope given below. |
| `E op` | A reported experiment exercised an operation. Reading a final-spec file remains unverified. |
| `X` | Unsupported on this path. Some older loaders let the file through. |
| `?` | Unknown. The available evidence does not settle it. |
| `-` | Inapplicable at this boundary. |

A positive cell covers **a subset**. Check the hook, rank, scales and
streams together. Refuse a required feature marked `X` or `?`, an unknown
version or mode, or an unverified combination. If a loader ignores a
field that changes the computation, reject the file before it reaches
that loader.

### Versions and operations

`Add` and `Proj` mean `glp.mode=add` and `glp.mode=project`.
For a reader they mean recognition of that mode. For an adapter they
mean an actual add or projection. Here and below, **Spark** means the
spark-ds41f patch, and **Muse** means Aguiar's `c97bc01` patch.

| Reader or helper | v1 | v2 | v3 | v4 | Add | Proj |
|---|---|---|---|---|---|---|
| [Shared Python][shared] | I | I | I | X | X | I |
| [Rust, Ch. 33][rust-old] | I | I | I | X | X | I |
| [Rust SDK][rust] / [Python][python] | I | I | I | X | X | I |
| [hf2q][hf2q-reader] | I | X | X | X | I | I |
| [Rank-one inspector][inspector] | I | X | X | X | X | I |
| [Captain Vector validator][captain] | I | I | I | X | I | I |

The shared Python reader returns the metadata with the basis. The SDK
can also calculate effective strengths and map a producer to a fold.
Neither function attaches a hook. The hf2q reader recognizes both
modes; its family binding still has to accept the site. The inspector's
`load_directions()` checks only a **minimum** version. Extracting floats
from a newer file gives no assurance it understood the extra fields.

| Application path | v1 | v2 | v3 | v4 | Add | Proj |
|---|---|---|---|---|---|---|
| [Transformers eager][hf-apply] | I | I | X | X | X | I |
| [vLLM plugin][vllm-plugin] | I | I | I | X | X | I |
| [SGLang plugin][sglang-plugin] | I | I | I | X | X | I |
| [Muse][muse] | I | I | E | I | X | E |
| [NemoChonk read][nemo] | X | X | E | X | X | E |
| [Inkling 2 Small][inkling] | X | X | E | X | X | E |
| [Splash][splash-docs] | I | I | I | X | X | I |
| [MLX Serve][mlx-reader] | I | I | X | X | X | E |
| [llama.cpp fork][llama-fork] | I | X | X | X | I | I |
| [WASM binding][wasm] | I | X | X | X | X | I |
| [DS4 PR 970][ds4-pr] | I | X | X | X | X | I |
| [DS4 extended][native] | I | X | X | X | X | I |
| [Spark PR 738][spark-pr] | E | X | E | X | X | E |
| [TensorFold 1017][tf] | X | X | I | X | X | E |
| [Basalt PR 2912][basalt] | E | X | X | X | E | E |
| [Hyperflare recipe][hyper] | X | X | I | X | X | I |
| [ExLlamaV3][v4-report] | ? | ? | ? | E op | ? | E |
| [UnbiasedStrata][v4-report] | ? | ? | ? | E op | ? | E |
| [nanoattention][v4-report] | ? | ? | ? | E op | ? | E |

**Which v4?** For those last three rows, I can point to a reported
calculation. Acceptance of a file under the [merged December 15
rules](https://github.com/msuiche/weightless/pull/38) remains unknown.
For Muse, `I` covers a restricted reader: `single`, no separate probes
or biases, no ReLU. The cited RTX 5090 experiment used **v3**. The
[H100 v4 experiment](../d-artifact-result-catalog/README.md#d8-muse-glimmer)
used another implementation and its candidate failed the quality test.
A successful arithmetic check, a conforming loader and a served
request each require their own evidence.
The [ONNX export][native] embeds the projection in the graph. All four
file versions are inapplicable to that export.

**Which v3?** The [vLLM V4.1 adapter][vllm-fold] and SGLang's DeepSeek
V4.1 adapter implement the mean fold and companion. DeepSeek V4 uses
the pending FFN write. A v3 file can also name an ordinary residual.
[The Muse study][muse-study] used one 6,656-wide row per layer on
4–51, after both skip additions. [NemoChonk][nemo-study] used three
rows per layer on 10–36, on learned reads before RMSNorm.
[Inkling 2 Small][inkling-study] used a dedicated `attn_res_mlp_input`
hook on 1–47. These three experiments exercise different consumers.

**Which residual?** Transformers attaches eager post-layer hooks.
The llama.cpp fork implements v1-style semantics without enforcing the
version field. Its common loader accepts both modes. The WASM demo
chooses its operation from a strength control; it offers no general
additive file interface. Stock legacy llama.cpp control vectors are
additive. DS4 PR 970 projects the attention or FFN write **before**
the fold. The extended DS4 path in Chapter 34 also projects each
post-fold copy separately. That changes differences between copies.

### Basis, multipliers and layer zero

**Key:** `I` implemented · `E` exercised · `X` unsupported · `?` unknown.

`k` means more than one direction per layer. A number after the
evidence key limits the claim to that rank or range. `Dir` and `Layer`
mean `glp.dir_scales` and `glp.layer_scales`. For layer `L`, row `j`,
multiply the resolved base strength by `Dir[j]` and `Layer[L]`;
each missing multiplier is one. `L0` asks whether the path supports
`direction.0` at the **post-layer residual**. A path restricted to
another site cannot take that row.

| Path | k | Dir | Layer | L0 |
|---|---|---|---|---|
| Shared Python reader | I | I | I | X |
| Rust, Ch. 33 | I | I | I | X |
| Rust SDK / Python | I | I | I | X |
| hf2q reader | X | X | X | X |
| Rank-one inspector | X | X | X | X |
| Captain Vector validator | I | I | I | X |
| Transformers eager | I | I | I | I |
| vLLM plugin | X | X | X | X |
| SGLang plugin | X | X | X | X |
| Muse | I 2 | I | X | X |
| NemoChonk read | E 3 | I | I | X |
| Inkling 2 Small | X | X | X | X |
| Splash | I | I | I | I |
| MLX Serve | X | X | X | I |
| llama.cpp fork | X | X | X | I |
| WASM binding | X | X | X | I |
| DS4 PR 970 | X | X | X | X |
| DS4 extended | X | X | X | X |
| Spark PR 738 | X | X | X | X |
| TensorFold 1017 | X | X | X | X |
| Basalt PR 2912 | X | X | X | X |
| Hyperflare recipe | I 2–3 | I | I | X |
| ExLlamaV3 | ? | ? | ? | ? |
| UnbiasedStrata | E 2 | ? | ? | ? |
| nanoattention | E 2 | ? | ? | ? |

The shared reader admits the two scale fields on v2 and v3 and passes
them through. The [serving core][core] rejects **either** field, even at
rank one. Muse accepts rank one on v1, and ranks one and two with
direction scales on v2–v4. The NemoChonk patch loads effective strengths
into a layer-by-row buffer and also multiplies by a runtime scalar.
Check that the file default enters the product only once. The reported
rank-three run does not test arbitrary multipliers.

A reader's version ceiling and a hook's physical reach are separate
checks. For example, the Transformers apply tool indexes `layers[i]`
directly, including zero. The separate Captain Vector validator at the
same pin rejects zero. In the llama.cpp fork, the two offsets for
`N >= 1` are both `(N-1) * width`, so the [adapter][llama-apply]
reads `direction.N` at layer `N`. Layer zero travels in a separate
trailing slot. [MLX Serve][mlx-apply] indexes a per-layer array directly.
The [merged MLX Serve PR](https://github.com/ddalcu/mlx-serve/pull/1700)
reports a synthetic vector on a Qwen4-35B-A3B pack on M5 Max. Enabling
the projection changed log probabilities. At zero, tokens and log
probabilities matched stock. That check leaves layer-zero execution
and coverage of both accepted versions open.

### Streams, probes, biases and ReLU

**Specification.** v4 can describe a one-sided edit, separate read
and write axes, and several stream reductions. For a read probe `w`, bias `b`
and write direction `v`, compute `w·h - b`, apply the clamp, then
scale and write along `v`. Without a probe, use `v` for the read.
Without a bias, use zero. A bias can move the threshold even when
both axes are identical. [Chapter 33][oblique] works through the numbers.

The columns below refer to **v4** conventions: `S` = `single` (stream
zero only), `M` = `mean` (one read, broadcast the update), `P` =
`per_stream` (independent reads), `C` = `concat` (one stream-major
flattened read). `W` means `probe.*`, `B` means `glp.layer_biases`.
For every path marked `X` under v4 above, **all seven columns are X**.
A fixed reduction in an older kernel cannot interpret a v4 declaration.

| Path | S | M | P | C | W | B | ReLU |
|---|---|---|---|---|---|---|---|
| Muse | I | X | X | X | X | X | X |
| ExLlamaV3 | E op | E op | ? | E op | E op | ? | E op |
| UnbiasedStrata | ? | ? | ? | E op | E op | ? | E op |
| nanoattention | ? | ? | ? | E op | E op | ? | E op |

**Implementation and execution.** `I` = source, `X` = unsupported,
`E op` = operation exercised, `?` = unknown. Muse requires `single`
on v4 and forbids the stream field on v3.
Duncan Ogilvie's [December 13 report][v4-report] covers ExLlamaV3 on
Gemma 4 (`single`) and Qwen4 (`concat`). The [clamp comparison][clamp]
also covers Qwen4 `mean`. The report gives two rank-two oblique ReLU
comparisons against NumPy:

| Engine | Fixture | Maximum absolute error |
|---|---|---|
| UnbiasedStrata, CUDA | Flash-Next, layer 36, `4 × 2,560` | `5.41e-8` |
| nanoattention, Metal on M1 Max | Qwen4, `4 × 2,048` | `2.98e-8` |

These are two different inputs. The report predates the
[December 15 merge](https://github.com/msuiche/weightless/pull/38).
It gives no general tolerance or separate test of the final bias
metadata, digest or cache key.

For a legacy v1–v3 hidden-width direction on multiple copies, the
[reader rules][rules] default to `mean`. Historical implementations
vary. Spark v1 projects each copy; Spark v3 projects the mean and
arms the writer. Splash and MLX Serve use a joint wide Qwen4 residual;
Basalt's proposal also recognizes that legacy wide layout. Splash
separately implements the hidden-width v3 fold and companion on Qwen4
and Qwen3.8-Flash-Next. Check the target before converting any of these
files. For v4, require an explicit convention at non-hidden width.
At hidden width on several streams, I would also reject an omitted
convention: `single`, `mean` and `per_stream` all fit.

### Request switching, KV isolation and CUDA graphs

**Key:** `I` implemented · `E` exercised · `X` unsupported · `?` unknown · `-` inapplicable.

`Switch` asks whether two requests can select different strengths or
profiles on one installation. `KV` asks how the engine separates
reusable prefix or session state. `Graph` concerns CUDA graph capture
or replay. A Metal command graph has a different interface. File-only
readers and validators have `-` in all three columns.

| Path | Switch | KV | Graph |
|---|---|---|---|
| Transformers eager | - | - | - |
| vLLM plugin | X | ? | I |
| SGLang plugin, upstream engine | X | ? | E |
| SGLang, custom row binding | I | ? | I |
| Muse | I | I | I |
| NemoChonk read | X | - | E |
| Inkling 2 Small | X | ? | ? |
| Splash | I | I | - |
| MLX Serve | X | I | - |
| llama.cpp fork | ? | ? | ? |
| WASM binding | X | I | - |
| DS4 PR 970 | ? | ? | ? |
| DS4 extended | ? | ? | ? |
| Spark PR 738 | I | ? | I |
| Spark, October dual serving | E | E | ? |
| TensorFold 1017 | X | I | I |
| Basalt PR 2912 | E | I | ? |
| Hyperflare recipe | I | ? | I |
| ExLlamaV3 | ? | ? | ? |
| UnbiasedStrata | ? | ? | ? |
| nanoattention | ? | ? | - |

**Follow the strength.** The generic vLLM plugin has row buffers and
no serving runner to fill them. SGLang's [custom interface][sglang-plugin]
requires a zero server scalar and per-token strengths from the batch.
It permits captured decode and static-width verification, excludes
prefill graphs and leaves the draft stock. The reported RTX 5090 graph
run was a scalar Qwen3.8-27B run. The V4.1 paired fold had CPU checks.
NemoChonk's H200 run used CUDA graphs with prefix caching off.
[The Muse runner][muse-run] rewrites a fixed buffer in place before
replay. The RTX 5090 study compared disabled with enabled, leaving
mixed-strength replay unverified.

**Follow the cache key.** A KV `I` identifies a specific mechanism.
[Splash][splash-kv] mixes the installation and effective F32 strength
into the request salt. [Muse][muse-run] appends a strength rendered
with six significant digits. Two distinct FP32 strengths can collide.
[MLX Serve][mlx-kv] namespaces the SSD tier by launch configuration.
The WASM demo clears memory for a fresh generation. Neither clearing
nor private disk state demonstrates shared-prefix reuse. Bind every
effective input, including probes, biases, reductions, scales, hook
and layer map, or disable reuse. Compare the first continuation for
identical tokens under two settings, cold and then warm in both orders.

**Keep the release with the result.** [October's Spark deployment][dual]
passed mixed-batch and prefix-isolation checks by served name on four
devices. The [later patch][spark-source] pairs v1 with the residual
and v3 with the fold; PR 738 reports checks with both files and GPU
kernel tests. The October cache result belongs to the earlier build.
Release 1209 served checkpoint 1017. The default 1214 recipe omitted
GLP. The [three Flash configurations][flash] have identical bytes;
their serving histories differ.

**Read the proposals separately.** TensorFold's [1017 patch][tf]
fingerprints the startup file and strength for persisted sessions.
It projects the reduced attention write and the folded mean, and
refuses the last producer because its fold is fused into normalization.
The [reported checks][tf-pr] used CPU and synthetic two-rank inputs.
[Basalt PR 2912][basalt] tested joint add and projection kernels,
hashed the installed tables for the disk store and reported 89
bit-identical logit rows at zero. A zero request could still diverge
in a two-slot window with drafting enabled. The PR closed unmerged.
The [Hyperflare development recipe][hyper] has per-request scales,
persistent buffers, a terminal fold and companion. Its replay test
source leaves production-native replay unverified.

### Generators

[Captain Vector and Hademarus][generators] write artifacts. Captain
Vector at `86391601` writes and validates v1–v3, including rank-k.
Hademarus 0.1.0 produced and audited the rank-two v4 candidate in the
[1214 study][capture]. The vLLM server supplied stock captures.
[Chapter 33's audit][audit] found that the file's content digest
covered the writes alone. The pinned v4 rule includes the probes too.
Even with that corrected, a 20,480-wide concatenated row needs an
explicit mapping to the 5,120-wide companion writer. Refuse the plan
until both sites are defined. The [published 1214 candidate](../d-artifact-result-catalog/README.md#d5-which-1214-file-ran)
has no production execution or behavioral certification. The separate
custom v4 implementation failed its loaded-zero control.

## Migrate an artifact with a benign sentinel

**First identify the unit.** For an ordinary decoder of depth `D`,
physical layer IDs run from `0` through
`D-1`. The inclusive span `a..b` occupies `b-a+1` slots. Count the
distinct layer IDs in the tensor names to obtain coverage and compare
them with `glp.layer_ids_zero_based` when present. A layout model with
directions at 2 and 4 spans **three slots and two active layers**.
At rank two it carries four direction tensors: `direction.2`,
`direction.2.1`, `direction.4`, `direction.4.1`. Leave the middle
runtime slot inactive. Never serialize a zero vector as a unit row.

**Keep the producer's zero-based ID.** Write `direction.N` for block
`N`. At `residual_stream_post_layer` that means its output.
`direction.0` requires explicit producer opt-in and a consumer that
can edit block 0's output. Reject the whole file at any other hook or
when the target cannot apply zero. Never skip the row or shift the
others to make them fit. [Kimi K3][kimi] illustrates the cost: the
run used 0–92; the later export omitted 0. A reduced export needs
its own evaluation.

At `hc_fold_pre_engram`, the legal producer range is `1..D-1`.
For a forty-block decoder, producer 38 folds at entry to 39 and
producer 39 folds **after** the loop. TensorFold's narrower range is
1–38. Verify the companion writer independently: the Weightless V4.1
wrapper selects row `k+1` at attention module `k`, while the Spark
patch indexes the writer by `k`.

**Historical exception: visit ordinals.** The [Nanbeige, Ouro and
Inkling 2 Mini exports](../d-artifact-result-catalog/README.md#read-the-labels-before-counting-layers)
counted visits from **one**. Resolve the ordinal to a zero-based
execution ID first. Then use the model schedule to find the physical
block. Here are two visits to the same weights on [Ouro](../../part-03-model-families/15-looped-transformers/README.md#the-same-breakpoint-fires-again):

| File name | Execution ID | Pass from zero | Physical block |
|---|---:|---:|---:|
| `direction.10` | 9 | 0 | 9 |
| `direction.58` | 57 | 1 | 9 |

Even `glp.layer_ids_zero_based` carried one-based ordinals in the
historical Ouro export. The ordinary post-layer rule would instead
take `direction.10` to physical block 10. If I can't identify the
exporter's convention and the receiver's visit dispatch, I reject
the migration. Renumbering both rows to `direction.9` would collapse
two distinct writes. A reader that operates only on physical IDs
cannot express this schedule.

Finally, follow a synthetic row to the [first consumer][hooks]. Run
it at one site, disable the operation and compare with a fresh, never
armed instance. Repeat on prefill, decode and the graph or draft path
in use. [Chapter 33's toy][toy] changes the layer list while keeping
the tensor bytes intact: validation fails before execution. A file
that passes that check still needs [evidence of the actual run](../d-artifact-result-catalog/README.md).

[Format chapter][format] · [Runtime chapter][runtime] ·
[Hook sites](../../part-02-control-geometry/07-hook-sites/README.md) ·
[Contents](../../README.md)

[spec]: https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md#version-history
[rules]: https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md#reader-conformance
[clamp]: https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md#half-space-clamping-spec_version-4
[format]: ../../part-06-formats-integration-runbooks/33-glp-file-format/README.md
[oblique]: ../../part-06-formats-integration-runbooks/33-glp-file-format/README.md#v4-the-reader-and-writer-can-point-in-different-directions
[generators]: ../../part-06-formats-integration-runbooks/33-glp-file-format/README.md#who-writes-a-glp-file
[audit]: ../../part-06-formats-integration-runbooks/33-glp-file-format/README.md#two-auditors-one-file
[toy]: ../../part-06-formats-integration-runbooks/33-glp-file-format/code/glp_record_toy.py
[runtime]: ../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md
[native]: ../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#345-ds4-llamacpp-webassembly-and-onnx
[hyper]: ../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#344-hyperflare-and-compressed-kv
[dual]: ../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#two-names-on-one-spark-deployment
[flash]: ../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#three-flash-releases-five-source-snapshots
[capture]: ../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#the-server-that-could-only-observe
[muse-run]: ../../part-06-formats-integration-runbooks/34-runtime-integrations/README.md#two-requests-for-the-same-muse-prefix
[muse-study]: ../../part-03-model-families/22-muse-glimmer/README.md#224-a-second-reader-on-one-rtx-5090
[nemo-study]: ../../part-03-model-families/21-nemochonk/README.md#212-trace-mixer-and-shortcut-reads-before-normalization
[inkling-study]: ../../part-03-model-families/14-inkling-hy4/README.md#inkling-2-small
[kimi]: ../../part-03-model-families/19-kimi-k3/README.md#when-the-distributed-engine-stops-making-progress
[hooks]: ../a-architecture-reference/README.md#a6-model-hook-points
[shared]: https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/plugins/vllm/weightless_steer/container.py#L152-L198
[core]: https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/plugins/vllm/weightless_steer/core.py#L103-L128
[vllm-fold]: https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/plugins/vllm/weightless_steer/archs/dsv41.py
[rust-old]: https://github.com/msuiche/weightless/blob/e6631e3c1fe5cccbb294fb0d43947ad54534f145/weightless-glp-rs/src/lib.rs
[rust]: https://github.com/msuiche/weightless/blob/4d3ff2216c83cd5fb1aece33a50ed742fcb1417c/sdk/rust/weightless-glp/src/lib.rs
[python]: https://github.com/msuiche/weightless/blob/4d3ff2216c83cd5fb1aece33a50ed742fcb1417c/sdk/python/weightless-glp/README.md
[inspector]: https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/read_glp.py#L85-L115
[captain]: https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/tools/captain-vector/captain_vector.py#L988-L1157
[muse]: https://github.com/ZeroHopsAI/Muse-Glimmer-1.5-30B-NVFP4-RTX-5090/blob/c97bc016e53fffdc1550801ce43fba045e2eff18/image/muse_glp.py#L190-L386
[nemo]: https://github.com/msuiche/weightless/tree/0a86fcf9b29484c726f3b4eea37422cce65ca645/sdk/examples/nemochonk
[inkling]: https://github.com/msuiche/weightless/blob/0a86fcf9b29484c726f3b4eea37422cce65ca645/sdk/examples/inkling2-small/apply_inkling2_steering.py#L32-L100
[splash-kv]: https://github.com/msuiche/splash/blob/832cacbb613bab47ff701c52ee98631b03f109dd/runtime/engine/NativeRuntime.cpp#L232-L271
[mlx-apply]: https://github.com/ddalcu/mlx-serve/blob/35019141c536556fb87dd2fc0f629fba5cd22d01/src/plugins/qwen4_exp/glp.zig
[mlx-kv]: https://github.com/ddalcu/mlx-serve/blob/35019141c536556fb87dd2fc0f629fba5cd22d01/src/sdk/weights/glp.zig#L305-L325
[llama-apply]: https://github.com/msuiche/llama-wasm-glp/blob/97e0b4978c8f7572a407fc29ba22456616ff7d36/src/llama-adapter.cpp#L155-L168
[wasm]: https://github.com/msuiche/llama-wasm-glp/blob/8efe83c732b904366d43dd7ce304845d73017ee0/tools/glp-wasm/glp_wasm_main.cpp
[spark-source]: https://github.com/christopherowen/spark-ds41f/blob/13d555749740838f56b64a5b881e9f5784723784/experiments/2026-10-31-glp-specv3-fold-steering/0001-dsv41-glp-specv3-fold-steering.patch
[tf]: https://github.com/msuiche/DeepSeek-V4.1-Flash-1017-Dual-Spark/blob/3aa6c88a8a0c63eeefc1e80ecaf6df9ea28286ce/patches/tensorfold-glp.patch
[tf-pr]: https://github.com/x00byte/DeepSeek-V4.1-Flash-1017-Dual-Spark/pull/1
[basalt]: https://github.com/jesdga95/basalt/pull/2912
[published-matrix]: https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md#compatibility-matrix
[hf-apply]: https://github.com/msuiche/weightless/blob/8639160180e6dc3a758c27f8262ddf23822af378/tools/captain-vector/apply_transformers.py
[vllm-plugin]: https://github.com/msuiche/weightless/tree/8639160180e6dc3a758c27f8262ddf23822af378/plugins/vllm
[sglang-plugin]: https://github.com/msuiche/weightless/tree/8639160180e6dc3a758c27f8262ddf23822af378/plugins/sglang
[splash-docs]: https://github.com/msuiche/splash/blob/832cacbb613bab47ff701c52ee98631b03f109dd/docs/server.md#glp-steering
[mlx-reader]: https://github.com/ddalcu/mlx-serve/blob/35019141c536556fb87dd2fc0f629fba5cd22d01/src/sdk/weights/glp.zig#L67-L108
[llama-fork]: https://github.com/msuiche/llama-wasm-glp/blob/97e0b4978c8f7572a407fc29ba22456616ff7d36/common/common.cpp#L2028-L2060
[ds4-pr]: https://github.com/antirez/ds4/pull/970
[spark-pr]: https://github.com/christopherowen/spark-ds41f/pull/738
[hf2q-reader]: https://github.com/robertelee78/hf2q/blob/ad6b040dde14a19ff158eb5994364b08d6696672/src/inference/glp/reader.rs#L398-L506
[v4-report]: https://github.com/msuiche/weightless/pull/35#issuecomment-7682150156
