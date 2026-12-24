# 32. GGUF and Model-Artifact Formats

A tensor inspector reports a single row of two F16 values at offset
zero. You open the file at byte zero and find four bytes spelling
`GGUF`. The byte count is right. Where are the weights?

The inspector measured from the start of the tensor data. You measured
from the start of the file. Set a breakpoint where the loader adds
the tensor’s relative offset to the start of the data section. Then
watch the length check. Change the type tag
to `Q4_0` without changing the shape and the reader should reject
the row before it reads a single weight. Why?

There are three contracts to track: the container finds a byte span; a storage encoding assigns those bytes numerical meaning; a model loader binds the resulting object to an operation. A backend can then repack it again. Keep those boundaries separate in the debugger. Otherwise a correct address can lead to a wrong matrix, or a correct matrix to a wrong kernel.

**Two files on the desk.** One GGUF supplies a model's weights. The other
is a Weightless GLP file. Find a row of 5,120 floats in each. A hex editor
can show you identical bytes in both places. To predict the result of
changing one float, I need to know which loader asked for the row. Will it
take part in a matrix product on every visit, or will a request select it
as an operand for an edit to the product? The offset arithmetic below
works for both. Keep the two readers separate when you get to
[the GLP record](../33-glp-file-format/README.md#walk-one-record-from-bytes-to-the-next-reader).

## Before the tensor directory: GGML, GGMF and GGJT

In this lineage *GGML* names both a tensor library and an old unversioned checkpoint format. The [legacy Llama converter](https://github.com/msuiche/llama-wasm-glp/blob/8efe83c732b904366d43dd7ce304845d73017ee0/convert_llama_ggml_to_gguf.py) sees the literal bytes `lmgg` for GGML, `fmgg` for GGMF and `tjgg` for GGJT. In its `GGMLModel.validate_header`, only the latter two have a separate version word. The converter expects GGMF version 1 or GGJT version 1–3. It then reads seven positional 32-bit Llama hyperparameters, a vocabulary (with scores from GGMF onward) and interleaved tensor records and payloads. `Tensor.load` rounds the payload start to 32 bytes for GGJT; in the older files the payload follows the record directly. The converter rejects earlier quantized formats it cannot translate safely, including selected GGJT v2 Q4 and Q8 encodings that changed in v3. Two formats can agree on a type number and disagree on what its bits mean.

GGUF replaces that fixed hyperparameter list with typed metadata and separates the tensor descriptor directory from the tensor data. This makes it possible to index tensor spans without reading all the payloads. It also makes a collision between an old and a new meaning avoidable: architecture keys can evolve without shifting every following field. The legacy converter still has to understand the old model, recover configuration and tokenizer details when available, and map tensor names. Replacing the magic is not a conversion.

## From `GGUF` to a byte span

The [upstream specification](https://github.com/ggml-org/ggml/blob/57e2c2ca2a7cae756b1c4dfafa0cdfef9051d234/docs/gguf.md#file-structure) defines the wire layout. In version 3 the fixed prefix is 24 bytes:

| File bytes | Field | Width |
|---|---|---:|
| `[0,4)` | Literal bytes `47 47 55 46`, or `GGUF` | 4 |
| `[4,8)` | Container version, `uint32` | 4 |
| `[8,16)` | Tensor count, `uint64` | 8 |
| `[16,24)` | Metadata pair count, `uint64` | 8 |

The integers are ordinarily little-endian. Version 3 also describes big-endian files. The magic remains the same; it is not a byte-order marker. On a little-endian host, the native-endian [C++ parser](https://github.com/ggml-org/ggml/blob/57e2c2ca2a7cae756b1c4dfafa0cdfef9051d234/src/gguf.cpp#L460-L547) sees the big-endian version bytes `00 00 00 03` as `0x03000000` and rejects the mismatch. It rejects obsolete v1 and versions above its compiled ceiling. The [Python reader](https://github.com/ggml-org/llama.cpp/blob/f41b377dfcb2431ee02566d9c1f4337ec80b1ad2/gguf-py/gguf/gguf_reader.py) instead tries the opposite byte order when the native read's low half-word is zero and checks the result against its supported versions. This is a version plausibility check, not an explicit endianness field. A reader that only implements little-endian must reject swapped input before using the counts. One that swaps must do it for the multibyte fields and decode tensor blocks according to their encoding; reversing whole blocks would also permute nibble codes and single-byte fields that need no swap.

The cursor begins the metadata at byte 24. Each record starts with a key (`uint64` byte length, then bytes without a terminator) and a 32-bit type tag. The key is constrained to dotted ASCII segments; string values are UTF-8. The tag selects the value grammar: signed and unsigned integers, floats, a one-byte boolean, a length-prefixed string or an array. An array carries an element type and a `uint64` **element count**, not a byte count. The document describes nested arrays; this C++ path accepts a single array level and rejects an array element type of `ARRAY`. An unfamiliar key in a known wire type can be skipped under the relevant schema. An unfamiliar wire type generally cannot: the next record has no separate offset. A reader should not decide that a type tag means four bytes just because that puts the cursor on plausible text.

`general.architecture` selects the model family. Namespaces such as `llama.*` supply family configuration; `tokenizer.ggml.*` describes tokenizer material. `general.alignment` is a `uint32` with default 32. The document says a multiple of eight; the pinned C++ parser requires a nonzero power of two. Use the intersection, such as 32 or 64, for this reader. The type tags here belong to **metadata**: tag 0 means `UINT8` in a metadata record, while tensor type 0 means `F32`. Compare the two enums in [the header](https://github.com/ggml-org/ggml/blob/57e2c2ca2a7cae756b1c4dfafa0cdfef9051d234/include/gguf.h) and [`ggml.h`](https://github.com/ggml-org/ggml/blob/57e2c2ca2a7cae756b1c4dfafa0cdfef9051d234/include/ggml.h), rather than joining the integers in an inspection report.

Exactly `tensor_count` descriptors follow. Each has a length-prefixed name, `uint32` rank, that many 64-bit extents, a 32-bit `ggml_type` and a `uint64` offset **relative to the tensor data section**. Fields are serialized sequentially, not laid out like a compiler's native struct. With at least one tensor, let $p$ be the cursor after the last descriptor, $A$ the alignment and $o_i$ tensor $i$'s relative offset. For a standalone file:

$$B=p+((A-(p\bmod A))\bmod A),\qquad s_i=B+o_i.$$

$B$ is the file offset of the tensor-data base; $s_i$ is the absolute start of the tensor. GGML puts its fastest-moving extent first (`ne[0]`). For a packed type let $q$ be the number of logical values per block and $b$ its stored byte size. For rank $r\ge1$ with extents $n_0,\ldots,n_{r-1}$, require $n_0\bmod q=0$ and compute the payload length as $(n_0/q)b\prod_{j=1}^{r-1}n_j$. Check divisibility by **row**, not total element count: two rows of width 16 do not make a valid 32-value block row. The ordinary scalar case is $q=1$. Padding is not part of the tensor value. Validate both sums in `[s_i, s_i + length)` against the file size before viewing or mapping bytes.

Return to the two weights. With F16 the row starts at $B+0$ and takes
four bytes. `Q4_0` packs **32 values together** with one shared scale.
A width of two fails the divisibility check. There is no one-byte
`Q4_0` payload for that row. If the row had 32 values, F16 would need
64 bytes and `Q4_0` would need 18: 16 bytes of codes and two of scale.
Changing the type tag cannot convert the payload.

![GGUF directory ends at p; the first payload starts at aligned base B and a later payload begins at B plus its relative offset](figures/32-gguf-offsets.svg)

*Figure 32.1. Why an offset of zero points past the header. The synthetic offsets are the ones used in the exercise; positions in the drawing are not to scale. Layout based on the upstream GGUF specification.*

### Stop on the loader's file-relative address

`gguf_init_from_reader()` checks the magic and counts, builds the key/value table, reads `general.alignment`, then fills `gguf_tensor_info` records. It rejects duplicate keys and tensor names, bounds string and array reads, checks dimension and byte products, and calculates `nb[]`, the byte strides, from the block traits. After rounding the cursor it saves `ctx->offset`. Its offset loop is stricter than merely asking whether each tensor is aligned: it expects zero for the first tensor and each later offset to equal the accumulated **padded** sizes in descriptor order. A well-aligned arbitrary gap can therefore fail this loader. The prose specification also calls for zero padding; seeking over it is not a byte-by-byte check of the padding. A metadata-only call may never read the payload. Do not interpret an inventory dump as a truncation check on the last tensor.

The [llama.cpp model loader](https://github.com/msuiche/llama-wasm-glp/blob/8efe83c732b904366d43dd7ce304845d73017ee0/src/llama-model-loader.h#L30-L56) constructs a `llama_tensor_weight` with a source file index and `offs = gguf_get_data_offset(...) + gguf_get_tensor_offset(...)`, then checks the end against that file's size. This is a useful stop: match the name and type to the expected layer weight, log `offs` and the selected shard, and predict what is handed to the backend. A split GGUF has a separate header and tensor-data base in each shard; the address is not an offset into the concatenated files. In [`load_all_data`](https://github.com/msuiche/llama-wasm-glp/blob/8efe83c732b904366d43dd7ce304845d73017ee0/src/llama-model-loader.cpp) a mapped source address is `mapping->addr() + offs`; depending on the destination buffer the loader can attach that memory or copy it. GGUF alignment is neither an OS page-alignment promise for every tensor nor proof that a GPU will execute directly from a mapped file. File bytes, staging memory and resident weight memory are separate quantities; see [checkpoint anatomy](../../part-01-foundations/01-checkpoint-anatomy/README.md).

### When the directory outlives the payload

I can ask a catalog service to tell me what a model contains without
ever asking it to generate a token. The service must still parse input
supplied by someone else. In [Bleeding Llama](https://www.msuiche.com/posts/bleeding-llama-when-ai-model-files-become-memory-leaks/),
I wrote about a memory disclosure in a GGUF processing path and the
importance of checking the data behind a metadata claim. An inventory
tool, converter and inference engine may each use a different reader.
The fact that the last one is up to date tells me nothing about the
first two.

**Exercise: audit a download receipt.** Use the two arrays from the
[paper layout below](#exercise-land-on-the-second-tensor-without-a-model).
The invented container has a directory ending at byte 131. With alignment
64 its first array occupies bytes `[192,200)` and its last array, `bias`,
needs four bytes starting at 256. Two copies of the receipt show exactly
the same names, shapes and offsets. One reports 260 bytes on disk; the
other reports 258. Which parts can a reader certify?

| Check on the same opened snapshot | 260 bytes | 258 bytes |
|---|---|---|
| Enough bytes for the directory | Yes | Yes |
| Enough bytes for the first array | Yes | Yes |
| Bytes available from the start of `bias` | 4 | 2 |
| Disposition on extent checks alone | Both spans fit | Reject the artifact |

Verify the start against the file size first. Then compare the required
length with the number of bytes remaining. A reader that performs the
addition first in a fixed-width integer must also establish that the sum
was representable. A short read is an error even after a successful
length check. Do not supply zeroes for the missing half of a value or
publish the first tensor as if the checkpoint were complete.

The short download illustrates a boundary check, not a reproduction of
the disclosure. A length check won't detect a complete file with the
wrong weights. The approved manifest answers that separate question.
[Chapter 35](../35-production-runbooks-trust-boundaries/README.md#351-read-a-new-checkpoint-without-launching-it)
follows the decision through admission to the worker.

## A type number does not name a hardware instruction

F32, binary16 (`F16`), BF16 and ordinary signed integers are scalar storage types here. F16 and BF16 use two bytes each but allocate different exponent and fraction widths (5/10 versus 8/7). Casting the bits without converting the value is wrong. INT8 as an ordinary scalar also differs from `Q8_0`, a block of codes with additional scale data. FP8 must specify the encoding (for example [OCP E4M3 or E5M2](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-1-final-pdf/)), then where its scales, if any, live. The pinned GGML enum has a specific scalar `F8_E4M3` (type `43`; one byte per value), not a universal layout for FP8 checkpoints. A SafeTensors checkpoint may store scale tensors alongside FP8 weight tensors. BF16 activations, FP8 weights and compressed KV can coexist in the same process.

| Type or recipe | What is encoded | Raw block size before file padding |
|---|---|---:|
| GGML `Q4_0` | 32 four-bit codes and one half-precision scale | 18 B / 32 values |
| GGML `MXFP4` (type `39`) | 32 E2M1 values and one E8M0 scale byte | 17 B / 32 values |
| GGML `NVFP4` (type `40` in the pinned header) | 64 E2M1 values and four UE4M3 scale bytes, one per group of 16 | 36 B / 64 values |
| NVIDIA NVFP4 recipe | E2M1 values, E4M3 micro-block scale per 16, plus a per-tensor FP32 scale in the documented two-level recipe | 9 B / 16 values, plus the tensor-level term |

Sources: [GGML block declarations](https://github.com/ggml-org/ggml/blob/57e2c2ca2a7cae756b1c4dfafa0cdfef9051d234/src/ggml-common.h#L192-L227), [OCP MX v1.0 §§5.1–5.4](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/) and [NVIDIA's NVFP4 recipe](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/). The pinned GGUF Markdown enum ends at MXFP4; the source adds NVFP4. Consult the exact loader's enum and layout rather than borrowing either from a newer checkout. The GGML `block_nvfp4` struct has no per-tensor FP32 field. Its byte count does not tell you whether a source checkpoint had a second scale or how a particular converter accounted for it.

E2M1's nonnegative magnitudes are `0, 0.5, 1, 1.5, 2, 3, 4, 6`. The OCP specification states the logical product and block geometry; it does not prescribe a physical memory arrangement. In the [GGML MXFP4 dequantizer](https://github.com/ggml-org/ggml/blob/57e2c2ca2a7cae756b1c4dfafa0cdfef9051d234/src/ggml-quants.c#L572-L615), the first byte is the shared exponent code. Packed byte `j` in `qs` supplies its low nibble to output `j` and its high nibble to output `j+16`. If the block starts with `80 a3` in hex, the exponent `0x80` represents a scale of 2, so the first packed byte supplies `3` at logical position 0 and `−2` at position 16 (`1.5 × 2` and `−1 × 2`). Internally the lookup table uses **twice** the E2M1 values and the conversion helper supplies **half** the scale. NVFP4 in this source uses the same lookup table but the two positions from a byte are eight apart, within their 16-value sub-block. Decoding the nibbles as adjacent values would preserve the histogram and corrupt the row.

An MXFP4 tensor with `ne = (64, 3)` occupies `2 × 17 × 3 = 102` bytes before tensor padding. With $A=32$ and relative offset zero, the pinned C++ parser would expect the next tensor at relative offset 128. A native kernel can transpose or interleave those same codes and place scales in a separate, swizzled tile buffer. Matching format names, bit widths and storage sizes still do not establish that two buffers are interchangeable.

## SafeTensors, shard manifests and PyTorch interchange

With [SafeTensors](https://github.com/safetensors/safetensors/blob/82651113813c334ef323ff567dc0373a78f84253/README.md#format) the first eight bytes are a little-endian `uint64` header length $N$. The next $N$ bytes are a UTF-8 JSON object beginning with `{`; trailing ASCII spaces are allowed. The byte buffer begins at `8 + N`; tensor payload values are little-endian. A tensor record gives `dtype`, row-major `shape` and half-open `data_offsets: [begin, end]` relative to that buffer. A record `[8,14]` with $N=120$ addresses file bytes `[136,142)` and can hold three F16 values. There is no subsequent GGUF-style alignment step. A `[]` shape is a scalar, whereas a zero extent gives an empty tensor. `__metadata__`, if present, is string-to-string, and the payload has to be fully indexed without gaps or overlap. In the [Rust implementation](https://github.com/safetensors/safetensors/blob/82651113813c334ef323ff567dc0373a78f84253/safetensors/src/tensor.rs), `read_metadata()` bounds the JSON header and calls `Metadata::validate()`; that routine checks the cumulative coverage and checked shape/type length. `deserialize()` then borrows the payload slice. None of these checks establishes that floating-point values are finite or that an engine supports that dtype and shape in that operation.

A Hugging Face [`model.safetensors.index.json`](https://github.com/huggingface/transformers/blob/d21298b52471723a64d23b607bcf586783b73c6f/src/transformers/utils/hub.py) adds a different level of indirection: `weight_map` maps names to shard filenames, not offsets. Resolve the shard within the pinned snapshot, check the tensor record in its actual header, then apply `8 + N + begin`. Audit duplicates and missing or extra expected names across shards, and resolve any paths within the trusted snapshot root. `config.json`, tokenizer, templates, auxiliary shards and any application code are separate inputs. The name in a `weight_map` is analogous to a symbol lookup; it cannot tell you which fused operation consumes the value.

A `.pt` file is a convention, not a header signature. In the common [`torch.save` layout](https://docs.pytorch.org/docs/2.16/notes/serialization.html), ZIP64 wraps `data.pkl`, a byte-order entry on newer versions, storage entries and a version entry. The pickled object can carry shape, stride and storage references: two views can refer to the same storage, and a small view can serialize a far larger backing allocation. For internal research interchange, use a trusted producer and a plain tensor state dictionary. PyTorch defaults to `weights_only=True` from 2.6 when no `pickle_module` is passed; pin a patched version and set it explicitly when appropriate. Treat that restricted unpickler as surface reduction, not as a sandbox or resource limiter. Do not relax it to open an untrusted download. Prefer data-only formats for external intake and stage any necessary trusted legacy conversion in an isolated, unprivileged environment with resource limits. Archive listing by itself neither executes the pickle nor validates its contents. Separately review any model repository code, native extension or generated kernel before it can run.

## The checkpoint as a source for a serving image

Consider the archived [DeepSeek-V4.1-Flash-1017 EXL3 deployment](https://github.com/x00byte/DeepSeek-V4.1-Flash-TensorFold-Dual-Spark/blob/3aa6c88a8a0c63eeefc1e80ecaf6df9ea28286ce/config/manifest.json). The pinned checkpoint is [`LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw`](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw/tree/afc7aa0aab98ee735c0f54e0a122019af1ac08f1). Its config names EXL3 and `mul1`; its 43-shard index sends `layers.0.ffn.experts.0.w1.trellis`, `.suh`, `.svh` and `.mul1` to `model-00002-of-00043.safetensors`. The last three names here are suffixes of the same module. A SafeTensors parser will return separate arrays; it does not know those arrays implement one expert projection.

In the [vLLM EXL3 adapter](https://github.com/tonyd2wild/DeepSeek-V4.1-Flash-vLLM-DGX-Spark/blob/b477d73c03c070cc82ab2135827601c825188dae/patch/exl3-tp3/exl3_config.py), `_parse_module()` resolves the `.trellis` record, converts tile counts to feature extents (16 elements per tile axis) and uses the `mul1` or `mcg` entry, or its default codebook, to select a decoder. The header-scan path uses the weight map and `safe_open(...).get_slice(key).get_shape()` to recover the tile geometry when the per-tensor config is incomplete. A pack's advertised average bits per weight is not the bit width of every module. The expert method also has to assign the correct tensor-parallel shard to the executing rank. The container, the trellis codebook and the rank layout each answer a different question.

The same dual-Spark project serves that checkpoint with **TensorFold Python 0.6.0 plus family patches**, not the later Zig/native TensorFold path. It holds checkpoint shards and Engram preparation apart: source Engram shards at the official 1017 revision are separate inputs to rank-local prepacked lookup files. Its [CPU preflight](https://github.com/x00byte/DeepSeek-V4.1-Flash-TensorFold-Dual-Spark/blob/3aa6c88a8a0c63eeefc1e80ecaf6df9ea28286ce/scripts/check-app.py) walks `Shards.weight_map`, checks 43 `.ffn.gate.bias_vl` tensors and verifies `attach_bias_vl()` writes the corresponding 40 main-layer values into `block.moe.bias_vl`. The [deployment record](https://github.com/x00byte/DeepSeek-V4.1-Flash-TensorFold-Dual-Spark/blob/3aa6c88a8a0c63eeefc1e80ecaf6df9ea28286ce/docs/deployment.md) distinguishes a text smoke check from the later native-image smoke after enabling inline routing biases. A correct byte inventory did not itself set that runtime choice; the smoke checks do not establish vision-model fidelity.

TensorFold also documents a distinct [native EXLR8 path](https://github.com/ashhart/TensorFold/blob/eea00fe314833febac8a369a69f40ceaa811dc12/docs/exlr8.md), tied to a [versioned EXLR8 specification](https://github.com/kindlingai/exlr8/blob/4376bd61/FORMAT.md): a manifest selects dense representations and expert units, including native units that retain MXFP4 or FP8 bytes, and the backend packer keeps selected units compressed. That is neither the same format as EXL3 nor evidence that the Python deployment used it. For a production image record **source shard identity, conversion and packing revision, layout/manifest, device/backend and any local prepared state**. Validate a small logical slice before and after packing. If load-time RAM exceeds expectation, separate mmap, unpack/repack staging, transfers and KV allocation before blaming the on-disk bit rate.

## A control-vector file is another consumer

A GGUF may contain `direction.N` tensors instead of model weights. The container still uses exactly the same cursor and offset rules. Historically llama.cpp control vectors were additive. Two F32 files with identical direction tensors may need different operations because of `glp.mode`, or different hook sites because of `glp.hook_point`. Asking a generic dumper whether their tables are valid cannot decide which is safe to bind. [Chapter 33](../33-glp-file-format/README.md) follows that separate application contract.

## Exercise: land on the second tensor without a model

In the [offset exercise](code/inspect_toy.py), run `python3 code/inspect_toy.py` from the chapter directory or work through the three additions below on paper. It builds and inspects an invented, in-memory `TAB0` container with two benign F32 arrays and one `uint32` alignment record. Nothing is read from disk. Predict these addresses before running it:

- Fixed prefix 24 bytes; metadata ends at 57; descriptors end at 131.
- Alignment 64 puts the base at 192. `signal` has relative offset 0, file span `[192,200)` and values `(1.5, -2.0)`; `bias` has relative offset 64, file span `[256,260)` and value `(0.25,)`.
- With alignment 32 the same descriptor end gives base 160 and a correctly rebuilt `bias` offset 32, hence file address 192. A reader hard-coding 32 would be wrong on the first sample. Treating the recorded offset 64 as absolute would land in a descriptor.

The second invocation `python3 code/inspect_toy.py --alignment 32` checks the prediction with the same values. This is an offset exercise, not a GGUF reader or a quantized kernel test. On a real format audit, keep separate records for structural validation, scalar reconstruction, binding and runtime numerical parity. On failure, report the first boundary that differed. A hash of the file records byte identity against a trusted reference; it cannot certify any of the later steps.

**At the breakpoint.** A byte span tells you where the numbers are. For a control vector, [GLP tells the reader what operation they belong to](../33-glp-file-format/README.md).

[Contents](../../README.md)
