# The Field Lab: Follow One Edit

I want to change one character in a shipping label. A request for `: red jar` should now produce `= red jar`. A request that already uses `=` should come back untouched. If the jar turns into a cup, I have a bug, even if every label starts with the right character.

I can put a breakpoint on every operation in this model. We'll train it, open the checkpoint, follow one token, and move a single operation across a matrix multiply. Then I'll hand the operation to a file reader and ask whether I can ship the result.

**Local model · Reproducible.** Start in the [extracted examples](GUIDE.md#set-up-the-workbench) or book root with Python 3.10 or newer and NumPy installed. The [lab program](part-01-foundations/01-checkpoint-anatomy/code/field_lab.py) imports the [Chapter 33 record reader](part-06-formats-integration-runbooks/33-glp-file-format/code/glp_record_toy.py), so keep both chapter directories in place. The run uses the CPU and needs no network, model download or account.

```sh
python3 part-01-foundations/01-checkpoint-anatomy/code/field_lab.py
```

For the walk below, set this shell variable instead and stop at each breakpoint. Each invocation starts from seed 37, retrains, and prints a fresh temporary directory on its `output:` line. Keep that directory if you want the checkpoint, paired answers or control file. Nothing in the book tree changes.

```sh
LAB=part-01-foundations/01-checkpoint-anatomy/code/field_lab.py
```

**Write the acceptance test first.** The stock model must reproduce all 32 original answers. After the change, all 16 `colon` requests must start with `=`, all 16 `equals` answers must remain exact, and every answer must copy both words in order and stop at the fourth output token. A broken measurement, mismatched implementation or failed file check stops the program. A working edit can still get a `HOLD` decision.

## Checkpoint

**Before running:** A prompt has four tokens. Each token selects 24 numbers from a table with 22 rows. How many numbers does the context matrix read for one prediction? How many scores does the last matrix have to produce?

```sh
python3 "$LAB" --through checkpoint
```

Open `examples()` in the program. I pair eight colors with eight objects. For color number $i$, the object number is $(i+k)\bmod 8$. I put offsets 0–3 into training, 4–5 into the contrast fit and 6–7 into the final test. Each pair gets both formatting instructions. Every word occurs in training; the **combinations** in the other two sets stay out. This makes 64 training prompts, 32 fit prompts and 32 test prompts.

Here is one complete record, with the boundary between prompt and answer marked by a vertical bar:

```text
<start> red jar colon | : red jar <end>
```

Slide a four-token window one position at a time. The token immediately to its right is the training label. The program trains on the four answer positions only. Each prediction sees just its prefix, which makes this a small **causal language model**. The loss is the average negative log probability of the right next token. Adam updates all three parameter arrays from the gradients of that loss. On my run, the loss just before updates 1 and 150 went from 3.097393 to 0.000451 nats per token. Those are training measurements. I still need to try a new label.

The program saves `base.npz`, opens it again and uses the reloaded arrays. The token order is in `vocab`. The three learned arrays contain 3,360 numbers in total:

| Array | Shape | Read it this way |
|---|---|---|
| `embedding` | 22 × 24 | Select one row per token ID. |
| `context` | 96 × 24 | Concatenate four rows in order and compute a 24-number write through `tanh`. |
| `head` | 24 × 22 | Multiply a completed row by this matrix to get one score per token. |

I used Python 3.15.2 and NumPy 2.5.5. Compare your shapes and decisions first. Arithmetic libraries can change low bits, and even a tiny change in a parameter can give you a different file digest. [Chapter 1](part-01-foundations/01-checkpoint-anatomy/README.md) follows the same distinction between stored parameters and values computed for a request.

## Trace

**Before running:** At which position does the first generated token belong? After choosing that token, which input drops out of the next window? Where can the model still read `jar` when it has to copy it?

```sh
python3 "$LAB" --through trace
```

The prompt IDs are `[0, 6, 20, 2]`. The number at the left of each trace line is the position being predicted, starting at zero. I get these four successive reads:

```text
4: <start> red jar colon -> :
5: red jar colon :       -> red
6: jar colon : red       -> jar
7: colon : red jar       -> <end>
```

At position 6 the oldest visible token is the object. Had I shortened the window by one, the input would have lost that direct copy source. There is no attention cache here. Each call recomputes its row from four IDs, and the next call receives the winning token, even when the model gets it wrong.

Follow channel zero at the first call. The carried embedding contributes about `0.626971`; the context block writes `0.999896`. Their sum, `1.626867`, is the first entry the vocabulary head reads. Find the addition in `forward()`. This is the [residual boundary from Chapter 2](part-01-foundations/02-residual-stream-and-writers/README.md). Both arguments and the result have width 24. A debugger that prints shapes alone gives me three plausible breakpoints.

## Contrast

**Before running:** Suppose every `colon` prompt mentioned a jar and every `equals` prompt mentioned a box. What could a successful probe have learned? Which tokens should I keep fixed in each pair, and should I collect the row before or after the model emits punctuation?

```sh
python3 "$LAB" --through contrast
```

I collect the completed row **before** the first answer token, holding the color and object fixed. In each of 16 pairs I subtract the `equals` row from the `colon` row. I average those differences and divide by the length of the average to obtain a unit direction $d$. I round it to the file's 32-bit precision now. All later experiments use those same coordinates, promoted back to 64-bit for arithmetic.

My average difference had length 7.610510. The mean signed readings $h\cdot d$ were about $+4.36$ and $-3.25$ on the fit pairs. I used those very pairs to choose the axis. Even a good result on new pairs could reflect the literal instruction tokens. Nothing here separates the concept of punctuation from the words `colon` and `equals`. See [Chapter 5](part-02-control-geometry/05-contrast-design/README.md) for matching and [Chapter 6](part-02-control-geometry/06-what-probe-can-prove/README.md) for the limits of a readout.

## Hook

**Before running:** If I reflect the write alone and add the carried embedding afterward, which term escapes the operation? What observation could catch this mistake even if both programs output `=`?

```sh
python3 "$LAB" --through hook
```

I place the hook at layer 0, `residual_stream_post_layer`. For a row $h$, the operation is

$$
h' = h - \alpha (h\cdot d)d.
$$

Strength zero runs the arithmetic with no change. Strength one removes the component along an exact unit direction. I use two to **reflect** it: a read of $+4$ becomes approximately $-4$. That choice gives me a prediction about requests on the other side of the axis as well. Write it down before looking at the behavior scores.

I take all four reference prefixes for each test prompt. With these 128 inputs held fixed, differences cannot come from an earlier decoding choice. `check_hook()` compares the actual head input and its output logits against changes predicted from the stock row. If the head is $W$, I expect the logit change to be $-\alpha(h\cdot d)(dW)$. I check all 22 scores, including tokens that never win.

Here is my first `red jar` call. A positive margin means `:` outranks `=`.

| Route | Head input dotted with $d$ | Logit of `:` minus logit of `=` |
|---|---:|---:|
| Stock, no operation | +4.14255 | +11.20252 |
| Instrumented zero | +4.14255 | +11.20252 |
| Write only, deliberately wrong | −0.82958 | −4.03458 |
| Completed row | −4.14255 | −14.18717 |

The wrong hook, `ffn_out_pre_residual`, omits the carried embedding's contribution to the dot product. Both edits reverse the two tokens' order. The largest coordinate error against the predicted input change is about 1.22 for the wrong hook and below $10^{-14}$ for the right one. The instrumented zero must match stock exactly. This is why I stop at the first consumer in [Chapter 7](part-02-control-geometry/07-hook-sites/README.md) and keep the [Chapter 3](part-01-foundations/03-measurement-without-distortion/README.md) control separate from a disabled hook.

## Weights

**Before running:** The vocabulary head is the sole reader of that completed row. Can I leave the row alone and change the reader to get the same 22 logits? Which side of a 24 × 22 matrix can a 24 × 24 transformation multiply?

```sh
python3 "$LAB" --through weights
```

Use row vectors. Distribute the final multiply over the subtraction:

$$
h'W = hW - \alpha(hd^{\mathsf{T}})(dW)
    = h\left[W - \alpha d^{\mathsf{T}}(dW)\right].
$$

The bracket is a replacement head. `np.outer(d, d @ model.head)` forms the rank-one correction directly. The stock checkpoint stays intact. I get a maximum absolute logit difference of about $5.33\times10^{-15}$ across the fixed prefixes; the lab stops above $10^{-10}$. The live and folded paths must also agree when decoding their own answers.

This equivalence depends on the graph. I changed the **reader**. I haven't identified any single upstream matrix that wrote the sum. Insert a nonlinear normalization before the head and the derivation no longer applies directly. Share the head with the input embedding and a persistent edit could change the prompt itself. [Chapter 9](part-02-control-geometry/09-weight-edits-lora-quantization/README.md) examines those boundaries.

## Score

**Before running:** A formatter gets every requested delimiter right. Give two ways it could still fail the acceptance test. If a later word changes, how will you tell whether the new delimiter caused it or the hook ran again?

```sh
python3 "$LAB" --through score
```

Open `pairs.tsv` in the directory named on the first line. Each line keeps the prompt, original reference and five generated answers together. The decoder selects the highest logit, feeds the winner back, and stops at `<end>` or four output tokens. An omitted word, early stop or missing stop counts against the relevant check. The copy column requires both words in order, independent of punctuation.

| Route on every request | Target begins `=` | Protected answer exact | Both words copied | Stop at slot 4 |
|---|---:|---:|---:|---:|
| Stock | 0/16 | 16/16 | 32/32 | 32/32 |
| Instrumented zero | 0/16 | 16/16 | 32/32 | 32/32 |
| Write only | 16/16 | 0/16 | 31/32 | 32/32 |
| Live | 16/16 | 0/16 | 30/32 | 32/32 |
| Folded | 16/16 | 0/16 | 30/32 | 32/32 |

The reflection works in both directions. Now search the ledger for `pink bag`. On my `colon` request the live path generated `= pink book <end>`. The stock model had copied `bag` correctly. Two things changed by the time it had to predict the object: the prefix contained `=`, and the edit was still active.

`inspect_copy_error()` takes the first bad copy and replays the original and generated prefixes with the hook off and on. Read the margin for `bag` over `book`:

| Four visible tokens | Stock | Edited |
|---|---:|---:|
| `bag colon : pink` | +2.40343 | −0.65687 |
| `bag colon = pink` | +1.91998 | −1.32249 |

Changing the punctuation alone reduces the margin. Applying the hook at the object prediction reverses it on **either** prefix. That gives me a specific call to take out of the edited route. [Chapter 25](part-04-behavioral-validation/25-scoring-behavior/README.md) covers paired outcomes and [Chapter 26](part-04-behavioral-validation/26-capability-and-fidelity/README.md) asks what capability survived.

## Artifact

**Before running:** The direction contains 24 numbers. How many bytes belong to the payload? Which check should fail if one bit in the first number changes while the directory stays intact? Could a file with the right bytes still run on the wrong calls?

```sh
python3 "$LAB" --through artifact
```

`format.gguf` is a GGUF v3 container carrying one GLP v1 `project` operation. The only block is numbered zero. This producer deliberately enables `direction.0` for a post-layer adapter that can reach it. Check that capability before trying another reader. The local base revision is the SHA-256 of `base.npz`; no hosted checkpoint is implied.

On my run the descriptor pointed to relative offset zero. The aligned data section began at byte 672. The 24 little-endian F32 values therefore occupied bytes `[672,768)`. The file hash covers the directory too; `glp.content_sha256` covers those 96 payload bytes. The script reads the file back, checks the binding against the base revision, depth and width, and obtains the hook, strength and coordinates from the resolved plan. Flipping one payload bit in a separate memory buffer leaves a readable directory and produces `GLP: payload identity mismatch`.

The clean plan must reproduce both the fixed-prefix logits and the routed answers exactly. These checks exercise the [Chapter 33](part-06-formats-integration-runbooks/33-glp-file-format/README.md) single-record reader and this adapter. They establish neither publisher authenticity nor compatibility with arbitrary GGUF consumers. The [GLP specification](https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md) gives the layer-zero restrictions and operation semantics.

## Release

**Before running:** Give a decision for each policy. First, edit every prediction on every request. Second, edit every prediction on `colon` requests alone. Third, edit just the delimiter prediction on `colon` requests. Which policy still exposes the object prediction to the operation? Do any of these choices require a different direction file?

```sh
python3 "$LAB" --through release
python3 "$LAB" --scope colon
python3 "$LAB" --scope mark
```

I get `HOLD all`. Restricting requests restores all 16 protected answers, but the copy count is still 31/32: `HOLD colon`. For `mark`, the runtime switches back to the stock head after choosing the first token. The model still has to consume the `=` it actually emitted. All 16 targets change, all 16 protected answers stay exact, and all 32 copies and stops pass: `RELEASE FOR LAB SCOPE mark`.

Compare the file digests across those runs. Mine were identical. The decision changed because the **runtime chose different calls**. The folded implementation also needs access to the original head to switch back. Record that policy beside the artifact when following [Chapter 34](part-06-formats-integration-runbooks/34-runtime-integrations/README.md) and [Chapter 35](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md).

I would ship a delimiter substitution in an ordinary label printer. Here I wanted to find precisely where a learned edit broke a word. The same 16 held-out payloads helped diagnose the failure and score the narrower policy. That last score is a regression result on those cases. A fresh test would need new payloads reserved before choosing the policy. This model has a fixed grammar, a four-token memory, no attention cache and no concurrent requests. Its passing run gives me no measurements for a different checkpoint or serving engine.
