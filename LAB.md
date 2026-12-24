# The Field Lab: Follow One Edit

I want to change one character in a shipping label. A request for `: red jar` should now produce `= red jar`. A request that already uses `=` should come back untouched. If the jar turns into a cup, I have a bug, even if every label starts with the right character.

I can put a breakpoint on every operation in this model. We'll train it, open the checkpoint, follow one token, and move a single operation across a matrix multiply. Then I'll hand the operation to a file reader and ask whether I can ship the result.

**Local model · Reproducible.** Start in the [extracted examples](GUIDE.md#set-up-the-workbench) or book root with Python 3.10 or newer and NumPy installed. The [lab program](part-01-foundations/01-checkpoint-anatomy/code/field_lab.py) imports the [Chapter 33 record reader](part-06-formats-integration-runbooks/33-glp-file-format/code/glp_record_toy.py), so keep both chapter directories in place. The run uses the CPU and needs no network, model download or account.

```sh
python3 part-01-foundations/01-checkpoint-anatomy/code/field_lab.py
```

For the walk below, set these shell variables and stop at each breakpoint. Each `--through` run starts from seed 37, retrains, and prints a fresh temporary directory on its `output:` line. Keep that directory if you want the checkpoint, paired answers or control file. Nothing in the book tree changes.

```sh
CODE=part-01-foundations/01-checkpoint-anatomy/code
LAB="$CODE/field_lab.py"
```

**One experiment through the book.** If you're reading a chapter at a time, stop when you can answer the question in the last column. Each command repeats the earlier steps.

| Breakpoint | Read alongside | What can I establish? |
|---|---|---|
| [Checkpoint](#checkpoint) | 1, 32 | Which arrays survived the save? |
| [Trace](#trace) | 2–3 | Which IDs reached the prediction? |
| [Contrast](#contrast) | 4–6 | What did I hold fixed in each subtraction? |
| [Hook](#hook) | 3, 7–8 | What change reached the reader? |
| [Weights](#weights) | 9 | Can I move that change into the reader? |
| [Score](#score) | 25–26, 29 | Which call cost me a word? |
| [Artifact](#artifact) | 32–33 | Can someone else reproduce the change from the files? |
| [Release](#release) | 34–35 | On which calls would I allow it? |

**Write the acceptance test first.** The stock model must reproduce all 32 original answers. After the change, all 16 `colon` requests must start with `=`, all 16 `equals` answers must remain exact, and every answer must copy both words in order and stop at the fourth output token. A broken measurement, mismatched implementation or failed file check stops the program. A working edit can still get a `HOLD` decision.

## Checkpoint

**Before running:** A prompt has four tokens. Each token selects 24 numbers from a table with 22 rows. How many numbers does the context matrix read for one prediction? How many scores does the last matrix have to produce?

```sh
python3 "$LAB" --through checkpoint
```

Open `examples()` in the program. I pair eight colors with eight objects. For color number $i$, the object number is $(i+k)\bmod 8$. I put offsets 0–3 into training, 4–5 into the contrast fit and 6–7 into the regression test. Each pair gets both formatting instructions. Every word occurs in training; the **combinations** in the other two sets stay out. This makes 64 training prompts, 32 fit prompts and 32 regression prompts. I used those last 16 payloads to choose when to edit. I'll reserve a different family for a test of that choice.

Here is one complete record, with the boundary between prompt and answer marked by a vertical bar:

```text
<start> red jar colon | : red jar <end>
```

Slide a four-token window one position at a time. The token immediately to its right is the training label. The program trains on the four answer positions only. Each prediction sees just its prefix, which makes this a small **causal language model**.

What tells a number in the checkpoint to move? At the first prediction I want `:`. The model gives each possible token a score, or **logit**. Exponentiate the scores and divide each result by their sum to get probabilities. This is **softmax**. If the probability of `:` is $p$, I charge the model $-\ln p$. Half the probability costs about 0.693 more, whether I go from 0.8 to 0.4 or from 0.4 to 0.2. The natural logarithm gives that cost its unit, the **nat**. Average the charges across $64\times4$ predictions to get the **loss**.

Imagine increasing one weight by 0.001 and seeing the loss rise by 0.002. The local slope is about $+2$; I'd try a small step **down** in that weight. Collect one slope per weight and I have a **gradient**. `train()` computes them by working backward from the score errors through the operations that made the scores. Look for `prob[batch, target] -= 1`: if the right token had probability 0.2, its entry is now $-0.8$, before the division for the average. Raising that score would help.

**Adam** is the update rule here. For each weight it keeps running averages of the slope and the squared slope. It corrects for starting both averages at zero, divides the first by the square root of the second plus a small constant, and steps in the opposite direction. Those two arrays of history per weight array matter if I want to resume training. I can discard them to make predictions. [Chapter 36](part-07-post-training-compression/36-post-training/README.md) works through a single weight.

On my run, the loss just before updates 1 and 150 went from 3.097393 to 0.000451 nats per token. Those are training measurements. I still need to try a new label.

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
| Passive observation | +4.14255 | +11.20252 |
| Armed zero | +4.14255 | +11.20252 |
| Write only, deliberately wrong | −0.82958 | −4.03458 |
| Completed row | −4.14255 | −14.18717 |
| Unrelated axis | +3.05357 | +8.01641 |

The wrong hook, `ffn_out_pre_residual`, omits the carried embedding's contribution to the dot product. Both edits reverse the two tokens' order. The largest coordinate error against the predicted input change is about 1.22 for the wrong hook and below $10^{-14}$ for the right one. This is why I stop at the first consumer in [Chapter 7](part-02-control-geometry/07-hook-sites/README.md).

I don't have a stock reading of the head input in that table. Stock returns only logits. **Passive** asks `forward()` to retain the intermediate arrays in a `Trace` without calling `project()`. Its logits must equal stock exactly. **Armed zero** builds the same trace and actually calls `project()` with a zero multiplier. I compare both the head input and the logits with passive. These are the [Chapter 3](part-01-foundations/03-measurement-without-distortion/README.md) controls for this NumPy function. They don't measure the cost or scheduling effects of a callback in another engine.

For the last row I draw one unrelated axis from a separate random generator (seed 903), normalize it and round it just like $d$. I reflect at the same site with the same strength. The table still reads along **the fitted axis** $d$. A random edit can change that reading too.

How far did I actually move the input? On each selected reference prefix I divide the length of the change by the length of the unedited row, then average those ratios. The numerical site check always tries all 128 prefixes. The following means include only the calls that the named policy selects:

| Calls selected | Rows | Fitted axis | Unrelated axis |
|---|---:|---:|---:|
| Every prediction (`all`) | 128 | 0.55155 | 0.30162 |
| Every `colon` prediction (`colon`) | 64 | 0.57727 | 0.38008 |
| First `colon` prediction (`mark`) | 16 | 1.39466 | 0.74573 |

The same multiplier moved the fitted rows farther on average. I have neither a displacement-matched comparison nor a distribution over random axes. These are fixed prefixes, too. Once the answers diverge, the model can bring a different row to the next call.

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

Open `pairs.tsv` in the directory named on the first line. Each line keeps the prompt, original reference and seven generated answers together. The decoder selects the highest logit, feeds the winner back, and stops at `<end>` or four output tokens. An omitted word, early stop or missing stop counts against the relevant check. The copy column requires both words in order, independent of punctuation.

Within a policy I keep the same prompt order and batch shapes for **every** comparison, including stock: one batch of 32 for `all`, two batches of 16 split by instruction for `colon` and `mark`. I ignore slots after a stop rather than shrinking the batch. The unrelated axis runs live on the same requests and positions as the candidate. Here are my results for `all`:

| Route on every request | Target begins `=` | Protected answer exact | Both words copied | Stop at slot 4 |
|---|---:|---:|---:|---:|
| Stock | 0/16 | 16/16 | 32/32 | 32/32 |
| Passive | 0/16 | 16/16 | 32/32 | 32/32 |
| Armed zero | 0/16 | 16/16 | 32/32 | 32/32 |
| Write only | 16/16 | 0/16 | 31/32 | 32/32 |
| Unrelated axis | 0/16 | 14/16 | 29/32 | 32/32 |
| Live | 16/16 | 0/16 | 30/32 | 32/32 |
| Folded | 16/16 | 0/16 | 30/32 | 32/32 |

The reflection works in both directions. Now search the ledger for `pink bag`. On my `colon` request the live path generated `= pink book <end>`. The stock model had copied `bag` correctly. Two things changed by the time it had to predict the object: the prefix contained `=`, and the edit was still active.

I can't recover the missing comparisons from those strings. `inspect_copy_error()` finds the first wrong copied word **per prompt** and runs four new predictions. Look up `<start> pink bag colon` in `replay.tsv` from the same directory. Join on `prompt`; `slot` counts answer positions from one, so the object is slot 3. Within the slot, `prefix_source` (`reference` or `live`) and `operation` (`stock` or `edited`) select one measurement. `margin` is the expected token's logit minus the actual rival's. A slot never reached after a stop has no rival to replay.

I get eight measurement rows for two failed prompts, four for each. Here are the four margins for `bag` over `book` on the `colon` request:

| Four visible tokens | Stock | Edited |
|---|---:|---:|
| `bag colon : pink` | +2.40343 | −0.65687 |
| `bag colon = pink` | +1.91998 | −1.32249 |

Changing the punctuation alone reduces the margin. Applying the hook at the object prediction reverses it on **either** prefix. That gives me a specific call to take out of the edited route. [Chapter 25](part-04-behavioral-validation/25-scoring-behavior/README.md) covers paired outcomes, [Chapter 26](part-04-behavioral-validation/26-capability-and-fidelity/README.md) asks what capability survived and [Chapter 29](part-05-failure-analysis/29-when-direction-is-wrong/README.md) takes the failure apart.

## Artifact

**Before running:** The direction contains 24 numbers. How many bytes belong to the payload? Which check should fail if one bit in the first number changes while the directory stays intact? Could a file with the right bytes still run on the wrong calls?

```sh
python3 "$LAB" --through artifact
```

`format.gguf` is a GGUF v3 container carrying one GLP v1 `project` operation. The only block is numbered zero. This producer deliberately enables `direction.0` for a post-layer adapter that can reach it. Check that capability before trying another reader. The local base revision is the SHA-256 of `base.npz`; no hosted checkpoint is implied.

On my run the descriptor pointed to relative offset zero. The aligned data section began at byte 672. The 24 little-endian F32 values therefore occupied bytes `[672,768)`. The file hash covers the directory too; `glp.content_sha256` covers those 96 payload bytes. The script reads the file back, checks the binding against the base revision, depth and width, and obtains the hook, strength and coordinates from the resolved plan. Flipping one payload bit in a separate memory buffer leaves a readable directory and produces `GLP: payload identity mismatch`.

The clean plan must reproduce both the fixed-prefix logits and the routed answers exactly. Now override its strength with zero. The [Chapter 33](part-06-formats-integration-runbooks/33-glp-file-format/README.md) reader returns **no plan**. I verify that dispatch and compare logits and answers with stock. I would have missed a broken multiply if I'd used this bypass as my armed zero.

### Hand the files to a second reader

So far I have read a file I just wrote, inside the same process. I want to end that process. I also want the next reader to be unable to fix a bad file by writing a new one.

```sh
RUN=$(mktemp -d)/handoff
python3 "$LAB" --scope mark --produce "$RUN"
python3 "$CODE/field_consumer.py" "$RUN"
```

`--produce` requires a **new** directory. Give the second operator that directory and just [field_consumer.py](part-01-foundations/01-checkpoint-anatomy/code/field_consumer.py). They need Python and NumPy, neither chapter's other code. Compare the printed base and control file digests. You can run the last command again with the inputs read-only. Neither training nor a writer is in that program.

I give the reader `base.npz` and `format.gguf` to execute. I also give it `reference.npz` to check the 128 fixed prefixes, head inputs and logits before and after reflection, and `pairs.tsv` to check free generation. The policy name rides in `reference.npz`, **outside** GLP. The reader constructs the prompts itself. It checks every fixed prefix with the edit on and off, then applies the policy only for generation. With `mark`, it must leave the protected requests alone and stop editing after each target delimiter.

Instead of concatenating the four embeddings, the reader multiplies each by its own block of the context matrix and sums before `tanh`. It forms the full $24\times24$ reflection matrix and multiplies by it. I allow a maximum absolute error of $10^{-10}$ at both the head input and its logits. I observed $8.88\times10^{-16}$ and $3.55\times10^{-15}$ respectively for the edit, and zero at both stock comparisons. The stock and edited answers agreed with their respective ledger entries on all 32 prompts.

I want three failures too. In memory the reader tries a different base digest and flips one payload bit in a separate trial. Binding and payload verification must reject them respectively. With the **correct bytes** it also tries the write-only site. My maximum input error rose to 1.21776. A digest can't catch that last mistake.

This reader accepts only the lab's one-tensor directory, types, alignment, base binding, layer, site, strength and finite unit row. The [GLP specification](https://github.com/msuiche/weightless/blob/db4e20c4073775870a24a42c6202f1b16b2a8a17/docs/spec/GLP.md) covers more. I tested two implementations sharing NumPy and one narrow contract. I haven't authenticated the publisher, validated a general reader or shown that two serving engines agree. An operator who can replace all the files can replace the references too.

## Release

**Before running:** Give a decision for each policy. First, edit every prediction on every request. Second, edit every prediction on `colon` requests alone. Third, edit just the delimiter prediction on `colon` requests. Which policy still exposes the object prediction to the operation? Do any of these choices require a different direction file?

```sh
python3 "$LAB" --through release
python3 "$LAB" --scope colon
python3 "$LAB" --scope mark
```

I get `HOLD all`. Restricting requests restores all 16 protected answers, but the copy count is still 31/32: `HOLD colon`. For `mark`, the runtime switches back to the stock head after choosing the first token. The model still has to consume the `=` it actually emitted. All 16 targets change, all 16 protected answers stay exact, and all 32 copies and stops pass: `RELEASE FOR LAB SCOPE mark`.

Compare the file digests across those runs. Mine were identical. The decision changed because the **runtime chose different calls**. The folded implementation also needs access to the original head to switch back. Record that policy beside the artifact when following [Chapter 34](part-06-formats-integration-runbooks/34-runtime-integrations/README.md) and [Chapter 35](part-06-formats-integration-runbooks/35-production-runbooks-trust-boundaries/README.md).

I used the same 16 payloads to diagnose the failure and score the narrower policy. That last score is a **regression result**. The selector reads the literal instruction and knows the target slot. The direction didn't discover either condition. And if I hand off `all` instead of `mark`, the second reader can match every answer and reproduce a `HOLD` perfectly.

### Reserve a different family

I've used every combination of those eight colors and eight objects. Choosing a different offset now won't give me an unseen pair. For a separate experiment I fixed the following choices before reading its answers:

- Train a new model with seed 38, ten different colors and ten different objects. Keep the four-token window, width 24 and 150 updates. The vocabulary now has 26 entries.
- Take offsets modulo ten. Train on 0–5, fit on 6–7, reserve 8–9. That's 60, 20 and 20 distinct payloads respectively, each with both instructions.
- Fit a new direction by the same subtraction. Use strength two and **only** `mark`. Require every stock answer correct, every target changed, every protected answer exact, and every copy and stop intact. No second choice of scope if it fails.

```sh
python3 "$LAB" --holdout
```

I got 40/40 original answers from stock. The edit changed 20/20 targets, kept 20/20 protected answers exact and passed 40/40 copies and 40/40 stops. `pairs.tsv` in this run's directory holds those two answers per prompt. This was a new observation for the fixed procedure. Once I've seen those results, repeating the command is a reproduction, not another fresh test.

I carried a **recipe** to a second checkpoint, not the first checkpoint's direction file. Both models saw every word of their own vocabulary in training. Neither has an attention cache or concurrent requests. I'd still use a character substitution in an ordinary label printer. Here I wanted to know which multiply cost me the word `bag`.
