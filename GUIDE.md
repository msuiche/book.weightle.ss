# How to Use This Book

If you're comfortable in a debugger and have never trained a model, start with a question you can settle in one sitting. A program has just printed a token. Has it put that token in its cache yet? Draw the two calls in [Chapter 1](part-01-foundations/01-checkpoint-anatomy/README.md#establish-the-first-position) before you run the example. A surprisingly large number of mistakes in model instrumentation amount to stopping one instruction too early.

## Choose a first investigation

**Core route.** Read Chapters 1–3 with the [field lab](LAB.md) open. Stop after its checkpoint and trace stages. Compare [Llama](part-03-model-families/23-llama/README.md#231-derive-grouped-query-geometry-from-a-70b-checkpoint) and [GPT-OSS](part-03-model-families/24-gpt-oss/README.md#241-alternating-attention-windows-and-cache-accounting) before the four streams of Chapter 10. In one, predict the width of a key. In the other, count the keys a query can see and compare that with the work the program does. Take the same shipping label through Chapters 4–9. Predict which word will change, then look for the first wrong copy.

**Before interpreting a score**, try [the five replies in Chapter 25](part-04-behavioral-validation/25-scoring-behavior/README.md#five-replies-before-scoring). Write down what counts as an answer before choosing a contrast in Chapter 5. Use Chapters 26–28 to test what else changed. When observations disagree, [Figure 29.1](part-05-failure-analysis/29-when-direction-is-wrong/README.md#which-breakpoint-comes-next) tells you which breakpoint to try next.

**Implement an activation-space program.** Read Chapters 7 and 9 together. Pick a value whose next reader you can name. Use Chapters 32–33 to follow the bytes in a Weightless GLP file to that value. In Chapters 34–35, run a second request beside the first and decide what the two can safely share. Chapters 36–37 revisit the decision when the alternative is to change the weights or remove part of the network.

**Optional investigations.** Use the [Part III map](MAP.md) to choose a model by the puzzle it poses. [Appendix A](appendices/a-architecture-reference/README.md#a6-model-hook-points) identifies the tensor and its consumer. [Appendix B](appendices/b-glp-compatibility/README.md#runtime-feature-matrix) distinguishes what an engine reads from what anyone has seen it execute. Look up a term in the [glossary](GLOSSARY.md), a symptom in [Appendix E](appendices/e-glossary/README.md), or a topic in the [subject index](SUBJECT.md).

## Set up the workbench

The **paper** exercises need a pencil. For the **CPU** examples use Python 3.10 or newer. The **local model** in the [field lab](LAB.md) trains from the supplied examples with NumPy. No pretrained weights, credentials or GPU are required. The **advanced** investigations use named checkpoints and engines; check the chapter's hardware and evidence limits before downloading anything.

Scan the code on the back of the title page for the print companion, extract `Model-Internals-examples.zip` from the PDF attachments, or download the current web edition's examples:

[book.weightle.ss/read.html#examples](https://book.weightle.ss/read.html#examples)

Compare `REVISION.txt` with the identifier under *First Edition*. Keep the directories intact. `SOURCES.tsv` lists links by section, table and figure; `SHA256SUMS` identifies the files. The ZIP includes the reading sources and exercises. No repository account is required.

From the extracted directory, create an environment and run the first stage:

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy
python3 part-01-foundations/01-checkpoint-anatomy/code/field_lab.py --through checkpoint
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell and use `python` in the environment. Paths beginning with `part-` start at the book root. For a command beginning with `code/`, first enter the directory of the chapter that gives it. Work on a copy if you plan to regenerate figures.

**Try a real decoder.** The optional [GPT-2 exercise in Chapter 7](part-02-control-geometry/07-hook-sites/README.md#follow-a-gpt-2-block-into-layernorm) uses PyTorch and Transformers in its own Python 3.12 environment. Fetch the dependencies once. You can then inspect the block return, change a single row and verify the next read offline, without fetching weights.

## What can I check for myself?

- **Reproducible.** Run the supplied procedure on its inputs. Check the stated invariant, allowing for any specified numerical tolerance.
- **Reconstructable.** Recalculate a result from supplied measurements. Replotting the scores doesn't rerun the model.
- **Source inspection.** Follow a particular revision. A conditional branch may exist without having executed.
- **Archived observation.** A run was recorded, but some inputs or outputs needed for an independent replay are unavailable.
- **Illustrative.** Invented values isolate a mechanism. Try changing one until the prediction fails.

Use [Appendix C](appendices/c-contrast-evaluation-suites/README.md) for denominators and [Appendix D](appendices/d-artifact-result-catalog/README.md) to identify the actual file and run. The date beside the Git revision identifies the source commit in UTC. The edition date identifies the manuscript snapshot. A date on a compatibility inventory or experiment identifies the evidence available for that comparison. A new printing cannot turn a source inspection into a serving result.
