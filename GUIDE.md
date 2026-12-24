# How to Use This Book

If you're comfortable in a debugger and have never trained a model, start with a question you can settle in one sitting. A program has just printed a token. Has it put that token in its cache yet? Draw the two calls in [Chapter 1](part-01-foundations/01-checkpoint-anatomy/README.md#establish-the-first-position) before you run the example. A surprisingly large number of mistakes in model instrumentation amount to stopping one instruction too early.

## Choose a first investigation

**Follow a token.** Start with Chapters 1–3. Then take a short detour to the first sections of [Llama](part-03-model-families/23-llama/README.md#231-derive-grouped-query-geometry-from-a-70b-checkpoint) and [GPT-OSS](part-03-model-families/24-gpt-oss/README.md#241-alternating-attention-windows-and-cache-accounting). In one, predict the width of a key. In the other, count the keys a query can see and compare that with the work the program does. Read Chapters 4–9 with those two decoders in mind. You'll have a familiar machine to compare with the four streams in Chapter 10.

**Investigate a behavior.** Work through the two consumers in Chapter 4, then read [the opening of Chapter 25](part-04-behavioral-validation/25-scoring-behavior/README.md#what-did-the-reply-actually-do) before choosing a contrast in Chapter 5. Write down what would count as an answer. Chapters 6–8 take you from a measured difference to a controlled change. Use Chapters 26–28 to test what else changed. If the evidence disagrees, start with the symptom in [Appendix E](appendices/e-glossary/README.md).

**Implement an activation-space program.** Read Chapters 7 and 9 together. Pick a value whose next reader you can name. Use Chapters 32–33 to follow the bytes in a Weightless GLP file to that value. In Chapters 34–35, run a second request beside the first and decide what the two can safely share. Chapters 36–37 revisit the decision when the alternative is to change the weights or remove part of the network.

**Look up a model.** [Appendix A](appendices/a-architecture-reference/README.md#a6-model-hook-points) identifies the tensor and its consumer. [Appendix B](appendices/b-glp-compatibility/README.md#runtime-feature-matrix) distinguishes what a runtime reads from what anyone has seen it execute. The [subject index](SUBJECT.md) also works backwards from a symptom such as a missing row or a repeated breakpoint.

## Set up the workbench

The **paper** exercises need a pencil. For the **CPU** examples use Python 3.10 or newer. The **local model** in the [field lab](LAB.md) trains from the supplied examples with NumPy. No pretrained weights, credentials or GPU are required. The **advanced** investigations use named checkpoints and engines; check the chapter's hardware and evidence limits before downloading anything.

Extract `Model-Internals-examples.zip` from the reading PDF's attachments, or visit [book.weightle.ss/read.html#examples](https://book.weightle.ss/read.html#examples) for the web edition's download. Keep the directories together. Compare `REVISION.txt` with the revision beneath *First Edition*. For a print copy, the same commit identifies the source in the [book repository](https://github.com/msuiche/book.weightle.ss). A later web edition may contain different measurements or code.

From the extracted directory, create an environment and run the first stage:

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy
python3 part-01-foundations/01-checkpoint-anatomy/code/field_lab.py --through checkpoint
```

On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell and use `python` in the environment. Paths beginning with `part-` start at the book root. For a command beginning with `code/`, first enter the directory of the chapter that gives it. Work on a copy if you plan to regenerate figures.

## What can I check for myself?

- **Reproducible.** Run the supplied procedure on its inputs. Check the stated invariant, allowing for any specified numerical tolerance.
- **Reconstructable.** Recalculate a result from supplied measurements. Replotting the scores doesn't rerun the model.
- **Source inspection.** Follow a particular revision. A conditional branch may exist without having executed.
- **Archived observation.** A run was recorded, but some inputs or outputs needed for an independent replay are unavailable.
- **Illustrative.** Invented values isolate a mechanism. Try changing one until the prediction fails.

Use [Appendix C](appendices/c-contrast-evaluation-suites/README.md) for denominators and [Appendix D](appendices/d-artifact-result-catalog/README.md) to identify the actual file and run. The date beside the Git revision identifies the source commit in UTC. The edition date identifies the manuscript snapshot. A date on a compatibility inventory or experiment identifies the evidence available for that comparison. A new printing cannot turn a source inspection into a serving result.
