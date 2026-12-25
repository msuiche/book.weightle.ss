# Contributing to Model Internals

[Read the book](https://book.weightle.ss/) or find a chapter in the [contents](README.md). For a typo, use GitHub’s edit button on the chapter’s `README.md`. For a technical correction, include the chapter, section and revision shown under *First Edition*. Page numbers vary between formats.

## Propose a change

Fork the repository, branch from `main`, and open a pull request against `main`. Keep each PR focused on one correction, figure or finding. Include the reason for the change and what you checked. For a new chapter or a change to the book’s structure, open an issue first.

- **Prose:** edit the source Markdown. Define unfamiliar terms at first use. Update links and the root contents when a heading changes. Leave Dark Jensen’s foreword unchanged.
- **Figures:** include the editable source, a transparent SVG, descriptive alt text and a caption with the source and units. Keep text legible on light and dark pages. Use local assets without scripts or remote references. Include a screenshot of the result for a layout change.
- **Measurements and examples:** identify the model and revision, runtime, hardware, inputs, baseline, metric and sample size. Give the smallest reproducible procedure and expected results. Report failures and limitations. Distinguish source inspection from measurements on a running model. See [How to Use This Book](GUIDE.md) for the evidence labels.

Use stable public citations. Submit only material you have permission to publish. Remove personal data, credentials and private paths. Do not include model weights, private logs, generated books, build output or unrelated formatting changes.

## Preview and check

For text and diagrams, use Python 3.12 or newer and Pandoc 3.9.0.2. From the repository root:

```sh
python3 -I tools/audit_manuscript.py
python3 -B interactive/site.py
```

Open <http://127.0.0.1:4173/>. Check the changed section and follow its links. For code, run the affected example and describe the result. See the [build instructions](README.md#interactive-edition) for the EPUB and continuous reader. You do not need deployment credentials or a print build to contribute.

A maintainer must approve workflow runs from outside contributors. The `build` check validates the manuscript, builds the web and EPUB editions and verifies the release package. Only the main repository’s `main` branch can publish. Maintainers review changes to the reader, release tooling and workflows before merging.

## Rights

You retain copyright in your contributions. Submit manuscript contributions under the [book license](LICENSE). Identify any third-party material and its license in the PR. The book also appears in paid print editions. For inclusion in those editions, please confirm in your PR that Matt Suiche may edit, reproduce and distribute your contribution as part of the book in print. If you cannot grant those permissions, you can still describe the issue without submitting replacement material.
