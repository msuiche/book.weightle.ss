"""Validate the reader-facing edition: python3 -I tools/audit_manuscript.py.

Uses Pandoc's GFM reader for link resolution and heading identifiers. Does not
fetch public URLs, evaluate code, or include planning notes in reading order.
"""
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
NUMBERED = tuple(map(str, range(1, 38)))
LETTERED = tuple("ABCDE")
SUPPLEMENTS = ('GUIDE.md', 'MAP.md', 'LAB.md', 'SUBJECT.md')
SVG = "{http://www.w3.org/2000/svg}"


def walk(value):
    if isinstance(value, dict):
        if "t" in value:
            yield value["t"], value.get("c")
        for child in value.values():
            yield from walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from walk(child)


def markdown(path, parsed):
    if path not in parsed:
        output = subprocess.check_output(
            ["pandoc", "-f", "gfm+tex_math_dollars", "-t", "json", path],
            cwd=ROOT,
        )
        parsed[path] = list(walk(json.loads(output)["blocks"]))
    return parsed[path]


def headers(nodes):
    return [(value[0], value[1][0]) for key, value in nodes if key == "Header"]


def lookup(parent, target):
    parts = target.parts
    for part in parts:
        if part == "..":
            parent = parent.parent
        else:
            if not parent.is_dir() or part not in {p.name for p in parent.iterdir()}:
                return None
            parent /= part
    return parent if parent.exists() else None


def reader_files():
    # Local evidence ledgers can exist on the author's machine but not in the edition.
    for pattern in json.loads((ROOT / 'interactive' / 'book-files.json').read_text()):
        for path in ROOT.glob(pattern):
            if path.is_file() and path.resolve() == path:
                yield path


def check_svg(path):
    root = ElementTree.parse(path).getroot()
    if root.tag != SVG + "svg" or "viewBox" not in root.attrib:
        return "missing SVG root or viewBox"
    for element in root.iter():
        if element.tag in (SVG + "script", SVG + "foreignObject"):
            return f"unsupported element {element.tag}"
        for attr, href in element.attrib.items():
            if attr.split("}")[-1] == "href" and href and not href.startswith("#"):
                return f"non-local SVG asset: {href}"
    return None


def main():
    parsed = {}
    errors = []
    chapters = sorted(ROOT.glob("part-*/*/README.md"))
    appendices = sorted(ROOT.glob("appendices/*/README.md"))
    numbers = [p.parent.name.split("-", 1)[0].lstrip("0") for p in chapters]
    letters = [p.parent.name.split("-", 1)[0].upper() for p in appendices]
    if tuple(numbers) != NUMBERED:
        errors.append(f"expected 37 ordered chapters, found {numbers}")
    if tuple(letters) != LETTERED:
        errors.append(f"expected five ordered appendices, found {letters}")
    toc = ROOT / "README.md"
    preface = ROOT / "PREFACE.md"
    epilogue = ROOT / "EPILOGUE.md"
    expected = [preface, *chapters, epilogue, *appendices]
    ordered = []
    for key, value in markdown(toc, parsed):
        if key == "Link":
            target = urlsplit(value[2][0])
            actual = toc.parent / unquote(target.path)
            if not target.scheme and not target.fragment and actual in expected and actual not in ordered:
                ordered.append(actual)
    # Additional inline reading paths can refer to chapters out of order.
    # The TOC itself is defined by the level-three chapter and appendix headings.
    toc_targets = []
    toc_titles = {}
    for key, value in markdown(toc, parsed):
        if key == "Header":
            for tag, content in walk(value[2]):
                if tag == "Link":
                    dest = urlsplit(content[2][0])
                    path = ROOT / unquote(dest.path)
                    if path in expected:
                        toc_targets.append(path)
                        if path in chapters or path in appendices:
                            toc_titles[path] = ''.join(
                                value if kind == 'Str' else ' '
                                for kind, value in walk(content[1]) if kind in ('Str', 'Space')
                            )
    if toc_targets != expected[1:]:
        errors.append("contents headings do not link chapters, epilogue and appendices exactly once in reading order")
    if preface not in ordered:
        errors.append("preface missing from contents")
    links = 0
    total_words = 0
    public = set(reader_files())
    for path in [toc, *expected, *(ROOT / name for name in SUPPLEMENTS),
                 ROOT / "ACKNOWLEDGMENTS.md", ROOT / "FOREWORD.md",
                 ROOT / "BIBLIOGRAPHY.md", ROOT / "GLOSSARY.md", ROOT / "FIGURES.md", ROOT / "AUTHOR.md"]:
        if path not in public:
            errors.append(f"not included in the reader: {path.relative_to(ROOT)}")
            continue
        nodes = markdown(path, parsed)
        hs = headers(nodes)
        if path in toc_titles:
            title = path.read_text(encoding='utf-8').splitlines()[0].removeprefix('# ').removeprefix('Appendix ')
            if title != toc_titles[path]:
                errors.append(f"{path.relative_to(ROOT)}: title differs from contents: {toc_titles[path]}")
        # The title is supplied by the layout for the verbatim guest foreword.
        if path.name != "FOREWORD.md" and (not hs or hs[0][0] != 1 or sum(level == 1 for level, _ in hs) != 1):
            errors.append(f"{path.relative_to(ROOT)}: expected one leading H1")
        duplicates = [anchor for anchor, n in Counter(anchor for _, anchor in hs).items() if n > 1]
        if duplicates:
            errors.append(f"{path.relative_to(ROOT)}: duplicate headings {duplicates}")
        words = [text for key, text in nodes if key == "Str" and re.search(r"\w", text)]
        if path in chapters or path in appendices:
            total_words += len(words)
        if path in chapters and len(words) < 300:
            errors.append(f"{path.relative_to(ROOT)}: fewer than 300 parsed text words ({len(words)})")
        model = path.is_relative_to(ROOT / "part-03-model-families")
        if model and not any(key == "Image" and value[2][0].endswith(".svg") for key, value in nodes):
            errors.append(f"{path.relative_to(ROOT)}: missing linked architecture SVG")
        if path in expected and any(key == "CodeBlock" and "mermaid" in value[0][1] for key, value in nodes):
            errors.append(f"{path.relative_to(ROOT)}: render Mermaid in a companion SVG")
        for key, value in nodes:
            if key in ("Code", "CodeBlock"):
                for name in re.findall(r"(?<![\w.-])(?:part-[\w-]+/[\w-]+/)?code/[\w.-]+\.py\b", value[1]):
                    base = ROOT if name.startswith("part-") else path.parent
                    if base / name not in public:
                        errors.append(f"{path.relative_to(ROOT)}: example not included in the book: {name}")
            if key not in ("Link", "Image"):
                continue
            uri = value[2][0]
            url = urlsplit(uri)
            if url.scheme or url.netloc:
                if key == "Image":
                    errors.append(f"{path.relative_to(ROOT)}: external image {uri}")
                elif url.scheme not in {"http", "https", "mailto"}:
                    errors.append(f"{path.relative_to(ROOT)}: non-public link scheme: {uri}")
                continue
            links += 1
            dest = lookup(path.parent, Path(unquote(url.path))) if url.path else path
            if dest not in public:
                errors.append(f"{path.relative_to(ROOT)}: target not included in the book: {uri}")
            elif url.fragment and dest.suffix.lower() == ".md":
                ident = unquote(url.fragment)
                anchors = {a for _, a in headers(markdown(dest, parsed))}
                if ident not in anchors:
                    errors.append(f"{path.relative_to(ROOT)}: missing heading {uri}")
    svgs = [path for path in public if path.suffix == ".svg"]
    for path in svgs:
        try:
            error = check_svg(path)
        except ElementTree.ParseError as exc:
            error = str(exc)
        if error:
            errors.append(f"{path.relative_to(ROOT)}: {error}")
    print(f"{len(chapters)} chapters, {len(appendices)} appendices, {total_words:,} chapter/appendix words, "
          f"{links} internal links, {len(svgs)} SVGs")
    for message in errors:
        print(message, file=sys.stderr)
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
