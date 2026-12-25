"""Create the script-free edition after interactive/site.py --export."""
from base64 import b64encode
from html import escape
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

from audit_manuscript import ROOT, SUPPLEMENTS, walk
from examples import exercise_archive
from book_revision import revision_label
from diagram_motion import STYLE, overlay
from manuscript import number_blocks, plain, reading_order

DIST = ROOT / 'interactive' / 'dist'
BOOK = DIST / 'book'


def parse(path):
    source = BOOK / path
    if source.parent == BOOK and source.name in SUPPLEMENTS:
        source = ROOT / source.name
    text = source.read_text(encoding='utf-8')
    if source == BOOK / 'README.md':
        text = text.partition('<!-- supplement ')[0]
    text = re.sub(r'^<a id="[\w-]+"></a>\s*$', '', text, flags=re.M)
    return json.loads(subprocess.check_output(
        ['pandoc', '-f', 'gfm+tex_math_dollars-raw_html', '-t', 'json'], input=text.encode(), cwd=BOOK))


def illustrate(match):
    art = overlay(DIST / match[1])
    if not art:
        return match[0]
    return (f'<span class="diagram manual" tabindex="0" title="Hover or focus to trace this diagram">'
            f'{match[0]}{art}</span>')


def downloads():
    """Give the printed QR a permanent target when the web edition advances."""
    def link(version, data, label):
        payload = b64encode(data).decode('ascii')
        return (f'<p id="{version}"><a download="Model-Internals-examples-{version}.zip" '
                f'href="data:application/zip;base64,{payload}">{label} ({version}, ZIP)</a></p>')

    current = revision_label().split()[0]
    data = exercise_archive()
    with ZipFile(BytesIO(data)) as archive:
        manifest = archive.read('SHA256SUMS').splitlines()
    # A reader-only revision can share the exact printed ZIP. Keep both fragment
    # targets without embedding another copy of the same examples in read.html.
    primary = None
    previous = []
    for frozen in filter(None, os.environ.get('BOOK_PRINT_ARCHIVE', '').split(os.pathsep)):
        with ZipFile(frozen) as archive:
            version = archive.read('REVISION.txt').decode().split()[0]
            if not re.fullmatch('[0-9a-f]{12}', version):
                raise ValueError('Invalid print companion revision')
            if version == current:
                continue
            entries = archive.read('SHA256SUMS').splitlines()
        if primary is None and entries[1:] == manifest[1:] and entries[0].endswith(b'  REVISION.txt'):
            shared = link(version, Path(frozen).read_bytes(), 'Download the examples and field lab')
            primary = f'<div id="{current}">{shared}</div>'
        else:
            previous.append(link(version, Path(frozen).read_bytes(), 'Download the print companion'))
    primary = primary or link(current, data, 'Download the examples and field lab')
    return '<div id="examples">' + primary + ''.join(previous) + '</div>'


def render():
    index = parse('README.md')
    order = [('acknowledgments', 'ACKNOWLEDGMENTS.md'), ('foreword', 'FOREWORD.md')]
    order.extend((key, path.relative_to(ROOT).as_posix() if key != 'part' else path)
                 for key, path in reading_order(index))
    destinations = {BOOK / path: 'section-' + key for key, path in order if key != 'part'}
    contents, sections = [], []
    for key, name in order:
        if key == 'part':
            contents.append(f'<strong>{escape(name)}</strong>')
            continue
        path = BOOK / name
        doc = parse(path)
        section = destinations[path]
        number_blocks(key, doc['blocks'])
        title = 'Foreword by Dark Jensen' if key == 'foreword' else plain(doc['blocks'][0]['c'][2])
        if key in ('preface', 'epilogue'):
            title = f'{key.title()}: {title}'
        contents.append(f'<a href="#{section}">{escape(title)}</a>')
        code_id = 0
        for kind, node in walk(doc['blocks']):
            if kind == 'CodeBlock':
                code_id += 1
                node[0][0] = f'{section}-code-{code_id}'
            if kind == 'Header':
                node[1][0] = section + '--' + node[1][0]
            if kind not in ('Link', 'Image'):
                continue
            url = urlsplit(node[2][0])
            if url.scheme or url.netloc:
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if target == BOOK / 'README.md':
                node[2][0] = '#contents'
            elif target in destinations:
                suffix = '--' + unquote(url.fragment) if url.fragment else ''
                node[2][0] = '#' + destinations[target] + suffix
            else:
                node[2][0] = 'book/' + target.relative_to(BOOK).as_posix()
        if key != 'foreword':
            doc['blocks'][0]['c'][2] = [{'t': 'Str', 'c': title}]
        body = subprocess.check_output(['pandoc', '-f', 'json', '-t', 'html5', '--mathml', '--wrap=none'],
                                       input=json.dumps(doc).encode(), cwd=BOOK).decode()
        body = re.sub(r'<img src="(book/[\w./-]+\.svg)"[^>]*>', illustrate, body)
        heading = '<h1>Foreword</h1>' if key == 'foreword' else ''
        if key == 'guide':
            body += downloads()
        sections.append(f'<article id="{section}">{heading}{body}<a href="#contents">Contents ↑</a></article>')
    _, metadata, _ = (ROOT / 'interactive/index.html').read_text(encoding='utf-8').split('<!-- shared book metadata -->')
    head = HEAD.replace('<!-- shared book metadata -->', metadata)
    head = head.replace('<!-- book revision -->', revision_label()).replace('</head>', STYLE + '</head>')
    if (DIST / 'Model-Internals.epub').is_file():
        head = head.replace('<!-- epub-download -->',
                            '<a class="epub" href="./Model-Internals.epub" download type="application/epub+zip">'
                            'Download EPUB</a>')
    return head + '\n'.join(contents) + '</nav>\n' + '\n'.join(sections) + '</main></body></html>\n'


HEAD = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model Internals · Matt Suiche</title>
<link rel="canonical" href="https://book.weightle.ss/read.html">
<meta property="og:url" content="https://book.weightle.ss/read.html">
<!-- shared book metadata -->
<link rel="icon" href="favicon.ico">
<style>
@font-face{font-family:Book;src:url(lib/serif.woff2);font-weight:200 900}
@font-face{font-family:Book;src:url(lib/italic.woff2);font-style:italic}
body{margin:0;background:#f5f2e9;color:#1f2328;font:17px/1.55 Book,Georgia,serif}
main{max-width:45rem;margin:auto;padding:2rem 5vw;overflow-wrap:anywhere}
.repository{float:right;display:flex;align-items:center;gap:.45rem;font:500 .85rem system-ui;margin-block:.15rem}
.repository img{filter:brightness(.18)}
.editions{display:flex;flex-wrap:wrap;gap:.65rem 1.25rem;margin-top:.65rem;font:600 .92rem system-ui}
.editions a{color:#146846}
.revision{display:block;color:#3c5952;font:14px/1.7 ui-monospace,monospace}
h1,h2,h3{line-height:1.2}a{color:#095db2;text-underline-offset:.15em}nav a,nav strong{display:block;padding:.2rem 0}
nav strong{margin-top:1rem;color:#146846}article{margin:4rem 0;border-top:1px solid #b6bcb8;break-before:page}
img{max-width:100%;height:auto}table,pre,math[display=block]{display:block;overflow:auto}table{border-collapse:collapse;font:90%/1.45 system-ui}
th,td{border-bottom:1px solid #cccac0;padding:.6rem;vertical-align:top;text-align:left;min-width:7rem}
caption{font-weight:600;color:#146846;text-align:left;padding:.4em 0}
#examples p:target,#examples div:target p{padding:.65em;border-left:4px solid #146846;background:#e1eadf}
code{font-size:.88em}pre{padding:1rem;background:#eae8df}figure{margin:1rem 0}
code .kw,code .op{color:#993653}code .st{color:#116636}code .dv,code .fl,code .bu{color:#095aa8}code .co{color:#58616b}
</style></head><body><main><h1>Model Internals</h1>
<p><a class="repository" href="https://github.com/msuiche/book.weightle.ss" target="_blank" rel="noopener noreferrer"
   aria-label="View Model Internals on GitHub"><img src="lib/github.svg" width="20" height="20" alt="">GitHub</a>
Matt Suiche · First Edition
<span class="revision"><!-- book revision --></span></p>
<div class="editions"><!-- epub-download -->
<a href="https://www.lulu.com/shop/matt-suiche-and-dark-jensen/model-internals-first-edition/hardcover/product-84gq26v.html"
   target="_blank" rel="noopener noreferrer" title="Full-color hardcover on Lulu">Order a copy</a></div>
<nav id="contents" aria-label="Contents"><h2>Contents</h2>
'''


if __name__ == '__main__':
    (DIST / 'read.html').write_text(render(), encoding='utf-8')
    # The standalone Markdown preview has no generated pages. Offer the switch
    # only in a distribution that includes both editions.
    shell = DIST / 'index.html'
    html = shell.read_text(encoding='utf-8')
    link = '<a class="setting" href="./read.html">Read as one continuous page</a>'
    html = html.replace('<!-- continuous-reading -->', link)
    html = html.replace('Enable JavaScript to read this edition.', link)
    shell.write_text(html, encoding='utf-8')
