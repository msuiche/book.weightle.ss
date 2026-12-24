# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow==13.0.0"]
# ///
"""Build the reflowable edition from the same sources as the print and web books."""
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree as ET

from PIL import Image

from audit_manuscript import ROOT, walk
from book_revision import revision_label
from book_rights import COPYRIGHT, EXCLUSIONS, LICENSE, LICENSE_URL
from manuscript import node, number_blocks, plain, read, reading_order

TITLE = 'Model Internals'
SUBTITLE = 'A reverse engineer’s guide to following a model from checkpoint to execution'
SITE = 'https://book.weightle.ss/'
ART = ROOT / 'interactive/lib'
OUTPUT = ROOT / 'Model-Internals.epub'


def string(text):
    return node('Str', text)


def link(target, title):
    return node('Link', [['', [], []], [string(title)], [target, '']])


def image(path, alt):
    return node('Image', [['', [], []], [string(alt)], [path, '']])


def heading(key, text, kind):
    return node('Header', [1, [key, [kind], [['epub:type', kind]]], [string(text)]])


def para(cls, *items):
    return node('Div', [['', [cls], []], [node('Para', list(items))]])


def menu(items):
    return node('BulletList', [[node('Plain', [link('#' + key, name)])] for key, name in items])


def chapter(key, path):
    # Keep the guest author's punctuation and inline emphasis verbatim. Disable
    # raw HTML so examples of model delimiters remain visible in XHTML.
    text = re.sub(r'^<a id="[\w-]+"></a>\s*$', '', path.read_text(), flags=re.M)
    if key == 'foreword':
        text = '# Foreword by Dark Jensen\n\n' + text.replace('\n--- ', '\n## ')
    elif key == 'guide':
        text = re.sub(r'Scan the code on the back of the title page.*?(?=Compare `REVISION.txt`)',
                      'Download the [companion ZIP for this revision](#companion-files).\\n\\n', text, flags=re.S)
    elif key == 'figures':
        text = re.sub(r'The page numbers in print.*?(?=Architectural figures)',
                      'Select a drawing to open it in the book. The companion ZIP lists its sources in `SOURCES.tsv`.\\n\\n',
                      text, flags=re.S)
        text = re.sub(r'The reading PDF includes .*?attachments\\.', 'Download the [companion ZIP](#companion-files).',
                      text, flags=re.S)
    blocks = json.loads(subprocess.check_output(
        ['pandoc', '-f', 'gfm+tex_math_dollars-raw_html-smart', '-t', 'json'],
        input=text.encode()))['blocks']
    title = blocks[0]['c'][2]
    if key in ('preface', 'epilogue'):
        title[:0] = [string(key.title() + ': ')]
    number_blocks(key, blocks)
    return blocks


def illustration(src, dest):
    # Use static SVGs. EPUB readers do not run the website's animation layer.
    svg = 'http://www.w3.org/2000/svg'
    xlink = 'http://www.w3.org/1999/xlink'
    ET.register_namespace('', svg)
    ET.register_namespace('xlink', xlink)
    tree = ET.parse(src)
    for el in tree.iter():
        el.attrib.pop('data-step', None)
        if el.tag == f'{{{svg}}}use' and 'href' in el.attrib:
            el.set(f'{{{xlink}}}href', el.attrib.pop('href'))
    tree.write(dest, encoding='utf-8', xml_declaration=True)


def table_labels(table):
    # Wide comparison tables stack on small displays. Leave the real header
    # in place for larger screens, and retain the same row and column order.
    if len(table[2]) < 4:
        return
    table[0][1].append('wide')
    labels = [cell[-1][0]['c'] for cell in table[3][1][0][1]]
    for body in table[4]:
        for _, cells in body[3]:
            for label, cell in zip(labels, cells, strict=True):
                if cell[-1]:
                    badge = node('Span', [['', ['cell-label'], []], [*label, string(': ')]])
                    cell[-1][0]['c'].insert(0, badge)


def display_equation(formula):
    # Scalable size attributes on a MathML identifier are invalid. Let the
    # reader size the slash, and put parallel equations on separate lines.
    formula = re.sub(r'\\(?:big|Big|bigg|Bigg)\s*/', '/', formula.strip())
    rows = re.split(r'\\qquad\s*|\n(?==)', formula)
    if len(rows) == 1:
        return formula
    return r'\begin{gathered}' + r' \\ '.join(rows) + r'\end{gathered}'


def assemble(work, revision):
    toc = read(ROOT / 'README.md')
    order = [('acknowledgments', ROOT / 'ACKNOWLEDGMENTS.md'), ('foreword', ROOT / 'FOREWORD.md'),
             *reading_order(toc)]
    docs = {path: chapter(key, path) for key, path in order if key != 'part'}
    anchors, figures = {}, {}
    for key, path in order:
        if key == 'part':
            continue
        anchors[path] = {'': 'book-' + key}
        for kind, value in walk(docs[path]):
            if kind == 'Header':
                level, attrs, _ = value
                original = attrs[0]
                attrs[0] = 'book-' + key + ('' if level == 1 else '--' + original)
                anchors[path][original] = attrs[0]
                if level == 1:
                    role = {'guide': 'introduction', 'subject': 'index', 'author': 'contributors',
                            'figures': 'loi', 'map': 'introduction', 'lab': 'chapter'}.get(key, key)
                    if key.isdigit():
                        role = 'chapter'
                    elif len(key) == 1:
                        role = 'appendix'
                    attrs[1].append('unit-' + key)
                    attrs[2].append(['epub:type', role])
            elif kind == 'Image':
                src = (path.parent / unquote(value[2][0])).resolve()
                if src not in figures:
                    name = f'plate-{len(figures)+1}'
                    figures[src] = name
                    illustration(src, work / (name + '.svg'))
                value[2][0] = figures[src] + '.svg'
            elif kind == 'Table':
                table_labels(value)

    companion = SITE + 'read.html#' + revision.split()[0]
    entries, chapters = [], []
    seen = set()
    for i, (key, path) in enumerate(order):
        if key == 'part':
            contents = []
            for sub, source in order[i+1:]:
                if sub in ('part', 'epilogue', 'bibliography'):
                    break
                contents.append(('book-' + sub, plain(docs[source][0]['c'][2])))
            entry = (f'part-{i}', path)
            entries.append(entry)
            chapters.extend([heading(*entry, 'part'), menu(contents)])
            continue
        blocks = docs[path]
        entries.append(('book-' + key, plain(blocks[0]['c'][2])))
        j = 0
        while j < len(blocks):
            block = blocks[j]
            j += 1
            if block['t'] == 'Para' and block['c'][0]['t'] == 'Image':
                name = Path(block['c'][0]['c'][2][0]).stem
                if j == len(blocks) or not plain(blocks[j]['c']).startswith('Figure '):
                    raise ValueError(f'Missing caption for {name} in {path}')
                block = node('Div', [[name if name not in seen else '', ['plate'], []], [block, blocks[j]]])
                j += 1
                seen.add(name)
            if block['t'] == 'Para' and any(n['t'] == 'Math' and n['c'][0]['t'] == 'DisplayMath'
                                            for n in block['c']):
                block = node('Div', [['', ['equation'], []], [block]])
            for tag, value in walk(block):
                if tag == 'Math':
                    if value[0]['t'] == 'DisplayMath':
                        value[1] = display_equation(value[1])
                    elif len(value[1]) > 60 and r'\approx' in value[1].partition('=')[2]:
                        # A long worked approximation (e.g. the two-token KL)
                        # is indivisible in MathML. Align it around its relations.
                        lhs, rhs = value[1].split('=', 1)
                        expr, result = rhs.split(r'\approx', 1)
                        value[1] = display_equation(lhs + '\n=' + expr + r'\qquad \approx' + result)
                if tag != 'Link':
                    continue
                url = urlsplit(value[2][0])
                if url.scheme:
                    continue
                target = (path.parent / unquote(url.path)).resolve() if url.path else path
                if not url.path and url.fragment == 'companion-files':
                    href = companion
                elif target == ROOT / 'README.md':
                    href = '#contents'
                elif target in anchors:
                    href = '#' + anchors[target][unquote(url.fragment)]
                elif target in figures:
                    href = '#' + figures[target]
                else:
                    href = SITE + 'book/' + target.relative_to(ROOT).as_posix()
                value[2][0] = href
            chapters.append(block)
    if seen != set(figures.values()):
        raise ValueError('Not every diagram was placed in the EPUB')

    title = [heading('title-page', TITLE, 'titlepage'),
             para('subtitle', string(SUBTITLE)),
             para('edition', string('First Edition')), para('version', string(revision)),
             para('byline', image('feather.png', ''), string(' Matt Suiche')),
             para('credit', string('Foreword by Dark Jensen')),
             para('companion', link(companion, 'Download the companion files for this revision')),
             heading('copyright-page', 'Copyright and license', 'copyright-page'),
             node('Para', [node('Strong', [string(TITLE + ' - First Edition')]),
                           {'t': 'LineBreak'}, string(SUBTITLE),
                           {'t': 'LineBreak'}, string('Matt Suiche'),
                           {'t': 'LineBreak'}, string('Foreword by Dark Jensen')]),
             node('Para', [node('Strong', [string(COPYRIGHT)])]),
             node('Para', [string(LICENSE)]),
             node('Para', [string(EXCLUSIONS)]),
             node('Para', [link(LICENSE_URL, LICENSE_URL)])]
    # Put the short, visible contents after the foreword. Reader navigation also
    # exposes each numbered section and is independent of the current font size.
    at = next(i for i, b in enumerate(chapters) if b['t'] == 'Header' and b['c'][1][0] == 'book-preface')
    chapters[at:at] = [heading('contents', 'Contents', 'toc'), menu(entries)]
    chapters += [heading('back-cover', 'Back cover', 'backmatter'),
                 para('jacket', image('back.png', 'Who decides which questions your model will answer? '
                                      'Matt Suiche on curiosity, reverse engineering and starting Weightless.'))]
    return {'pandoc-api-version': toc['pandoc-api-version'], 'meta': {}, 'blocks': title + chapters}


def main():
    revision = revision_label()
    metadata = {'title': [{'type': 'main', 'text': TITLE}, {'type': 'subtitle', 'text': SUBTITLE}],
                'author': 'Matt Suiche', 'lang': 'en',
                'rights': ' '.join((COPYRIGHT + '.', LICENSE, EXCLUSIONS, LICENSE_URL)),
                'contributor': [{'text': 'Dark Jensen', 'role': 'aui'}],
                'identifier': SITE + 'read.html#' + revision.split()[0], 'date': revision.split()[-1],
                'subject': ['Language models', 'Reverse engineering', 'Activation-space programming']}
    with TemporaryDirectory(dir=ROOT) as folder:
        work = Path(folder)
        (work / 'metadata.json').write_text(json.dumps(metadata))
        for side in ('front', 'back'):
            with Image.open(ART / f'strata-{side}.webp') as cover:
                cover.convert('RGB').save(work / (side + '.png'))
        (work / 'feather.png').write_bytes((ROOT / 'print/weightless-feather.png').read_bytes())
        document = assemble(work, revision)
        subprocess.run(['pandoc', '-f', 'json', '-t', 'epub3', '--fail-if-warnings', '--metadata-file=metadata.json',
                        '--epub-cover-image=front.png', '--epub-title-page=false', '--mathml',
                        '--toc-depth=2', '--split-level=1', '--css', str(Path(__file__).with_name('epub.css').resolve()),
                        '-o', OUTPUT.name], input=json.dumps(document).encode(), cwd=work, check=True)
        (work / OUTPUT.name).replace(OUTPUT)
    print(f'{OUTPUT} · {revision}')


if __name__ == '__main__':
    main()
