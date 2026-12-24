"""Assemble chapter-local Markdown files into one Pandoc document for book.tex."""

import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

from audit_manuscript import ROOT, walk


def read(path):
    return json.loads(subprocess.check_output(
        ['pandoc', '-f', 'gfm+tex_math_dollars+smart', '-t', 'json', path], cwd=ROOT))


def node(kind, content):
    return {'t': kind, 'c': content}


def latex(value, inline=False):
    return node('RawInline' if inline else 'RawBlock', ['latex', value])


def plain(value):
    if isinstance(value, list):
        return ''.join(map(plain, value))
    if not isinstance(value, dict):
        return ''
    kind, content = value['t'], value.get('c')
    if kind == 'Str':
        return content
    if kind in ('Space', 'SoftBreak', 'LineBreak'):
        return ' '
    if kind == 'Code':
        return content[1]
    return plain(content[1] if kind == 'Link' else content)


def reading_order(toc):
    yield 'preface', ROOT / 'PREFACE.md'
    yield 'guide', ROOT / 'GUIDE.md'
    for kind, value in walk(toc['blocks']):
        if kind != 'Header':
            continue
        level, _, title = value
        name = plain(title)
        if level == 2 and (name.startswith('Part ') or name == 'Appendices'):
            if name.startswith('Part VII '):
                yield 'lab', ROOT / 'LAB.md'
            yield 'part', name
            if name.startswith('Part III '):
                yield 'map', ROOT / 'MAP.md'
        elif title and title[0]['t'] == 'Link':
            path = ROOT / unquote(title[0]['c'][2][0])
            if level == 2 and path.name == 'EPILOGUE.md':
                yield 'epilogue', path
            elif level == 3 and path.name == 'README.md':
                yield path.parent.name.split('-')[0], path
    for name in ('BIBLIOGRAPHY', 'GLOSSARY', 'FIGURES', 'SUBJECT', 'AUTHOR'):
        yield name.lower(), ROOT / (name + '.md')


def asset(path, image):
    return (path.parent / unquote(image[2][0])).resolve()


def index(docs, work):
    art = work / 'art'
    art.mkdir()
    anchors, figures = {}, {}
    for path, (key, blocks) in docs.items():
        local = {}
        for kind, value in walk(blocks):
            if kind == 'Header':
                level, attr, _ = value
                old = attr[0]
                attr[0] = 'book-' + key if level == 1 else key + '--' + old
                local[old] = attr[0]
            elif kind == 'Image':
                original = asset(path, value)
                if not original.is_relative_to(ROOT) or original.suffix != '.svg':
                    raise ValueError(f'Expected a local SVG: {original}')
                if original not in figures:
                    name = f'figure-{len(figures) + 1:02}'
                    subprocess.run(['rsvg-convert', '-f', 'pdf', original, '-o', art / (name + '.pdf')], check=True)
                    figures[original] = name
        anchors[path] = ('book-' + key, local)
    return anchors, figures


def number_blocks(key, blocks, *, print_edition=False):
    """Number visible heads after slug generation so published fragments stay valid."""
    if not re.fullmatch(r'\d+|[a-e]|lab', key):
        return
    prefix = key.lstrip('0').upper()
    section = table = 0
    for kind, value in walk(blocks):
        if kind == 'Header' and value[0] == 2:
            section += 1
            number = f'{prefix}.{section} '
            if not plain(value[2]).startswith(number):
                value[2][:0] = [node('Str', number.strip()), {'t': 'Space'}]
        if kind == 'Table':
            table += 1
            label = f'Table {prefix}.{table}'
            if print_edition:
                # Use the repeating longtable head, so a page break cannot orphan the number.
                cell = value[3][1][0][1][0][-1][0]['c']
                cell[:0] = [latex(r'{\scriptsize\sffamily\color{BookBlue}' + label + r'}\newline{}', True)]
            else:
                value[1][1] = [node('Plain', [node('Str', label)])]


def size_table(table):
    columns = table[2]
    if not any(width['t'] == 'ColWidthDefault' for _, width in columns):
        return
    # Give prose columns more room, without letting a single long cell dominate.
    widths = [0] * len(columns)
    rows = table[3][1] + [row for body in table[4] for row in body[2] + body[3]]
    for row in rows:
        for i, cell in enumerate(row[1]):
            text = ' '.join(plain(b.get('c')) for b in cell[-1])
            widths[i] = max(widths[i], len(text))
    weights = [max(2.8, min(15, w ** .57)) for w in widths]
    total = sum(weights)
    for column, weight in zip(columns, weights):
        column[1] = node('ColWidth', weight / total)


def wrap_code(attr, code):
    # Long identifiers may break, but a break must not eat a visible space.
    items = [latex(r'{\ttfamily ', True)]
    # Do not split a short decimal address at an arbitrary character inside a range.
    chunks = re.findall(r'\d{1,10}|[^\d]{1,8}', code)
    for i, chunk in enumerate(chunks):
        if i:
            items.append(latex(r'\allowbreak{}', True))
        for token in re.split(r'( +)', chunk):
            if token.startswith(' '):
                items.extend(latex(r'\ ', True) for _ in token)
            elif token:
                items.append(node('Str', token))
    items.append(latex('}', True))
    return node('Span', [attr, items])


def rewrite(value, path, anchors, figures):
    if isinstance(value, list):
        for i, child in enumerate(value):
            value[i] = rewrite(child, path, anchors, figures)
        return value
    if not isinstance(value, dict) or 'c' not in value:
        return value
    kind, content = value['t'], value['c']
    if kind == 'Header':
        return value
    if kind == 'Code' and len(content[1]) >= 9:
        return wrap_code(*content)
    if kind == 'Table':
        size_table(content)
    if kind == 'Link':
        url = urlsplit(content[2][0])
        if not url.scheme and not url.netloc:
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if target in anchors:
                base, local = anchors[target]
                dest = local[unquote(url.fragment)] if url.fragment else base
            elif target in figures:
                dest = figures[target]
            else:
                # The reading PDF packages exercise files separately from page destinations.
                return node('Span', [content[0], rewrite(content[1], path, anchors, figures)])
            content[2][0] = '#' + dest
            if path.name in ('SUBJECT.md', 'MAP.md'):
                separator = r' (p.~\pageref*{' if path.name == 'MAP.md' else r'~\pageref*{'
                content[1].append(latex(separator + dest + ('})' if path.name == 'MAP.md' else '}'), True))
    value['c'] = rewrite(content, path, anchors, figures)
    return value


def figure_folios(block, placements):
    """Link every occurrence, including diagrams shared across chapters."""
    table = block['c']
    for body in table[4]:
        for _, cells in body[3]:
            for cell in cells[:2]:
                inlines = cell[-1][0]['c']
                title = plain(inlines)
                if not re.match(r'^(?:[0-9]+|E)\.\d+(?:$|:|,)', title):
                    continue
                labels = re.findall(r'(?:[0-9]+|E)\.\d+', title.split(':')[0])
                if title.startswith(labels[0] + ':'):
                    inlines.append(latex(r' (p.~\pageref{plate-' + labels[0] + '})', True))
                else:
                    cell[-1][0]['c'] = [latex(r' \newline '.join(
                        label + r' (p.~\pageref{plate-' + label + '})' for label in labels), True)]
                for label in labels:
                    placements.remove(label)
                break


def assemble(work: Path):
    toc = read(ROOT / 'README.md')
    pieces = list(reading_order(toc))
    docs = {path: (key, read(path)['blocks']) for key, path in pieces if key != 'part'}
    anchors, figures = index(docs, work)
    out, seen, placements = [], set(), set()
    for key, path in pieces:
        if key == 'part':
            title, _, subtitle = path.replace('&', r'\&').partition(' — ')
            out.append(latex(r'\BookDivider{' + title + '}{' + subtitle + '}'))
            continue
        _, blocks = docs[path]
        number_blocks(key, blocks, print_edition=True)
        if key == 'author':
            out.append(latex(r'\begingroup\hypersetup{urlcolor=black}'))
        if key in ('preface', 'epilogue'):
            heading = next(b for b in blocks if b['t'] == 'Header')
            heading['c'][2].insert(0, node('Str', key.title() + ': '))
        i = 0
        while i < len(blocks):
            block = blocks[i]
            i += 1
            if key == 'figures' and block['t'] == 'Table':
                figure_folios(block, placements)
            if block['t'] == 'Header' and block['c'][0] == 1:
                title = plain(block['c'][2])
                out.append(block)
                out.append(latex(r'\markboth{' + title.replace('&', r'\&') + '}{}'))
                continue
            image = None
            if block['t'] in ('Figure', 'Para', 'Plain'):
                image = next((v for k, v in walk(block) if k == 'Image'), None)
            if image is None:
                out.append(rewrite(block, path, anchors, figures))
                continue
            name = figures[asset(path, image)]
            # Anchor reused figures at the first occurrence. Keep the caption with the image.
            out.append(latex(r'\begin{center}\begin{minipage}{\linewidth}\centering'))
            if name not in seen:
                out.append(latex(r'\phantomsection\label{' + name + '}'))
                seen.add(name)
            out.append(latex(r'\includegraphics[width=\linewidth,height=.64\textheight,keepaspectratio]{art/'
                             + name + r'.pdf}\par\smallskip\raggedright\small'))
            if (i < len(blocks) and blocks[i]['t'] in ('Para', 'Plain')
                    and plain(blocks[i]['c']).startswith('Figure ')):
                caption = blocks[i]
                label = re.match(r'Figure ([0-9E]+\.\d+)\.', plain(caption['c']))[1]
                if label in placements:
                    raise ValueError(f'Duplicate figure number: {label}')
                placements.add(label)
                out.append(latex(r'\phantomsection\label{plate-' + label + '}'))
                i += 1
            else:
                caption = node('Para', image[1])
            out.append(rewrite(caption, path, anchors, figures))
            out.append(latex(r'\end{minipage}\end{center}'))
        if key == 'author':
            out.append(latex(r'\endgroup'))
    if placements:
        raise ValueError(f'Figure numbers missing from FIGURES.md: {sorted(placements)}')
    if not figures or seen != set(figures.values()):
        raise ValueError('Expected each illustration in a standalone figure block')
    document = {'pandoc-api-version': toc['pandoc-api-version'], 'meta': {}, 'blocks': out}
    subprocess.run(['pandoc', '-f', 'json', '-t', 'latex', '--top-level-division=chapter', '-o', 'chapters.tex'],
                   input=json.dumps(document, ensure_ascii=False).encode(), check=True, cwd=work)
    print(f'{len(docs)} text sections, {len(pieces) - len(docs)} dividers, {len(seen)} vector figures')
