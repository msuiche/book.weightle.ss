"""Package the public reading sources, evidence and exercises for one printing."""
import csv
from hashlib import sha256
import io
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from audit_manuscript import ROOT, reader_files, walk
from book_revision import revision_label
from manuscript import number_blocks, plain, read


def concordance(path, writer):
    """Resolve reference-style links too, without exposing authoring paths."""
    relative = path.relative_to(ROOT)
    key = path.parent.name.split('-')[0] if path.parent != ROOT else path.stem.lower()
    blocks = read(path)['blocks']
    number_blocks(key, blocks)
    title = section = ''
    for i, block in enumerate(blocks):
        kind, value = block['t'], block.get('c')
        if kind == 'Header':
            if value[0] == 1:
                title = plain(value[2])
            section = plain(value[2])
        links = [(k, v) for k, v in walk(block) if k in ('Image', 'Link')]
        if not links:
            continue
        if kind == 'Table':
            locator = plain(value[1][1])
        else:
            caption = blocks[i+1] if links[0][0] == 'Image' else block
            match = re.match(r'Figure ([0-9E]+\.\d+)\.', plain(caption['c']))
            locator = 'Figure ' + match[1] if match else ''
        for tag, link in links:
            url = link[2][0]
            parsed = urlsplit(url)
            if not parsed.scheme:
                target = (path.parent / unquote(parsed.path)).resolve() if parsed.path else path
                if target.suffix == '.md':
                    continue
                url = target.relative_to(ROOT).as_posix()
            writer.writerow([title, section, locator, plain(link[1]), url, relative])


def exercise_archive():
    buffer = io.BytesIO()
    sources = io.StringIO()
    writer = csv.writer(sources, delimiter='\t', lineterminator='\n')
    writer.writerow(['Chapter', 'Section', 'Table or figure', 'Label', 'Address or file', 'Reading source'])
    sums = []
    with ZipFile(buffer, 'w') as archive:
        def add(name, data):
            # Timestamps and mode must not vary with the checkout or source tarball.
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED)
            sums.append(f'{sha256(data).hexdigest()}  {name}\n')

        add('REVISION.txt', (revision_label() + '\n').encode())
        for path in sorted(reader_files()):
            data = path.read_bytes()
            if path == ROOT / 'README.md':
                data = data.partition(b'<!-- publishing instructions -->')[0]
            elif path.suffix == '.md':
                concordance(path, writer)
            add(path.relative_to(ROOT).as_posix(), data)
        add('SOURCES.tsv', sources.getvalue().encode())
        add('SHA256SUMS', ''.join(sums).encode())
    return buffer.getvalue()


if __name__ == '__main__':
    Path(sys.argv[1]).write_bytes(exercise_archive())
