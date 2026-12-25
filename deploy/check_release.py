"""Exercise the production receiver without publishing or loading credentials."""
import hashlib
import io
import os
from base64 import b64decode
import re
from zipfile import ZipFile
from pathlib import Path
import runpy
import sys
import tarfile
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from book_revision import revision_label
from examples import exercise_archive

unpack = runpy.run_path(str(Path(__file__).with_name('publish.py')))['unpack']


def extract(data, folder):
    unpack(data, hashlib.sha256(data).hexdigest(), folder)


def check(path):
    data = path.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        extract(data, root)
        html = (root / 'index.html').read_text()
        assert 'src="./reader.js"' in html and 'href="./read.html"' in html
        continuous = (root / 'read.html').read_text()
        assert '<script' not in continuous and continuous.count('<article id=') == 54
        toc = (root / 'book' / 'README.md').read_text()
        for name in ('guide', 'map', 'lab', 'subject'):
            assert f'<!-- supplement {name.upper()}.md -->' in toc
            assert f'<article id="section-{name}">' in continuous
        assert 'id="examples"' in continuous and 'data:application/zip;base64,' in continuous
        for figure in (root / 'book').rglob('*.svg'):
            src = figure.relative_to(root).as_posix()
            assert f'<img src="{src}"' in continuous, src
        revision = revision_label()
        assert f'id="{revision.split()[0]}"' in continuous
        with ZipFile(root / 'Model-Internals.epub') as epub:
            assert epub.read('mimetype') == b'application/epub+zip'
            assert epub.testzip() is None
            assert f'https://book.weightle.ss/read.html#{revision.split()[0]}' in epub.read('EPUB/content.opf').decode()
        versions = [revision.split()[0]]
        for archive in filter(None, os.environ.get('BOOK_PRINT_ARCHIVE', '').split(os.pathsep)):
            with ZipFile(archive) as frozen:
                versions.append(frozen.read('REVISION.txt').decode().split()[0])
        shared = re.search(fr'<div id="{versions[0]}"><p id="([0-9a-f]{{12}})">', continuous)
        if shared:
            assert shared[1] in versions[1:]
            versions.pop(0)
        for version in versions:
            match = re.search(fr'id="{version}"><a download="[^"]+" href="data:application/zip;base64,([^"]+)"', continuous)
            assert match, version
            with ZipFile(io.BytesIO(b64decode(match[1], validate=True))) as companion:
                assert companion.read('REVISION.txt').decode().startswith(version + ' ')
                assert b'Figure 7.1' in companion.read('SOURCES.tsv')
                if shared and version == shared[1]:
                    with ZipFile(io.BytesIO(exercise_archive())) as current:
                        assert set(companion.namelist()) == set(current.namelist())
                        for name in set(current.namelist()) - {'REVISION.txt', 'SHA256SUMS'}:
                            assert companion.read(name) == current.read(name), name
                for row in companion.read('SHA256SUMS').decode().splitlines():
                    digest, name = row.split('  ', 1)
                    assert hashlib.sha256(companion.read(name)).hexdigest() == digest, name
        for edition in (html, continuous):
            assert 'href="./Model-Internals.epub" download type="application/epub+zip"' in edition
            assert edition.count(f'<span class="revision">{revision}</span>') == 1
            assert 'href="https://github.com/msuiche/book.weightle.ss"' in edition
            assert 'lib/github.svg' in edition
        for part in (root / 'book').glob('part-*/*/README.md'):
            title = part.read_text().splitlines()[0].removeprefix('# ')
            assert title in continuous, title

    # A valid digest must not authorize a private research ledger.
    tampered = io.BytesIO(data)
    with tarfile.open(fileobj=tampered, mode='a') as tar:
        item = tarfile.TarInfo('book/part-01-foundations/01-checkpoint-anatomy/notes.md')
        item.size = 5
        tar.addfile(item, io.BytesIO(b'draft'))
    with tempfile.TemporaryDirectory() as tmp:
        try:
            extract(tampered.getvalue(), Path(tmp))
        except ValueError:
            return
        raise AssertionError('Receiver accepted private research notes')


if __name__ == '__main__':
    check(Path(sys.argv[1]))
