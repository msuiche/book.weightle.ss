"""Exercise the production receiver without publishing or loading credentials."""
import hashlib
import io
from pathlib import Path
import runpy
import sys
import tarfile
import tempfile

unpack = runpy.run_path(str(Path(__file__).with_name('publish.py')))['unpack']


def extract(data, folder):
    unpack(data, hashlib.sha256(data).hexdigest(), folder)


def check(path):
    data = path.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        extract(data, root)
        assert {p.name for p in root.iterdir()} == {'index.html', 'strata-front.webp', 'favicon.ico'}
        html = (root / 'index.html').read_text().lower()
        assert 'src="/strata-front.webp"' in html and '<script' not in html and '/book/' not in html

    # Even an archive with a valid digest and an otherwise complete cover must fail closed.
    tampered = io.BytesIO(data)
    with tarfile.open(fileobj=tampered, mode='a') as tar:
        item = tarfile.TarInfo('book/README.md')
        item.size = 5
        tar.addfile(item, io.BytesIO(b'draft'))
    with tempfile.TemporaryDirectory() as tmp:
        try:
            extract(tampered.getvalue(), Path(tmp))
        except ValueError:
            return
        raise AssertionError('Receiver accepted a manuscript file')


if __name__ == '__main__':
    check(Path(sys.argv[1]))
