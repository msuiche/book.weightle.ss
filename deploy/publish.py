#!/usr/bin/python3 -I
"""Root-installed SSH forced command, run as the unprivileged book publisher."""
import fcntl
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path('/srv/wl-book-releases')
CURRENT = ROOT / 'current'
PREVIOUS = ROOT / 'previous'
LIMIT = 16 * 1024 * 1024
SHELL = {
    'index.html', 'read.html', 'reader.css', 'reader.js', 'pages.js', 'markdown.js', 'favicon.ico',
    'lib/deps.js', 'lib/licenses.txt', 'lib/feather.png', 'lib/github.svg', 'lib/strata-front.webp',
    'lib/strata-title.webp', 'lib/strata-back.webp', 'lib/inter.woff2', 'lib/italic.woff2',
    'lib/mono.woff2', 'lib/serif.woff2',
}
FRONT = {'book/' + name + '.md' for name in (
    'README', 'ACKNOWLEDGMENTS', 'FOREWORD', 'PREFACE', 'EPILOGUE',
    'BIBLIOGRAPHY', 'GLOSSARY', 'FIGURES', 'AUTHOR',
)}
CHAPTER = r'book/part-[0-9]{2}-[a-z0-9-]+/[0-9]{2}-[a-z0-9-]+/'
ASSET = re.compile(
    r'Model-Internals\.epub|'
    r'lib/model-internals\.png|'
    r'lib/Model-Internals-examples-[0-9a-f]{12}\.zip|'
    r'book/figures/[\w-]+\.(?:svg|mmd)|'
    r'book/appendices/[a-e]-[a-z0-9-]+/README\.md|'
    + CHAPTER + r'(?:README\.md|figures/[\w-]+\.(?:svg|mmd)|code/[\w-]+\.py|'
    r'data/(?:[\w-]+/)*[\w-]+\.(?:csv|json|npz))'
)


def unpack(data, digest, folder):
    if len(data) > LIMIT or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Invalid release digest or size')
    pending = SHELL | FRONT
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:') as archive:
        for index, entry in enumerate(archive):
            if index >= 1500 or entry.type != tarfile.REGTYPE or entry.sparse is not None:
                raise ValueError('Invalid release entry')
            if entry.name not in pending and not ASSET.fullmatch(entry.name):
                raise ValueError('Unpublished path')
            if not 0 < entry.size <= 8 * 1024 * 1024:
                raise ValueError('Invalid file size')
            pending.discard(entry.name)
            dest = folder / entry.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(entry) as source, dest.open('xb') as target:
                shutil.copyfileobj(source, target)
    if pending or len(list(folder.glob('book/part-*/*/README.md'))) != 37 or len(list(folder.glob('book/appendices/*/README.md'))) != 5:
        raise ValueError('Incomplete book')


def switch(link, target):
    pending = ROOT / '.switch'
    pending.unlink(missing_ok=True)
    pending.symlink_to(target.name)
    os.replace(pending, link)


def verify(release):
    for name in ('index.html', 'reader.js', 'read.html', 'book/README.md', 'book/ACKNOWLEDGMENTS.md', 'lib/strata-front.webp'):
        path = '' if name == 'index.html' else name
        response = subprocess.check_output([
            '/usr/bin/curl', '-q', '-fsS', '--max-time', '10', '--noproxy', '*',
            '--resolve', 'book.weightle.ss:443:127.0.0.1', 'https://book.weightle.ss/' + path,
        ], stderr=subprocess.DEVNULL)
        if response != (release / name).read_bytes():
            raise ValueError('Served bytes differ from release')


def publish(commit, digest):
    previous = CURRENT.resolve(strict=True) if CURRENT.is_symlink() else None
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        folder = Path(temp) / 'site'
        folder.mkdir()
        unpack(sys.stdin.buffer.read(LIMIT + 1), digest, folder)
        release = ROOT / (commit + '-' + os.urandom(6).hex())
        folder.rename(release)
    if previous:
        switch(PREVIOUS, previous)
    switch(CURRENT, release)
    try:
        verify(release)
    except (OSError, ValueError, subprocess.CalledProcessError):
        if previous:
            switch(CURRENT, previous)
        raise
    old = sorted((p for p in ROOT.iterdir() if re.fullmatch('[0-9a-f]{40}-[0-9a-f]{12}', p.name)),
                 key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for path in old[5:]:
        if path not in (previous, release):
            shutil.rmtree(path)


if __name__ == '__main__':
    match = re.fullmatch(r'publish ([0-9a-f]{40}) ([0-9a-f]{64})', os.environ.get('SSH_ORIGINAL_COMMAND', ''))
    if not match:
        sys.exit('Only static book releases accepted')
    os.umask(0o022)
    signal.alarm(120)
    with (ROOT / '.publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        publish(*match.groups())
