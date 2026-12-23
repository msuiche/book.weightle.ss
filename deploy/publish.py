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
LIMIT = 2 * 1024 * 1024
# A full release needs a deliberate change here and in Caddy, outside Actions.
FILES = {'index.html': (16384, b'<!doctype html>'), 'strata-front.webp': (1048576, b'RIFF'),
         'favicon.ico': (65536, b'\x00\x00\x01\x00')}


def unpack(data, digest, folder):
    if len(data) > LIMIT or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Invalid release digest or size')
    pending = FILES.copy()
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:') as archive:
        for entry in archive:
            if entry.name not in pending or entry.type != tarfile.REGTYPE or entry.sparse is not None:
                raise ValueError('Invalid release entry')
            limit, magic = pending.pop(entry.name)
            if not 0 < entry.size <= limit:
                raise ValueError('Invalid file size')
            with archive.extractfile(entry) as source:
                body = source.read()
            if not body.startswith(magic) or len(body) != entry.size:
                raise ValueError('Invalid file content')
            (folder / entry.name).write_bytes(body)
    if pending:
        raise ValueError('Incomplete release')


def switch(link, target):
    pending = ROOT / '.switch'
    pending.unlink(missing_ok=True)
    pending.symlink_to(target.name)
    os.replace(pending, link)


def verify(release):
    for name in FILES:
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
    # First publication precedes Caddy activation and certificate issuance.
    if previous:
        try:
            verify(release)
        except (OSError, ValueError, subprocess.CalledProcessError):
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
        sys.exit('Only cover releases accepted')
    os.umask(0o022)
    signal.alarm(120)
    with (ROOT / '.publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        publish(*match.groups())
