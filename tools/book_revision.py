"""Build the edition line from the commit that supplied the book, never the build clock."""

from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def revision_label():
    record = os.environ.get('BOOK_REVISION')
    if record is None:
        # An authoring checkout may track a separate publication repository.
        if not (ROOT / '.git').exists():
            raise ValueError('Building an archive requires BOOK_REVISION="<commit SHA> <ISO committer timestamp>"')
        repo = subprocess.check_output(
            ['git', 'config', '--local', '--default', '.', '--get', 'book.revisionSource'],
            cwd=ROOT, text=True,
        ).strip()
        record = subprocess.check_output(
            ['git', 'log', '-1', '--no-show-signature', '--format=%H %cI', 'HEAD'],
            cwd=ROOT / repo, text=True,
        ).strip()
    sha, _, timestamp = record.partition(' ')
    if not re.fullmatch(r'[0-9a-f]{40}', sha):
        raise ValueError('Expected a full Git commit SHA in BOOK_REVISION')
    committed = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
    if committed.tzinfo is None:
        raise ValueError('The commit timestamp must include its time zone')
    return f'{sha[:12]} · {committed.astimezone(timezone.utc).date().isoformat()}'
