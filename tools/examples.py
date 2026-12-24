"""Build the same portable exercise bundle for the reading PDF and web edition."""
import io
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from audit_manuscript import ROOT, reader_files
from book_revision import revision_label


def exercise_archive():
    buffer = io.BytesIO()
    with ZipFile(buffer, 'w') as archive:
        # A checkout or a source tarball can give the same files different mtimes.
        def add(name, data):
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED)

        add('REVISION.txt', revision_label() + '\n')
        for path in sorted(reader_files()):
            data = path.read_bytes()
            if path == ROOT / 'README.md':
                data = data.partition(b'<!-- publishing instructions -->')[0]
            add(path.relative_to(ROOT).as_posix(), data)
    return buffer.getvalue()
