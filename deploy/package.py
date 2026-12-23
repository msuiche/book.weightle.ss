"""Package the public cover only. The private reader export is never an input."""
import io
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
COVER = (
    ROOT / 'cover/index.html',
    ROOT / 'interactive/lib/strata-front.webp',
    ROOT / 'interactive/favicon.ico',
)


def main():
    with tarfile.open(sys.argv[1], 'x:', format=tarfile.USTAR_FORMAT) as archive:
        for path in COVER:
            if not path.is_file() or path.resolve() != path or not 0 < path.stat().st_size <= 1024 * 1024:
                raise ValueError(f'Invalid cover asset: {path.name}')
            data = path.read_bytes()
            entry = tarfile.TarInfo(path.name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))


if __name__ == '__main__':
    main()
