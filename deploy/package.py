"""Pack only the fresh static export, never the checkout or its print files."""
from pathlib import Path
import sys
import tarfile

DIST = Path(__file__).resolve().parents[1] / 'interactive' / 'dist'


def main():
    with tarfile.open(sys.argv[1], 'x:', format=tarfile.USTAR_FORMAT) as archive:
        for path in sorted(DIST.rglob('*')):
            if path.resolve() != path:
                raise ValueError('Symlink in static export')
            if path.is_dir():
                continue
            if not path.is_file():
                raise ValueError('Not a static file')
            entry = tarfile.TarInfo(path.relative_to(DIST).as_posix())
            entry.size = path.stat().st_size
            with path.open('rb') as data:
                archive.addfile(entry, data)


if __name__ == '__main__':
    main()
