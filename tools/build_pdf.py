# /// script
# requires-python = ">=3.12"
# dependencies = ["pikepdf==10.18.5", "pillow==13.0.0", "pymupdf==1.28.2", "reportlab==5.1.3"]
# ///
"""Build Model Internals from Markdown. Run: uv run tools/build_pdf.py [--reading-only]."""

import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory

import audit_manuscript
import lulu_print
import manuscript


# BasicTeX omits these two extensions. Only unpack verified TeX Live runtime files.
TEX_PACKAGES = {
    'fvextra': 'd466fcc7ac073a7d3831523b0d8a954c9d220072572900143d9a75611af3525b',
    'lualatex-math': '244c0a4256ddcfdf3475f798eb98afb7e175c5c7232b4a83b302b8d9bafbcf63',
}


def tex_environment():
    tree = lulu_print.CACHE / 'texmf'
    env = dict(os.environ, TEXMFHOME=str(tree))
    for name, digest in TEX_PACKAGES.items():
        if subprocess.run(['kpsewhich', name + '.sty'], env=env, stdout=subprocess.DEVNULL).returncode == 0:
            continue
        url = f'https://mirrors.ctan.org/systems/texlive/tlnet/archive/{name}.tar.xz'
        data = subprocess.check_output(['curl', '-fsSL', '--max-time', '45', url])
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'TeX Live archive changed. Install {name} with tlmgr before building.')
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:xz') as archive:
            for member in archive:
                if member.isfile() and member.name.startswith('tex/'):
                    archive.extract(member, tree, filter='data')
    return env


def typeset(work):
    env = tex_environment()
    manuscript.assemble(work)
    shutil.copyfile(Path(__file__).with_name('book.tex'), work / 'book.tex')
    # The first pass writes the TOC. A further pass is needed only if the references change.
    for run in range(3):
        result = subprocess.run(['lualatex', '-halt-on-error', '-interaction=nonstopmode', 'book.tex'],
                                cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(result.stdout.decode(errors='replace')[-4000:])
        log = (work / 'book.log').read_text(errors='replace')
        if run and 'Rerun to get' not in log:
            break
    else:
        raise RuntimeError('Unstable LaTeX references after three passes')
    errors = [line for line in log.splitlines() if line.startswith(('Overfull', 'Missing character:'))
              or 'undefined references' in line]
    if errors:
        raise ValueError('\n'.join(errors))
    return work / 'book.pdf'


def main():
    args = lulu_print.options(__doc__).parse_args()
    commands = ['pandoc', 'rsvg-convert', 'lualatex', 'kpsewhich', 'qpdf', 'curl']
    if not args.reading_only:
        commands.extend(['gs', 'pdffonts'])
    missing = [cmd for cmd in commands if not shutil.which(cmd)]
    if missing:
        raise SystemExit('Missing build tools: ' + ', '.join(missing) + '. See README.md.')
    if audit_manuscript.main():
        raise SystemExit('Fix the manuscript audit errors before publishing.')
    lulu_print.CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=lulu_print.CACHE) as directory:
        work = Path(directory)
        args.source = typeset(work)
        lulu_print.publish(args, work)


if __name__ == '__main__':
    main()
