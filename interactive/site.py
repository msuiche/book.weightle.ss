"""Preview the live Markdown reader, or copy just its public files for static hosting."""

import argparse
import io
import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'tools'))
from audit_manuscript import SUPPLEMENTS
from book_revision import revision_label
from diagram_motion import STYLE, templates
SHELL = ('index.html', 'favicon.ico', 'reader.css', 'reader.js', 'pages.js', 'markdown.js')
BOOK_FILES = json.loads((HERE / 'book-files.json').read_text())


def public_files():
    epub = ROOT / 'Model-Internals.epub'
    if epub.is_file() and not epub.is_symlink():
        yield epub.name, epub
    for name in SHELL:
        yield name, HERE / name
    for path in (HERE / 'lib').glob('*'):
        if path.is_file() and not path.is_symlink():
            yield 'lib/' + path.name, path
    for pattern in BOOK_FILES:
        for path in ROOT.glob(pattern):
            if path.is_file() and path.resolve() == path:
                yield 'book/' + path.relative_to(ROOT).as_posix(), path


def reader_html(files):
    diagrams = (path for key, path in files.items() if key.startswith('book/') and key.endswith('.svg'))
    html = files['index.html'].read_text(encoding='utf-8')
    html = html.replace('<!-- book revision -->', revision_label())
    if 'Model-Internals.epub' in files:
        html = html.replace('title="Download EPUB" hidden', 'title="Download EPUB"')
    return html.replace('</head>', STYLE + '</head>').replace('<!-- diagram traces -->', templates(diagrams)).encode()


class Reader(SimpleHTTPRequestHandler):
    def send_head(self):
        path = unquote(urlsplit(self.path).path).removeprefix('/') or 'index.html'
        if path not in self.server.files and path.startswith('book/'):
            # Pick up newly added chapters and figures on refresh.
            self.server.files = dict(public_files())
        self.file = self.server.files.get(path)
        if not self.file or self.file.is_symlink():
            return self.send_error(404)
        if path == 'index.html':
            html = reader_html(self.server.files)
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(html)))
            self.end_headers()
            return io.BytesIO(html)
        # Two edits within a second share HTTP's coarse Last-Modified value.
        if self.file.suffix == '.md':
            del self.headers['If-Modified-Since']
        return super().send_head()

    def translate_path(self, path):
        return str(self.file)

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('X-Content-Type-Options', 'nosniff')
        if self.path == '/Model-Internals.epub':
            self.send_header('Content-Disposition', 'attachment; filename="Model-Internals.epub"')
        if self.path.endswith('.svg'):
            self.send_header('Content-Security-Policy', "default-src 'none'; style-src 'unsafe-inline'; sandbox")
        super().end_headers()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', action='store_true', help='Copy web files and raw Markdown to dist/')
    parser.add_argument('--port', type=int, default=4173)
    args = parser.parse_args()
    files = dict(public_files())
    if args.export:
        dest = HERE/'dist'
        with TemporaryDirectory(dir=HERE) as tmp:
            stage = Path(tmp)/'site'
            for key, path in files.items():
                if key == 'book/' + path.name and path.name in SUPPLEMENTS:
                    continue
                target = stage/key
                target.parent.mkdir(parents=True, exist_ok=True)
                if key == 'index.html':
                    target.write_bytes(reader_html(files))
                elif key == 'book/README.md':
                    # The source checkout has build tools; the public book contains only reading material.
                    contents, _, _ = path.read_bytes().partition(b'<!-- publishing instructions -->')
                    # Keep the book's unnumbered guides in the public contents file.
                    # The publication receiver only accepts the original set of front matter.
                    with target.open('wb') as out:
                        out.write(contents.rstrip() + b'\n')
                        for name in SUPPLEMENTS:
                            out.write(f'\n<!-- supplement {name} -->\n'.encode())
                            out.write(files['book/' + name].read_bytes())
                else:
                    shutil.copyfile(path, target)
            if dest.exists():
                dest.rename(Path(tmp)/'old')
            stage.rename(dest)
        print(f'Copied {len(files)} public assets to {dest}. Chapter Markdown remains unmodified.')
    else:
        with ThreadingHTTPServer(('127.0.0.1',args.port), Reader) as server:
            server.files = files
            print(f'Live reader: http://127.0.0.1:{server.server_port}/', flush=True)
            server.serve_forever()


if __name__ == '__main__':
    main()
