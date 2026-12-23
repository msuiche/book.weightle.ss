// Run only to update the reader dependencies. No manuscript is processed here.
import { build } from 'esbuild';
import { copyFile, mkdir, readFile, readdir, writeFile } from 'node:fs/promises';

await mkdir('lib', { recursive: true });
await build({
  stdin: {
    contents: `export {default as MarkdownIt} from 'markdown-it';
    export {katex} from '@mdit/plugin-katex';
    import Prism from 'prismjs/components/prism-core.js';
    import 'prismjs/components/prism-python.js';
    Prism.manual = true;
    export const highlightPython = code => Prism.highlight(code, Prism.languages.python, 'python');`,
    resolveDir: process.cwd(),
  },
  bundle: true,
  platform: 'browser',
  target: 'es2022',
  format: 'esm',
  minify: true,
  outfile: 'lib/deps.js',
  legalComments: 'inline',
});
const licenses = [];
const { packages } = JSON.parse(await readFile('package-lock.json', 'utf8'));
for (const [pkg, info] of Object.entries(packages)) {
  if (!pkg || info.optional || pkg === 'node_modules/esbuild') continue;
  const file = (await readdir(pkg)).find((name) => /^license(\.|-|$)/i.test(name));
  if (!file) throw new Error('Missing license: ' + pkg);
  licenses.push(`${pkg.slice(13)} ${info.version}\n\n${await readFile(pkg + '/' + file, 'utf8')}`);
}
await writeFile('lib/licenses.txt', licenses.join('\n\n'));
for (const [name, path] of Object.entries({
  inter: '@fontsource-variable/inter/files/inter-latin-wght-normal',
  serif: '@fontsource-variable/source-serif-4/files/source-serif-4-latin-wght-normal',
  italic: '@fontsource-variable/source-serif-4/files/source-serif-4-latin-wght-italic',
  mono: '@fontsource/jetbrains-mono/files/jetbrains-mono-latin-400-normal',
}))
  await copyFile(`node_modules/${path}.woff2`, `lib/${name}.woff2`);
await copyFile('../print/weightless-feather.png', 'lib/feather.png');
