import { MarkdownIt, highlightPython, katex } from './lib/deps.js';

// The reader and the book can be deployed to different origins. Only this
// setting, never URL parameters or chapter text, determines the content root.
const root = new URL(document.querySelector('meta[name=book-root]').content, document.baseURI);
const pathMap = new Map();
const md = new MarkdownIt({
  html: false,
  linkify: false,
  typographer: false,
  highlight(code, language) {
    // An empty result leaves other fences to MarkdownIt's normal escaping.
    return /^(?:python3?|py)$/i.test(language) ? highlightPython(code) : '';
  },
}).use(katex, {
  output: 'mathml',
  trust: false,
  throwOnError: false,
  maxSize: 16,
});

function bookURL(relative, base = root) {
  const url = new URL(relative, base);
  if (!url.href.startsWith(root.href) || !['http:', 'https:'].includes(url.protocol)) {
    throw new Error('Invalid book asset: ' + relative);
  }
  return url;
}

md.renderer.rules.image = (tokens, index, options, env, renderer) => {
  const token = tokens[index];
  const image = bookURL(token.attrGet('src'), env.url);
  if (!image.pathname.endsWith('.svg')) throw new Error('Expected an SVG illustration');
  token.attrSet('src', image.href);
  token.attrSet('alt', renderer.renderInlineAsText(token.children, options, env));
  return renderer.renderToken(tokens, index, options);
};

async function fetchText(url) {
  const response = await fetch(url, { cache: 'no-cache' });
  if (!response.ok || response.headers.get('content-type')?.startsWith('text/html')) {
    throw new Error(`Cannot load ${url.pathname} (${response.status})`);
  }
  return response.text();
}

function order(text) {
  const opening = 'Opening pages';
  const entries = [];
  function add(key, part, file) {
    const url = bookURL(file);
    if (pathMap.has(url.href)) throw new Error('Repeated chapter: ' + file);
    pathMap.set(url.href, key);
    entries.push({ key, part, url });
  }
  for (const key of ['acknowledgments', 'foreword', 'preface', 'guide']) add(key, opening, key.toUpperCase() + '.md');
  let part;
  const tokens = md.parse(text, {});
  for (const [i, token] of tokens.entries()) {
    if (token.type !== 'heading_open') continue;
    const inline = tokens[i + 1];
    const href = inline.children.find((t) => t.type === 'link_open')?.attrGet('href');
    if (token.tag === 'h2') {
      if (href === 'EPILOGUE.md') add('epilogue', 'Epilogue', href);
      if (inline.content.startsWith('Part VII ')) add('lab', part, 'LAB.md');
      part = /^(Part [IVX]+ — |Appendices$)/.test(inline.content) ? inline.content : null;
      if (part?.startsWith('Part III ')) add('map', part, 'MAP.md');
    } else if (part && token.tag === 'h3' && href) {
      const match = href.match(/^(part-[^/]+|appendices)\/(\d+|[a-e])-[^/]+\/README\.md$/);
      if (!match) throw new Error('Unexpected chapter path: ' + href);
      add(match[1] === 'appendices' ? 'appendix-' + match[2] : 'chapter-' + Number(match[2]), part, href);
    }
  }
  for (const key of ['bibliography', 'glossary', 'figures', 'subject', 'author'])
    add(key, 'Reference', key.toUpperCase() + '.md');
  if (!entries.some((item) => item.key === 'chapter-1')) throw new Error('No chapters in the book index');
  return entries;
}

function resolveLink(link, base) {
  const href = link.getAttribute('href');
  if (/^(?:https?:|mailto:)/i.test(href)) {
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    return;
  }
  const target = bookURL(href, base);
  const section = decodeURIComponent(target.hash.slice(1));
  target.hash = '';
  const key = pathMap.get(target.href);
  if (key) {
    link.href = '#' + key + (section ? '--' + section : '');
  } else if (target.href === bookURL('README.md').href) {
    link.href = '#contents';
  } else if (target.pathname.endsWith('.svg')) {
    link.href = target.href;
    link.className = 'art-link';
  } else if (/\.(csv|json|npz|py|mmd)$/.test(target.pathname)) {
    link.href = target.href;
    link.download = target.pathname.split('/').pop();
  } else {
    throw new Error(`Link outside the book: ${href}`);
  }
}

function foreword(text) {
  const safe = md.utils.escapeHtml;
  const lines = ['<h1>Foreword</h1>'];
  for (const raw of text.split(/\r?\n/)) {
    if (!raw.trim()) continue;
    const words = safe(raw.trim()).replace(/\*([^*]+)\*/g, '<em>$1</em>');
    if (raw.startsWith('--- ')) lines.push(`<h2>${words}</h2>`);
    else if (raw.startsWith('"')) lines.push(`<blockquote>${words}</blockquote>`);
    else {
      const style = raw.startsWith('-- ') ? 'signature' : /^(\d+\.|-) /.test(raw) ? 'point' : '';
      lines.push(`<p class="${style}">${words}</p>`);
    }
  }
  return lines.join('\n');
}

function render({ key, part, url }, text) {
  const article = document.createElement('article');
  article.id = key;
  article.dataset.part = part;
  // Only the library renders markup. Raw author HTML and trusted TeX are disabled.
  const clean = text.replace(/^<a id="[\w-]+"><\/a>\s*$/gm, '');
  article.innerHTML = key === 'foreword' ? foreword(clean) : md.render(clean, { url });
  const h1 = article.querySelector('h1');
  if (!h1) throw new Error('Missing chapter heading: ' + key);
  article.dataset.title = h1.textContent;
  const taken = new Set();
  for (const heading of article.querySelectorAll('h1,h2,h3,h4')) {
    const slug = heading.textContent
      .trim()
      .toLowerCase()
      .replace(/[^\p{L}\p{N}\p{M}\s_-]/gu, '')
      .replace(/\s+/g, '-');
    let id = key + '--' + slug;
    for (let n = 1; taken.has(id); n++) id = key + '--' + slug + '-' + n;
    heading.id = id;
    taken.add(id);
  }
  // Keep section anchors independent of the displayed number, as in the PDF.
  const prefix = key.match(/^(?:(?:chapter|appendix)-)?(\d+|[a-e]|lab)$/)?.[1].toUpperCase();
  if (prefix) {
    article.querySelectorAll('h2').forEach((heading, i) => {
      const label = `${prefix}.${i + 1} `;
      if (!heading.textContent.startsWith(label)) heading.prepend(label);
    });
    article.querySelectorAll('table').forEach((table, i) => {
      table.createCaption().textContent = `Table ${prefix}.${i + 1}`;
    });
  }
  for (const a of article.querySelectorAll('a[href]')) resolveLink(a, url);
  // TeX annotations duplicate every formula in textContent and search snippets.
  for (const annotation of article.querySelectorAll('math annotation')) annotation.remove();
  return article;
}

export async function loadBook(source, progress) {
  const [toc, ...sections] = (await fetchText(bookURL('README.md')))
    .split(/^<!-- supplement ([A-Z]+\.md) -->$/gm);
  const entries = order(toc);
  const bundled = new Map();
  for (let i = 0; i < sections.length; i += 2) bundled.set(bookURL(sections[i]).href, sections[i + 1]);
  const items = new Array(entries.length);
  let cursor = 0,
    done = 0;
  async function worker() {
    while (cursor < entries.length) {
      const slot = cursor++;
      const entry = entries[slot];
      items[slot] = render(entry, bundled.get(entry.url.href) ?? await fetchText(entry.url));
      progress(++done, entries.length);
    }
  }
  await Promise.all(Array.from({ length: 8 }, worker));
  source.replaceChildren(...items);
  await Promise.all(
    [...source.querySelectorAll('img')].map((img) =>
      img.decode().catch(() => {
        throw new Error('Cannot load illustration: ' + img.src.split('/').pop());
      }),
    ),
  );
}
