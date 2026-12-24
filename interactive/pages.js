// The manuscript stays semantic HTML. Only the visible sheets and the turning
// leaf are cloned; every location is relative to a chapter, not a viewport.

export const $ = (selector, parent = document) => parent.querySelector(selector);
export function element(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}
export function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const use = document.createElementNS(svg.namespaceURI, 'use');
  svg.setAttribute('aria-hidden', 'true');
  use.setAttribute('href', '#i-' + name);
  svg.append(use);
  return svg;
}

const source = $('#source');
const chapters = new Map();
const byHeading = new Map();
const contentsPages = new Map();
let pages = [];
let cap, size;
const opening = [
  { key: 'cover', title: 'Front cover', group: 'Opening pages' },
  { key: 'title', title: 'Title page', group: 'Opening pages' },
  { key: 'contents', title: 'Contents', group: 'Opening pages' },
];
const end = { key: 'back', title: 'Back cover', group: 'Reference' };

function replace(node, cls) {
  const box = element('div', cls);
  node.replaceWith(box);
  box.append(node);
  return box;
}

function expandButton(name) {
  const button = element('button', 'expand');
  button.append(icon('expand'), 'Enlarge ' + name);
  return button;
}

// Keep a separate full table for the reader's expanded view. The inline
// table has fixed column metrics so its rows can be split without rewrapping.
function prepareTable(table) {
  const wide = replace(table, 'wide');
  const wrapper = replace(wide, 'table-wrap');
  table.style.setProperty('--columns', table.rows[0].cells.length);
  wrapper.append(expandButton('table'));
}

function prepareSection(article) {
  const { id: key } = article;
  const group = article.dataset.part;
  const heading = $('h1', article);
  let title = article.dataset.title;
  const match = title.match(/^(\d+|Appendix [A-E])\. (.*)$/);
  const label = match
    ? key.startsWith('chapter-')
      ? `Chapter ${match[1]}`
      : match[1]
    : { preface: 'Preface', epilogue: 'Epilogue', foreword: 'Dark Jensen' }[key];
  if (label) heading.dataset.label = label;
  if (match) heading.textContent = match[2];
  if (key === 'preface' || key === 'epilogue') title = `${label}: ${title}`;
  if (key === 'foreword') title = 'Foreword by Dark Jensen';
  const chapter = { key, group, title, label, blocks: [], sections: [] };
  chapters.set(key, chapter);
  article.removeAttribute('id');
  if (key === 'acknowledgments') $('ul', article).classList.add('ack-list');
  for (const image of article.querySelectorAll('img')) {
    let figure = image.closest('figure');
    if (!figure) {
      const container = image.closest('p') || image;
      figure = replace(container, 'plate');
      if (container !== image) container.replaceWith(image);
    }
    const next = figure.nextElementSibling;
    if (next?.matches('p') && /^Figure \d+\./.test(next.textContent)) {
      $('figcaption', figure)?.remove();
      const caption = element('figcaption');
      caption.append(...next.childNodes);
      next.remove();
      figure.append(caption);
    }
    if (figure.tagName !== 'FIGURE') {
      const plate = element('figure');
      plate.append(...figure.childNodes);
      figure.replaceWith(plate);
    }
    image.tabIndex = 0;
    image.setAttribute('role', 'button');
    image.title = 'Enlarge illustration';
  }
  for (const table of article.querySelectorAll(':scope > table')) prepareTable(table);
  for (const pre of article.querySelectorAll(':scope > pre'))
    replace(pre, 'code-wrap').append(expandButton('code'));
  for (const list of article.querySelectorAll(':scope > :is(ul,ol):not(.ack-list)')) {
    let number = list.start || 1;
    for (const item of Array.from(list.children)) {
      const wrapper = list.cloneNode(false);
      if (list.tagName === 'OL') wrapper.start = number++;
      wrapper.append(item);
      list.before(wrapper);
    }
    list.remove();
  }
  for (const node of article.children) {
    if (node.matches('p') && !node.textContent.trim() && !node.firstElementChild) continue;
    if (node.matches('p') && node.querySelector('a[href="#contents"]')) node.classList.add('reading-links');
    const i = chapter.blocks.length;
    const anchor = node.id || (i ? key + '~' + i : key);
    if (node.id) byHeading.set(node.id, [chapter, i]);
    if (node.matches('h2,h3'))
      chapter.sections.push({ key: anchor, title: node.textContent, level: node.tagName });
    node.removeAttribute('id');
    chapter.blocks.push({ node, anchor: i ? anchor : key, i });
  }
  return chapter;
}

export function collect() {
  for (const article of source.querySelectorAll('article')) prepareSection(article);
  source.setAttribute('inert', '');
}

// Split only at word boundaries, keeping links, emphasis and math intact.
// Ranges use the actual shaped line boxes, including superscripts and code.
function splitParagraph(node, remaining, top, emit) {
  const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT);
  const points = [];
  let text;
  while ((text = walker.nextNode())) {
    if (text.parentElement.closest('math')) continue;
    for (const m of text.data.matchAll(/\s+/g)) points.push([text, m.index + m[0].length]);
  }
  const range = document.createRange();
  range.selectNodeContents(node);
  let from = -1;
  const bottom = top + node.getBoundingClientRect().height;
  while (bottom - top > remaining && remaining > 3.6 * size) {
    let lo = from,
      hi = points.length;
    const limit = top + Math.min(remaining - size * 1.12, bottom - top - size * 2.75);
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      range.setEnd(...points[mid]);
      if (range.getBoundingClientRect().bottom <= limit) lo = mid;
      else hi = mid;
    }
    if (lo <= from) break;
    range.setEnd(...points[lo]);
    const chunk = node.cloneNode(false);
    chunk.append(range.cloneContents());
    emit(chunk, from + 1);
    from = lo;
    range.setEnd(node, node.childNodes.length);
    range.setStart(...points[from]);
    top = range.getBoundingClientRect().top;
    remaining = cap;
  }
  if (from === -1) return null;
  const last = node.cloneNode(false);
  last.append(range.cloneContents());
  return { node: last, offset: from + 1, height: bottom - top + size * 0.25 };
}

function tableChunk(block, start, stop) {
  const table = $('table', block);
  const copy = table.cloneNode(false);
  if (table.caption) copy.append(table.caption.cloneNode(true));
  copy.append(table.tHead.cloneNode(true));
  const body = copy.createTBody();
  for (let i = start; i < stop; i++) body.append(table.tBodies[0].rows[i].cloneNode(true));
  const box = element('div', 'table-wrap');
  const wide = element('div', 'wide');
  wide.append(copy);
  box.append(wide, expandButton('table'));
  return box;
}

function paginateChapter(chapter) {
  let page, free;
  const newPage = () => {
    page = { chapter, items: [], number: pages.length + 1 };
    pages.push(page);
    free = cap;
  };
  chapter.first = pages.length;
  newPage();
  function add(block, node, height, offset = 0) {
    const key = offset ? `${block.anchor}.${offset}` : block.anchor;
    if (!page.items.length) page.key = key;
    page.items.push({ block, node, offset, key });
    free -= height;
  }
  for (const block of chapter.blocks) {
    const { node } = block;
    const box = node.getBoundingClientRect();
    let height = box.height;
    const heading = node.matches('h1,h2,h3,h4');
    const reserve = heading ? Math.min(4 * size, node.nextElementSibling?.offsetHeight || 0) : 0;
    if (node.matches('.table-wrap')) {
      const table = $('table', node),
        rows = table.tBodies[0].rows;
      const header = table.tHead.getBoundingClientRect().height + (table.caption?.offsetHeight || 0) + 32 + size * 0.8;
      let start = 0;
      while (start < rows.length) {
        const firstHeight = rows[start].getBoundingClientRect().height;
        if (page.items.length && free < header + firstHeight) newPage();
        let stop = start,
          used = header;
        while (stop < rows.length) {
          const h = rows[stop].getBoundingClientRect().height;
          if (stop > start && used + h > free) break;
          used += h;
          stop++;
        }
        add(block, tableChunk(node, start, stop), Math.min(cap, used), start);
        start = stop;
        if (start < rows.length) newPage();
      }
      continue;
    }
    if (
      height + reserve > free &&
      page.items.length &&
      (free < size * 4.6 || !node.matches('p:not(.reading-links)'))
    )
      newPage();
    if (height > free && node.matches('p:not(.reading-links)')) {
      const tail = splitParagraph(node, free, box.top, (chunk, offset) => {
        add(block, chunk, free, offset);
        newPage();
      });
      if (tail) {
        if (tail.height > cap) tail.node.classList.add('over');
        add(block, tail.node, tail.height, tail.offset);
        continue;
      }
    }
    if (height > free && page.items.length) newPage();
    if (height > cap) {
      if (node.matches('.ack-list')) {
        // Names are indivisible; continue in the next two-column list.
        let list = node.cloneNode(false),
          start = 0,
          used = 0;
        for (const [idx, li] of Array.from(node.children).entries()) {
          const h = li.getBoundingClientRect().height + size * 0.3;
          if (used + h > 2 * (cap - size * 3)) {
            add(block, list, cap, start);
            newPage();
            list = node.cloneNode(false);
            start = idx;
            used = 0;
          }
          list.append(li.cloneNode(true));
          used += h;
        }
        add(block, list, cap, start);
        continue;
      }
      const limited = node.cloneNode(true);
      limited.classList.add('over');
      add(block, limited, cap);
    } else add(block, node, height);
  }
  chapter.last = pages.length - 1;
}

export function paginate(dimensions) {
  ({ cap, size } = dimensions);
  source.classList.remove('parked');
  pages = opening.map((chapter, i) => ({ key: chapter.key, chapter, number: i + 1 }));
  const indexes = contentsSheets();
  for (const chapter of chapters.values()) paginateChapter(chapter);
  for (const sheet of indexes) {
    for (const link of sheet.querySelectorAll('a')) {
      $('.page-ref', link).textContent = chapters.get(link.hash.slice(1)).first + 1;
    }
  }
  pages.push({ key: end.key, chapter: end, number: pages.length + 1 });
  source.classList.add('parked');
  return pages;
}

export function locate(key) {
  if (!key) return 0;
  if (key.startsWith('contents~')) return contentsPages.get(key.slice(9)) ?? opening.length - 1;
  const front = opening.findIndex((page) => page.key === key);
  if (front !== -1) return front;
  if (key === 'back') return pages.length - 1;
  let chapter,
    index,
    offset = 0;
  if (byHeading.has(key)) [chapter, index] = byHeading.get(key);
  else {
    const [id, block = '0'] = key.split('~');
    chapter = chapters.get(id);
    [index, offset = 0] = block.split('.').map(Number);
  }
  if (!chapter) return 0;
  for (let n = chapter.last; n >= chapter.first; n--) {
    const item = pages[n].items[0];
    if (item.block.i < index || (item.block.i === index && item.offset <= offset)) return n;
  }
  return chapter.first;
}

export function allChapters() {
  return [...opening, ...chapters.values(), end];
}

// Measure wrapped titles on a sheet with the reader's real type and width.
// Reserve every contents leaf before assigning page numbers to chapters.
function contentsSheets() {
  const page = element('div', 'page index-measure');
  const index = element('section', 'index');
  const heading = element('h2', '', 'Contents');
  heading.append(element('span', 'index-count'));
  const nav = element('nav', 'collection');
  nav.setAttribute('aria-label', 'Table of contents');
  const more = element('button', 'browse', 'Browse sections');
  more.dataset.browse = '';
  more.append(icon('next'));
  index.append(heading, nav, more);
  page.append(index);
  const groups = [];
  for (const { key, title, group } of chapters.values()) {
    if (groups.at(-1)?.name !== group) {
      const [part, name] = group.split(' — ');
      const label = element('h3', 'part');
      if (name) label.append(element('span', 'roman', part.slice(5)));
      label.append(name || group);
      groups.push({ name: group, label, links: [] });
      if (group !== 'Opening pages' && group !== 'Epilogue') nav.append(label);
    }
    const entry = element('a');
    entry.href = '#' + key;
    const number = title.match(/^(?:Appendix )?(\d+|[A-E])\. /);
    if (number) entry.append(element('span', 'chapter-no', number[1]));
    entry.append(element('span', 'entry-title', title.slice(number?.[0].length || 0)),
                 element('span', 'dots'), element('span', 'page-ref'));
    groups.at(-1).links.push(entry);
    nav.append(entry);
  }
  page.setAttribute('aria-hidden', 'true');
  document.body.append(page);
  const capacity = nav.getBoundingClientRect().height - 1;
  for (const group of groups) {
    group.head = group.label.getBoundingClientRect().height;
    group.heights = group.links.map((link) => link.getBoundingClientRect().height);
  }
  page.remove();
  nav.replaceChildren();

  const sheets = [];
  let list, free = 0;
  function spaceRows() {
    const gaps = list.childElementCount - 1;
    if (gaps) list.style.rowGap = `${Math.min(14, Math.max(0, free) / gaps)}px`;
  }
  contentsPages.clear();
  for (const { label, head, links, heights } of groups) {
    // Keep a part intact when it fits. On short screens repeat its heading
    // on continuation sheets and never strand it without a chapter.
    const total = head + heights.reduce((a, b) => a + b, 0);
    const minimum = total <= capacity ? total : head + heights[0] + (heights[1] || 0);
    for (const [i, link] of links.entries()) {
      const key = link.hash.slice(1);
      const lastPair = i === links.length - 2 && head + heights[i] + heights[i + 1] <= capacity;
      const needed = heights[i] + (lastPair ? heights[i + 1] : 0);
      const newSheet = (i === 0 ? minimum : needed) > free;
      if (newSheet) {
        if (list) spaceRows();
        const sheet = index.cloneNode(true);
        sheets.push(sheet);
        list = $('.collection', sheet);
        if (sheets.length > 1) {
          pages.push({ key: 'contents~' + key, chapter: opening.at(-1), number: pages.length + 1 });
        }
        pages.at(-1).index = sheet;
        free = capacity;
      }
      if (head && (i === 0 || newSheet)) {
        list.append(label.cloneNode(true));
        free -= head;
      }
      list.append(link);
      contentsPages.set(key, pages.length - 1);
      free -= heights[i];
    }
  }
  spaceRows();
  for (const [i, sheet] of sheets.entries()) {
    $('.index-count', sheet).textContent = `${i + 1} / ${sheets.length}`;
  }
  return sheets;
}

export function readText(node) {
  return node.textContent.replace(/\s+/g, ' ').trim();
}
