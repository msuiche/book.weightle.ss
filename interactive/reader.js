import { loadBook } from './markdown.js';
import { $, allChapters, collect, element, icon, locate, paginate, readText } from './pages.js';

const root = document.documentElement,
  stage = $('#stage'),
  book = $('#book'),
  spread = $('#spread'),
  leaf = $('#turner');
const drawer = $('#drawer'),
  list = $('#list'),
  query = $('#query'),
  slider = $('#scrub');
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const storageKey = `model-internals:${location.pathname}:`;
function get(name, fallback) {
  try {
    return JSON.parse(localStorage.getItem(storageKey + name)) ?? fallback;
  } catch {
    return fallback;
  }
}
function put(name, value) {
  try {
    localStorage.setItem(storageKey + name, JSON.stringify(value));
  } catch {
    /* Private browsing. */
  }
}
const prefs = { theme: 'ivory', layout: 'auto', size: 100, motion: true, diagrams: true, ...get('preferences', {}) };
const bookmarks = new Set(get('bookmarks', []));
const inserts = {
  cover: $('#front').content.firstElementChild,
  title: $('#title-page').content.firstElementChild,
  back: $('#back').content.firstElementChild,
};
const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
let pages = [],
  cols = 2,
  selected = 0,
  first = 0,
  width,
  height,
  jacketWidth,
  searchIndex;
let gesture,
  turn,
  frame,
  toastTimer,
  tab,
  matchText = '';
function toast(message) {
  const note = $('#notice');
  note.textContent = message;
  note.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (note.hidden = true), 2000);
}
function hash() {
  try {
    return decodeURIComponent(location.hash.slice(1));
  } catch {
    return '';
  }
}
// The covers stand alone. Interior pairs begin with the title and contents.
function isCover(index) {
  return index === 0 || index === pages.length - 1;
}
function align(index) {
  return isCover(index) ? index : index - ((index - 1) % cols);
}
function visibleCount() {
  return isCover(first) ? 1 : Math.min(cols, pages.length - 1 - first);
}
function neighbor(direction) {
  return direction > 0 ? first + visibleCount() : first === 0 ? -1 : align(first - 1);
}
function pageLabel(n) {
  return pages[n].chapter.title;
}
function highlighted(text, term) {
  const result = document.createDocumentFragment();
  const start = text.toLowerCase().indexOf(term.toLowerCase());
  if (start < 0) result.append(text);
  else
    result.append(
      text.slice(0, start),
      element('mark', '', text.slice(start, start + term.length)),
      text.slice(start + term.length),
    );
  return result;
}
function highlight(node, term) {
  const walk = document.createTreeWalker(node, NodeFilter.SHOW_TEXT);
  let target;
  while ((target = walk.nextNode())) {
    if (!target.parentElement.closest('math') && target.data.toLowerCase().includes(term.toLowerCase())) {
      target.replaceWith(highlighted(target.data, term));
      return;
    }
  }
  node.classList.add('match');
}
function sheet(index, side = 'solo') {
  const page = pages[index];
  const view = element('section', 'page ' + side);
  if (side === 'right' && isCover(index)) {
    view.setAttribute('aria-hidden', 'true');
    const stamp = element('img', 'endpaper');
    stamp.src = './lib/feather.png';
    stamp.alt = '';
    view.append(stamp);
    return view;
  }
  view.dataset.page = index + 1;
  view.setAttribute('aria-label', `${pageLabel(index)}, page ${index + 1}`);
  if (!page.items) {
    view.append((page.index || inserts[page.key]).cloneNode(true));
  } else {
    const running = element('div', 'runhead');
    const { title, group, label } = page.chapter;
    const intro = page.chapter.first === index;
    const runningTitle = intro
      ? group
      : label?.startsWith('Chapter')
        ? title.replace(/^(\d+)\. /, '$1  /  ')
        : title;
    running.append(element('span', '', runningTitle));
    const copy = element('div', 'copy');
    for (const entry of page.items) {
      const clone = entry.node.cloneNode(true);
      clone.dataset.block = entry.block.anchor;
      if (matchText && index === selected && readText(clone).toLowerCase().includes(matchText.toLowerCase()))
        highlight(clone, matchText);
      copy.append(clone);
    }
    view.append(running, copy, element('span', 'folio', index + 1));
  }
  if (isMarked(index)) view.append(element('span', 'flag'));
  return view;
}
function isMarked(index) {
  for (const key of bookmarks) if (locate(key) === index) return key;
}
function visibleMark() {
  return isMarked(selected) || isMarked(first) || (visibleCount() === 2 && isMarked(first + 1));
}
function setMeter(number) {
  const p = (number - 1) / (pages.length - 1);
  slider.style.setProperty('--percent', `${p * 100}%`);
  slider.value = number;
  slider.setAttribute('aria-valuetext', `${pageLabel(number - 1)}, page ${number} of ${pages.length}`);
}
function updateControls() {
  $('#previous').disabled = first === 0;
  const last = first === pages.length - 1;
  $('#next').disabled = last;
  $('#restart').hidden = !last;
  $('.edge[data-direction="-1"]').hidden = first === 0;
  $('.edge[data-direction="1"]').hidden = last;
  $('#range').textContent = visibleCount() === 2 ? `${first + 1}–${first + 2}` : first + 1;
  $('#total').textContent = '/ ' + pages.length;
  const label = first === 1 && cols === 2 ? 'Opening pages' : pageLabel(selected);
  $('#location span').textContent = label;
  $('#location').title = label;
  const mark = Boolean(visibleMark());
  $('#save').setAttribute('aria-pressed', mark);
  $('#save').title = mark ? 'Remove bookmark (B)' : 'Bookmark this page (B)';
  $('#save').setAttribute('aria-label', mark ? 'Remove bookmark' : 'Bookmark this page');
  $('#spoken').textContent = label + ', page ' + (selected + 1) + ' of ' + pages.length;
  setMeter(selected + 1);
}
function showPages(index) {
  const closed = isCover(index);
  book.classList.toggle('closed', closed);
  if (closed || cols === 1) spread.replaceChildren(sheet(index));
  else spread.replaceChildren(sheet(index, 'left'), sheet(index + 1, 'right'));
}
function paint() {
  first = align(selected);
  showPages(first);
  traceSpread();
  updateControls();
  const highlight = $('mark,.match', spread);
  if (highlight) highlight.scrollIntoView({ block: 'nearest', inline: 'nearest' });
}
function remember(key, mode) {
  put('place', key);
  if (mode && hash() !== key) history[mode + 'State'](null, '', '#' + encodeURIComponent(key));
}
function settle(commit = true) {
  if (!turn) return;
  cancelAnimationFrame(frame);
  if (commit) {
    selected = turn.target;
    matchText = '';
    remember(pages[selected].key, 'replace');
  }
  turn = null;
  gesture = null;
  spread.style.removeProperty('--cast');
  spread.style.clipPath = '';
  book.style.translate = '';
  book.style.scale = '';
  leaf.replaceChildren();
  leaf.hidden = true;
  book.classList.remove('turning');
  paint();
}
function go(index, { key, history = 'push', term = '' } = {}) {
  settle(false);
  selected = clamp(index, 0, pages.length - 1);
  matchText = term;
  paint();
  remember(key || pages[selected].key, history);
}
function follow(key, history = 'push') {
  const index = locate(key);
  go(index, { key, history });
  if (key.includes('--')) {
    const block = [...spread.querySelectorAll('[data-block]')].find((n) => n.dataset.block === key);
    block?.scrollIntoView({ block: 'nearest' });
    if (block && !reduced.matches)
      block.animate([{ background: '#62acff44' }, { background: 'transparent' }], { duration: 1200 });
  }
}
function startTurn(direction) {
  const target = neighbor(direction);
  if (target < 0 || target >= pages.length) return false;
  const forward = direction > 0;
  const opening = isCover(first);
  const jacket = opening || isCover(target);
  turn = { target, direction, progress: 0, jacket, opening };
  leaf.hidden = false;
  book.classList.add('turning');
  // Closing the book plays the same hinge motion backwards.
  const hingeLeft = jacket && !opening ? !forward : forward;
  leaf.style.left = cols === 2 && hingeLeft ? '50%' : '0';
  leaf.style.transformOrigin = hingeLeft ? 'left center' : 'right center';
  if (jacket) {
    const panel = sheet(opening ? first : target);
    if (opening) showPages(target);
    leaf.replaceChildren(panel);
    if (cols === 2) {
      const reverse = spread.children[hingeLeft ? 0 : 1].cloneNode(true);
      reverse.classList.add('reverse');
      leaf.append(reverse);
      spread.style.clipPath = hingeLeft ? 'inset(-80px -80px -80px 50%)' : 'inset(-80px 50% -80px -80px)';
    }
  } else if (cols === 2) {
    const next = sheet(target, 'left');
    const right = sheet(target + 1, 'right');
    const under = forward ? right : next;
    const reverse = forward ? next : right;
    const old = spread.children[forward ? 1 : 0];
    old.replaceWith(under);
    reverse.classList.add('reverse');
    leaf.replaceChildren(old, reverse);
  } else {
    const old = spread.firstElementChild;
    old.replaceWith(sheet(target));
    leaf.replaceChildren(old);
  }
  leaf.inert = true;
  setTurn(0);
  return true;
}
function setTurn(progress) {
  const { direction, jacket, opening } = turn;
  turn.progress = progress;
  let angle = direction * progress;
  if (jacket) {
    const open = opening ? progress : 1 - progress;
    const side = opening ? direction : -direction;
    const sx = open + (1 - open) * jacketWidth / width;
    const sy = open + (1 - open) * (jacketWidth * 22 / 17) / height;
    book.style.scale = `${sx} ${sy}`;
    if (cols === 2) book.style.translate = `${-side * width * sx * (1 - open) / 2}px`;
    angle = side * open;
  }
  leaf.style.transform = cols === 2
    ? `rotateY(${-180 * angle}deg)`
    : `translateX(${-106 * angle}%) rotateY(${-14 * angle}deg)`;
  const shadow = Math.sin(progress * Math.PI);
  leaf.style.setProperty('--shadow', shadow);
  spread.style.setProperty('--cast', shadow * 0.32);
}
function animateTurn(commit) {
  const start = performance.now(),
    from = turn.progress,
    to = commit ? 1 : 0;
  const duration = Math.max(130, Math.abs(to - from) * (cols === 2 ? 495 : 345));
  function step(now) {
    const p = clamp((now - start) / duration, 0, 1);
    setTurn(from + (to - from) * (p * p * (3 - 2 * p)));
    if (p < 1) frame = requestAnimationFrame(step);
    else settle(commit);
  }
  frame = requestAnimationFrame(step);
}
function animated() {
  return prefs.motion && !reduced.matches;
}
function flip(direction) {
  settle();
  const target = neighbor(direction);
  if (target < 0 || target >= pages.length) return;
  if (!animated()) go(target, { history: 'replace' });
  else if (startTurn(direction)) animateTurn(true);
}
function relayout(key) {
  settle();
  const loc = key || hash() || pages[selected]?.key || 'cover';
  const sw = stage.clientWidth,
    sh = stage.clientHeight;
  const compact = matchMedia('(max-width:760px),(max-height:545px)').matches;
  const canSpread = sw >= 760 && sh >= 420;
  cols =
    canSpread && (prefs.layout === 'two' || (prefs.layout === 'auto' && sw >= 875 && sw / sh > 1.04)) ? 2 : 1;
  root.toggleAttribute('data-spread', cols === 2);
  $('[data-layout="two"]').disabled = !canSpread;
  // Reserve the side controls and just enough height for the turning leaf.
  const usableWidth = sw - (compact ? 32 : 144);
  const available = sh - (compact ? 39 : sh * 0.055);
  width = Math.floor(Math.min(usableWidth / cols, available < 400 ? 750 : available * (cols === 2 ? 0.815 : 0.86)));
  height = Math.floor(Math.min(available, width * (compact ? 1.85 : 1.51)));
  jacketWidth = Math.floor(Math.min(usableWidth, available * 17 / 22));
  root.style.setProperty('--jacket', jacketWidth + 'px');
  const margin = Math.round(width * (width < 410 ? 0.07 : 0.088));
  const top = Math.round(Math.min(68, height * 0.085)),
    bottom = Math.round(Math.min(62, height * 0.079));
  // Set the base size before paginating so 100% and reset use the same measure.
  const baseSize = clamp(Math.min(width * 0.0255, height * 0.025), compact ? 14 : 13.5, 15);
  const size = Math.round(baseSize * prefs.size) / 100;
  for (const [name, value] of Object.entries({ pw: width, ph: height, margin, top, bottom, size }))
    root.style.setProperty('--' + name, value + 'px');
  root.style.setProperty('--cols', cols);
  pages = paginate({ cap: height - top - bottom - 2, size });
  searchIndex = null;
  selected = locate(loc);
  slider.max = pages.length;
  $('#destination').max = pages.length;
  $('#jump-note').textContent = `Pages 1–${pages.length} · Page numbers adapt to your screen and text size.`;
  paint();
  if (drawer.open) renderList();
}

function restore() {
  follow(hash() || 'cover', null);
}
function markPage() {
  settle();
  const old = visibleMark();
  if (old) bookmarks.delete(old);
  else bookmarks.add(pages[selected].key);
  put('bookmarks', [...bookmarks]);
  paint();
  toast(old ? 'Bookmark removed' : 'Saved to bookmarks');
}
function openPanel(panel) {
  settle();
  panel.showModal();
}
function item(key, title, note, term) {
  const row = element('a');
  row.href = '#' + key;
  const info = element('span', '', title);
  if (note) {
    const details = element('small');
    details.append(highlighted(note, term || ''));
    info.append(details);
  }
  const index = locate(key);
  row.append(info, element('b', '', index + 1));
  if (index >= first && index < first + visibleCount()) row.setAttribute('aria-current', 'page');
  if (term) row.dataset.term = term;
  return row;
}
function renderList() {
  const items = document.createDocumentFragment();
  if (tab === 'chapters') {
    let group;
    for (const chapter of allChapters()) {
      if (group !== chapter.group) {
        group = chapter.group;
        items.append(element('h3', '', group));
      }
      const link = item(chapter.key, chapter.title);
      if (chapter === pages[selected].chapter) link.setAttribute('aria-current', 'location');
      if (!chapter.sections?.length) {
        items.append(link);
        continue;
      }
      const row = element('div', 'chapter-row');
      const expand = element('button');
      expand.setAttribute('aria-label', 'Sections of ' + chapter.title);
      expand.setAttribute('aria-expanded', 'false');
      expand.append(icon('down'));
      const sub = element('div', 'subsections');
      sub.hidden = true;
      expand.onclick = () => {
        if (!sub.childElementCount)
          for (const section of chapter.sections) {
            const anchor = item(section.key, section.title);
            anchor.className = section.level;
            sub.append(anchor);
          }
        sub.hidden = !sub.hidden;
        expand.setAttribute('aria-expanded', !sub.hidden);
      };
      row.append(link, expand);
      items.append(row, sub);
    }
  } else if (tab === 'saved') {
    if (!bookmarks.size)
      items.append(element('p', '', 'Use the bookmark icon while reading to save a page on this device.'));
    for (const key of [...bookmarks].sort((a, b) => locate(a) - locate(b))) {
      const index = locate(key),
        firstItem = pages[index].items?.[0];
      const row = element('div', 'saved-row');
      const remove = element('button');
      remove.append(icon('close'));
      remove.setAttribute('aria-label', 'Remove bookmark on page ' + (index + 1));
      remove.onclick = () => {
        bookmarks.delete(key);
        put('bookmarks', [...bookmarks]);
        renderList();
        paint();
      };
      row.append(item(key, pageLabel(index), firstItem && readText(firstItem.node).slice(0, 92)), remove);
      items.append(row);
    }
  } else {
    const term = query.value.trim();
    if (!term)
      items.append(element('p', '', 'Find a phrase, a model name or a figure anywhere in the book.'));
    else {
      searchIndex ??= pages.flatMap((page) =>
        (page.items || []).map((entry) => ({ entry, title: page.chapter.title, text: readText(entry.node) })),
      );
      const queryText = term.toLowerCase();
      let count = 0;
      for (const { entry, title, text } of searchIndex) {
        const at = text.toLowerCase().indexOf(queryText);
        if (at === -1) continue;
        const start = Math.max(0, at - 57),
          stop = at + term.length + 85;
        if (++count <= 100)
          items.append(
            item(
              entry.key,
              title,
              (start ? '…' : '') + text.slice(start, stop) + (stop < text.length ? '…' : ''),
              term,
            ),
          );
      }
      const status = element(
        'p',
        '',
        count
          ? `${count} matching passage${count === 1 ? '' : 's'}${count > 100 ? ' · Showing the first 100' : ''}`
          : 'No matches. Try a shorter phrase.',
      );
      status.setAttribute('role', 'status');
      items.prepend(status);
    }
  }
  list.replaceChildren(items);
  list.scrollTop = 0;
  if (tab === 'chapters') $('[aria-current="location"]', list)?.scrollIntoView({ block: 'center' });
}
function browse(to = 'chapters') {
  tab = to;
  for (const el of drawer.querySelectorAll('[data-tab]'))
    el.setAttribute('aria-pressed', el.dataset.tab === to);
  $('.find').hidden = to !== 'results';
  if (!drawer.open) openPanel(drawer);
  renderList();
  if (to === 'results') {
    query.focus();
    query.select();
  }
}
function updateSettings() {
  root.dataset.paper = prefs.theme;
  for (const key of ['layout', 'theme'])
    for (const btn of document.querySelectorAll(`[data-${key}]`))
      btn.setAttribute('aria-pressed', btn.dataset[key] === prefs[key]);
  $('#reset').textContent = prefs.size + '%';
  $('#smaller').disabled = prefs.size <= 85;
  $('#bigger').disabled = prefs.size >= 150;
  $('#motion').checked = animated();
  $('#motion').disabled = reduced.matches;
  $('#diagrams').checked = prefs.diagrams && !reduced.matches;
  $('#diagrams').disabled = reduced.matches;
}
function setting(key, value) {
  prefs[key] = value;
  put('preferences', prefs);
  updateSettings();
  if (key === 'layout' || key === 'size') relayout();
  if (key === 'diagrams') traceSpread();
}
function jump() {
  const input = $('#destination');
  input.value = selected + 1;
  openPanel($('#jump'));
  input.focus();
  input.select();
}
function fullscreen() {
  const action = document.fullscreenElement
    ? document.exitFullscreen()
    : document.documentElement.requestFullscreen();
  action.catch(() => toast('Full screen is unavailable in this window.'));
}
async function share() {
  settle();
  const url = new URL(location.href);
  url.hash = hash() || pages[selected].key;
  try {
    await navigator.clipboard.writeText(url.href);
    toast('Page link copied');
  } catch {
    window.prompt('Copy this page link', url.href);
  }
}
// The print SVG remains an image. Only the visible page gets a temporary
// highlight layer, using the same viewBox and aspect ratio as that image.
function trace(image) {
  image.parentElement.querySelector(':scope > .trace')?.remove();
  if (!prefs.diagrams || reduced.matches) return false;
  const template = document.getElementById('trace-' + new URL(image.src).pathname.split('/').pop());
  if (!template) return false;
  if (!image.parentElement.classList.contains('diagram')) {
    const wrapper = element('span', 'diagram');
    image.replaceWith(wrapper);
    wrapper.append(image);
  }
  image.after(template.content.cloneNode(true));
  return true;
}
function traceSpread() {
  for (const image of spread.querySelectorAll('.copy figure img')) trace(image);
}
function traceDetail() {
  const image = $('#detail img');
  $('#replay').hidden = !image || !trace(image);
}

let zoom = 1;
function zoomTo(scale) {
  zoom = clamp(scale, 1, 4);
  const child = $('#detail').firstElementChild;
  child.style.width = zoom * 100 + '%';
  const image = $('#detail img');
  (image || child).style.maxHeight = zoom === 1 ? '' : 'none';
  if (!image) child.style.fontSize = zoom * 15 + 'px';
  $('#minus').disabled = zoom === 1;
  $('#plus').disabled = zoom === 4;
}
function inspect(target) {
  const panel = $('#inspect'),
    detail = $('#detail');
  let node, title;
  if (target.matches('.art-link, img')) {
    node = element('img');
    node.src = target.href || target.src;
    title = node.alt = target.alt || target.textContent;
  } else {
    const entry = pages[Number(target.closest('[data-page]').dataset.page) - 1].items.find(
      (x) => x.block.anchor === target.closest('[data-block]').dataset.block,
    );
    node = $('table,pre', entry.block.node).cloneNode(true);
    title = node.tagName === 'TABLE' ? 'Full table' : 'Code';
  }
  if (node.tagName === 'IMG') {
    const wrapper = element('span', 'diagram');
    wrapper.append(node);
    node = wrapper;
  }
  detail.replaceChildren(node);
  traceDetail();
  $('.panel-title span', panel).textContent = title;
  zoomTo(1);
  openPanel(panel);
  detail.scrollTo(0, 0);
}
function wire() {
  $('#previous').onclick = () => flip(-1);
  $('#next').onclick = () => flip(1);
  $('#location').onclick = $('#contents').onclick = () => browse();
  $('#search').onclick = () => browse('results');
  $('#save').onclick = markPage;
  $('#number').onclick = jump;
  $('#keys').onclick = () => openPanel($('#shortcuts'));
  $('#copy').onclick = share;
  $('#appearance').onclick = () => openPanel($('#settings'));
  $('#full').hidden = !document.fullscreenEnabled;
  $('#full').onclick = fullscreen;
  document.addEventListener('fullscreenchange', () => {
    $('#full').replaceChildren(icon(document.fullscreenElement ? 'shrink' : 'expand'));
    const label = document.fullscreenElement ? 'Exit full screen' : 'Full screen';
    $('#full').title = label + ' (F)';
    $('#full').setAttribute('aria-label', label);
  });
  reduced.addEventListener('change', () => {
    updateSettings();
    traceSpread();
    if ($('#inspect').open) traceDetail();
  });
  $('#smaller').onclick = () => setting('size', Math.max(85, Math.ceil(prefs.size / 10) * 10 - 10));
  $('#bigger').onclick = () => setting('size', Math.min(150, Math.floor(prefs.size / 10) * 10 + 10));
  $('#reset').onclick = () => setting('size', 100);
  $('#motion').onchange = (event) => setting('motion', event.target.checked);
  $('#diagrams').onchange = (event) => setting('diagrams', event.target.checked);
  $('#replay').onclick = traceDetail;
  $('#minus').onclick = () => zoomTo(zoom - 0.5);
  $('#plus').onclick = () => zoomTo(zoom + 0.5);
  for (const btn of document.querySelectorAll('[data-layout],[data-theme]')) {
    const key = btn.dataset.layout ? 'layout' : 'theme';
    btn.onclick = () => setting(key, btn.dataset[key]);
  }
  $('#jumper').onsubmit = (event) => {
    event.preventDefault();
    $('#jump').close();
    go(Number($('#destination').value) - 1);
  };
  for (const btn of drawer.querySelectorAll('[data-tab]')) btn.onclick = () => browse(btn.dataset.tab);
  query.oninput = renderList;
  query.onkeydown = (event) => {
    if (event.key === 'Enter' && !event.isComposing) {
      // Closing the dialog restores focus to its opener. Don't also
      // activate that button (for instance, a bookmark) with this Enter.
      event.preventDefault();
      $('a', list)?.click();
    }
  };
  for (const panel of document.querySelectorAll('dialog')) {
    panel.addEventListener('click', (event) => {
      if (event.target.closest('[data-close]')) panel.close();
      if (event.target !== panel) return;
      const { left, top, right, bottom } = panel.getBoundingClientRect();
      if (event.clientX < left || event.clientX > right || event.clientY < top || event.clientY > bottom)
        panel.close();
    });
  }
  slider.oninput = () => {
    const n = Number(slider.value);
    setMeter(n);
    const preview = $('#preview');
    preview.textContent = `${n} · ${pageLabel(n - 1)}`;
    preview.hidden = false;
  };
  slider.onchange = () => {
    $('#preview').hidden = true;
    go(Number(slider.value) - 1);
  };
  slider.onpointercancel = slider.onblur = () => {
    $('#preview').hidden = true;
    setMeter(selected + 1);
  };
  document.addEventListener('click', (event) => {
    const target = event.target.closest('a,[data-browse],.copy img,.expand');
    if (!target) return;
    if (target.hasAttribute('data-browse')) {
      browse();
      return;
    }
    if (target.matches('.art-link,.copy img,.expand')) {
      event.preventDefault();
      inspect(target);
      return;
    }
    const href = target.getAttribute('href');
    if (!href?.startsWith('#') || event.metaKey || event.ctrlKey || event.shiftKey) return;
    event.preventDefault();
    target.closest('dialog')?.close();
    const key = decodeURIComponent(href.slice(1));
    if (target.dataset.term) go(locate(key), { key, term: target.dataset.term });
    else follow(key);
  });
  window.addEventListener('popstate', restore);
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && turn) {
      settle(false);
      return;
    }
    if (
      $('dialog[open]') ||
      event.altKey ||
      event.ctrlKey ||
      event.metaKey ||
      event.target.matches('input,textarea')
    )
      return;
    const key = event.key.toLowerCase();
    if (key === 'enter' && event.target.matches('.copy img')) {
      event.target.click();
      return;
    }
    if (key === ' ' && event.target.closest('button,a')) return;
    const action = {
      arrowright: () => flip(1),
      arrowleft: () => flip(-1),
      pagedown: () => flip(1),
      pageup: () => flip(-1),
      ' ': () => flip(event.shiftKey ? -1 : 1),
      home: () => go(0),
      end: () => go(pages.length - 1),
      c: () => browse(),
      '/': () => browse('results'),
      g: jump,
      b: markPage,
      '?': () => openPanel($('#shortcuts')),
      f: document.fullscreenEnabled ? fullscreen : null,
    }[key];
    if (action) {
      event.preventDefault();
      action();
    }
  });
  book.addEventListener('pointerdown', (event) => {
    if (event.button !== 0 || !event.isPrimary || event.target.closest('button,pre,.wide,math')) return;
    const edge = event.target.closest('.edge');
    if (!edge && event.pointerType === 'mouse' && !event.target.closest('.jacket,.title-page,.index,.runhead,.folio'))
      return;
    if (event.pointerType === 'mouse' && !event.target.closest('a')) event.preventDefault();
    settle();
    if (edge) book.setPointerCapture(event.pointerId);
    gesture = {
      x: event.clientX,
      y: event.clientY,
      time: performance.now(),
      direction: Number(edge?.dataset.direction) || (isCover(first) ? (first === 0 ? 1 : -1) : 0),
      id: event.pointerId,
    };
  });
  book.addEventListener('pointermove', (event) => {
    if (!gesture || gesture.id !== event.pointerId) return;
    const dx = gesture.x - event.clientX,
      dy = gesture.y - event.clientY;
    if (!gesture.drag) {
      if (Math.abs(dy) > Math.abs(dx) && Math.abs(dy) > 10) {
        gesture = null;
        return;
      }
      if (Math.abs(dx) < 7) return;
      const direction = gesture.direction || Math.sign(dx);
      const target = neighbor(direction);
      if (direction * dx < 0 || target < 0 || target >= pages.length) {
        gesture = null;
        return;
      }
      gesture.drag = true;
      gesture.direction = direction;
      book.setPointerCapture(event.pointerId);
      if (animated()) startTurn(direction);
    }
    if (turn) setTurn(clamp((dx * gesture.direction) / (width * (cols === 2 ? 1.45 : 1)), 0, 1));
  });
  book.addEventListener('pointerup', (event) => {
    if (!gesture || gesture.id !== event.pointerId) return;
    const { x, drag, time, direction } = gesture;
    gesture = null;
    if (!drag) {
      if (direction) flip(direction);
      return;
    }
    const distance = (x - event.clientX) * direction;
    const complete =
      distance > width * 0.22 || (distance > 30 && distance / (performance.now() - time) > 0.28);
    if (turn) animateTurn(complete);
    else if (complete) flip(direction);
  });
  book.addEventListener('pointercancel', () => {
    if (gesture) {
      gesture = null;
      if (turn) animateTurn(false);
    }
  });
  let timeout,
    oldWidth = stage.clientWidth,
    oldHeight = stage.clientHeight;
  const observer = new ResizeObserver(() => {
    if (stage.clientWidth === oldWidth && stage.clientHeight === oldHeight) return;
    oldWidth = stage.clientWidth;
    oldHeight = stage.clientHeight;
    clearTimeout(timeout);
    timeout = setTimeout(() => relayout(), 115);
  });
  observer.observe(stage);
}

async function start() {
  updateSettings();
  const load = document.fonts;
  await Promise.all([
    loadBook($('#source'), (done, total) => {
      $('#loading').textContent = `Opening Model Internals · ${done} / ${total}`;
    }),
    load.load('400 17px Source'),
    load.load('italic 400 17px Source'),
    load.load('600 17px Source'),
    load.load('14px Inter'),
    load.load('14px Jet'),
  ]);
  await load.ready;
  collect();
  relayout(hash() || get('place', 'cover'));
  wire();
  book.classList.add('ready');
  $('#loading').hidden = true;
}
start().catch((error) => {
  console.error(error);
  const status = $('#loading');
  status.textContent =
    location.protocol === 'file:'
      ? 'Open the reader over HTTP to load Markdown.'
      : 'Could not open the book. ' + error.message;
  const retry = element('button', '', 'Try again');
  retry.onclick = () => location.reload();
  status.append(retry);
});
