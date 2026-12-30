'use strict';
/* DirectorX media workspace: dependency-free ES2022, no build required. */
const state = {
  view: 'library', kind: undefined, tag: undefined, folder: undefined, status: undefined,
  aiState: undefined, query: '', searchQuery: '', sort: 'recent', page: 1, pageSize: 32,
  items: [], total: 0, pages: 1, overview: {}, projects: [], selections: [], loading: false,
  selected: new Set(), activeProject: null, drawerAsset: null, drawerTimer: null, generation: 0,
  searchGeneration: 0, searchPage: 1, health: {}, paused: false, lastSync: 0, activeRun: null, projectQuery: '', cueJump: null,
};
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const main = $('#main');
const content = $('#content');
function icon(name, cls = '') { return `<svg class="${cls}" aria-hidden="true"><use href="#${name}"/></svg>`; }
function esc(value) { return String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function uid() { return window.crypto?.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(16).slice(2)}`; }
async function api(path, options = {}) {
  const response = await fetch(path, { ...options, headers: {'Content-Type':'application/json', ...(options.headers || {})}, ...(options.body !== undefined ? {body: JSON.stringify(options.body)} : {}) });
  let payload;
  try { payload = await response.json(); } catch { throw new Error(`Server returned ${response.status}`); }
  if (!response.ok) throw new Error(payload.error || `Request failed (${response.status})`);
  return payload;
}
function toast(message, error = false, timeout = 3400) {
  const host = document.createElement('div');
  host.className = 'toast-wrap';
  const item = document.createElement('div');
  item.className = `toast-item${error ? ' error' : ''}`;
  item.innerHTML = `${icon(error ? 'warn' : 'check')}<span>${esc(message)}</span>`;
  host.append(item); document.body.append(host);
  setTimeout(() => item.remove(), timeout);
  setTimeout(() => host.remove(), timeout + 350);
}
function fmtTime(s) {
  if (s === null || s === undefined || !Number.isFinite(Number(s))) return '—';
  const v = Math.round(Number(s)); if (v < 60) return `${v}s`;
  const h = Math.floor(v / 3600), m = Math.floor((v % 3600) / 60), sec = v % 60;
  return h ? `${h}:${String(m).padStart(2,'0')}:${String(sec).padStart(2,'0')}` : `${m}:${String(sec).padStart(2,'0')}`;
}
function fmtSize(bytes) { if (!bytes) return '—'; const units = ['B','KB','MB','GB','TB']; const i = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024))); return `${(bytes / 1024**i).toFixed(i ? 1 : 0)} ${units[i]}`; }
function fmtDate(iso) { if (!iso) return '—'; const d = new Date(iso); return Number.isNaN(d.getTime()) ? '—' : d.toLocaleDateString(undefined, {day:'numeric',month:'short',year:'numeric'}); }
function aiLabel(a) {
  switch (a) {
    case 'analyzed': return 'Facts indexed';
    case 'queued': return 'Queued';
    case 'running': return 'Indexing…';
    case 'failed': return 'Needs attention';
    default: return 'Not indexed';
  }
}
function statusClass(a) { return ['analyzed','ready'].includes(a) ? 'ready' : a === 'running' ? 'running' : a === 'queued' ? 'queued' : a === 'failed' ? 'failed' : ''; }
function assetFromCard(assetId) { return state.items.find(a => a.id === assetId) || state.activeProject?.assets?.find(a => a.id === assetId); }
function badgeFor(asset) { return asset.media_kind || asset.kind; }
function mediaCard(asset, {project = false} = {}) {
  const selected = !project && state.selected.has(asset.id);
  const wrap = document.createElement('article');
  wrap.className = `media-card${selected ? ' selected' : ''}`; wrap.dataset.assetId = asset.id;
  const view = document.createElement('button'); view.type = 'button'; view.className = 'thumb-button'; view.dataset.action = 'open'; view.setAttribute('aria-label', `Open ${asset.title}`);
  const thumb = document.createElement('div'); thumb.className = 'thumb';
  if (asset.has_thumbnail && asset.status === 'available') {
    const image = document.createElement('img'); image.src = `/api/assets/${encodeURIComponent(asset.id)}/thumbnail`; image.alt = ''; image.loading = 'lazy'; image.addEventListener('error', () => { image.remove(); thumb.prepend(fallbackThumb(asset)); }); thumb.append(image);
  } else { thumb.append(fallbackThumb(asset)); }
  const type = document.createElement('span'); type.className = 'type'; type.textContent = asset.kind === 'video' ? 'VIDEO' : asset.kind === 'audio' ? 'AUDIO' : 'STILL'; thumb.append(type);
  if (asset.duration_s !== null && asset.duration_s !== undefined && asset.kind !== 'image') { const duration = document.createElement('span'); duration.className = 'duration'; duration.textContent = fmtTime(asset.duration_s); thumb.append(duration); }
  if (asset.status === 'offline') { const offline = document.createElement('div'); offline.className = 'offline'; offline.innerHTML = `${icon('warn')}<span>Media offline</span>`; thumb.append(offline); }
  view.append(thumb);
  if (!project) { const select = document.createElement('button'); select.type = 'button'; select.className = 'card-select'; select.dataset.action = 'select'; select.setAttribute('aria-label', selected ? `Deselect ${asset.title}` : `Select ${asset.title}`); select.setAttribute('aria-pressed', String(selected)); select.innerHTML = selected ? icon('check') : ''; wrap.append(select); }
  if (project) { const remove = document.createElement('button'); remove.type = 'button'; remove.className = 'project-add'; remove.dataset.action = 'unassign'; remove.setAttribute('aria-label', `Remove ${asset.title} from project`); remove.textContent = 'Remove'; wrap.append(remove); }
  const title = document.createElement('button'); title.type = 'button'; title.className = 'media-title'; title.dataset.action = 'open'; title.textContent = asset.title; title.title = asset.title;
  if (asset.clip) { const range = document.createElement('div'); range.className = 'media-status'; range.textContent = `Clip range · ${fmtTime(asset.clip.start_s)}–${fmtTime(asset.clip.end_s)}`; wrap.append(range); }
  const ai = asset.ai_state || 'unanalyzed'; const info = document.createElement('div'); info.className = 'media-meta'; info.textContent = `${asset.kind === 'video' && asset.width ? `${asset.width}×${asset.height} · ` : ''}${asset.kind === 'audio' && asset.audio_channels ? `${asset.audio_channels}ch · ` : ''}${fmtSize(asset.size_bytes)}`;
  wrap.append(view, title, info);
  if (project) { const status = document.createElement('div'); status.className = 'media-status'; status.textContent = asset.tags.slice(0,3).join(' · ') || (asset.notes[0] || 'No tags yet'); wrap.append(status); }
  else { const status = document.createElement('div'); status.className = `media-status ${statusClass(ai)}`; status.textContent = asset.status === 'offline' ? 'Offline · reconnect to use' : aiLabel(ai); wrap.append(status); }
  return wrap;
}
function fallbackThumb(asset) {
  const fallback = document.createElement('div'); fallback.className = `audio-thumb${asset.kind === 'video' || asset.kind === 'image' ? ' visual-fallback' : ''}`;
  fallback.innerHTML = icon(asset.kind === 'audio' ? 'sliders' : 'film') + (asset.kind === 'audio' ? `<span>${esc((asset.codec || 'AUDIO').toUpperCase())} · ${esc(asset.audio_channels ? `${asset.audio_channels}ch` : 'sound')}</span>` : '');
  return fallback;
}
function grid(assets, options = {}) {
  const host = document.createElement('div'); host.className = 'media-grid'; host.id = 'mediaGrid';
  assets.forEach(asset => host.append(mediaCard(asset, options))); return host;
}
function header(titleText, crumb, subtitle = '', actions = '') {
  $('.main-header').innerHTML = `<div><div class="crumb">${esc(crumb)}</div><h1>${esc(titleText)}</h1>${subtitle ? `<div class="subline">${subtitle}</div>` : ''}</div><div class="header-actions">${actions}</div>`;
  document.title = `${titleText} · DirectorX`;
}
function empty(message, subtext, actionHtml = '', iconName = 'film') {
  const host = document.createElement('div'); host.className = 'empty'; host.innerHTML = `<div class="empty-visual">${icon(iconName)}</div><h2>${esc(message)}</h2><p>${esc(subtext)}</p><div class="empty-actions">${actionHtml}</div>`; return host;
}
function filtersSummary() {
  const tags = [];
  if (state.kind) tags.push([`kind`, `${state.kind} only`]);
  if (state.tag) tags.push(['tag', `#${state.tag}`]);
  if (state.folder) tags.push(['folder', state.folder]);
  if (state.status) tags.push(['status', state.status]);
  if (state.aiState) tags.push(['aiState', aiLabel(state.aiState)]);
  return tags;
}
function activeFilters() {
  const host = document.createElement('div'); host.className = 'active-filters'; host.hidden = !filtersSummary().length;
  if (!filtersSummary().length) return host;
  host.append(document.createTextNode('Showing'));
  for (const [key, label] of filtersSummary()) { const chip = document.createElement('span'); chip.className = 'active-filter'; chip.append(document.createTextNode(label)); const button = document.createElement('button'); button.dataset.action = 'clear-filter'; button.dataset.filterKey = key; button.setAttribute('aria-label', `Remove ${label} filter`); button.innerHTML = icon('close'); chip.append(button); host.append(chip); }
  const clear = document.createElement('button'); clear.className = 'link-button'; clear.dataset.action = 'clear-filters'; clear.textContent = 'Clear all'; host.append(clear); return host;
}
function renderLibraryShell() {
  const title = state.folder ? (state.folder.split('/').pop() || 'Folder') : state.kind === 'audio' ? 'Audio' : state.kind === 'image' ? 'Images' : state.kind === 'video' ? 'Videos' : 'All media';
  header(title, state.folder ? `LIBRARY / ${state.folder}` : 'LIBRARY', `<b>${state.total.toLocaleString()}</b> ${state.total === 1 ? 'item' : 'items'} in your library`, state.selected.size ? `<button class="button secondary small" data-action="analyze-selected">${icon('spark')} Index selected</button>` : '');
  const bar = document.createElement('div'); bar.className = 'toolbar';
  const searchLabel = document.createElement('label'); searchLabel.className = 'library-search'; searchLabel.innerHTML = icon('search'); const input = document.createElement('input'); input.type = 'search'; input.id = 'libraryFilter'; input.placeholder = 'Filter by file name, tag, or note'; input.value = state.query; input.autocomplete = 'off'; input.setAttribute('aria-label', 'Filter media in catalog'); searchLabel.append(input); bar.append(searchLabel);
  [['video','Videos'],['audio','Audio'],['image','Images']].forEach(([kind,label]) => { const b = document.createElement('button'); b.className = `filter${state.kind === kind ? ' active' : ''}`; b.dataset.action = 'set-kind'; b.dataset.kind = kind; b.setAttribute('aria-pressed', String(state.kind === kind)); b.innerHTML = `${label}`; bar.append(b); });
  const right = document.createElement('div'); right.className = 'toolbar-right'; const action = document.createElement('button'); action.className = 'icon-button' + (state.selected.size ? ' active' : ''); action.dataset.action = 'toggle-select-all'; action.title = state.selected.size ? 'Clear selection' : 'Select visible page'; action.setAttribute('aria-label', action.title); action.innerHTML = state.selected.size ? icon('check') : icon('plus'); right.append(action);
  const wrap = document.createElement('label'); wrap.className = 'select-wrap'; const sort = document.createElement('select'); sort.id = 'sortSelect'; sort.setAttribute('aria-label', 'Sort library'); [['recent','Latest added'],['oldest','Oldest added'],['title','A–Z title'],['duration','Longest'],['size','Largest file']].forEach(([value,label]) => { const opt = document.createElement('option'); opt.value = value; opt.textContent = label; opt.selected = state.sort === value; sort.append(opt); }); wrap.append(sort); right.append(wrap); right.insertAdjacentHTML('beforeend', icon('chevron','select-chevron')); bar.append(right);
  const shell = document.createElement('div'); shell.append(bar, activeFilters());
  if (state.overview.failed && !state.aiState) { const warning=document.createElement('div'); warning.className='small-note'; warning.style.cssText='display:flex;align-items:center;gap:7px;margin:-6px 0 15px;color:var(--red)'; warning.innerHTML=icon('warn'); const text=document.createElement('span'); text.textContent=`${state.overview.failed} ${state.overview.failed===1?'clip needs':'clips need'} attention while indexing.`; const retry=document.createElement('button'); retry.className='link-button'; retry.dataset.action='retry-failed'; retry.textContent='Retry failed'; warning.append(text,retry); shell.append(warning); }
  const status = document.createElement('div'); status.id = 'libraryResults';
  if (state.loading) { const skeleton = document.createElement('div'); skeleton.className = 'media-grid'; skeleton.innerHTML = Array.from({length:8},() => '<div class="skeleton"></div>').join(''); status.append(skeleton); } else if (!state.items.length) {
    if (state.query || filtersSummary().length) { status.append(empty('No clips match these filters', 'Try removing a filter, or search for a tag, caption, or transcript phrase.', `<button class="button secondary" data-action="clear-filters">Reset filters</button><button class="button primary" data-action="smart">${icon('spark')} Search</button>`, 'search')); }
    else if (state.paused) { /* no-op */ }
    else { status.append(empty('Bring in some footage', 'Register a field drive or work folder. Files stay where they are — DirectorX only adds a catalog, previews, and searchable context.', `<button class="button primary" data-action="import-path">${icon('folder')} Reference a folder</button>${state.overview.total ? '<button class="button secondary" data-action="refresh">Refresh library</button>' : ''}`, 'film')); }
  } else {
    status.append(grid(state.items));
    if (state.pages > 1) { const page = document.createElement('div'); page.className = 'pagination'; page.innerHTML = `<button data-action="page" data-page="${state.page - 1}" ${state.page <= 1 ? 'disabled' : ''}>← Previous</button><span>Page ${state.page} of ${state.pages.toLocaleString()} · ${state.total.toLocaleString()} items</span><button data-action="page" data-page="${state.page + 1}" ${state.page >= state.pages ? 'disabled' : ''}>Next →</button>`; status.append(page); }
  }
  shell.append(status); content.replaceChildren(shell);
  if (state.selected.size) shell.append(selectionBar());
}
function selectionBar() {
  const bar = document.createElement('div'); bar.className = 'selection-bar'; bar.innerHTML = `<span class="selection-count">${state.selected.size}</span><span class="selection-hint">${state.selected.size === 1 ? 'clip selected' : 'clips selected'}</span><div class="selection-actions"><button class="button secondary small" data-action="clear-selection">Clear</button><button class="button secondary small" data-action="save-selection">${icon('spark')} Save selection</button>${state.overview.analyzed > 0 || state.items.some(a => !['analyzed','queued','running'].includes(a.ai_state)) ? `<button class="button secondary small" data-action="analyze-selected">Index selected</button>` : ''}<button class="button primary small" data-action="selection-to-project">${icon('layers')} Add to project ${icon('arrow')}</button></div>`; return bar;
}
async function loadLibrary({background = false} = {}) {
  const generation = ++state.generation; if (!background) { state.loading = true; renderLibraryShell(); }
  const params = new URLSearchParams({page: String(state.page),page_size: String(state.pageSize),sort: state.sort});
  for (const key of ['kind','tag','folder','status','aiState','query']) { if (state[key]) params.set(key === 'aiState' ? 'ai_state' : key, state[key]); }
  try {
    const data = await api(`/api/assets?${params}`);
    if (generation !== state.generation) return;
    state.loading = false; state.items = data.items; state.total = data.total; state.pages = data.pages; state.overview = data.overview;
    if(state.page>state.pages){state.page=state.pages;return loadLibrary({background:true});}
    const valid=new Set(state.items.map(a=>a.id)); for(const id of [...state.selected]){if(id.startsWith('__missing__:'))state.selected.delete(id);}
    rememberReview();
    // A selected batch can span pages. Keep it until explicitly cleared.
    renderLibraryShell(); renderSidebar(data.folders, data.tags); renderProjectCounts();
  } catch (err) { state.loading = false; if (generation === state.generation) { content.innerHTML = ''; content.append(empty('Library could not be loaded', err.message, `<button class="button secondary" data-action="refresh">Try again</button>`, 'warn')); } }
}
function refreshCurrent(background = true) { if (state.view === 'library') loadLibrary({background}); else if (state.view === 'search' && state.searchQuery) runSearch(state.searchQuery, {background,page:state.searchPage}); else if (state.view === 'projects') loadProjects(); else if (state.view === 'selections') loadSelections(); else if (state.view === 'project' && state.activeProject) loadProject(state.activeProject.id, {background}); updateSidebarSummary(); }
async function setView(view) {
  state.view=view; state.page=1; state.activeProject=null; state.activeProjectId=''; state.activeRun=null; state.selected.clear();
  if(view!=='search')state.searchQuery='';
  state.query=''; state.kind=undefined; state.tag=undefined; state.folder=undefined; state.status=undefined; state.aiState=undefined;
  closeDrawer(); $('#mobileMenuButton')?.setAttribute('aria-expanded','false'); $('.sidebar')?.classList.remove('mobile-open');
  $$('#mainNav .nav-item').forEach(b => { const active=b.dataset.view===view; b.classList.toggle('active',active); b.setAttribute('aria-current',active?'page':'false'); });
  if(view==='library'){await loadLibrary();}
  else if(view==='search')renderSearchShell(); else if(view==='projects')loadProjects(); else if(view==='selections')loadSelections();
  syncQueryString();
}
function syncQueryString() {
  const hash = state.view === 'project' && state.activeProject ? `#project/${encodeURIComponent(state.activeProject.id)}` : state.view === 'search' && state.searchQuery ? `#search/${encodeURIComponent(state.searchQuery)}${state.searchPage > 1 ? `/page/${state.searchPage}` : ''}` : `#${state.view}`;
  if (location.hash !== hash) history.replaceState(null, '', hash); rememberReview();
}
function renderSidebar(folders, tags) {
  const all = $('#mediaCount'); if (all) all.textContent = state.overview.total?.toLocaleString() || '0';
  const fhost = $('#folders'); const currentFolders = folders || window.__folders || []; window.__folders = currentFolders; fhost.replaceChildren();
  if (!currentFolders.length) fhost.innerHTML = '<span class="small-note" style="padding:0 9px;font-size:10px;color:var(--quiet)">Folders appear after import</span>';
  currentFolders.slice(0,9).forEach(folder => { const b = document.createElement('button'); b.className = `folder-button${state.folder === folder.path ? ' active' : ''}`; b.dataset.action = 'set-folder'; b.dataset.folder = folder.path; b.style.paddingLeft = `${10 + Math.min(folder.depth,3)*8}px`; b.innerHTML = `${icon('folder')}<span>${esc(folder.name)}</span><span>${folder.count}</span>`; fhost.append(b); });
  const tlist = $('#tagList'); tlist.replaceChildren(); const currentTags = tags || window.__tags || []; window.__tags = currentTags;
  Object.entries(currentTags).slice(0,12).forEach(([tag,count]) => { const b = document.createElement('button'); b.className = 'tag-chip' + (state.tag === tag ? ' active' : ''); b.dataset.action = 'set-tag'; b.dataset.tag = tag; b.textContent = `${tag} ${count}`; tlist.append(b); });
  if (!Object.keys(currentTags).length) tlist.innerHTML = '<span class="small-note" style="font-size:10px;color:var(--quiet)">Add tags as you review</span>';
  renderActivity();
}
function renderActivity() {
  const o = state.overview; const total = o.total || 0; const done = o.analyzed || 0; const queued = o.queued || 0; const failed = o.failed || 0;
  const bg = $('#aiBadge'); bg.textContent = o.analyzed ? `${o.analyzed} ready` : 'Local';
  $('#aiProgress').style.width = `${total ? Math.min(100, Math.round(done / total * 100)) : 0}%`;
  $('#aiCaption').textContent = o.paused ? `Paused · ${queued} waiting` : queued ? `${done} ready · ${queued} queued${failed ? ` · ${failed} failed` : ''}` : failed ? `${failed} need attention` : done ? `${done} of ${total} clips have indexed facts` : `${total ? 'Click to index' : 'Nothing indexed yet'}`;
}
function updateSidebarSummary() { if (state.overview) renderActivity(); }
async function loadOverview() {
  try { const data = await api('/api/overview'); state.overview=data.overview; state.paused=data.paused; renderActivity(); }
  catch { /* keep prior counts when the service is unreachable */ }
}
async function loadProjects() {
  loadOverview(); header('Projects', 'WORKSPACE', 'Collect sources, shape a brief, and move from search to a finished story.', `<button class="button primary" data-action="new-project">${icon('plus')} New project</button>`); content.innerHTML = '<div class="loading">Loading projects…</div>'; try { const data = await api('/api/projects'); state.projects = data.projects; $('#projectCount').textContent = data.projects.length || ''; renderProjects(); } catch (e) { content.innerHTML = `<div class="panel"><p>${esc(e.message)}</p></div>`; } }
function renderProjects() {
  if (!state.projects.length) { content.replaceChildren(empty('Start with a story', 'Create a project, then add the clips that belong in it. Your library stays ready for the next idea.', `<button class="button primary" data-action="new-project">${icon('plus')} New project</button>`, 'layers')); return; }
  const host = document.createElement('div'); host.className = 'project-grid';
  state.projects.forEach(project => { const b = document.createElement('button'); b.className = 'project-card'; b.dataset.action = 'open-project'; b.dataset.projectId = project.id; b.innerHTML = `${icon('layers','project-icon')}<h3>${esc(project.name)}</h3><p>${esc(project.brief || 'No brief yet')}</p><div class="project-card-footer"><span>${project.count} ${project.count === 1 ? 'clip' : 'clips'}</span><span>Updated ${esc(fmtDate(project.updated_at))}</span></div>`; host.append(b); });
  content.replaceChildren(host);
}
function renderProjectCounts() { $('#selectionCount').textContent = state.selections.length || ''; }
async function loadSelections() { loadOverview(); header('Selections', 'WORKSPACE', 'Keep the strongest shots together, ready for a project or handoff.', ''); content.innerHTML = '<div class="loading">Loading selections…</div>'; try { const data = await api('/api/selections'); state.selections = data.selections; renderSelections(); renderProjectCounts(); } catch (e) { content.innerHTML = `<div class="panel"><p>${esc(e.message)}</p></div>`; } }
function renderSelections() {
  if (!state.selections.length) { content.replaceChildren(empty('No selections yet', 'Select a few clips in the library or from Search, then save them here to compare stronger options later.', `<button class="button primary" data-action="go-library">Browse library</button>`, 'spark')); return; }
  const host = document.createElement('div'); host.className = 'project-grid';
  state.selections.forEach(item => { const b = document.createElement('button'); b.className = 'project-card'; b.dataset.action = 'open-selection'; b.dataset.selectionId = item.id; b.innerHTML = `${icon('spark','project-icon')}<h3>${esc(item.title)}</h3><p>${esc(item.note || `${item.count} clips in this selection`)}</p><div class="project-card-footer"><span>${item.count} ${item.count === 1 ? 'clip' : 'clips'}</span><span>${esc(fmtDate(item.created_at))}</span></div>`; host.append(b); }); content.replaceChildren(host);
}
function renderSearchShell(results = null) {
  loadOverview();
  $$('#mainNav .nav-item').forEach(b => { const active=b.dataset.view==='search'; b.classList.toggle('active',active); b.setAttribute('aria-current',active?'page':'false'); });
  header('Search', 'DISCOVER / SEARCH', '', '');
  const panel = document.createElement('section'); panel.className = 'smart-hero';
  panel.innerHTML = `<div class="smart-eyebrow">${icon('spark')} EXPLORE YOUR LIBRARY</div><h2>What are you looking for?</h2><div class="smart-search"><label class="smart-search-input">${icon('search')}<input type="search" id="smartQuery" placeholder="Try a tag, a caption phrase, or a transcript quote…" autocomplete="off" aria-label="Search titles, tags, notes and transcripts"></label><button class="button primary" data-action="smart-search">${icon('spark')} Search</button></div><div class="smart-suggest"><span>Try</span>${['sunrise','interview','rain at night','slow motion','Strong answer'].map(text => `<button class="suggestion" data-action="suggest" data-query="${text}">${text}</button>`).join('')}</div>`;
  const filters=document.createElement('div'); filters.className='search-filters';
  filters.innerHTML = `<label class="search-field-label">Type <span class="select-wrap"><select id="searchKind" aria-label="Filter search results by media type"><option value="">All media</option>${[['video','Videos'],['audio','Audio'],['image','Images']].map(([v,l])=>`<option value="${v}" ${state.kind===v?'selected':''}>${l}</option>`).join('')}</select>${icon('chevron','select-chevron')}</span></label><span class="small-note">Search indexed titles, tags, notes and transcripts.</span>`;
  const body = document.createElement('div'); body.id = 'searchResults'; body.className = 'search-results';
  if (state.searchQuery) { const searching = results === null; body.innerHTML = `<div class="search-note">Searching your library for “${esc(state.searchQuery)}”…</div>`; }
  else { body.append(empty('Search beyond the file name', 'Search titles, tags, notes, scene labels and transcripts. Every result shows why it matched. Open a clip to preview it or add context.', '', 'search')); }
  content.replaceChildren(panel, filters, body);
  const input = $('#smartQuery'); input.value = state.searchQuery; input.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); runSearch(input.value); } });
  if (results !== null) renderSearchResults(results);
}
async function runSearch(query, {background = false, page = 1} = {}) {
  query = query.trim(); if (!query) return;
  state.searchQuery = query; state.searchPage = Math.max(1, Number(page) || 1); state.view = 'search'; state.page = state.searchPage; rememberReview(); syncQueryString();
  $('.main-header .crumb').textContent = 'DISCOVER / SEARCH';
  $$('#mainNav .nav-item').forEach(b => { const active=b.dataset.view==='search'; b.classList.toggle('active',active); b.setAttribute('aria-current',active?'page':'false'); });
  const box = $('#searchResults'); if (!box) renderSearchShell();
  const activeBox = $('#searchResults');
  if (!background && activeBox) activeBox.innerHTML = `<div class="search-note">Searching your library for “${esc(query)}”…</div>`;
  const gen = ++state.searchGeneration;
  const params = new URLSearchParams({q: query, page: String(state.searchPage), limit: '32'});
  if (state.kind) params.set('kind',state.kind); if(state.tag) params.set('tag',state.tag); if(state.status) params.set('status',state.status);
  try {
    const data = await api(`/api/search?${params}`);
    if (gen !== state.searchGeneration) return;
    state.searchResults = data; state.searchItems = data.hits; state.searchPage = data.page; state.page = data.page;
    syncQueryString(); renderSearchResults(data);
  } catch (e) { const current=$('#searchResults'); if (current&&gen===state.searchGeneration) current.innerHTML = `<div class="form-error">${esc(e.message)}</div>`; }
}
function renderSearchResults(data) {
  const box = $('#searchResults'); if (!box) return;
  const head = document.createElement('div'); head.className = 'panel-top';
  const total = data.total ?? data.hits.length;
  head.innerHTML = `<div><h2 class="search-results-heading">Results for <span>“${esc(data.query)}”</span></h2><div class="small-note">${total.toLocaleString()} ${total === 1 ? 'match' : 'matches'}${data.lexical ? ' · indexed text search' : ''}${data.pages > 1 ? ` · Page ${data.page} of ${data.pages.toLocaleString()}` : ''}</div></div>${data.hits.length ? `<button class="button secondary small" data-action="analyze-visible">${icon('spark')} Index results</button>` : ''}`;
  if (!data.hits.length) { box.replaceChildren(head, empty('No indexed matches yet', data.notes?.[0] || 'Try a simpler word or add a note that should be searchable.', `<button class="button secondary" data-action="clear-search-filters">Clear search filters</button><button class="button secondary" data-action="go-library">Browse all media</button>`, 'search')); return; }
  state.searchItems = data.hits;
  const gridHost = grid(data.hits);
  data.hits.forEach((hit, index) => { const why = document.createElement('div'); why.className = 'why'; hit.why?.slice(0,3).forEach(reason => { const chip = document.createElement('span'); chip.className = 'why-chip'; chip.title = reason.terms?.length ? `Matched: ${reason.terms.join(', ')}` : ''; chip.innerHTML = `<strong>${esc(reason.label)}</strong>${reason.terms?.length ? ` · ${esc(reason.terms.slice(0,2).join(', '))}` : ''}`; why.append(chip); }); gridHost.children[index]?.append(why); });
  // A film name links to whole-asset metadata; subtitle hits point to their
  // exact source ranges and explicitly say the full file opens for preview.
  data.cue_hits?.forEach(cue => { const card=gridHost.querySelector(`[data-asset-id="${CSS.escape(cue.asset_id)}"]`); if(!card)return; const list=document.createElement('div'); list.className='cue-hits'; data.cue_hits.filter(x=>x.asset_id===cue.asset_id).forEach(item=>{const b=document.createElement('button');b.type='button';b.className='cue-hit';b.dataset.action='jump-cue';b.dataset.assetId=item.asset_id;b.dataset.start=String(item.start_s);b.title=`Open the full source at this range: ${fmtTime(item.start_s)}–${fmtTime(item.end_s)}`;const time=document.createElement('span');time.className='cue-time';time.textContent=`${fmtTime(item.start_s)}–${fmtTime(item.end_s)}`;const text=document.createElement('span');text.textContent=item.text;b.append(time,text);list.append(b);}); card.append(list); });
  box.replaceChildren(head, gridHost);
  if (data.cue_total > (data.cue_hits?.length||0)) { const note=document.createElement('p');note.className='small-note';note.textContent=`Showing ${data.cue_hits?.length||0} of ${data.cue_total} matching subtitle spans. Narrow the library or search to focus.`;box.append(note); }
  if (data.pages > 1) { const navigation=document.createElement('div'); navigation.className='pagination'; navigation.innerHTML=`<button data-action="search-page" data-page="${data.page - 1}" ${data.page <= 1 ? 'disabled' : ''}>← Previous</button><span>Page ${data.page} of ${data.pages.toLocaleString()}</span><button data-action="search-page" data-page="${data.page + 1}" ${data.page >= data.pages ? 'disabled' : ''}>Next →</button>`; box.append(navigation); }
  if (state.selected.size) box.append(selectionBar());
}
function selectionIds() { return [...state.selected]; }
function showModal(html, wide = false) {
  closeModal(); const opener=document.activeElement instanceof HTMLElement ? document.activeElement : null;
  const backdrop = document.createElement('div'); backdrop.className = 'modal-backdrop'; backdrop.id = 'modalBackdrop'; backdrop.innerHTML = `<section class="modal${wide ? ' wide' : ''}" role="dialog" aria-modal="true" aria-labelledby="modalTitle">${html}</section>`; document.body.append(backdrop);
  backdrop.querySelector('[role="dialog"]').__opener=opener;
  document.addEventListener('keydown',escapeHandler); document.body.classList.add('modal-open');
  const focusable = backdrop.querySelector('.modal input:not([type=hidden]),.modal textarea,.modal select') || backdrop.querySelector('.modal button'); focusable?.focus();
  backdrop.addEventListener('click', e => { if (e.target === backdrop) closeModal(); });
  return backdrop;
}
function closeModal() { const modal=$('#modalBackdrop'); const previous=modal?.querySelector('[role="dialog"]')?.__opener; modal?.remove(); document.removeEventListener('keydown',escapeHandler); document.body.classList.toggle('modal-open',!!$('#drawerBackdrop')); if(previous?.isConnected) previous.focus?.(); }
function openNewProject() {
  showModal(`<div class="modal-head"><div><h2 id="modalTitle">New project</h2><p class="modal-sub">Give this edit a working title. You can change the brief later.</p></div><button class="icon-button" data-action="close-modal" aria-label="Close">${icon('close')}</button></div><form id="newProjectForm"><label class="field-label" for="projectName">Project name</label><input class="input" id="projectName" name="name" maxlength="100" required placeholder="Harbor after the storm" autocomplete="off"><div class="form-row"><label><span class="field-label">Target duration (seconds)</span><input class="input" id="projectTarget" name="duration" type="number" min="2" max="7200" value="60" required></label></div><label class="field-label" for="projectBrief">Creative brief <span style="color:var(--quiet)">· optional</span></label><textarea class="textarea" id="projectBrief" name="brief" maxlength="4000" placeholder="What story should the edit tell? What should viewers understand or feel?"></textarea><div id="formError" class="form-error" hidden></div><div class="modal-actions"><button type="button" class="button secondary" data-action="close-modal">Cancel</button><button class="button primary" type="submit">Create project ${icon('arrow')}</button></div></form>`);
  $('#newProjectForm').addEventListener('submit', async e => { e.preventDefault(); const button = e.submitter || e.currentTarget.querySelector('button[type=submit]'); button.disabled = true; try { const project = await api('/api/projects', {method:'POST',body:{name:$('#projectName').value,brief:$('#projectBrief').value,target_duration_s:Number($('#projectTarget').value)}}); closeModal(); toast(`Project “${project.name}” created`); await openProject(project.id); } catch (err) { const eBox = $('#formError'); eBox.hidden = false; eBox.textContent = err.message; button.disabled = false; } });
}
async function openProject(projectId, {background = false} = {}) {
  state.view = 'project'; state.activeProject = null; state.selected.clear(); $$('#mainNav .nav-item').forEach(b => { b.classList.remove('active'); b.setAttribute('aria-current','false'); }); loadOverview();
  if (!background) { header('Project', 'WORKSPACE / PROJECT', '', ''); content.innerHTML = '<div class="loading">Loading project…</div>'; }
  try {
    const [project,runs]=await Promise.all([api(`/api/projects/${encodeURIComponent(projectId)}`),api(`/api/runs?project_id=${encodeURIComponent(projectId)}`)]);
    if(state.view!=='project'||state.activeProject?.id&&state.activeProject.id!==projectId)return;
    state.activeProject = project; state.activeProjectId=project.id; state.activeRun=runs.runs[0]||null; rememberReview(); if (state.view !== 'project') return; syncQueryString(); renderProject();
  }
  catch (e) { if (!background) content.innerHTML = `<div class="panel"><p>${esc(e.message)}</p><button class="button secondary" data-action="go-projects">All projects</button></div>`; }
}
function renderProject() {
  const p = state.activeProject; if (!p) return;
  header(p.name, 'WORKSPACE / PROJECT', `${p.assets.length} ${p.assets.length === 1 ? 'clip' : 'clips'} in the project media bin`, `<button class="button secondary small" data-action="go-projects">${icon('back')} Projects</button><button class="button primary small" data-action="edit-project" id="editProjectButton">${icon('edit')} Edit brief</button>`);
  const panel = document.createElement('div'); panel.className = 'project-brief';
  panel.innerHTML = `<div><div class="brief-label">CREATIVE BRIEF</div><p>${esc(p.brief || 'No brief yet — add one to clarify the story direction.')}</p><div class="project-meta"><span>Target ${fmtTime(p.target_duration_s)}</span><span>${esc(fmtDate(p.updated_at))}</span></div></div>`;
  const tools = document.createElement('div'); tools.className = 'project-toolbar';
  const search = document.createElement('label'); search.className = 'library-search'; search.innerHTML = icon('search'); const input = document.createElement('input'); input.type='search'; input.id='projectFilter'; input.placeholder='Filter project clips'; input.value=state.projectQuery||''; input.setAttribute('aria-label','Filter project clips'); search.append(input); tools.append(search);
  const count = document.createElement('span'); count.className='result-count'; count.textContent = `${state.selected.size ? `${state.selected.size} selected · ` : ''}${p.assets.length} ${p.assets.length === 1 ? 'clip' : 'clips'}`; tools.append(count);
  const r = document.createElement('div'); r.className='right'; r.innerHTML = `<button class="button secondary small" data-action="go-library">${icon('plus')} Add from library</button><button class="button secondary small" data-action="save-selection">${icon('spark')} Save selection</button><button class="button primary small" data-action="project-prompt" ${p.assets.some(a => a.status !== 'available') ? 'disabled title="Reconnect offline clips first"' : ''}>${icon('play')} Build with DirectorX</button>`; tools.append(r);
  const result = document.createElement('div'); result.id='projectResults'; const query=(state.projectQuery||'').toLowerCase(); const filtered=p.assets.filter(a => !query || `${a.title} ${a.tags.join(' ')} ${a.notes.join(' ')}`.toLowerCase().includes(query));
  if (!p.assets.length) result.append(empty('This project needs footage', 'Go to the library and select the shots that should be available to this story. Search and browse both work.', `<button class="button primary" data-action="go-library">${icon('film')} Add clips from library</button>`, 'layers'));
  else if (!filtered.length) result.append(empty('No clips match this filter', 'Clear the filter to see everything in the project.', `<button class="button secondary" data-action="clear-project-filter">Clear filter</button>`, 'search'));
  else result.append(grid(filtered, {project:true}));
  content.replaceChildren(panel, tools, result);
  const runHost=document.createElement('div'); runHost.id='runPanel'; content.prepend(runHost); renderRunPanel();
  if (state.selected.size) content.append(selectionBar());
}
async function loadProject(projectId, {background = false} = {}) { await openProject(projectId, {background}); }
function openEditProject() {
  const p = state.activeProject; if (!p) return;
  showModal(`<div class="modal-head"><div><h2 id="modalTitle">Edit project brief</h2><p class="modal-sub">Refine the direction for this project.</p></div><button class="icon-button" data-action="close-modal" aria-label="Close dialog">${icon('close')}</button></div><form id="editProjectForm"><label class="field-label">Project name</label><input class="input" id="editProjectName" maxlength="100" value="${esc(p.name)}" required><div class="form-row"><label><span class="field-label">Target duration (seconds)</span><input class="input" id="editProjectTarget" type="number" min="2" max="7200" value="${p.target_duration_s}" required></label></div><label class="field-label">Creative brief</label><textarea class="textarea" id="editProjectBrief" maxlength="4000">${esc(p.brief)}</textarea><div id="formError" class="form-error" hidden></div><div class="modal-actions"><button type="button" class="button secondary" data-action="close-modal">Cancel</button><button class="button primary" type="submit">Save changes</button></div></form>`);
  $('#editProjectForm').addEventListener('submit', async e => { e.preventDefault(); const button = e.currentTarget.querySelector('button[type=submit]'); button.disabled=true; try { const updated=await api(`/api/projects/${encodeURIComponent(p.id)}/content`,{method:'PATCH',body:{name:$('#editProjectName').value,brief:$('#editProjectBrief').value,target_duration_s:Number($('#editProjectTarget').value)}}); state.activeProject=updated; closeModal(); renderProject(); toast('Project updated'); } catch(err) { const box=$('#formError'); box.hidden=false; box.textContent=err.message; button.disabled=false; } });
}
let pendingArchive = null;
function openArchive() {
  pendingArchive=null;
  showModal(`<div class="modal-head"><div><h2 id="modalTitle">Library archive</h2><p class="modal-sub">Carry your curated decisions — not the footage. Archives include labels, notes, observations, selections and project briefs, plus the identities needed to match media again.</p></div><button class="icon-button" data-action="close-modal" aria-label="Close dialog">${icon('close')}</button></div><div class="archive-panel"><div><h3 class="section-title" style="margin-bottom:8px">Save this library's context</h3><a class="button primary" href="/api/archive/export" download="directorx-curation.json" id="archiveDownload">${icon('download')} Download archive</a><p class="small-note" style="margin-top:10px">Footage, thumbnails, transcripts and model outputs are not included. Store the JSON with your project backup.</p></div><div style="border-top:1px solid var(--line);padding-top:18px"><h3 class="section-title" style="margin-bottom:8px">Restore annotations to this library</h3><p class="small-note" id="archiveChooserNote">Choose an archive made by DirectorX. Nothing changes until you review the preflight and confirm. Media must match by content fingerprint.</p><input type="file" id="archiveFile" class="file-picker" accept=".json,application/json"><div class="archive-actions" style="margin-top:10px"><button class="button secondary" type="button" data-action="choose-archive">${icon('folder')} Choose archive…</button></div><div id="archivePreview"></div></div></div><div class="modal-actions"><button class="button secondary" type="button" data-action="close-modal">Close</button></div>`);
  const applyResolve=()=>{
    if(!pendingArchive || !pendingArchive.resolve) return Promise.resolve();
    return api(`/api/archive/restore`,{method:'POST',body:{...pendingArchive.archive,resolve:pendingArchive.resolve}}).then(data=>{closeModal();toast('Annotations restored');refreshCurrent();return data;});
  };
  window.__applyArchive=applyResolve;
  $('#archiveFile').addEventListener('change',async e=>{
    const file=e.currentTarget.files?.[0];if(!file)return;if(file.size>25_000_000){toast('Archive must be smaller than 25 MB',true);return;}
    try { const parsed=JSON.parse(await file.text()); const preview=await api('/api/archive/preview',{method:'POST',body:parsed}); pendingArchive={archive:parsed,preview,resolve:{},title:file.name}; renderArchivePreview(preview,file.name); }
    catch(err){const host=$('#archivePreview');host.innerHTML=`<div class="form-error">${esc(err.message)}</div>`;pendingArchive=null;}
  });
  api('/api/overview').then(data=>{ if(!$('#modalBackdrop'))return; const host=$('#archivePreview'); const existing=$('#archiveDownload'); if(existing&&!pendingArchive)existing.title=`${data.overview.total} assets · ${data.overview.human_corrected} clips with human observations`; }).catch(()=>{});
}
function renderArchivePreview(preview,name) {
  const host=$('#archivePreview');if(!host)return;
  const count=preview.archive_counts;
  const matched=preview.matched;
  host.innerHTML=`<p class="small-note" id="archiveChooserNote">${esc(name)} · Checked in this library. No changes applied yet.</p><div class="archive-counts" style="margin-top:10px"><span>${count.assets} assets</span><span>${count.observations} observations</span><span>${count.collections} collections</span><span>${count.projects} projects</span></div><div class="archive-status"><div class="ai-context"><span class="context-pill">${icon('check')} ${matched} of ${count.assets} media matched by fingerprint</span>${preview.can_restore?'':`<span class="context-pill" style="color:var(--red);border-color:var(--red)">${icon('warn')} ${preview.missing.length} need relinking</span>`}</div>`;
  if(preview.can_restore){host.lastElementChild.insertAdjacentHTML('beforeend',`<p class="small-note">Missing labels and observations will be added. Existing local labels and notes are kept, and existing project names are not overwritten.</p><div class="archive-actions" style="margin-top:12px"><button class="button primary small" type="button" data-action="apply-archive">${icon('check')} Restore to this library</button></div>`);return;}
  host.lastElementChild.insertAdjacentHTML('beforeend',`<p class="small-note">Connect or relink these originals in the library first. Files with changed content are not accepted by filename alone.</p><ul class="archive-missing">${preview.missing.slice(0,10).map(item=>`<li>${esc(item.title)} <span class="muted">${esc(item.archived_path||item.fingerprint)}</span></li>`).join('')}</ul>${preview.missing.length>10?`<p class="small-note">…and ${preview.missing.length-10} more.</p>`:''}<div class="archive-actions" style="margin-top:12px"><button class="button secondary small" type="button" data-action="preview-archive-again">${icon('refresh')} Check again</button></div>`);
}
async function previewArchiveAgain(){if(!pendingArchive)return;try{const preview=await api('/api/archive/preview',{method:'POST',body:pendingArchive.archive});pendingArchive.preview=preview;renderArchivePreview(preview,pendingArchive.title);}catch(err){toast(err.message,true);}}
async function launchProject(configPath='') {
  const p=state.activeProject; if(!p)return;
  if(!p.brief.trim()){toast('Add a creative brief before running the director',true);return;}
  const button=$('[data-action=launch-project-start]');if(button)button.disabled=true;
  try { const run=await api(`/api/projects/${encodeURIComponent(p.id)}/launch`,{method:'POST',body:{config_path:configPath}}); state.activeRun=run; renderRunPanel(); toast('Director task started in the background'); }
  catch(err){const host=$('#runLaunchError');if(host){host.textContent=err.message;host.hidden=false;}else toast(err.message,true);if(button)button.disabled=false;}
}
function renderRunPanel() {
  const host=$('#runPanel');if(!host)return;
  const run=state.activeRun; if(!run){host.replaceChildren();return;}
  host.className='run-status'; host.setAttribute('role','status'); host.setAttribute('aria-live','polite');
  host.innerHTML=`<div class="run-header"><strong>Director run</strong><span class="run-state ${esc(run.status)}">${esc(run.status)}</span></div><p class="run-note">${esc(run.message)}</p>${run.artifacts_dir?`<div class="small-note" style="overflow-wrap:anywhere">Artifacts: <span style="font-family:var(--mono);font-size:11px">${esc(run.artifacts_dir)}</span></div>`:''}<div class="run-actions"><button class="button secondary small" data-action="open-run-log">${icon('sliders')} View log</button>${run.id?`<button class="button secondary small" data-action="open-run-results" data-run-id="${esc(run.id)}">${icon('film')} Beat &amp; revision previews</button>`:''}${run.status==='completed'&&run.final_video?`<a class="side-link" href="/api/runs/${encodeURIComponent(run.id)}/video" target="_blank" rel="noopener">Open final video ↗</a>`:''}${['starting','running'].includes(run.status)?`<button class="button secondary small danger" data-action="stop-run">Stop</button>`:''}</div>`;
}
async function openRunResults(runId) {
  if(!runId)return;
  showModal(`<div class="modal-head"><div><h2 id="modalTitle">Beat previews &amp; revisions</h2><p class="modal-sub">Timeline output times and original source ranges for this run. Preview frames come from the source files, not an unrendered intermediate cut.</p></div><button class="icon-button" data-action="close-modal" aria-label="Close dialog">${icon('close')}</button></div><div id="runResultsBody"><div class="loading">Reading run results…</div></div><div class="modal-actions"><button class="button secondary" data-action="close-modal">Close</button></div>`);
  try {
    const data=await api(`/api/runs/${encodeURIComponent(runId)}/results`); if(!$('#runResultsBody'))return;
    if(!data.available){$('#runResultsBody').innerHTML=`<div class="obs-empty">${esc(data.reason||'No results yet.')}</div>`;return;}
    const fmtPair=r=>`${r.source_name||'source'} · ${fmtTime(r.source_start_s)}–${fmtTime(r.source_end_s)}`;
    const beatHtml=data.beats.map((beat,i)=>`<article class="run-beat"><div class="run-beat-head"><strong>Beat ${i+1} · ${esc(beat.beat_id)}</strong><span class="small-note">Output ${fmtTime(beat.output_start_s)}–${fmtTime(beat.output_end_s)}</span></div><p>${esc(beat.story_content||'')}</p>${beat.narration?`<p class="small-note"><strong>Narration:</strong> ${esc(beat.narration)}</p>`:''}${(beat.clips||[]).map(clip=>`<div class="run-source-row"><span>${esc(clip.source_name||'Unresolved source')} · <b>${fmtTime(clip.source_start_s)}–${fmtTime(clip.source_end_s)}</b></span>${clip.source_video?`<button class="button secondary small" data-action="seek-source" data-path="${esc(clip.source_video)}" data-start="${clip.source_start_s}" data-end="${clip.source_end_s}">Preview source range</button>`:'<span class="small-note">Source path unavailable</span>'}</div>`).join('')||'<p class="small-note">No mapped source clips yet.</p>'}</article>`).join('');
    const revisions=(data.comparisons||[]).map(c=>`<details class="run-revision"><summary>Revision ${esc(String(c.revision))} · ${esc(c.before_id)} → ${esc(c.after_id)}</summary>${c.issues?.length?`<ul>${c.issues.map(issue=>`<li>${esc(issue.description)}${issue.timestamp_s!=null?` <span class="small-note">at ${fmtTime(issue.timestamp_s)}</span>`:''}</li>`).join('')}</ul>`:''}${c.range_comparison_available===false?'<p class="small-note">Earlier run did not save a comparable timeline snapshot.</p>':Object.keys(c.changed_source_ranges||{}).length?Object.entries(c.changed_source_ranges).map(([id,v])=>`<div class="small-note"><strong>${esc(id)}</strong> · before: ${v.before.map(fmtPair).join(', ')||'none'} → after: ${v.after.map(fmtPair).join(', ')||'none'}</div>`).join(''):'<p class="small-note">No recorded source-range changes for the affected beats.</p>'}${(c.changed_grounded_clips||[]).length?`<p class="small-note">Changed grounded clips: ${c.changed_grounded_clips.map(esc).join(', ')}</p>`:''}${c.before_review_passed===false?`<p class="small-note">Baseline review: not passed${c.after_review_passed===true?' → final review passed':''}</p>`:''}${Object.keys(c.before_narration||{}).some(id=>c.before_narration[id]!==c.after_narration?.[id])?Object.keys(c.before_narration).filter(id=>c.before_narration[id]!==c.after_narration?.[id]).map(id=>`<p class="small-note"><strong>Narration ${esc(id)}</strong><br>Before: ${esc(c.before_narration[id]||'untimed')}<br>After: ${esc(c.after_narration?.[id]||'untimed')}</p>`).join(''):''}</details>`).join('');
    $('#runResultsBody').innerHTML=`<p class="small-note">${esc(data.notice||'')}</p><p class="small-note">Review: ${data.review_passed===true?'passed':data.review_passed===false?'not passed':'not recorded yet'}${data.review?.summary?' · '+esc(data.review.summary):''}</p><div id="exportPanel" class="export-panel"></div><section><h3 class="section-title">Beat-by-beat</h3>${beatHtml||'<div class="obs-empty">No timeline beats yet.</div>'}</section><section style="margin-top:18px"><h3 class="section-title">Revision changes</h3>${revisions||'<div class="obs-empty">No promoted revisions yet.</div>'}</section>`;
    refreshExport(runId);
  } catch(err) {$('#runResultsBody').innerHTML=`<div class="form-error">${esc(err.message)}</div>`;}
}
async function refreshExport(runId) {
  const panel=$('#exportPanel');if(!panel||!runId)return;
  try{const status=await api(`/api/runs/${encodeURIComponent(runId)}/export`);if(!panel.isConnected)return;
    if(status.status==='unavailable'){panel.innerHTML=`<p class="small-note">720p export unavailable: ${esc(status.reason||'the run is not complete')}</p>`;return;}
    panel.innerHTML=`<div class="run-source-row"><span><strong>Review copy · up to 720p</strong> · ${esc(status.status)}${status.size_bytes?' · '+fmtSize(status.size_bytes):''}<br><span class="small-note">${esc(status.message||'')}</span></span><span class="run-actions">${status.status==='ready'?`<a class="button primary small" href="${esc(status.download_url)}">${icon('download')} Download review MP4</a>`:['failed','not_created'].includes(status.status)?`<button class="button secondary small" data-action="create-export" data-run-id="${esc(runId)}">${icon('film')} ${status.status==='failed'?'Retry export':'Create review copy'}</button>`:''}</span></div>`;
    if(['queued','running'].includes(status.status))setTimeout(()=>{if($('#exportPanel'))refreshExport(runId);},1200);
  }catch(err){if(panel.isConnected)panel.innerHTML=`<p class="small-note">${esc(err.message)}</p>`;}
}
async function previewSourceRange(path,start,end) {
  // Backslashes in Windows run artifacts and forward slashes in catalog
  // paths denote the same file; drive-letter casing can differ as well.
  const norm=value=>value.replaceAll('\\','/').replace(/^(\w):\//,(_,drive)=>`${drive.toLowerCase()}:/`).toLowerCase();
  // Resolve through catalog assets, never read arbitrary filesystem paths.
  const name=norm(path).split('/').pop();
  const data=await api('/api/assets?page_size=3&search='+encodeURIComponent(name));
  const match=(data.items||[]).find(item=>norm(item.path)===norm(path));
  if(!match){toast('This source is no longer in the catalog. Reconnect it to preview the range.',true);return;}
  await openAsset(match.id,{at:Number(start),endAt:Number(end)});
}
function openRunLog() {
  const run=state.activeRun;if(!run)return;
  showModal(`<div class="modal-head"><div><h2 id="modalTitle">Director run log</h2><p class="modal-sub">${esc(run.project_name||'')} · ${esc(run.status)} · newest output is shown first at the bottom.</p></div><button class="icon-button" data-action="close-modal" aria-label="Close dialog">${icon('close')}</button></div><pre class="command-box" id="runLogText">${esc(run.log_tail||'No output has been written yet.')}</pre><div class="small-note" style="margin-top:10px">Secrets may appear in provider errors; review before sharing this log.</div><div class="modal-actions"><button class="button secondary" data-action="close-modal">Close</button></div>`);
}
function renderPreflight(data) {
  const host=$('#preflightResults');if(!host)return;
  const weight={blocker:'error',warning:'warning',pass:'ready'};
  host.innerHTML=`<div class="archive-counts"><span>${data.summary.blockers} blocker${data.summary.blockers===1?'':'s'}</span><span>${data.summary.warnings} warning${data.summary.warnings===1?'':'s'}</span><span>${data.summary.passed} passed</span></div><ul class="preflight-list">${data.checks.map(item=>`<li class="preflight-item ${esc(item.status)}"><span class="preflight-badge">${esc(item.status==='blocker'?'BLOCKER':item.status==='warning'?'WARNING':item.status==='info'?'INFO':'PASS')}</span><div><strong>${esc(item.area)} · ${esc(item.name)}</strong><p>${esc(item.detail)}</p>${item.next?`<p class="preflight-next">${esc(item.next)}</p>`:''}</div></li>`).join('')}</ul><p class="small-note">${esc(data.note)}</p>`;
  const button=$('[data-action=launch-project-start]');if(button)button.disabled=data.status==='blocked'||!state.activeProject?.brief.trim();
}
function openProjectPrompt() {
  const p=state.activeProject;if(!p)return;
  showModal(`<div class="modal-head"><div><h2 id="modalTitle">Preflight &amp; start a run</h2><p class="modal-sub">Review local readiness for “${esc(p.name)}”. The checks do not call model providers or change source media.</p></div><button class="icon-button" data-action="close-modal" aria-label="Close dialog">${icon('close')}</button></div><div id="preflightResults" class="preflight-results" aria-live="polite"><div class="loading">Checking media, subtitles, configuration, music and output…</div></div><div id="preflightModelTest"><button class="button secondary small" type="button" data-action="test-models">Test model connections</button><p class="small-note">Optional. Sends one minimal text request and one text+64px synthetic-image request, with up to 24 completion tokens each and no source media; charges may still apply.</p></div><div id="modelTestResults" aria-live="polite"></div><div id="runLaunchError" class="form-error" hidden></div><div class="run-status" id="runPanel"></div><div class="modal-actions"><button class="button secondary" data-action="close-modal">Cancel</button><button class="button secondary" data-action="prepare-run">${icon('edit')} Save brief file</button><button class="button primary" data-action="run-preflight">${icon('refresh')} Check again</button><button class="button primary" data-action="launch-project-start" disabled>${icon('play')} Start director run</button></div>`);
  runPreflight();
  api('/api/runs?project_id='+encodeURIComponent(p.id)).then(data=>{if(!$('#modalBackdrop'))return;const latest=data.runs[0];if(latest&&['starting','running','completed','failed','cancelled'].includes(latest.status)){state.activeRun=latest;renderRunPanel();}}).catch(()=>{});
}
async function testModelConnections() {
  const p=state.activeProject;if(!p)return;
  const button=$('[data-action=test-models]'),host=$('#modelTestResults');if(button)button.disabled=true;
  if(host)host.innerHTML='<div class="loading">Testing model connections…</div>';
  try{const data=await api(`/api/projects/${encodeURIComponent(p.id)}/model-check`,{method:'POST',body:{}});if(!$('#modelTestResults'))return;
    $('#modelTestResults').innerHTML=`<ul class="preflight-list">${data.results.map(item=>`<li class="preflight-item ${item.status==='reachable'?'pass':item.status==='failed'?'blocker':'info'}"><span class="preflight-badge">${item.status==='reachable'?'PASS':item.status==='failed'?'FAILED':'NOT RUN'}</span><div><strong>${esc(item.provider)} · ${esc(item.model||'')}</strong><p>${item.reason?esc(item.reason):esc(item.note||'')}${item.elapsed_s!=null?' · '+item.elapsed_s+'s':''}</p></div></li>`).join('')}</ul><p class="small-note">${esc(data.note)}</p>`;
  }catch(err){if($('#modelTestResults'))$('#modelTestResults').innerHTML=`<div class="form-error">${esc(err.message)}</div>`;}
  finally{if(button)button.disabled=false;}
}
async function runPreflight() {
  const p=state.activeProject;if(!p)return;
  const button=$('[data-action=run-preflight]'),host=$('#preflightResults');if(button)button.disabled=true;
  try { const data=await api(`/api/projects/${encodeURIComponent(p.id)}/preflight`); if(host)renderPreflight(data); }
  catch(err){if(host)host.innerHTML=`<div class="form-error">${esc(err.message)}</div>`;}
  finally{if(button)button.disabled=false;}
}
function openPreparePlan(plan) {
  showModal(`<div class="modal-head"><div><h2 id="modalTitle">Saved project brief</h2><p class="modal-sub">Preflight for “${esc(plan.project_name)}”. The brief is saved to disk with absolute source paths, ready for a CLI run.</p></div><button class="icon-button" data-action="close-modal" aria-label="Close dialog">${icon('close')}</button></div><p class="small-note">Brief file: <span style="font-family:var(--mono);overflow-wrap:anywhere">${esc(plan.brief_path)}</span></p><p class="small-note" style="margin-top:7px">Video sources, in project-bin order: ${plan.source_ids.map(esc).join(' → ')||'none'}</p>${plan.excluded_assets.length?`<p class="small-note">Stays in bin, not used as director input: ${plan.excluded_assets.map(a=>esc(a.title)).join(', ')}</p>`:''}<label class="field-label" style="margin-top:15px">Start from a terminal</label><pre class="command-box" id="runCommand">${esc(plan.command)}</pre><p class="small-note" style="margin-top:9px">Artifacts will be saved under <span style="font-family:var(--mono);overflow-wrap:anywhere">${esc(plan.artifacts_dir)}</span>.</p><div class="modal-actions"><button class="button secondary" data-action="copy-command">${icon('check')} Copy command</button><button class="button primary" data-action="close-modal">Done</button></div>`);
  window.__projectCommand=plan.command;
}
async function copyCommand() { try { await navigator.clipboard.writeText(window.__projectCommand || ''); toast('Command copied'); } catch { const el=$('#runCommand'); const range=document.createRange(); range.selectNodeContents(el); const sel=getSelection(); sel.removeAllRanges(); sel.addRange(range); toast('Command selected — press Ctrl/Cmd+C to copy'); } }
async function saveSelection() {
  const assetIds=selectionIds(); if(!assetIds.length) return;
  const project=state.activeProject; const count=assetIds.length;
  showModal(`<div class="modal-head"><div><h2 id="modalTitle">Save a selection</h2><p class="modal-sub">${count} ${count===1?'clip':'clips'} will be saved together. You can use the selection again in any project.</p></div><button class="icon-button" data-action="close-modal" aria-label="Close dialog">${icon('close')}</button></div><form id="saveSelectionForm"><label class="field-label">Selection name</label><input class="input" id="selectionName" maxlength="100" required placeholder="${esc(project ? `${project.name} — selects` : 'Morning picks')}" autocomplete="off"><label class="field-label" style="display:block;margin-top:14px">Note <span style="color:var(--quiet)">· optional</span></label><textarea class="textarea" id="selectionNote" maxlength="2000" placeholder="Why these shots?"></textarea><div id="formError" class="form-error" hidden></div><div class="modal-actions"><button type="button" class="button secondary" data-action="close-modal">Cancel</button><button class="button primary" type="submit">Save selection</button></div></form>`);
  $('#saveSelectionForm').addEventListener('submit',async e=>{e.preventDefault();const button=e.currentTarget.querySelector('button[type=submit]');button.disabled=true;try{const savedTitle=$('#selectionName').value.trim();await api('/api/selections',{method:'POST',body:{title:savedTitle,note:$('#selectionNote').value,asset_ids:assetIds}});closeModal();state.selected.clear();toast(`Saved “${savedTitle}”`);rememberReview();refreshCurrent();}catch(err){const box=$('#formError');box.hidden=false;box.textContent=err.message;button.disabled=false;}});
}
function openSelection(id) {
  const selection=state.selections.find(x=>x.id===id); if(!selection) return;
  state.view='project'; header(selection.title,'WORKSPACE / SELECTION',`${selection.asset_ids.length} ${selection.asset_ids.length===1?'clip':'clips'} saved together`,`<button class="button secondary small" data-action="go-selections">${icon('back')} Selections</button><button class="button primary small" data-action="selection-new-project">${icon('layers')} Use in new project</button>`);
  content.innerHTML='<div class="loading">Loading selection clips…</div>';
  Promise.all(selection.asset_ids.map(id => api(`/api/assets/${encodeURIComponent(id)}`))).then(assets=>{ if(state.view!=='project')return; const shell=document.createElement('div'); if(selection.note){const note=document.createElement('div');note.className='panel';note.innerHTML=`<p>${esc(selection.note)}</p>`;shell.append(note);} state.selectionAssets=assets; shell.append(grid(assets)); content.replaceChildren(shell); });
}
function openImport() {
  showModal(`<div class="modal-head"><div><h2 id="modalTitle">Reference a source location</h2><p class="modal-sub">Register an existing folder or field drive in place. Nothing is moved. This adds the catalog entries. Open AI understanding afterward to index the available notes and metadata.</p></div><button class="icon-button" data-action="close-modal" aria-label="Close dialog">${icon('close')}</button></div><form id="importForm"><label class="field-label" for="importPath">Folder or media path on this computer</label><input class="input" id="importPath" name="path" required placeholder="/Volumes/ShootDrive/2026-harbor" autocomplete="off"><div class="small-note" style="margin-top:11px">The browser cannot read a folder path on its own. DirectorX runs locally, so the server reads the path you explicitly enter. Only this location is registered.</div><div id="formError" class="form-error" hidden></div><div class="modal-actions"><button type="button" class="button secondary" data-action="close-modal">Cancel</button><button class="button primary" type="submit">Register location</button></div></form>`);
  $('#importForm').addEventListener('submit',async e=>{e.preventDefault();const button=e.currentTarget.querySelector('button[type=submit]');button.disabled=true;button.textContent='Registering…';try{const data=await api('/api/reference',{method:'POST',body:{path:$('#importPath').value}});closeModal();toast(`${data.added} ${data.added===1?'item':'items'} registered`);state.view='library';state.kind=undefined;state.folder=undefined;state.query='';await loadLibrary();}catch(err){const box=$('#formError');box.hidden=false;box.textContent=err.message;button.disabled=false;button.textContent='Register location';}});
}
function openActivity() {
  const o=state.overview;
  showModal(`<div class="modal-head"><div><h2 id="modalTitle">AI understanding</h2><p class="modal-sub">Media is browsable as soon as it enters the catalog. Indexing reads local metadata, existing transcripts, scene notes and sidecars in the background — this pass needs no API key.</p></div><button class="icon-button" data-action="close-modal" aria-label="Close dialog">${icon('close')}</button></div><div class="stat-grid" style="grid-template-columns:repeat(3,1fr)"><div class="stat"><div class="stat-value">${o.analyzed||0}</div><div class="stat-label">Facts indexed</div></div><div class="stat"><div class="stat-value">${o.queued||0}</div><div class="stat-label">Waiting or running</div></div><div class="stat"><div class="stat-value">${o.failed||0}</div><div class="stat-label">Need attention</div></div></div><div class="activity-row"><span class="small-note">${o.human_corrected||0} ${o.human_corrected===1?'clip has':'clips have'} human corrections. Your labels and notes are preserved separately from generated context.</span><div style="display:flex;gap:6px"><button class="button secondary small" data-action="toggle-analysis">${state.paused?'Resume':'Pause'} queue</button><button class="button primary small" data-action="index-missing">${icon('spark')} Index missing</button>${o.failed?`<button class="button secondary small" data-action="retry-failed">Retry failed</button>`:''}</div></div><div class="modal-actions"><button class="button secondary" data-action="close-modal">Close</button></div>`);
}
function closeDrawer() {
  if (state.drawerTimer) clearTimeout(state.drawerTimer); state.drawerTimer=null; state.drawerAsset=null;
  const drawer=$('#assetDrawer'); const previous=drawer?.__opener; $('#drawerBackdrop')?.remove(); document.removeEventListener('keydown', escapeHandler); document.body.classList.toggle('modal-open',!!$('#modalBackdrop')); if(previous?.isConnected) previous.focus?.();
}
function escapeHandler(e) {
  if(e.key==='Escape'){ if($('#modalBackdrop'))closeModal(); else closeDrawer(); return; }
  if(e.key!=='Tab')return;
  const scope=$('#modalBackdrop [role=dialog]')||$('#assetDrawer'); if(!scope)return;
  const focusable=$$('button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',scope).filter(el=>el.getClientRects().length>0);
  if(!focusable.length)return;
  const first=focusable[0],last=focusable[focusable.length-1];
  if(e.shiftKey && document.activeElement===first){e.preventDefault();last.focus();}
  else if(!e.shiftKey && document.activeElement===last){e.preventDefault();first.focus();}
}
async function jumpToCue(assetId,start) {
  const openNow=state.drawerAsset?.id===assetId&&!!$('#assetDrawer');
  if(!openNow)await openAsset(assetId,{at:start}); else seekDrawerPlayer(start);
}
function seekDrawerPlayer(start, end=null) {
  const player=$('#drawerPlayer');const video=player?.querySelector('video');
  if(!video||!Number.isFinite(start)||start<0){if(video)toast('This browser cannot seek the source player',true);return;}
  const label=$('#playbackTarget');if(label)label.textContent=`Playback is paused at source ${fmtTime(start)}${end!=null?'–'+fmtTime(end):''}. Full source files stay intact.`;
  const ready=()=>{try{video.currentTime=start;}catch{toast('Seek is not available in this player',true);}};
  if(video.readyState>=1)ready();else video.addEventListener('loadedmetadata',ready,{once:true});
}
async function openAsset(assetId,{at=null,endAt=null}={}) {
  closeDrawer(); state.drawerAsset=null;
  const backdrop=document.createElement('div'); backdrop.className='drawer-backdrop'; backdrop.id='drawerBackdrop';
  const drawerOpener=document.activeElement instanceof HTMLElement ? document.activeElement : null;
  const drawer=document.createElement('aside'); drawer.className='drawer'; drawer.id='assetDrawer'; drawer.tabIndex=-1; drawer.__opener=drawerOpener; drawer.setAttribute('role','dialog'); drawer.setAttribute('aria-modal','true'); drawer.setAttribute('aria-label','Media details');
  const inner=document.createElement('div'); inner.className='drawer-inner'; drawer.append(inner); backdrop.append(drawer); document.body.append(backdrop); document.body.classList.add('modal-open');
  backdrop.addEventListener('click',e=>{if(e.target===backdrop)closeDrawer();}); document.addEventListener('keydown',escapeHandler);
  drawer.addEventListener('scroll',e=>{if(drawer.scrollTop+drawer.clientHeight>drawer.scrollHeight-270)loadMediaDetail(assetId);});
  const summary=state.items.find(a=>a.id===assetId)||state.searchItems?.find(a=>a.id===assetId)||state.activeProject?.assets.find(a=>a.id===assetId)||state.selectionAssets?.find(a=>a.id===assetId);
  state.drawerAsset=summary ? {...summary} : null;
  inner.innerHTML= summary ? drawerShell(summary,{}) : '<div class="loading">Opening media…</div>';
  if(summary) wireDrawer(summary);
  drawer.focus?.(); $('#drawerClose')?.focus();
  try { const detail=await api(`/api/assets/${encodeURIComponent(assetId)}/detail`); if(!drawer.isConnected)return; state.drawerAsset=detail; paintDrawer(detail,{videoReady:false}); if(at!==null){await loadMediaDetail(assetId);seekDrawerPlayer(Number(at),endAt);} } catch(e) { inner.innerHTML=`<div class="form-error">${esc(e.message)}</div>`; }
}
async function loadMediaDetail(assetId) {
  const drawer=$('#assetDrawer'); if(!drawer||state.loadingMedia===assetId)return; state.loadingMedia=assetId;
  try { const detail=await api(`/api/assets/${encodeURIComponent(assetId)}`); if(!drawer.isConnected || state.drawerAsset?.id!==assetId)return; const hadVideo=$('#drawerPlayer video, #drawerPlayer audio'); if(hadVideo)return; state.drawerAsset={...state.drawerAsset,...detail}; paintDrawer(state.drawerAsset,{mediaReady:state.drawerAsset.status==='available'}); }
  catch { /* Media load errors are shown by the player fallback. */ } finally { state.loadingMedia=null; }
}
function drawerShell(a, extras) {
  const label=a.ai_state==='analyzed'?'Facts indexed':aiLabel(a.ai_state);
  const online=a.status==='available';
  const player=a.status!=='available'?`<div class="player-unavailable">${icon('warn')}<strong>Media is offline</strong><br>${esc(a.relative_path||a.path)}<br>Reconnect the source drive, or register a replacement from the library.</div>`:a.kind==='image'?`<img src="/api/assets/${encodeURIComponent(a.id)}/media?ts=${Date.now()}" alt="${esc(a.title)}">`:a.kind==='audio'?`<audio controls preload="metadata" src="/api/assets/${encodeURIComponent(a.id)}/media"></audio>`:`<video controls preload="metadata" src="/api/assets/${encodeURIComponent(a.id)}/media" poster="/api/assets/${encodeURIComponent(a.id)}/thumbnail" title="${esc(a.title)}"></video>`;
  return `<div class="drawer-head"><span class="drawer-eyebrow">MEDIA DETAIL <span style="color:var(--quiet)">/ ${esc(badgeFor(a).toUpperCase())}</span></span><div class="drawer-head-right"><button class="button secondary small" data-action="analyze-single">${icon('spark')} ${a.ai_state==='analyzed'?'Reindex facts':'Index facts'}</button><a class="icon-button" href="/api/assets/${encodeURIComponent(a.id)}/media?download=1" title="Download original" aria-label="Download original">${icon('download')}</a><button class="icon-button" id="drawerClose" data-action="close-drawer" aria-label="Close details">${icon('close')}</button></div></div><h2 class="drawer-title" id="drawerTitle">${esc(a.title)}</h2><div class="drawer-sub">${esc(a.relative_path||a.path)}</div><div class="player-box" id="drawerPlayer">${player}</div>${a.kind==='video'&&online?`<p class="small-note player-hint" id="playbackTarget">The player shows the full source file. Pick a subtitle span in the transcript to jump there, then use the player's play button.</p>`:''}<div class="fact-row"><div class="fact"><div class="fact-label">${a.kind==='video'?'Resolution':a.kind==='audio'?'Channels':'Dimensions'}</div><div class="fact-value">${a.kind==='video'&&a.width?`${a.width} × ${a.height}`:a.kind==='audio'&&a.audio_channels?`${a.audio_channels} channel${a.audio_channels===1?'':'s'}`:a.width?`${a.width} × ${a.height}`:'—'}</div></div><div class="fact"><div class="fact-label">Duration</div><div class="fact-value">${fmtTime(a.duration_s)}</div></div><div class="fact"><div class="fact-label">Codec</div><div class="fact-value">${esc((a.codec||'—').toUpperCase())}</div></div><div class="fact"><div class="fact-label">Size</div><div class="fact-value">${fmtSize(a.size_bytes)}</div></div></div><div class="drawer-section"><div class="drawer-section-head"><h3>Media details</h3><span class="media-status ${statusClass(a.ai_state)}">${esc(label)}</span></div><label class="field-label" for="detailTitle">Display title</label><input class="input" id="detailTitle" maxlength="200" value="${esc(a.title)}"><div class="drawer-section-head" style="margin-top:17px;margin-bottom:7px"><h3>Tags</h3><small>Press Enter to add</small></div><div class="tag-editor" id="tagEditor"></div><label class="field-label" style="margin-top:15px" for="detailNotes">Editor notes</label><textarea class="textarea" id="detailNotes" maxlength="8000" placeholder="Add context that helps you find this clip later…">${esc((a.editable_notes ?? (a.notes||[]).filter(x=>!x.startsWith('Human observation:')&&!x.startsWith('Human scene:')&&!x.startsWith('Human label:'))).join('\n'))}</textarea><p id="editPreview" class="small-note edit-preview" hidden></p><div class="quick-actions"><button class="button primary small" data-action="save-details">${icon('check')} Save details</button>${online?`<button class="button secondary small" data-action="add-current-project">${icon('layers')} Add to project</button>`:''}<button class="button secondary small" type="button" id="previewDetails">Preview edits</button><button class="button secondary small" data-action="undo-observation">${icon('refresh')} Undo last observation removal</button><button class="button secondary small" data-action="select-drawer">${state.selected.has(a.id)?'Remove from selection':'Select clip'}</button></div></div><div class="drawer-section"><div class="drawer-section-head"><h3>Human observations</h3><small>${a.human_observations?.length||0} recorded</small></div><p class="section-hint">Correct what the camera or AI missed. These notes are kept separate from imported metadata and never overwritten by indexing.</p><div id="observationList">${(a.human_observations||[]).map(obsRow).join('')||'<div class="obs-empty">No corrections yet. Add a label, scene note or description below.</div>'}</div><form class="observ-input" id="observationForm"><select id="observationKind" aria-label="Type of observation"><option value="label">Label / tag</option><option value="scene">What happens</option><option value="description">Clip note</option></select><input class="input" id="observationValue" maxlength="2000" placeholder="e.g. Fire engine at the west pier — not an ambulance" required><button class="button secondary" type="submit">${icon('plus')} Add</button></form></div><div class="drawer-section"><div class="drawer-section-head"><h3>Indexed context</h3><small>${esc(a.ai_state==='analyzed'?'Local facts':'Not ready')}</small></div>${(a.ai_observations||[]).length?`<ul class="ai-summary">${a.ai_observations.slice(0,8).map(text=>`<li>${esc(text)}</li>`).join('')}</ul>`:`<div class="obs-empty">${a.ai_state==='queued'?'Waiting in the indexing queue. You can keep sorting and searching while it runs.':a.ai_state==='running'?'Reading media metadata, subtitles and context…':a.ai_state==='failed'?`Indexing needs attention: ${esc(a.ai_error||'check source availability')}`:'Index this clip to add local technical, subtitle and scene context to search.'}</div>`}</div>${(a.scenes||[]).length?`<div class="drawer-section"><div class="drawer-section-head"><h3>Scene references</h3><small>${a.scenes.length} recorded</small></div><ul class="ai-summary">${a.scenes.slice(0,10).map(s=>`<li>${esc(s.caption||s.label||s.description||s.scene_id||JSON.stringify(s).slice(0,100))}</li>`).join('')}</ul></div>`:''}${(a.cues?.length||a.transcript||a.transcript_terms?.length)?`<div class="drawer-section"><div class="drawer-section-head"><h3>Transcript context</h3>${a.cues?.length?`<small>${a.cues.length} timed cues</small>`:''}</div>${a.cues?.length?`<div class="subtitle-cues">${a.cues.slice(0,80).map(c=>`<button class="subtitle-cue${a.kind==='video'&&online?' cue-clickable':''}" ${a.kind==='video'&&online?`data-action="jump-cue" data-asset-id="${esc(a.id)}" data-start="${c.start_s}" data-open="current"`:''}><span class="cue-time">${fmtTime(c.start_s)}–${fmtTime(c.end_s)}</span><span>${esc(c.text)}</span></button>`).join('')}</div>${a.cues.length>80?'<p class="small-note">The first 80 timed cues are shown here; use Search to jump to a specific phrase.</p>':''}`:`<p class="section-hint">${esc(a.transcript||a.transcript_terms.slice(0,20).join(' · '))}</p>`}</div>`:''}${a.kind==='video'&&online?`<div class="drawer-section"><div class="drawer-section-head"><h3>Make a short clip</h3><small>${a.clip?'Seek in this clip':'Source stays unchanged'}</small></div><p class="section-hint">Extract an exact range as a separate searchable library clip. Times are relative to this ${a.clip?'clip':'source'}. Up to 300 seconds.</p><label class="field-label" for="clipStart">Start (seconds)</label><div style="display:flex;gap:8px"><input class="input" id="clipStart" type="number" min="0" step="0.1" value="0" aria-label="Clip start seconds"><input class="input" id="clipEnd" type="number" min="0.1" step="0.1" value="${a.clip?Math.max(.1,Number(a.clip.end_s-a.clip.start_s)).toFixed(1):Math.min(10,a.duration_s||10).toFixed(1)}" aria-label="Clip end seconds" placeholder="End"></div><label class="field-label" for="clipCaption" style="margin-top:10px">Clip caption (optional)</label><input class="input" id="clipCaption" maxlength="240" placeholder="Name the moment for search"><div class="quick-actions"><button class="button primary small" data-action="create-clip" data-asset-id="${esc(a.id)}">${icon('film')} Make clip</button></div></div>`:''}<div class="drawer-section"><div class="drawer-section-head"><h3>In your work</h3></div><div class="ai-context">${(a.collections||[]).map(c=>`<span class="context-pill">${icon('spark')} ${esc(c.title)}</span>`).join('')}${(a.projects||[]).map(p=>`<a class="side-link" href="#project/${encodeURIComponent(p.id)}" data-action="open-project" data-project-id="${esc(p.id)}">${esc(p.name)}</a>`).join('')}${!(a.collections||[]).length&&!(a.projects||[]).length?'<span class="obs-empty">Not added to a project or selection yet.</span>':''}</div></div>`;
}
function obsRow(obs){return `<div class="observation-row"><input type="checkbox" class="obs-check" value="${obs.id}" aria-label="Select observation for removal" style="margin-top:3px"><div class="obs-body"><span class="obs-kind">${esc(obs.kind==='description'?'clip note':obs.kind==='scene'?'what happens':'label')}</span><div class="obs-text">${esc(obs.value)}</div></div><button type="button" class="obs-remove" data-action="delete-observation" data-observation-id="${obs.id}" title="Remove ${esc(obs.kind)}" aria-label="Remove ${esc(obs.kind)}">${icon('close')}</button></div>`;}
function paintDrawer(a,{mediaReady=true}={}) {
  const drawer=$('#assetDrawer'); if(!drawer)return; const inner=drawer.firstElementChild; const previousScroll=drawer.scrollTop;
  inner.innerHTML=drawerShell(a,{}); wireDrawer(a); renderTagEditor(a.tags||[]); drawer.scrollTop=previousScroll;
  if(a.status==='available' && mediaReady){ const player=$('#drawerPlayer'); if(player){ const video=player.querySelector('video'); if(video){ const fallback=()=>{player.innerHTML=`<div class="player-unavailable">${icon('film')}Preview unavailable in this browser.<br><a class="side-link" href="/api/assets/${encodeURIComponent(a.id)}/media?download=1" download>Download original media</a></div>`;}; video.addEventListener('error',fallback,{once:true}); video.load(); } } }
}
function wireDrawer(a) {
  const form=$('#observationForm'); form?.addEventListener('submit',async e=>{e.preventDefault();const value=$('#observationValue').value.trim(),kind=$('#observationKind').value;if(!value)return;const button=form.querySelector('button[type=submit]');button.disabled=true;try{const data=await api(`/api/assets/${encodeURIComponent(a.id)}/observations`,{method:'POST',body:{kind,value}});state.drawerAsset=data.asset;syncEditedAsset(data.asset);paintDrawer(data.asset);toast('Observation saved and searchable');refreshCurrent();}catch(err){toast(err.message,true);button.disabled=false;}});
  $('#assetDrawer').querySelector('[data-action="create-clip"]')?.addEventListener('click',async e=>{const sourceId=e.currentTarget.dataset.assetId;const start=Number($('#clipStart').value),end=Number($('#clipEnd').value);if(!Number.isFinite(start)||!Number.isFinite(end)||end<=start){toast('Choose a valid start and end',true);return;}e.currentTarget.disabled=true;try{const clip=await api(`/api/assets/${encodeURIComponent(sourceId)}/clips`,{method:'POST',body:{start_s:start,end_s:end,caption:$('#clipCaption').value}});await openAsset(clip.id);toast('Short clip extracted and added to the library');refreshCurrent();}catch(err){toast(err.message,true);e.currentTarget.disabled=false;}});
  $('#previewDetails')?.addEventListener('click',async()=>{const a=state.drawerAsset;if(!a)return;const box=$('#editPreview');try{const data=await api(`/api/assets/${encodeURIComponent(a.id)}/edit-preview`,{method:'POST',body:{title:$('#detailTitle').value.trim(),tags:a.tags||[],notes:a.editable_notes ?? (a.notes||[]).filter(x=>typeof x==='string' && !x.startsWith('Human observation:') && !x.startsWith('Human scene:'))}});box.hidden=false;box.textContent=data.changed?`Preview — nothing saved. Tags +${data.tags_added.length} / −${data.tags_removed.length}; notes +${data.notes_added.length} / −${data.notes_removed.length}; derived search terms to remove: ${data.derived_terms_removed.join(', ')||'none'}. Protected observation notes kept: ${data.protected_observation_notes_kept}.`:'Preview — nothing would change.';}catch(e){box.hidden=false;box.textContent=e.message;}});
  $('#tagEditor')?.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===','){e.preventDefault();addTag(e.currentTarget.querySelector('input')?.value||'');}});
  $('#tagEditor input')?.addEventListener('change',e=>{if(e.currentTarget.value.trim())addTag(e.currentTarget.value);});
  $('#detailTitle')?.addEventListener('input',e=>{if(state.drawerAsset)state.drawerAsset.title=e.currentTarget.value;});
  $('#detailNotes')?.addEventListener('input',e=>{if(state.drawerAsset)state.drawerAsset.editable_notes=e.currentTarget.value.split('\n').map(x=>x.trim()).filter(Boolean);});
}
function renderTagEditor(tags) { const host=$('#tagEditor'); if(!host)return; host.querySelectorAll('.edit-tag').forEach(el=>el.remove()); host.querySelector('input')?.remove(); tags.forEach(tag=>{const b=document.createElement('span');b.className='edit-tag';b.append(document.createTextNode(tag));const btn=document.createElement('button');btn.type='button';btn.setAttribute('aria-label',`Remove tag ${tag}`);btn.textContent='×';btn.addEventListener('click',()=>{state.drawerAsset.tags=(state.drawerAsset.tags||[]).filter(t=>t!==tag);renderTagEditor(state.drawerAsset.tags);});b.append(btn);host.append(b);});const input=document.createElement('input');input.type='text';input.placeholder='Add a tag…';input.setAttribute('aria-label','Add tag');input.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===','){e.preventDefault();addTag(input.value);}});input.addEventListener('blur',()=>{if(input.value.trim())addTag(input.value);});host.append(input); }
function addTag(value) { const tag=value.trim().replace(/^#+/,'');if(!tag||!state.drawerAsset)return;state.drawerAsset.tags=[...new Set([...(state.drawerAsset.tags||[]),tag])];renderTagEditor(state.drawerAsset.tags); }
function syncEditedAsset(asset){ for(const list of [state.items,state.searchItems,state.activeProject?.assets,state.selectionAssets]) { const item=list?.find(x=>x.id===asset.id); if(item)Object.assign(item,asset); } }
async function saveDetails() { const a=state.drawerAsset; if(!a)return; const button=$('[data-action="save-details"]');if(button)button.disabled=true; try {const data=await api(`/api/assets/${encodeURIComponent(a.id)}/patch`,{method:'POST',body:{title:$('#detailTitle').value.trim(),tags:a.tags||[],notes:a.editable_notes ?? (a.notes||[]).filter(x=>typeof x==='string' && !x.startsWith('Human observation:') && !x.startsWith('Human scene:') && !x.startsWith('Human label:'))}});state.drawerAsset=data.asset;syncEditedAsset(data.asset);paintDrawer(data.asset);toast('Details saved to the catalog');refreshCurrent();}catch(err){toast(err.message,true);if(button)button.disabled=false;} }
async function removeObservation(assetId,observationId){try{const data=await api(`/api/assets/${encodeURIComponent(assetId)}/observations/${observationId}`,{method:'DELETE'});state.drawerAsset=data;syncEditedAsset(data);paintDrawer(data);toast('Observation removed');refreshCurrent();}catch(err){toast(err.message,true);}}
function openProjectPicker(mode='selection') {
  if(mode==='selection'&&!state.selected.size){toast('Select at least one clip first');return;}
  const project=state.activeProject;
  api('/api/projects').then(data=>{state.projects=data.projects;if(!data.projects.length){if(mode==='selection'){showModal(`<div class="modal-head"><div><h2 id="modalTitle">Add to a new project</h2><p class="modal-sub">Create a project for these ${state.selected.size} selected clips.</p></div><button class="icon-button" data-action="close-modal" aria-label="Close dialog">${icon('close')}</button></div><form id="selectionProjectForm"><label class="field-label">Project name</label><input class="input" id="selectionProjectName" maxlength="100" required placeholder="Harbor after the storm"></form><div class="modal-actions"><button class="button secondary" data-action="close-modal">Cancel</button><button class="button primary" data-action="create-project-with-selection">Create ${icon('arrow')}</button></div>`);$('[data-action="create-project-with-selection"]').addEventListener('click',async()=>{const name=$('#selectionProjectName').value.trim();if(!name)return;$('[data-action="create-project-with-selection"]').disabled=true;try{const p=await api('/api/projects',{method:'POST',body:{name}});await api(`/api/projects/${encodeURIComponent(p.id)}/assets`,{method:'POST',body:{asset_ids:[...state.selected]}});closeModal();state.selected.clear();toast(`Added to “${p.name}”`);await openProject(p.id);renderSidebar();}catch(e){toast(e.message,true);}});}else{toast('Create a project first to add clips',true);}return;} if(mode==='single'){const asset=state.drawerAsset;if(!asset)return;showModal(`<div class="modal-head"><div><h2 id="modalTitle">Add “${esc(asset.title)}” to a project</h2><p class="modal-sub">Choose where this clip should live.</p></div><button class="icon-button" data-action="close-modal" aria-label="Close dialog">${icon('close')}</button></div><div class="project-grid">${data.projects.map(p=>`<button class="project-card" data-action="assign-to-project" data-project-id="${esc(p.id)}"><h3>${esc(p.name)}</h3><div class="project-card-footer"><span>${p.count} clips</span></div></button>`).join('')}</div><div class="modal-actions"><button class="button secondary" data-action="close-modal">Cancel</button></div>`);return;}
  const selected=[...state.selected];
  showModal(`<div class="modal-head"><div><h2 id="modalTitle">Add ${selected.length} ${selected.length===1?'clip':'clips'} to a project</h2><p class="modal-sub">Choose a project. The clips stay in the library and are also available there.</p></div><button class="icon-button" data-action="close-modal" aria-label="Close dialog">${icon('close')}</button></div><div class="project-grid">${data.projects.map(p=>`<button class="project-card" data-action="assign-to-project" data-project-id="${esc(p.id)}"><h3>${esc(p.name)}</h3><div class="project-card-footer"><span>${p.count} clips</span><span>Add →</span></div></button>`).join('')}</div><div class="modal-actions"><button class="button secondary" data-action="close-modal">Cancel</button></div>`); });
}
async function assignSelection(projectId) {try{const project=await api(`/api/projects/${encodeURIComponent(projectId)}/assets`,{method:'POST',body:{asset_ids:[...state.selected]}});closeModal();state.selected.clear();rememberReview();toast(`Added to “${project.name}”`);await openProject(projectId);renderSidebar();}catch(e){toast(e.message,true);}}
async function actionRequest(target) {
  const action=target.dataset.action;
  try {
    if(action==='set-kind'){state.kind=state.kind===target.dataset.kind?undefined:target.dataset.kind;state.page=1;await loadLibrary();}
    else if(action==='set-tag'){state.tag=state.tag===target.dataset.tag?undefined:target.dataset.tag;state.page=1;if(state.view!=='library'){state.view='library';syncQueryString();}await loadLibrary();}
    else if(action==='set-folder'){state.folder=state.folder===target.dataset.folder?undefined:target.dataset.folder;state.page=1;await loadLibrary();}
    else if(action==='clear-filter'){delete state[target.dataset.filterKey];state.page=1;if(state.view==='library')await loadLibrary();else {state.kind=undefined;state.tag=undefined;state.folder=undefined;state.status=undefined;state.aiState=undefined;await loadLibrary();}}
    else if(action==='clear-filters'){state.kind=undefined;state.tag=undefined;state.folder=undefined;state.status=undefined;state.aiState=undefined;state.query='';state.page=1;if(state.view==='library')await loadLibrary();else {state.view='library';setView('library');}}
    else if(action==='page'){state.page=Math.max(1,Math.min(state.pages,Number(target.dataset.page)));await loadLibrary();window.scrollTo({top:0,behavior:'smooth'});}
    else if(action==='refresh'){const data=await api('/api/refresh',{method:'POST',body:{}});state.overview=data;toast(`Library refreshed · ${data.offline} offline`);refreshCurrent();renderActivity();}
    else if(action==='open'){const card=target.closest('.media-card');if(card)await openAsset(card.dataset.assetId);}
    else if(action==='jump-cue'){await jumpToCue(target.dataset.assetId,Number(target.dataset.start));}
    else if(action==='select'){const card=target.closest('.media-card');if(!card)return;const id=card.dataset.assetId;if(state.selected.has(id))state.selected.delete(id);else state.selected.add(id);if(state.view==='search'){const data=state.searchResults;if(data)renderSearchResults(data);}else refreshCurrent(true);rememberReview();}
    else if(action==='toggle-select-all'){if(state.selected.size){state.selected.clear();}else{state.items.forEach(a=>state.selected.add(a.id));}rememberReview();refreshCurrent(true);}
    else if(action==='clear-selection'){state.selected.clear();rememberReview();refreshCurrent(true);}
    else if(action==='save-selection')await saveSelection();
    else if(action==='selection-to-project')openProjectPicker('selection');
    else if(action==='project-prompt')openProjectPrompt(); else if(action==='run-preflight')runPreflight(); else if(action==='test-models')await testModelConnections(); else if(action==='edit-project')openEditProject();
    else if(action==='open-archive')openArchive(); else if(action==='choose-archive')$('#archiveFile')?.click();
    else if(action==='apply-archive'){await window.__applyArchive?.();}
    else if(action==='preview-archive-again')await previewArchiveAgain();
    else if(action==='prepare-run'){const p=state.activeProject;if(!p)return;const plan=await api(`/api/projects/${encodeURIComponent(p.id)}/plan`,{method:'POST',body:{}});openPreparePlan(plan);}
    else if(action==='launch-project-start')await launchProject(state.projectConfigPath||'');
    else if(action==='stop-run'){if(!state.activeRun)return;const run=await api(`/api/runs/${encodeURIComponent(state.activeRun.id)}`,{method:'DELETE'});state.activeRun=run;renderRunPanel();if(state.activeRun.status==='cancelled')toast('Stopping the director task…');}
    else if(action==='open-run-log')openRunLog(); else if(action==='open-run-results')await openRunResults(target.dataset.runId); else if(action==='create-export'){target.disabled=true;try{const status=await api(`/api/runs/${encodeURIComponent(target.dataset.runId)}/export`,{method:'POST',body:{}});if($('#exportPanel')){await refreshExport(target.dataset.runId)}toast('720p export '+status.status);}catch(err){toast(err.message,true);target.disabled=false;}} else if(action==='seek-source'){await previewSourceRange(target.dataset.path,Number(target.dataset.start),Number(target.dataset.end));}
    else if(action==='search-page'){state.searchPage=Math.max(1,Number(target.dataset.page));await runSearch(state.searchQuery,{page:state.searchPage});window.scrollTo({top:0,behavior:'smooth'});}
    else if(action==='clear-search-filters'){state.kind=undefined;state.tag=undefined;state.status=undefined;await runSearch(state.searchQuery,{page:1});}
    else if(action==='selection-new-project'){state.selected=new Set((state.selectionAssets||[]).map(a=>a.id));openProjectPicker('selection');}
    else if(action==='assign-to-project')await assignSelection(target.dataset.projectId); else if(action==='add-current-project')openProjectPicker('single');
    else if(action==='unassign'){const card=target.closest('.media-card');const p=state.activeProject;if(card&&p){const data=await api(`/api/projects/${encodeURIComponent(p.id)}/assets`,{method:'DELETE',body:{asset_ids:[card.dataset.assetId]}});state.activeProject=data;toast('Clip removed from project');renderProject();}}
    else if(action==='new-project')openNewProject(); else if(action==='go-library'){state.view='library';state.kind=undefined;state.tag=undefined;state.folder=undefined;state.status=undefined;state.aiState=undefined;state.query='';state.page=1;syncQueryString();$$('#mainNav .nav-item').forEach(b=>b.classList.toggle('active',b.dataset.view==='library'));await loadLibrary();} else if(action==='go-projects'){setView('projects');} else if(action==='go-selections'){setView('selections');}
    else if(action==='open-project'){closeDrawer();await openProject(target.dataset.projectId);}
    else if(action==='open-selection')openSelection(target.dataset.selectionId);
    else if(action==='import-path')openImport(); else if(action==='close-modal')closeModal(); else if(action==='close-drawer')closeDrawer(); else if(action==='toggle-mobile-nav'){const open=$('.sidebar').classList.toggle('mobile-open');$('#mobileMenuButton').setAttribute('aria-expanded',String(open));$('#mobileMenuButton').setAttribute('aria-label',open?'Close workspace navigation':'Open workspace navigation');}
    else if(action==='smart'){setView('search');$('#smartQuery')?.focus();} else if(action==='smart-search'){await runSearch($('#smartQuery')?.value||'');} else if(action==='suggest'){const q=target.dataset.query;$('#smartQuery').value=q;await runSearch(q);}
    else if(action==='clear-project-filter'){state.projectQuery='';renderProject();} else if(action==='select-drawer'){const a=state.drawerAsset;if(state.selected.has(a.id))state.selected.delete(a.id);else state.selected.add(a.id);await openAsset(a.id);refreshCurrent(true);}
    else if(action==='save-details')await saveDetails(); else if(action==='delete-observation')await removeObservation(state.drawerAsset.id,Number(target.dataset.observationId)); else if(action==='undo-observation'){try{const data=await api(`/api/assets/${encodeURIComponent(state.drawerAsset.id)}/undo/observation`,{method:'POST',body:{}});state.drawerAsset=data;syncEditedAsset(data);paintDrawer(data);refreshCurrent();toast('Observation restored; later edits are never overwritten');}catch(err){toast(err.message,true);}}
    else if(action==='analyze-single'){await api('/api/analyze',{method:'POST',body:{asset_ids:[state.drawerAsset.id]}});toast('Indexing queued');poll(true);const detail=await api(`/api/assets/${encodeURIComponent(state.drawerAsset.id)}/detail`);if(state.drawerAsset?.id===detail.id){state.drawerAsset=detail;paintDrawer(detail,{mediaReady:false});}}
    else if(action==='analyze-selected'||action==='analyze-visible'){const ids=action==='analyze-selected'?[...state.selected]:state.view==='search'?(state.searchItems||[]).map(a=>a.id):state.items.map(a=>a.id);const data=await api('/api/analyze',{method:'POST',body:{asset_ids:ids}});state.overview=data.overview||data;toast(`${data.queued} local metadata jobs queued`);refreshCurrent(true);renderActivity();}
    else if(action==='index-missing'){const data=await api('/api/analyze',{method:'POST',body:{}});state.overview=data.overview||data;toast(`${data.queued} local metadata jobs queued`);refreshCurrent(true);renderActivity();closeModal();}
    else if(action==='retry-failed'){const data=await api('/api/analyze',{method:'POST',body:{retry_failed:true}});state.overview=data.overview||data;toast(`${data.queued} failed jobs re-queued`);refreshCurrent(true);renderActivity();closeModal();}
    else if(action==='toggle-analysis'){const data=await api('/api/analysis/pause',{method:'POST',body:{paused:!state.paused}});state.paused=data.paused;state.overview=data;renderActivity();closeModal();}
    else if(action==='copy-command')await copyCommand();
  } catch(err){toast(err.message,true);}
}
document.addEventListener('click',async e=>{
  const target=e.target.closest('[data-action]'); if(target&&!target.dataset.direct){e.preventDefault(); if(target.disabled)return; await actionRequest(target);}
});
document.addEventListener('change',async e=>{
  if(e.target.id==='sortSelect'){state.sort=e.target.value;state.page=1;await loadLibrary();}
  if(e.target.id==='searchKind'){state.kind=e.target.value||undefined;await runSearch(state.searchQuery,{page:1});}
});
document.addEventListener('input',e=>{
  if(e.target.id==='libraryFilter'){
    state.query=e.target.value;state.page=1;clearTimeout(window.__filterTimer);window.__filterTimer=setTimeout(async()=>{const position=e.target.selectionStart;await loadLibrary({background:true});const input=$('#libraryFilter');if(input){input.focus();input.setSelectionRange(position,position);}},230);
  }else if(e.target.id==='projectFilter'){state.projectQuery=e.target.value;renderProject();const input=$('#projectFilter');if(input){input.focus();input.setSelectionRange(input.value.length,input.value.length);}}
});
$('#mainNav').addEventListener('click', e=>{const b=e.target.closest('[data-view]');if(b){e.preventDefault();$('.sidebar')?.classList.remove('mobile-open');$('#mobileMenuButton')?.setAttribute('aria-expanded','false');setView(b.dataset.view);}});
$('#aiCard').addEventListener('click',openActivity);
window.addEventListener('hashchange',async()=>{await routeFromHash();});
const reviewMemory = {
  key: '', canPersist: true,
  snapshot() {
    return { version:1, view:state.view, kind:state.kind||'', tag:state.tag||'', folder:state.folder||'',
      aiState:state.aiState||'', status:state.status||'', query:state.query||'', sort:state.sort||'recent', page:state.page||1,
      searchQuery:state.searchQuery||'', searchPage:state.searchPage||1, projectQuery:state.projectQuery||'',
      projectId:state.activeProject?.id||state.activeProjectId||'', selected:[...state.selected].slice(0,5000) };
  },
  load() {
    if (this.key) return;
    this.key='directorx:workspace:v1:'+encodeURIComponent(state.health.library||'');
    try {
      const saved=JSON.parse(sessionStorage.getItem(this.key)||'null');
      if(!saved||saved.version!==1)return;
      const stayInLibrary=['library','search'].includes(saved.view);
      state.kind=stayInLibrary&&['video','audio','image'].includes(saved.kind)?saved.kind:undefined;
      state.aiState=stayInLibrary&&typeof saved.aiState==='string'&&saved.aiState?saved.aiState:undefined;
      state.status=stayInLibrary&&['available','offline'].includes(saved.status)?saved.status:undefined;
      state.tag=stayInLibrary&&typeof saved.tag==='string'&&saved.tag?saved.tag:undefined;
      state.folder=stayInLibrary&&typeof saved.folder==='string'&&saved.folder?saved.folder:undefined;
      state.query=stayInLibrary&&typeof saved.query==='string'?saved.query:'';
      state.sort=['recent','oldest','title','duration','size'].includes(saved.sort)?saved.sort:'recent';
      state.page=Math.max(1,Number(saved.page)||1); state.searchQuery=typeof saved.searchQuery==='string'?saved.searchQuery:'';
      state.searchPage=Math.max(1,Number(saved.searchPage)||1); state.projectQuery=stayInLibrary?'':typeof saved.projectQuery==='string'?saved.projectQuery:'';
      state.projectId=typeof saved.projectId==='string'?saved.projectId:'';
      state.selected=new Set(Array.isArray(saved.selected)?saved.selected.filter(x=>typeof x==='string'):[]);
      state.restoredView=stayInLibrary?saved.view:(saved.view==='project'&&state.projectId?'project':null);
    }catch{this.canPersist=false;}
  },
  save() {
    if(!this.key||!this.canPersist)return;
    try{sessionStorage.setItem(this.key,JSON.stringify(this.snapshot()));}catch{this.canPersist=false;}
  },
};
function rememberReview(){reviewMemory.save();}
function restoreLibraryPage(){
  state.view='library';
  $$('#mainNav .nav-item').forEach(b=>{const active=b.dataset.view==='library';b.classList.toggle('active',active);b.setAttribute('aria-current',active?'page':'false');});
  const hash=new URLSearchParams(); for(const key of ['kind','tag','folder','status','aiState','query','sort','page'])if(state[key])hash.set(key,state[key]); if(state.projectQuery)hash.set('project',state.projectQuery);
  history.replaceState(null,'','#'+(hash.size?'library?'+hash:'library')); return loadLibrary();
}
async function validateRestoredSelection(){
  if(!state.selected.size)return false;let changed=false;
  for(const id of [...state.selected]){try{await api(`/api/assets/${encodeURIComponent(id)}`);}catch{state.selected.delete(id);changed=true;}}
  return changed;
}
async function routeFromHash({startup=false}={}){
  const hash=decodeURIComponent(location.hash.slice(1));
  if(startup && !hash && state.restoredView){
    if(state.restoredView==='library'){await restoreLibraryPage();return;}
    if(state.restoredView==='search'&&state.searchQuery){state.view='search';renderSearchShell();await runSearch(state.searchQuery,{page:state.searchPage});return;}
    if(state.restoredView==='project'&&state.projectId){await openProject(state.projectId);return;}
  }
  if(hash==='search'){await setView('search');return;} if(hash==='projects'){await setView('projects');return;} if(hash==='selections'){await setView('selections');return;}
  if(hash.startsWith('project/')){await openProject(hash.slice('project/'.length));return;}
  if(hash.startsWith('search/')){const [q, marker, pageText]=hash.slice('search/'.length).split('/'); const page=marker==='page'?Math.max(1,Number(pageText)||1):1; state.view='search'; state.searchQuery=decodeURIComponent(q); renderSearchShell(); await runSearch(state.searchQuery,{page}); return;}
  if(startup && state.restoredView==='library'){await restoreLibraryPage();return;}
  setView('library');
}
let polling=false;
let intervalRunPolling;
async function poll(force=false){
  if(polling)return; if(!force && Date.now()-state.lastSync<1000)return; polling=true;
  try {
    const data=await api('/api/overview');
    const changed=JSON.stringify(data.overview)!==JSON.stringify(state.overview);
    state.overview=data.overview; state.paused=data.paused; renderActivity();
    if(changed&&!state.loading&&!$('#modalBackdrop')){
      if(state.view==='library'&&Date.now()-(state.lastInput||0)>1500)refreshCurrent(true);
      if(state.drawerAsset&&!$('#detailTitle')?.matches(':focus')){
        api(`/api/assets/${encodeURIComponent(state.drawerAsset.id)}/detail`).then(a=>{
          if($('#assetDrawer')&&state.drawerAsset?.id===a.id&&!$('#observationValue')?.matches(':focus')&&!$('#detailNotes')?.matches(':focus')){state.drawerAsset=a;paintDrawer(a,{mediaReady:false});}
        }).catch(()=>{});
      }
    }
    if(state.activeRun&&['starting','running'].includes(state.activeRun.status)){
      try {
        const updated=await api(`/api/runs/${encodeURIComponent(state.activeRun.id)}`);
        state.activeRun=updated; renderRunPanel();
        if(['completed','failed','cancelled'].includes(updated.status))toast(updated.message,updated.status==='failed');
      } catch { /* keep last known status and try again */ }
    }
  } catch { /* The next poll will report recovery. */ } finally { polling=false; }
}
window.addEventListener('online',()=>{toast('Connection to the workbench restored');rememberReview();});
window.addEventListener('beforeunload',()=>rememberReview());
document.addEventListener('input',()=>{state.lastInput=Date.now();});
document.addEventListener('error',()=>{},true);
async function init(){
  try{const health=await api('/api/health');state.health=health;$('#libraryPill').title=`Library: ${health.library}`;$('#libraryName').textContent=health.library.split('/').filter(Boolean).pop()||'Local library';}
  catch(e){content.innerHTML='';content.append(empty('Workbench server unavailable',e.message,'<button class="button primary" onclick="location.reload()">Try again</button>','warn'));return;}
  reviewMemory.load();
  const startupRoute=decodeURIComponent(location.hash.slice(1));
  if(state.restoredView&&(!startupRoute||startupRoute==='library'||startupRoute.startsWith('search/')||startupRoute==='search'||startupRoute.startsWith('project/'))){const removed=await validateRestoredSelection();if(removed)toast('Some saved selections are no longer in this media library');}
  await routeFromHash({startup:true}); intervalRunPolling=setInterval(poll,2200);
  window.addEventListener('keydown',e=>{if((e.metaKey||e.ctrlKey)&&e.key==='k'){e.preventDefault();setView('search');$('#smartQuery')?.focus();} });
}
init();
