import { createGraphController } from "/static/graph.js";

const TEXT_PREVIEW_LIMIT = 180;
const LIST_PREVIEW_ITEMS = 5;
const SEARCH_DEBOUNCE_MS = 220;

const KIND_COLORS = {
  Organization: "#2563EB",
  Person: "#16A34A",
  Product: "#9333EA",
  Event: "#0891B2",
  Location: "#0D9488",
  LegalIssue: "#DC2626",
  Document: "#334155",
  Chunk: "#D97706",
  Entity: "#475569",
  Relation: "#1D4ED8",
};

const dom = {
  cy: document.getElementById("cy"),
  badgeLayer: document.getElementById("badge-layer"),
  emptyHint: document.getElementById("empty-hint"),
  statusCounts: document.getElementById("status-counts"),
  toast: document.getElementById("toast"),

  searchBox: document.getElementById("search-box"),
  searchInput: document.getElementById("entity-search"),
  searchDropdown: document.getElementById("search-dropdown"),

  presetSelect: document.getElementById("preset-select"),
  btnSchema: document.getElementById("btn-schema"),
  btnCypher: document.getElementById("btn-cypher"),
  btnRelayout: document.getElementById("btn-relayout"),
  btnLock: document.getElementById("btn-lock"),
  btnDeleteSelected: document.getElementById("btn-delete-selected"),
  deleteSelectedCount: document.getElementById("delete-selected-count"),
  btnReset: document.getElementById("btn-reset"),

  cypherPopover: document.getElementById("cypher-popover"),
  cypherClose: document.getElementById("cypher-close"),
  cypherInput: document.getElementById("cypher-input"),
  cypherError: document.getElementById("cypher-error"),
  cypherRun: document.getElementById("cypher-run"),

  relPopover: document.getElementById("relations-popover"),
  relPopDot: document.getElementById("rel-pop-dot"),
  relPopTitle: document.getElementById("rel-pop-title"),
  relPopClose: document.getElementById("rel-pop-close"),
  relPopBody: document.getElementById("rel-pop-body"),

  inspector: document.getElementById("inspector-panel"),
  inspKindDot: document.getElementById("insp-kind-dot"),
  inspLabels: document.getElementById("insp-labels"),
  inspTitle: document.getElementById("insp-title"),
  inspPager: document.getElementById("insp-pager"),
  inspPrev: document.getElementById("insp-prev"),
  inspPageLabel: document.getElementById("insp-page-label"),
  inspNext: document.getElementById("insp-next"),
  inspRemove: document.getElementById("insp-remove"),
  inspMinimize: document.getElementById("insp-minimize"),
  inspRelCount: document.getElementById("insp-rel-count"),
  inspExpandBtn: document.getElementById("insp-expand-btn"),
  inspProps: document.getElementById("insp-props"),

  inspectorTab: document.getElementById("inspector-tab"),
  inspTabDot: document.getElementById("insp-tab-dot"),
  inspTabName: document.getElementById("insp-tab-name"),

  modal: document.getElementById("prop-modal"),
  modalSubtitle: document.getElementById("modal-subtitle"),
  modalTitle: document.getElementById("modal-title"),
  modalMeta: document.getElementById("modal-meta"),
  modalBody: document.getElementById("modal-body"),
  modalCloseX: document.getElementById("modal-close-x"),
  modalCloseBtn: document.getElementById("modal-close-btn"),
  modalCopy: document.getElementById("modal-copy"),
};

const state = {
  defaultExpandLimit: 15,
  physicsLocked: false,
  selectedNode: null,
  selectedNodesList: [],
  inspectedIndex: 0,
  inspectorMinimized: false,
  relPopoverNode: null,
  relPopoverCoords: { x: 0, y: 0 },
  relPopoverAbort: null,
  searchAbort: null,
  searchTimer: null,
  searchResults: [],
  searchActiveIndex: -1,
  toastTimer: null,
  modalFullText: "",
};

/* ==========================================================================
   Helpers & API Client
   ========================================================================== */

function kindColor(kind) {
  return KIND_COLORS[kind] || KIND_COLORS.Entity;
}

function showToast(message, { isError = false, duration = 3200 } = {}) {
  if (state.toastTimer) {
    clearTimeout(state.toastTimer);
  }
  dom.toast.textContent = message;
  dom.toast.classList.toggle("toast--error", isError);
  dom.toast.hidden = false;
  state.toastTimer = setTimeout(() => {
    dom.toast.hidden = true;
  }, duration);
}

async function apiRequest(url, { method = "GET", body, signal } = {}) {
  const opts = {
    method,
    headers: { Accept: "application/json" },
    signal,
  };
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const resp = await fetch(url, opts);
  let data = null;
  try {
    data = await resp.json();
  } catch {
    data = null;
  }
  if (!resp.ok) {
    const msg =
      (data && (data.detail || data.error)) ||
      `Errore HTTP ${resp.status}`;
    throw new Error(msg);
  }
  return data;
}

function isSafeHttpUrl(val) {
  if (typeof val !== "string") return false;
  try {
    const parsed = new URL(val);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

/* ==========================================================================
   Graph Controller Initialization
   ========================================================================== */

const graph = createGraphController({
  cyEl: dom.cy,
  badgeLayerEl: dom.badgeLayer,
  onNodeSelect: handleNodeSelect,
  onNodeExpandTrigger: handleNodeExpandTrigger,
  onCanvasChange: handleCanvasChange,
  onSelectionChange: handleSelectionChange,
});

function updateInspectorPager() {
  const total = state.selectedNodesList.length;
  if (total > 1) {
    dom.inspPager.hidden = false;
    dom.inspPageLabel.textContent = `${state.inspectedIndex + 1}/${total}`;
  } else {
    dom.inspPager.hidden = true;
  }
}

function handleSelectionChange(counts) {
  const total = counts?.total ?? 0;
  dom.btnDeleteSelected.hidden = total === 0;
  dom.deleteSelectedCount.textContent = String(total);

  const selectedItems = graph.getSelectedItems();
  state.selectedNodesList = selectedItems;

  if (selectedItems.length === 0) {
    state.inspectedIndex = 0;
    updateInspectorPager();
    handleNodeSelect(null);
    return;
  }

  let idx = 0;
  if (state.selectedNode) {
    const existingIdx = selectedItems.findIndex((n) => n.id === state.selectedNode.id);
    if (existingIdx !== -1) idx = existingIdx;
  }
  state.inspectedIndex = idx;
  updateInspectorPager();
  handleNodeSelect(selectedItems[idx]);
}

function cycleInspectedNode(delta) {
  const total = state.selectedNodesList.length;
  if (total <= 1) return;
  state.inspectedIndex = (state.inspectedIndex + delta + total) % total;
  updateInspectorPager();
  handleNodeSelect(state.selectedNodesList[state.inspectedIndex]);
}

dom.inspPrev.addEventListener("click", () => cycleInspectedNode(-1));
dom.inspNext.addEventListener("click", () => cycleInspectedNode(1));

function handleCanvasChange() {
  const nodes = graph.getNodeCount();
  const edges = graph.getEdgeCount();
  dom.statusCounts.textContent = `${nodes} ${nodes === 1 ? "nodo" : "nodi"} · ${edges} ${edges === 1 ? "arco" : "archi"}`;
  dom.emptyHint.hidden = nodes > 0;
}

/* ==========================================================================
   Presets
   ========================================================================== */

async function loadPresets() {
  try {
    const data = await apiRequest("/api/presets");
    if (typeof data.default_expand_limit === "number" && data.default_expand_limit > 0) {
      state.defaultExpandLimit = data.default_expand_limit;
    }
    const presets = Array.isArray(data.presets) ? data.presets : [];
    const frag = document.createDocumentFragment();
    for (const item of presets) {
      const opt = document.createElement("option");
      if (typeof item === "string") {
        opt.value = item;
        opt.textContent = item;
      } else if (item && typeof item === "object") {
        const name = item.entity_name || item.name || item.label || "";
        opt.value = name;
        opt.textContent = item.label || name;
      }
      if (opt.value) {
        frag.appendChild(opt);
      }
    }
    dom.presetSelect.appendChild(frag);
  } catch (err) {
    showToast(`Impossibile caricare i preset: ${err.message}`, { isError: true });
  }
}

async function seedEntity({ nodeId = null, entityName = null, withRelations = true }) {
  try {
    const payload = { with_relations: withRelations };
    if (nodeId) payload.node_id = nodeId;
    if (entityName) payload.entity_name = entityName;

    const res = await apiRequest("/api/graph/seed", {
      method: "POST",
      body: payload,
    });
    graph.mergeGraph(res);
    if (res.focus_node_id && typeof graph.focusNode === "function") {
      graph.focusNode(res.focus_node_id);
    }
    const focusNode = Array.isArray(res.nodes)
      ? res.nodes.find((n) => n.id === res.focus_node_id) || res.nodes[0]
      : null;
    if (focusNode) {
      handleNodeSelect(focusNode);
    }
  } catch (err) {
    showToast(err.message, { isError: true });
  }
}

dom.presetSelect.addEventListener("change", async () => {
  const selected = dom.presetSelect.value;
  if (!selected) return;
  dom.presetSelect.disabled = true;
  try {
    await seedEntity({ entityName: selected });
  } finally {
    dom.presetSelect.value = "";
    dom.presetSelect.disabled = false;
  }
});

/* ==========================================================================
   Debounced Entity Search
   ========================================================================== */

function closeSearchDropdown() {
  dom.searchDropdown.hidden = true;
  dom.searchInput.setAttribute("aria-expanded", "false");
  state.searchActiveIndex = -1;
}

function renderSearchResults(results, query) {
  state.searchResults = results;
  state.searchActiveIndex = -1;
  dom.searchDropdown.replaceChildren();

  if (!results.length) {
    const empty = document.createElement("div");
    empty.className = "search-empty";
    empty.textContent = query ? `Nessuna entità per "${query}"` : "Nessun risultato";
    dom.searchDropdown.appendChild(empty);
  } else {
    const frag = document.createDocumentFragment();
    results.forEach((item, idx) => {
      const rowWrap = document.createElement("div");
      rowWrap.className = "search-item-row";

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "search-item";
      btn.setAttribute("role", "option");
      btn.setAttribute("aria-selected", "false");
      btn.dataset.index = String(idx);
      btn.title = "Carica solo il nodo";

      const main = document.createElement("span");
      main.className = "search-item__main";

      const dot = document.createElement("span");
      dot.className = "kind-dot";
      dot.style.backgroundColor = kindColor(item.kind);

      const name = document.createElement("span");
      name.className = "search-item__name";
      name.textContent = item.name;

      main.append(dot, name);

      const meta = document.createElement("span");
      meta.className = "search-item__meta";

      const kindPill = document.createElement("span");
      kindPill.className = "kind-pill";
      kindPill.textContent = item.kind || "Entity";
      meta.appendChild(kindPill);

      if (typeof item.rel_count === "number") {
        const count = document.createElement("span");
        count.textContent = `${item.rel_count} rel`;
        meta.appendChild(count);
      }

      btn.append(main, meta);
      btn.addEventListener("click", () => selectSearchResult(item, false));

      const relBtn = document.createElement("button");
      relBtn.type = "button";
      relBtn.className = "search-item__rel-btn";
      relBtn.title = "Carica nodo + relazioni";
      relBtn.setAttribute("aria-label", `Carica ${item.name} con relazioni`);
      relBtn.innerHTML =
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">' +
        '<circle cx="6" cy="12" r="2.5"/><circle cx="18" cy="6" r="2.5"/><circle cx="18" cy="18" r="2.5"/>' +
        '<path d="M8.3 10.9 15.7 7.1"/><path d="M8.3 13.1 15.7 16.9"/></svg>';
      relBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        selectSearchResult(item, true);
      });

      rowWrap.append(btn, relBtn);
      frag.appendChild(rowWrap);
    });
    dom.searchDropdown.appendChild(frag);
  }

  dom.searchDropdown.hidden = false;
  dom.searchInput.setAttribute("aria-expanded", "true");
}

function updateSearchHighlight() {
  const items = dom.searchDropdown.querySelectorAll(".search-item");
  items.forEach((el, idx) => {
    const active = idx === state.searchActiveIndex;
    el.setAttribute("aria-selected", active ? "true" : "false");
    if (active) {
      el.scrollIntoView({ block: "nearest" });
    }
  });
}

async function selectSearchResult(item, withRelations = false) {
  closeSearchDropdown();
  dom.searchInput.value = item.name || "";
  await seedEntity({ nodeId: item.id, entityName: item.name, withRelations });
}

async function performSearch(query) {
  const trimmed = query.trim();
  if (!trimmed) {
    closeSearchDropdown();
    return;
  }

  if (state.searchAbort) {
    state.searchAbort.abort();
  }
  state.searchAbort = new AbortController();

  try {
    const data = await apiRequest(
      `/api/entities/search?q=${encodeURIComponent(trimmed)}&limit=20`,
      { signal: state.searchAbort.signal }
    );
    renderSearchResults(Array.isArray(data.results) ? data.results : [], trimmed);
  } catch (err) {
    if (err.name === "AbortError") return;
    showToast(`Ricerca fallita: ${err.message}`, { isError: true });
  }
}

dom.searchInput.addEventListener("input", () => {
  if (state.searchTimer) clearTimeout(state.searchTimer);
  const val = dom.searchInput.value;
  if (!val.trim()) {
    closeSearchDropdown();
    return;
  }
  state.searchTimer = setTimeout(() => performSearch(val), SEARCH_DEBOUNCE_MS);
});

dom.searchInput.addEventListener("focus", () => {
  if (dom.searchInput.value.trim() && state.searchResults.length) {
    dom.searchDropdown.hidden = false;
    dom.searchInput.setAttribute("aria-expanded", "true");
  }
});

dom.searchInput.addEventListener("keydown", (e) => {
  if (dom.searchDropdown.hidden) {
    if (e.key === "Enter" && dom.searchInput.value.trim()) {
      e.preventDefault();
      performSearch(dom.searchInput.value);
    }
    return;
  }
  if (e.key === "ArrowDown") {
    e.preventDefault();
    if (state.searchResults.length) {
      state.searchActiveIndex = (state.searchActiveIndex + 1) % state.searchResults.length;
      updateSearchHighlight();
    }
  } else if (e.key === "ArrowUp") {
    e.preventDefault();
    if (state.searchResults.length) {
      state.searchActiveIndex =
        (state.searchActiveIndex - 1 + state.searchResults.length) % state.searchResults.length;
      updateSearchHighlight();
    }
  } else if (e.key === "Enter") {
    e.preventDefault();
    const chosen =
      state.searchResults[state.searchActiveIndex >= 0 ? state.searchActiveIndex : 0];
    if (chosen) {
      selectSearchResult(chosen);
    }
  } else if (e.key === "Escape") {
    e.preventDefault();
    closeSearchDropdown();
  }
});

/* ==========================================================================
   Cypher Popover
   ========================================================================== */

function openCypherPopover() {
  closeRelationsPopover();
  closeSearchDropdown();
  dom.cypherPopover.hidden = false;
  dom.btnCypher.setAttribute("aria-expanded", "true");
  dom.cypherError.hidden = true;
  dom.cypherInput.focus();
}

function closeCypherPopover() {
  dom.cypherPopover.hidden = true;
  dom.btnCypher.setAttribute("aria-expanded", "false");
}

async function runCypherQuery() {
  const query = dom.cypherInput.value.trim();
  if (!query) {
    dom.cypherError.textContent = "Inserisci una query Cypher.";
    dom.cypherError.hidden = false;
    return;
  }

  dom.cypherError.hidden = true;
  dom.cypherRun.disabled = true;
  dom.cypherRun.textContent = "Esecuzione…";

  try {
    const res = await apiRequest("/api/graph/cypher", {
      method: "POST",
      body: { query },
    });
    graph.mergeGraph({
      nodes: res.nodes || [],
      edges: res.edges || [],
    });
    const rows = typeof res.rows_returned === "number" ? res.rows_returned : 0;
    const nodeCount = Array.isArray(res.nodes) ? res.nodes.length : 0;
    showToast(`Cypher eseguita: ${rows} righe (${nodeCount} nodi)`);
    closeCypherPopover();
  } catch (err) {
    dom.cypherError.textContent = err.message;
    dom.cypherError.hidden = false;
  } finally {
    dom.cypherRun.disabled = false;
    dom.cypherRun.textContent = "Esegui";
  }
}

dom.btnCypher.addEventListener("click", () => {
  if (dom.cypherPopover.hidden) {
    openCypherPopover();
  } else {
    closeCypherPopover();
  }
});

dom.cypherClose.addEventListener("click", closeCypherPopover);
dom.cypherRun.addEventListener("click", runCypherQuery);
dom.cypherInput.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    e.preventDefault();
    runCypherQuery();
  }
});

/* ==========================================================================
   Toolbar Lock & Reset Controls
   ========================================================================== */

dom.btnSchema.addEventListener("click", async () => {
  dom.btnSchema.disabled = true;
  closeRelationsPopover();
  closeCypherPopover();

  try {
    const data = await apiRequest("/api/graph/schema");
    graph.clear();
    handleNodeSelect(null);
    graph.mergeGraph(data);
    graph.relayout();
    showToast(`Schema caricato: ${data.node_types ?? 0} tipi di nodo, ${data.relation_patterns ?? 0} relazioni`, {
      duration: 2400,
    });
  } catch (err) {
    showToast(`Errore caricamento schema: ${err.message}`, { isError: true });
  } finally {
    dom.btnSchema.disabled = false;
  }
});

dom.btnRelayout.addEventListener("click", () => {
  graph.relayout();
});

dom.btnLock.addEventListener("click", () => {
  state.physicsLocked = !state.physicsLocked;
  graph.setPhysicsLocked(state.physicsLocked);
  dom.btnLock.setAttribute("aria-pressed", state.physicsLocked ? "true" : "false");
  dom.btnLock.title = state.physicsLocked ? "Sblocca posizioni nodi" : "Blocca posizioni nodi";
  dom.btnLock.setAttribute("aria-label", dom.btnLock.title);
  dom.btnLock.querySelector(".icon-unlocked").hidden = state.physicsLocked;
  dom.btnLock.querySelector(".icon-locked").hidden = !state.physicsLocked;
  showToast(state.physicsLocked ? "Posizioni nodi bloccate" : "Posizioni nodi sbloccate", {
    duration: 1800,
  });
});

function deleteSelectedElements() {
  const { removedNodes, removedEdges } = graph.removeSelected();
  if (removedNodes === 0 && removedEdges === 0) return;

  if (state.relPopoverNode && !graph.getNodeById(state.relPopoverNode.id)) {
    closeRelationsPopover();
  }
  if (state.selectedNode && !graph.getNodeById(state.selectedNode.id)) {
    handleNodeSelect(null);
  }
}

dom.btnDeleteSelected.addEventListener("click", deleteSelectedElements);

dom.btnReset.addEventListener("click", () => {
  graph.clear();
  closeRelationsPopover();
  closeCypherPopover();
  closeSearchDropdown();
  handleNodeSelect(null);
  dom.searchInput.value = "";
  handleCanvasChange();
});

/* ==========================================================================
   Relations Expansion Popover (Right-click or '+' badge)
   ========================================================================== */

function positionRelationsPopover(x, y) {
  const margin = 12;
  const offset = 10;

  dom.relPopover.style.left = `${x + offset}px`;
  dom.relPopover.style.top = `${y + offset}px`;

  const rect = dom.relPopover.getBoundingClientRect();
  const vw = window.innerWidth;
  const vh = window.innerHeight;

  let left = x + offset;
  let top = y + offset;

  if (left + rect.width > vw - margin) {
    left = Math.max(margin, x - rect.width - offset);
  }
  if (left < margin) {
    left = margin;
  }

  if (top + rect.height > vh - margin) {
    top = Math.max(margin, vh - rect.height - margin);
  }
  if (top < margin) {
    top = margin;
  }

  dom.relPopover.style.left = `${Math.round(left)}px`;
  dom.relPopover.style.top = `${Math.round(top)}px`;
}

function closeRelationsPopover() {
  if (state.relPopoverAbort) {
    state.relPopoverAbort.abort();
    state.relPopoverAbort = null;
  }
  state.relPopoverNode = null;
  dom.relPopover.hidden = true;
}

function setRelationsPopoverMessage(text) {
  dom.relPopBody.replaceChildren();
  const div = document.createElement("div");
  div.className = "rel-state-msg";
  div.textContent = text;
  dom.relPopBody.appendChild(div);
}

async function handleNodeExpandTrigger(nodeDto, coords) {
  if (!nodeDto || !nodeDto.id) return;

  closeCypherPopover();
  closeSearchDropdown();

  const x = typeof coords?.x === "number" ? coords.x : window.innerWidth / 2;
  const y = typeof coords?.y === "number" ? coords.y : window.innerHeight / 2;

  state.relPopoverNode = nodeDto;
  state.relPopoverCoords = { x, y };

  dom.relPopDot.style.backgroundColor = kindColor(nodeDto.kind);
  dom.relPopTitle.textContent = nodeDto.display_name || nodeDto.id;
  setRelationsPopoverMessage("Caricamento relazioni…");

  dom.relPopover.hidden = false;
  positionRelationsPopover(x, y);

  await refreshRelationsPopover(nodeDto);
}

async function refreshRelationsPopover(nodeDto) {
  if (state.relPopoverAbort) {
    state.relPopoverAbort.abort();
  }
  const abortCtrl = new AbortController();
  state.relPopoverAbort = abortCtrl;

  try {
    const presentEdgeIds = graph.getPresentEdgeIdsForNode(nodeDto.id);
    const data = await apiRequest("/api/graph/relations", {
      method: "POST",
      body: {
        node_id: nodeDto.id,
        present_edge_ids: presentEdgeIds,
      },
      signal: abortCtrl.signal,
    });

    if (!state.relPopoverNode || state.relPopoverNode.id !== nodeDto.id) {
      return;
    }

    const relations = Array.isArray(data.relations) ? data.relations : [];
    renderRelationsList(nodeDto, relations, data.missing_rels);
    positionRelationsPopover(state.relPopoverCoords.x, state.relPopoverCoords.y);
  } catch (err) {
    if (err.name === "AbortError") return;
    setRelationsPopoverMessage(`Errore: ${err.message}`);
  }
}

function renderRelationsList(nodeDto, relations, missingTotal = null) {
  dom.relPopBody.replaceChildren();

  if (!relations.length) {
    setRelationsPopoverMessage("Nessuna relazione disponibile.");
    return;
  }

  const computedMissing =
    typeof missingTotal === "number"
      ? missingTotal
      : relations.reduce((acc, r) => acc + (typeof r.missing === "number" ? r.missing : 0), 0);

  // Render strictly in the exact order returned by the backend (sorted by rel_type)
  const frag = document.createDocumentFragment();
  if (computedMissing > 0) {
    const expandAllBtn = document.createElement("button");
    expandAllBtn.type = "button";
    expandAllBtn.className = "rel-all-btn";
    const labelSpan = document.createElement("span");
    labelSpan.textContent = "Espandi tutto";
    const badgeSpan = document.createElement("span");
    badgeSpan.className = "rel-row__count";
    badgeSpan.textContent = `+${computedMissing}`;
    expandAllBtn.append(labelSpan, badgeSpan);
    expandAllBtn.addEventListener("click", () => expandAllNodeRelations(nodeDto, expandAllBtn));
    frag.appendChild(expandAllBtn);
  }
  for (const rel of relations) {
    const row = document.createElement("button");
    row.type = "button";
    row.className = "rel-row";
    const missing = typeof rel.missing === "number" ? rel.missing : 0;
    const total = typeof rel.total === "number" ? rel.total : 0;
    row.disabled = missing <= 0;

    const isOut = rel.direction === "out";
    const dirSpan = document.createElement("span");
    dirSpan.className = `rel-row__dir ${isOut ? "rel-row__dir--out" : "rel-row__dir--in"}`;
    dirSpan.textContent = isOut ? "→" : "←";
    dirSpan.title = isOut ? "In uscita" : "In ingresso";

    const typeSpan = document.createElement("span");
    typeSpan.className = "rel-row__type";
    typeSpan.textContent = rel.rel_type;
    typeSpan.title = rel.rel_type;

    const targetSpan = document.createElement("span");
    targetSpan.className = "rel-row__target";
    const tDot = document.createElement("span");
    tDot.className = "kind-dot";
    tDot.style.backgroundColor = kindColor(rel.target_kind);
    const tLabel = document.createElement("span");
    tLabel.textContent = rel.target_kind || "Entity";
    targetSpan.append(tDot, tLabel);

    const countSpan = document.createElement("span");
    countSpan.className = "rel-row__count";
    countSpan.textContent = `${missing}/${total}`;
    countSpan.title = `${missing} mancanti su ${total} totali`;

    row.append(dirSpan, typeSpan, targetSpan, countSpan);

    if (missing > 0) {
      row.addEventListener("click", () => expandRelationRow(nodeDto, rel, row));
    }

    frag.appendChild(row);
  }
  dom.relPopBody.appendChild(frag);
}

async function expandRelationRow(nodeDto, rel, rowEl) {
  rowEl.disabled = true;
  rowEl.classList.add("rel-row--loading");

  try {
    const presentEdgeIds = graph.getPresentEdgeIdsForNode(nodeDto.id);
    const res = await apiRequest("/api/graph/expand", {
      method: "POST",
      body: {
        node_id: nodeDto.id,
        rel_type: rel.rel_type,
        direction: rel.direction,
        target_kind: rel.target_kind,
        present_edge_ids: presentEdgeIds,
        limit: state.defaultExpandLimit,
      },
    });

    const merged = graph.mergeGraph({
      ...res,
      anchor_node_id: nodeDto.id,
    });
    if ((merged?.addedNodes ?? 0) > 0 || (merged?.addedEdges ?? 0) > 0) {
      graph.relayout();
    }

    if (res.truncated) {
      showToast(`Espansi i primi ${state.defaultExpandLimit} archi — clicca ancora per altri.`);
    }

    // Refresh popover counts; close automatically if all relations are now on canvas
    const updatedPresent = graph.getPresentEdgeIdsForNode(nodeDto.id);
    const summary = await apiRequest("/api/graph/relations", {
      method: "POST",
      body: {
        node_id: nodeDto.id,
        present_edge_ids: updatedPresent,
      },
    });

    if (!state.relPopoverNode || state.relPopoverNode.id !== nodeDto.id) {
      return;
    }
    if ((summary.missing_rels ?? 0) <= 0) {
      closeRelationsPopover();
    } else {
      renderRelationsList(nodeDto, Array.isArray(summary.relations) ? summary.relations : [], summary.missing_rels);
      positionRelationsPopover(state.relPopoverCoords.x, state.relPopoverCoords.y);
    }
  } catch (err) {
    rowEl.disabled = false;
    rowEl.classList.remove("rel-row--loading");
    showToast(`Espansione fallita: ${err.message}`, { isError: true });
  }
}

async function expandAllNodeRelations(nodeDto, btnEl) {
  btnEl.disabled = true;

  try {
    const presentEdgeIds = graph.getPresentEdgeIdsForNode(nodeDto.id);
    const res = await apiRequest("/api/graph/expand-all", {
      method: "POST",
      body: {
        node_id: nodeDto.id,
        present_edge_ids: presentEdgeIds,
        limit: 50,
      },
    });

    const merged = graph.mergeGraph({
      ...res,
      anchor_node_id: nodeDto.id,
    });
    if ((merged?.addedNodes ?? 0) > 0 || (merged?.addedEdges ?? 0) > 0) {
      graph.relayout();
    }

    if (res.truncated) {
      showToast("Espansi i primi 50 archi — clicca ancora per altri.");
    }

    const updatedPresent = graph.getPresentEdgeIdsForNode(nodeDto.id);
    const summary = await apiRequest("/api/graph/relations", {
      method: "POST",
      body: {
        node_id: nodeDto.id,
        present_edge_ids: updatedPresent,
      },
    });

    if (!state.relPopoverNode || state.relPopoverNode.id !== nodeDto.id) {
      return;
    }
    if ((summary.missing_rels ?? 0) <= 0) {
      closeRelationsPopover();
    } else {
      renderRelationsList(nodeDto, Array.isArray(summary.relations) ? summary.relations : [], summary.missing_rels);
      positionRelationsPopover(state.relPopoverCoords.x, state.relPopoverCoords.y);
    }
  } catch (err) {
    btnEl.disabled = false;
    showToast(`Espansione completa fallita: ${err.message}`, { isError: true });
  }
}

dom.relPopClose.addEventListener("click", closeRelationsPopover);

/* ==========================================================================
   Retractable Overlay Properties Panel (Right)
   ========================================================================== */

function handleNodeSelect(nodeDto) {
  if (!nodeDto) {
    state.selectedNode = null;
    state.inspectorMinimized = false;
    graph.setInspectedNode(null);
    dom.inspPager.hidden = true;
    dom.inspector.hidden = true;
    dom.inspectorTab.hidden = true;
    return;
  }

  state.selectedNode = nodeDto;
  state.inspectorMinimized = false;
  graph.setInspectedNode(nodeDto.id);
  renderInspector(nodeDto);
  dom.inspector.hidden = false;
  dom.inspectorTab.hidden = true;
}

function renderInspector(nodeDto) {
  const color = kindColor(nodeDto.kind);
  const labels = Array.isArray(nodeDto.labels) && nodeDto.labels.length
    ? nodeDto.labels.join(" · ")
    : nodeDto.kind || "Entity";
  const displayName = nodeDto.display_name || nodeDto.id || "Nodo";

  dom.inspKindDot.style.backgroundColor = color;
  dom.inspLabels.textContent = labels;
  dom.inspTitle.textContent = displayName;

  dom.inspTabDot.style.backgroundColor = color;
  dom.inspTabName.textContent = displayName;

  const isEdge = nodeDto.itemType === "edge";
  dom.inspExpandBtn.hidden = isEdge;
  if (isEdge) {
    dom.inspRelCount.textContent = `Relazione · ${nodeDto.rel_type || ""}`;
  } else {
    const relCount = typeof nodeDto.rel_count === "number" ? nodeDto.rel_count : 0;
    dom.inspRelCount.textContent = `${relCount} ${relCount === 1 ? "relazione" : "relazioni"} su Neo4j`;
  }

  dom.inspProps.replaceChildren();
  const props = nodeDto.props && typeof nodeDto.props === "object" ? nodeDto.props : {};
  const entries = Object.entries(props).filter(
    ([k, v]) => !k.toLowerCase().includes("embedding") && v !== null && v !== undefined && v !== ""
  );

  if (!entries.length) {
    const empty = document.createElement("div");
    empty.className = "prop-empty";
    empty.textContent = "Nessuna proprietà aggiuntiva.";
    dom.inspProps.appendChild(empty);
    return;
  }

  // Prioritize human-meaningful keys first for compact scannability
  const priority = isEdge
    ? ["fact", "count", "source_kind", "target_kind", "chunk_ids", "id"]
    : ["name", "type", "title", "source", "published_at", "date", "url", "aliases", "text", "doc_freq", "id"];
  entries.sort(([a], [b]) => {
    const ia = priority.indexOf(a);
    const ib = priority.indexOf(b);
    if (ia !== -1 && ib !== -1) return ia - ib;
    if (ia !== -1) return -1;
    if (ib !== -1) return 1;
    return a.localeCompare(b);
  });

  const frag = document.createDocumentFragment();
  for (const [key, value] of entries) {
    frag.appendChild(buildPropertyRow(nodeDto, key, value));
  }
  dom.inspProps.appendChild(frag);
}

function buildPropertyRow(nodeDto, key, value) {
  const row = document.createElement("div");
  row.className = "prop-row";

  const keyEl = document.createElement("div");
  keyEl.className = "prop-row__key";
  keyEl.textContent = key;
  row.appendChild(keyEl);

  // Array property
  if (Array.isArray(value)) {
    const items = value.map((v) => (typeof v === "object" ? JSON.stringify(v) : String(v)));
    const joined = items.join(", ");
    if (items.length > LIST_PREVIEW_ITEMS || joined.length > TEXT_PREVIEW_LIMIT) {
      const previewStr =
        items.length > LIST_PREVIEW_ITEMS
          ? `${items.slice(0, LIST_PREVIEW_ITEMS).join(", ")} … (+${items.length - LIST_PREVIEW_ITEMS})`
          : `${joined.slice(0, TEXT_PREVIEW_LIMIT)}…`;
      row.appendChild(buildExpandablePreview(nodeDto, key, previewStr, items.join("\n")));
    } else {
      const chips = document.createElement("div");
      chips.className = "prop-chips";
      for (const item of items) {
        const chip = document.createElement("span");
        chip.className = "prop-chip";
        chip.textContent = item;
        chips.appendChild(chip);
      }
      row.appendChild(chips);
    }
    return row;
  }

  // Object property
  if (typeof value === "object") {
    const formatted = JSON.stringify(value, null, 2);
    if (formatted.length > TEXT_PREVIEW_LIMIT) {
      row.appendChild(
        buildExpandablePreview(nodeDto, key, `${formatted.slice(0, TEXT_PREVIEW_LIMIT)}…`, formatted)
      );
    } else {
      const valEl = document.createElement("div");
      valEl.className = "prop-row__val prop-row__val--mono";
      valEl.textContent = formatted;
      row.appendChild(valEl);
    }
    return row;
  }

  const str = String(value);

  // Long string (> 180 chars) -> compact preview + modal
  if (str.length > TEXT_PREVIEW_LIMIT) {
    const previewStr = `${str.slice(0, TEXT_PREVIEW_LIMIT).trimEnd()}…`;
    row.appendChild(buildExpandablePreview(nodeDto, key, previewStr, str));
    return row;
  }

  // URL link
  if (key.toLowerCase().includes("url") && isSafeHttpUrl(str)) {
    const valEl = document.createElement("div");
    valEl.className = "prop-row__val";
    const link = document.createElement("a");
    link.className = "prop-row__link";
    link.href = str;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = str;
    valEl.appendChild(link);
    row.appendChild(valEl);
    return row;
  }

  // Standard compact value
  const valEl = document.createElement("div");
  valEl.className =
    key === "id" || key.endsWith("_id") ? "prop-row__val prop-row__val--mono" : "prop-row__val";
  valEl.textContent = str;
  row.appendChild(valEl);
  return row;
}

function buildExpandablePreview(nodeDto, key, previewText, fullText) {
  const box = document.createElement("div");
  box.className = "prop-preview";
  box.setAttribute("role", "button");
  box.setAttribute("tabindex", "0");
  box.title = "Clicca per leggere il contenuto completo";

  const p = document.createElement("p");
  p.className = "prop-preview__text";
  p.textContent = previewText;

  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "prop-preview__btn";
  btn.textContent = "Espandi";

  const open = (e) => {
    e.stopPropagation();
    openPropertyModal(nodeDto, key, fullText);
  };

  box.addEventListener("click", open);
  btn.addEventListener("click", open);
  box.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      open(e);
    }
  });

  box.append(p, btn);
  return box;
}

dom.inspRemove.addEventListener("click", () => {
  if (!state.selectedNode) return;
  const item = state.selectedNode;
  if (item.itemType === "edge") {
    graph.removeEdge(item.id);
    handleNodeSelect(null);
    return;
  }
  graph.removeNode(item.id);
  if (state.relPopoverNode && state.relPopoverNode.id === item.id) {
    closeRelationsPopover();
  }
  handleNodeSelect(null);
});

dom.inspMinimize.addEventListener("click", () => {
  if (!state.selectedNode) return;
  state.inspectorMinimized = true;
  dom.inspector.hidden = true;
  dom.inspectorTab.hidden = false;
});

dom.inspectorTab.addEventListener("click", () => {
  if (!state.selectedNode) return;
  state.inspectorMinimized = false;
  dom.inspectorTab.hidden = true;
  dom.inspector.hidden = false;
});

dom.inspExpandBtn.addEventListener("click", (e) => {
  if (!state.selectedNode) return;
  const rect = e.currentTarget.getBoundingClientRect();
  handleNodeExpandTrigger(state.selectedNode, {
    x: Math.max(16, rect.left - 320),
    y: rect.bottom,
  });
});

/* ==========================================================================
   Centered Native <dialog> Modal for Long Properties
   ========================================================================== */

function openPropertyModal(nodeDto, propKey, fullText) {
  state.modalFullText = fullText;
  dom.modalSubtitle.textContent = `${nodeDto.kind || "Nodo"} · ${propKey}`;
  dom.modalTitle.textContent = nodeDto.display_name || nodeDto.id || "Dettaglio";

  // Metadata strip (source, title, url, published_at/date)
  dom.modalMeta.replaceChildren();
  const props = nodeDto.props || {};
  const metaFields = [
    ["source", props.source],
    ["title", props.title],
    ["date", props.published_at || props.date],
    ["url", props.url],
  ].filter(([, v]) => v !== null && v !== undefined && String(v).trim() !== "");

  if (metaFields.length) {
    for (const [label, val] of metaFields) {
      const item = document.createElement("span");
      item.className = "modal-meta-item";

      const strong = document.createElement("strong");
      strong.textContent = `${label}:`;
      item.appendChild(strong);

      const strVal = String(val);
      if (label === "url" && isSafeHttpUrl(strVal)) {
        const a = document.createElement("a");
        a.href = strVal;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = strVal;
        item.appendChild(a);
      } else {
        const span = document.createElement("span");
        span.textContent = strVal;
        item.appendChild(span);
      }
      dom.modalMeta.appendChild(item);
    }
    dom.modalMeta.hidden = false;
  } else {
    dom.modalMeta.hidden = true;
  }

  dom.modalBody.textContent = fullText;

  if (typeof dom.modal.showModal === "function") {
    dom.modal.showModal();
  } else {
    dom.modal.setAttribute("open", "");
  }
}

function closePropertyModal() {
  if (dom.modal.open) {
    dom.modal.close();
  }
}

dom.modalCloseX.addEventListener("click", closePropertyModal);
dom.modalCloseBtn.addEventListener("click", closePropertyModal);

// Light-dismiss when clicking on native ::backdrop
dom.modal.addEventListener("click", (e) => {
  if (e.target === dom.modal) {
    closePropertyModal();
  }
});

dom.modalCopy.addEventListener("click", async () => {
  if (!state.modalFullText) return;
  try {
    await navigator.clipboard.writeText(state.modalFullText);
    showToast("Testo copiato negli appunti", { duration: 1800 });
  } catch {
    showToast("Impossibile copiare negli appunti", { isError: true });
  }
});

/* ==========================================================================
   Global Dismiss Handlers (Click Outside & Escape)
   ========================================================================== */

document.addEventListener("pointerdown", (e) => {
  const target = e.target;

  if (!dom.searchDropdown.hidden && !dom.searchBox.contains(target)) {
    closeSearchDropdown();
  }

  if (
    !dom.cypherPopover.hidden &&
    !dom.cypherPopover.contains(target) &&
    !dom.btnCypher.contains(target)
  ) {
    closeCypherPopover();
  }

  if (
    !dom.relPopover.hidden &&
    !dom.relPopover.contains(target) &&
    !target.closest?.(".node-plus-badge") &&
    !dom.inspExpandBtn.contains(target)
  ) {
    closeRelationsPopover();
  }
});

document.addEventListener("keydown", (e) => {
  if (dom.modal.open) return; // Native <dialog> handles Escape itself

  if (e.key === "Escape") {
    if (!dom.relPopover.hidden) {
      closeRelationsPopover();
    } else if (!dom.cypherPopover.hidden) {
      closeCypherPopover();
    } else if (!dom.searchDropdown.hidden) {
      closeSearchDropdown();
    }
    return;
  }

  const target = e.target;
  const inTextField =
    target instanceof HTMLElement &&
    (target.tagName === "INPUT" ||
      target.tagName === "TEXTAREA" ||
      target.tagName === "SELECT" ||
      target.isContentEditable);
  if (inTextField) return;

  const mod = e.ctrlKey || e.metaKey;
  const key = e.key.toLowerCase();

  if (mod && !e.shiftKey && key === "a") {
    e.preventDefault();
    graph.selectAll();
  } else if (mod && !e.shiftKey && key === "i") {
    e.preventDefault();
    graph.invertNodeSelection();
  } else if (mod && !e.shiftKey && key === "k") {
    e.preventDefault();
    const kind = graph.selectSameKind();
    if (kind) showToast(`Selezionati tutti i nodi: ${kind}`, { duration: 1400 });
  } else if (mod && e.shiftKey && key === "k") {
    e.preventDefault();
    const kind = graph.deselectSameKind();
    if (kind) showToast(`Deselezionati i nodi: ${kind}`, { duration: 1400 });
  } else if (e.key === "Delete" || e.key === "Backspace") {
    const counts = graph.getSelectionCounts();
    if (counts.total > 0) {
      e.preventDefault();
      deleteSelectedElements();
    }
  }
});

window.addEventListener("resize", () => {
  if (!dom.relPopover.hidden) {
    positionRelationsPopover(state.relPopoverCoords.x, state.relPopoverCoords.y);
  }
});

/* ==========================================================================
   Bootstrap
   ========================================================================== */

handleCanvasChange();
loadPresets();
