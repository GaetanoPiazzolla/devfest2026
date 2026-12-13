/**
 * Graph Canvas Controller (Cytoscape.js) — 100% offline.
 *
 * Responsibilities:
 * - Inline Material Design circular SVG icons for all 9 canonical node kinds.
 * - Strict position stability: existing nodes NEVER move when merging, selecting,
 *   expanding, or removing nodes.
 * - Overlap-aware radial/ring/grid placement for newly introduced nodes.
 * - Synchronized 60fps `+` expansion badges inside `#badge-layer` whenever
 *   `rel_count > connectedCanvasEdgesCount`.
 * - Clean event callbacks & public controller API for `ui.js`.
 */

const MATERIAL_PATHS = Object.freeze({
  // Material Icons: business
  Organization:
    'M12 7V3H2v18h20V7H12zM6 19H4v-2h2v2zm0-4H4v-2h2v2zm0-4H4V9h2v2zm0-4H4V5h2v2zm4 12H8v-2h2v2zm0-4H8v-2h2v2zm0-4H8V9h2v2zm0-4H8V5h2v2zm10 12h-8v-2h2v-2h-2v-2h2v-2h-2V9h8v10zm-2-8h-2v2h2v-2zm0 4h-2v2h2v-2z',
  // Material Icons: person
  Person:
    'M12 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0 2c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4z',
  // Material Icons: inventory_2
  Product:
    'M20 2H4c-1 0-2 .9-2 2v3.01c0 .72.43 1.34 1 1.69V20c0 1.1 1.1 2 2 2h14c.9 0 2-.9 2-2V8.7c.57-.35 1-.97 1-1.69V4c0-1.1-1-2-2-2zm-5 12H9v-2h6v2zm5-7H4V4h16v3z',
  // Material Icons: event
  Event:
    'M17 12h-5v5h5v-5zM16 1v2H8V1H6v2H5c-1.11 0-1.99.9-1.99 2L3 19c0 1.1.89 2 2 2h14c1.1 0 2-.9 2-2V5c0-1.1-.9-2-2-2h-1V1h-2zm3 18H5V8h14v11z',
  // Material Icons: location_on
  Location:
    'M12 2C8.13 2 5 5.13 5 9c0 5.25 7 13 7 13s7-7.75 7-13c0-3.87-3.13-7-7-7zm0 9.5c-1.38 0-2.5-1.12-2.5-2.5s1.12-2.5 2.5-2.5 2.5 1.12 2.5 2.5-1.12 2.5-2.5 2.5z',
  // Material Icons: gavel
  LegalIssue:
    'M1 21h12v2H1v-2zM5.245 8.07l2.83-2.827 14.14 14.142-2.828 2.828L5.245 8.07zM12.317 1l5.657 5.656-2.83 2.83-5.654-5.66L12.317 1zM3.825 9.485l5.657 5.657-2.828 2.828-5.657-5.657 2.828-2.828z',
  // Material Icons: description
  Document:
    'M14 2H6c-1.1 0-1.99.9-1.99 2L4 20c0 1.1.89 2 1.99 2H18c1.1 0 2-.9 2-2V8l-6-6zm2 16H8v-2h8v2zm0-4H8v-2h8v2zm-3-5V3.5L18.5 9H13z',
  // Material Icons: subject
  Chunk:
    'M4 19h10v-2H4v2zm0-4h16v-2H4v2zm0-4h16V9H4v2zm0-6v2h16V5H4z',
  // Material Icons: category
  Entity:
    'M12 2l-5.5 9h11L12 2zm5.5 11c-2.49 0-4.5 2.01-4.5 4.5s2.01 4.5 4.5 4.5 4.5-2.01 4.5-4.5-2.01-4.5-4.5-4.5zM3 21.5h8v-8H3v8z',
});

export const KIND_STYLES = Object.freeze({
  Organization: Object.freeze({ color: '#2563EB', borderColor: '#1D4ED8', size: 54 }),
  Person: Object.freeze({ color: '#16A34A', borderColor: '#15803D', size: 54 }),
  Product: Object.freeze({ color: '#9333EA', borderColor: '#7E22CE', size: 52 }),
  Event: Object.freeze({ color: '#0891B2', borderColor: '#0E7490', size: 52 }),
  Location: Object.freeze({ color: '#0D9488', borderColor: '#0F766E', size: 52 }),
  LegalIssue: Object.freeze({ color: '#DC2626', borderColor: '#B91C1C', size: 52 }),
  Document: Object.freeze({ color: '#334155', borderColor: '#1E293B', size: 50 }),
  Chunk: Object.freeze({ color: '#D97706', borderColor: '#B45309', size: 46 }),
  Entity: Object.freeze({ color: '#475569', borderColor: '#334155', size: 52 }),
});

function buildCircularSvgDataUri(bgColor, iconPath) {
  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">` +
    `<circle cx="32" cy="32" r="31" fill="${bgColor}"/>` +
    `<circle cx="32" cy="32" r="29" fill="none" stroke="rgba(255,255,255,0.22)" stroke-width="2"/>` +
    `<g transform="translate(14 14) scale(1.5)" fill="#ffffff">` +
    `<path d="${iconPath}"/>` +
    `</g>` +
    `</svg>`;
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}

export const NODE_ICONS = Object.freeze(
  Object.fromEntries(
    Object.keys(KIND_STYLES).map((kind) => [
      kind,
      buildCircularSvgDataUri(KIND_STYLES[kind].color, MATERIAL_PATHS[kind]),
    ]),
  ),
);

const STRUCTURAL_EDGE_TYPES = new Set(['MENTIONS', 'HAS_CHUNK']);
const MIN_NODE_DISTANCE = 118;
const BASE_RING_RADIUS = 185;
const RING_STEP_RADIUS = 140;
const MAX_LABEL_CHARS = 30;

function resolveKind(rawKind, labels) {
  if (rawKind && Object.prototype.hasOwnProperty.call(KIND_STYLES, rawKind)) {
    return rawKind;
  }
  if (Array.isArray(labels)) {
    for (const label of labels) {
      if (Object.prototype.hasOwnProperty.call(KIND_STYLES, label)) {
        return label;
      }
    }
  }
  return 'Entity';
}

function truncateText(text, maxLen = MAX_LABEL_CHARS) {
  const str = String(text ?? '').trim();
  if (!str) return 'Unnamed';
  if (str.length <= maxLen) return str;
  return `${str.slice(0, maxLen - 1).trimEnd()}…`;
}

function formatNodeLabel(dto) {
  const name = truncateText(dto.display_name || dto.id);
  return `${name}\n[${dto.kind}]`;
}

function normalizeNodeDto(raw) {
  const id = String(raw.id);
  const labels = Array.isArray(raw.labels) ? raw.labels.map(String) : [];
  const kind = resolveKind(raw.kind, labels);
  const display_name = String(raw.display_name ?? raw.name ?? id);
  const rel_count = Number.isFinite(Number(raw.rel_count)) ? Math.max(0, Number(raw.rel_count)) : 0;
  const props = raw.props && typeof raw.props === 'object' ? raw.props : {};
  return {
    id,
    labels,
    kind,
    display_name,
    rel_count,
    props,
  };
}

function ensureBadgeFallbackStyles() {
  if (typeof document === 'undefined' || !document.head) return;
  if (document.getElementById('graph-badge-fallback-style')) return;
  const style = document.createElement('style');
  style.id = 'graph-badge-fallback-style';
  style.textContent = `
    .node-plus-badge {
      position: absolute;
      transform: translate(-50%, -50%);
      width: 22px;
      height: 22px;
      border-radius: 9999px;
      border: 2px solid #ffffff;
      background: #111827;
      color: #ffffff;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 14px;
      font-weight: 700;
      line-height: 1;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 0;
      margin: 0;
      cursor: pointer;
      pointer-events: auto;
      box-shadow: 0 2px 6px rgba(15, 23, 42, 0.28);
      user-select: none;
      z-index: 2;
      transition: transform 120ms ease, background-color 120ms ease;
    }
    .node-plus-badge:hover {
      background: #1a73e8;
      transform: translate(-50%, -50%) scale(1.14);
    }
    .node-plus-badge:focus-visible {
      outline: 2px solid #1a73e8;
      outline-offset: 2px;
    }
  `;
  // Prepend before styles.css so application CSS always takes cascade precedence.
  document.head.insertBefore(style, document.head.firstChild);
}

/**
 * Find the midpoint angle of the widest angular gap among nearby occupied points
 * around `origin`, so newly expanded neighbors naturally fan into open space.
 */
function findOpenestAngle(origin, occupiedPositions) {
  const nearbyAngles = [];
  const maxCheckDistSq = 380 * 380;

  for (const pt of occupiedPositions) {
    const dx = pt.x - origin.x;
    const dy = pt.y - origin.y;
    const distSq = dx * dx + dy * dy;
    if (distSq > 1 && distSq <= maxCheckDistSq) {
      nearbyAngles.push(Math.atan2(dy, dx));
    }
  }

  if (nearbyAngles.length === 0) {
    return -Math.PI / 2;
  }
  if (nearbyAngles.length === 1) {
    return nearbyAngles[0] + Math.PI;
  }

  nearbyAngles.sort((a, b) => a - b);
  let bestGap = -1;
  let bestMid = -Math.PI / 2;

  for (let i = 0; i < nearbyAngles.length; i += 1) {
    const a1 = nearbyAngles[i];
    const a2 = i + 1 < nearbyAngles.length ? nearbyAngles[i + 1] : nearbyAngles[0] + Math.PI * 2;
    const gap = a2 - a1;
    if (gap > bestGap) {
      bestGap = gap;
      bestMid = a1 + gap / 2;
    }
  }
  return bestMid;
}

function isPositionFree(x, y, occupiedPositions, minDist = MIN_NODE_DISTANCE) {
  const minDistSq = minDist * minDist;
  for (const pt of occupiedPositions) {
    const dx = pt.x - x;
    const dy = pt.y - y;
    if (dx * dx + dy * dy < minDistSq) {
      return false;
    }
  }
  return true;
}

/**
 * Place a batch of nodes radially around `origin` on concentric rings without
 * colliding with any point in `occupiedPositions` (which is mutated to record
 * placed positions).
 */
function placeNodesRadially(nodes, origin, occupiedPositions, startAngle = null) {
  const result = new Map();
  if (nodes.length === 0) return result;

  const baseAngle = startAngle !== null ? startAngle : findOpenestAngle(origin, occupiedPositions);
  const total = nodes.length;

  // Decide ideal arc spread: compact fan when expanding a few nodes into an open sector,
  // full 360-degree rings when expanding many nodes.
  const useFullCircle = total >= 6 || occupiedPositions.length <= 1;

  for (let idx = 0; idx < total; idx += 1) {
    const node = nodes[idx];
    let placed = null;

    // Try expanding rings until an overlap-free slot is found.
    for (let ring = 0; ring < 14 && !placed; ring += 1) {
      const radius = BASE_RING_RADIUS + ring * RING_STEP_RADIUS;
      const circumference = 2 * Math.PI * radius;
      const maxSlotsOnRing = Math.max(8, Math.floor(circumference / MIN_NODE_DISTANCE));
      const slots = useFullCircle
        ? Math.min(maxSlotsOnRing, Math.max(total, 8))
        : maxSlotsOnRing;

      // Alternate left/right around baseAngle so small expansions stay balanced & symmetric.
      const ringAngleOffset = ring % 2 === 1 ? Math.PI / slots : 0;
      for (let step = 0; step < slots; step += 1) {
        const signedStep = step === 0 ? 0 : step % 2 === 1 ? Math.ceil(step / 2) : -step / 2;
        const angleStep = (2 * Math.PI) / slots;
        const angle = baseAngle + ringAngleOffset + signedStep * angleStep;
        const cx = origin.x + Math.cos(angle) * radius;
        const cy = origin.y + Math.sin(angle) * radius;

        if (isPositionFree(cx, cy, occupiedPositions)) {
          placed = { x: cx, y: cy };
          break;
        }
      }
    }

    if (!placed) {
      const fallbackRadius = BASE_RING_RADIUS + (Math.floor(idx / 12) + 1) * RING_STEP_RADIUS;
      const fallbackAngle = baseAngle + idx * 0.65;
      placed = {
        x: origin.x + Math.cos(fallbackAngle) * fallbackRadius,
        y: origin.y + Math.sin(fallbackAngle) * fallbackRadius,
      };
    }

    occupiedPositions.push(placed);
    result.set(node.id, placed);
  }

  return result;
}

/**
 * Place a batch of nodes on a centered staggered grid (used for multi-node Cypher
 * results or unanchored initial loads without a single focus node).
 */
function placeNodesInGrid(nodes, center, occupiedPositions) {
  const result = new Map();
  if (nodes.length === 0) return result;

  if (nodes.length === 1) {
    const pt = isPositionFree(center.x, center.y, occupiedPositions)
      ? { x: center.x, y: center.y }
      : placeNodesRadially(nodes, center, occupiedPositions).get(nodes[0].id);
    if (!occupiedPositions.includes(pt)) occupiedPositions.push(pt);
    result.set(nodes[0].id, pt);
    return result;
  }

  if (nodes.length <= 12) {
    const radius = Math.max(155, (nodes.length * MIN_NODE_DISTANCE) / (2 * Math.PI));
    const step = (2 * Math.PI) / nodes.length;
    nodes.forEach((node, i) => {
      const angle = -Math.PI / 2 + i * step;
      let pt = {
        x: center.x + Math.cos(angle) * radius,
        y: center.y + Math.sin(angle) * radius,
      };
      if (!isPositionFree(pt.x, pt.y, occupiedPositions)) {
        pt = placeNodesRadially([node], center, occupiedPositions, angle).get(node.id);
      } else {
        occupiedPositions.push(pt);
      }
      result.set(node.id, pt);
    });
    return result;
  }

  const cols = Math.ceil(Math.sqrt(nodes.length * 1.25));
  const rows = Math.ceil(nodes.length / cols);
  const dx = 185;
  const dy = 155;
  const startX = center.x - ((cols - 1) * dx) / 2;
  const startY = center.y - ((rows - 1) * dy) / 2;

  nodes.forEach((node, i) => {
    const r = Math.floor(i / cols);
    const c = i % cols;
    const staggerX = r % 2 === 1 ? dx * 0.35 : 0;
    let pt = {
      x: startX + c * dx + staggerX,
      y: startY + r * dy,
    };
    if (!isPositionFree(pt.x, pt.y, occupiedPositions)) {
      pt = placeNodesRadially([node], center, occupiedPositions).get(node.id);
    } else {
      occupiedPositions.push(pt);
    }
    result.set(node.id, pt);
  });

  return result;
}

/**
 * Create the Cytoscape graph controller.
 *
 * @param {object} options
 * @param {HTMLElement} options.cyEl - Full-viewport canvas mount container (`#cy`).
 * @param {HTMLElement} options.badgeLayerEl - Overlay container (`#badge-layer`).
 * @param {(nodeDto: object | null) => void} [options.onNodeSelect]
 * @param {(nodeDto: object, coords: { x: number, y: number }) => void} [options.onNodeExpandTrigger]
 * @param {(summary: { nodeCount: number, edgeCount: number }) => void} [options.onCanvasChange]
 */
export function createGraphController({
  cyEl,
  badgeLayerEl,
  onNodeSelect,
  onNodeExpandTrigger,
  onCanvasChange,
  onSelectionChange,
} = {}) {
  if (!cyEl) {
    throw new Error('createGraphController requires a valid cyEl container.');
  }
  const cytoscapeLib = globalThis.cytoscape;
  if (typeof cytoscapeLib !== 'function') {
    throw new Error(
      'Cytoscape.js is not loaded. Ensure /static/vendor/cytoscape.min.js is included before ui.js.',
    );
  }

  ensureBadgeFallbackStyles();

  /** @type {Map<string, object>} */
  const nodeDtoMap = new Map();
  /** @type {Map<string, object>} */
  const edgeDtoMap = new Map();
  /** @type {Map<string, HTMLButtonElement>} */
  const badgeElements = new Map();

  let physicsLocked = false;
  let rafId = null;
  let selectionQueued = false;
  let lastClickedNodeId = null;
  let destroyed = false;

  const cy = cytoscapeLib({
    container: cyEl,
    elements: [],
    layout: { name: 'preset' },
    minZoom: 0.15,
    maxZoom: 3.0,
    userZoomingEnabled: true,
    userPanningEnabled: true,
    boxSelectionEnabled: true,
    autoungrabify: false,
    autounselectify: false,
    selectionType: 'single',
    pixelRatio: 'auto',
    style: [
      {
        selector: 'node',
        style: {
          shape: 'ellipse',
          width: 'data(size)',
          height: 'data(size)',
          'background-color': 'data(color)',
          'background-image': 'data(icon)',
          'background-fit': 'cover',
          'background-clip': 'node',
          'background-opacity': 1,
          'border-width': 2.5,
          'border-color': '#ffffff',
          'border-opacity': 0.95,
          label: 'data(label)',
          'text-valign': 'bottom',
          'text-halign': 'center',
          'text-margin-y': 7,
          'text-wrap': 'wrap',
          'text-max-width': '145px',
          'font-family':
            'system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif',
          'font-size': '11.5px',
          'font-weight': 600,
          'line-height': 1.25,
          color: '#1e293b',
          'text-outline-color': '#ffffff',
          'text-outline-width': 3,
          'text-outline-opacity': 0.94,
          'overlay-opacity': 0,
          'z-index': 10,
        },
      },
      {
        selector: 'node:selected',
        style: {
          'border-width': 3.5,
          'border-color': '#0f172a',
          'underlay-color': 'data(color)',
          'underlay-padding': 7,
          'underlay-opacity': 0.26,
          'underlay-shape': 'ellipse',
          'z-index': 20,
        },
      },
      {
        selector: 'node.inspected',
        style: {
          'border-width': 4.5,
          'border-color': '#1d4ed8',
          'underlay-color': '#2563eb',
          'underlay-padding': 10,
          'underlay-opacity': 0.38,
          'underlay-shape': 'ellipse',
          'z-index': 30,
        },
      },
      {
        selector: 'edge',
        style: {
          'curve-style': 'bezier',
          'control-point-step-size': 44,
          width: 1.9,
          'line-color': '#94a3b8',
          'target-arrow-shape': 'triangle',
          'target-arrow-color': '#94a3b8',
          'arrow-scale': 0.9,
          label: 'data(type)',
          'font-family':
            'system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif',
          'font-size': '9.5px',
          'font-weight': 600,
          color: '#475569',
          'text-background-color': '#ffffff',
          'text-background-opacity': 0.9,
          'text-background-padding': '2px',
          'text-background-shape': 'roundrectangle',
          'text-rotation': 'autorotate',
          'text-margin-y': -8,
          'overlay-opacity': 0,
          'z-index': 5,
        },
      },
      {
        selector: 'edge.structural',
        style: {
          'line-color': '#cbd5e1',
          'target-arrow-color': '#cbd5e1',
          'line-style': 'dashed',
          'line-dash-pattern': [5, 4],
          width: 1.4,
          color: '#64748b',
        },
      },
      {
        selector: 'edge:selected',
        style: {
          'line-color': '#1a73e8',
          'target-arrow-color': '#1a73e8',
          width: 2.6,
          color: '#1e3a8a',
          'z-index': 15,
        },
      },
      {
        selector: 'edge.inspected',
        style: {
          'line-color': '#1d4ed8',
          'target-arrow-color': '#1d4ed8',
          width: 3.4,
          color: '#1e3a8a',
          'underlay-color': '#2563eb',
          'underlay-padding': 4,
          'underlay-opacity': 0.25,
          'z-index': 30,
        },
      },
      {
        selector: 'core',
        style: {
          'selection-box-color': '#2563eb',
          'selection-box-border-color': '#1d4ed8',
          'selection-box-border-width': 1.5,
          'selection-box-opacity': 0.16,
        },
      },
    ],
  });

  // Prevent native browser right-click context menu on canvas so `cxttap` stays clean.
  const handleContextMenu = (evt) => {
    evt.preventDefault();
  };
  cyEl.addEventListener('contextmenu', handleContextMenu);

  // Subtle pointer feedback on node hover.
  cy.on('mouseover', 'node', () => {
    cyEl.style.cursor = physicsLocked ? 'pointer' : 'grab';
  });
  cy.on('mouseout', 'node', () => {
    cyEl.style.cursor = '';
  });
  cy.on('grab', 'node', () => {
    if (!physicsLocked) cyEl.style.cursor = 'grabbing';
  });
  cy.on('free', 'node', () => {
    cyEl.style.cursor = '';
  });

  function emitCanvasChange() {
    if (typeof onCanvasChange === 'function') {
      onCanvasChange({
        nodeCount: cy.nodes().length,
        edgeCount: cy.edges().length,
      });
    }
  }

  function getViewportCoordsForNode(node, originalEvent = null) {
    if (
      originalEvent &&
      Number.isFinite(originalEvent.clientX) &&
      Number.isFinite(originalEvent.clientY) &&
      (originalEvent.clientX !== 0 || originalEvent.clientY !== 0)
    ) {
      return { x: originalEvent.clientX, y: originalEvent.clientY };
    }
    const rect = cyEl.getBoundingClientRect();
    const rp = node.renderedPosition();
    return {
      x: rect.left + rp.x,
      y: rect.top + rp.y,
    };
  }

  function getSelectionCounts() {
    if (destroyed) return { nodes: 0, edges: 0, total: 0 };
    const nodes = cy.nodes(':selected').length;
    const edges = cy.edges(':selected').length;
    return { nodes, edges, total: nodes + edges };
  }

  function buildEdgeInspectorDto(edge) {
    const eid = edge.id();
    const stored = edgeDtoMap.get(eid) || {};
    const srcId = String(stored.source ?? edge.source().id());
    const tgtId = String(stored.target ?? edge.target().id());
    const edgeType = String(stored.type ?? edge.data('type') ?? '');
    const srcName = nodeDtoMap.get(srcId)?.display_name || srcId;
    const tgtName = nodeDtoMap.get(tgtId)?.display_name || tgtId;
    const props = stored.props || edge.data('props') || {};
    return {
      itemType: 'edge',
      id: eid,
      kind: 'Relation',
      rel_type: edgeType,
      source: srcId,
      target: tgtId,
      labels: ['Relation', edgeType],
      display_name: `${srcName} → ${tgtName}`,
      rel_count: null,
      props: typeof props === 'object' && props !== null ? { ...props } : {},
    };
  }

  function getSelectedNodes() {
    if (destroyed) return [];
    return cy
      .nodes(':selected')
      .map((n) => nodeDtoMap.get(n.id()))
      .filter(Boolean);
  }

  function getSelectedItems() {
    if (destroyed) return [];
    const items = [];
    for (const n of cy.nodes(':selected')) {
      const dto = nodeDtoMap.get(n.id());
      if (dto) items.push({ itemType: 'node', ...dto });
    }
    for (const e of cy.edges(':selected')) {
      items.push(buildEdgeInspectorDto(e));
    }
    return items;
  }

  function setInspectedNode(elementId) {
    if (destroyed) return;
    cy.batch(() => {
      cy.elements('.inspected').removeClass('inspected');
      if (elementId != null) {
        const target = cy.getElementById(String(elementId));
        if (target.nonempty()) {
          target.addClass('inspected');
        }
      }
    });
  }

  function scheduleSelectionEmit() {
    if (destroyed || typeof onSelectionChange !== 'function' || selectionQueued) return;
    selectionQueued = true;
    queueMicrotask(() => {
      selectionQueued = false;
      if (!destroyed && typeof onSelectionChange === 'function') {
        onSelectionChange(getSelectionCounts());
      }
    });
  }

  cy.on('select unselect', scheduleSelectionEmit);

  // Left-click on node -> select & inspect (no layout or movement).
  cy.on('tap', 'node', (evt) => {
    const node = evt.target;
    lastClickedNodeId = node.id();
    const dto = nodeDtoMap.get(node.id());
    if (dto && typeof onNodeSelect === 'function') {
      onNodeSelect({ itemType: 'node', ...dto });
    }
  });

  // Left-click on edge -> inspect edge properties.
  cy.on('tap', 'edge', (evt) => {
    if (typeof onNodeSelect === 'function') {
      onNodeSelect(buildEdgeInspectorDto(evt.target));
    }
  });

  // Click on canvas background -> deselect.
  cy.on('tap', (evt) => {
    if (evt.target === cy && typeof onNodeSelect === 'function') {
      onNodeSelect(null);
    }
  });

  // Right-click on node -> trigger relations expansion popover.
  cy.on('cxttap', 'node', (evt) => {
    const node = evt.target;
    const dto = nodeDtoMap.get(node.id());
    if (!dto || typeof onNodeExpandTrigger !== 'function') return;
    const coords = getViewportCoordsForNode(node, evt.originalEvent);
    onNodeExpandTrigger(dto, coords);
  });

  // ---------------------------------------------------------------------------
  // Dynamic `+` Badge Layer Synchronization (60fps via RAF)
  // ---------------------------------------------------------------------------

  function createBadgeElement(nodeId) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'node-plus-badge';
    btn.dataset.nodeId = nodeId;
    btn.textContent = '+';
    btn.style.pointerEvents = 'auto';

    // Stop pointer/mouse events from bubbling to Cytoscape or backdrop listeners.
    const stopOnly = (e) => {
      e.stopPropagation();
    };
    btn.addEventListener('pointerdown', stopOnly);
    btn.addEventListener('mousedown', stopOnly);

    const triggerExpand = (e) => {
      e.preventDefault();
      e.stopPropagation();
      const dto = nodeDtoMap.get(nodeId);
      if (!dto || typeof onNodeExpandTrigger !== 'function') return;
      const rect = btn.getBoundingClientRect();
      const hasPointerCoords =
        Number.isFinite(e.clientX) &&
        Number.isFinite(e.clientY) &&
        (e.clientX !== 0 || e.clientY !== 0);
      const x = hasPointerCoords ? e.clientX : rect.left + rect.width / 2;
      const y = hasPointerCoords ? e.clientY : rect.top + rect.height / 2;
      onNodeExpandTrigger(dto, { x, y });
    };

    btn.addEventListener('click', triggerExpand);
    btn.addEventListener('contextmenu', triggerExpand);

    return btn;
  }

  function removeBadgeElement(nodeId) {
    const existing = badgeElements.get(nodeId);
    if (existing) {
      existing.remove();
      badgeElements.delete(nodeId);
    }
  }

  function syncBadgesNow() {
    if (destroyed || !badgeLayerEl) return;

    const cyRect = cyEl.getBoundingClientRect();
    const layerRect = badgeLayerEl.getBoundingClientRect();
    const offsetX = cyRect.left - layerRect.left;
    const offsetY = cyRect.top - layerRect.top;
    const layerW = layerRect.width || cyRect.width || window.innerWidth;
    const layerH = layerRect.height || cyRect.height || window.innerHeight;

    const activeIds = new Set();
    const nodes = cy.nodes();

    for (let i = 0; i < nodes.length; i += 1) {
      const node = nodes[i];
      const nodeId = node.id();
      const dto = nodeDtoMap.get(nodeId);
      const relCount = dto ? dto.rel_count : 0;
      const connectedCount = node.connectedEdges().length;
      const missing = Math.max(0, relCount - connectedCount);

      if (missing <= 0) {
        removeBadgeElement(nodeId);
        continue;
      }

      activeIds.add(nodeId);
      let btn = badgeElements.get(nodeId);
      if (!btn) {
        btn = createBadgeElement(nodeId);
        badgeLayerEl.appendChild(btn);
        badgeElements.set(nodeId, btn);
      }

      const missingStr = String(missing);
      if (btn.dataset.missing !== missingStr) {
        btn.dataset.missing = missingStr;
        const name = dto ? dto.display_name : nodeId;
        const relWord = missing === 1 ? 'relazione nascosta' : 'relazioni nascoste';
        const labelText = `Espandi ${name} (${missing} ${relWord})`;
        btn.title = `${missing} ${relWord} — clicca per espandere`;
        btn.setAttribute('aria-label', labelText);
      }

      const pos = node.renderedPosition();
      const rw = node.renderedOuterWidth();
      const rh = node.renderedOuterHeight();
      const bx = offsetX + pos.x + rw * 0.38;
      const by = offsetY + pos.y + rh * 0.34;

      const isVisible =
        rh >= 10 &&
        bx >= -28 &&
        by >= -28 &&
        bx <= layerW + 28 &&
        by <= layerH + 28;

      if (!isVisible) {
        if (btn.style.display !== 'none') {
          btn.style.display = 'none';
        }
      } else {
        if (btn.style.display === 'none') {
          btn.style.display = '';
        }
        btn.style.left = `${bx.toFixed(1)}px`;
        btn.style.top = `${by.toFixed(1)}px`;
      }
    }

    // Remove any orphaned badges for nodes no longer on the canvas.
    for (const nodeId of Array.from(badgeElements.keys())) {
      if (!activeIds.has(nodeId)) {
        removeBadgeElement(nodeId);
      }
    }
  }

  function scheduleBadgeSync() {
    if (destroyed || !badgeLayerEl) return;
    if (rafId !== null) return;
    rafId = window.requestAnimationFrame(() => {
      rafId = null;
      syncBadgesNow();
    });
  }

  cy.on('render position pan zoom add remove resize', scheduleBadgeSync);

  let resizeObserver = null;
  if (typeof ResizeObserver === 'function') {
    resizeObserver = new ResizeObserver(() => {
      if (destroyed) return;
      cy.resize();
      scheduleBadgeSync();
    });
    resizeObserver.observe(cyEl);
  }

  // ---------------------------------------------------------------------------
  // Graph Merging & Stable Positioning
  // ---------------------------------------------------------------------------

  function buildNodeElementData(dto) {
    const style = KIND_STYLES[dto.kind] || KIND_STYLES.Entity;
    const icon = NODE_ICONS[dto.kind] || NODE_ICONS.Entity;
    return {
      id: dto.id,
      label: formatNodeLabel(dto),
      kind: dto.kind,
      display_name: dto.display_name,
      rel_count: dto.rel_count,
      color: style.color,
      borderColor: style.borderColor,
      icon,
      size: style.size,
    };
  }

  /**
   * Merge incoming nodes & edges into the canvas WITHOUT moving any existing nodes.
   * Supports both `mergeGraph({ nodes, edges, focus_node_id, anchor_node_id })`
   * and `mergeGraph(payload, anchorNodeId)`.
   */
  function mergeGraph(payload = {}, explicitAnchorNodeId = null) {
    if (destroyed || !payload || typeof payload !== 'object') {
      return { addedNodes: 0, addedEdges: 0, nodeCount: cy.nodes().length, edgeCount: cy.edges().length };
    }

    const rawNodes = Array.isArray(payload.nodes) ? payload.nodes : [];
    const rawEdges = Array.isArray(payload.edges) ? payload.edges : [];
    const focusNodeId = payload.focus_node_id != null ? String(payload.focus_node_id) : null;
    const anchorNodeId =
      explicitAnchorNodeId != null
        ? String(explicitAnchorNodeId)
        : payload.anchor_node_id != null
          ? String(payload.anchor_node_id)
          : null;

    const wasEmpty = cy.nodes().length === 0;

    // Deduplicate incoming nodes by id.
    const uniqueIncomingNodes = [];
    const seenIncomingNodeIds = new Set();
    for (const raw of rawNodes) {
      if (!raw || raw.id == null) continue;
      const dto = normalizeNodeDto(raw);
      if (seenIncomingNodeIds.has(dto.id)) continue;
      seenIncomingNodeIds.add(dto.id);
      uniqueIncomingNodes.push(dto);
    }

    const existingToUpdate = [];
    const newNodes = [];
    for (const dto of uniqueIncomingNodes) {
      if (cy.getElementById(dto.id).nonempty()) {
        existingToUpdate.push(dto);
      } else {
        newNodes.push(dto);
      }
    }

    // Collect all existing node positions (read-only: existing nodes NEVER move).
    const occupiedPositions = cy.nodes().map((n) => {
      const p = n.position();
      return { x: p.x, y: p.y };
    });

    // Compute deterministic, overlap-free positions for new nodes only.
    const newPositions = computeNewNodePositions({
      newNodes,
      rawEdges,
      wasEmpty,
      focusNodeId,
      anchorNodeId,
      occupiedPositions,
    });

    let addedNodes = 0;
    let addedEdges = 0;

    cy.batch(() => {
      // 1. Refresh metadata for existing nodes in place (NEVER touch position).
      for (const dto of existingToUpdate) {
        nodeDtoMap.set(dto.id, dto);
        const el = cy.getElementById(dto.id);
        if (el.nonempty()) {
          const data = buildNodeElementData(dto);
          el.data({
            label: data.label,
            kind: data.kind,
            display_name: data.display_name,
            rel_count: data.rel_count,
            color: data.color,
            borderColor: data.borderColor,
            icon: data.icon,
            size: data.size,
          });
        }
      }

      // 2. Add new nodes at their computed positions.
      const elementsToAdd = [];
      for (const dto of newNodes) {
        nodeDtoMap.set(dto.id, dto);
        const pos = newPositions.get(dto.id) || { x: 0, y: 0 };
        elementsToAdd.push({
          group: 'nodes',
          data: buildNodeElementData(dto),
          position: { x: pos.x, y: pos.y },
        });
        addedNodes += 1;
      }

      if (elementsToAdd.length > 0) {
        cy.add(elementsToAdd);
      }

      // 3. Add new edges (only if not already present and both endpoints exist).
      const edgesToAdd = [];
      const seenEdgeIds = new Set();
      for (const rawEdge of rawEdges) {
        if (!rawEdge || rawEdge.id == null || rawEdge.source == null || rawEdge.target == null) {
          continue;
        }
        const edgeId = String(rawEdge.id);
        if (seenEdgeIds.has(edgeId) || cy.getElementById(edgeId).nonempty()) {
          continue;
        }
        const sourceId = String(rawEdge.source);
        const targetId = String(rawEdge.target);
        if (cy.getElementById(sourceId).empty() || cy.getElementById(targetId).empty()) {
          continue;
        }
        seenEdgeIds.add(edgeId);
        const edgeType = String(rawEdge.type ?? '');
        const edgeProps = rawEdge.props && typeof rawEdge.props === 'object' ? rawEdge.props : {};
        edgeDtoMap.set(edgeId, {
          id: edgeId,
          source: sourceId,
          target: targetId,
          type: edgeType,
          props: edgeProps,
        });
        edgesToAdd.push({
          group: 'edges',
          data: {
            id: edgeId,
            source: sourceId,
            target: targetId,
            type: edgeType,
            props: edgeProps,
          },
          classes: STRUCTURAL_EDGE_TYPES.has(edgeType) ? 'structural' : '',
        });
        addedEdges += 1;
      }

      if (edgesToAdd.length > 0) {
        cy.add(edgesToAdd);
      }
    });

    // Enforce drag-lock state cleanly.
    cy.autoungrabify(physicsLocked);

    // Adjust viewport gently ONLY when appropriate (never alters node model positions).
    if (wasEmpty && cy.nodes().length > 0) {
      cy.fit(undefined, 84);
      if (cy.zoom() > 1.15) {
        cy.zoom({
          level: 1.15,
          renderedPosition: {
            x: cyEl.clientWidth / 2,
            y: cyEl.clientHeight / 2,
          },
        });
        cy.center();
      }
    } else if (!wasEmpty && focusNodeId && !anchorNodeId) {
      const focusEl = cy.getElementById(focusNodeId);
      if (focusEl.nonempty()) {
        cy.stop(true, false);
        cy.animate(
          { center: { eles: focusEl } },
          { duration: 260, easing: 'ease-out-cubic' },
        );
      }
    }

    syncBadgesNow();
    emitCanvasChange();

    return {
      addedNodes,
      addedEdges,
      nodeCount: cy.nodes().length,
      edgeCount: cy.edges().length,
    };
  }

  function computeNewNodePositions({
    newNodes,
    rawEdges,
    wasEmpty,
    focusNodeId,
    anchorNodeId,
    occupiedPositions,
  }) {
    const positions = new Map();
    if (newNodes.length === 0) return positions;

    // Helper to look up an already-existing canvas node's position.
    const getExistingPos = (id) => {
      if (!id) return null;
      const el = cy.getElementById(id);
      if (el.nonempty()) {
        const p = el.position();
        return { x: p.x, y: p.y };
      }
      return null;
    };

    // Case 1: Initial load onto empty canvas.
    if (wasEmpty) {
      const centerId = focusNodeId || anchorNodeId;
      const centerNode = centerId ? newNodes.find((n) => n.id === centerId) : null;

      if (centerNode) {
        const origin = { x: 0, y: 0 };
        positions.set(centerNode.id, origin);
        occupiedPositions.push(origin);
        const others = newNodes.filter((n) => n.id !== centerNode.id);
        const radial = placeNodesRadially(others, origin, occupiedPositions, -Math.PI / 2);
        for (const [id, pt] of radial) positions.set(id, pt);
        return positions;
      }

      return placeNodesInGrid(newNodes, { x: 0, y: 0 }, occupiedPositions);
    }

    // Case 2: Expanding around an explicit anchor node that is already on the canvas.
    const existingAnchorPos = getExistingPos(anchorNodeId) || getExistingPos(focusNodeId);
    if (existingAnchorPos) {
      return placeNodesRadially(newNodes, existingAnchorPos, occupiedPositions);
    }

    // Case 3: Canvas is non-empty, no explicit anchor on canvas.
    // Check if incoming edges connect any new node to an existing node on canvas.
    const newNodeSet = new Set(newNodes.map((n) => n.id));
    const connectedByExistingAnchor = new Map();
    const placedIds = new Set();

    for (const edge of rawEdges) {
      if (!edge || edge.source == null || edge.target == null) continue;
      const src = String(edge.source);
      const tgt = String(edge.target);
      if (newNodeSet.has(src) && !newNodeSet.has(tgt) && cy.getElementById(tgt).nonempty()) {
        if (!connectedByExistingAnchor.has(tgt)) connectedByExistingAnchor.set(tgt, []);
        if (!placedIds.has(src)) {
          connectedByExistingAnchor.get(tgt).push(src);
          placedIds.add(src);
        }
      } else if (newNodeSet.has(tgt) && !newNodeSet.has(src) && cy.getElementById(src).nonempty()) {
        if (!connectedByExistingAnchor.has(src)) connectedByExistingAnchor.set(src, []);
        if (!placedIds.has(tgt)) {
          connectedByExistingAnchor.get(src).push(tgt);
          placedIds.add(tgt);
        }
      }
    }

    const newNodeById = new Map(newNodes.map((n) => [n.id, n]));
    for (const [existingId, childIds] of connectedByExistingAnchor.entries()) {
      const origin = getExistingPos(existingId);
      if (!origin) continue;
      const batch = childIds.map((id) => newNodeById.get(id)).filter(Boolean);
      const radial = placeNodesRadially(batch, origin, occupiedPositions);
      for (const [id, pt] of radial) positions.set(id, pt);
    }

    // Any remaining disconnected new nodes get placed in a clean cluster to the right of existing graph.
    const remaining = newNodes.filter((n) => !positions.has(n.id));
    if (remaining.length > 0) {
      const bb = cy.nodes().boundingBox();
      const clusterOrigin = {
        x: (Number.isFinite(bb.x2) ? bb.x2 : 0) + 270,
        y: Number.isFinite(bb.y1) && Number.isFinite(bb.y2) ? (bb.y1 + bb.y2) / 2 : 0,
      };
      const clusterCenterNode = focusNodeId
        ? remaining.find((n) => n.id === focusNodeId)
        : null;

      if (clusterCenterNode) {
        positions.set(clusterCenterNode.id, clusterOrigin);
        occupiedPositions.push(clusterOrigin);
        const satellites = remaining.filter((n) => n.id !== clusterCenterNode.id);
        const radial = placeNodesRadially(satellites, clusterOrigin, occupiedPositions, -Math.PI / 2);
        for (const [id, pt] of radial) positions.set(id, pt);
      } else {
        const grid = placeNodesInGrid(remaining, clusterOrigin, occupiedPositions);
        for (const [id, pt] of grid) positions.set(id, pt);
      }
    }

    return positions;
  }

  // ---------------------------------------------------------------------------
  // Public Controller Methods
  // ---------------------------------------------------------------------------

  function removeNode(nodeId) {
    if (destroyed || nodeId == null) return false;
    const id = String(nodeId);
    const node = cy.getElementById(id);
    if (node.empty()) return false;

    const connectedIds = node.connectedEdges().map((e) => e.id());
    cy.batch(() => {
      node.remove();
    });

    nodeDtoMap.delete(id);
    for (const eid of connectedIds) {
      edgeDtoMap.delete(eid);
    }
    removeBadgeElement(id);

    // Recompute badges immediately so neighbor nodes regain `+` if they now have missing edges.
    syncBadgesNow();
    emitCanvasChange();
    return true;
  }

  function removeEdge(edgeId) {
    if (destroyed || edgeId == null) return false;
    const id = String(edgeId);
    const edge = cy.getElementById(id);
    if (edge.empty()) return false;

    cy.batch(() => {
      edge.remove();
    });
    edgeDtoMap.delete(id);
    syncBadgesNow();
    emitCanvasChange();
    return true;
  }

  function clear() {
    if (destroyed) return;
    cy.batch(() => {
      cy.elements().remove();
    });
    nodeDtoMap.clear();
    edgeDtoMap.clear();
    for (const btn of badgeElements.values()) {
      btn.remove();
    }
    badgeElements.clear();
    emitCanvasChange();
  }

  function setPhysicsLocked(locked) {
    physicsLocked = Boolean(locked);
    if (!destroyed) {
      cy.autoungrabify(physicsLocked);
      cyEl.classList.toggle('is-locked', physicsLocked);
    }
    return physicsLocked;
  }

  function relayout() {
    if (destroyed || cy.nodes().length === 0) return;

    const wasLocked = cy.autoungrabify();
    if (wasLocked) cy.autoungrabify(false);

    // 1. Copia le posizioni attuali prima di ricalcolare il layout
    const oldPositions = {};
    for (const node of cy.nodes()) {
      oldPositions[node.id()] = { ...node.position() };
    }

    // 2. Calcola il nuovo layout esattamente su `cy` senza animazione
    cy.stop(true, false);
    cy.layout({
      name: 'cose',
      animate: false,
      fit: false,
      randomize: false,
      nodeRepulsion: () => 9500,
      idealEdgeLength: () => 155,
      edgeElasticity: () => 120,
      nestingFactor: 1.2,
      gravity: 0.35,
      numIter: 420,
      initialTemp: 220,
      coolingFactor: 0.95,
      minTemp: 1.0,
    }).run();

    // 3. Salva le nuove posizioni calcolate e ripristina istantaneamente le vecchie
    const targetPositions = {};
    cy.batch(() => {
      for (const node of cy.nodes()) {
        targetPositions[node.id()] = { ...node.position() };
        if (oldPositions[node.id()]) {
          node.position(oldPositions[node.id()]);
        }
      }
    });

    // 4. Avvia l'animazione al frame successivo dopo il ripristino delle posizioni
    window.requestAnimationFrame(() => {
      if (destroyed) return;
      cy.layout({
        name: 'preset',
        positions: (node) => targetPositions[node.id()] || node.position(),
        animate: true,
        animationDuration: 450,
        animationEasing: 'ease-out-cubic',
        fit: true,
        padding: 72,
        stop: () => {
          if (!destroyed && wasLocked) {
            cy.autoungrabify(true);
          }
          scheduleBadgeSync();
        },
      }).run();
    });
  }

  function focusNode(nodeId) {
    if (destroyed || nodeId == null) return null;
    const id = String(nodeId);
    const node = cy.getElementById(id);
    if (node.empty()) return null;

    cy.nodes().unselect();
    node.select();
    lastClickedNodeId = id;
    cy.stop(true, false);
    cy.animate(
      { center: { eles: node } },
      { duration: 280, easing: 'ease-out-cubic' },
    );
    return nodeDtoMap.get(id) || null;
  }

  function getPresentEdgeIdsForNode(nodeId) {
    if (destroyed || nodeId == null) return [];
    const node = cy.getElementById(String(nodeId));
    if (node.empty()) return [];
    return node.connectedEdges().map((edge) => edge.id());
  }

  function getAllPresentEdgeIds() {
    if (destroyed) return [];
    return cy.edges().map((edge) => edge.id());
  }

  function getNodeCount() {
    return destroyed ? 0 : cy.nodes().length;
  }

  function getEdgeCount() {
    return destroyed ? 0 : cy.edges().length;
  }

  function getNodeById(nodeId) {
    if (nodeId == null) return null;
    return nodeDtoMap.get(String(nodeId)) || null;
  }

  function getNodeViewportPosition(nodeId) {
    if (destroyed || nodeId == null) return null;
    const node = cy.getElementById(String(nodeId));
    if (node.empty()) return null;
    return getViewportCoordsForNode(node, null);
  }

  function isPhysicsLocked() {
    return physicsLocked;
  }

  function _resolveReferenceKind() {
    if (lastClickedNodeId) {
      const refNode = cy.getElementById(lastClickedNodeId);
      if (refNode.nonempty()) {
        return refNode.data('kind');
      }
    }
    const selectedNodes = cy.nodes(':selected');
    if (selectedNodes.nonempty()) {
      const last = selectedNodes[selectedNodes.length - 1];
      return last.data('kind');
    }
    return null;
  }

  function selectAll() {
    if (destroyed) return;
    cy.batch(() => {
      cy.elements().select();
    });
    scheduleSelectionEmit();
  }

  function invertNodeSelection() {
    if (destroyed) return;
    cy.batch(() => {
      const allNodes = cy.nodes();
      const selected = allNodes.filter(':selected');
      const unselected = allNodes.difference(selected);
      selected.unselect();
      unselected.select();
    });
    scheduleSelectionEmit();
  }

  function selectSameKind() {
    if (destroyed) return null;
    const kind = _resolveReferenceKind();
    if (!kind) return null;
    cy.batch(() => {
      cy.nodes().filter((n) => n.data('kind') === kind).select();
    });
    scheduleSelectionEmit();
    return kind;
  }

  function deselectSameKind() {
    if (destroyed) return null;
    const kind = _resolveReferenceKind();
    if (!kind) return null;
    cy.batch(() => {
      cy.nodes().filter((n) => n.data('kind') === kind).unselect();
    });
    scheduleSelectionEmit();
    return kind;
  }

  function removeSelected() {
    if (destroyed) return { removedNodes: 0, removedEdges: 0 };
    const selectedNodes = cy.nodes(':selected');
    const selectedEdges = cy.edges(':selected');
    const removedNodes = selectedNodes.length;
    const removedEdges = selectedEdges.length;
    if (removedNodes === 0 && removedEdges === 0) {
      return { removedNodes: 0, removedEdges: 0 };
    }

    cy.batch(() => {
      for (const n of selectedNodes) {
        const nid = n.id();
        if (lastClickedNodeId === nid) {
          lastClickedNodeId = null;
        }
        nodeDtoMap.delete(nid);
        removeBadgeElement(nid);
      }
      for (const e of selectedEdges) {
        edgeDtoMap.delete(e.id());
      }
      selectedNodes.remove();
      selectedEdges.remove();
    });

    scheduleBadgeSync();
    emitCanvasChange();
    scheduleSelectionEmit();
    return { removedNodes, removedEdges };
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    if (rafId !== null) {
      window.cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (resizeObserver) {
      resizeObserver.disconnect();
      resizeObserver = null;
    }
    cyEl.removeEventListener('contextmenu', handleContextMenu);
    for (const btn of badgeElements.values()) {
      btn.remove();
    }
    badgeElements.clear();
    nodeDtoMap.clear();
    cy.destroy();
  }

  return {
    mergeGraph,
    removeNode,
    removeEdge,
    removeSelected,
    clear,
    setPhysicsLocked,
    relayout,
    focusNode,
    selectAll,
    invertNodeSelection,
    selectSameKind,
    deselectSameKind,
    getSelectionCounts,
    getSelectedNodes,
    getSelectedItems,
    setInspectedNode,
    getPresentEdgeIdsForNode,
    getAllPresentEdgeIds,
    getNodeCount,
    getEdgeCount,
    getNodeById,
    getNodeViewportPosition,
    isPhysicsLocked,
    destroy,
  };
}

if (typeof window !== 'undefined') {
  window.createGraphController = createGraphController;
}
