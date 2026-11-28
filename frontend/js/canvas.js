import { WIDGET_META_MAP } from './widgets_meta.js?v=6';

export class NodeCanvas {
  constructor(callbacks) {
    this.callbacks = callbacks;
    this.viewport = document.getElementById('canvas-viewport');
    this.world = document.getElementById('canvas-world');
    this.nodesLayer = document.getElementById('nodes-layer');
    this.wiresGroup = document.getElementById('wires-group');
    this.wirePreview = document.getElementById('wire-preview');
    this.zoomLabel = document.getElementById('zoom-label');

    this.panX = 40;
    this.panY = 50;
    this.scale = 1;
    this.nodes = [];
    this.edges = [];
    this.results = {};
    this.selectedId = null;

    this._dragNode = null;
    this._panning = null;
    this._wiring = null;

    this._bindEvents();
    this._applyTransform();
  }

  setState(nodes, edges, results, selectedId) {
    this.nodes = nodes;
    this.edges = edges;
    this.results = results || {};
    this.selectedId = selectedId;
    this.render();
  }

  _applyTransform() {
    this.world.style.transform = `translate(${this.panX}px, ${this.panY}px) scale(${this.scale})`;
    this.zoomLabel.textContent = `${Math.round(this.scale * 100)}%`;
  }

  fitToView() {
    if (!this.nodes.length) return;
    const rect = this.viewport.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const minX = Math.min(...this.nodes.map((n) => n.x));
    const minY = Math.min(...this.nodes.map((n) => n.y));
    const maxX = Math.max(...this.nodes.map((n) => n.x + 214));
    const maxY = Math.max(...this.nodes.map((n) => n.y + 84));
    const padX = 48;
    const padY = 64;
    const contentW = Math.max(220, maxX - minX);
    const contentH = Math.max(120, maxY - minY);
    const nextScale = Math.min(1.05, Math.max(0.45, Math.min((rect.width - padX * 2) / contentW, (rect.height - padY * 2) / contentH)));
    this.scale = nextScale;
    this.panX = Math.round((rect.width - contentW * nextScale) / 2 - minX * nextScale);
    this.panY = Math.round((rect.height - contentH * nextScale) / 2 - minY * nextScale + 12);
    this._applyTransform();
  }

  clientToWorld(clientX, clientY) {
    const rect = this.viewport.getBoundingClientRect();
    return {
      x: (clientX - rect.left - this.panX) / this.scale,
      y: (clientY - rect.top - this.panY) / this.scale,
    };
  }

  _cancelWiring() {
    this._wiring = null;
    if (this.wirePreview) {
      this.wirePreview.setAttribute('hidden', '');
      this.wirePreview.style.display = 'none';
      this.wirePreview.setAttribute('d', '');
    }
  }

  _bindEvents() {
    document.getElementById('btn-zoom-in').addEventListener('click', () => {
      this.scale = Math.min(1.8, this.scale + 0.12);
      this._applyTransform();
    });
    document.getElementById('btn-zoom-out').addEventListener('click', () => {
      this.scale = Math.max(0.45, this.scale - 0.12);
      this._applyTransform();
    });
    document.getElementById('btn-zoom-fit').addEventListener('click', () => {
      this.fitToView();
    });
    document.getElementById('btn-zoom-reset').addEventListener('click', () => {
      this.scale = 1;
      this.panX = 40;
      this.panY = 50;
      this._applyTransform();
    });

    this.viewport.addEventListener('wheel', (e) => {
      e.preventDefault();
      const delta = e.deltaY < 0 ? 0.08 : -0.08;
      const next = Math.min(1.8, Math.max(0.45, this.scale + delta));
      const rect = this.viewport.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      this.panX = mx - ((mx - this.panX) / this.scale) * next;
      this.panY = my - ((my - this.panY) / this.scale) * next;
      this.scale = next;
      this._applyTransform();
    }, { passive: false });

    this.viewport.addEventListener('mousedown', (e) => {
      if (e.target === this.viewport || e.target === this.world || e.target.id === 'wire-layer') {
        this._panning = { startX: e.clientX, startY: e.clientY, origX: this.panX, origY: this.panY };
        this.viewport.classList.add('panning');
      }
    });

    this.viewport.addEventListener('dragover', (e) => {
      e.preventDefault();
      e.dataTransfer.dropEffect = 'copy';
    });

    this.viewport.addEventListener('drop', (e) => {
      e.preventDefault();
      const wtype = e.dataTransfer.getData('text/widget-type');
      if (!wtype) return;
      const pt = this.clientToWorld(e.clientX, e.clientY);
      this.callbacks.onDropNewWidget(wtype, Math.max(20, Math.round(pt.x - 105)), Math.max(20, Math.round(pt.y - 32)));
    });

    const cancelInteractions = () => {
      if (this._panning) {
        this._panning = null;
        this.viewport.classList.remove('panning');
      }
      if (this._dragNode) {
        this._dragNode = null;
      }
      if (this._wiring) {
        this._cancelWiring();
      }
    };

    window.addEventListener('mousemove', (e) => {
      if (this._panning) {
        this.panX = this._panning.origX + (e.clientX - this._panning.startX);
        this.panY = this._panning.origY + (e.clientY - this._panning.startY);
        this._applyTransform();
      } else if (this._dragNode) {
        const pt = this.clientToWorld(e.clientX, e.clientY);
        this._dragNode.didMove = true;
        this._dragNode.node.x = Math.max(10, Math.round(pt.x - this._dragNode.offsetX));
        this._dragNode.node.y = Math.max(10, Math.round(pt.y - this._dragNode.offsetY));
        const liveEl = this._dragNode.el?.isConnected
          ? this._dragNode.el
          : this.nodesLayer.querySelector(`.node-card[data-node-id="${this._dragNode.node.id}"]`);
        if (liveEl) {
          this._dragNode.el = liveEl;
          liveEl.style.left = `${this._dragNode.node.x}px`;
          liveEl.style.top = `${this._dragNode.node.y}px`;
        }
        this.renderWiresOnly();
      } else if (this._wiring) {
        const pt = this.clientToWorld(e.clientX, e.clientY);
        const sx = this._wiring.startX;
        const sy = this._wiring.startY;
        const d = this._bezier(sx, sy, pt.x, pt.y);
        this.wirePreview.setAttribute('d', d);
        this.wirePreview.removeAttribute('hidden');
        this.wirePreview.style.display = '';
      }
    });

    window.addEventListener('mouseup', (e) => {
      if (this._panning) {
        this._panning = null;
        this.viewport.classList.remove('panning');
      }
      if (this._dragNode) {
        this._dragNode = null;
      }
      if (this._wiring) {
        const srcId = this._wiring.sourceId;
        this._cancelWiring();
        const targetPort = e.target.closest?.('.port-in');
        const targetCard = e.target.closest?.('.node-card');
        const targetId = targetPort?.dataset.nodeId || targetCard?.dataset.nodeId;
        if (targetId && targetId !== srcId) {
          this.callbacks.onConnectNodes(srcId, targetId);
        }
      }
    });

    window.addEventListener('blur', cancelInteractions);
    window.addEventListener('contextmenu', () => {
      if (this._wiring) this._cancelWiring();
    });
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        cancelInteractions();
      }
    });
  }

  _bezier(x1, y1, x2, y2) {
    const dx = Math.max(55, Math.abs(x2 - x1) * 0.5);
    return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
  }

  renderWiresOnly() {
    const nodeMap = Object.fromEntries(this.nodes.map((n) => [n.id, n]));
    this.wiresGroup.innerHTML = '';
    for (const edge of this.edges) {
      const src = nodeMap[edge.source];
      const dst = nodeMap[edge.target];
      if (!src || !dst) continue;
      const x1 = src.x + 214;
      const y1 = src.y + 42;
      const x2 = dst.x;
      const y2 = dst.y + 42;

      const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
      path.setAttribute('class', 'wire-path');
      path.setAttribute('d', this._bezier(x1, y1, x2, y2));
      path.setAttribute('marker-end', 'url(#arrow-head)');
      path.title = 'Bấm để ngắt dây nối này';
      path.addEventListener('click', (ev) => {
        ev.stopPropagation();
        this.callbacks.onDeleteEdge(edge.id);
      });
      this.wiresGroup.appendChild(path);
    }
  }

  render() {
    this.nodesLayer.innerHTML = '';
    for (const node of this.nodes) {
      const meta = WIDGET_META_MAP[node.type] || {
        title: node.type,
        color: '#64748b',
        icon: '⚙️',
        hasIn: true,
        hasOut: true,
      };
      const res = this.results[node.id];
      const card = document.createElement('div');
      card.className = `node-card ${node.id === this.selectedId ? 'selected' : ''}`;
      card.dataset.nodeId = node.id;
      card.style.left = `${node.x}px`;
      card.style.top = `${node.y}px`;

      let pillClass = '';
      let subtitle = meta.shortDesc;
      if (res) {
        subtitle = res.subtitle || subtitle;
        if (res.status === 'error') pillClass = 'error';
        else if (res.status === 'ok' && res.warnings?.length) pillClass = 'warn';
        else if (res.status === 'ok') pillClass = 'ok';
      }

      card.innerHTML = `
        <div class="node-header">
          <div class="node-dot-icon" style="background:${meta.color}">${meta.icon}</div>
          <div class="node-title" title="${meta.title}">${meta.title}</div>
          <button class="node-del" title="Xóa widget">×</button>
        </div>
        <div class="node-body">
          <span class="status-pill ${pillClass}"></span>
          <span class="node-subtitle" title="${subtitle}">${subtitle}</span>
        </div>
      `;

      if (meta.hasIn) {
        const pinIn = document.createElement('div');
        pinIn.className = 'port port-in';
        pinIn.dataset.nodeId = node.id;
        pinIn.title = 'Đầu vào dữ liệu';
        card.appendChild(pinIn);
      }
      if (meta.hasOut) {
        const pinOut = document.createElement('div');
        pinOut.className = 'port port-out';
        pinOut.dataset.nodeId = node.id;
        pinOut.title = 'Kéo từ đây sang widget tiếp theo để nối dây';
        pinOut.addEventListener('mousedown', (e) => {
          e.stopPropagation();
          this._wiring = {
            sourceId: node.id,
            startX: node.x + 214,
            startY: node.y + 42,
          };
        });
        card.appendChild(pinOut);
      }

      card.querySelector('.node-del').addEventListener('click', (e) => {
        e.stopPropagation();
        this.callbacks.onDeleteNode(node.id);
      });

      card.querySelector('.node-header').addEventListener('mousedown', (e) => {
        if (e.target.closest('.node-del')) return;
        e.stopPropagation();
        const pt = this.clientToWorld(e.clientX, e.clientY);
        const offsetX = pt.x - node.x;
        const offsetY = pt.y - node.y;
        this.callbacks.onSelectNode(node.id);
        const liveCard = this.nodesLayer.querySelector(`.node-card[data-node-id="${node.id}"]`) || card;
        this._dragNode = {
          node,
          el: liveCard,
          offsetX,
          offsetY,
          didMove: false,
        };
      });

      card.addEventListener('click', (e) => {
        e.stopPropagation();
        this.callbacks.onSelectNode(node.id);
      });

      this.nodesLayer.appendChild(card);
    }
    this.renderWiresOnly();
  }
}
