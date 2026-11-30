import { WIDGET_GROUPS, WIDGET_META_MAP } from './widgets_meta.js?v=8';
import { NodeCanvas } from './canvas.js?v=8';
import { InspectorPanel } from './inspector.js?v=8';

function uid(prefix = 'n') {
  return `${prefix}_${Math.random().toString(36).slice(2, 8)}`;
}

function showToast(msg, warn = false) {
  const box = document.getElementById('toast-container');
  const el = document.createElement('div');
  el.className = `toast ${warn ? 'warn' : ''}`;
  el.textContent = msg;
  box.appendChild(el);
  setTimeout(() => el.remove(), 3200);
}

const PRESETS = {
  exam_population: {
    nodes: [
      { id: 'n_src', type: 'data_source', x: 40, y: 180, params: { source_type: 'sample', sample_id: 'population', sep_mode: 'tab', has_header: true, col_names: '', auto_strip_empty: false, target_col: 'country', scale_overrides: {} } },
      { id: 'n_hist', type: 'filter_compute', x: 300, y: 80, params: { filter_col: 'year', filter_op: '<=', filter_val: '2026', filter_val2: '', math_op: 'none', calc_mode: 'none' } },
      { id: 'n_fut', type: 'filter_compute', x: 300, y: 220, params: { filter_col: 'year', filter_op: '>', filter_val: '2026', filter_val2: '', math_op: 'none', calc_mode: 'none' } },
      { id: 'n_line_past', type: 'trend_chart', x: 570, y: 40, params: { chart_type: 'line', x_col: 'year', group_col: 'country', y_cols: ['population'], title: 'Tăng trưởng dân số (1950–nay)', xlabel: 'Năm', ylabel: 'Dân số (triệu)', show_legend: true } },
      { id: 'n_bins', type: 'dist_chart', x: 570, y: 155, params: { chart_type: 'multi_bins_hist', x_col: 'life_expectancy', bins_list: '5, 10, 20', title: 'Phân bố tuổi thọ theo bins 5, 10, 20', xlabel: 'Tuổi thọ', ylabel: 'Tần số' } },
      { id: 'n_line_fut', type: 'trend_chart', x: 570, y: 270, params: { chart_type: 'line', x_col: 'year', group_col: 'country', y_cols: ['population'], title: 'Dự báo dân số (nay–2100)', xlabel: 'Năm', ylabel: 'Dân số (triệu)', show_legend: true } },
      { id: 'n_mbox', type: 'dist_chart', x: 300, y: 350, params: { chart_type: 'multi_boxplot', x_col: 'income', multi_cols: ['population', 'income', 'life_expectancy'], title: 'Quét ngoại lai Boxplot nhiều cột' } },
    ],
    edges: [
      { id: 'e1', source: 'n_src', target: 'n_hist' },
      { id: 'e2', source: 'n_src', target: 'n_fut' },
      { id: 'e3', source: 'n_hist', target: 'n_line_past' },
      { id: 'e4', source: 'n_hist', target: 'n_bins' },
      { id: 'e5', source: 'n_fut', target: 'n_line_fut' },
      { id: 'e6', source: 'n_src', target: 'n_mbox' },
    ],
    selectedId: 'n_bins',
  },
  exam_insurance: {
    nodes: [
      { id: 'n_src', type: 'data_source', x: 50, y: 160, params: { source_type: 'sample', sample_id: 'insurance', sep_mode: 'tab', has_header: true, col_names: '', target_col: 'smoker', scale_overrides: {} } },
      { id: 'n_pie', type: 'composition_chart', x: 330, y: 80, params: { chart_type: 'pie', cat_col: 'sex', val_col: 'charges', agg_func: 'sum', stat_mode: 'pct_total', title: 'Tỷ lệ % chi trả bảo hiểm theo giới tính' } },
      { id: 'n_rel', type: 'corr_chart', x: 330, y: 240, params: { chart_type: 'scatter', x_col: 'age', y_col: 'charges', hue_col: 'smoker', alpha: 0.78, title: 'Phân phối chi trả bảo hiểm theo độ tuổi', xlabel: 'Tuổi', ylabel: 'Chi trả (charges)' } },
    ],
    edges: [
      { id: 'e1', source: 'n_src', target: 'n_pie' },
      { id: 'e2', source: 'n_src', target: 'n_rel' },
    ],
    selectedId: 'n_pie',
  },
  exam_titanic_ktgk: {
    nodes: [
      { id: 'n_src', type: 'data_source', x: 40, y: 170, params: { source_type: 'sample', sample_id: 'titanic', sep_mode: 'comma', has_header: true, target_col: 'survived', scale_overrides: {} } },
      { id: 'n_bin', type: 'transform_scale', x: 290, y: 170, params: { log_cols: [], bin_col: 'age', bin_method: 'quantile', n_bins: 3, scale_method: 'none', scale_cols: [] } },
      { id: 'n_cnt', type: 'amount_chart', x: 560, y: 55, params: { chart_type: 'grouped_bar', cat_col: 'sex', subcat_col: 'survived', facet_col: 'pclass', stat_mode: 'raw', title: 'Số lượng sống sót theo Sex, Survived & Pclass' } },
      { id: 'n_pct', type: 'amount_chart', x: 560, y: 185, params: { chart_type: 'stacked_bar', cat_col: 'age_bin', subcat_col: 'alive', facet_col: 'sex', stat_mode: 'pct_group', title: 'Tỷ lệ % còn sống theo Nhóm tuổi & Giới tính' } },
      { id: 'n_fare', type: 'dist_chart', x: 560, y: 315, params: { chart_type: 'boxplot', x_col: 'fare', group_col: 'embark_town', title: 'Giá vé (fare) theo cảng lên tàu (embark_town)', xlabel: 'Cảng lên tàu', ylabel: 'Giá vé' } },
    ],
    edges: [
      { id: 'e1', source: 'n_src', target: 'n_bin' },
      { id: 'e2', source: 'n_bin', target: 'n_cnt' },
      { id: 'e3', source: 'n_bin', target: 'n_pct' },
      { id: 'e4', source: 'n_bin', target: 'n_fare' },
    ],
    selectedId: 'n_pct',
  },
  exam_bt1_3sigma: {
    nodes: [
      { id: 'n_src', type: 'data_source', x: 50, y: 165, params: { source_type: 'sample', sample_id: 'dem_xe', sep_mode: 'whitespace', has_header: false, col_names: 'so_xe', target_col: '', scale_overrides: {} } },
      { id: 'n_stat', type: 'desc_stats', x: 320, y: 65, params: { columns: ['so_xe'] } },
      { id: 'n_out', type: 'outlier_handler', x: 320, y: 185, params: { columns: ['so_xe'], method: 'detect_3sigma', sigma_k: 3.0 } },
      { id: 'n_hist', type: 'dist_chart', x: 590, y: 185, params: { chart_type: 'histogram', x_col: 'so_xe', bins: 15, title: 'Histogram & KDE lưu lượng xe (Dem_xe.txt)', xlabel: 'Số xe / 20 phút', ylabel: 'Tần số' } },
    ],
    edges: [
      { id: 'e1', source: 'n_src', target: 'n_stat' },
      { id: 'e2', source: 'n_src', target: 'n_out' },
      { id: 'e3', source: 'n_out', target: 'n_hist' },
    ],
    selectedId: 'n_stat',
  },
  exam_pca_eval: {
    nodes: [
      { id: 'n_src', type: 'data_source', x: 40, y: 170, params: { source_type: 'sample', sample_id: 'iris', auto_strip_empty: true, target_col: 'species', scale_overrides: {} } },
      { id: 'n_scree', type: 'dim_reduction', x: 300, y: 80, params: { algorithm: 'pca_scree', variance_threshold: 0.95, auto_standardize: true, color_col: 'species' } },
      { id: 'n_knn', type: 'classifier_eval', x: 570, y: 80, params: { model_type: 'knn', target_col: 'species', k_neighbors: 5, test_size: 0.2, auto_standardize: true, new_sample: '' } },
      { id: 'n_knn_raw', type: 'classifier_eval', x: 300, y: 260, params: { model_type: 'knn', target_col: 'species', k_neighbors: 5, test_size: 0.2, auto_standardize: true, new_sample: '6.4, 3.2, 5.3, 2.3' } },
    ],
    edges: [
      { id: 'e1', source: 'n_src', target: 'n_scree' },
      { id: 'e2', source: 'n_scree', target: 'n_knn' },
      { id: 'e3', source: 'n_src', target: 'n_knn_raw' },
    ],
    selectedId: 'n_scree',
  },
  titanic_audit: {
    nodes: [
      { id: 'n_src', type: 'data_source', x: 60, y: 165, params: { source_type: 'sample', sample_id: 'titanic', auto_strip_empty: false, target_col: 'survived', scale_overrides: {} } },
      { id: 'n_audit', type: 'data_audit', x: 340, y: 80, params: {} },
      { id: 'n_err', type: 'error_viz', x: 340, y: 245, params: { error_type: 'overview', output_mode: 'both', outlier_rule: 'iqr', outlier_chart_style: 'boxplot' } },
    ],
    edges: [
      { id: 'e1', source: 'n_src', target: 'n_audit' },
      { id: 'e2', source: 'n_src', target: 'n_err' },
    ],
    selectedId: 'n_err',
  },
  iris_visual: {
    nodes: [
      { id: 'n_src', type: 'data_source', x: 50, y: 160, params: { source_type: 'sample', sample_id: 'iris', auto_strip_empty: false, target_col: 'species', scale_overrides: {} } },
      { id: 'n_clean', type: 'clean_missing', x: 310, y: 160, params: { drop_empty_unnamed: true, drop_id_cols: true, drop_cols: [], drop_duplicates: true, missing_strategy: 'none', high_missing_thresh: 50 } },
      { id: 'n_scatter', type: 'corr_chart', x: 590, y: 60, params: { chart_type: 'scatter', x_col: 'petallength', y_col: 'petalwidth', hue_col: 'species', alpha: 0.85, reg_line: false, limit_colors: true, title: 'Iris: Tương quan chiều dài & rộng cánh hoa' } },
      { id: 'n_violin', type: 'dist_chart', x: 590, y: 250, params: { chart_type: 'violin', x_col: 'sepallength', group_col: 'species', limit_colors: true, title: 'Phân phối Sepal Length theo loài Iris' } },
    ],
    edges: [
      { id: 'e1', source: 'n_src', target: 'n_clean' },
      { id: 'e2', source: 'n_clean', target: 'n_scatter' },
      { id: 'e3', source: 'n_clean', target: 'n_violin' },
    ],
    selectedId: 'n_scatter',
  },
  highdim_12f: {
    nodes: [
      { id: 'n_src', type: 'data_source', x: 40, y: 180, params: { source_type: 'sample', sample_id: 'classification_12f', auto_strip_empty: false, target_col: 'Class', scale_overrides: {} } },
      { id: 'n_scale', type: 'transform_scale', x: 300, y: 180, params: { log_cols: [], bin_col: '', scale_method: 'standard', scale_cols: [] } },
      { id: 'n_pca', type: 'dim_reduction', x: 580, y: 60, params: { algorithm: 'pca', n_components: 2, auto_standardize: false, color_col: 'Class' } },
      { id: 'n_umap', type: 'dim_reduction', x: 580, y: 185, params: { algorithm: 'umap', n_components: 2, metric: 'manhattan', n_neighbors: 15, min_dist: 0.5, auto_standardize: false, color_col: 'Class' } },
      { id: 'n_lda', type: 'dim_reduction', x: 580, y: 310, params: { algorithm: 'lda', n_components: 2, auto_standardize: false, color_col: 'Class' } },
    ],
    edges: [
      { id: 'e1', source: 'n_src', target: 'n_scale' },
      { id: 'e2', source: 'n_scale', target: 'n_pca' },
      { id: 'e3', source: 'n_scale', target: 'n_umap' },
      { id: 'e4', source: 'n_scale', target: 'n_lda' },
    ],
    selectedId: 'n_pca',
  },
  clustering_ch4: {
    nodes: [
      { id: 'n_src', type: 'data_source', x: 50, y: 170, params: { source_type: 'sample', sample_id: 'iris', auto_strip_empty: false, target_col: 'species', scale_overrides: {} } },
      { id: 'n_clean', type: 'clean_missing', x: 310, y: 170, params: { drop_empty_unnamed: true, drop_id_cols: true, drop_cols: [], drop_duplicates: true, missing_strategy: 'none', high_missing_thresh: 50 } },
      { id: 'n_km', type: 'clustering_viz', x: 580, y: 75, params: { viz_mode: 'kmeans_silhouette', n_clusters: 3, linkage_method: 'ward', feature_cols: [], auto_standardize: true } },
      { id: 'n_hac', type: 'clustering_viz', x: 580, y: 255, params: { viz_mode: 'hac_dendrogram', n_clusters: 3, linkage_method: 'ward', feature_cols: [], auto_standardize: true } },
    ],
    edges: [
      { id: 'e1', source: 'n_src', target: 'n_clean' },
      { id: 'e2', source: 'n_clean', target: 'n_km' },
      { id: 'e3', source: 'n_clean', target: 'n_hac' },
    ],
    selectedId: 'n_km',
  },
  geospatial_ch2: {
    nodes: [
      { id: 'n_src', type: 'data_source', x: 50, y: 165, params: { source_type: 'sample', sample_id: 'world_geo', sep_mode: 'comma', has_header: true, target_col: 'region', scale_overrides: {} } },
      { id: 'n_choro', type: 'geo_chart', x: 340, y: 75, params: { chart_type: 'choropleth', location_col: 'country', val_col: 'gdp_per_capita', agg_func: 'mean', title: 'GDP bình quân đầu người theo quốc gia (Choropleth)', show_legend: true } },
      { id: 'n_bmap', type: 'geo_chart', x: 340, y: 245, params: { chart_type: 'bubble_map', location_col: 'country', size_col: 'population_m', color_col: 'life_expectancy', lat_col: 'lat', lon_col: 'lon', agg_func: 'mean', title: 'Dân số (kích thước) & Tuổi thọ (màu) trên bản đồ (Bubble map)', show_legend: true } },
    ],
    edges: [
      { id: 'e1', source: 'n_src', target: 'n_choro' },
      { id: 'e2', source: 'n_src', target: 'n_bmap' },
    ],
    selectedId: 'n_choro',
  },
};

const state = {
  nodes: [],
  edges: [],
  results: {},
  selectedId: null,
};

function wouldCreateCycle(sourceId, targetId) {
  if (sourceId === targetId) return true;
  const visited = new Set();
  const stack = [targetId];
  while (stack.length) {
    const cur = stack.pop();
    if (cur === sourceId) return true;
    if (visited.has(cur)) continue;
    visited.add(cur);
    for (const e of state.edges) {
      if (e.source === cur) stack.push(e.target);
    }
  }
  return false;
}

let canvas;
let inspector;

async function runWorkflow() {
  try {
    const resp = await fetch('/api/execute', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ nodes: state.nodes, edges: state.edges, target_node_id: state.selectedId }),
    });
    if (!resp.ok) throw new Error('Lỗi thực thi pipeline.');
    const data = await resp.json();
    state.results = data.nodes || {};
    canvas.setState(state.nodes, state.edges, state.results, state.selectedId);
    const selNode = state.nodes.find((n) => n.id === state.selectedId) || null;
    inspector.render(selNode, selNode ? state.results[selNode.id] : null);
  } catch (err) {
    showToast(err.message, true);
  }
}

function addNodeAndConnect(type, presetParams = {}, anchorNodeId = null, explicitPos = null) {
  const meta = WIDGET_META_MAP[type];
  if (!meta) return;
  const params = structuredClone({ ...meta.defaultParams, ...presetParams });

  const parentId = anchorNodeId || state.selectedId;
  const parentNode = state.nodes.find((n) => n.id === parentId);
  const parentMeta = parentNode ? WIDGET_META_MAP[parentNode.type] : null;

  let x = explicitPos?.x ?? 80;
  let y = explicitPos?.y ?? 140;
  if (!explicitPos && parentNode) {
    const existingChildren = state.edges.filter((e) => e.source === parentNode.id).length;
    x = parentNode.x + 265;
    y = parentNode.y + existingChildren * 115;
  }

  const newNode = { id: uid(type.slice(0, 4)), type, x, y, params };
  state.nodes.push(newNode);

  if (parentNode && parentMeta?.hasOut && meta.hasIn) {
    state.edges.push({ id: uid('e'), source: parentNode.id, target: newNode.id });
  }
  state.selectedId = newNode.id;
  runWorkflow();
}

function autoLayout() {
  const parents = Object.fromEntries(state.nodes.map((n) => [n.id, []]));
  for (const e of state.edges) {
    if (parents[e.target]) parents[e.target].push(e.source);
  }
  const depth = {};
  const calcDepth = (nid, seen = new Set()) => {
    if (depth[nid] !== undefined) return depth[nid];
    if (seen.has(nid)) return 0;
    seen.add(nid);
    const ps = parents[nid] || [];
    depth[nid] = ps.length ? Math.max(...ps.map((p) => calcDepth(p, seen))) + 1 : 0;
    return depth[nid];
  };
  state.nodes.forEach((n) => calcDepth(n.id));
  const cols = {};
  state.nodes.forEach((n) => {
    const d = depth[n.id] || 0;
    cols[d] = cols[d] || [];
    cols[d].push(n);
  });
  Object.entries(cols).forEach(([d, list]) => {
    list.forEach((n, idx) => {
      n.x = 50 + Number(d) * 265;
      n.y = 70 + idx * 120;
    });
  });
  canvas.setState(state.nodes, state.edges, state.results, state.selectedId);
  canvas.fitToView();
}

function renderToolbox(filter = '') {
  const container = document.getElementById('toolbox-groups');
  const q = filter.trim().toLowerCase();
  container.innerHTML = '';

  for (const grp of WIDGET_GROUPS) {
    const matched = grp.items.filter(
      (it) => !q || it.title.toLowerCase().includes(q) || it.shortDesc.toLowerCase().includes(q) || it.type.includes(q)
    );
    if (!matched.length) continue;

    const grpEl = document.createElement('div');
    grpEl.className = 'tb-group';
    grpEl.innerHTML = `<div class="tb-group-title">${grp.title}</div>`;

    for (const item of matched) {
      const el = document.createElement('div');
      el.className = 'tb-item';
      el.draggable = true;
      el.innerHTML = `
        <div class="tb-icon" style="background:${item.color}">${item.icon}</div>
        <div class="tb-info">
          <div class="tb-name">${item.title}</div>
          <div class="tb-desc">${item.shortDesc}</div>
        </div>
      `;
      el.addEventListener('dragstart', (e) => {
        e.dataTransfer.setData('text/widget-type', item.type);
      });
      el.addEventListener('click', () => {
        addNodeAndConnect(item.type);
      });
      grpEl.appendChild(el);
    }
    container.appendChild(grpEl);
  }
}

async function exportNotebook(previewOnly = false) {
  const includeOutputs = document.getElementById('chk-include-outputs').checked;
  const resp = await fetch('/api/export-ipynb', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      nodes: state.nodes,
      edges: state.edges,
      include_outputs: includeOutputs,
      notebook_title: 'Phân tích & Trực quan hóa Dữ liệu (BDTQDL Studio)',
    }),
  });
  if (!resp.ok) {
    showToast('Không thể biên dịch file .ipynb', true);
    return;
  }
  const data = await resp.json();
  const nb = data.notebook;

  if (previewOnly) {
    const modal = document.getElementById('nb-modal');
    document.getElementById('nb-modal-meta').textContent =
      `${data.active_node_count} widget hợp lệ → ${nb.cells.length} cells (${data.skipped_node_count} widget chưa nối dây đã được bỏ qua)`;
    const body = document.getElementById('nb-modal-body');
    body.innerHTML = nb.cells
      .map((cell, i) => {
        const src = (cell.source || []).join('');
        if (cell.cell_type === 'markdown') {
          return `<div class="nb-cell-card"><div class="nb-cell-tag">Cell ${i + 1} • Markdown</div><div style="font-weight:700;font-size:13.5px">${src.replaceAll('<', '&lt;')}</div></div>`;
        }
        return `
          <div class="nb-cell-card">
            <div class="nb-cell-tag">Cell ${i + 1} • Python Code ${cell.outputs?.length ? `(có ${cell.outputs.length} output)` : ''}</div>
            <div class="code-block-wrap"><pre><code>${src.replaceAll('<', '&lt;')}</code></pre></div>
          </div>
        `;
      })
      .join('');
    modal.hidden = false;
    return;
  }

  const blob = new Blob([JSON.stringify(nb, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = includeOutputs ? 'bdtqdl_workflow_with_outputs.ipynb' : 'bdtqdl_workflow_clean.ipynb';
  a.click();
  URL.revokeObjectURL(a.href);
  showToast(`Đã xuất .ipynb (${data.active_node_count} widget, bỏ qua ${data.skipped_node_count} khối rời)`);
}

function deleteNode(nid) {
  if (!nid) return;
  state.nodes = state.nodes.filter((n) => n.id !== nid);
  state.edges = state.edges.filter((e) => e.source !== nid && e.target !== nid);
  if (state.selectedId === nid) state.selectedId = state.nodes[0]?.id || null;
  runWorkflow();
}

function loadPreset(key) {
  const p = PRESETS[key];
  if (!p) return;
  state.nodes = structuredClone(p.nodes);
  state.edges = structuredClone(p.edges);
  state.selectedId = p.selectedId;
  runWorkflow().then(() => canvas.fitToView());
}

async function init() {
  canvas = new NodeCanvas({
    onSelectNode: (nid) => {
      state.selectedId = nid;
      canvas.setState(state.nodes, state.edges, state.results, state.selectedId);
      const node = state.nodes.find((n) => n.id === nid) || null;
      inspector.render(node, node ? state.results[nid] : null);
    },
    onDropNewWidget: (type, x, y) => {
      addNodeAndConnect(type, {}, null, { x, y });
    },
    onDeleteNode: deleteNode,
    onDeleteEdge: (eid) => {
      state.edges = state.edges.filter((e) => e.id !== eid);
      showToast('Đã ngắt dây nối');
      runWorkflow();
    },
    onConnectNodes: (srcId, dstId) => {
      const dstNode = state.nodes.find((n) => n.id === dstId);
      const dstMeta = dstNode ? WIDGET_META_MAP[dstNode.type] : null;
      if (!dstMeta?.hasIn) {
        showToast('Widget này không nhận đầu vào dữ liệu!', true);
        return;
      }
      if (wouldCreateCycle(srcId, dstId)) {
        showToast('Không thể nối vòng lặp (DAG)!', true);
        return;
      }
      state.edges = state.edges.filter((e) => e.target !== dstId);
      state.edges.push({ id: uid('e'), source: srcId, target: dstId });
      state.selectedId = dstId;
      runWorkflow();
    },
  });

  inspector = new InspectorPanel({
    onParamChange: (nid, key, val) => {
      const node = state.nodes.find((n) => n.id === nid);
      if (!node) return;
      node.params = { ...(node.params || {}), [key]: val };
      if (node.type === 'data_source' && (key === 'sample_id' || key === 'source_type')) {
        delete node.params.target_col;
        node.params.scale_overrides = {};
        if (key === 'sample_id') {
          const meta = inspector.samples.find((s) => s.id === val);
          if (meta) {
            node.params.sep_mode = meta.default_sep || 'auto';
            node.params.has_header = meta.default_has_header !== false;
            node.params.col_names = meta.default_col_names || '';
          }
        } else if (key === 'source_type' && val === 'upload') {
          node.params.sep_mode = 'auto';
          node.params.has_header = true;
          node.params.col_names = '';
        }
      }
      runWorkflow();
    },
    onUploadFile: async (nid, file) => {
      const fd = new FormData();
      fd.append('file', file);
      const resp = await fetch('/api/upload', { method: 'POST', body: fd });
      if (!resp.ok) {
        showToast('Lỗi tải file lên server!', true);
        return;
      }
      const res = await resp.json();
      const node = state.nodes.find((n) => n.id === nid);
      if (node) {
        node.params = { ...node.params, source_type: 'upload', upload_filename: res.upload_filename };
        delete node.params.target_col;
        node.params.scale_overrides = {};
        showToast(`Đã tải lên: ${res.upload_filename}`);
        runWorkflow();
      }
    },
    onSpawnQuickAction: (fromNodeId, widgetType, presetParams) => {
      addNodeAndConnect(widgetType, presetParams, fromNodeId, null);
      showToast(`Đã tạo & nối Widget: ${WIDGET_META_MAP[widgetType]?.title || widgetType}`);
    },
  });

  const samplesResp = await fetch('/api/samples');
  const samplesData = await samplesResp.json();
  inspector.setSamples(samplesData.samples || []);

  renderToolbox();
  document.getElementById('toolbox-filter').addEventListener('input', (e) => renderToolbox(e.target.value));
  document.getElementById('btn-load-preset').addEventListener('click', () => loadPreset(document.getElementById('preset-select').value));
  document.getElementById('btn-auto-layout').addEventListener('click', autoLayout);
  document.getElementById('btn-preview-nb').addEventListener('click', () => exportNotebook(true));
  document.getElementById('btn-export-ipynb').addEventListener('click', () => exportNotebook(false));
  document.getElementById('btn-modal-download').addEventListener('click', () => exportNotebook(false));
  document.getElementById('btn-modal-close').addEventListener('click', () => { document.getElementById('nb-modal').hidden = true; });

  document.getElementById('btn-save-flow').addEventListener('click', () => {
    const blob = new Blob([JSON.stringify({ nodes: state.nodes, edges: state.edges }, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'bdtqdl_workflow.json';
    a.click();
    URL.revokeObjectURL(a.href);
  });

  document.getElementById('input-load-flow').addEventListener('change', async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      state.nodes = parsed.nodes || [];
      state.edges = parsed.edges || [];
      state.selectedId = state.nodes[0]?.id || null;
      runWorkflow();
      showToast('Đã nạp sơ đồ luồng!');
    } catch {
      showToast('File JSON sơ đồ không hợp lệ!', true);
    }
    e.target.value = '';
  });

  // Resizable & Expandable Right Panel
  const inspEl = document.getElementById('inspector');
  const resizer = document.getElementById('panel-resizer');
  let resizing = false;
  resizer.addEventListener('mousedown', () => { resizing = true; });
  window.addEventListener('mousemove', (e) => {
    if (!resizing) return;
    inspEl.classList.remove('expanded');
    const newW = Math.min(window.innerWidth * 0.82, Math.max(340, window.innerWidth - e.clientX));
    inspEl.style.width = `${newW}px`;
  });
  window.addEventListener('mouseup', () => {
    if (resizing && window.Plotly && document.getElementById('plotly-live')) {
      window.Plotly.Plots.resize('plotly-live');
    }
    resizing = false;
  });

  const btnExpand = document.getElementById('btn-toggle-expand');
  btnExpand.addEventListener('click', () => {
    inspEl.classList.toggle('expanded');
    btnExpand.textContent = inspEl.classList.contains('expanded') ? '⤡ Thu gọn' : '⤢ Phóng to';
    setTimeout(() => {
      if (window.Plotly && document.getElementById('plotly-live')) {
        window.Plotly.Plots.resize('plotly-live');
      }
    }, 60);
  });

  window.addEventListener('keydown', (e) => {
    if (e.key !== 'Delete' && e.key !== 'Backspace') return;
    const tag = document.activeElement?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || document.activeElement?.isContentEditable) return;
    const modal = document.getElementById('nb-modal');
    if (modal && !modal.hidden) return;
    if (state.selectedId) {
      e.preventDefault();
      deleteNode(state.selectedId);
    }
  });

  loadPreset('titanic_audit');
}

init();
