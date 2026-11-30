import { WIDGET_META_MAP } from './widgets_meta.js?v=8';

const SCALE_OPTIONS = [
  ['nominal', 'Định danh (Nominal)'],
  ['ordinal', 'Thứ hạng (Ordinal)'],
  ['numerical_discrete', 'Định lượng rời rạc'],
  ['numerical_continuous', 'Định lượng liên tục'],
  ['datetime', 'Thời gian'],
  ['id_index', 'Chỉ số / ID'],
  ['empty', 'Rỗng'],
];

function esc(str) {
  return String(str ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function renderDataTable(preview, maxCols = 14) {
  if (!preview || !preview.columns?.length) return '';
  const cols = preview.columns.slice(0, maxCols);
  const rows = preview.rows || [];
  return `
    <div class="table-wrap">
      <table class="data-table">
        <thead><tr>${cols.map((c) => `<th>${esc(c)}</th>`).join('')}</tr></thead>
        <tbody>
          ${rows.map((r) => `<tr>${cols.map((_, i) => `<td>${esc(r[i] ?? '')}</td>`).join('')}</tr>`).join('')}
        </tbody>
      </table>
    </div>
  `;
}

export class InspectorPanel {
  constructor(callbacks) {
    this.callbacks = callbacks;
    this.elBadge = document.getElementById('insp-badge');
    this.elTitle = document.getElementById('insp-title');
    this.elSubtitle = document.getElementById('insp-subtitle');
    this.elParams = document.getElementById('insp-params');
    this.elWarnings = document.getElementById('insp-warnings');
    this.elOutput = document.getElementById('insp-output');
    this.elCodeView = document.getElementById('insp-code-view');
    this.samples = [];
    this._pickerCollapsed = false;

    document.querySelectorAll('.tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        const tab = btn.dataset.tab;
        document.getElementById('tab-config-result').hidden = tab !== 'config-result';
        document.getElementById('tab-code-cell').hidden = tab !== 'code-cell';
      });
    });
  }

  setSamples(samples) {
    this.samples = samples || [];
  }

  render(node, nodeResult) {
    if (!node) {
      this.elBadge.textContent = 'BDTQDL';
      this.elTitle.textContent = 'Chọn một Widget';
      this.elSubtitle.textContent = 'Bấm vào khối trên sơ đồ để cấu hình & xem kết quả';
      this.elParams.innerHTML = '<div style="font-size:12.5px;color:#64748b">Chưa chọn widget nào.</div>';
      this.elWarnings.innerHTML = '';
      this.elOutput.innerHTML = '';
      this.elCodeView.innerHTML = '';
      return;
    }

    const meta = WIDGET_META_MAP[node.type] || { title: node.type, chapter: 'BDTQDL', shortDesc: '' };
    this.elBadge.textContent = meta.chapter;
    this.elTitle.textContent = meta.title;
    this.elSubtitle.textContent = nodeResult?.subtitle || meta.shortDesc;

    this._renderParamsForm(node, nodeResult);
    this._renderWarnings(nodeResult);
    this._renderOutput(node, nodeResult);
    this._renderCodeTab(nodeResult);
  }

  _renderParamsForm(node, nodeResult) {
    const p = node.params || {};
    const rp = nodeResult?.resolved_params || {};
    const allCols = nodeResult?.available_columns || [];
    const colProfiles = nodeResult?.column_profiles || [];
    const numCols = colProfiles.filter((c) => c.scale === 'numerical_continuous' || c.scale === 'numerical_discrete').map((c) => c.name);
    const catCols = colProfiles.filter((c) => c.scale === 'nominal' || c.scale === 'ordinal').map((c) => c.name);
    const usableCols = colProfiles.filter((c) => c.scale !== 'empty').map((c) => c.name);
    const colOpts = (list, current, includeEmpty = false, emptyLabel = '-- Không chọn --') => {
      const opts = includeEmpty ? [`<option value="">${emptyLabel}</option>`] : [];
      for (const c of list) {
        opts.push(`<option value="${esc(c)}" ${c === current ? 'selected' : ''}>${esc(c)}</option>`);
      }
      return opts.join('');
    };

    const multiPills = (name, pool, selectedList) => {
      const selSet = new Set(selectedList || []);
      return `
        <div class="multi-pills" data-multi-key="${name}">
          ${pool.length ? pool.map((c) => `<span class="col-pill ${selSet.has(c) ? 'active' : ''}" data-col="${esc(c)}">${esc(c)}</span>`).join('') : '<span style="font-size:11.5px;color:#94a3b8">Chưa có cột phù hợp</span>'}
        </div>
      `;
    };

    const axisLabelsFields = (params) => `
      <div class="form-field">
        <label>Tiêu đề biểu đồ (Title)</label>
        <input type="text" data-param="title" value="${esc(params.title || '')}" placeholder="Tự động nếu để trống" />
      </div>
      <div class="form-field">
        <label>Chú thích (Legend)</label>
        <label class="checkbox-row">
          <input type="checkbox" data-param="show_legend" ${params.show_legend !== false ? 'checked' : ''} />
          <span>Hiển thị Legend</span>
        </label>
      </div>
      <div class="form-field">
        <label>Nhãn trục X (xlabel)</label>
        <input type="text" data-param="xlabel" value="${esc(params.xlabel || '')}" placeholder="Mặc định" />
      </div>
      <div class="form-field">
        <label>Nhãn trục Y (ylabel)</label>
        <input type="text" data-param="ylabel" value="${esc(params.ylabel || '')}" placeholder="Mặc định" />
      </div>
    `;

    const buildCategorizedPicker = (labelTitle, currentType, groupsSpec, hintBanner, paramKey = 'chart_type', badgeLabel = '★ Phù hợp') => {
      const allItems = groupsSpec.flatMap((g) => g.items);
      const currentItem = allItems.find((it) => it.id === currentType) || allItems[0];
      return `
        <div class="form-field full">
          <label>${labelTitle}</label>
          <div class="chart-picker-wrap">
            <div class="chart-picker-head">
              <span class="chart-picker-current">Đang chọn: <b>${esc(currentItem?.label || currentType)}</b>${currentItem?.fit ? ` <span class="fit-badge">${esc(badgeLabel)}</span>` : ''}</span>
              <button type="button" id="btn-toggle-picker" class="chart-picker-toggle">${this._pickerCollapsed ? 'Đổi loại ▾' : 'Thu gọn ▲'}</button>
            </div>
            <div class="chart-picker-body" ${this._pickerCollapsed ? 'hidden' : ''}>
              ${hintBanner ? `<div class="data-fit-banner">💡 <b>Gợi ý từ dữ liệu:</b> ${esc(hintBanner)}</div>` : ''}
              ${groupsSpec.map((g) => `
                <div class="chart-cat-group">
                  <div class="chart-cat-title">${esc(g.title)}</div>
                  <div class="chart-card-grid">
                    ${g.items.map((it) => `
                      <button type="button" class="chart-card ${it.id === currentType ? 'active' : ''}" data-chart-pick="${esc(it.id)}" data-pick-key="${esc(paramKey)}">
                        <div class="chart-card-top">
                          <span class="chart-card-name">${esc(it.label)}</span>
                          ${it.fit ? `<span class="fit-badge">${esc(badgeLabel)}</span>` : ''}
                        </div>
                        <div class="chart-card-desc">${esc(it.desc)}</div>
                      </button>
                    `).join('')}
                  </div>
                </div>
              `).join('')}
            </div>
          </div>
        </div>
      `;
    };

    let html = '<div class="form-grid">';

    if (node.type === 'data_source') {
      const colsFromProfile = nodeResult?.ui?.profile?.columns || [];
      const curTarget = p.target_col ?? nodeResult?.ui?.profile?.target_col ?? '';
      const hasHeader = p.has_header !== false;
      html += `
        <div class="form-field">
          <label>Nguồn dữ liệu</label>
          <select data-param="source_type">
            <option value="sample" ${p.source_type !== 'upload' ? 'selected' : ''}>Bộ dữ liệu mẫu môn học</option>
            <option value="upload" ${p.source_type === 'upload' ? 'selected' : ''}>Tải file từ máy (.csv / .txt / .xlsx)</option>
          </select>
        </div>
        ${p.source_type === 'upload' ? `
          <div class="form-field">
            <label>Chọn file CSV / TXT / Excel</label>
            <input type="file" id="inp-upload-file" accept=".csv,.tsv,.txt,.xlsx,.xls" />
          </div>
        ` : `
          <div class="form-field">
            <label>Bộ dữ liệu thực hành</label>
            <select data-param="sample_id">
              ${this.samples.map((s) => `<option value="${s.id}" ${p.sample_id === s.id ? 'selected' : ''}>${esc(s.name)} (${s.chapter_hint})</option>`).join('')}
            </select>
          </div>
        `}
        <div class="form-field">
          <label>Dấu phân cách (CSV / TXT)</label>
          <select data-param="sep_mode">
            <option value="auto" ${(p.sep_mode || 'auto') === 'auto' ? 'selected' : ''}>Tự động nhận diện</option>
            <option value="comma" ${p.sep_mode === 'comma' ? 'selected' : ''}>Dấu phẩy (,)</option>
            <option value="tab" ${p.sep_mode === 'tab' ? 'selected' : ''}>Tab (\\t)</option>
            <option value="semicolon" ${p.sep_mode === 'semicolon' ? 'selected' : ''}>Chấm phẩy (;)</option>
            <option value="whitespace" ${p.sep_mode === 'whitespace' ? 'selected' : ''}>Khoảng trắng / xuống dòng</option>
          </select>
        </div>
        <div class="form-field">
          <label>Biến mục tiêu (Target)</label>
          <select data-param="target_col">
            ${colOpts(colsFromProfile.filter((c) => c.scale !== 'empty').map((c) => c.name), curTarget, true, '-- Không chỉ định --')}
          </select>
        </div>
        <div class="form-field full">
          <div style="display:flex;gap:14px;flex-wrap:wrap">
            <label class="checkbox-row">
              <input type="checkbox" data-param="has_header" ${hasHeader ? 'checked' : ''} />
              <span>File có dòng tiêu đề (Header)</span>
            </label>
            <label class="checkbox-row">
              <input type="checkbox" data-param="auto_strip_empty" ${p.auto_strip_empty ? 'checked' : ''} />
              <span>Bỏ cột Unnamed rỗng khi đọc</span>
            </label>
          </div>
        </div>
        ${!hasHeader ? `
          <div class="form-field full">
            <label>Tên cột (khi không có Header, cách nhau bằng dấu phẩy)</label>
            <input type="text" data-param="col_names" value="${esc(p.col_names || '')}" placeholder="vd: so_xe hoặc col1, col2" />
          </div>
        ` : ''}
      `;
    } else if (node.type === 'data_audit') {
      html += `<div class="form-field full" style="font-size:12px;color:#475569">Tự động quét lỗi cấu trúc, chất lượng EDA (Ch4.1), thiết kế biểu đồ (Ch2–3) và không gian cao chiều (Ch5). Bấm nút gợi ý bên dưới để tự thả &amp; nối dây Widget.</div>`;
    } else if (node.type === 'error_viz') {
      const etype = p.error_type || 'overview';
      const outMode = p.output_mode || 'both';
      const missCnt = colProfiles.filter((c) => (c.n_missing || 0) > 0).length;
      const outCnt = colProfiles.filter((c) => (c.outlier_count || 0) > 0).length;
      const skewCnt = colProfiles.filter((c) => c.skew != null && Math.abs(c.skew) >= 1.0).length;
      const badStructCnt = colProfiles.filter((c) => c.scale === 'empty' || c.scale === 'id_index').length;
      const hasCatTarget = catCols.length > 0;
      const errHint = colProfiles.length
        ? `Phát hiện sơ bộ: ${missCnt} cột thiếu dữ liệu, ${outCnt} cột có ngoại lai IQR, ${skewCnt} cột lệch mạnh, ${badStructCnt} cột thừa/ID.`
        : 'Kết nối nguồn dữ liệu để tự động nhận diện loại lỗi.';
      const errGroups = [
        {
          title: '1. Tổng quan chất lượng',
          items: [
            { id: 'overview', label: 'Tổng hợp chất lượng', desc: 'Quét nhanh Missing, Trùng lặp, Ngoại lai, Độ lệch cùng lúc', fit: missCnt > 0 || outCnt > 0 || skewCnt > 0 },
          ],
        },
        {
          title: '2. Kiểm tra chi tiết từng loại lỗi (Ch4.1)',
          items: [
            { id: 'missing', label: 'Dữ liệu thiếu (Missing)', desc: 'Bảng % thiếu, Bar tỷ lệ & Heatmap vị trí ô thiếu', fit: missCnt > 0 },
            { id: 'outliers', label: 'Ngoại lai (Outliers)', desc: 'Ngưỡng IQR / 3-Sigma, Boxplot hoặc Scatter tô đỏ điểm lỗi', fit: outCnt > 0 },
            { id: 'imbalance', label: 'Mất cân bằng lớp', desc: 'Tần suất %, tỷ lệ Max/Min & đường cân bằng đều', fit: hasCatTarget },
            { id: 'duplicates', label: 'Trùng lặp, cột thừa', desc: 'Phân loại dòng sạch/thiếu/trùng & danh sách cột Unnamed/ID', fit: badStructCnt > 0 },
            { id: 'skewness', label: 'Độ lệch (Skewness)', desc: 'Mean vs Median & Bar ngang hệ số lệch kèm ngưỡng ±1.0', fit: skewCnt > 0 },
          ],
        },
      ];
      html += `
        <div class="form-field full">
          <label>Chế độ hiển thị &amp; xuất code (.ipynb)</label>
          <div class="mode-switch">
            <button type="button" class="mode-btn ${outMode === 'table' ? 'active' : ''}" data-mode-val="table">📋 Chỉ xuất Bảng</button>
            <button type="button" class="mode-btn ${outMode === 'chart' ? 'active' : ''}" data-mode-val="chart">📊 Chỉ xuất Biểu đồ</button>
            <button type="button" class="mode-btn ${outMode === 'both' ? 'active' : ''}" data-mode-val="both">📋+📊 Bảng kèm Biểu đồ</button>
          </div>
        </div>
        ${buildCategorizedPicker('Loại lỗi dữ liệu cần kiểm tra', etype, errGroups, errHint, 'error_type', '★ Nên kiểm tra')}
        ${etype === 'outliers' ? `
          <div class="form-field">
            <label>Quy tắc phát hiện</label>
            <select data-param="outlier_rule">
              <option value="iqr" ${(p.outlier_rule || 'iqr') === 'iqr' ? 'selected' : ''}>Tukey IQR [Q1 - k·IQR, Q3 + k·IQR]</option>
              <option value="3sigma" ${p.outlier_rule === '3sigma' ? 'selected' : ''}>Quy tắc 3-Sigma [Mean ± k·Std]</option>
            </select>
          </div>
          <div class="form-field">
            <label>${p.outlier_rule === '3sigma' ? 'Hệ số k (Sigma)' : 'Hệ số k (IQR)'}</label>
            <input type="number" min="1" max="5" step="0.5" data-param="${p.outlier_rule === '3sigma' ? 'sigma_k' : 'iqr_factor'}" value="${p.outlier_rule === '3sigma' ? (p.sigma_k ?? 3.0) : (p.iqr_factor ?? 1.5)}" />
          </div>
          ${outMode !== 'table' ? `
            <div class="form-field">
              <label>Kiểu biểu đồ ngoại lai</label>
              <select data-param="outlier_chart_style">
                <option value="boxplot" ${(p.outlier_chart_style || 'boxplot') === 'boxplot' ? 'selected' : ''}>Boxplot (đánh dấu ngưỡng)</option>
                <option value="scatter" ${p.outlier_chart_style === 'scatter' ? 'selected' : ''}>Scatterplot (tô đỏ điểm lỗi)</option>
              </select>
            </div>
          ` : ''}
          <div class="form-field full">
            <label>Cột số kiểm tra (để trống = tự ưu tiên cột có ngoại lai)</label>
            ${multiPills('columns', numCols, p.columns)}
          </div>
        ` : ''}
        ${etype === 'imbalance' ? `
          <div class="form-field">
            <label>Biến nhãn / phân loại cần kiểm tra</label>
            <select data-param="target_col">${colOpts(catCols, p.target_col || '', true, '-- Tự chọn cột Target --')}</select>
          </div>
        ` : ''}
        ${etype === 'skewness' ? `
          <div class="form-field full">
            <label>Cột số cần kiểm tra độ lệch (để trống = tất cả cột số chính)</label>
            ${multiPills('columns', numCols, p.columns)}
          </div>
        ` : ''}
        ${outMode !== 'table' ? `
          <div class="form-field">
            <label>Tiêu đề biểu đồ (tùy chọn)</label>
            <input type="text" data-param="title" value="${esc(p.title || '')}" placeholder="Tự động nếu để trống" />
          </div>
        ` : ''}
      `;
    } else if (node.type === 'filter_compute') {
      html += `
        <div class="form-field">
          <label>Lọc theo cột</label>
          <select data-param="filter_col">${colOpts(usableCols, p.filter_col || '', true, '-- Không lọc --')}</select>
        </div>
        <div class="form-field">
          <label>Điều kiện lọc</label>
          <select data-param="filter_op">
            <option value="none" ${(p.filter_op || 'none') === 'none' ? 'selected' : ''}>Không lọc</option>
            <option value="==" ${p.filter_op === '==' ? 'selected' : ''}>Bằng (==)</option>
            <option value="!=" ${p.filter_op === '!=' ? 'selected' : ''}>Khác (!=)</option>
            <option value=">" ${p.filter_op === '>' ? 'selected' : ''}>Lớn hơn (&gt;)</option>
            <option value=">=" ${p.filter_op === '>=' ? 'selected' : ''}>Lớn hơn hoặc bằng (&gt;=)</option>
            <option value="<" ${p.filter_op === '<' ? 'selected' : ''}>Nhỏ hơn (&lt;)</option>
            <option value="<=" ${p.filter_op === '<=' ? 'selected' : ''}>Nhỏ hơn hoặc bằng (&lt;=)</option>
            <option value="between" ${p.filter_op === 'between' ? 'selected' : ''}>Trong khoảng [v1, v2]</option>
          </select>
        </div>
        <div class="form-field">
          <label>Giá trị lọc (v1)</label>
          <input type="text" data-param="filter_val" value="${esc(p.filter_val || '')}" placeholder="vd: 2026 hoặc Vietnam" />
        </div>
        ${p.filter_op === 'between' ? `
          <div class="form-field">
            <label>Giá trị chặn trên (v2)</label>
            <input type="text" data-param="filter_val2" value="${esc(p.filter_val2 || '')}" placeholder="vd: 2100" />
          </div>
        ` : '<div></div>'}
        <div class="form-field">
          <label>Tính cột mới từ cột số</label>
          <select data-param="source_col">${colOpts(numCols, p.source_col || '', true, '-- Không tính --')}</select>
        </div>
        <div class="form-field">
          <label>Phép toán &amp; Hằng số (đổi đơn vị)</label>
          <div style="display:flex;gap:6px">
            <select data-param="math_op" style="flex:1">
              <option value="none" ${(p.math_op || 'none') === 'none' ? 'selected' : ''}>Không</option>
              <option value="mul" ${p.math_op === 'mul' ? 'selected' : ''}>Nhân (*)</option>
              <option value="div" ${p.math_op === 'div' ? 'selected' : ''}>Chia (/)</option>
              <option value="add" ${p.math_op === 'add' ? 'selected' : ''}>Cộng (+)</option>
              <option value="sub" ${p.math_op === 'sub' ? 'selected' : ''}>Trừ (-)</option>
            </select>
            <input type="number" step="any" data-param="math_const" value="${p.math_const ?? 1}" style="width:82px" />
          </div>
        </div>
        <div class="form-field">
          <label>Tên cột mới</label>
          <input type="text" data-param="new_col_name" value="${esc(p.new_col_name || '')}" placeholder="vd: speed_ms" />
        </div>
        <div class="form-field">
          <label>Tính nhanh (bài toán vận tốc/quãng đường)</label>
          <select data-param="calc_mode">
            <option value="none" ${(p.calc_mode || 'none') === 'none' ? 'selected' : ''}>Tắt</option>
            <option value="travel_time_km" ${p.calc_mode === 'travel_time_km' ? 'selected' : ''}>Tính thời gian đi (km)</option>
          </select>
        </div>
        ${p.calc_mode === 'travel_time_km' ? `
          <div class="form-field">
            <label>Cột vận tốc &amp; Đơn vị</label>
            <div style="display:flex;gap:6px">
              <select data-param="speed_col" style="flex:1">${colOpts(numCols, p.speed_col || '', true, '-- Tự chọn --')}</select>
              <select data-param="speed_unit" style="width:85px">
                <option value="knot" ${p.speed_unit === 'knot' ? 'selected' : ''}>knot</option>
                <option value="m/s" ${p.speed_unit === 'm/s' ? 'selected' : ''}>m/s</option>
                <option value="km/h" ${p.speed_unit === 'km/h' ? 'selected' : ''}>km/h</option>
              </select>
            </div>
          </div>
          <div class="form-field">
            <label>Quãng đường (km)</label>
            <input type="number" step="any" data-param="distance_km" value="${p.distance_km ?? 9300}" />
          </div>
        ` : ''}
      `;
    } else if (node.type === 'desc_stats') {
      html += `
        <div class="form-field full">
          <label>Chọn các cột định lượng cần thống kê &amp; kiểm tra độ lệch (để trống = tất cả cột số)</label>
          ${multiPills('columns', numCols, p.columns)}
        </div>
      `;
    } else if (node.type === 'clean_missing') {
      html += `
        <div class="form-field">
          <label>Chiến lược xử lý Missing</label>
          <select data-param="missing_strategy">
            <option value="none" ${p.missing_strategy === 'none' ? 'selected' : ''}>Giữ nguyên Missing</option>
            <option value="impute_median_mode" ${p.missing_strategy === 'impute_median_mode' ? 'selected' : ''}>Điền Median (số) / Mode (chữ)</option>
            <option value="impute_mean_mode" ${p.missing_strategy === 'impute_mean_mode' ? 'selected' : ''}>Điền Mean (số) / Mode (chữ)</option>
            <option value="drop_rows" ${p.missing_strategy === 'drop_rows' ? 'selected' : ''}>Xóa các dòng có Missing</option>
            <option value="fill_constant" ${p.missing_strategy === 'fill_constant' ? 'selected' : ''}>Điền hằng số (0 / Unknown)</option>
          </select>
        </div>
        <div class="form-field">
          <label>Xóa cột thiếu từ (% trở lên)</label>
          <input type="number" min="10" max="100" step="5" data-param="high_missing_thresh" value="${p.high_missing_thresh ?? 50}" />
        </div>
        <div class="form-field full">
          <div style="display:flex;gap:14px;flex-wrap:wrap">
            <label class="checkbox-row"><input type="checkbox" data-param="drop_empty_unnamed" ${p.drop_empty_unnamed !== false ? 'checked' : ''} /><span>Xóa cột Unnamed rỗng</span></label>
            <label class="checkbox-row"><input type="checkbox" data-param="drop_id_cols" ${p.drop_id_cols !== false ? 'checked' : ''} /><span>Xóa cột chỉ số ID</span></label>
            <label class="checkbox-row"><input type="checkbox" data-param="drop_duplicates" ${p.drop_duplicates ? 'checked' : ''} /><span>Xóa dòng trùng lặp</span></label>
          </div>
        </div>
        <div class="form-field full">
          <label>Xóa thêm cột chỉ định (vd: cột trùng thông tin alive, class...)</label>
          ${multiPills('drop_cols', usableCols, p.drop_cols)}
        </div>
      `;
    } else if (node.type === 'outlier_handler') {
      const isSigma = (p.method || '').endsWith('3sigma');
      html += `
        <div class="form-field">
          <label>Quy tắc &amp; Hành động ngoại lai</label>
          <select data-param="method">
            <option value="detect_3sigma" ${p.method === 'detect_3sigma' ? 'selected' : ''}>Chỉ phát hiện &amp; liệt kê (3-Sigma)</option>
            <option value="clip_3sigma" ${p.method === 'clip_3sigma' ? 'selected' : ''}>Cắt ngưỡng 3-Sigma (Clip)</option>
            <option value="remove_3sigma" ${p.method === 'remove_3sigma' ? 'selected' : ''}>Loại bỏ dòng ngoài 3-Sigma</option>
            <option value="detect_iqr" ${p.method === 'detect_iqr' ? 'selected' : ''}>Chỉ phát hiện &amp; liệt kê (IQR)</option>
            <option value="clip_iqr" ${p.method === 'clip_iqr' ? 'selected' : ''}>Cắt ngưỡng về rào IQR (Clip)</option>
            <option value="remove_iqr" ${p.method === 'remove_iqr' ? 'selected' : ''}>Loại bỏ dòng ngoại lai IQR</option>
          </select>
        </div>
        <div class="form-field">
          <label>${isSigma ? 'Hệ số Sigma (mặc định 3.0)' : 'Hệ số IQR (mặc định 1.5)'}</label>
          ${isSigma
            ? `<input type="number" min="1" max="5" step="0.5" data-param="sigma_k" value="${p.sigma_k ?? 3.0}" />`
            : `<input type="number" min="0.5" max="5" step="0.5" data-param="iqr_factor" value="${p.iqr_factor ?? 1.5}" />`
          }
        </div>
        <div class="form-field full">
          <label>Các cột định lượng áp dụng</label>
          ${multiPills('columns', numCols, p.columns)}
        </div>
      `;
    } else if (node.type === 'transform_scale') {
      html += `
        <div class="form-field">
          <label>Chuẩn hóa (Scaling)</label>
          <select data-param="scale_method">
            <option value="none" ${p.scale_method === 'none' ? 'selected' : ''}>Không chuẩn hóa</option>
            <option value="standard" ${p.scale_method === 'standard' ? 'selected' : ''}>StandardScaler (Z-score)</option>
            <option value="minmax" ${p.scale_method === 'minmax' ? 'selected' : ''}>MinMaxScaler [0, 1]</option>
          </select>
        </div>
        <div class="form-field">
          <label>Chia giỏ Binning cho cột (Ch4.1)</label>
          <select data-param="bin_col">${colOpts(numCols, p.bin_col || '', true, '-- Không chia giỏ --')}</select>
        </div>
        <div class="form-field">
          <label>Kiểu Binning &amp; số giỏ</label>
          <div style="display:flex;gap:6px">
            <select data-param="bin_method" style="flex:1">
              <option value="equal_width" ${p.bin_method !== 'quantile' ? 'selected' : ''}>Đều khoảng (cut)</option>
              <option value="quantile" ${p.bin_method === 'quantile' ? 'selected' : ''}>Phân vị (qcut)</option>
            </select>
            <input type="number" min="2" max="20" data-param="n_bins" value="${p.n_bins ?? 5}" style="width:65px" />
          </div>
        </div>
        <div class="form-field">
          <label>Biến đổi Log1p (giảm lệch phải)</label>
          ${multiPills('log_cols', numCols, p.log_cols)}
        </div>
        <div class="form-field full">
          <label>Các cột cần chuẩn hóa (để trống = toàn bộ cột số trừ Target)</label>
          ${multiPills('scale_cols', numCols, p.scale_cols)}
        </div>
      `;
    } else if (node.type === 'chart_advisor') {
      html += `
        <div class="form-field full">
          <label>Chọn 1 hoặc nhiều cột để Gợi ý biểu đồ chuẩn Ch2–Ch4</label>
          ${multiPills('selected_cols', usableCols, p.selected_cols)}
        </div>
      `;
    } else if (node.type === 'dist_chart') {
      const ctype = p.chart_type || 'histogram';
      const xColName = p.x_col || numCols[0] || '';
      const xp = colProfiles.find((c) => c.name === xColName) || {};
      const nValid = xp.n_valid || 0;
      const absSkew = xp.skew != null ? Math.abs(xp.skew) : 0;
      const outliers = xp.outlier_count || 0;
      const isMulti = Boolean(xp.is_multimodal);
      const hasGroup = Boolean(p.group_col);
      const ridgeCatOk = catCols.some((cn) => {
        const cp = colProfiles.find((x) => x.name === cn);
        return cp && cp.n_unique >= 2 && cp.n_unique <= 8;
      });
      const distHint = xColName
        ? `Cột "${xColName}" có ${nValid} dòng${xp.skew != null ? `, skew ${xp.skew}` : ''}${outliers > 0 ? `, ${outliers} outlier (IQR)` : ', ít/không có outlier'}${isMulti ? ', có dấu hiệu đa đỉnh' : ''}.`
        : 'Kết nối dữ liệu đầu vào để xem gợi ý theo phân phối.';
      const distGroups = [
        {
          title: 'Biểu đồ chính (Nhóm 3. Phân phối)',
          items: [
            { id: 'histogram', label: 'Histogram', desc: 'Chia bins xem dữ liệu tập trung & độ lệch', fit: nValid >= 30 && absSkew <= 1.2 && !isMulti && !hasGroup },
            { id: 'kde', label: 'Density plot', desc: 'Đường mật độ mượt, thấy rõ nhiều đỉnh', fit: nValid >= 50 && (isMulti || hasGroup) },
            { id: 'boxplot', label: 'Boxplot', desc: 'Trung vị, IQR và phát hiện ngoại lai', fit: outliers > 0 || hasGroup },
            { id: 'violin', label: 'Violin plot', desc: 'Boxplot + mật độ, thấy cấu trúc đa đỉnh', fit: nValid >= 40 && (isMulti || hasGroup) },
            { id: 'strip', label: 'Strip chart', desc: 'Từng điểm thô, hợp mẫu nhỏ tránh che giấu', fit: nValid > 0 && nValid <= 80 },
            { id: 'violin_strip', label: 'Sina plot', desc: 'Violin + Strip kết hợp mật độ & điểm thực', fit: nValid > 0 && nValid <= 250 && (hasGroup || isMulti) },
            { id: 'ridgeline', label: 'Ridgeline plot', desc: 'Xếp lớp mật độ theo từng nhóm phân loại', fit: ridgeCatOk && nValid >= 40 },
          ],
        },
        {
          title: 'Mở rộng phân tích (Bins / Outlier / Chuẩn tắc)',
          items: [
            { id: 'multi_bins_hist', label: 'Multi-bins histogram', desc: 'So sánh 3 mức độ chia bins cùng lúc', fit: nValid >= 40 },
            { id: 'multi_boxplot', label: 'Multi-column boxplot', desc: 'Quét ngoại lai đồng loạt nhiều biến số', fit: numCols.length >= 3 },
            { id: 'ecdf', label: 'ECDF plot', desc: 'Phân phối tích lũy, không phụ thuộc bins', fit: nValid >= 30 && absSkew >= 1 },
            { id: 'qq', label: 'Q-Q plot', desc: 'Kiểm định biến có theo phân phối chuẩn không', fit: nValid >= 20 && absSkew < 1.5 },
          ],
        },
      ];
      const hideX = ctype === 'multi_boxplot';
      const hideGroup = ctype === 'multi_boxplot' || ctype === 'multi_bins_hist' || ctype === 'qq';
      html += `
        ${buildCategorizedPicker('Nhóm 3. Phân phối (Distribution) — Tập trung, phân tán, ngoại lai & đa đỉnh', ctype, distGroups, distHint)}
        ${hideX ? '' : `
          <div class="form-field">
            <label>Biến định lượng (X)</label>
            <select data-param="x_col">${colOpts(numCols, xColName)}</select>
          </div>
        `}
        ${hideGroup ? '' : `
          <div class="form-field">
            <label>${ctype === 'ridgeline' ? 'Cột phân tầng (Ridgeline Group)' : 'Phân nhóm (Group / Hue)'}</label>
            <select data-param="group_col">${colOpts(catCols, p.group_col || '', true)}</select>
          </div>
        `}
        ${ctype === 'multi_bins_hist' ? `
          <div class="form-field">
            <label>Danh sách số cột (Bins, vd: 5, 10, 20)</label>
            <input type="text" data-param="bins_list" value="${esc(p.bins_list || '5, 10, 20')}" />
          </div>
        ` : ''}
        ${ctype === 'histogram' ? `
          <div class="form-field">
            <label>Số khoảng (Bins)</label>
            <input type="number" min="3" max="60" data-param="bins" value="${p.bins ?? 15}" />
          </div>
        ` : ''}
        ${ctype === 'multi_boxplot' ? `
          <div class="form-field full">
            <label>Các cột cần quét Boxplot (để trống = tự lọc cột số chính)</label>
            ${multiPills('multi_cols', numCols, p.multi_cols)}
          </div>
        ` : ''}
        <div class="form-field full">
          <div style="display:flex;gap:14px;flex-wrap:wrap">
            <label class="checkbox-row"><input type="checkbox" data-param="log_scale" ${p.log_scale ? 'checked' : ''} /><span>Thang đo Log</span></label>
            <label class="checkbox-row"><input type="checkbox" data-param="limit_colors" ${p.limit_colors !== false ? 'checked' : ''} /><span>Giới hạn ≤ 5 màu (Ch3)</span></label>
          </div>
        </div>
        ${axisLabelsFields(p)}
      `;
    } else if (node.type === 'amount_chart' || node.type === 'composition_chart') {
      const isCompWidget = node.type === 'composition_chart';
      const ctype = p.chart_type || (isCompWidget ? 'pie' : 'bar_v');
      const catColName = p.cat_col || catCols[0] || '';
      const cp = colProfiles.find((c) => c.name === catColName) || {};
      const nCat = cp.n_unique || 0;
      const hasSub = catCols.length >= 2;
      const statMode = p.stat_mode || 'raw';
      const isLegacyCompType = ['pie', 'donut', 'nested_pies', 'marimekko', 'treemap', 'parallel_sets'].includes(ctype);
      const amtHint = catColName
        ? `Biến "${catColName}" có ${nCat} nhóm${hasSub ? `, hỗ trợ ghép thêm ${catCols.length - 1} biến phân loại khác` : ''}.`
        : 'Kết nối dữ liệu để xem gợi ý biểu đồ phù hợp.';
      const cmpGroups = [
        {
          title: '1. So sánh 1 biến phân loại',
          items: [
            { id: 'bar_v', label: 'Bar chart', desc: 'So sánh giá trị/tần suất giữa các nhóm (≤ 6 nhóm)', fit: nCat >= 2 && nCat <= 6 },
            { id: 'bar_h', label: 'Horizontal bar chart', desc: 'Nhãn dài hoặc nhiều nhóm (> 6) đọc thoáng hơn', fit: nCat > 6 },
            { id: 'dot', label: 'Dot plot', desc: 'Chấm gọn gàng, tốt khi giá trị gần nhau', fit: nCat >= 4 && nCat <= 15 },
          ],
        },
        {
          title: '2. So sánh đa nhóm (2+ biến)',
          items: [
            { id: 'grouped_bar', label: 'Grouped bar plot', desc: 'Đặt cạnh nhau để đối chiếu từng cặp nhóm', fit: hasSub && nCat <= 6 && statMode !== 'pct_group' },
            { id: 'stacked_bar', label: 'Stacked bar plot', desc: 'So sánh tổng & thành phần trong từng danh mục', fit: hasSub && (statMode === 'pct_group' || nCat <= 6) },
          ],
        },
      ];
      const compGroups = [
        {
          title: '1. Thành phần cơ bản (1 biến)',
          items: [
            { id: 'pie', label: 'Pie chart', desc: 'Tỷ trọng phần trăm trực quan khi ≤ 4 nhóm rõ rệt', fit: nCat >= 2 && nCat <= 4 },
            { id: 'donut', label: 'Donut chart', desc: 'Gọn nhẹ hơn Pie cho cơ cấu ≤ 5 nhóm', fit: nCat >= 2 && nCat <= 5 },
          ],
        },
        {
          title: '2. Tỷ trọng lồng nhau & phân cấp (2+ biến)',
          items: [
            { id: 'nested_pies', label: 'Nested pies', desc: '2 vòng tròn đồng tâm thể hiện tỷ lệ lồng nhau', fit: hasSub && nCat <= 5 },
            { id: 'marimekko', label: 'Marimekko chart', desc: 'Cột 2 chiều: độ rộng & chiều cao đều mang tỷ lệ', fit: hasSub && nCat <= 5 },
            { id: 'treemap', label: 'Treemap', desc: 'Biểu diễn tỷ trọng phân cấp bằng diện tích chữ nhật', fit: nCat >= 5 || hasSub },
            { id: 'parallel_sets', label: 'Parallel sets', desc: 'Luồng đóng góp qua nhiều biến phân loại', fit: catCols.length >= 3 },
          ],
        },
      ];
      const pickerTitle = isCompWidget
        ? 'Nhóm 5. Tỷ trọng và thành phần (Composition) — Thành phần đóng góp vào tổng thể'
        : 'Nhóm 1. So sánh (Comparison) — Giá trị giữa các nhóm, đối tượng hoặc danh mục';
      const groupsToShow = isCompWidget ? compGroups : (isLegacyCompType ? [...cmpGroups, ...compGroups] : cmpGroups);
      html += `
        ${buildCategorizedPicker(pickerTitle, ctype, groupsToShow, amtHint)}
        <div class="form-field">
          <label>Chế độ giá trị (Số lượng / Tỷ lệ %)</label>
          <select data-param="stat_mode">
            <option value="raw" ${statMode === 'raw' ? 'selected' : ''}>Số lượng / Giá trị thực</option>
            <option value="pct_total" ${statMode === 'pct_total' ? 'selected' : ''}>Tỷ lệ % trên tổng</option>
            <option value="pct_group" ${statMode === 'pct_group' ? 'selected' : ''}>Tỷ lệ % theo từng nhóm (100%)</option>
          </select>
        </div>
        <div class="form-field">
          <label>Biến phân loại chính</label>
          <select data-param="cat_col">${colOpts(usableCols, catColName)}</select>
        </div>
        <div class="form-field">
          <label>Biến phân loại phụ (2+ biến / Nested / Marimekko)</label>
          <select data-param="subcat_col">${colOpts(catCols, p.subcat_col || '', true)}</select>
        </div>
        ${isCompWidget ? '' : `
          <div class="form-field">
            <label>Chia lưới theo biến thứ 3 (Facet)</label>
            <select data-param="facet_col">${colOpts(catCols, p.facet_col || '', true, '-- Không chia lưới --')}</select>
          </div>
        `}
        <div class="form-field">
          <label>Biến giá trị &amp; Phép tổng hợp</label>
          <div style="display:flex;gap:6px">
            <select data-param="val_col" style="flex:1">${colOpts(numCols, p.val_col || '', true, '-- Đếm tần suất --')}</select>
            <select data-param="agg_func" style="width:92px">
              <option value="count" ${p.agg_func === 'count' ? 'selected' : ''}>Count</option>
              <option value="mean" ${p.agg_func === 'mean' ? 'selected' : ''}>Mean</option>
              <option value="sum" ${p.agg_func === 'sum' ? 'selected' : ''}>Sum</option>
              <option value="median" ${p.agg_func === 'median' ? 'selected' : ''}>Median</option>
            </select>
          </div>
        </div>
        ${ctype === 'parallel_sets' ? `
          <div class="form-field full">
            <label>Thêm các chiều phân loại cho Parallel sets</label>
            ${multiPills('extra_cat_cols', catCols, p.extra_cat_cols)}
          </div>
        ` : ''}
        <div class="form-field full">
          <div style="display:flex;gap:14px;flex-wrap:wrap">
            ${isCompWidget ? '' : `<label class="checkbox-row"><input type="checkbox" data-param="log_scale" ${p.log_scale ? 'checked' : ''} /><span>Thang đo Log</span></label>`}
            <label class="checkbox-row"><input type="checkbox" data-param="limit_colors" ${p.limit_colors !== false ? 'checked' : ''} /><span>Gộp nhóm &gt;5 thành 'Khác'</span></label>
          </div>
        </div>
        ${axisLabelsFields(p)}
      `;
    } else if (node.type === 'trend_chart') {
      const ctype = p.chart_type || 'line';
      const curX = p.x_col === '__index__' ? '__index__' : (p.x_col || rp.x_col || '');
      const curYCols = (p.y_cols && p.y_cols.length) ? p.y_cols : (rp.y_cols || []);
      const curGrp = p.group_col !== undefined ? p.group_col : '';
      const effGrp = rp.group_col || '';
      const xp = colProfiles.find((c) => c.name === (curX === '__index__' ? '' : curX)) || {};
      const nRowsEst = Math.max(0, ...colProfiles.map((c) => c.n_valid || 0));
      const ySelCount = curYCols.length || Math.min(3, numCols.length);
      const trendHint = `Trục X "${curX === '__index__' ? 'Index' : (curX || 'Index')}" (${xp.scale || 'thứ tự dòng'})${effGrp ? `, tách đường theo "${effGrp}"` : ''}, đang chọn ${ySelCount} biến Y.`;
      const trendGroups = [
        {
          title: 'Biểu đồ chính (Nhóm 2. Xu hướng)',
          items: [
            { id: 'line', label: 'Line graph', desc: 'Xu hướng tăng/giảm rõ nét & chính xác nhất', fit: true },
            { id: 'area_overlap', label: 'Area graph', desc: 'Nhấn mạnh độ lớn vùng dưới đường (≤ 3 chuỗi)', fit: ySelCount >= 1 && ySelCount <= 3 },
            { id: 'area_stacked', label: 'Stacked area', desc: 'Tổng tích lũy & phần đóng góp theo thời gian', fit: ySelCount >= 2 || Boolean(effGrp) },
            { id: 'stream_wiggle', label: 'Stream graph', desc: 'Dòng chảy tương đối khi có ≥ 3 chuỗi thời gian', fit: ySelCount >= 3 || Boolean(effGrp) },
            { id: 'spiral', label: 'Spiral plot', desc: 'Chuỗi xoắn ốc cực tốt cho dữ liệu chu kỳ dài', fit: nRowsEst >= 20 },
            { id: 'slopegraph', label: 'Slopegraph', desc: 'Độ dốc thay đổi giữa 2 mốc thời gian / 2 biến', fit: (Boolean(curX) && catCols.length >= 1) || numCols.length >= 2 },
          ],
        },
        {
          title: 'Hồ sơ đa chỉ số (Hệ tọa độ cực)',
          items: [
            { id: 'radar', label: 'Radar chart', desc: 'So sánh hồ sơ đa chiều (cần ≥ 3 biến số)', fit: numCols.length >= 3 && ySelCount >= 3 },
            { id: 'radar_plotly', label: 'Radar chart (Plotly)', desc: 'Radar tương tác phóng to/hover (≥ 3 biến)', fit: numCols.length >= 3 && ySelCount >= 3 },
          ],
        },
      ];
      const trendXOpts = `
        <option value="" ${!p.x_col && !rp.x_col ? 'selected' : ''}>-- Tự động chọn cột thời gian --</option>
        <option value="__index__" ${curX === '__index__' ? 'selected' : ''}>-- Chỉ số dòng (Index) --</option>
        ${colOpts(usableCols, curX === '__index__' ? '' : curX)}
      `;
      const trendGrpOpts = `
        <option value="" ${curGrp === '' ? 'selected' : ''}>-- Tự động tách nhóm${effGrp ? ` (${esc(effGrp)})` : ''} --</option>
        <option value="__none__" ${curGrp === '__none__' ? 'selected' : ''}>-- Gộp chung theo X (Không tách) --</option>
        ${colOpts(catCols, curGrp === '__none__' ? '' : curGrp)}
      `;
      html += `
        ${buildCategorizedPicker('Nhóm 2. Xu hướng (Trend) — Sự thay đổi theo thời gian hoặc thứ tự', ctype, trendGroups, trendHint)}
        ${ctype === 'slopegraph' ? `
          <div class="form-field">
            <label>Trục thứ tự / Thời gian (X)</label>
            <select data-param="x_col">${colOpts(usableCols, curX === '__index__' ? '' : curX, true, '-- Dùng 2 biến Y hoặc nửa đầu/cuối --')}</select>
          </div>
          <div class="form-field">
            <label>Phân nhóm đường (Group)</label>
            <select data-param="group_col">${colOpts(catCols, (curGrp === '__none__' ? '' : (curGrp || effGrp)), true)}</select>
          </div>
        ` : ctype.startsWith('radar') ? `
          <div class="form-field">
            <label>Phân nhóm đa giác (Group)</label>
            <select data-param="group_col">${colOpts(catCols, curGrp === '__none__' ? '' : curGrp, true)}</select>
          </div>
        ` : ctype === 'spiral' ? `
          <div class="form-field">
            <label>Trục thứ tự / Thời gian (X)</label>
            <select data-param="x_col">${trendXOpts}</select>
          </div>
          <div class="form-field">
            <label>Hàm gộp khi trùng X</label>
            <select data-param="agg_func">
              <option value="mean" ${(p.agg_func || 'mean') === 'mean' ? 'selected' : ''}>Mean (Trung bình)</option>
              <option value="sum" ${p.agg_func === 'sum' ? 'selected' : ''}>Sum (Tổng)</option>
              <option value="median" ${p.agg_func === 'median' ? 'selected' : ''}>Median (Trung vị)</option>
            </select>
          </div>
        ` : `
          <div class="form-field">
            <label>Trục thời gian / thứ tự (X)</label>
            <select data-param="x_col">${trendXOpts}</select>
          </div>
          <div class="form-field">
            <label>Phân nhóm đường (Group / Hue)</label>
            <select data-param="group_col">${trendGrpOpts}</select>
          </div>
          <div class="form-field">
            <label>Hàm gộp khi trùng X</label>
            <select data-param="agg_func">
              <option value="mean" ${(p.agg_func || 'mean') === 'mean' ? 'selected' : ''}>Mean (Trung bình)</option>
              <option value="sum" ${p.agg_func === 'sum' ? 'selected' : ''}>Sum (Tổng)</option>
              <option value="median" ${p.agg_func === 'median' ? 'selected' : ''}>Median (Trung vị)</option>
            </select>
          </div>
          <div class="form-field">
            <label>Làm trơn SMA (cửa sổ trượt, 0 = tắt)</label>
            <input type="number" min="0" max="50" data-param="smooth_window" value="${p.smooth_window ?? 0}" />
          </div>
          <div class="form-field full">
            <label class="checkbox-row"><input type="checkbox" data-param="limit_colors" ${p.limit_colors !== false ? 'checked' : ''} /><span>Giới hạn ≤ 5 đường / nhóm (Ch3)</span></label>
          </div>
        `}
        <div class="form-field full">
          <label>Các biến định lượng (Y / các trục)</label>
          ${multiPills('y_cols', numCols, curYCols)}
        </div>
        ${axisLabelsFields(p)}
      `;
    } else if (node.type === 'corr_chart') {
      const ctype = p.chart_type || 'scatter';
      const nRowsEst = Math.max(0, ...colProfiles.map((c) => c.n_valid || 0));
      const corrHint = `Tập dữ liệu có ~${nRowsEst} dòng, ${numCols.length} biến định lượng và ${catCols.length} biến phân loại.`;
      const corrGroups = [
        {
          title: 'Biểu đồ chính (Nhóm 4. Tương quan)',
          items: [
            { id: 'scatter', label: 'Scatterplot', desc: 'Quan hệ giữa 2 biến liên tục (mẫu ≤ 400)', fit: numCols.length >= 2 && nRowsEst <= 400 },
            { id: 'bubble', label: 'Bubble chart', desc: 'Thêm chiều thứ 3 qua kích thước bóng (mẫu ≤ 250)', fit: numCols.length >= 3 && nRowsEst <= 250 },
            { id: 'parallel_coords', label: 'Parallel coordinates', desc: 'Quan sát đồng thời nhiều biến số tách theo lớp', fit: numCols.length >= 3 && catCols.length >= 1 },
            { id: 'scatter_matrix', label: 'Scatterplot matrix', desc: 'Lưới phân tán mọi cặp biến + histogram đường chéo', fit: numCols.length >= 3 && numCols.length <= 6 },
            { id: 'heatmap', label: 'Correlogram', desc: 'Ma trận tương quan Pearson / Spearman mọi cặp số', fit: numCols.length >= 3 },
          ],
        },
        {
          title: 'Mở rộng mật độ & tách lưới (Ch3)',
          items: [
            { id: 'hexbin', label: '2D Hexbin', desc: 'Gom ô lục giác chống chồng lắp khi mẫu lớn (> 400)', fit: numCols.length >= 2 && nRowsEst > 400 },
            { id: 'small_multiples', label: 'Small multiples', desc: 'Tách từng biểu đồ con theo biến phân loại', fit: catCols.length >= 1 && numCols.length >= 2 },
          ],
        },
      ];
      html += `
        ${buildCategorizedPicker('Nhóm 4. Tương quan (Relationship) — Mối quan hệ giữa các biến', ctype, corrGroups, corrHint)}
        ${(ctype === 'heatmap' || ctype === 'parallel_coords' || ctype === 'scatter_matrix') ? `
          ${ctype === 'heatmap' ? `
            <div class="form-field">
              <label>Hệ số tương quan</label>
              <select data-param="corr_method">
                <option value="pearson" ${p.corr_method !== 'spearman' ? 'selected' : ''}>Pearson</option>
                <option value="spearman" ${p.corr_method === 'spearman' ? 'selected' : ''}>Spearman</option>
              </select>
            </div>
          ` : `
            <div class="form-field">
              <label>Cột phân nhóm màu (Hue)</label>
              <select data-param="hue_col">${colOpts(catCols, p.hue_col || '', ctype === 'scatter_matrix')}</select>
            </div>
          `}
          ${ctype === 'scatter_matrix' ? `
            <div class="form-field">
              <label>Độ đậm Alpha</label>
              <input type="number" min="0.1" max="1" step="0.05" data-param="alpha" value="${p.alpha ?? 0.75}" />
            </div>
          ` : ctype === 'parallel_coords' ? `
            <div class="form-field">
              <label>Tỷ lệ trục</label>
              <label class="checkbox-row"><input type="checkbox" data-param="normalize_axes" ${p.normalize_axes !== false ? 'checked' : ''} /><span>Chuẩn hóa các trục về [0, 1] (Min-Max)</span></label>
            </div>
          ` : ''}
          <div class="form-field full">
            <label>Các biến định lượng đưa vào ma trận / trục</label>
            ${multiPills('corr_cols', numCols, p.corr_cols)}
          </div>
        ` : `
          <div class="form-field">
            <label>Trục X</label>
            <select data-param="x_col">${colOpts(numCols, p.x_col || numCols[0] || '')}</select>
          </div>
          <div class="form-field">
            <label>Trục Y</label>
            <select data-param="y_col">${colOpts(numCols, p.y_col || numCols[1] || numCols[0] || '')}</select>
          </div>
          <div class="form-field">
            <label>${ctype === 'small_multiples' ? 'Chia lưới theo cột (Facet)' : 'Phân nhóm màu (Hue)'}</label>
            <select data-param="${ctype === 'small_multiples' ? 'facet_col' : 'hue_col'}">${colOpts(catCols, (ctype === 'small_multiples' ? p.facet_col : p.hue_col) || '', true)}</select>
          </div>
          ${ctype === 'bubble' ? `
            <div class="form-field">
              <label>Kích thước bóng (Size)</label>
              <select data-param="size_col">${colOpts(numCols, p.size_col || numCols[2] || '')}</select>
            </div>
          ` : `
            <div class="form-field">
              <label>Độ đậm Alpha (chống overplotting)</label>
              <input type="number" min="0.1" max="1" step="0.05" data-param="alpha" value="${p.alpha ?? 0.75}" />
            </div>
          `}
          <div class="form-field">
            <label>Jitter (0 - 0.25)</label>
            <input type="number" min="0" max="0.25" step="0.02" data-param="jitter" value="${p.jitter ?? 0}" />
          </div>
          <div class="form-field">
            <label>Tùy chọn hiển thị</label>
            <div style="display:flex;gap:10px;flex-wrap:wrap">
              <label class="checkbox-row"><input type="checkbox" data-param="reg_line" ${p.reg_line ? 'checked' : ''} /><span>Đường hồi quy</span></label>
              <label class="checkbox-row"><input type="checkbox" data-param="limit_colors" ${p.limit_colors !== false ? 'checked' : ''} /><span>≤ 5 màu</span></label>
            </div>
          </div>
        `}
        ${axisLabelsFields(p)}
      `;
    } else if (node.type === 'geo_chart') {
      const ctype = p.chart_type || 'choropleth';
      const geoLocCandidates = usableCols.filter((c) => ['country', 'iso_alpha', 'iso', 'iso3', 'region', 'nation'].includes(c.toLowerCase()));
      const hasGeoLoc = geoLocCandidates.length > 0;
      const hasLatLon = usableCols.some((c) => ['lat', 'latitude'].includes(c.toLowerCase())) && usableCols.some((c) => ['lon', 'lng', 'longitude'].includes(c.toLowerCase()));
      const geoHint = hasGeoLoc || hasLatLon
        ? `Phát hiện cột địa lý (${[...geoLocCandidates, ...(hasLatLon ? ['lat/lon'] : [])].slice(0, 3).join(', ')}) và ${numCols.length} chỉ số định lượng.`
        : 'Chọn cột tên quốc gia / mã ISO-3 (hoặc dùng mẫu World_Geo.csv / Population.txt) để vẽ bản đồ.';
      const geoGroups = [
        {
          title: 'Nhóm 6. Không gian địa lý (Geospatial)',
          items: [
            { id: 'bubble_map', label: 'Bubble map', desc: 'Đặt bong bóng tỷ lệ theo giá trị tại tọa độ / quốc gia', fit: hasLatLon || (hasGeoLoc && numCols.length >= 2) },
            { id: 'choropleth', label: 'Choropleth', desc: 'Tô đậm nhạt từng quốc gia / vùng theo giá trị đo', fit: hasGeoLoc },
          ],
        },
      ];
      html += `
        ${buildCategorizedPicker('Nhóm 6. Không gian địa lý (Geospatial) — Dữ liệu gắn với vị trí địa lý', ctype, geoGroups, geoHint)}
        <div class="form-field">
          <label>Cột Quốc gia / Mã ISO-3</label>
          <select data-param="location_col">${colOpts(usableCols, p.location_col || geoLocCandidates[0] || '', true)}</select>
        </div>
        <div class="form-field">
          <label>${ctype === 'bubble_map' ? 'Kích thước bong bóng (Size) & Tổng hợp' : 'Giá trị tô màu bản đồ & Tổng hợp'}</label>
          <div style="display:flex;gap:6px">
            <select data-param="${ctype === 'bubble_map' ? 'size_col' : 'val_col'}" style="flex:1">${colOpts(numCols, (ctype === 'bubble_map' ? p.size_col : p.val_col) || '', true, '-- Tự chọn / Đếm --')}</select>
            <select data-param="agg_func" style="width:92px">
              <option value="mean" ${(p.agg_func || 'mean') === 'mean' ? 'selected' : ''}>Mean</option>
              <option value="sum" ${p.agg_func === 'sum' ? 'selected' : ''}>Sum</option>
              <option value="median" ${p.agg_func === 'median' ? 'selected' : ''}>Median</option>
              <option value="count" ${p.agg_func === 'count' ? 'selected' : ''}>Count</option>
            </select>
          </div>
        </div>
        ${ctype === 'bubble_map' ? `
          <div class="form-field">
            <label>Màu bong bóng (Tùy chọn)</label>
            <select data-param="color_col">${colOpts(usableCols, p.color_col || '', true)}</select>
          </div>
          <div class="form-field">
            <label>Vĩ độ (Lat) &amp; Kinh độ (Lon) nếu có</label>
            <div style="display:flex;gap:6px">
              <select data-param="lat_col" style="flex:1">${colOpts(numCols, p.lat_col || '', true, '-- Auto Lat --')}</select>
              <select data-param="lon_col" style="flex:1">${colOpts(numCols, p.lon_col || '', true, '-- Auto Lon --')}</select>
            </div>
          </div>
        ` : ''}
        <div class="form-field">
          <label>Tiêu đề bản đồ (Title)</label>
          <input type="text" data-param="title" value="${esc(p.title || '')}" placeholder="Tự động nếu để trống" />
        </div>
        <div class="form-field">
          <label>Chú thích (Colorbar / Legend)</label>
          <label class="checkbox-row"><input type="checkbox" data-param="show_legend" ${p.show_legend !== false ? 'checked' : ''} /><span>Hiển thị thang màu</span></label>
        </div>
      `;
    } else if (node.type === 'feature_selection') {
      html += `
        <div class="form-field">
          <label>Phương pháp chọn lọc (Ch5.2)</label>
          <select data-param="method">
            <option value="anova_f" ${p.method === 'anova_f' ? 'selected' : ''}>ANOVA F-test</option>
            <option value="mutual_info" ${p.method === 'mutual_info' ? 'selected' : ''}>Mutual Information (MI)</option>
            <option value="chi2" ${p.method === 'chi2' ? 'selected' : ''}>Chi-square</option>
            <option value="rfe" ${p.method === 'rfe' ? 'selected' : ''}>RFE (Random Forest)</option>
            <option value="correlation" ${p.method === 'correlation' ? 'selected' : ''}>Khử đa cộng tuyến (Corr)</option>
            <option value="variance" ${p.method === 'variance' ? 'selected' : ''}>Ngưỡng phương sai (Variance)</option>
          </select>
        </div>
        <div class="form-field">
          <label>Biến mục tiêu (Target)</label>
          <select data-param="target_col">${colOpts(usableCols, p.target_col || '', true)}</select>
        </div>
        <div class="form-field">
          <label>Số thuộc tính giữ lại (k)</label>
          <input type="number" min="1" max="50" data-param="k_features" value="${p.k_features ?? 5}" />
        </div>
        <div class="form-field">
          <label>Ngưỡng tương quan (Corr)</label>
          <input type="number" min="0.5" max="0.99" step="0.05" data-param="threshold" value="${p.threshold ?? 0.85}" />
        </div>
      `;
    } else if (node.type === 'dim_reduction') {
      html += `
        <div class="form-field">
          <label>Thuật toán giảm chiều (Ch5.3)</label>
          <select data-param="algorithm">
            <option value="pca" ${p.algorithm === 'pca' ? 'selected' : ''}>PCA (Không giám sát, tuyến tính)</option>
            <option value="pca_scree" ${p.algorithm === 'pca_scree' ? 'selected' : ''}>Chọn k tối ưu PCA (% Phương sai tích lũy)</option>
            <option value="truncated_svd" ${p.algorithm === 'truncated_svd' ? 'selected' : ''}>Truncated SVD</option>
            <option value="umap" ${p.algorithm === 'umap' ? 'selected' : ''}>UMAP (Phi tuyến, bảo toàn lân cận)</option>
            <option value="tsne" ${p.algorithm === 'tsne' ? 'selected' : ''}>t-SNE (Phi tuyến 2D/3D)</option>
            <option value="lda" ${p.algorithm === 'lda' ? 'selected' : ''}>LDA (Giám sát, giữ thông tin lớp)</option>
          </select>
        </div>
        ${p.algorithm === 'pca_scree' ? `
          <div class="form-field">
            <label>Ngưỡng phương sai tích lũy (vd: 0.95)</label>
            <input type="number" min="0.5" max="0.99" step="0.05" data-param="variance_threshold" value="${p.variance_threshold ?? 0.95}" />
          </div>
        ` : `
          <div class="form-field">
            <label>Số chiều chiếu (2D / 3D)</label>
            <select data-param="n_components">
              <option value="2" ${Number(p.n_components) !== 3 ? 'selected' : ''}>2D (Khuyên dùng)</option>
              <option value="3" ${Number(p.n_components) === 3 ? 'selected' : ''}>3D (Tương tác Plotly)</option>
            </select>
          </div>
        `}
        <div class="form-field">
          <label>Tô màu theo nhóm / Target</label>
          <select data-param="color_col">${colOpts(usableCols, p.color_col || '', true)}</select>
        </div>
        <div class="form-field">
          <label>Chuẩn hóa trước khi chiếu</label>
          <label class="checkbox-row"><input type="checkbox" data-param="auto_standardize" ${p.auto_standardize !== false ? 'checked' : ''} /><span>StandardScaler (khuyên bật)</span></label>
        </div>
        ${p.algorithm === 'umap' ? `
          <div class="form-field">
            <label>UMAP Metric (Ch5 Slide 8–12)</label>
            <select data-param="metric">
              <option value="manhattan" ${p.metric === 'manhattan' ? 'selected' : ''}>Manhattan (k=1, tốt cho cao chiều)</option>
              <option value="cosine" ${p.metric === 'cosine' ? 'selected' : ''}>Cosine (tốt cho văn bản/góc)</option>
              <option value="euclidean" ${p.metric === 'euclidean' ? 'selected' : ''}>Euclidean (k=2)</option>
            </select>
          </div>
          <div class="form-field">
            <label>n_neighbors / min_dist</label>
            <div style="display:flex;gap:6px">
              <input type="number" min="2" max="100" data-param="n_neighbors" value="${p.n_neighbors ?? 15}" style="flex:1" />
              <input type="number" min="0" max="1" step="0.1" data-param="min_dist" value="${p.min_dist ?? 0.5}" style="flex:1" />
            </div>
          </div>
        ` : ''}
        ${p.algorithm === 'tsne' ? `
          <div class="form-field">
            <label>Perplexity t-SNE (5–50)</label>
            <input type="number" min="2" max="100" step="1" data-param="perplexity" value="${p.perplexity ?? 30}" />
          </div>
        ` : ''}
        <div class="form-field full">
          <label>Các chiều đầu vào (để trống = tất cả cột số)</label>
          ${multiPills('feature_cols', numCols, p.feature_cols)}
        </div>
      `;
    } else if (node.type === 'clustering_viz') {
      html += `
        <div class="form-field">
          <label>Chế độ biểu diễn Gom cụm (Ch4.2)</label>
          <select data-param="viz_mode">
            <option value="kmeans_silhouette" ${p.viz_mode === 'kmeans_silhouette' ? 'selected' : ''}>k-Means + Silhouette (Slide 54 &amp; 56)</option>
            <option value="kmeans_scatter" ${p.viz_mode === 'kmeans_scatter' ? 'selected' : ''}>k-Means Scatter + Tâm cụm (Slide 54)</option>
            <option value="hac_dendrogram" ${p.viz_mode === 'hac_dendrogram' ? 'selected' : ''}>HAC Dendrogram — Cây phân cấp (Slide 55)</option>
            <option value="elbow_silhouette_k" ${p.viz_mode === 'elbow_silhouette_k' ? 'selected' : ''}>Chọn số cụm k (Elbow &amp; Silhouette)</option>
          </select>
        </div>
        <div class="form-field">
          <label>Số cụm (k)</label>
          <input type="number" min="2" max="8" data-param="n_clusters" value="${p.n_clusters ?? 3}" />
        </div>
        ${p.viz_mode === 'hac_dendrogram' ? `
          <div class="form-field">
            <label>Phương pháp liên kết HAC (Linkage)</label>
            <select data-param="linkage_method">
              <option value="ward" ${p.linkage_method === 'ward' ? 'selected' : ''}>Ward (tối thiểu phương sai)</option>
              <option value="complete" ${p.linkage_method === 'complete' ? 'selected' : ''}>Complete (khoảng cách lớn nhất)</option>
              <option value="average" ${p.linkage_method === 'average' ? 'selected' : ''}>Average (trung bình)</option>
              <option value="single" ${p.linkage_method === 'single' ? 'selected' : ''}>Single (gần nhất)</option>
            </select>
          </div>
        ` : ''}
        <div class="form-field">
          <label>Chuẩn hóa thang đo trước khi gom cụm</label>
          <label class="checkbox-row"><input type="checkbox" data-param="auto_standardize" ${p.auto_standardize !== false ? 'checked' : ''} /><span>StandardScaler (khuyên bật)</span></label>
        </div>
        <div class="form-field full">
          <label>Các biến định lượng dùng để gom cụm (để trống = toàn bộ cột số trừ Target)</label>
          ${multiPills('feature_cols', numCols, p.feature_cols)}
        </div>
      `;
    } else if (node.type === 'classifier_eval') {
      html += `
        <div class="form-field">
          <label>Mô hình phân lớp (Ch4.3 &amp; Ch5)</label>
          <select data-param="model_type">
            <option value="knn" ${p.model_type === 'knn' ? 'selected' : ''}>K-Nearest Neighbors (KNN)</option>
            <option value="logreg" ${p.model_type === 'logreg' ? 'selected' : ''}>Logistic Regression</option>
            <option value="rf" ${p.model_type === 'rf' ? 'selected' : ''}>Random Forest</option>
          </select>
        </div>
        <div class="form-field">
          <label>Biến mục tiêu (Target)</label>
          <select data-param="target_col">${colOpts(usableCols, p.target_col || '', true)}</select>
        </div>
        <div class="form-field">
          <label>Tỷ lệ tập Test (0.1–0.45)</label>
          <input type="number" min="0.1" max="0.45" step="0.05" data-param="test_size" value="${p.test_size ?? 0.2}" />
        </div>
        ${p.model_type === 'knn' ? `
          <div class="form-field">
            <label>Số láng giềng (k)</label>
            <input type="number" min="1" max="30" data-param="k_neighbors" value="${p.k_neighbors ?? 5}" />
          </div>
        ` : '<div></div>'}
        <div class="form-field full">
          <label class="checkbox-row"><input type="checkbox" data-param="auto_standardize" ${p.auto_standardize !== false ? 'checked' : ''} /><span>Chuẩn hóa StandardScaler (fit trên Train, transform trên Test)</span></label>
        </div>
        <div class="form-field full">
          <label>Dự đoán mẫu mới X_new (cách nhau bằng dấu phẩy, vd: 6.4, 3.2, 5.3, 2.3)</label>
          <input type="text" data-param="new_sample" value="${esc(p.new_sample || '')}" placeholder="Để trống nếu chỉ đánh giá Accuracy &amp; Confusion Matrix" />
        </div>
        <div class="form-field full">
          <label>Các đặc trưng đầu vào (để trống = tất cả cột số trừ Target)</label>
          ${multiPills('feature_cols', numCols, p.feature_cols)}
        </div>
      `;
    }

    html += '</div>';
    this.elParams.innerHTML = html;

    // Bind change handlers
    this.elParams.querySelectorAll('[data-param]').forEach((el) => {
      el.addEventListener('change', () => {
        const key = el.dataset.param;
        let val;
        if (el.type === 'checkbox') val = el.checked;
        else if (el.type === 'number') {
          if (el.value.trim() === '') {
            val = WIDGET_META_MAP[node.type]?.defaultParams?.[key] ?? 0;
          } else {
            val = Number(el.value);
          }
        } else val = el.value;
        this.callbacks.onParamChange(node.id, key, val);
      });
    });

    const togglePickerBtn = this.elParams.querySelector('#btn-toggle-picker');
    if (togglePickerBtn) {
      togglePickerBtn.addEventListener('click', () => {
        this._pickerCollapsed = !this._pickerCollapsed;
        const body = this.elParams.querySelector('.chart-picker-body');
        if (body) body.hidden = this._pickerCollapsed;
        togglePickerBtn.textContent = this._pickerCollapsed ? 'Đổi loại ▾' : 'Thu gọn ▲';
      });
    }

    this.elParams.querySelectorAll('.chart-card[data-chart-pick]').forEach((card) => {
      card.addEventListener('click', () => {
        const nextType = card.dataset.chartPick;
        const pickKey = card.dataset.pickKey || 'chart_type';
        if (nextType && nextType !== (node.params?.[pickKey] || '')) {
          this.callbacks.onParamChange(node.id, pickKey, nextType);
        }
      });
    });

    this.elParams.querySelectorAll('.mode-btn[data-mode-val]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const nextMode = btn.dataset.modeVal;
        if (nextMode && nextMode !== (node.params?.output_mode || 'both')) {
          this.callbacks.onParamChange(node.id, 'output_mode', nextMode);
        }
      });
    });

    this.elParams.querySelectorAll('.multi-pills').forEach((wrap) => {
      const key = wrap.dataset.multiKey;
      wrap.querySelectorAll('.col-pill').forEach((pill) => {
        pill.addEventListener('click', () => {
          pill.classList.toggle('active');
          const selected = [...wrap.querySelectorAll('.col-pill.active')].map((x) => x.dataset.col);
          this.callbacks.onParamChange(node.id, key, selected);
        });
      });
    });

    const uploadInp = this.elParams.querySelector('#inp-upload-file');
    if (uploadInp) {
      uploadInp.addEventListener('change', () => {
        if (uploadInp.files?.[0]) {
          this.callbacks.onUploadFile(node.id, uploadInp.files[0]);
        }
      });
    }
  }

  _renderWarnings(nodeResult) {
    const warns = nodeResult?.warnings || [];
    if (!warns.length) {
      this.elWarnings.innerHTML = '';
      return;
    }
    this.elWarnings.innerHTML = warns
      .map((w) => `<div class="warning-box">⚠️ <b>Nguyên tắc BDTQDL:</b> ${esc(w)}</div>`)
      .join('');
  }

  _renderOutput(node, nodeResult) {
    if (!nodeResult || nodeResult.status === 'idle') {
      this.elOutput.innerHTML = '<div class="warning-box">🔗 Hãy nối dây đầu ra của một khối dữ liệu vào đầu vào khối này để chạy.</div>';
      return;
    }
    if (nodeResult.status === 'error') {
      this.elOutput.innerHTML = `<div class="error-box">❌ <b>Lỗi:</b> ${esc(nodeResult.error || 'Không thể thực thi khối.')}</div>`;
      return;
    }

    const ui = nodeResult.ui || {};
    if (ui.kind === 'data_overview') {
      const prof = ui.profile;
      const overrides = node.params?.scale_overrides || {};
      this.elOutput.innerHTML = `
        <div class="kpi-grid">
          <div class="kpi-card"><div class="kpi-val">${prof.n_rows}</div><div class="kpi-lbl">Số dòng</div></div>
          <div class="kpi-card"><div class="kpi-val">${prof.n_cols}</div><div class="kpi-lbl">Số cột</div></div>
          <div class="kpi-card"><div class="kpi-val">${prof.columns.filter((c) => c.scale.startsWith('numerical')).length}</div><div class="kpi-lbl">Biến định lượng</div></div>
          <div class="kpi-card"><div class="kpi-val">${prof.columns.filter((c) => c.scale === 'nominal' || c.scale === 'ordinal').length}</div><div class="kpi-lbl">Biến phân loại</div></div>
        </div>
        <div style="font-size:12.5px;font-weight:700;margin-bottom:4px">Phân loại thang đo theo Chương 1 (có thể chỉnh lại):</div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Cột</th><th>Thang đo (Ch1)</th><th>Thiếu</th><th>Duy nhất</th><th>Mẫu</th></tr></thead>
            <tbody>
              ${prof.columns.map((c) => `
                <tr>
                  <td><b>${esc(c.name)}</b> ${c.role === 'target' ? '<span class="chapter-badge">Target</span>' : ''}</td>
                  <td>
                    <select class="scale-override-sel" data-col="${esc(c.name)}" style="font-size:11.5px;padding:2px 4px">
                      ${SCALE_OPTIONS.map(([val, lbl]) => `<option value="${val}" ${(overrides[c.name] || c.scale) === val ? 'selected' : ''}>${lbl}</option>`).join('')}
                    </select>
                  </td>
                  <td>${c.missing_pct}%</td>
                  <td>${c.n_unique}</td>
                  <td>${esc((c.sample_values || []).join(', '))}</td>
                </tr>
              `).join('')}
            </tbody>
          </table>
        </div>
        <div style="font-size:12.5px;font-weight:700;margin-bottom:4px">10 dòng dữ liệu đầu tiên:</div>
        ${renderDataTable(ui.preview)}
      `;
      this.elOutput.querySelectorAll('.scale-override-sel').forEach((sel) => {
        sel.addEventListener('change', () => {
          const next = { ...(node.params?.scale_overrides || {}), [sel.dataset.col]: sel.value };
          this.callbacks.onParamChange(node.id, 'scale_overrides', next);
        });
      });
    } else if (ui.kind === 'audit_report') {
      const st = ui.stats || {};
      const findings = ui.findings || [];
      this.elOutput.innerHTML = `
        <div class="kpi-grid">
          <div class="kpi-card"><div class="kpi-val" style="color:var(--red)">${st.high_issues ?? 0}</div><div class="kpi-lbl">Lỗi nghiêm trọng</div></div>
          <div class="kpi-card"><div class="kpi-val" style="color:var(--amber)">${st.medium_issues ?? 0}</div><div class="kpi-lbl">Cảnh báo</div></div>
          <div class="kpi-card"><div class="kpi-val">${st.missing_cells ?? 0}</div><div class="kpi-lbl">Ô thiếu (Missing)</div></div>
          <div class="kpi-card"><div class="kpi-val">${st.duplicate_rows ?? 0}</div><div class="kpi-lbl">Dòng trùng lặp</div></div>
        </div>
        ${findings.length === 0 ? '<div class="finding-card">🎉 Bộ dữ liệu sạch đẹp, không phát hiện vấn đề nghiêm trọng!</div>' : ''}
        ${findings.map((f, fIdx) => `
          <div class="finding-card sev-${f.severity}">
            <div class="finding-head">
              <div class="finding-title">${esc(f.title)}</div>
              <span class="sev-tag">${f.severity === 'high' ? 'Ưu tiên cao' : f.severity === 'medium' ? 'Cần lưu ý' : 'Gợi ý'}</span>
            </div>
            ${f.metric_summary ? `<div class="finding-metric">📌 Chi tiết: ${esc(f.metric_summary)}</div>` : ''}
            <div class="finding-ref">📚 ${esc(f.lecture_ref)}</div>
            <div class="finding-theory">${esc(f.theory_explanation)}</div>
            ${f.quick_actions?.length ? `
              <div class="finding-actions">
                ${f.quick_actions.map((act, aIdx) => `
                  <button class="btn-quick" data-fidx="${fIdx}" data-aidx="${aIdx}">⚡ ${esc(act.label)}</button>
                `).join('')}
              </div>
            ` : ''}
          </div>
        `).join('')}
      `;
      this.elOutput.querySelectorAll('.btn-quick').forEach((btn) => {
        btn.addEventListener('click', () => {
          const act = findings[Number(btn.dataset.fidx)].quick_actions[Number(btn.dataset.aidx)];
          this.callbacks.onSpawnQuickAction(node.id, act.widget_type, act.preset_params);
        });
      });
    } else if (ui.kind === 'error_viz_result') {
      const kpis = ui.kpis || [];
      const toneStyle = (t) => (t === 'red' ? 'color:var(--red)' : t === 'amber' ? 'color:var(--amber)' : t === 'green' ? 'color:var(--green)' : 'color:var(--blue)');
      this.elOutput.innerHTML = `
        ${kpis.length ? `
          <div class="kpi-grid">
            ${kpis.map((k) => `<div class="kpi-card"><div class="kpi-val" style="${toneStyle(k.tone)}">${esc(k.value)}</div><div class="kpi-lbl">${esc(k.label)}</div></div>`).join('')}
          </div>
        ` : ''}
        ${ui.summary_note ? `<div class="finding-card sev-info"><div class="finding-metric">🧪 ${esc(ui.summary_note)}</div></div>` : ''}
        ${ui.table ? `<div style="margin-bottom:10px">${renderDataTable(ui.table, 12)}</div>` : ''}
        ${ui.extra_table ? `<div style="font-size:12px;font-weight:700;margin:6px 0 4px">Mẫu dòng trùng lặp:</div>${renderDataTable(ui.extra_table, 12)}` : ''}
        ${ui.image_base64 ? `
          <div class="chart-frame">
            <img src="data:image/png;base64,${ui.image_base64}" alt="Biểu đồ kiểm tra lỗi dữ liệu" />
            <div class="chart-actions">
              <a class="btn btn-ghost btn-sm" download="kiem_tra_loi_${esc(ui.error_type || 'overview')}.png" href="data:image/png;base64,${ui.image_base64}">⬇ Tải ảnh PNG</a>
            </div>
          </div>
        ` : ''}
      `;
    } else if (ui.kind === 'chart_advisor') {
      const recs = ui.recommendations || [];
      this.elOutput.innerHTML = `
        <div style="font-size:12.5px;margin-bottom:10px;color:#334155">${esc(ui.summary)}</div>
        ${recs.map((r, idx) => `
          <div class="finding-card sev-info">
            <div class="finding-head">
              <div class="finding-title">${esc(r.title)}</div>
              <span class="sev-tag">${esc(r.mackinlay_rank)}</span>
            </div>
            <div class="finding-ref">📚 ${esc(r.lecture_ref)}</div>
            <div class="finding-theory">${esc(r.reason)}</div>
            <div class="finding-actions">
              <button class="btn-quick" data-rec-idx="${idx}">⚡ Tạo nhanh Widget biểu đồ này</button>
            </div>
          </div>
        `).join('')}
      `;
      this.elOutput.querySelectorAll('[data-rec-idx]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const rec = recs[Number(btn.dataset.recIdx)];
          this.callbacks.onSpawnQuickAction(node.id, rec.widget_type, rec.preset_params);
        });
      });
    } else if (ui.kind === 'filter_compute_result') {
      const qc = ui.quick_calc || {};
      this.elOutput.innerHTML = `
        <div class="kpi-grid">
          <div class="kpi-card"><div class="kpi-val">${ui.before_shape[0]}×${ui.before_shape[1]}</div><div class="kpi-lbl">Trước lọc/tính</div></div>
          <div class="kpi-card"><div class="kpi-val" style="color:var(--green)">${ui.after_shape[0]}×${ui.after_shape[1]}</div><div class="kpi-lbl">Sau lọc/tính</div></div>
        </div>
        ${qc.summary ? `<div class="finding-card sev-info"><div class="finding-title">⏱️ Kết quả tính nhanh</div><div class="finding-metric">${esc(qc.summary)}</div></div>` : ''}
        ${renderDataTable(ui.preview)}
      `;
    } else if (ui.kind === 'desc_stats_result') {
      const rows = ui.stats_rows || [];
      const analyses = ui.skew_analyses || [];
      this.elOutput.innerHTML = `
        <div style="font-size:12.5px;font-weight:700;margin-bottom:4px">Bảng Thống kê mô tả (Mean, Std, Median, IQR, Skewness):</div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Cột</th><th>Count</th><th>Mean</th><th>Std</th><th>Median</th><th>IQR</th><th>Min</th><th>Max</th><th>Skewness</th></tr></thead>
            <tbody>
              ${rows.map((r) => `
                <tr>
                  <td><b>${esc(r.col)}</b></td>
                  <td>${r.count}</td>
                  <td>${r.mean}</td>
                  <td>${r.std}</td>
                  <td>${r.median}</td>
                  <td>${r.iqr}</td>
                  <td>${r.min}</td>
                  <td>${r.max}</td>
                  <td><b>${r.skew}</b></td>
                </tr>
              `).join('')}
            </tbody>
          </table>
        </div>
        ${analyses.map((a) => `
          <div class="finding-card ${a.is_contradiction ? 'sev-medium' : 'sev-info'}">
            <div class="finding-head">
              <div class="finding-title">Độ lệch phân phối: ${esc(a.col)}</div>
              <span class="sev-tag">${a.is_contradiction ? 'Lưu ý mâu thuẫn' : 'Thống nhất'}</span>
            </div>
            <div class="finding-metric">• So sánh Mean (${a.mean}) vs Median (${a.median}): <b>${esc(a.mean_vs_median_conclusion)}</b></div>
            <div class="finding-metric">• Theo Skewness (${a.skew}): <b>${esc(a.skew_conclusion)}</b></div>
            <div class="finding-theory">${esc(a.explanation)}</div>
          </div>
        `).join('')}
      `;
    } else if (ui.kind === 'table_transform') {
      this.elOutput.innerHTML = `
        <div class="kpi-grid">
          <div class="kpi-card"><div class="kpi-val">${ui.before_shape[0]}×${ui.before_shape[1]}</div><div class="kpi-lbl">Trước xử lý</div></div>
          <div class="kpi-card"><div class="kpi-val" style="color:var(--green)">${ui.after_shape[0]}×${ui.after_shape[1]}</div><div class="kpi-lbl">Sau xử lý</div></div>
          <div class="kpi-card"><div class="kpi-val">${ui.before_missing}</div><div class="kpi-lbl">Missing trước</div></div>
          <div class="kpi-card"><div class="kpi-val" style="color:var(--green)">${ui.after_missing}</div><div class="kpi-lbl">Missing sau</div></div>
        </div>
        ${ui.dropped_cols?.length ? `<div style="font-size:12px;margin-bottom:8px">🗑️ Đã xóa cột: <b>${esc(ui.dropped_cols.join(', '))}</b></div>` : ''}
        ${renderDataTable(ui.preview)}
      `;
    } else if (ui.kind === 'outlier_result' || ui.kind === 'feature_selection_result' || ui.kind === 'dim_reduction_result' || ui.kind === 'clustering_result' || ui.kind === 'classifier_eval_result' || ui.kind === 'chart') {
      let extraHtml = '';
      if (ui.kind === 'outlier_result') {
        const aff = Object.entries(ui.affected || {}).map(([k, v]) => `${k}: ${v} điểm`).join(' • ');
        const details = ui.outlier_details || [];
        extraHtml = `
          <div style="font-size:12px;margin-bottom:8px">Số dòng: <b>${ui.before_rows} → ${ui.after_rows}</b>${aff ? ` | ${esc(aff)}` : ''}</div>
          ${details.length ? `
            <div class="table-wrap">
              <table class="data-table">
                <thead><tr><th>Cột</th><th>Quy tắc</th><th>Ngưỡng [Thấp, Cao]</th><th>Số ngoại lai</th><th>Các giá trị ngoại lai (tối đa 25)</th></tr></thead>
                <tbody>
                  ${details.map((d) => `
                    <tr>
                      <td><b>${esc(d.col)}</b></td>
                      <td>${esc(d.rule)}</td>
                      <td>[${d.low}, ${d.high}]</td>
                      <td><b>${d.count}</b></td>
                      <td style="white-space:normal;min-width:180px">${d.samples?.length ? esc(d.samples.map((x) => `${x.value} (dòng ${x.row})`).join(', ')) : 'Không có'}</td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            </div>
          ` : ''}
        `;
      } else if (ui.kind === 'feature_selection_result') {
        extraHtml = `<div style="font-size:12px;margin-bottom:8px">✅ Giữ lại <b>${ui.selected_features.length}</b> thuộc tính: <code>${esc(ui.selected_features.join(', '))}</code></div>`;
      } else if (ui.kind === 'dim_reduction_result') {
        if (ui.explained_variance_pct?.length) {
          extraHtml += `<div style="font-size:12px;margin-bottom:8px">📊 Tỷ lệ phương sai giữ lại: <b>${ui.explained_variance_pct.map((v, i) => `Dim${i+1}: ${v}%`).join(' • ')}</b></div>`;
        }
        if (ui.k_thresholds?.length) {
          extraHtml += `
            <div class="table-wrap">
              <table class="data-table">
                <thead><tr><th>Ngưỡng phương sai</th><th>Số chiều tối thiểu (k)</th><th>Tích lũy thực tế</th></tr></thead>
                <tbody>
                  ${ui.k_thresholds.map((t) => `<tr><td>≥ ${t.threshold_pct}%</td><td><b>k = ${t.k}</b></td><td>${t.actual_pct}%</td></tr>`).join('')}
                </tbody>
              </table>
            </div>
          `;
        }
      } else if (ui.kind === 'clustering_result') {
        const distTxt = Object.entries(ui.cluster_counts || {}).map(([k, v]) => `${k}: ${v}`).join(' • ');
        extraHtml = `
          <div class="kpi-grid">
            <div class="kpi-card"><div class="kpi-val">${ui.n_clusters}</div><div class="kpi-lbl">Số cụm k</div></div>
            <div class="kpi-card"><div class="kpi-val" style="color:var(--blue)">${ui.silhouette_avg}</div><div class="kpi-lbl">Silhouette TB</div></div>
            <div class="kpi-card"><div class="kpi-val">${ui.n_samples}</div><div class="kpi-lbl">Số mẫu</div></div>
            <div class="kpi-card"><div class="kpi-val" style="font-size:11.5px;line-height:1.35">${esc(distTxt)}</div><div class="kpi-lbl">Kích thước cụm</div></div>
          </div>
        `;
      } else if (ui.kind === 'classifier_eval_result') {
        const repRows = ui.report_rows || [];
        extraHtml = `
          <div class="kpi-grid">
            <div class="kpi-card"><div class="kpi-val" style="color:var(--green)">${(ui.accuracy * 100).toFixed(2)}%</div><div class="kpi-lbl">Accuracy (${esc(ui.model_type.toUpperCase())})</div></div>
            <div class="kpi-card" style="grid-column:span 3"><div class="kpi-val" style="font-size:13.5px">${ui.predicted_label !== null && ui.predicted_label !== undefined ? `🎯 Dự đoán mẫu mới: <span style="color:var(--orange-dark)">${esc(ui.predicted_label)}</span>` : 'Nhập mẫu mới để dự đoán trực tiếp'}</div><div class="kpi-lbl">Đặc trưng: ${esc((ui.feature_cols || []).join(', '))}</div></div>
          </div>
          ${repRows.length ? `
            <div class="table-wrap">
              <table class="data-table">
                <thead><tr><th>Lớp / Chỉ số</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Support</th></tr></thead>
                <tbody>
                  ${repRows.map((r) => `<tr><td><b>${esc(r.label)}</b></td><td>${r.precision}</td><td>${r.recall}</td><td>${r.f1}</td><td>${r.support}</td></tr>`).join('')}
                </tbody>
              </table>
            </div>
          ` : ''}
        `;
      } else if (ui.kind === 'chart' && ui.extra_note) {
        extraHtml = `<div class="finding-card sev-info"><div class="finding-metric">📌 ${esc(ui.extra_note)}</div></div>`;
      }

      if (ui.render_mode === 'plotly' && ui.plotly_json) {
        this.elOutput.innerHTML = `${extraHtml}<div class="chart-frame"><div id="plotly-live" style="width:100%;height:450px"></div></div>`;
        if (window.Plotly) {
          window.Plotly.newPlot('plotly-live', ui.plotly_json.data, ui.plotly_json.layout || {}, { responsive: true });
        }
      } else if (ui.image_base64) {
        this.elOutput.innerHTML = `
          ${extraHtml}
          <div class="chart-frame">
            <img src="data:image/png;base64,${ui.image_base64}" alt="Biểu đồ trực quan" />
            <div class="chart-actions">
              <a class="btn btn-ghost btn-sm" download="${node.type}.png" href="data:image/png;base64,${ui.image_base64}">⬇ Tải ảnh PNG</a>
            </div>
          </div>
          ${ui.preview ? `<div style="margin-top:10px">${renderDataTable(ui.preview)}</div>` : ''}
        `;
      }
    }
  }

  _renderCodeTab(nodeResult) {
    const cp = nodeResult?.cell_preview;
    if (!cp || !cp.code) {
      this.elCodeView.innerHTML = '<div style="font-size:12.5px;color:#64748b">Widget này chưa sinh code (hoặc chưa được nối dữ liệu).</div>';
      return;
    }
    this.elCodeView.innerHTML = `
      ${cp.markdown ? `<div class="md-preview">${esc(cp.markdown)}</div>` : ''}
      <div class="code-block-wrap">
        <div class="code-block-head">
          <span>Python Cell (tương ứng 1 cell trong .ipynb)</span>
          <button class="btn btn-ghost btn-sm" id="btn-copy-cell">Copy Code</button>
        </div>
        <pre><code>${esc(cp.code)}</code></pre>
      </div>
    `;
    const copyBtn = this.elCodeView.querySelector('#btn-copy-cell');
    if (copyBtn) {
      copyBtn.addEventListener('click', () => {
        navigator.clipboard.writeText(cp.code);
        copyBtn.textContent = 'Đã copy ✓';
        setTimeout(() => { copyBtn.textContent = 'Copy Code'; }, 1400);
      });
    }
  }
}
