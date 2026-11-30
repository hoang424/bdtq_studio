from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from scipy.cluster import hierarchy
import seaborn as sbn
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import (
    RFE,
    SelectKBest,
    chi2,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    silhouette_samples,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .datasets import (
    _detect_text_sep,
    get_columns_by_role_and_scale,
    get_sample_meta,
    infer_column_profiles,
    read_tabular_file,
    resolve_data_source,
)
from .diagnostics import run_data_audit
from .geo_helper import COUNTRY_GEO, render_bubble_map, render_choropleth, resolve_iso3_series
from .recommender import check_chart_guardrails, recommend_charts

OKABE_ITO = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#000000",
]

# Configure Vietnamese-capable font fallback cleanly
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

# In-memory cache keyed by execution hash
_NODE_CACHE: dict[str, dict[str, Any]] = {}


def _fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("ascii")
    plt.close(fig)
    return b64


def _apply_ch3_style(ax: plt.Axes, grid_axis: str = "y") -> None:
    sbn.despine(ax=ax, top=True, right=True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, color="#cbd5e1")
        ax.set_axisbelow(True)


def _apply_labels_and_legend(
    ax: plt.Axes,
    xlabel: str = "",
    ylabel: str = "",
    show_legend: bool = True,
) -> None:
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if not show_legend and ax.get_legend() is not None:
        ax.get_legend().remove()


def _append_axis_labels_code(
    lines: list[str],
    xlabel: str = "",
    ylabel: str = "",
    show_legend: bool = True,
    ax_var: str = "ax",
) -> None:
    if xlabel:
        lines.append(f"{ax_var}.set_xlabel({repr(xlabel)})")
    if ylabel:
        lines.append(f"{ax_var}.set_ylabel({repr(ylabel)})")
    if not show_legend:
        lines.append(f"if {ax_var}.get_legend() is not None: {ax_var}.get_legend().remove()")


def _parse_bins_list(bins_str: str) -> list[int]:
    out = []
    for part in str(bins_str or "").split(","):
        s = part.strip()
        if s.isdigit():
            out.append(max(2, min(100, int(s))))
    return out[:6] if len(out) >= 2 else [5, 10, 20]


def _limit_top_categories(s: pd.Series, max_colors: int = 5) -> tuple[pd.Series, bool]:
    s_str = s.fillna("Thiếu (NA)").astype(str)
    vc = s_str.value_counts()
    if len(vc) <= max_colors:
        return s_str, False
    top_cats = set(vc.head(max_colors - 1).index.tolist())
    return s_str.where(s_str.isin(top_cats), "Khác"), True


def _df_preview_payload(df: pd.DataFrame, max_rows: int = 12) -> dict[str, Any]:
    sub = df.head(max_rows).copy()
    rows = []
    for _, row in sub.iterrows():
        rows.append(
            [
                "" if pd.isna(v) else (f"{v:.4g}" if isinstance(v, (float, np.floating)) else str(v))
                for v in row.tolist()
            ]
        )
    return {
        "columns": [str(c) for c in sub.columns],
        "rows": rows,
        "total_rows": int(len(df)),
        "total_cols": int(df.shape[1]),
    }


def _pick_default_num(groups: dict[str, list[str]], idx: int = 0) -> str:
    pool = groups["numeric_features"] or groups["numeric_all"]
    if not pool:
        return ""
    skip = {"year", "nam", "năm", "lat", "latitude", "vi_do", "lon", "lng", "longitude", "kinh_do"}
    preferred = [c for c in pool if c.lower() not in skip]
    eff = preferred or pool
    return eff[min(idx, len(eff) - 1)]


def _pick_default_cat(groups: dict[str, list[str]], profile: dict[str, Any], idx: int = 0) -> str:
    target = profile.get("target_col")
    pool = groups["categorical_all"]
    if target and target in pool and idx == 0:
        return target
    if not pool:
        return ""
    return pool[min(idx, len(pool) - 1)]


def _topological_sort(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    node_map = {n["id"]: n for n in nodes}
    parents: dict[str, list[str]] = {n["id"]: [] for n in nodes}
    children: dict[str, list[str]] = {n["id"]: [] for n in nodes}
    indeg = {n["id"]: 0 for n in nodes}

    for e in edges:
        src, dst = e.get("source"), e.get("target")
        if src in node_map and dst in node_map and src != dst:
            if src not in parents[dst]:
                parents[dst].append(src)
                children[src].append(dst)
                indeg[dst] += 1

    queue = [nid for nid, d in indeg.items() if d == 0]
    order: list[dict[str, Any]] = []
    while queue:
        nid = queue.pop(0)
        order.append(node_map[nid])
        for ch in children[nid]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                queue.append(ch)
    return order, parents


def _outlier_bounds(series: pd.Series, rule: str, iqr_factor: float, sigma_k: float) -> tuple[float, float, str]:
    """Compute lower/upper outlier bounds using IQR or k-Sigma."""
    if rule == "3sigma":
        mu, sd = float(series.mean()), float(series.std())
        return mu - sigma_k * sd, mu + sigma_k * sd, f"{sigma_k:g}-Sigma"
    q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
    iqr = q3 - q1
    return q1 - iqr_factor * iqr, q3 + iqr_factor * iqr, f"IQR×{iqr_factor:g}"


def _resolve_error_num_cols(df: pd.DataFrame, profile: dict[str, Any], raw_cols: Any, limit: int = 6) -> list[str]:
    """Resolve valid numeric columns for error inspection."""
    groups = get_columns_by_role_and_scale(profile)
    cols = [c for c in (raw_cols or []) if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if cols:
        return cols[:limit]
    pool = groups["numeric_features"] or groups["numeric_all"]
    return [c for c in pool if c in df.columns and df[c].dropna().shape[0] >= 4][:limit]


def _resolve_error_target_col(df: pd.DataFrame, profile: dict[str, Any], raw_target: Any) -> str:
    """Resolve categorical target column for class imbalance inspection."""
    groups = get_columns_by_role_and_scale(profile)
    cand = str(raw_target or "").strip()
    if cand and cand in df.columns:
        return cand
    t = profile.get("target_col")
    if t and t in df.columns and t in groups["categorical_all"]:
        return t
    for c in groups["categorical_all"]:
        if 2 <= df[c].dropna().nunique() <= 15:
            return c
    return groups["categorical_all"][0] if groups["categorical_all"] else ""


def _build_error_overview(
    df: pd.DataFrame, profile: dict[str, Any], draw_chart: bool, custom_title: str
) -> dict[str, Any]:
    groups = get_columns_by_role_and_scale(profile)
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    total_cells = max(n_rows * n_cols, 1)
    n_miss_cells = int(df.isna().sum().sum())
    n_miss_rows = int(df.isna().any(axis=1).sum()) if n_rows else 0
    n_dups = int(df.duplicated().sum()) if n_rows else 0
    n_clean_rows = int((~df.duplicated() & ~df.isna().any(axis=1)).sum()) if n_rows else 0
    bad_struct_cols = groups["empty_cols"] + groups["id_cols"]

    miss_pct_ser = (df.isna().mean() * 100.0).sort_values(ascending=False) if n_rows else pd.Series(dtype=float)
    miss_col_cnt = int((miss_pct_ser > 0).sum())

    num_cols = [c for c in (groups["numeric_features"] or groups["numeric_all"]) if df[c].dropna().shape[0] >= 4]
    out_counts: dict[str, int] = {}
    skew_vals: dict[str, float] = {}
    for c in num_cols:
        s = df[c].dropna()
        low, high, _ = _outlier_bounds(s, "iqr", 1.5, 3.0)
        out_counts[c] = int(((s < low) | (s > high)).sum())
        if len(s) >= 8 and float(s.std()) > 0:
            skew_vals[c] = round(float(s.skew()), 2)

    out_col_cnt = sum(1 for v in out_counts.values() if v > 0)
    skew_col_cnt = sum(1 for v in skew_vals.values() if abs(v) >= 1.0)

    table_rows = [
        ["Tổng kích thước bảng", f"{n_rows} × {n_cols}", f"{total_cells} ô dữ liệu", "Thông tin"],
        ["Ô dữ liệu bị thiếu (Missing)", str(n_miss_cells), f"{round(n_miss_cells / total_cells * 100, 2)}% toàn bảng ({miss_col_cnt} cột)", "Cần xử lý" if n_miss_cells > 0 else "Sạch"],
        ["Dòng dữ liệu trùng lặp", str(n_dups), f"{round(n_dups / max(n_rows, 1) * 100, 2)}% số dòng", "Cần xử lý" if n_dups > 0 else "Sạch"],
        ["Cột thừa (Rỗng / ID)", str(len(bad_struct_cols)), ", ".join(bad_struct_cols[:5]) or "Không có", "Nên loại bỏ" if bad_struct_cols else "Sạch"],
        ["Ngoại lai (Quy tắc IQR×1.5)", f"{sum(out_counts.values())} điểm", f"Xuất hiện ở {out_col_cnt}/{len(num_cols)} cột số", "Cần lưu ý" if out_col_cnt > 0 else "Ổn định"],
        ["Độ lệch mạnh (|Skew| ≥ 1)", f"{skew_col_cnt} cột", ", ".join(f"{k} ({v})" for k, v in skew_vals.items() if abs(v) >= 1.0)[:60] or "Không có", "Cân nhắc Log/IQR" if skew_col_cnt > 0 else "Cân đối"],
    ]

    img_b64 = None
    if draw_chart:
        fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6))
        # (1) Missing % top cols
        top_miss = miss_pct_ser[miss_pct_ser > 0].head(8)
        if len(top_miss) > 0:
            bars = axes[0, 0].barh(top_miss.index[::-1].astype(str), top_miss.values[::-1], color="#dc2626", alpha=0.85)
            axes[0, 0].bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
            axes[0, 0].set_xlim(0, max(15.0, float(top_miss.max()) * 1.18))
        else:
            axes[0, 0].text(0.5, 0.5, "Không có ô thiếu (0% Missing)", ha="center", va="center", color="#047857", fontweight="bold", transform=axes[0, 0].transAxes)
        axes[0, 0].set_title("1. Tỷ lệ dữ liệu thiếu (% Missing)", fontsize=10, fontweight="bold")
        _apply_ch3_style(axes[0, 0], "x")

        # (2) Row quality split
        miss_only = max(0, n_rows - n_clean_rows - n_dups)
        q_labels = ["Hợp lệ hoàn toàn", "Có Missing", "Trùng lặp"]
        q_vals = [n_clean_rows, miss_only, n_dups]
        q_cols = ["#009E73", "#f59e0b", "#dc2626"]
        qb = axes[0, 1].bar(q_labels, q_vals, color=q_cols, alpha=0.88)
        axes[0, 1].bar_label(qb, padding=2, fontsize=8.5)
        axes[0, 1].set_title("2. Chất lượng từng dòng dữ liệu", fontsize=10, fontweight="bold")
        _apply_ch3_style(axes[0, 1], "y")

        # (3) Outliers by numeric col
        top_out = sorted(out_counts.items(), key=lambda kv: kv[1], reverse=True)[:6]
        if top_out:
            o_names = [k for k, _ in top_out][::-1]
            o_vals = [v for _, v in top_out][::-1]
            ob = axes[1, 0].barh(o_names, o_vals, color="#0284c7", alpha=0.85)
            axes[1, 0].bar_label(ob, padding=3, fontsize=8)
        else:
            axes[1, 0].text(0.5, 0.5, "Không có cột định lượng phù hợp", ha="center", va="center", color="#64748b", transform=axes[1, 0].transAxes)
        axes[1, 0].set_title("3. Số điểm ngoại lai theo cột (IQR)", fontsize=10, fontweight="bold")
        _apply_ch3_style(axes[1, 0], "x")

        # (4) Skewness
        top_sk = sorted(skew_vals.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
        if top_sk:
            s_names = [k for k, _ in top_sk][::-1]
            s_vals = [v for _, v in top_sk][::-1]
            s_colors = ["#dc2626" if abs(v) >= 1.0 else ("#f59e0b" if abs(v) >= 0.5 else "#009E73") for v in s_vals]
            axes[1, 1].barh(s_names, s_vals, color=s_colors, alpha=0.88)
            axes[1, 1].axvline(-1.0, color="#dc2626", linestyle="--", linewidth=1)
            axes[1, 1].axvline(1.0, color="#dc2626", linestyle="--", linewidth=1)
            axes[1, 1].axvline(0.0, color="#64748b", linewidth=0.8)
        else:
            axes[1, 1].text(0.5, 0.5, "Chưa đủ dữ liệu tính độ lệch", ha="center", va="center", color="#64748b", transform=axes[1, 1].transAxes)
        axes[1, 1].set_title("4. Hệ số lệch Skewness (ngưỡng ±1.0)", fontsize=10, fontweight="bold")
        _apply_ch3_style(axes[1, 1], "x")

        fig.suptitle(custom_title or "Tổng hợp kiểm tra dữ liệu lỗi (Ch4.1 EDA)", fontsize=12, fontweight="bold", y=1.01)
        fig.tight_layout()
        img_b64 = _fig_to_base64(fig)

    return {
        "kpis": [
            {"label": "Ô Missing", "value": str(n_miss_cells), "tone": "red" if n_miss_cells else "green"},
            {"label": "Dòng trùng", "value": str(n_dups), "tone": "amber" if n_dups else "green"},
            {"label": "Cột ngoại lai", "value": str(out_col_cnt), "tone": "amber" if out_col_cnt else "green"},
            {"label": "Cột lệch mạnh", "value": str(skew_col_cnt), "tone": "amber" if skew_col_cnt else "green"},
        ],
        "summary_note": f"Tổng quan chất lượng: {n_clean_rows}/{n_rows} dòng sạch hoàn toàn; {miss_col_cnt} cột thiếu dữ liệu; {out_col_cnt} cột có ngoại lai IQR.",
        "table": {"columns": ["Chỉ tiêu kiểm tra", "Số lượng", "Chi tiết / Tỷ lệ", "Đánh giá"], "rows": table_rows},
        "image_base64": img_b64,
        "subtitle": f"Tổng hợp lỗi ({n_miss_cells} Missing, {n_dups} trùng)",
    }


def _build_error_missing(df: pd.DataFrame, draw_chart: bool, custom_title: str) -> dict[str, Any]:
    n_rows = int(df.shape[0])
    miss_cnt = df.isna().sum()
    miss_pct = (df.isna().mean() * 100.0).round(2)
    sorted_cols = miss_cnt.sort_values(ascending=False).index.tolist()

    rows = []
    for c in sorted_cols:
        cnt = int(miss_cnt[c])
        pct = float(miss_pct[c])
        if cnt == 0 and len(rows) >= 10:
            continue
        lvl = "Nghiêm trọng (>50%)" if pct > 50 else ("Trung bình" if cnt > 0 else "Sạch")
        hint = "Cân nhắc bỏ cột" if pct > 50 else ("Điền Median/Mode" if cnt > 0 else "Giữ nguyên")
        rows.append([str(c), str(cnt), f"{pct:.2f}%", lvl, hint])

    miss_cols_only = [c for c in sorted_cols if int(miss_cnt[c]) > 0]
    total_miss = int(miss_cnt.sum())
    miss_rows = int(df.isna().any(axis=1).sum()) if n_rows else 0

    img_b64 = None
    if draw_chart:
        fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), gridspec_kw={"width_ratios": [1.0, 1.35]})
        plot_cols = miss_cols_only[:12] if miss_cols_only else list(df.columns)[:8]
        vals = [float(miss_pct[c]) for c in plot_cols]
        if miss_cols_only:
            bars = axes[0].barh([str(c) for c in plot_cols][::-1], vals[::-1], color="#dc2626", alpha=0.86)
            axes[0].bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
            axes[0].axvline(50.0, color="#b45309", linestyle="--", linewidth=1.1, label="Ngưỡng 50%")
            axes[0].set_xlim(0, max(58.0, max(vals) * 1.18))
            axes[0].legend(frameon=False, fontsize=8)
        else:
            axes[0].text(0.5, 0.5, "Dữ liệu đầy đủ (0% Missing)", ha="center", va="center", color="#047857", fontweight="bold", transform=axes[0].transAxes)
        axes[0].set_title("Tỷ lệ % dữ liệu thiếu theo cột", fontsize=10, fontweight="bold")
        axes[0].set_xlabel("% Missing")
        _apply_ch3_style(axes[0], "x")

        # Missing matrix heatmap (subsample evenly to max 250 rows)
        hm_df = df[plot_cols] if plot_cols else df
        if len(hm_df) > 250:
            idx = np.linspace(0, len(hm_df) - 1, 250, dtype=int)
            hm_df = hm_df.iloc[idx]
        sbn.heatmap(hm_df.isna().astype(int), cmap="Reds", vmin=0, vmax=1, cbar=False, yticklabels=False, ax=axes[1])
        axes[1].set_title(f"Ma trận vị trí ô thiếu (đỏ = Missing, n={len(hm_df)} dòng mẫu)", fontsize=10, fontweight="bold")
        axes[1].set_xlabel("Cột dữ liệu")
        axes[1].tick_params(axis="x", rotation=30, labelsize=8)
        fig.suptitle(custom_title or "Kiểm tra dữ liệu bị thiếu (Ch4.1 Slide 6)", fontsize=11.5, fontweight="bold", y=1.02)
        fig.tight_layout()
        img_b64 = _fig_to_base64(fig)

    return {
        "kpis": [
            {"label": "Tổng ô Missing", "value": str(total_miss), "tone": "red" if total_miss else "green"},
            {"label": "Cột có Missing", "value": f"{len(miss_cols_only)}/{df.shape[1]}", "tone": "amber" if miss_cols_only else "green"},
            {"label": "Dòng bị ảnh hưởng", "value": f"{miss_rows}/{n_rows}", "tone": "amber" if miss_rows else "green"},
        ],
        "summary_note": (
            f"Phát hiện {total_miss} ô thiếu tại {len(miss_cols_only)} cột (ảnh hưởng {miss_rows}/{n_rows} dòng)."
            if total_miss else "Toàn bộ bảng dữ liệu đầy đủ, không có giá trị bị thiếu."
        ),
        "table": {"columns": ["Cột", "Số ô thiếu", "Tỷ lệ %", "Mức độ", "Gợi ý xử lý"], "rows": rows},
        "image_base64": img_b64,
        "subtitle": f"Missing: {total_miss} ô ({len(miss_cols_only)} cột)",
    }


def _build_error_outliers(
    df: pd.DataFrame, profile: dict[str, Any], params: dict[str, Any], draw_chart: bool, custom_title: str
) -> tuple[dict[str, Any], list[str]]:
    rule = str(params.get("outlier_rule") or "iqr")
    style = str(params.get("outlier_chart_style") or "boxplot")
    iqr_factor = float(params.get("iqr_factor", 1.5))
    sigma_k = float(params.get("sigma_k", 3.0))
    cols = _resolve_error_num_cols(df, profile, params.get("columns"), limit=6)
    if not cols:
        raise ValueError("Không có cột định lượng đủ dữ liệu (≥ 4 dòng hợp lệ) để kiểm tra ngoại lai.")

    # When user didn't pick specific columns, prioritize columns that actually contain outliers
    if not params.get("columns"):
        groups = get_columns_by_role_and_scale(profile)
        all_num = [c for c in (groups["numeric_features"] or groups["numeric_all"]) if c in df.columns and df[c].dropna().shape[0] >= 4]
        scored = []
        for c in all_num:
            s = df[c].dropna()
            low, high, _ = _outlier_bounds(s, rule, iqr_factor, sigma_k)
            cnt = int(((s < low) | (s > high)).sum())
            scored.append((cnt > 0, cnt, c))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        cols = [c for _, _, c in scored[:6]]

    rows = []
    total_out = 0
    out_cols = 0
    bounds_map: dict[str, tuple[float, float, str, int]] = {}
    for c in cols:
        s = df[c].dropna()
        low, high, rule_lbl = _outlier_bounds(s, rule, iqr_factor, sigma_k)
        mask = (df[c] < low) | (df[c] > high)
        out_vals = df.loc[mask, c].dropna()
        cnt = int(len(out_vals))
        total_out += cnt
        if cnt > 0:
            out_cols += 1
        bounds_map[c] = (low, high, rule_lbl, cnt)
        sample_str = ", ".join(f"{float(v):.4g} (dòng {i})" for i, v in out_vals.head(12).items()) or "Không có"
        rows.append([c, rule_lbl, f"{low:.4g}", f"{high:.4g}", str(cnt), f"{round(cnt / max(len(s), 1) * 100, 2)}%", sample_str])

    img_b64 = None
    if draw_chart:
        plot_cols = cols[:4]
        n_p = len(plot_cols)
        fig, axes = plt.subplots(1, n_p, figsize=(max(6.4, 3.3 * n_p), 4.0))
        if n_p == 1:
            axes = [axes]
        for ax, c in zip(axes, plot_cols):
            s = df[c].dropna()
            low, high, rule_lbl, cnt = bounds_map[c]
            if style == "scatter":
                is_out = (s < low) | (s > high)
                x_pos = np.arange(len(s))
                ax.scatter(x_pos[~is_out], s[~is_out], color="#0072B2", alpha=0.65, s=22, label="Bình thường")
                if is_out.any():
                    ax.scatter(x_pos[is_out], s[is_out], color="#dc2626", edgecolor="white", s=48, zorder=4, label=f"Ngoại lai ({cnt})")
                ax.axhline(low, color="#dc2626", linestyle="--", linewidth=1.1)
                ax.axhline(high, color="#dc2626", linestyle="--", linewidth=1.1)
                ax.set_xlabel("Thứ tự dòng")
                ax.legend(frameon=False, fontsize=7.5)
            else:
                sbn.boxplot(y=s, color="#dbeafe", flierprops={"marker": "o", "markerfacecolor": "#dc2626", "markeredgecolor": "white", "markersize": 6}, ax=ax)
                ax.axhline(low, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.75)
                ax.axhline(high, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.75)
            ax.set_title(f"{c} ({cnt} ngoại lai)", fontsize=9.5, fontweight="bold")
            _apply_ch3_style(ax, "y")
        fig.suptitle(custom_title or f"Kiểm tra ngoại lai ({bounds_map[plot_cols[0]][2]}) — {'Scatter' if style == 'scatter' else 'Boxplot'}", fontsize=11, fontweight="bold", y=1.02)
        fig.tight_layout()
        img_b64 = _fig_to_base64(fig)

    rule_name = f"{sigma_k:g}-Sigma" if rule == "3sigma" else f"IQR×{iqr_factor:g}"
    return {
        "kpis": [
            {"label": "Quy tắc", "value": rule_name, "tone": "blue"},
            {"label": "Tổng điểm ngoại lai", "value": str(total_out), "tone": "red" if total_out else "green"},
            {"label": "Cột có ngoại lai", "value": f"{out_cols}/{len(cols)}", "tone": "amber" if out_cols else "green"},
        ],
        "summary_note": f"Kiểm tra {len(cols)} cột theo quy tắc {rule_name}: phát hiện {total_out} điểm ngoại lai tại {out_cols} cột.",
        "table": {"columns": ["Cột", "Quy tắc", "Ngưỡng dưới", "Ngưỡng trên", "Số ngoại lai", "Tỷ lệ %", "Mẫu ngoại lai"], "rows": rows},
        "image_base64": img_b64,
        "subtitle": f"Ngoại lai ({rule_name}): {total_out} điểm",
    }, cols


def _build_error_imbalance(df: pd.DataFrame, profile: dict[str, Any], params: dict[str, Any], draw_chart: bool, custom_title: str) -> tuple[dict[str, Any], str]:
    tcol = _resolve_error_target_col(df, profile, params.get("target_col"))
    if not tcol:
        raise ValueError("Chưa tìm thấy cột phân loại / nhãn mục tiêu phù hợp để kiểm tra mất cân bằng lớp.")

    vc = df[tcol].fillna("Missing (NA)").astype(str).value_counts()
    total = int(vc.sum())
    k = len(vc)
    expected_pct = round(100.0 / max(k, 1), 2)
    ratio = round(float(vc.iloc[0] / max(vc.iloc[-1], 1)), 2) if k >= 2 else 1.0
    status_txt = "Mất cân bằng rõ rệt" if ratio >= 1.5 else "Tương đối cân bằng"

    rows = []
    for label, cnt in vc.items():
        pct = round(float(cnt / max(total, 1) * 100.0), 2)
        diff = round(pct - expected_pct, 2)
        rows.append([str(label), str(int(cnt)), f"{pct:.2f}%", f"{diff:+.2f}%"])

    img_b64 = None
    if draw_chart:
        top_vc = vc.head(10)
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        colors = [OKABE_ITO[i % len(OKABE_ITO)] for i in range(len(top_vc))]
        bars = ax.bar(top_vc.index.astype(str), top_vc.values, color=colors, alpha=0.9)
        ax.bar_label(bars, labels=[f"{v} ({v/max(total,1)*100:.1f}%)" for v in top_vc.values], padding=3, fontsize=8.5)
        if k >= 2:
            ax.axhline(total / k, color="#dc2626", linestyle="--", linewidth=1.2, label=f"Mức cân bằng đều ({total/k:.1f} dòng/lớp)")
            ax.legend(frameon=False, fontsize=8.5)
        ax.set_title(custom_title or f"Phân bố các lớp của '{tcol}' (Tỷ lệ {ratio}:1 — {status_txt})", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Số lượng quan sát")
        ax.tick_params(axis="x", rotation=20 if len(top_vc) > 4 else 0)
        ax.set_ylim(0, max(top_vc.values) * 1.18 if len(top_vc) else 1)
        _apply_ch3_style(ax, "y")
        fig.tight_layout()
        img_b64 = _fig_to_base64(fig)

    return {
        "kpis": [
            {"label": "Biến kiểm tra", "value": tcol, "tone": "blue"},
            {"label": "Số lớp", "value": str(k), "tone": "blue"},
            {"label": "Tỷ lệ Max/Min", "value": f"{ratio}:1", "tone": "red" if ratio >= 1.5 else "green"},
        ],
        "summary_note": f"Cột '{tcol}' có {k} lớp, tỷ lệ giữa lớp nhiều nhất và ít nhất là {ratio}:1 ({status_txt}).",
        "table": {"columns": ["Nhãn lớp", "Số lượng", "Tỷ lệ %", f"Chênh vs cân bằng ({expected_pct}%)"], "rows": rows},
        "image_base64": img_b64,
        "subtitle": f"Mất cân bằng ({tcol}): {ratio}:1",
    }, tcol


def _build_error_duplicates(df: pd.DataFrame, profile: dict[str, Any], draw_chart: bool, custom_title: str) -> dict[str, Any]:
    groups = get_columns_by_role_and_scale(profile)
    n_rows = int(df.shape[0])
    dup_mask = df.duplicated(keep="first") if n_rows else pd.Series(dtype=bool)
    n_dups = int(dup_mask.sum()) if n_rows else 0
    n_clean = int((~dup_mask & ~df.isna().any(axis=1)).sum()) if n_rows else 0
    n_miss_only = max(0, n_rows - n_clean - n_dups)

    rows = [
        ["Dòng hợp lệ hoàn toàn (không trùng, không thiếu)", str(n_clean), f"{round(n_clean / max(n_rows, 1) * 100, 2)}%"],
        ["Dòng không trùng nhưng có ô Missing", str(n_miss_only), f"{round(n_miss_only / max(n_rows, 1) * 100, 2)}%"],
        ["Dòng trùng lặp hoàn toàn (Duplicate)", str(n_dups), f"{round(n_dups / max(n_rows, 1) * 100, 2)}%"],
        ["Cột rỗng hoàn toàn (Empty / Unnamed)", str(len(groups["empty_cols"])), ", ".join(groups["empty_cols"]) or "Không có"],
        ["Cột chỉ số / ID (không mang tính phân tích)", str(len(groups["id_cols"])), ", ".join(groups["id_cols"]) or "Không có"],
    ]

    extra_table = _df_preview_payload(df[dup_mask], max_rows=8) if n_dups > 0 else None

    img_b64 = None
    if draw_chart:
        fig, ax = plt.subplots(figsize=(7.6, 3.9))
        labels = ["Trùng lặp", "Có Missing", "Hợp lệ hoàn toàn"]
        vals = [n_dups, n_miss_only, n_clean]
        colors = ["#dc2626", "#f59e0b", "#009E73"]
        bars = ax.barh(labels, vals, color=colors, alpha=0.88)
        ax.bar_label(bars, labels=[f"{v} ({v/max(n_rows,1)*100:.1f}%)" for v in vals], padding=4, fontsize=8.5)
        ax.set_xlim(0, max(vals) * 1.25 if max(vals) > 0 else 1)
        ax.set_title(custom_title or "Kiểm tra dòng trùng lặp & chất lượng bản ghi", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Số dòng")
        _apply_ch3_style(ax, "x")
        fig.tight_layout()
        img_b64 = _fig_to_base64(fig)

    bad_cols = len(groups["empty_cols"]) + len(groups["id_cols"])
    return {
        "kpis": [
            {"label": "Dòng trùng lặp", "value": str(n_dups), "tone": "red" if n_dups else "green"},
            {"label": "Dòng sạch hoàn toàn", "value": f"{n_clean}/{n_rows}", "tone": "green"},
            {"label": "Cột rỗng / ID", "value": str(bad_cols), "tone": "amber" if bad_cols else "green"},
        ],
        "summary_note": f"Có {n_dups} dòng trùng lặp ({round(n_dups / max(n_rows, 1) * 100, 2)}%) và {bad_cols} cột rỗng/ID.",
        "table": {"columns": ["Hạng mục chất lượng", "Số lượng", "Chi tiết / Tỷ lệ"], "rows": rows},
        "extra_table": extra_table,
        "image_base64": img_b64,
        "subtitle": f"Trùng lặp: {n_dups} dòng | Cột thừa: {bad_cols}",
    }


def _build_error_skewness(df: pd.DataFrame, profile: dict[str, Any], params: dict[str, Any], draw_chart: bool, custom_title: str) -> tuple[dict[str, Any], list[str]]:
    cols = _resolve_error_num_cols(df, profile, params.get("columns"), limit=10)
    valid_cols = [c for c in cols if df[c].dropna().std() > 0]
    if not valid_cols:
        raise ValueError("Không có cột định lượng có phương sai > 0 để tính độ lệch Skewness.")

    items = []
    for c in valid_cols:
        s = df[c].dropna()
        sk = round(float(s.skew()), 3)
        mu, med = round(float(s.mean()), 3), round(float(s.median()), 3)
        if sk >= 1.0:
            cls, hint = "Lệch phải mạnh", "Nên Log1p / Clip IQR / dùng Median"
        elif sk <= -1.0:
            cls, hint = "Lệch trái mạnh", "Nên Clip IQR / kiểm tra đáy"
        elif abs(sk) >= 0.5:
            cls, hint = "Lệch nhẹ", "Theo dõi thêm khi vẽ"
        else:
            cls, hint = "Gần đối xứng", "Phù hợp Mean / 3-Sigma"
        items.append((c, mu, med, sk, cls, hint))

    items.sort(key=lambda t: abs(t[3]), reverse=True)
    rows = [[c, f"{mu:.4g}", f"{med:.4g}", f"{sk:.3f}", cls, hint] for c, mu, med, sk, cls, hint in items]
    strong_cnt = sum(1 for item in items if abs(item[3]) >= 1.0)

    img_b64 = None
    if draw_chart:
        fig, ax = plt.subplots(figsize=(7.8, max(3.6, 0.45 * len(items) + 1.8)))
        names = [it[0] for it in items][::-1]
        sk_vals = [it[3] for it in items][::-1]
        colors = ["#dc2626" if abs(v) >= 1.0 else ("#f59e0b" if abs(v) >= 0.5 else "#009E73") for v in sk_vals]
        bars = ax.barh(names, sk_vals, color=colors, alpha=0.88)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8.5)
        ax.axvline(-1.0, color="#dc2626", linestyle="--", linewidth=1.1, label="Ngưỡng lệch mạnh (±1.0)")
        ax.axvline(1.0, color="#dc2626", linestyle="--", linewidth=1.1)
        ax.axvline(0.0, color="#475569", linewidth=0.9)
        pad = max(1.4, max(abs(v) for v in sk_vals) * 1.25)
        ax.set_xlim(-pad, pad)
        ax.legend(frameon=False, fontsize=8.5)
        ax.set_title(custom_title or "Kiểm tra độ lệch phân phối (Skewness)", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Hệ số Skewness")
        _apply_ch3_style(ax, "x")
        fig.tight_layout()
        img_b64 = _fig_to_base64(fig)

    return {
        "kpis": [
            {"label": "Số cột kiểm tra", "value": str(len(items)), "tone": "blue"},
            {"label": "Lệch mạnh (|Skew|≥1)", "value": str(strong_cnt), "tone": "red" if strong_cnt else "green"},
        ],
        "summary_note": f"Có {strong_cnt}/{len(items)} cột lệch mạnh (|Skewness| ≥ 1.0). Đỏ: lệch mạnh, Vàng: lệch nhẹ, Xanh: gần đối xứng.",
        "table": {"columns": ["Cột", "Mean", "Median", "Skewness", "Phân loại", "Gợi ý xử lý"], "rows": rows},
        "image_base64": img_b64,
        "subtitle": f"Độ lệch: {strong_cnt}/{len(items)} cột lệch mạnh",
    }, [it[0] for it in items]


def _execute_error_viz(df_in: pd.DataFrame, profile_in: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    error_type = str(params.get("error_type") or "overview")
    output_mode = str(params.get("output_mode") or "both")
    if output_mode not in ("table", "chart", "both"):
        output_mode = "both"
    draw_chart = output_mode in ("chart", "both")
    show_table = output_mode in ("table", "both")
    custom_title = str(params.get("title") or "").strip()

    code_ctx: dict[str, Any] = {
        "error_type": error_type,
        "output_mode": output_mode,
        "outlier_rule": str(params.get("outlier_rule") or "iqr"),
        "outlier_chart_style": str(params.get("outlier_chart_style") or "boxplot"),
        "iqr_factor": float(params.get("iqr_factor", 1.5)),
        "sigma_k": float(params.get("sigma_k", 3.0)),
    }

    if error_type == "missing":
        res = _build_error_missing(df_in, draw_chart, custom_title)
    elif error_type == "outliers":
        res, resolved_cols = _build_error_outliers(df_in, profile_in, params, draw_chart, custom_title)
        code_ctx["resolved_cols"] = resolved_cols
    elif error_type == "imbalance":
        res, resolved_target = _build_error_imbalance(df_in, profile_in, params, draw_chart, custom_title)
        code_ctx["resolved_target"] = resolved_target
    elif error_type == "duplicates":
        res = _build_error_duplicates(df_in, profile_in, draw_chart, custom_title)
    elif error_type == "skewness":
        res, resolved_cols = _build_error_skewness(df_in, profile_in, params, draw_chart, custom_title)
        code_ctx["resolved_cols"] = resolved_cols
    else:
        res = _build_error_overview(df_in, profile_in, draw_chart, custom_title)
        code_ctx["error_type"] = "overview"

    ui_payload = {
        "kind": "error_viz_result",
        "error_type": code_ctx["error_type"],
        "output_mode": output_mode,
        "kpis": res["kpis"],
        "summary_note": res["summary_note"],
        "table": res["table"] if show_table else None,
        "extra_table": res.get("extra_table") if show_table else None,
        "image_base64": res["image_base64"] if draw_chart else None,
    }
    mode_tag = {"table": "Bảng", "chart": "Biểu đồ", "both": "Bảng & Biểu đồ"}[output_mode]
    return {
        "ui": ui_payload,
        "subtitle": f"{res['subtitle']} [{mode_tag}]",
        "warnings": [],
        "code_ctx": code_ctx,
    }


def _generate_error_viz_code(
    in_var: str, params: dict[str, Any], context: dict[str, Any]
) -> tuple[str, list[str], set[str]]:
    etype = str(context.get("error_type") or params.get("error_type") or "overview")
    mode = str(context.get("output_mode") or params.get("output_mode") or "both")
    want_table = mode in ("table", "both")
    want_chart = mode in ("chart", "both")
    imports: set[str] = {"pd"}
    if want_chart:
        imports.update({"plt", "sbn", "np"})

    lines: list[str] = []
    title_str = str(params.get("title") or "").strip()

    if etype == "missing":
        md = "### Kiểm tra dữ liệu lỗi: Dữ liệu bị thiếu (Missing)"
        if want_table:
            lines.extend([
                "miss_tbl = pd.DataFrame({",
                f"    'so_o_thieu': {in_var}.isna().sum(),",
                f"    'ty_le_%': ({in_var}.isna().mean() * 100).round(2),",
                "}).sort_values('so_o_thieu', ascending=False)",
                "print('Tổng ô Missing:', int(miss_tbl['so_o_thieu'].sum()))",
                "miss_tbl",
            ])
        if want_chart:
            lines.extend([
                f"miss_pct = ({in_var}.isna().mean() * 100).sort_values(ascending=False)",
                "cols_plot = miss_pct[miss_pct > 0].index.tolist()[:12] or list(" + in_var + ".columns)[:8]",
                "fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))",
                "if (miss_pct[cols_plot] > 0).any():",
                "    bars = axes[0].barh([str(c) for c in cols_plot[::-1]], miss_pct[cols_plot[::-1]].values, color='#dc2626')",
                "    axes[0].bar_label(bars, fmt='%.1f%%', padding=3)",
                "    axes[0].axvline(50, color='#b45309', linestyle='--', label='Ngưỡng 50%')",
                "else:",
                "    axes[0].text(0.5, 0.5, '0% Missing', ha='center', va='center', transform=axes[0].transAxes)",
                "axes[0].set_title('Tỷ lệ % dữ liệu thiếu')",
                f"sbn.heatmap({in_var}[cols_plot].head(250).isna().astype(int), cmap='Reds', vmin=0, vmax=1, cbar=False, yticklabels=False, ax=axes[1])",
                "axes[1].set_title('Ma trận vị trí ô thiếu (đỏ = Missing)')",
                f"fig.suptitle({repr(title_str or 'Kiểm tra dữ liệu thiếu (Missing)')}, fontweight='bold')",
                "plt.tight_layout()",
                "plt.show()",
            ])

    elif etype == "outliers":
        cols = context.get("resolved_cols") or []
        rule = str(context.get("outlier_rule") or "iqr")
        style = str(context.get("outlier_chart_style") or "boxplot")
        factor = float(context.get("iqr_factor", 1.5))
        sigma_k = float(context.get("sigma_k", 3.0))
        rule_lbl = f"{sigma_k:g}-Sigma" if rule == "3sigma" else f"IQR×{factor:g}"
        md = f"### Kiểm tra dữ liệu lỗi: Ngoại lai ({rule_lbl})"
        lines.append(f"cols = {cols}")
        if want_table:
            lines.append("out_rows = []")
            lines.append("for c in cols:")
            lines.append(f"    s = {in_var}[c].dropna()")
            if rule == "3sigma":
                lines.append("    mu, sd = s.mean(), s.std()")
                lines.append(f"    low, high = mu - {sigma_k} * sd, mu + {sigma_k} * sd")
            else:
                lines.append("    q1, q3 = s.quantile([0.25, 0.75])")
                lines.append("    iqr = q3 - q1")
                lines.append(f"    low, high = q1 - {factor} * iqr, q3 + {factor} * iqr")
            lines.extend([
                "    cnt = int(((s < low) | (s > high)).sum())",
                "    out_rows.append({'cot': c, 'nguong_duoi': round(low, 3), 'nguong_tren': round(high, 3), 'so_ngoai_lai': cnt})",
                "pd.DataFrame(out_rows)",
            ])
        if want_chart:
            plot_cols = cols[:4]
            lines.extend([
                f"plot_cols = {plot_cols}",
                "fig, axes = plt.subplots(1, len(plot_cols), figsize=(max(6.4, 3.2 * len(plot_cols)), 4))",
                "if len(plot_cols) == 1: axes = [axes]",
                "for ax, c in zip(axes, plot_cols):",
                f"    s = {in_var}[c].dropna()",
            ])
            if rule == "3sigma":
                lines.append(f"    low, high = s.mean() - {sigma_k} * s.std(), s.mean() + {sigma_k} * s.std()")
            else:
                lines.append("    q1, q3 = s.quantile([0.25, 0.75])")
                lines.append(f"    low, high = q1 - {factor} * (q3 - q1), q3 + {factor} * (q3 - q1)")
            if style == "scatter":
                lines.extend([
                    "    is_out = (s < low) | (s > high)",
                    "    x_idx = np.arange(len(s))",
                    "    ax.scatter(x_idx[~is_out], s[~is_out], color='#0072B2', alpha=0.65, s=20, label='Bình thường')",
                    "    ax.scatter(x_idx[is_out], s[is_out], color='#dc2626', s=45, label='Ngoại lai')",
                    "    ax.legend(frameon=False, fontsize=8)",
                ])
            else:
                lines.append("    sbn.boxplot(y=s, color='#dbeafe', flierprops={'markerfacecolor': '#dc2626'}, ax=ax)")
            lines.extend([
                "    ax.axhline(low, color='#dc2626', linestyle='--', linewidth=1)",
                "    ax.axhline(high, color='#dc2626', linestyle='--', linewidth=1)",
                "    ax.set_title(f'{c} ({int(((s < low) | (s > high)).sum())} lỗi)')",
                f"fig.suptitle({repr(title_str or f'Kiểm tra ngoại lai ({rule_lbl})')}, fontweight='bold')",
                "plt.tight_layout()",
                "plt.show()",
            ])

    elif etype == "imbalance":
        tcol = str(context.get("resolved_target") or "")
        md = f"### Kiểm tra dữ liệu lỗi: Mất cân bằng lớp (`{tcol}`)"
        lines.append(f"vc = {in_var}[{repr(tcol)}].fillna('Missing').astype(str).value_counts()")
        if want_table:
            lines.extend([
                "imb_tbl = pd.DataFrame({'so_luong': vc, 'ty_le_%': (vc / vc.sum() * 100).round(2)})",
                "print('Tỷ lệ Max/Min:', round(vc.iloc[0] / max(vc.iloc[-1], 1), 2))",
                "imb_tbl",
            ])
        if want_chart:
            lines.extend([
                "fig, ax = plt.subplots(figsize=(7.5, 4))",
                "bars = ax.bar([str(x) for x in vc.index[:10]], vc.values[:10], color='#0072B2')",
                "ax.bar_label(bars, padding=3)",
                "ax.axhline(vc.sum() / max(len(vc), 1), color='#dc2626', linestyle='--', label='Mức cân bằng đều')",
                f"ax.set_title({repr(title_str or f'Phân bố lớp của {tcol}')}, fontweight='bold')",
                "ax.legend(frameon=False)",
                "plt.tight_layout()",
                "plt.show()",
            ])

    elif etype == "duplicates":
        md = "### Kiểm tra dữ liệu lỗi: Dòng trùng lặp & chất lượng bản ghi"
        lines.extend([
            f"dup_mask = {in_var}.duplicated()",
            "n_dups = int(dup_mask.sum())",
            f"n_clean = int((~dup_mask & ~{in_var}.isna().any(axis=1)).sum())",
            f"n_miss_only = max(0, len({in_var}) - n_clean - n_dups)",
        ])
        if want_table:
            lines.extend([
                "print(f'Hợp lệ: {n_clean} | Có Missing: {n_miss_only} | Trùng lặp: {n_dups}')",
                f"if n_dups > 0: {in_var}[dup_mask].head(10)",
            ])
        if want_chart:
            lines.extend([
                "fig, ax = plt.subplots(figsize=(7.5, 3.8))",
                "bars = ax.barh(['Trùng lặp', 'Có Missing', 'Hợp lệ'], [n_dups, n_miss_only, n_clean], color=['#dc2626', '#f59e0b', '#009E73'])",
                "ax.bar_label(bars, padding=4)",
                f"ax.set_title({repr(title_str or 'Tỷ trọng chất lượng dòng dữ liệu')}, fontweight='bold')",
                "plt.tight_layout()",
                "plt.show()",
            ])

    elif etype == "skewness":
        cols = context.get("resolved_cols") or []
        md = "### Kiểm tra dữ liệu lỗi: Độ lệch phân phối (Skewness)"
        lines.append(f"sk_cols = {cols}")
        lines.append(f"sk_ser = {in_var}[sk_cols].skew().sort_values(key=abs, ascending=False).round(3)")
        if want_table:
            lines.extend([
                f"skew_tbl = pd.DataFrame({{'mean': {in_var}[sk_cols].mean().round(3), 'median': {in_var}[sk_cols].median().round(3), 'skewness': sk_ser}})",
                "skew_tbl",
            ])
        if want_chart:
            lines.extend([
                "colors = ['#dc2626' if abs(v) >= 1 else ('#f59e0b' if abs(v) >= 0.5 else '#009E73') for v in sk_ser[::-1]]",
                "fig, ax = plt.subplots(figsize=(7.6, max(3.6, 0.45 * len(sk_ser) + 1.5)))",
                "bars = ax.barh([str(x) for x in sk_ser.index[::-1]], sk_ser.values[::-1], color=colors)",
                "ax.bar_label(bars, fmt='%.2f', padding=3)",
                "ax.axvline(-1.0, color='#dc2626', linestyle='--'); ax.axvline(1.0, color='#dc2626', linestyle='--')",
                f"ax.set_title({repr(title_str or 'Độ lệch Skewness theo cột (ngưỡng ±1.0)')}, fontweight='bold')",
                "plt.tight_layout()",
                "plt.show()",
            ])

    else:
        md = "### Kiểm tra dữ liệu lỗi: Tổng hợp chất lượng (EDA)"
        if want_table:
            lines.extend([
                f"summary_err = pd.DataFrame({{'missing_o': {in_var}.isna().sum(), 'missing_%': ({in_var}.isna().mean() * 100).round(2)}})",
                f"print('Số dòng trùng lặp:', int({in_var}.duplicated().sum()))",
                "summary_err[summary_err['missing_o'] > 0]",
            ])
        if want_chart:
            lines.extend([
                "fig, axes = plt.subplots(1, 2, figsize=(11, 4))",
                f"mp = ({in_var}.isna().mean() * 100).sort_values(ascending=False).head(8)",
                "axes[0].barh(mp.index[::-1].astype(str), mp.values[::-1], color='#dc2626')",
                "axes[0].set_title('Tỷ lệ % Missing theo cột')",
                f"num_c = {in_var}.select_dtypes(include='number').columns[:6]",
                f"sk = {in_var}[num_c].skew().fillna(0)",
                "axes[1].barh(sk.index.astype(str), sk.values, color='#0284c7')",
                "axes[1].axvline(-1.0, color='#dc2626', linestyle='--'); axes[1].axvline(1.0, color='#dc2626', linestyle='--')",
                "axes[1].set_title('Độ lệch Skewness (±1.0)')",
                f"fig.suptitle({repr(title_str or 'Tổng hợp kiểm tra dữ liệu lỗi')}, fontweight='bold')",
                "plt.tight_layout()",
                "plt.show()",
            ])

    return md, lines, imports


def _build_node_code(
    node_type: str,
    in_var: str,
    out_var: str,
    params: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any]:
    """Generate flat, clean, readable notebook Markdown + Python code matching executed behavior."""
    imports: set[str] = set()
    needs_okabe = False
    md = ""
    lines: list[str] = []

    if node_type == "data_source":
        imports.update({"pd"})
        rel_name = Path(context["source_path"]).name
        sep_mode = context.get("sep_mode", "auto")
        has_header = bool(context.get("has_header", True))
        col_names = str(context.get("col_names", "") or "")
        parsed_names = [x.strip() for x in col_names.split(",") if x.strip()]

        md = f"### 1. Nạp dữ liệu: `{context['source_name']}`"
        is_excel = rel_name.lower().endswith((".xlsx", ".xls"))
        hdr_arg = ", header=None" if not has_header else ""
        if is_excel:
            lines.append(f"{out_var} = pd.read_excel({repr(rel_name)}{hdr_arg})")
        else:
            sep_val = context.get("resolved_sep", ",")
            sep_arg = ""
            if sep_val == "\t":
                sep_arg = ", sep='\\t'"
            elif sep_val == ";":
                sep_arg = ", sep=';'"
            elif sep_val == r"\s+":
                sep_arg = ", sep=r'\\s+'"
            names_arg = f", names={parsed_names}" if (not has_header and parsed_names) else ""
            lines.append(f"{out_var} = pd.read_csv({repr(rel_name)}{sep_arg}{hdr_arg}{names_arg})")

        if not has_header and (is_excel or not parsed_names):
            if parsed_names:
                lines.append(f"{out_var}.columns = {parsed_names}[:{out_var}.shape[1]]")
            else:
                lines.append(f"{out_var}.columns = [f'col_{{i}}' for i in range({out_var}.shape[1])]")

        if params.get("auto_strip_empty"):
            lines.append(f"{out_var} = {out_var}.loc[:, ~({out_var}.columns.str.startswith('Unnamed:') & {out_var}.isna().all())]")
        lines.append(f"print('Kích thước:', {out_var}.shape)")
        lines.append(f"{out_var}.head()")

    elif node_type == "data_audit":
        imports.update({"pd"})
        md = "### 2. Chẩn đoán chất lượng dữ liệu (EDA)"
        lines.append(f"audit_df = pd.DataFrame({{")
        lines.append(f"    'dtype': {in_var}.dtypes.astype(str),")
        lines.append(f"    'missing_%': ({in_var}.isna().mean() * 100).round(2),")
        lines.append(f"    'nunique': {in_var}.nunique()")
        lines.append(f"}})")
        lines.append(f"print('Số dòng trùng lặp:', {in_var}.duplicated().sum())")
        lines.append("audit_df")

    elif node_type == "error_viz":
        md, code_lines, req_imports = _generate_error_viz_code(in_var, params, context)
        imports.update(req_imports)
        lines.extend(code_lines)

    elif node_type == "filter_compute":
        imports.update({"pd"})
        md = "### Tiền xử lý: Lọc dòng & Tính cột mới"
        lines.append(f"{out_var} = {in_var}.copy()")
        f_col = context.get("filter_col", "")
        f_op = params.get("filter_op", "none")
        if f_col and f_op != "none":
            v1 = context.get("filter_v1")
            v2 = context.get("filter_v2")
            if f_op == "between" and v1 is not None and v2 is not None:
                lines.append(f"{out_var} = {out_var}[{out_var}[{repr(f_col)}].between({repr(v1)}, {repr(v2)})].reset_index(drop=True)")
            elif v1 is not None:
                lines.append(f"{out_var} = {out_var}[{out_var}[{repr(f_col)}] {f_op} {repr(v1)}].reset_index(drop=True)")
        new_col = str(params.get("new_col_name") or "").strip()
        src_col = context.get("source_col", "")
        math_op = params.get("math_op", "none")
        math_const = float(params.get("math_const", 1.0))
        op_sym = {"mul": "*", "div": "/", "add": "+", "sub": "-"}.get(math_op)
        if new_col and src_col and op_sym:
            lines.append(f"{out_var}[{repr(new_col)}] = {out_var}[{repr(src_col)}] {op_sym} {math_const}")
        if params.get("calc_mode") == "travel_time_km" and context.get("speed_col_eff"):
            sc = context["speed_col_eff"]
            unit = params.get("speed_unit", "knot")
            dist = float(params.get("distance_km", 9300.0))
            factor = 0.514 * 3.6 if unit == "knot" else (3.6 if unit == "m/s" else 1.0)
            lines.append(f"v_kmh = {out_var}[{repr(sc)}].mean() * {factor}")
            lines.append(f"total_hours = {dist} / v_kmh")
            lines.append("print(f'Thời gian di chuyển: {int(total_hours // 24)} ngày {total_hours % 24:.2f} giờ (tổng {total_hours:.2f} giờ)')")
        lines.append(f"print('Kích thước sau lọc/tính:', {out_var}.shape)")
        lines.append(f"{out_var}.head()")

    elif node_type == "desc_stats":
        imports.update({"pd"})
        cols = context.get("resolved_cols", [])
        md = "### Thống kê mô tả & Phân tích độ lệch (Mean - Median - Skewness)"
        lines.append(f"cols = {cols}")
        lines.append(f"stats_tbl = {in_var}[cols].describe().T")
        lines.append(f"stats_tbl['median'] = {in_var}[cols].median()")
        lines.append(f"stats_tbl['skew'] = {in_var}[cols].skew()")
        lines.append("for c in cols:")
        lines.append(f"    m, med, sk = {in_var}[c].mean(), {in_var}[c].median(), {in_var}[c].skew()")
        lines.append("    print(f'{c}: Mean={m:.3f}, Median={med:.3f}, Skewness={sk:.3f}')")
        lines.append("stats_tbl.round(3)")

    elif node_type == "clean_missing":
        imports.update({"pd"})
        md = "### Tiền xử lý: Làm sạch & Xử lý dữ liệu thiếu"
        drop_cols = context.get("resolved_drop_cols", [])
        strategy = params.get("missing_strategy", "none")
        drop_dups = bool(params.get("drop_duplicates", False))

        cur_expr = in_var
        if drop_cols:
            lines.append(f"{out_var} = {in_var}.drop(columns={drop_cols}, errors='ignore')")
            cur_expr = out_var
        else:
            lines.append(f"{out_var} = {in_var}.copy()")

        if drop_dups:
            lines.append(f"{out_var} = {out_var}.drop_duplicates()")

        if strategy == "drop_rows":
            lines.append(f"{out_var} = {out_var}.dropna().reset_index(drop=True)")
        elif strategy in ("impute_median_mode", "impute_mean_mode"):
            num_fn = "median" if strategy == "impute_median_mode" else "mean"
            lines.append(f"for col in {out_var}.select_dtypes(include='number').columns:")
            lines.append(f"    if {out_var}[col].isna().any():")
            lines.append(f"        {out_var}[col] = {out_var}[col].fillna({out_var}[col].{num_fn}())")
            lines.append(f"for col in {out_var}.select_dtypes(exclude='number').columns:")
            lines.append(f"    if {out_var}[col].isna().any():")
            lines.append(f"        {out_var}[col] = {out_var}[col].fillna({out_var}[col].mode(dropna=True).iloc[0])")
        elif strategy == "fill_constant":
            fill_val = params.get("fill_value", "Unknown")
            lines.append(f"for col in {out_var}.select_dtypes(include='number').columns:")
            lines.append(f"    {out_var}[col] = {out_var}[col].fillna(0)")
            lines.append(f"for col in {out_var}.select_dtypes(exclude='number').columns:")
            lines.append(f"    {out_var}[col] = {out_var}[col].fillna({repr(str(fill_val))})")

        lines.append(f"print('Sau làm sạch:', {out_var}.shape, '| Missing còn lại:', int({out_var}.isna().sum().sum()))")

    elif node_type == "outlier_handler":
        cols = context.get("resolved_cols", [])
        method = params.get("method", "clip_iqr")
        factor = float(params.get("iqr_factor", 1.5))
        sigma_k = float(params.get("sigma_k", 3.0))
        is_sigma = method.endswith("3sigma")
        is_detect = method.startswith("detect_")
        rule_lbl = f"{sigma_k:g}-Sigma" if is_sigma else f"IQR×{factor:g}"
        act_lbl = "Phát hiện" if is_detect else ("Cắt ngưỡng" if method.startswith("clip_") else "Loại bỏ")
        md = f"### Tiền xử lý: {act_lbl} ngoại lai ({rule_lbl})"
        lines.append(f"{out_var} = {in_var}.copy()")
        if cols:
            lines.append(f"for col in {cols}:")
            if is_sigma:
                lines.append(f"    mu, sd = {out_var}[col].mean(), {out_var}[col].std()")
                lines.append(f"    low, high = mu - {sigma_k} * sd, mu + {sigma_k} * sd")
            else:
                lines.append(f"    q1, q3 = {out_var}[col].quantile([0.25, 0.75])")
                lines.append(f"    iqr = q3 - q1")
                lines.append(f"    low, high = q1 - {factor} * iqr, q3 + {factor} * iqr")
            if is_detect:
                lines.append(f"    outliers = {out_var}.loc[({out_var}[col] < low) | ({out_var}[col] > high), col]")
                lines.append("    print(f'{col}: {len(outliers)} ngoại lai ngoài [{low:.3f}, {high:.3f}] ->', outliers.tolist()[:15])")
            elif method.startswith("clip_"):
                lines.append(f"    {out_var}[col] = {out_var}[col].clip(low, high)")
            else:
                lines.append(f"    {out_var} = {out_var}[{out_var}[col].between(low, high) | {out_var}[col].isna()].reset_index(drop=True)")
        lines.append(f"print('Kích thước sau xử lý ngoại lai:', {out_var}.shape)")

    elif node_type == "transform_scale":
        log_cols = context.get("resolved_log_cols", [])
        bin_col = params.get("bin_col") or ""
        scale_method = params.get("scale_method", "none")
        scale_cols = context.get("resolved_scale_cols", [])
        md = "### Tiền xử lý: Biến đổi & Chuẩn hóa dữ liệu"
        lines.append(f"{out_var} = {in_var}.copy()")
        if log_cols:
            imports.add("np")
            lines.append(f"for col in {log_cols}:")
            lines.append(f"    {out_var}[col] = np.log1p({out_var}[col].clip(lower=0))")
        if bin_col:
            imports.add("pd")
            n_bins = int(params.get("n_bins", 5))
            fn = "qcut" if params.get("bin_method") == "quantile" else "cut"
            extra = ", duplicates='drop'" if fn == "qcut" else ""
            lines.append(f"{out_var}['{bin_col}_bin'] = pd.{fn}({out_var}['{bin_col}'], q={n_bins}{extra}).astype(str)" if fn == "qcut" else f"{out_var}['{bin_col}_bin'] = pd.cut({out_var}['{bin_col}'], bins={n_bins}).astype(str)")
        if scale_method in ("standard", "minmax") and scale_cols:
            cls = "StandardScaler" if scale_method == "standard" else "MinMaxScaler"
            imports.add(cls)
            lines.append(f"scaler = {cls}()")
            lines.append(f"{out_var}[{scale_cols}] = scaler.fit_transform({out_var}[{scale_cols}].fillna({out_var}[{scale_cols}].median()))")
        lines.append(f"{out_var}.head()")

    elif node_type == "chart_advisor":
        cols = context.get("resolved_cols", [])
        if not cols:
            return {"markdown": "", "code": "", "imports": set(), "needs_okabe_ito": False}
        md = "### Thống kê mô tả các biến được chọn"
        lines.append(f"{in_var}[{cols}].describe(include='all').T")

    elif node_type == "dist_chart":
        ctype = params.get("chart_type", "histogram")
        x_col = context["x_col"]
        group_col = context.get("group_col", "")
        log_scale = bool(params.get("log_scale", False))
        xlabel = str(params.get("xlabel") or "")
        ylabel = str(params.get("ylabel") or "")
        show_legend = bool(params.get("show_legend", True))
        title = params.get("title") or f"Phân phối của {x_col}"
        md = f"### Biểu đồ phân phối: `{ctype}` ({x_col})"

        if ctype == "multi_bins_hist":
            imports.update({"plt", "sbn"})
            b_list = context.get("bins_list", [5, 10, 20])
            lines.append(f"bins_list = {b_list}")
            lines.append("fig, axes = plt.subplots(1, len(bins_list), figsize=(4.4 * len(bins_list), 4.2))")
            lines.append("for ax, b in zip(axes, bins_list):")
            lines.append(f"    sbn.histplot(data={in_var}, x='{x_col}', bins=b, kde=True, color='#0072B2', alpha=0.65, ax=ax)")
            if log_scale:
                lines.append("    ax.set_xscale('log')")
            lines.append("    ax.set_title(f'Bins = {b}', fontweight='bold')")
            _append_axis_labels_code(lines, xlabel, ylabel, True, "ax")
            if xlabel:
                idx_lbl = -2 if ylabel else -1
                lines[idx_lbl] = "    " + lines[idx_lbl]
            if ylabel:
                lines[-1] = "    " + lines[-1]
            lines.append("    sbn.despine(ax=ax)")
            lines.append(f"fig.suptitle({repr(title)}, fontweight='bold', y=1.03)")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")
        elif ctype == "multi_boxplot":
            imports.update({"plt", "sbn"})
            needs_okabe = True
            mcols = context.get("multi_cols", [x_col])
            lines.append(f"cols = {mcols}")
            lines.append("fig, axes = plt.subplots(1, len(cols), figsize=(max(7.5, 2.7 * len(cols)), 4.4))")
            lines.append("axes = [axes] if len(cols) == 1 else list(axes)")
            lines.append("for i, (ax, c) in enumerate(zip(axes, cols)):")
            if log_scale:
                lines.append(f"    s_c = {in_var}[c][{in_var}[c] > 0].dropna()")
                lines.append("    sbn.boxplot(y=s_c, color=OKABE_ITO[i % len(OKABE_ITO)], ax=ax)")
                lines.append("    ax.set_yscale('log')")
            else:
                lines.append(f"    sbn.boxplot(y={in_var}[c].dropna(), color=OKABE_ITO[i % len(OKABE_ITO)], ax=ax)")
            lines.append("    ax.set_title(c, fontweight='bold')")
            lines.append("    sbn.despine(ax=ax)")
            lines.append(f"    q1, q3 = {in_var}[c].quantile([0.25, 0.75]); iqr = q3 - q1")
            lines.append(f"    n_out = int((({in_var}[c] < q1 - 1.5 * iqr) | ({in_var}[c] > q3 + 1.5 * iqr)).sum())")
            lines.append("    print(f'{c}: {n_out} outlier (IQR)')")
            lines.append(f"fig.suptitle({repr(title)}, fontweight='bold', y=1.03)")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")
        elif ctype == "ridgeline":
            imports.update({"plt", "sbn"})
            needs_okabe = True
            rcol = context.get("ridge_col") or group_col
            if rcol:
                lines.append(f"cats = {in_var}['{rcol}'].dropna().astype(str).value_counts().index.tolist()[:6]")
                lines.append("fig, axes = plt.subplots(len(cats), 1, figsize=(8, max(3.6, 1.35 * len(cats))), sharex=True)")
                lines.append("axes = [axes] if len(cats) == 1 else list(axes)")
                lines.append("for i, (ax, cat) in enumerate(zip(axes, cats)):")
                lines.append(f"    sub = {in_var}[{in_var}['{rcol}'].astype(str) == cat]['{x_col}'].dropna()")
                lines.append("    if len(sub) >= 2 and sub.nunique() > 1:")
                lines.append("        sbn.kdeplot(x=sub, fill=True, alpha=0.65, color=OKABE_ITO[i % len(OKABE_ITO)], ax=ax)")
                lines.append("    ax.set_yticks([])")
                lines.append("    ax.set_ylabel(cat, rotation=0, ha='right', va='center', fontsize=9, fontweight='bold')")
                lines.append("    sbn.despine(ax=ax, left=True)")
                if xlabel:
                    lines.append(f"axes[-1].set_xlabel({repr(xlabel)}, fontweight='bold')")
                lines.append(f"fig.suptitle({repr(title)}, fontweight='bold', y=1.01)")
                lines.append("plt.tight_layout()")
                lines.append("plt.show()")
            else:
                lines.append("fig, ax = plt.subplots(figsize=(8, 4.6))")
                lines.append(f"sbn.kdeplot(data={in_var}, x='{x_col}', fill=True, alpha=0.5, color=OKABE_ITO[0], ax=ax)")
                lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
                _append_axis_labels_code(lines, xlabel, ylabel, show_legend)
                lines.append("sbn.despine()")
                lines.append("plt.tight_layout()")
                lines.append("plt.show()")
        elif ctype == "qq":
            imports.update({"plt", "sbn", "stats"})
            lines.append(f"fig, ax = plt.subplots(figsize=(7, 4.5))")
            lines.append(f"vals = {in_var}['{x_col}'].dropna()")
            if log_scale:
                imports.add("np")
                lines.append("vals = np.log1p(vals[vals >= 0])")
            lines.append(f"stats.probplot(vals, dist='norm', plot=ax)")
            lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
            _append_axis_labels_code(lines, xlabel, ylabel, show_legend)
            lines.append("sbn.despine()")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")
        else:
            imports.update({"plt", "sbn"})
            needs_okabe = True
            lines.append("fig, ax = plt.subplots(figsize=(8, 4.8))")
            data_expr = in_var
            hue_arg = ""
            if group_col:
                if context.get("group_capped"):
                    lines.append(f"plot_df = {in_var}.copy()")
                    lines.append(f"top_g = plot_df['{group_col}'].value_counts().nlargest(4).index")
                    lines.append(f"plot_df['{group_col}'] = plot_df['{group_col}'].astype(str).where(plot_df['{group_col}'].isin(top_g), 'Khác')")
                    data_expr = "plot_df"
                hue_arg = f", hue='{group_col}', palette=OKABE_ITO[:{data_expr}['{group_col}'].nunique()]"

            if ctype == "histogram":
                bins = int(params.get("bins", 15))
                lines.append(f"sbn.histplot(data={data_expr}, x='{x_col}'{hue_arg}, bins={bins}, kde=True, alpha=0.65, ax=ax)")
            elif ctype == "kde":
                lines.append(f"sbn.kdeplot(data={data_expr}, x='{x_col}'{hue_arg}, fill=True, alpha=0.35, ax=ax)")
            elif ctype == "boxplot":
                if group_col:
                    lines.append(f"sbn.boxplot(data={data_expr}, x='{group_col}', y='{x_col}'{hue_arg}, legend=False, ax=ax)")
                else:
                    lines.append(f"sbn.boxplot(data={data_expr}, y='{x_col}', color=OKABE_ITO[0], ax=ax)")
            elif ctype == "violin":
                if group_col:
                    lines.append(f"sbn.violinplot(data={data_expr}, x='{group_col}', y='{x_col}'{hue_arg}, legend=False, inner='quartile', ax=ax)")
                else:
                    lines.append(f"sbn.violinplot(data={data_expr}, y='{x_col}', color=OKABE_ITO[0], inner='quartile', ax=ax)")
            elif ctype == "violin_strip":
                if group_col:
                    lines.append(f"sbn.violinplot(data={data_expr}, x='{group_col}', y='{x_col}'{hue_arg}, legend=False, inner=None, alpha=0.45, ax=ax)")
                    lines.append(f"sbn.stripplot(data={data_expr}, x='{group_col}', y='{x_col}'{hue_arg}, legend=False, size=3.5, alpha=0.65, jitter=True, ax=ax)")
                else:
                    lines.append(f"sbn.violinplot(data={data_expr}, y='{x_col}', color=OKABE_ITO[0], inner=None, alpha=0.45, ax=ax)")
                    lines.append(f"sbn.stripplot(data={data_expr}, y='{x_col}', color='#1e293b', size=3.5, alpha=0.65, jitter=True, ax=ax)")
            elif ctype == "strip":
                if group_col:
                    lines.append(f"sbn.stripplot(data={data_expr}, x='{group_col}', y='{x_col}'{hue_arg}, legend=False, alpha=0.6, jitter=True, ax=ax)")
                else:
                    lines.append(f"sbn.stripplot(data={data_expr}, y='{x_col}', color=OKABE_ITO[0], alpha=0.6, jitter=True, ax=ax)")
            elif ctype == "ecdf":
                lines.append(f"sbn.ecdfplot(data={data_expr}, x='{x_col}'{hue_arg}, ax=ax)")

            if log_scale:
                if ctype in ("boxplot", "violin", "violin_strip", "strip"):
                    lines.append("ax.set_yscale('log')")
                else:
                    lines.append("ax.set_xscale('log')")
            lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
            _append_axis_labels_code(lines, xlabel, ylabel, show_legend)
            lines.append("ax.grid(axis='y', linestyle='--', alpha=0.35)")
            lines.append("sbn.despine()")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")

    elif node_type in ("amount_chart", "composition_chart"):
        default_ctype = "pie" if node_type == "composition_chart" else "bar_v"
        ctype = params.get("chart_type", default_ctype)
        cat_col = context["cat_col"]
        subcat_col = context.get("subcat_col", "")
        facet_col = context.get("facet_col", "")
        val_col = context.get("val_col", "")
        agg_func = params.get("agg_func", "count")
        stat_mode = params.get("stat_mode", "raw")
        log_scale = bool(params.get("log_scale", False))
        xlabel = str(params.get("xlabel") or "")
        ylabel = str(params.get("ylabel") or "")
        show_legend = bool(params.get("show_legend", True))
        group_name = "Tỷ trọng & Thành phần" if node_type == "composition_chart" else "So sánh"
        title = params.get("title") or f"{group_name}: {cat_col}"
        md = f"### Biểu đồ {group_name}: `{ctype}` ({cat_col})"

        if ctype == "parallel_sets":
            imports.add("px")
            dims = context.get("resolved_dims", [cat_col])
            lines.append(f"fig = px.parallel_categories({in_var}, dimensions={dims}, title={repr(title)})")
            lines.append("fig.update_layout(height=480)")
            lines.append("fig.show()")
        elif ctype == "nested_pies" and subcat_col:
            imports.update({"plt", "pd"})
            needs_okabe = True
            if val_col and agg_func != "count":
                lines.append(f"agg2 = {in_var}.groupby(['{cat_col}', '{subcat_col}'])['{val_col}'].{agg_func}().reset_index(name='_v')")
            else:
                lines.append(f"agg2 = {in_var}.groupby(['{cat_col}', '{subcat_col}']).size().reset_index(name='_v')")
            lines.append("agg2 = agg2[agg2['_v'] > 0]")
            lines.append(f"outer = agg2.groupby('{cat_col}')['_v'].sum().sort_values(ascending=False).head(5)")
            lines.append(f"agg2 = agg2[agg2['{cat_col}'].isin(outer.index)].copy()")
            lines.append(f"agg2['_ord'] = agg2['{cat_col}'].map({{k: i for i, k in enumerate(outer.index)}})")
            lines.append("agg2 = agg2.sort_values(['_ord', '_v'], ascending=[True, False])")
            lines.append("total_v = max(float(agg2['_v'].sum()), 1.0)")
            lines.append(f"outer_labels = [str(l) if v / total_v >= 0.035 else '' for l, v in zip(agg2['{subcat_col}'], agg2['_v'])]")
            lines.append("fig, ax = plt.subplots(figsize=(6.8, 5.4))")
            lines.append("inner_colors = OKABE_ITO[:len(outer)]")
            lines.append("cmap_map = {k: inner_colors[i] for i, k in enumerate(outer.index)}")
            lines.append(f"outer_colors = [plt.matplotlib.colors.to_rgba(cmap_map[k], 0.72) for k in agg2['{cat_col}']]")
            lines.append("ax.pie(outer.values, radius=0.66, labels=outer.index, autopct='%.1f%%', pctdistance=0.52, colors=inner_colors, wedgeprops=dict(width=0.28, edgecolor='white'))")
            lines.append("ax.pie(agg2['_v'].values, radius=1.0, labels=outer_labels, colors=outer_colors, wedgeprops=dict(width=0.30, edgecolor='white'), textprops={'fontsize': 8})")
            lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")
        elif ctype == "nested_pies":
            imports.update({"plt", "pd"})
            needs_okabe = True
            lines.append(f"agg_s = {in_var}['{cat_col}'].fillna('NA').astype(str).value_counts().head(5)")
            lines.append("fig, ax = plt.subplots(figsize=(6.4, 5.2))")
            lines.append("ax.pie(agg_s.values, labels=agg_s.index, autopct='%.1f%%', colors=OKABE_ITO[:len(agg_s)], wedgeprops=dict(width=0.42, edgecolor='white'))")
            lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")
        elif ctype == "marimekko" and subcat_col:
            imports.update({"plt", "sbn", "np"})
            needs_okabe = True
            if val_col and agg_func != "count":
                lines.append(f"ct = {in_var}.pivot_table(index='{cat_col}', columns='{subcat_col}', values='{val_col}', aggfunc='{agg_func}', fill_value=0)")
            else:
                lines.append(f"ct = pd.crosstab({in_var}['{cat_col}'].fillna('NA').astype(str), {in_var}['{subcat_col}'].fillna('NA').astype(str))")
            lines.append("row_sums = ct.sum(axis=1)")
            lines.append("ct = ct[row_sums > 0]")
            lines.append("row_sums = ct.sum(axis=1)")
            lines.append("widths = (row_sums / row_sums.sum() * 100.0).to_numpy()")
            lines.append("x_lefts = np.concatenate([[0.0], np.cumsum(widths[:-1])])")
            lines.append("pct = ct.div(row_sums, axis=0) * 100.0")
            lines.append("fig, ax = plt.subplots(figsize=(8.6, 4.9))")
            lines.append("bottom = np.zeros(len(ct))")
            lines.append("for j, col in enumerate(pct.columns):")
            lines.append("    h = pct[col].to_numpy()")
            lines.append("    ax.bar(x_lefts, h, width=widths, bottom=bottom, align='edge', edgecolor='white', linewidth=1.5, color=OKABE_ITO[j % len(OKABE_ITO)], label=str(col))")
            lines.append("    bottom += h")
            lines.append("ax.set_xticks(x_lefts + widths / 2.0)")
            lines.append("ax.set_xticklabels([f'{c}\\n({w:.1f}%)' for c, w in zip(ct.index, widths)])")
            lines.append("ax.set_xlim(0, 100); ax.set_ylim(0, 100)")
            lines.append(f"ax.set_ylabel({repr(ylabel or 'Tỷ lệ thành phần (%)')})")
            lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
            if show_legend:
                lines.append(f"ax.legend(title={repr(subcat_col)}, frameon=False, bbox_to_anchor=(1.02, 1), loc='upper left')")
            lines.append("sbn.despine()")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")
        elif ctype == "treemap":
            imports.add("px")
            path_cols = [c for c in [cat_col, subcat_col] if c]
            lines.append(f"treemap_df = {in_var}.dropna(subset={path_cols}).copy()")
            if val_col and agg_func != "count":
                lines.append(f"treemap_df = treemap_df.groupby({path_cols}, as_index=False)['{val_col}'].{agg_func}()")
                lines.append(f"fig = px.treemap(treemap_df, path={path_cols}, values='{val_col}', title={repr(title)})")
            else:
                lines.append("treemap_df['_count'] = 1")
                lines.append(f"fig = px.treemap(treemap_df, path={path_cols}, values='_count', title={repr(title)})")
            lines.append("fig.show()")
        elif facet_col and ctype in ("bar_v", "bar_h", "grouped_bar", "stacked_bar"):
            imports.update({"plt", "sbn"})
            needs_okabe = True
            f_vals = context.get("facet_vals", [])
            lines.append(f"f_vals = {f_vals}")
            lines.append("fig, axes = plt.subplots(1, len(f_vals), figsize=(4.3 * len(f_vals), 4.4))")
            lines.append("axes = [axes] if len(f_vals) == 1 else list(axes)")
            lines.append("for ax, fv in zip(axes, f_vals):")
            lines.append(f"    sub = {in_var}[{in_var}['{facet_col}'].astype(str) == str(fv)]")
            if subcat_col or ctype in ("grouped_bar", "stacked_bar"):
                sc_eff = subcat_col or cat_col
                if val_col and agg_func != "count":
                    lines.append(f"    ct = sub.pivot_table(index='{cat_col}', columns='{sc_eff}', values='{val_col}', aggfunc='{agg_func}', fill_value=0)")
                else:
                    lines.append(f"    ct = pd.crosstab(sub['{cat_col}'].fillna('NA'), sub['{sc_eff}'].fillna('NA'))")
                if stat_mode == "pct_group":
                    lines.append("    ct = ct.div(ct.sum(axis=1), axis=0) * 100")
                elif stat_mode == "pct_total":
                    lines.append("    ct = ct / ct.to_numpy().sum() * 100")
                stacked = "True" if ctype == "stacked_bar" else "False"
                kind = "barh" if ctype == "bar_h" else "bar"
                lines.append(f"    ct.plot(kind='{kind}', stacked={stacked}, color=OKABE_ITO[:ct.shape[1]], ax=ax)")
            else:
                if val_col and agg_func != "count":
                    lines.append(f"    s_val = sub.groupby('{cat_col}')['{val_col}'].{agg_func}().sort_values(ascending=False)")
                else:
                    lines.append(f"    s_val = sub['{cat_col}'].fillna('NA').astype(str).value_counts()")
                if stat_mode != "raw":
                    lines.append("    s_val = s_val / s_val.sum() * 100")
                lines.append("    ax.bar(s_val.index, s_val.values, color=OKABE_ITO[0])")
            lines.append(f"    ax.set_title(f'{facet_col} = {{fv}}', fontweight='bold')")
            lines.append("    sbn.despine(ax=ax)")
            lines.append(f"fig.suptitle({repr(title)}, fontweight='bold', y=1.03)")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")
        else:
            imports.update({"plt", "sbn"})
            needs_okabe = True
            default_val_lbl = "Tỷ lệ (%)" if stat_mode != "raw" else (f"{val_col} ({agg_func})" if val_col and agg_func != "count" else "Số lượng")
            if ctype in ("grouped_bar", "stacked_bar") and subcat_col:
                if val_col and agg_func != "count":
                    lines.append(f"ct = {in_var}.pivot_table(index='{cat_col}', columns='{subcat_col}', values='{val_col}', aggfunc='{agg_func}', fill_value=0)")
                else:
                    lines.append(f"ct = pd.crosstab({in_var}['{cat_col}'].fillna('NA'), {in_var}['{subcat_col}'].fillna('NA'))")
                if context.get("cat_capped"):
                    lines.append("ct = ct.loc[ct.sum(axis=1).nlargest(5).index]")
                if stat_mode == "pct_group":
                    lines.append("ct = ct.div(ct.sum(axis=1), axis=0) * 100")
                elif stat_mode == "pct_total":
                    lines.append("ct = ct / ct.to_numpy().sum() * 100")
                stacked = "True" if ctype == "stacked_bar" else "False"
                lines.append(f"ax = ct.plot(kind='bar', stacked={stacked}, color=OKABE_ITO[:ct.shape[1]], figsize=(8.5, 4.8))")
                lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
                lines.append(f"ax.set_ylabel({repr(ylabel or default_val_lbl)})")
                if xlabel:
                    lines.append(f"ax.set_xlabel({repr(xlabel)})")
                if not show_legend:
                    lines.append("if ax.get_legend() is not None: ax.get_legend().remove()")
                lines.append("plt.xticks(rotation=25, ha='right')")
                lines.append("ax.grid(axis='y', linestyle='--', alpha=0.35)")
                lines.append("sbn.despine()")
                lines.append("plt.tight_layout()")
                lines.append("plt.show()")
            else:
                if val_col and agg_func != "count":
                    lines.append(f"agg_s = {in_var}.groupby('{cat_col}')['{val_col}'].{agg_func}().sort_values(ascending=False)")
                else:
                    lines.append(f"agg_s = {in_var}['{cat_col}'].fillna('NA').astype(str).value_counts()")
                if context.get("cat_capped"):
                    lines.append("if len(agg_s) > 5:")
                    lines.append("    agg_s = pd.concat([agg_s.iloc[:4], pd.Series({'Khác': agg_s.iloc[4:].sum()})])")
                if stat_mode != "raw" and ctype not in ("pie", "donut"):
                    lines.append("agg_s = agg_s / agg_s.sum() * 100")

                fmt_str = ", fmt='%.1f%%'" if stat_mode != "raw" else ""
                if ctype in ("pie", "donut"):
                    lines.append("fig, ax = plt.subplots(figsize=(6.2, 5.2))")
                    wedge = ", wedgeprops=dict(width=0.45)" if ctype == "donut" else ""
                    lines.append(f"ax.pie(agg_s.values, labels=agg_s.index, autopct='%.1f%%', colors=OKABE_ITO[:len(agg_s)], startangle=90, counterclock=False{wedge})")
                    lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
                    lines.append("plt.tight_layout()")
                    lines.append("plt.show()")
                elif ctype == "dot":
                    lines.append("fig, ax = plt.subplots(figsize=(8, 4.6))")
                    lines.append("ax.hlines(y=agg_s.index[::-1], xmin=agg_s.min()*0.9, xmax=agg_s.values[::-1], color='#cbd5e1', linewidth=1.5)")
                    lines.append("ax.scatter(agg_s.values[::-1], agg_s.index[::-1], color=OKABE_ITO[0], s=80, zorder=3)")
                    if log_scale:
                        lines.append("ax.set_xscale('log')")
                    lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
                    _append_axis_labels_code(lines, xlabel or (default_val_lbl if stat_mode != "raw" else ""), ylabel, show_legend)
                    lines.append("ax.grid(axis='x', linestyle='--', alpha=0.35)")
                    lines.append("sbn.despine()")
                    lines.append("plt.tight_layout()")
                    lines.append("plt.show()")
                elif ctype == "bar_h":
                    lines.append("fig, ax = plt.subplots(figsize=(8, 4.8))")
                    lines.append("bars = ax.barh(agg_s.index[::-1], agg_s.values[::-1], color=OKABE_ITO[0])")
                    lines.append(f"ax.bar_label(bars{fmt_str}, padding=4, fontsize=9)")
                    if log_scale:
                        lines.append("ax.set_xscale('log')")
                    lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
                    _append_axis_labels_code(lines, xlabel or (default_val_lbl if stat_mode != "raw" else ""), ylabel, show_legend)
                    lines.append("ax.grid(axis='x', linestyle='--', alpha=0.35)")
                    lines.append("sbn.despine()")
                    lines.append("plt.tight_layout()")
                    lines.append("plt.show()")
                else:
                    lines.append("fig, ax = plt.subplots(figsize=(8, 4.8))")
                    lines.append("bars = ax.bar(agg_s.index, agg_s.values, color=OKABE_ITO[0])")
                    lines.append(f"ax.bar_label(bars{fmt_str}, padding=3, fontsize=9)")
                    if log_scale:
                        lines.append("ax.set_yscale('log')")
                    lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
                    _append_axis_labels_code(lines, xlabel, ylabel or (default_val_lbl if stat_mode != "raw" else ""), show_legend)
                    lines.append("plt.xticks(rotation=20, ha='right')")
                    lines.append("ax.grid(axis='y', linestyle='--', alpha=0.35)")
                    lines.append("sbn.despine()")
                    lines.append("plt.tight_layout()")
                    lines.append("plt.show()")

    elif node_type == "trend_chart":
        ctype = params.get("chart_type", "line")
        x_col = context.get("x_col", "")
        y_cols = context.get("y_cols", [])
        group_col = context.get("group_col", "")
        smooth_window = int(params.get("smooth_window", 0) or 0)
        xlabel = str(params.get("xlabel") or "")
        ylabel = str(params.get("ylabel") or "")
        show_legend = bool(params.get("show_legend", True))
        title = params.get("title") or f"Biểu đồ xu thế ({ctype})"
        md = f"### Biểu đồ xu thế & Hệ cực: `{ctype}`"

        if ctype == "radar_plotly":
            imports.add("go")
            closed_theta = (y_cols + [y_cols[0]]) if y_cols else y_cols
            lines.append("fig = go.Figure()")
            if group_col:
                lines.append(f"radar_df = {in_var}.groupby('{group_col}')[{y_cols}].mean().head(5)")
                lines.append("for name, row in radar_df.iterrows():")
                lines.append("    vals = row.tolist()")
                lines.append("    vals = vals + vals[:1] if vals else vals")
                lines.append(f"    fig.add_trace(go.Scatterpolar(r=vals, theta={closed_theta}, fill='toself', name=str(name)))")
            else:
                lines.append(f"means = {in_var}[{y_cols}].mean().tolist()")
                lines.append("means = means + means[:1] if means else means")
                lines.append(f"fig.add_trace(go.Scatterpolar(r=means, theta={closed_theta}, fill='toself', name='Trung bình'))")
            lines.append(f"fig.update_layout(title={repr(title)}, showlegend={show_legend}, polar=dict(radialaxis=dict(visible=True)))")
            lines.append("fig.show()")
        elif ctype == "radar":
            imports.update({"plt", "np"})
            needs_okabe = True
            lines.append(f"cats = {y_cols}")
            lines.append("angles = np.linspace(0, 2 * np.pi, len(cats), endpoint=False).tolist()")
            lines.append("angles += angles[:1]")
            lines.append("fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))")
            if group_col:
                lines.append(f"radar_df = {in_var}.groupby('{group_col}')[cats].mean().head(5)")
                lines.append("for idx, (name, row) in enumerate(radar_df.iterrows()):")
                lines.append("    vals = row.tolist() + [row.iloc[0]]")
                lines.append("    ax.plot(angles, vals, color=OKABE_ITO[idx], linewidth=2, label=str(name))")
                lines.append("    ax.fill(angles, vals, color=OKABE_ITO[idx], alpha=0.15)")
                if show_legend:
                    lines.append("ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1))")
            else:
                lines.append(f"vals = {in_var}[cats].mean().tolist()")
                lines.append("vals += vals[:1]")
                lines.append("ax.plot(angles, vals, color=OKABE_ITO[0], linewidth=2)")
                lines.append("ax.fill(angles, vals, color=OKABE_ITO[0], alpha=0.2)")
            lines.append("ax.set_xticks(angles[:-1])")
            lines.append("ax.set_xticklabels(cats)")
            lines.append(f"ax.set_title({repr(title)}, fontweight='bold', pad=18)")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")
        elif ctype == "spiral":
            imports.update({"plt", "np"})
            y0 = y_cols[0]
            agg_fn = context.get("agg_func", "mean")
            if x_col and context.get("x_duplicated"):
                lines.append(f"plot_df = {in_var}.groupby('{x_col}', as_index=False)['{y0}'].agg('{agg_fn}').sort_values('{x_col}')")
            else:
                lines.append(f"plot_df = {in_var}.sort_values('{x_col}') if '{x_col}' in {in_var}.columns else {in_var}")
            lines.append(f"vals = pd.to_numeric(plot_df['{y0}'], errors='coerce').dropna().to_numpy(dtype=float)")
            lines.append("turns = max(2, min(6, max(2, len(vals) // 14)))")
            lines.append("theta = np.linspace(0, 2 * np.pi * turns, len(vals), endpoint=False)")
            lines.append("r_base = 1.2 + theta / (2 * np.pi)")
            lines.append("vmin, vmax = float(vals.min()), float(vals.max())")
            lines.append("heights = 0.25 + 0.65 * (vals - vmin) / max(vmax - vmin, 1e-9)")
            lines.append("fig, ax = plt.subplots(figsize=(6.8, 6.4), subplot_kw=dict(polar=True))")
            lines.append("ax.plot(theta, r_base, color='#cbd5e1', linewidth=0.9)")
            lines.append("bars = ax.bar(theta, heights, width=(2 * np.pi * turns / len(vals)) * 0.82, bottom=r_base, alpha=0.88)")
            lines.append("cmap = plt.get_cmap('viridis')")
            lines.append("for b, v in zip(bars, vals):")
            lines.append("    b.set_facecolor(cmap((v - vmin) / max(vmax - vmin, 1e-9)))")
            if show_legend:
                lines.append(f"fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap=cmap), ax=ax, shrink=0.75, pad=0.08, label={repr(y0)})")
            lines.append("ax.set_yticklabels([])")
            lines.append(f"ax.set_title({repr(title)}, fontweight='bold', pad=16)")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")
        elif ctype == "slopegraph":
            imports.update({"plt", "sbn"})
            needs_okabe = True
            slope_mode = context.get("slope_mode", "two_vars")
            y0 = y_cols[0]
            lines.append("fig, ax = plt.subplots(figsize=(7.6, 5.0))")
            if slope_mode == "time_endpoints" and x_col and group_col:
                t0 = context.get("t0")
                t1 = context.get("t1")
                lines.append(f"sub = {in_var}[{in_var}['{x_col}'].isin([{repr(t0)}, {repr(t1)}])].dropna(subset=['{group_col}', '{y0}'])")
                lines.append(f"pv = sub.groupby(['{group_col}', '{x_col}'])['{y0}'].mean().unstack().dropna().head(7)")
                lines.append(f"left_vals, right_vals = pv[{repr(t0)}], pv[{repr(t1)}]")
                lines.append(f"lbls = pv.index.astype(str).tolist()")
                lines.append(f"left_lbl, right_lbl = {repr(f'{x_col}: {t0}')}, {repr(f'{x_col}: {t1}')}")
            elif len(y_cols) >= 2:
                y1 = y_cols[1]
                if group_col:
                    lines.append(f"pv = {in_var}.groupby('{group_col}')[['{y0}', '{y1}']].mean().dropna().head(7)")
                    lines.append("lbls = pv.index.astype(str).tolist()")
                else:
                    lines.append(f"pv = {in_var}[['{y0}', '{y1}']].dropna().head(7)")
                    lines.append("lbls = pv.index.astype(str).tolist()")
                lines.append(f"left_vals, right_vals = pv['{y0}'], pv['{y1}']")
                lines.append(f"left_lbl, right_lbl = {repr(y0)}, {repr(y1)}")
            else:
                lines.append(f"s = {in_var}['{y0}'].dropna()")
                lines.append("mid = max(1, len(s) // 2)")
                lines.append("left_vals, right_vals = [float(s.iloc[:mid].mean())], [float(s.iloc[mid:].mean())]")
                lines.append(f"lbls = [{repr(y0)}]")
                lines.append("left_lbl, right_lbl = 'Nửa đầu', 'Nửa sau'")
            lines.append("for i, (lbl, v0, v1) in enumerate(zip(lbls, left_vals, right_vals)):")
            lines.append("    c = OKABE_ITO[i % len(OKABE_ITO)]")
            lines.append("    ax.plot([0, 1], [v0, v1], marker='o', linewidth=2.2, color=c)")
            lines.append("    ax.text(-0.04, v0, f'{lbl}: {v0:.2g}', ha='right', va='center', fontsize=9, color=c, fontweight='bold')")
            lines.append("    ax.text(1.04, v1, f'{v1:.2g} ({lbl})', ha='left', va='center', fontsize=9, color=c, fontweight='bold')")
            lines.append("ax.set_xlim(-0.42, 1.42)")
            lines.append("ax.set_xticks([0, 1]); ax.set_xticklabels([left_lbl, right_lbl], fontweight='bold')")
            lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
            lines.append("sbn.despine(ax=ax, bottom=True, left=True)")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")
        else:
            imports.update({"plt", "sbn"})
            needs_okabe = True
            agg_fn = context.get("agg_func", "mean")
            lines.append("fig, ax = plt.subplots(figsize=(8.5, 4.6))")
            if group_col:
                y0 = y_cols[0]
                if context.get("group_capped"):
                    lines.append(f"plot_df = {in_var}.copy()")
                    lines.append(f"top_g = plot_df['{group_col}'].value_counts().nlargest(4).index")
                    lines.append(f"plot_df['{group_col}'] = plot_df['{group_col}'].astype(str).where(plot_df['{group_col}'].isin(top_g), 'Khác')")
                else:
                    lines.append(f"plot_df = {in_var}.copy()")
                if x_col:
                    lines.append(f"pv = plot_df.pivot_table(index='{x_col}', columns='{group_col}', values='{y0}', aggfunc='{agg_fn}').sort_index()")
                else:
                    lines.append(f"pv = plot_df.pivot_table(index=plot_df.index, columns='{group_col}', values='{y0}', aggfunc='{agg_fn}').sort_index()")
                if ctype == "line":
                    lines.append("mk = 'o' if len(pv) <= 25 else None")
                    lines.append("for i, col in enumerate(pv.columns[:5]):")
                    lines.append("    lines_c = OKABE_ITO[i % len(OKABE_ITO)]")
                    lines.append("    ax.plot(pv.index, pv[col], color=lines_c, linewidth=2, marker=mk, markersize=4, label=str(col))")
                    if smooth_window > 1:
                        lines.append(f"    ax.plot(pv.index, pv[col].rolling({smooth_window}).mean(), linestyle='--', color=lines_c, alpha=0.65, label=f'{{col}} (SMA-{smooth_window})')")
                elif ctype == "area_overlap":
                    lines.append("for i, col in enumerate(pv.columns[:5]):")
                    lines.append("    c = OKABE_ITO[i % len(OKABE_ITO)]")
                    lines.append("    ax.plot(pv.index, pv[col], color=c, linewidth=1.6, label=str(col))")
                    lines.append("    ax.fill_between(pv.index, pv[col], color=c, alpha=0.22)")
                else:
                    baseline = "wiggle" if ctype == "stream_wiggle" else "zero"
                    lines.append("pv_fill = pv.iloc[:, :5].fillna(0)")
                    lines.append("ys = [pv_fill[c] for c in pv_fill.columns]")
                    lines.append(f"ax.stackplot(pv_fill.index, *ys, labels=[str(c) for c in pv_fill.columns], colors=OKABE_ITO[:len(pv_fill.columns)], alpha=0.82, baseline='{baseline}')")
                default_ylbl = y0
            else:
                x_expr = f"plot_df['{x_col}']" if x_col else "plot_df.index"
                if x_col and context.get("x_duplicated"):
                    lines.append(f"plot_df = {in_var}.groupby('{x_col}', as_index=False)[{y_cols[:5]}].agg('{agg_fn}').sort_values('{x_col}')")
                else:
                    lines.append(f"plot_df = {in_var}.sort_values('{x_col}') if '{x_col}' in {in_var}.columns else {in_var}")
                if ctype == "line":
                    lines.append("mk = 'o' if len(plot_df) <= 25 else None")
                    for i, yc in enumerate(y_cols[:5]):
                        lines.append(f"ax.plot({x_expr}, plot_df['{yc}'], color=OKABE_ITO[{i}], linewidth=2, marker=mk, markersize=4, label='{yc}')")
                        if smooth_window > 1:
                            lines.append(f"ax.plot({x_expr}, plot_df['{yc}'].rolling({smooth_window}).mean(), linestyle='--', color=OKABE_ITO[{i}], alpha=0.7, label='{yc} (SMA-{smooth_window})')")
                elif ctype == "area_overlap":
                    for i, yc in enumerate(y_cols[:5]):
                        lines.append(f"ax.plot({x_expr}, plot_df['{yc}'], color=OKABE_ITO[{i}], linewidth=1.5, label='{yc}')")
                        lines.append(f"ax.fill_between({x_expr}, plot_df['{yc}'], color=OKABE_ITO[{i}], alpha=0.25)")
                else:
                    baseline = "wiggle" if ctype == "stream_wiggle" else "zero"
                    ys_expr = ", ".join([f"plot_df['{yc}'].fillna(0)" for yc in y_cols[:5]])
                    lines.append(f"ax.stackplot({x_expr}, {ys_expr}, labels={y_cols[:5]}, colors=OKABE_ITO[:{len(y_cols[:5])}], alpha=0.82, baseline='{baseline}')")
                default_ylbl = y_cols[0] if len(y_cols) == 1 else ""
            if show_legend:
                lines.append("ax.legend(frameon=False)")
            lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
            _append_axis_labels_code(lines, xlabel or x_col, ylabel or default_ylbl, show_legend)
            lines.append("ax.grid(axis='y', linestyle='--', alpha=0.35)")
            lines.append("sbn.despine()")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")

    elif node_type == "corr_chart":
        ctype = params.get("chart_type", "scatter")
        x_col = context.get("x_col", "")
        y_col = context.get("y_col", "")
        hue_col = context.get("hue_col", "")
        size_col = context.get("size_col", "")
        facet_col = context.get("facet_col", "")
        corr_cols = context.get("corr_cols", [])
        alpha = float(params.get("alpha", 0.75))
        jitter = float(params.get("jitter", 0.0))
        reg_line = bool(params.get("reg_line", False))
        xlabel = str(params.get("xlabel") or "")
        ylabel = str(params.get("ylabel") or "")
        show_legend = bool(params.get("show_legend", True))
        title = params.get("title") or f"Tương quan: {ctype}"
        md = f"### Biểu đồ tương quan & đa biến: `{ctype}`"

        if ctype == "heatmap":
            imports.update({"plt", "sbn"})
            method = params.get("corr_method", "pearson")
            lines.append(f"corr_mat = {in_var}[{corr_cols}].corr(method='{method}')")
            lines.append("fig, ax = plt.subplots(figsize=(7.5, 6))")
            lines.append("sbn.heatmap(corr_mat, annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True, ax=ax)")
            lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
            _append_axis_labels_code(lines, xlabel, ylabel, show_legend)
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")
        elif ctype == "scatter_matrix":
            imports.update({"plt", "sbn"})
            needs_okabe = bool(hue_col)
            cols_use = corr_cols[:5]
            need_cols = cols_use + ([hue_col] if hue_col and hue_col not in cols_use else [])
            lines.append(f"pair_df = {in_var}[{need_cols}].dropna().copy()")
            if hue_col:
                lines.append(f"g = sbn.pairplot(pair_df, vars={cols_use}, hue='{hue_col}', palette=OKABE_ITO[:max(1, pair_df['{hue_col}'].nunique())], diag_kind='hist', plot_kws={{'alpha': {alpha}, 's': 24}}, height=2.0)")
            else:
                lines.append(f"g = sbn.pairplot(pair_df, vars={cols_use}, diag_kind='hist', plot_kws={{'alpha': {alpha}, 's': 24}}, height=2.0)")
            lines.append(f"g.figure.suptitle({repr(title)}, y=1.02, fontweight='bold')")
            lines.append("plt.show()")
        elif ctype == "parallel_coords":
            imports.update({"plt", "sbn"})
            needs_okabe = True
            pcol = hue_col or corr_cols[-1]
            norm_axes = bool(params.get("normalize_axes", True))
            num_pc = [c for c in corr_cols if c != pcol]
            lines.append(f"pc_df = {in_var}[{num_pc + [pcol]}].dropna().copy()")
            lines.append(f"pc_df['{pcol}'] = pc_df['{pcol}'].astype(str)")
            if norm_axes and num_pc:
                lines.append(f"for col in {num_pc}:")
                lines.append("    mn, mx = pc_df[col].min(), pc_df[col].max()")
                lines.append("    pc_df[col] = (pc_df[col] - mn) / (mx - mn) if mx > mn else 0.0")
            lines.append("fig, ax = plt.subplots(figsize=(9, 4.8))")
            lines.append(f"pd.plotting.parallel_coordinates(pc_df, class_column='{pcol}', color=OKABE_ITO[:max(1, pc_df['{pcol}'].nunique())], alpha=0.55, ax=ax)")
            lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
            _append_axis_labels_code(lines, xlabel, ylabel or ("Giá trị chuẩn hóa [0, 1]" if norm_axes else ""), show_legend)
            lines.append("sbn.despine()")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")
        elif ctype == "small_multiples":
            imports.update({"plt", "sbn"})
            needs_okabe = True
            fcol = facet_col or hue_col
            lines.append(f"g = sbn.relplot(data={in_var}, x='{x_col}', y='{y_col}', col='{fcol}', col_wrap=3, height=3.4, alpha={alpha}, color=OKABE_ITO[0])")
            lines.append(f"g.figure.suptitle({repr(title)}, y=1.03, fontweight='bold')")
            if xlabel or ylabel:
                lines.append(f"g.set_axis_labels({repr(xlabel or x_col)}, {repr(ylabel or y_col)})")
            lines.append("plt.show()")
        elif ctype == "hexbin":
            imports.update({"plt", "sbn"})
            lines.append("fig, ax = plt.subplots(figsize=(7.5, 5.2))")
            lines.append(f"hb = ax.hexbin({in_var}['{x_col}'], {in_var}['{y_col}'], gridsize=25, cmap='Blues', mincnt=1)")
            lines.append("fig.colorbar(hb, ax=ax, label='Số lượng điểm')")
            lines.append(f"ax.set_xlabel({repr(xlabel or x_col)})")
            lines.append(f"ax.set_ylabel({repr(ylabel or y_col)})")
            lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
            lines.append("sbn.despine()")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")
        else:
            imports.update({"plt", "sbn"})
            needs_okabe = True
            if jitter > 0:
                imports.add("np")
            lines.append("fig, ax = plt.subplots(figsize=(7.5, 5))")
            lines.append(f"plot_df = {in_var}.copy()")
            if jitter > 0:
                lines.append(f"plot_df['{x_col}'] = plot_df['{x_col}'].astype(float) + np.random.normal(0, {jitter} * plot_df['{x_col}'].std(), len(plot_df))")
                lines.append(f"plot_df['{y_col}'] = plot_df['{y_col}'].astype(float) + np.random.normal(0, {jitter} * plot_df['{y_col}'].std(), len(plot_df))")
            hue_kw = ""
            if hue_col:
                if context.get("hue_capped"):
                    lines.append(f"top_h = plot_df['{hue_col}'].value_counts().nlargest(4).index")
                    lines.append(f"plot_df['{hue_col}'] = plot_df['{hue_col}'].astype(str).where(plot_df['{hue_col}'].isin(top_h), 'Khác')")
                hue_kw = f", hue='{hue_col}', style='{hue_col}', palette=OKABE_ITO[:plot_df['{hue_col}'].nunique()]"
            size_kw = f", size='{size_col}', sizes=(30, 320)" if ctype == "bubble" and size_col else ""
            lines.append(f"sbn.scatterplot(data=plot_df, x='{x_col}', y='{y_col}'{hue_kw}{size_kw}, alpha={alpha}, ax=ax)")
            if reg_line and ctype == "scatter":
                lines.append(f"sbn.regplot(data=plot_df, x='{x_col}', y='{y_col}', scatter=False, color='#1e293b', ax=ax)")
            lines.append(f"ax.set_title({repr(title)}, fontweight='bold')")
            _append_axis_labels_code(lines, xlabel, ylabel, show_legend)
            lines.append("ax.grid(True, linestyle='--', alpha=0.3)")
            lines.append("sbn.despine()")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")

    elif node_type == "geo_chart":
        imports.add("px")
        ctype = params.get("chart_type", "choropleth")
        loc_col = context.get("location_col", "")
        val_col = context.get("val_col", "")
        size_col = context.get("size_col", "")
        color_col = context.get("color_col", "")
        lat_col = context.get("lat_col", "")
        lon_col = context.get("lon_col", "")
        agg_func = params.get("agg_func", "mean")
        show_legend = bool(params.get("show_legend", True))
        title = params.get("title") or f"Bản đồ không gian địa lý ({ctype})"
        md = f"### Nhóm 6. Không gian địa lý (Geospatial): `{ctype}`"

        iso_lookup = {k: v["iso"] for k, v in COUNTRY_GEO.items()}
        if ctype == "bubble_map" and lat_col and lon_col:
            if loc_col and size_col and agg_func != "count":
                agg_dict = {lat_col: "mean", lon_col: "mean", size_col: agg_func}
                if color_col and color_col not in agg_dict and color_col != loc_col:
                    agg_dict[color_col] = context.get("color_agg", "first")
                lines.append(f"geo_agg = {in_var}.groupby('{loc_col}', as_index=False).agg({agg_dict!r})")
                lines.append(f"geo_agg['{size_col}'] = geo_agg['{size_col}'].fillna(0).clip(lower=0)")
                src_var = "geo_agg"
            else:
                lines.append(f"geo_agg = {in_var}.copy()")
                if size_col:
                    lines.append(f"geo_agg['{size_col}'] = geo_agg['{size_col}'].fillna(0).clip(lower=0)")
                src_var = "geo_agg"
            size_arg = f", size='{size_col}'" if size_col else ""
            color_arg = f", color='{color_col}'" if color_col else ""
            hover_arg = f", hover_name='{loc_col}'" if loc_col else ""
            lines.append(f"fig = px.scatter_geo({src_var}, lat='{lat_col}', lon='{lon_col}'{size_arg}{color_arg}{hover_arg}, title={repr(title)})")
        else:
            lines.append(f"geo_df = {in_var}.copy()")
            lines.append(f"_ISO_MAP = {iso_lookup!r}")
            lines.append(f"geo_df['_iso3'] = geo_df['{loc_col}'].astype(str).str.strip().str.lower().map(_ISO_MAP)")
            lines.append("geo_df = geo_df.dropna(subset=['_iso3'])")
            if ctype == "bubble_map":
                if size_col and agg_func != "count":
                    lines.append(f"geo_agg = geo_df.groupby('_iso3', as_index=False)['{size_col}'].{agg_func}()")
                    s_col = size_col
                else:
                    lines.append("geo_agg = geo_df.groupby('_iso3', as_index=False).size().rename(columns={'size': '_count'})")
                    s_col = "_count"
                lines.append(f"fig = px.scatter_geo(geo_agg, locations='_iso3', locationmode='ISO-3', size='{s_col}', title={repr(title)})")
            else:
                if val_col and agg_func != "count":
                    lines.append(f"geo_agg = geo_df.groupby('_iso3', as_index=False)['{val_col}'].{agg_func}()")
                    c_col = val_col
                else:
                    lines.append("geo_agg = geo_df.groupby('_iso3', as_index=False).size().rename(columns={'size': '_count'})")
                    c_col = "_count"
                lines.append(f"fig = px.choropleth(geo_agg, locations='_iso3', locationmode='ISO-3', color='{c_col}', color_continuous_scale='YlGnBu', title={repr(title)})")
        lines.append(f"fig.update_layout(showlegend={show_legend}, height=480)")
        lines.append("fig.show()")

    elif node_type == "feature_selection":
        method = params.get("method", "anova_f")
        selected = context.get("selected_features", [])
        target_col = context.get("target_col", "")
        md = f"### Chọn lọc thuộc tính (Chương 5): `{method}`"
        imports.update({"plt", "sbn"})
        needs_okabe = True
        keep = selected + ([target_col] if target_col and target_col not in selected else [])
        lines.append(f"selected_cols = {selected}")
        lines.append(f"{out_var} = {in_var}[{keep}].copy()")
        scores = context.get("scores_dict", {})
        if scores:
            lines.append(f"scores = pd.Series({scores}).sort_values()")
            lines.append("fig, ax = plt.subplots(figsize=(7.5, 4.2))")
            lines.append("scores.plot(kind='barh', color=OKABE_ITO[0], ax=ax)")
            lines.append(f"ax.set_title('Độ quan trọng của thuộc tính ({method})', fontweight='bold')")
            lines.append("sbn.despine()")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")

    elif node_type == "dim_reduction":
        algo = params.get("algorithm", "pca")
        n_comp = int(context.get("n_components_eff", 2))
        fcols = context.get("feature_cols", [])
        color_col = context.get("color_col", "")
        auto_std = bool(params.get("auto_standardize", True))
        md = f"### Giảm chiều dữ liệu (Chương 5): `{algo.upper()}` ({n_comp}D)"

        imports.update({"np", "pd", "plt", "sbn"})
        needs_okabe = True
        if algo in ("pca", "pca_scree"):
            imports.add("PCA")
        elif algo == "truncated_svd":
            imports.add("TruncatedSVD")
        elif algo == "umap":
            imports.add("umap")
        elif algo == "tsne":
            imports.add("TSNE")
        elif algo == "lda":
            imports.add("LinearDiscriminantAnalysis")
        if auto_std:
            imports.add("StandardScaler")

        lines.append(f"work_df = {in_var}.dropna(subset={fcols + ([color_col] if color_col and color_col not in fcols else [])}).copy()")
        lines.append(f"X_in = work_df[{fcols}].values")
        if auto_std:
            lines.append("X_in = StandardScaler().fit_transform(X_in)")

        if algo == "pca_scree":
            thr = float(context.get("var_thresh", 0.95))
            k_opt = int(context.get("k_opt", 2))
            lines.append("pca_full = PCA(random_state=42).fit(X_in)")
            lines.append("cum_var = np.cumsum(pca_full.explained_variance_ratio_) * 100")
            lines.append("points = np.insert(cum_var, 0, 0.0)")
            lines.append("x_k = np.arange(len(points))")
            lines.append("fig, ax = plt.subplots(figsize=(7.6, 4.6))")
            lines.append("ax.plot(x_k, points, marker='o', color=OKABE_ITO[0], linewidth=2)")
            lines.append("for xi, yi in zip(x_k, points): ax.text(xi, yi + 1.8, f'{yi:.1f}%', ha='center', fontsize=8.5)")
            lines.append(f"ax.axhline({thr * 100:.1f}, color='#dc2626', linestyle='--', label='Ngưỡng {thr * 100:.0f}%')")
            lines.append(f"ax.axvline({k_opt}, color='#009E73', linestyle=':', label='Chọn k = {k_opt}')")
            lines.append("ax.set_ylim(0, 112)")
            lines.append("ax.set_xlabel('Số thành phần chính (k)')")
            lines.append("ax.set_ylabel('Phương sai tích lũy (%)')")
            lines.append("ax.set_title('Chọn số chiều k tối ưu cho PCA', fontweight='bold')")
            lines.append("ax.legend(frameon=False)")
            lines.append("sbn.despine()")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")
            dim_names = [f"PC{i+1}" for i in range(k_opt)]
            lines.append(f"coords = pca_full.transform(X_in)[:, :{k_opt}]")
            lines.append(f"{out_var} = pd.DataFrame(coords, columns={dim_names}, index=work_df.index)")
            if color_col:
                lines.append(f"{out_var}['{color_col}'] = work_df['{color_col}'].astype(str).values")
        else:
            if algo == "pca":
                lines.append(f"model = PCA(n_components={n_comp}, random_state=42)")
                lines.append("coords = model.fit_transform(X_in)")
                prefix = "PC"
            elif algo == "truncated_svd":
                lines.append(f"model = TruncatedSVD(n_components={n_comp}, random_state=42)")
                lines.append("coords = model.fit_transform(X_in)")
                prefix = "SVD"
            elif algo == "umap":
                nn = int(context.get("umap_neighbors", 15))
                mdist = float(params.get("min_dist", 0.5))
                metric = params.get("metric", "manhattan")
                lines.append(f"model = umap.UMAP(n_neighbors={nn}, n_components={n_comp}, min_dist={mdist}, metric={repr(metric)}, random_state=42)")
                lines.append("coords = model.fit_transform(X_in)")
                prefix = "UMAP"
            elif algo == "tsne":
                perp = float(context.get("tsne_perplexity", 30))
                lines.append(f"model = TSNE(n_components={n_comp}, perplexity={perp}, random_state=42)")
                lines.append("coords = model.fit_transform(X_in)")
                prefix = "tSNE"
            else:
                lines.append(f"model = LinearDiscriminantAnalysis(n_components={n_comp})")
                lines.append(f"coords = model.fit_transform(X_in, work_df['{color_col}'])")
                prefix = "LD"

            dim_names = [f"{prefix}{i+1}" for i in range(n_comp)]
            lines.append(f"{out_var} = pd.DataFrame(coords, columns={dim_names}, index=work_df.index)")
            if color_col:
                lines.append(f"{out_var}['{color_col}'] = work_df['{color_col}'].astype(str).values")

            hue_arg = f", hue='{color_col}', palette=OKABE_ITO[:{out_var}['{color_col}'].nunique()]" if color_col else ""
            if n_comp == 1:
                lines.append("fig, ax = plt.subplots(figsize=(7.5, 4.5))")
                lines.append(f"sbn.kdeplot(data={out_var}, x='{dim_names[0]}'{hue_arg}, fill=True, alpha=0.4, ax=ax)")
                lines.append(f"ax.set_title('Kết quả giảm chiều {algo.upper()} (1D)', fontweight='bold')")
                lines.append("sbn.despine()")
                lines.append("plt.tight_layout()")
                lines.append("plt.show()")
            elif n_comp == 3:
                imports.add("px")
                c_arg = f", color='{color_col}'" if color_col else ""
                lines.append(f"fig = px.scatter_3d({out_var}, x='{dim_names[0]}', y='{dim_names[1]}', z='{dim_names[2]}'{c_arg}, title='Giảm chiều {algo.upper()} 3D')")
                lines.append("fig.show()")
            else:
                if algo == "pca":
                    lines.append("fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))")
                    lines.append("axes[0].bar(range(1, len(model.explained_variance_ratio_)+1), model.explained_variance_ratio_ * 100, color=OKABE_ITO[0])")
                    lines.append("axes[0].set_title('Tỷ lệ phương sai giải thích (%)', fontweight='bold')")
                    lines.append("axes[0].set_xlabel('Thành phần chính')")
                    lines.append(f"sbn.scatterplot(data={out_var}, x='PC1', y='PC2'{hue_arg}, alpha=0.8, ax=axes[1])")
                    lines.append("axes[1].set_title('Không gian 2D PCA', fontweight='bold')")
                    lines.append("sbn.despine()")
                else:
                    lines.append("fig, ax = plt.subplots(figsize=(7, 5))")
                    lines.append(f"sbn.scatterplot(data={out_var}, x='{dim_names[0]}', y='{dim_names[1]}'{hue_arg}, alpha=0.8, ax=ax)")
                    lines.append(f"ax.set_title('Kết quả giảm chiều {algo.upper()} (2D)', fontweight='bold')")
                    lines.append("sbn.despine()")
                lines.append("plt.tight_layout()")
                lines.append("plt.show()")

    elif node_type == "clustering_viz":
        viz_mode = params.get("viz_mode", "kmeans_silhouette")
        k = int(context.get("k_eff", 3))
        linkage_method = params.get("linkage_method", "ward")
        fcols = context.get("feature_cols", [])
        auto_std = bool(params.get("auto_standardize", True))
        md = f"### Phân tích Mô tả — Gom cụm (Chương 4.2): `{viz_mode}`"

        imports.update({"np", "pd", "plt", "sbn"})
        needs_okabe = True
        if auto_std:
            imports.add("StandardScaler")

        lines.append(f"work_df = {in_var}.dropna(subset={fcols}).copy()")
        lines.append(f"X_in = work_df[{fcols}].to_numpy(dtype=float)")
        if auto_std:
            lines.append("X_in = StandardScaler().fit_transform(X_in)")

        if viz_mode in ("kmeans_silhouette", "kmeans_scatter"):
            imports.update({"KMeans", "silhouette"})
            if len(fcols) > 2:
                imports.add("PCA")
            lines.append(f"km = KMeans(n_clusters={k}, n_init=10, random_state=42)")
            lines.append("labels = km.fit_predict(X_in)")
            lines.append("sil_avg = silhouette_score(X_in, labels)")
            lines.append(f"{out_var} = work_df.copy()")
            lines.append(f"{out_var}['cluster'] = [f'Cụm {{c}}' for c in labels]")
            if len(fcols) > 2:
                lines.append("pca_2d = PCA(n_components=2, random_state=42)")
                lines.append("pts_2d = pca_2d.fit_transform(X_in)")
                lines.append("centers_2d = pca_2d.transform(km.cluster_centers_)")
                xlab, ylab = "PC1", "PC2"
            else:
                lines.append("pts_2d = X_in")
                lines.append("centers_2d = km.cluster_centers_")
                xlab, ylab = fcols[0], fcols[1]

            if viz_mode == "kmeans_silhouette":
                lines.append("sil_vals = silhouette_samples(X_in, labels)")
                lines.append("fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))")
                lines.append("y_lower = 10")
                lines.append(f"for i in range({k}):")
                lines.append("    vals_i = np.sort(sil_vals[labels == i])")
                lines.append("    y_upper = y_lower + len(vals_i)")
                lines.append("    axes[0].fill_betweenx(np.arange(y_lower, y_upper), 0, vals_i, facecolor=OKABE_ITO[i % len(OKABE_ITO)], alpha=0.82)")
                lines.append("    axes[0].text(-0.04, y_lower + 0.5 * len(vals_i), str(i), fontsize=9, fontweight='bold')")
                lines.append("    y_lower = y_upper + 10")
                lines.append("axes[0].axvline(sil_avg, color='#dc2626', linestyle='--', label=f'TB = {sil_avg:.3f}')")
                lines.append(f"axes[0].set_title(f'Biểu đồ Silhouette (k = {k}, TB = {{sil_avg:.3f}})', fontweight='bold')")
                lines.append("axes[0].set_xlabel('Hệ số Silhouette')")
                lines.append("axes[0].set_yticks([])")
                lines.append("axes[0].legend(frameon=False)")
                lines.append("sbn.despine(ax=axes[0])")
                lines.append(f"for i in range({k}):")
                lines.append("    mask = labels == i")
                lines.append("    axes[1].scatter(pts_2d[mask, 0], pts_2d[mask, 1], color=OKABE_ITO[i % len(OKABE_ITO)], alpha=0.78, label=f'Cụm {i}')")
                lines.append("axes[1].scatter(centers_2d[:, 0], centers_2d[:, 1], marker='X', s=170, c='#0f172a', edgecolor='white', linewidth=1.4, label='Tâm cụm')")
                lines.append(f"axes[1].set_title('Gom cụm k-Means (k = {k})', fontweight='bold')")
                lines.append(f"axes[1].set_xlabel({repr(xlab)})")
                lines.append(f"axes[1].set_ylabel({repr(ylab)})")
                lines.append("axes[1].legend(frameon=False)")
                lines.append("sbn.despine(ax=axes[1])")
            else:
                lines.append("fig, ax = plt.subplots(figsize=(7.6, 4.8))")
                lines.append(f"for i in range({k}):")
                lines.append("    mask = labels == i")
                lines.append("    ax.scatter(pts_2d[mask, 0], pts_2d[mask, 1], color=OKABE_ITO[i % len(OKABE_ITO)], alpha=0.78, label=f'Cụm {i}')")
                lines.append("ax.scatter(centers_2d[:, 0], centers_2d[:, 1], marker='X', s=170, c='#0f172a', edgecolor='white', linewidth=1.4, label='Tâm cụm')")
                lines.append(f"ax.set_title(f'Gom cụm k-Means (k = {k}, Silhouette = {{sil_avg:.3f}})', fontweight='bold')")
                lines.append(f"ax.set_xlabel({repr(xlab)})")
                lines.append(f"ax.set_ylabel({repr(ylab)})")
                lines.append("ax.legend(frameon=False)")
                lines.append("sbn.despine(ax=ax)")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")

        elif viz_mode == "hac_dendrogram":
            imports.update({"AgglomerativeClustering", "hierarchy", "silhouette"})
            lines.append(f"hac = AgglomerativeClustering(n_clusters={k}, linkage={repr(linkage_method)})")
            lines.append("labels = hac.fit_predict(X_in)")
            lines.append("sil_avg = silhouette_score(X_in, labels)")
            lines.append(f"{out_var} = work_df.copy()")
            lines.append(f"{out_var}['cluster'] = [f'Cụm {{c}}' for c in labels]")
            lines.append(f"Z = hierarchy.linkage(X_in, method={repr(linkage_method)})")
            lines.append("fig, ax = plt.subplots(figsize=(8.6, 4.8))")
            lines.append(f"cut_dist = 0.5 * (Z[-({k} - 1), 2] + Z[-{k}, 2]) if len(Z) >= {k} else 0")
            lines.append("trunc = {'truncate_mode': 'lastp', 'p': 30} if len(X_in) > 50 else {}")
            lines.append("hierarchy.dendrogram(Z, ax=ax, color_threshold=cut_dist, **trunc)")
            lines.append("if cut_dist > 0:")
            lines.append(f"    ax.axhline(cut_dist, color='#dc2626', linestyle='--', linewidth=1.3, label='Ngưỡng cắt {k} cụm')")
            lines.append("    ax.legend(frameon=False)")
            lines.append(f"ax.set_title(f'HAC Dendrogram ({linkage_method}, k = {k}, Silhouette = {{sil_avg:.3f}})', fontweight='bold')")
            lines.append("ax.set_ylabel('Khoảng cách gộp cụm')")
            lines.append("sbn.despine()")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")

        else:  # elbow_silhouette_k
            imports.update({"KMeans", "silhouette"})
            k_list = context.get("k_range", [2, 3, 4, 5, 6])
            lines.append(f"k_range = {k_list}")
            lines.append("inertias, sil_scores = [], []")
            lines.append("for kv in k_range:")
            lines.append("    km_tmp = KMeans(n_clusters=kv, n_init=10, random_state=42)")
            lines.append("    lbl_tmp = km_tmp.fit_predict(X_in)")
            lines.append("    inertias.append(km_tmp.inertia_)")
            lines.append("    sil_scores.append(silhouette_score(X_in, lbl_tmp))")
            lines.append(f"km = KMeans(n_clusters={k}, n_init=10, random_state=42)")
            lines.append("labels = km.fit_predict(X_in)")
            lines.append(f"{out_var} = work_df.copy()")
            lines.append(f"{out_var}['cluster'] = [f'Cụm {{c}}' for c in labels]")
            lines.append("fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))")
            lines.append("axes[0].plot(k_range, inertias, marker='o', color=OKABE_ITO[0], linewidth=2)")
            lines.append("axes[0].set_title('Phương pháp Elbow (Inertia theo k)', fontweight='bold')")
            lines.append("axes[0].set_xlabel('Số cụm k')")
            lines.append("axes[0].set_ylabel('Inertia')")
            lines.append("sbn.despine(ax=axes[0])")
            lines.append("axes[1].plot(k_range, sil_scores, marker='s', color=OKABE_ITO[2], linewidth=2)")
            lines.append("axes[1].set_title('Đánh giá Silhouette trung bình theo k', fontweight='bold')")
            lines.append("axes[1].set_xlabel('Số cụm k')")
            lines.append("axes[1].set_ylabel('Silhouette Score')")
            lines.append("sbn.despine(ax=axes[1])")
            lines.append("plt.tight_layout()")
            lines.append("plt.show()")

    elif node_type == "classifier_eval":
        model_type = params.get("model_type", "knn")
        target_col = context.get("target_col", "")
        fcols = context.get("feature_cols", [])
        test_size = float(context.get("test_size", 0.2))
        k_eff = int(context.get("k_eff", 5))
        auto_std = bool(params.get("auto_standardize", True))
        sample_vals = context.get("parsed_sample")
        md = f"### Phân lớp & Đánh giá mô hình (Chương 4.3 & 5): `{model_type.upper()}`"

        imports.update({"plt", "train_test_split", "cls_metrics"})
        if auto_std:
            imports.add("StandardScaler")
        if model_type == "knn":
            imports.add("KNeighborsClassifier")
        elif model_type == "logreg":
            imports.add("LogisticRegression")
        else:
            imports.add("RandomForest")

        lines.append(f"work_df = {in_var}.dropna(subset={fcols + [target_col]}).copy()")
        lines.append(f"X = work_df[{fcols}].values")
        lines.append(f"y = work_df[{repr(target_col)}].astype(str)")
        strat = ", stratify=y" if context.get("can_stratify") else ""
        lines.append(f"X_train, X_test, y_train, y_test = train_test_split(X, y, test_size={test_size}, random_state=42{strat})")
        if auto_std:
            lines.append("scaler = StandardScaler()")
            lines.append("X_train = scaler.fit_transform(X_train)")
            lines.append("X_test = scaler.transform(X_test)")
        if model_type == "knn":
            lines.append(f"clf = KNeighborsClassifier(n_neighbors={k_eff})")
        elif model_type == "logreg":
            lines.append("clf = LogisticRegression(max_iter=1000, random_state=42)")
        else:
            lines.append("clf = RandomForestClassifier(n_estimators=100, random_state=42)")
        lines.append("clf.fit(X_train, y_train)")
        lines.append("y_pred = clf.predict(X_test)")
        lines.append("print('Accuracy:', round(accuracy_score(y_test, y_pred), 4))")
        lines.append("print(classification_report(y_test, y_pred, zero_division=0))")
        if sample_vals is not None:
            if auto_std:
                lines.append(f"x_new = scaler.transform([{sample_vals}])")
            else:
                lines.append(f"x_new = [{sample_vals}]")
            lines.append("print('Dự đoán mẫu mới:', clf.predict(x_new)[0])")
        lines.append("fig, ax = plt.subplots(figsize=(5.5, 4.5))")
        lines.append("ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap='Blues', ax=ax, colorbar=False)")
        lines.append(f"ax.set_title('Confusion Matrix ({model_type.upper()})', fontweight='bold')")
        lines.append("plt.tight_layout()")
        lines.append("plt.show()")

    return {
        "markdown": md,
        "code": "\n".join(lines),
        "imports": imports,
        "needs_okabe_ito": needs_okabe,
    }


def _execute_single_node(
    node: dict[str, Any],
    df_in: pd.DataFrame | None,
    profile_in: dict[str, Any] | None,
    in_var: str,
    out_var: str,
) -> dict[str, Any]:
    ntype = node["type"]
    params = dict(node.get("params") or {})
    warnings: list[str] = []
    ui: dict[str, Any] = {}
    code_ctx: dict[str, Any] = {}

    if ntype == "data_source":
        path, source_name, default_target = resolve_data_source(params)
        sample_meta = get_sample_meta(str(params.get("sample_id", "titanic"))) if params.get("source_type", "sample") != "upload" else {}
        sep_mode = str(params.get("sep_mode") or sample_meta.get("default_sep", "auto"))
        has_header = bool(params["has_header"]) if "has_header" in params else bool(sample_meta.get("default_has_header", True))
        col_names = str(params["col_names"]) if "col_names" in params else str(sample_meta.get("default_col_names", ""))
        auto_strip = bool(params.get("auto_strip_empty", False))
        df = read_tabular_file(
            path,
            auto_strip_empty=auto_strip,
            sep_mode=sep_mode,
            has_header=has_header,
            col_names=col_names,
        )
        resolved_sep = _detect_text_sep(path, sep_mode) if not str(path).lower().endswith((".xlsx", ".xls")) else ""
        target_col = params.get("target_col")
        if target_col is None:
            target_col = default_target if default_target in df.columns else ""
        scale_overrides = params.get("scale_overrides") or {}
        profile = infer_column_profiles(df, target_col=target_col or None, scale_overrides=scale_overrides)

        ui = {
            "kind": "data_overview",
            "source_name": source_name,
            "profile": profile,
            "preview": _df_preview_payload(df, 10),
        }
        subtitle = f"{source_name} ({df.shape[0]}×{df.shape[1]})"
        code_ctx = {
            "source_path": str(path),
            "source_name": source_name,
            "sep_mode": sep_mode,
            "resolved_sep": resolved_sep,
            "has_header": has_header,
            "col_names": col_names,
        }
        df_out, profile_out = df, profile

    elif df_in is None or profile_in is None:
        raise ValueError("Widget chưa được nối dây từ nguồn dữ liệu.")

    elif ntype == "data_audit":
        audit = run_data_audit(df_in, profile_in)
        ui = {"kind": "audit_report", **audit}
        subtitle = f"{audit['stats']['total_issues']} vấn đề được phát hiện"
        df_out, profile_out = df_in, profile_in

    elif ntype == "error_viz":
        ev_res = _execute_error_viz(df_in, profile_in, params)
        ui = ev_res["ui"]
        subtitle = ev_res["subtitle"]
        warnings.extend(ev_res["warnings"])
        code_ctx = ev_res["code_ctx"]
        df_out, profile_out = df_in, profile_in

    elif ntype == "filter_compute":
        df = df_in.copy()
        f_col = str(params.get("filter_col") or "")
        f_op = str(params.get("filter_op") or "none")
        raw_v1 = str(params.get("filter_val") or "").strip()
        raw_v2 = str(params.get("filter_val2") or "").strip()
        v1: Any = None
        v2: Any = None
        if f_col in df.columns and f_op != "none" and raw_v1 != "":
            is_num = pd.api.types.is_numeric_dtype(df[f_col])
            v1 = float(raw_v1) if is_num else raw_v1
            if f_op == "between" and raw_v2 != "":
                v2 = float(raw_v2) if is_num else raw_v2
                df = df[df[f_col].between(v1, v2)].reset_index(drop=True)
            elif f_op == "==":
                df = df[df[f_col].astype(str) == str(v1)].reset_index(drop=True) if not is_num else df[df[f_col] == v1].reset_index(drop=True)
            elif f_op == "!=":
                df = df[df[f_col].astype(str) != str(v1)].reset_index(drop=True) if not is_num else df[df[f_col] != v1].reset_index(drop=True)
            elif is_num:
                if f_op == ">":
                    df = df[df[f_col] > v1].reset_index(drop=True)
                elif f_op == ">=":
                    df = df[df[f_col] >= v1].reset_index(drop=True)
                elif f_op == "<":
                    df = df[df[f_col] < v1].reset_index(drop=True)
                elif f_op == "<=":
                    df = df[df[f_col] <= v1].reset_index(drop=True)
            else:
                raise ValueError(f"Toán tử '{f_op}' chỉ áp dụng cho cột định lượng.")
        else:
            f_col = ""

        new_col = str(params.get("new_col_name") or "").strip()
        src_col = str(params.get("source_col") or "")
        math_op = str(params.get("math_op") or "none")
        math_const = float(params.get("math_const", 1.0))
        if new_col and src_col in df.columns and pd.api.types.is_numeric_dtype(df[src_col]) and math_op != "none":
            if math_op == "mul":
                df[new_col] = df[src_col] * math_const
            elif math_op == "div":
                if math_const == 0:
                    raise ValueError("Không thể chia cho 0.")
                df[new_col] = df[src_col] / math_const
            elif math_op == "add":
                df[new_col] = df[src_col] + math_const
            elif math_op == "sub":
                df[new_col] = df[src_col] - math_const
        else:
            src_col = src_col if src_col in df.columns else ""

        quick_calc: dict[str, Any] = {}
        speed_col_eff = ""
        if params.get("calc_mode") == "travel_time_km":
            num_pool = df.select_dtypes(include="number").columns.tolist()
            cand = str(params.get("speed_col") or "")
            speed_col_eff = cand if cand in num_pool else (new_col if new_col in num_pool else (src_col if src_col in num_pool else (num_pool[0] if num_pool else "")))
            if not speed_col_eff:
                raise ValueError("Cần 1 cột vận tốc định lượng để tính thời gian di chuyển.")
            v_mean = float(df[speed_col_eff].dropna().mean())
            if v_mean <= 0:
                raise ValueError("Vận tốc trung bình phải > 0.")
            unit = str(params.get("speed_unit") or "knot")
            dist = float(params.get("distance_km", 9300.0))
            v_kmh = v_mean * (0.514 * 3.6) if unit == "knot" else (v_mean * 3.6 if unit == "m/s" else v_mean)
            total_h = dist / v_kmh
            days = int(total_h // 24)
            rem_h = round(total_h % 24, 2)
            quick_calc = {
                "v_mean_raw": round(v_mean, 4),
                "v_mean_kmh": round(v_kmh, 2),
                "distance_km": dist,
                "total_hours": round(total_h, 2),
                "days": days,
                "rem_hours": rem_h,
                "summary": f"Vận tốc TB = {v_mean:.2f} {unit} ({v_kmh:.2f} km/h) → Đi {dist:g} km mất {total_h:.2f} giờ (~ {days} ngày {rem_h:.2f} giờ)",
            }

        profile = infer_column_profiles(df, target_col=profile_in.get("target_col"))
        ui = {
            "kind": "filter_compute_result",
            "before_shape": list(df_in.shape),
            "after_shape": list(df.shape),
            "quick_calc": quick_calc,
            "preview": _df_preview_payload(df, 10),
        }
        subtitle = f"{df.shape[0]}×{df.shape[1]} dòng" + (f" | {quick_calc['days']}d {quick_calc['rem_hours']}h" if quick_calc else "")
        code_ctx = {
            "filter_col": f_col,
            "filter_v1": v1,
            "filter_v2": v2,
            "source_col": src_col,
            "speed_col_eff": speed_col_eff,
        }
        df_out, profile_out = df, profile

    elif ntype == "desc_stats":
        groups = get_columns_by_role_and_scale(profile_in)
        cols = [c for c in (params.get("columns") or []) if c in df_in.columns and pd.api.types.is_numeric_dtype(df_in[c])]
        if not cols:
            cols = groups["numeric_all"][:8]
        if not cols:
            raise ValueError("Cần ít nhất 1 cột định lượng để tính thống kê mô tả.")

        stats_rows = []
        skew_analyses = []
        for col in cols:
            s = df_in[col].dropna().astype(float)
            if s.empty:
                continue
            mean_v = float(s.mean())
            std_v = float(s.std()) if len(s) > 1 else 0.0
            q25, med_v, q75 = [float(x) for x in s.quantile([0.25, 0.5, 0.75])]
            iqr_v = q75 - q25
            skew_v = float(s.skew()) if len(s) >= 3 else 0.0
            stats_rows.append(
                {
                    "col": col,
                    "count": int(len(s)),
                    "mean": round(mean_v, 4),
                    "std": round(std_v, 4),
                    "min": round(float(s.min()), 4),
                    "q25": round(q25, 4),
                    "median": round(med_v, 4),
                    "q75": round(q75, 4),
                    "max": round(float(s.max()), 4),
                    "iqr": round(iqr_v, 4),
                    "skew": round(skew_v, 4),
                }
            )
            tol = max(abs(std_v) * 1e-3, 1e-9)
            if mean_v - med_v > tol:
                mm_dir, mm_concl = 1, "Lệch PHẢI (Mean > Median)"
            elif med_v - mean_v > tol:
                mm_dir, mm_concl = -1, "Lệch TRÁI (Mean < Median)"
            else:
                mm_dir, mm_concl = 0, "Đối xứng (Mean ≈ Median)"

            if skew_v > 0.05:
                sk_dir, sk_concl = 1, "Lệch PHẢI (Skewness > 0)"
            elif skew_v < -0.05:
                sk_dir, sk_concl = -1, "Lệch TRÁI (Skewness < 0)"
            else:
                sk_dir, sk_concl = 0, "Gần đối xứng (|Skew| ≤ 0.05)"

            is_contra = mm_dir != sk_dir
            if mm_dir != 0 and sk_dir != 0 and mm_dir != sk_dir:
                expl = (
                    "Có sự mâu thuẫn giữa Mean–Median và Skewness! Nguyên nhân: Mean chỉ phản ánh tâm khối lượng, "
                    "nên dễ bị lệch ngược hướng trong phân phối đa đỉnh hoặc rời rạc; trong khi Skewness dùng lũy thừa bậc 3 (x - μ)³ "
                    "nên nhạy mạnh hơn với độ dài/trọng số các giá trị ở đuôi (outliers)."
                )
            elif is_contra:
                expl = "Hai tiêu chí hơi khác nhẹ do dữ liệu gần đối xứng (chênh lệch Mean–Median nhỏ nhưng đuôi dài nhẹ, hoặc ngược lại)."
            else:
                expl = "Kết luận từ Mean–Median và Skewness hoàn toàn thống nhất."

            skew_analyses.append(
                {
                    "col": col,
                    "mean": round(mean_v, 4),
                    "median": round(med_v, 4),
                    "skew": round(skew_v, 4),
                    "mean_vs_median_conclusion": mm_concl,
                    "skew_conclusion": sk_concl,
                    "is_contradiction": is_contra,
                    "explanation": expl,
                }
            )

        ui = {
            "kind": "desc_stats_result",
            "stats_rows": stats_rows,
            "skew_analyses": skew_analyses,
        }
        subtitle = f"Thống kê & Độ lệch ({len(stats_rows)} cột)"
        code_ctx = {"resolved_cols": cols}
        df_out, profile_out = df_in, profile_in

    elif ntype == "clean_missing":
        groups = get_columns_by_role_and_scale(profile_in)
        drop_cols = list(params.get("drop_cols") or [])
        if params.get("drop_empty_unnamed", True):
            for c in groups["empty_cols"]:
                if c not in drop_cols:
                    drop_cols.append(c)
        if params.get("drop_id_cols", True):
            for c in groups["id_cols"]:
                if c not in drop_cols:
                    drop_cols.append(c)
        high_thresh = float(params.get("high_missing_thresh", 100.0))
        if high_thresh < 100.0:
            for c in profile_in["columns"]:
                if c["missing_pct"] >= high_thresh and c["name"] not in drop_cols and c["name"] != profile_in.get("target_col"):
                    drop_cols.append(c["name"])
        drop_cols = [c for c in drop_cols if c in df_in.columns]

        df = df_in.drop(columns=drop_cols, errors="ignore").copy()
        if params.get("drop_duplicates", False):
            df = df.drop_duplicates()

        strategy = params.get("missing_strategy", "none")
        if strategy == "drop_rows":
            df = df.dropna().reset_index(drop=True)
        elif strategy in ("impute_median_mode", "impute_mean_mode"):
            for col in df.select_dtypes(include="number").columns:
                if df[col].isna().any():
                    val = df[col].median() if strategy == "impute_median_mode" else df[col].mean()
                    df[col] = df[col].fillna(val)
            for col in df.select_dtypes(exclude="number").columns:
                if df[col].isna().any():
                    m = df[col].mode(dropna=True)
                    if not m.empty:
                        df[col] = df[col].fillna(m.iloc[0])
        elif strategy == "fill_constant":
            fill_val = str(params.get("fill_value", "Unknown"))
            for col in df.select_dtypes(include="number").columns:
                df[col] = df[col].fillna(0)
            for col in df.select_dtypes(exclude="number").columns:
                df[col] = df[col].fillna(fill_val)

        profile = infer_column_profiles(df, target_col=profile_in.get("target_col"))
        ui = {
            "kind": "table_transform",
            "before_shape": list(df_in.shape),
            "after_shape": list(df.shape),
            "before_missing": int(df_in.isna().sum().sum()),
            "after_missing": int(df.isna().sum().sum()),
            "dropped_cols": drop_cols,
            "preview": _df_preview_payload(df, 10),
        }
        subtitle = f"{df.shape[0]}×{df.shape[1]} | Missing: {int(df.isna().sum().sum())}"
        code_ctx = {"resolved_drop_cols": drop_cols}
        df_out, profile_out = df, profile

    elif ntype == "outlier_handler":
        groups = get_columns_by_role_and_scale(profile_in)
        cols = [c for c in (params.get("columns") or []) if c in df_in.columns and pd.api.types.is_numeric_dtype(df_in[c])]
        if not cols:
            cols = groups["numeric_features"][:4] or groups["numeric_all"][:4]
        method = params.get("method", "clip_iqr")
        factor = float(params.get("iqr_factor", 1.5))
        sigma_k = float(params.get("sigma_k", 3.0))
        is_sigma = method.endswith("3sigma")
        is_detect = method.startswith("detect_")

        df = df_in.copy()
        affected = {}
        outlier_details = []
        for col in cols:
            s = df[col].dropna()
            if len(s) < 4:
                continue
            if is_sigma:
                mu, sd = float(s.mean()), float(s.std())
                low, high = mu - sigma_k * sd, mu + sigma_k * sd
            else:
                q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
                iqr = q3 - q1
                low, high = q1 - factor * iqr, q3 + factor * iqr

            out_mask = (df[col] < low) | (df[col] > high)
            out_vals = df.loc[out_mask, col].dropna()
            cnt = int(len(out_vals))
            affected[col] = cnt
            outlier_details.append(
                {
                    "col": col,
                    "rule": f"{sigma_k:g}-Sigma" if is_sigma else f"IQR×{factor:g}",
                    "low": round(low, 4),
                    "high": round(high, 4),
                    "count": cnt,
                    "samples": [{"row": int(idx), "value": round(float(val), 4)} for idx, val in out_vals.head(25).items()],
                }
            )
            if method in ("clip_iqr", "clip_3sigma"):
                df[col] = df[col].clip(low, high)
            elif method in ("remove_iqr", "remove_3sigma"):
                df = df[df[col].between(low, high) | df[col].isna()]
        df = df.reset_index(drop=True)

        # Mini visualization for the first column
        img_b64 = None
        if cols:
            c0 = cols[0]
            if is_detect:
                fig, ax = plt.subplots(figsize=(7.2, 3.5))
                s0 = df_in[c0].dropna()
                d0 = outlier_details[0] if outlier_details else None
                sbn.histplot(s0, bins=18, kde=True, color="#0072B2", alpha=0.6, ax=ax)
                if d0:
                    ax.axvline(d0["low"], color="#dc2626", linestyle="--", label=f"Ngưỡng dưới: {d0['low']}")
                    ax.axvline(d0["high"], color="#dc2626", linestyle="--", label=f"Ngưỡng trên: {d0['high']}")
                    ax.legend(frameon=False, fontsize=8.5)
                ax.set_title(f"Phát hiện ngoại lai {d0['rule'] if d0 else ''} ({c0})", fontsize=10, fontweight="bold")
                _apply_ch3_style(ax, "y")
            else:
                fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.3))
                sbn.boxplot(y=df_in[c0].dropna(), color="#E69F00", ax=axes[0])
                axes[0].set_title(f"Trước xử lý ({c0})", fontsize=10)
                sbn.boxplot(y=df[c0].dropna(), color="#009E73", ax=axes[1])
                axes[1].set_title(f"Sau xử lý ({c0})", fontsize=10)
                for a in axes:
                    _apply_ch3_style(a, "y")
            plt.tight_layout()
            img_b64 = _fig_to_base64(fig)

        profile = infer_column_profiles(df, target_col=profile_in.get("target_col"))
        ui = {
            "kind": "outlier_result",
            "method": method,
            "affected": affected,
            "outlier_details": outlier_details,
            "before_rows": int(len(df_in)),
            "after_rows": int(len(df)),
            "image_base64": img_b64,
            "preview": _df_preview_payload(df, 8),
        }
        total_out = sum(affected.values())
        subtitle = f"{method}: {total_out} ngoại lai ({len(df)} dòng)"
        code_ctx = {"resolved_cols": cols}
        df_out, profile_out = df, profile

    elif ntype == "transform_scale":
        groups = get_columns_by_role_and_scale(profile_in)
        df = df_in.copy()
        log_cols = [c for c in (params.get("log_cols") or []) if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        for col in log_cols:
            df[col] = np.log1p(df[col].clip(lower=0))

        bin_col = params.get("bin_col") or ""
        if bin_col in df.columns and pd.api.types.is_numeric_dtype(df[bin_col]):
            n_bins = max(2, int(params.get("n_bins", 5)))
            if params.get("bin_method") == "quantile":
                df[f"{bin_col}_bin"] = pd.qcut(df[bin_col], q=n_bins, duplicates="drop").astype(str)
            else:
                df[f"{bin_col}_bin"] = pd.cut(df[bin_col], bins=n_bins).astype(str)
        else:
            bin_col = ""

        scale_method = params.get("scale_method", "none")
        scale_cols = [c for c in (params.get("scale_cols") or []) if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        if scale_method in ("standard", "minmax") and not scale_cols:
            scale_cols = groups["numeric_features"] or groups["numeric_all"]
        if scale_method in ("standard", "minmax") and scale_cols:
            scaler = StandardScaler() if scale_method == "standard" else MinMaxScaler()
            filled = df[scale_cols].fillna(df[scale_cols].median())
            df[scale_cols] = scaler.fit_transform(filled)

        profile = infer_column_profiles(df, target_col=profile_in.get("target_col"))
        ui = {
            "kind": "table_transform",
            "before_shape": list(df_in.shape),
            "after_shape": list(df.shape),
            "before_missing": int(df_in.isna().sum().sum()),
            "after_missing": int(df.isna().sum().sum()),
            "dropped_cols": [],
            "preview": _df_preview_payload(df, 10),
        }
        parts = []
        if log_cols:
            parts.append(f"Log1p({len(log_cols)})")
        if bin_col:
            parts.append(f"Bin({bin_col})")
        if scale_method != "none":
            parts.append(scale_method)
        subtitle = ", ".join(parts) or "Chưa chọn biến đổi"
        code_ctx = {"resolved_log_cols": log_cols, "resolved_scale_cols": scale_cols}
        df_out, profile_out = df, profile

    elif ntype == "chart_advisor":
        groups = get_columns_by_role_and_scale(profile_in)
        sel = [c for c in (params.get("selected_cols") or []) if c in df_in.columns]
        if not sel:
            default_pair = []
            if groups["numeric_features"]:
                default_pair.append(groups["numeric_features"][0])
            if len(groups["numeric_features"]) > 1:
                default_pair.append(groups["numeric_features"][1])
            elif groups["categorical_all"]:
                default_pair.append(groups["categorical_all"][0])
            sel = default_pair
        advice = recommend_charts(df_in, profile_in, sel)
        ui = {"kind": "chart_advisor", **advice}
        subtitle = f"{len(advice['recommendations'])} gợi ý cho {len(sel)} cột"
        code_ctx = {"resolved_cols": sel}
        df_out, profile_out = df_in, profile_in

    elif ntype == "dist_chart":
        groups = get_columns_by_role_and_scale(profile_in)
        ctype = params.get("chart_type", "histogram")
        x_col = params.get("x_col") if params.get("x_col") in df_in.columns else _pick_default_num(groups, 0)
        if not x_col:
            raise ValueError("Không tìm thấy cột định lượng phù hợp để vẽ biểu đồ phân phối.")
        group_col = params.get("group_col") if params.get("group_col") in df_in.columns and params.get("group_col") != x_col else ""
        log_scale = bool(params.get("log_scale", False))
        limit_colors = bool(params.get("limit_colors", True))
        bins = max(3, int(params.get("bins", 15)))
        xlabel = str(params.get("xlabel") or "")
        ylabel = str(params.get("ylabel") or "")
        show_legend = bool(params.get("show_legend", True))
        title = params.get("title") or f"Phân phối {x_col} ({ctype})"

        warnings.extend(check_chart_guardrails("dist_chart", {**params, "x_col": x_col, "group_col": group_col}, df_in, profile_in))

        plot_df = df_in.copy()
        group_capped = False
        if group_col and limit_colors:
            plot_df[group_col], group_capped = _limit_top_categories(plot_df[group_col], 5)
        elif group_col:
            plot_df[group_col] = plot_df[group_col].fillna("NA").astype(str)

        if log_scale and (plot_df[x_col].dropna() <= 0).any():
            plot_df = plot_df[plot_df[x_col] > 0]
            warnings.append(f"Đã lọc các giá trị ≤ 0 của '{x_col}' để hiển thị trên trục Log.")

        extra_note = ""
        bins_list = _parse_bins_list(str(params.get("bins_list") or "5, 10, 20"))
        multi_cols = [c for c in (params.get("multi_cols") or []) if c in df_in.columns and pd.api.types.is_numeric_dtype(df_in[c])]
        if not multi_cols:
            multi_cols = [c for c in groups["numeric_features"] if c.lower() not in ("year", "nam", "năm")][:8] or groups["numeric_all"][:8] or [x_col]

        ridge_col = ""
        if ctype == "ridgeline":
            ridge_col = group_col or (_pick_default_cat(groups, profile_in, 0) if groups["categorical_all"] else "")
            if ridge_col and ridge_col != group_col:
                if limit_colors:
                    plot_df[ridge_col], group_capped = _limit_top_categories(plot_df[ridge_col], 6)
                else:
                    plot_df[ridge_col] = plot_df[ridge_col].fillna("NA").astype(str)

        if ctype == "multi_bins_hist":
            fig, axes = plt.subplots(1, len(bins_list), figsize=(4.4 * len(bins_list), 4.2))
            axes_list = [axes] if len(bins_list) == 1 else list(axes)
            for ax, b in zip(axes_list, bins_list):
                sbn.histplot(data=plot_df, x=x_col, bins=b, kde=True, color=OKABE_ITO[0], alpha=0.65, ax=ax)
                if log_scale:
                    ax.set_xscale("log")
                ax.set_title(f"Bins = {b}", fontweight="bold")
                _apply_labels_and_legend(ax, xlabel, ylabel, show_legend)
                _apply_ch3_style(ax, "y")
            fig.suptitle(title, fontweight="bold", y=1.03)
            plt.tight_layout()
        elif ctype == "multi_boxplot":
            fig, axes = plt.subplots(1, len(multi_cols), figsize=(max(7.5, 2.7 * len(multi_cols)), 4.4))
            axes_list = [axes] if len(multi_cols) == 1 else list(axes)
            out_notes = []
            for idx_c, (ax, c) in enumerate(zip(axes_list, multi_cols)):
                s_c = df_in[c].dropna()
                if log_scale:
                    s_c = s_c[s_c > 0]
                sbn.boxplot(y=s_c, color=OKABE_ITO[idx_c % len(OKABE_ITO)], ax=ax)
                if log_scale:
                    ax.set_yscale("log")
                ax.set_title(c, fontweight="bold", fontsize=10)
                _apply_labels_and_legend(ax, xlabel, ylabel, False)
                _apply_ch3_style(ax, "y")
                if len(s_c) >= 4:
                    q1, q3 = float(s_c.quantile(0.25)), float(s_c.quantile(0.75))
                    iqr = q3 - q1
                    n_out = int(((s_c < q1 - 1.5 * iqr) | (s_c > q3 + 1.5 * iqr)).sum())
                    if n_out > 0:
                        out_notes.append(f"{c} ({n_out} điểm)")
            extra_note = ("Các cột chứa outlier (IQR): " + ", ".join(out_notes)) if out_notes else "Không phát hiện outlier (IQR) ở các cột đã chọn."
            fig.suptitle(title, fontweight="bold", y=1.03)
            plt.tight_layout()
        elif ctype == "ridgeline":
            if ridge_col:
                cats = plot_df[ridge_col].value_counts().index.tolist()[:6]
                fig, axes = plt.subplots(len(cats), 1, figsize=(7.8, max(3.6, 1.35 * len(cats))), sharex=True)
                axes_list = [axes] if len(cats) == 1 else list(axes)
                for idx_r, (ax, cat) in enumerate(zip(axes_list, cats)):
                    sub_vals = plot_df.loc[plot_df[ridge_col] == cat, x_col].dropna()
                    c_ok = OKABE_ITO[idx_r % len(OKABE_ITO)]
                    if len(sub_vals) >= 2 and sub_vals.nunique() > 1:
                        sbn.kdeplot(x=sub_vals, fill=True, alpha=0.65, color=c_ok, ax=ax)
                    elif len(sub_vals) >= 1:
                        ax.axvline(float(sub_vals.iloc[0]), color=c_ok, linewidth=2.5)
                    ax.set_yticks([])
                    ax.set_ylabel(str(cat), rotation=0, ha="right", va="center", fontsize=9, fontweight="bold")
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    ax.spines["left"].set_visible(False)
                    if log_scale:
                        ax.set_xscale("log")
                if xlabel:
                    axes_list[-1].set_xlabel(xlabel, fontweight="bold")
                fig.suptitle(title, fontweight="bold", y=1.01)
                plt.tight_layout()
            else:
                warnings.append("Bộ dữ liệu chưa có cột phân loại để phân tầng Ridgeline; đang hiển thị KDE đơn.")
                fig, ax = plt.subplots(figsize=(7.6, 4.6))
                sbn.kdeplot(data=plot_df, x=x_col, fill=True, alpha=0.5, color=OKABE_ITO[0], ax=ax)
                if log_scale:
                    ax.set_xscale("log")
                _apply_ch3_style(ax, "y")
                ax.set_title(title, fontweight="bold", pad=10)
                _apply_labels_and_legend(ax, xlabel, ylabel, show_legend)
                plt.tight_layout()
        else:
            fig, ax = plt.subplots(figsize=(7.6, 4.6))
            if ctype == "qq":
                vals = plot_df[x_col].dropna()
                if log_scale:
                    vals = np.log1p(vals[vals >= 0])
                stats.probplot(vals, dist="norm", plot=ax)
                _apply_ch3_style(ax, "both")
            else:
                pal_n = OKABE_ITO[: max(1, plot_df[group_col].nunique())] if group_col else OKABE_ITO
                hue_kw = {"hue": group_col, "palette": pal_n} if group_col else {}
                if ctype == "histogram":
                    sbn.histplot(data=plot_df, x=x_col, bins=bins, kde=True, alpha=0.65, ax=ax, **hue_kw)
                elif ctype == "kde":
                    sbn.kdeplot(data=plot_df, x=x_col, fill=True, alpha=0.35, ax=ax, **hue_kw)
                elif ctype == "boxplot":
                    if group_col:
                        sbn.boxplot(data=plot_df, x=group_col, y=x_col, hue=group_col, legend=False, palette=pal_n, ax=ax)
                    else:
                        sbn.boxplot(data=plot_df, y=x_col, color=OKABE_ITO[0], ax=ax)
                elif ctype == "violin":
                    if group_col:
                        sbn.violinplot(data=plot_df, x=group_col, y=x_col, hue=group_col, legend=False, palette=pal_n, inner="quartile", ax=ax)
                    else:
                        sbn.violinplot(data=plot_df, y=x_col, color=OKABE_ITO[0], inner="quartile", ax=ax)
                elif ctype == "violin_strip":
                    if group_col:
                        sbn.violinplot(data=plot_df, x=group_col, y=x_col, hue=group_col, legend=False, palette=pal_n, inner=None, alpha=0.45, ax=ax)
                        sbn.stripplot(data=plot_df, x=group_col, y=x_col, hue=group_col, legend=False, palette=pal_n, size=3.5, alpha=0.65, jitter=True, ax=ax)
                    else:
                        sbn.violinplot(data=plot_df, y=x_col, color=OKABE_ITO[0], inner=None, alpha=0.45, ax=ax)
                        sbn.stripplot(data=plot_df, y=x_col, color="#1e293b", size=3.5, alpha=0.65, jitter=True, ax=ax)
                elif ctype == "strip":
                    if group_col:
                        sbn.stripplot(data=plot_df, x=group_col, y=x_col, hue=group_col, legend=False, palette=pal_n, alpha=0.6, jitter=True, ax=ax)
                    else:
                        sbn.stripplot(data=plot_df, y=x_col, color=OKABE_ITO[0], alpha=0.6, jitter=True, ax=ax)
                elif ctype == "ecdf":
                    sbn.ecdfplot(data=plot_df, x=x_col, ax=ax, **hue_kw)

                if log_scale:
                    if ctype in ("boxplot", "violin", "violin_strip", "strip"):
                        ax.set_yscale("log")
                    else:
                        ax.set_xscale("log")
                _apply_ch3_style(ax, "y")

            ax.set_title(title, fontweight="bold", pad=10)
            _apply_labels_and_legend(ax, xlabel, ylabel, show_legend)
            plt.tight_layout()

        ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig), "extra_note": extra_note}
        if ctype == "multi_boxplot":
            subtitle = f"multi_boxplot: {len(multi_cols)} cột"
        elif ctype == "multi_bins_hist":
            subtitle = f"multi_bins_hist: {x_col} ({len(bins_list)} bins)"
        elif ctype == "ridgeline":
            subtitle = f"ridgeline: {x_col}" + (f" theo {ridge_col}" if ridge_col else "")
        else:
            subtitle = f"{ctype}: {x_col}" + (f" theo {group_col}" if group_col else "")
        code_ctx = {"x_col": x_col, "group_col": group_col, "ridge_col": ridge_col, "group_capped": group_capped, "bins_list": bins_list, "multi_cols": multi_cols}
        df_out, profile_out = df_in, profile_in

    elif ntype in ("amount_chart", "composition_chart"):
        groups = get_columns_by_role_and_scale(profile_in)
        default_ctype = "pie" if ntype == "composition_chart" else "bar_v"
        ctype = params.get("chart_type", default_ctype)
        cat_col = params.get("cat_col") if params.get("cat_col") in df_in.columns else _pick_default_cat(groups, profile_in, 0)
        if not cat_col:
            cat_col = str(df_in.columns[0])
        subcat_col = params.get("subcat_col") if params.get("subcat_col") in df_in.columns and params.get("subcat_col") != cat_col else ""
        facet_col = params.get("facet_col") if params.get("facet_col") in df_in.columns and params.get("facet_col") not in (cat_col, subcat_col) else ""
        if ctype in ("grouped_bar", "stacked_bar", "parallel_sets", "nested_pies", "marimekko") and not subcat_col:
            others = [c for c in groups["categorical_all"] if c != cat_col]
            if others:
                subcat_col = others[0]
        val_col = params.get("val_col") if params.get("val_col") in df_in.columns and pd.api.types.is_numeric_dtype(df_in[params.get("val_col")]) else ""
        agg_func = params.get("agg_func", "count")
        stat_mode = params.get("stat_mode", "raw")
        log_scale = bool(params.get("log_scale", False))
        limit_colors = bool(params.get("limit_colors", True))
        xlabel = str(params.get("xlabel") or "")
        ylabel = str(params.get("ylabel") or "")
        show_legend = bool(params.get("show_legend", True))
        title = params.get("title") or f"{cat_col} ({ctype})"

        warnings.extend(check_chart_guardrails(ntype, {**params, "cat_col": cat_col, "subcat_col": subcat_col}, df_in, profile_in))

        if ctype == "parallel_sets":
            extra = [c for c in (params.get("extra_cat_cols") or []) if c in df_in.columns and c not in (cat_col, subcat_col)]
            dims = [c for c in [cat_col, subcat_col, *extra] if c]
            if len(dims) < 2:
                dims = groups["categorical_all"][:3] or dims
            par_df = df_in[dims].copy()
            if limit_colors:
                for d in dims:
                    if par_df[d].nunique(dropna=True) > 10:
                        par_df[d], _ = _limit_top_categories(par_df[d], 6)
            fig = px.parallel_categories(par_df, dimensions=dims, title=title)
            fig.update_layout(height=460, margin=dict(l=20, r=20, t=45, b=20))
            ui = {"kind": "chart", "render_mode": "plotly", "plotly_json": json.loads(fig.to_json())}
            subtitle = f"Parallel sets: {' → '.join(dims[:3])}"
            code_ctx = {"cat_col": cat_col, "subcat_col": subcat_col, "val_col": val_col, "resolved_dims": dims}
        elif ctype == "nested_pies":
            if not subcat_col:
                warnings.append("Nested pies cần 2 biến phân loại; đang hiển thị Donut 1 biến.")
                agg_s = df_in[cat_col].fillna("NA").astype(str).value_counts().head(5)
                fig, ax = plt.subplots(figsize=(6.4, 5.2))
                ax.pie(agg_s.values, labels=agg_s.index, autopct="%.1f%%", colors=OKABE_ITO[: len(agg_s)], wedgeprops=dict(width=0.42, edgecolor="white"))
                ax.set_title(title, fontweight="bold")
                plt.tight_layout()
                ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig)}
                subtitle = f"Nested pies (1 biến): {cat_col}"
                code_ctx = {"cat_col": cat_col, "subcat_col": "", "val_col": val_col}
            else:
                work_df = df_in.copy()
                work_df[cat_col] = work_df[cat_col].fillna("NA").astype(str)
                work_df[subcat_col] = work_df[subcat_col].fillna("NA").astype(str)
                if val_col and agg_func != "count":
                    agg2 = getattr(work_df.groupby([cat_col, subcat_col])[val_col], agg_func)().reset_index(name="_v")
                else:
                    agg2 = work_df.groupby([cat_col, subcat_col]).size().reset_index(name="_v")
                agg2 = agg2[agg2["_v"] > 0]
                if agg2.empty:
                    raise ValueError("Nested pies yêu cầu các giá trị tổng hợp > 0.")
                outer = agg2.groupby(cat_col)["_v"].sum().sort_values(ascending=False)
                if limit_colors and len(outer) > 5:
                    outer = outer.iloc[:5]
                agg2 = agg2[agg2[cat_col].isin(outer.index)].copy()
                agg2["_ord"] = agg2[cat_col].map({k: i for i, k in enumerate(outer.index)})
                agg2 = agg2.sort_values(["_ord", "_v"], ascending=[True, False])

                inner_colors = OKABE_ITO[: len(outer)]
                color_map = {k: inner_colors[i] for i, k in enumerate(outer.index)}
                sub_idx: dict[str, int] = {}
                outer_colors = []
                for k in agg2[cat_col]:
                    idx_s = sub_idx.get(k, 0)
                    sub_idx[k] = idx_s + 1
                    alpha_tint = max(0.38, 0.85 - idx_s * 0.14)
                    outer_colors.append(plt.matplotlib.colors.to_rgba(color_map[k], alpha_tint))

                total_v = max(float(agg2["_v"].sum()), 1.0)
                outer_labels = [
                    str(lbl) if (float(v) / total_v) >= 0.035 else ""
                    for lbl, v in zip(agg2[subcat_col], agg2["_v"])
                ]
                fig, ax = plt.subplots(figsize=(6.8, 5.4))
                ax.pie(outer.values, radius=0.66, labels=outer.index, autopct="%.1f%%", pctdistance=0.52, colors=inner_colors, wedgeprops=dict(width=0.28, edgecolor="white"))
                ax.pie(agg2["_v"].values, radius=1.0, labels=outer_labels, colors=outer_colors, wedgeprops=dict(width=0.30, edgecolor="white"), textprops={"fontsize": 8})
                ax.set_title(title, fontweight="bold")
                plt.tight_layout()
                ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig)}
                subtitle = f"Nested pies: {cat_col} → {subcat_col}"
                code_ctx = {"cat_col": cat_col, "subcat_col": subcat_col, "val_col": val_col}
        elif ctype == "marimekko":
            if not subcat_col:
                warnings.append("Marimekko chart cần 2 biến phân loại; đang hiển thị Bar chart 1 biến.")
                agg_s = df_in[cat_col].fillna("NA").astype(str).value_counts().head(5)
                fig, ax = plt.subplots(figsize=(7.6, 4.6))
                bars = ax.bar(agg_s.index, agg_s.values, color=OKABE_ITO[0])
                ax.bar_label(bars, padding=3, fontsize=9)
                ax.set_title(title, fontweight="bold")
                _apply_ch3_style(ax, "y")
                plt.tight_layout()
                ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig)}
                subtitle = f"Marimekko (1 biến): {cat_col}"
                code_ctx = {"cat_col": cat_col, "subcat_col": "", "val_col": val_col}
            else:
                work_df = df_in.copy()
                work_df[cat_col] = work_df[cat_col].fillna("NA").astype(str)
                work_df[subcat_col] = work_df[subcat_col].fillna("NA").astype(str)
                if limit_colors and work_df[cat_col].nunique() > 5:
                    work_df[cat_col], _ = _limit_top_categories(work_df[cat_col], 5)
                if limit_colors and work_df[subcat_col].nunique() > 5:
                    work_df[subcat_col], _ = _limit_top_categories(work_df[subcat_col], 5)
                if val_col and agg_func != "count":
                    ct = work_df.pivot_table(index=cat_col, columns=subcat_col, values=val_col, aggfunc=agg_func, fill_value=0).clip(lower=0)
                else:
                    ct = pd.crosstab(work_df[cat_col], work_df[subcat_col])
                row_sums = ct.sum(axis=1)
                ct = ct[row_sums > 0]
                row_sums = ct.sum(axis=1)
                if ct.empty or float(row_sums.sum()) <= 0:
                    raise ValueError("Marimekko chart cần giá trị > 0 để chia chiều rộng cột.")
                widths = (row_sums / float(row_sums.sum()) * 100.0).to_numpy()
                x_lefts = np.concatenate([[0.0], np.cumsum(widths[:-1])])
                pct = ct.div(row_sums, axis=0) * 100.0

                fig, ax = plt.subplots(figsize=(8.6, 4.9))
                bottom = np.zeros(len(ct))
                for j, col in enumerate(pct.columns):
                    h = pct[col].to_numpy()
                    ax.bar(x_lefts, h, width=widths, bottom=bottom, align="edge", edgecolor="white", linewidth=1.5, color=OKABE_ITO[j % len(OKABE_ITO)], label=str(col))
                    bottom += h
                ax.set_xticks(x_lefts + widths / 2.0)
                ax.set_xticklabels([f"{c}\n({w:.1f}%)" for c, w in zip(ct.index, widths)], fontsize=9)
                ax.set_xlim(0, 100)
                ax.set_ylim(0, 100)
                ax.set_title(title, fontweight="bold")
                _apply_labels_and_legend(ax, xlabel, ylabel or "Tỷ lệ thành phần (%)", False)
                if show_legend:
                    ax.legend(title=subcat_col, frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
                _apply_ch3_style(ax, "y")
                plt.tight_layout()
                ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig)}
                subtitle = f"Marimekko: {cat_col} × {subcat_col}"
                code_ctx = {"cat_col": cat_col, "subcat_col": subcat_col, "val_col": val_col}
        elif ctype == "treemap":
            path_cols = [c for c in [cat_col, subcat_col] if c]
            tdf = df_in.dropna(subset=path_cols).copy()
            for c in path_cols:
                tdf[c] = tdf[c].astype(str)
            if val_col and agg_func != "count":
                tdf = getattr(tdf.groupby(path_cols, as_index=False)[val_col], agg_func)()
                fig = px.treemap(tdf, path=path_cols, values=val_col, title=title, color_discrete_sequence=OKABE_ITO)
            else:
                tdf["_count"] = 1
                fig = px.treemap(tdf, path=path_cols, values="_count", title=title, color_discrete_sequence=OKABE_ITO)
            fig.update_layout(height=460, margin=dict(l=15, r=15, t=45, b=15))
            ui = {"kind": "chart", "render_mode": "plotly", "plotly_json": json.loads(fig.to_json())}
            subtitle = f"Treemap: {' / '.join(path_cols)}"
            code_ctx = {"cat_col": cat_col, "subcat_col": subcat_col, "val_col": val_col}
        elif facet_col and ctype in ("bar_v", "bar_h", "grouped_bar", "stacked_bar"):
            f_series = df_in[facet_col].fillna("NA").astype(str)
            f_vals = f_series.value_counts().head(5).index.tolist()
            fig, axes = plt.subplots(1, len(f_vals), figsize=(4.3 * len(f_vals), 4.4), sharey=(ctype != "bar_h"))
            axes_list = [axes] if len(f_vals) == 1 else list(axes)
            default_lbl = "Tỷ lệ (%)" if stat_mode != "raw" else (f"{val_col} ({agg_func})" if val_col and agg_func != "count" else "Số lượng")
            for ax, fv in zip(axes_list, f_vals):
                sub = df_in[f_series == fv]
                if subcat_col or ctype in ("grouped_bar", "stacked_bar"):
                    sc_eff = subcat_col or cat_col
                    sub_work = sub.copy()
                    sub_work[cat_col] = sub_work[cat_col].fillna("NA").astype(str)
                    sub_work[sc_eff] = sub_work[sc_eff].fillna("NA").astype(str)
                    if val_col and agg_func != "count":
                        ct = sub_work.pivot_table(index=cat_col, columns=sc_eff, values=val_col, aggfunc=agg_func, fill_value=0)
                    else:
                        ct = pd.crosstab(sub_work[cat_col], sub_work[sc_eff])
                    if stat_mode == "pct_group":
                        ct = ct.div(ct.sum(axis=1).replace(0, 1), axis=0) * 100
                    elif stat_mode == "pct_total":
                        tot = max(float(ct.to_numpy().sum()), 1.0)
                        ct = ct / tot * 100
                    kind = "barh" if ctype == "bar_h" else "bar"
                    ct.plot(kind=kind, stacked=(ctype == "stacked_bar"), color=OKABE_ITO[: ct.shape[1]], ax=ax)
                    if not show_legend and ax.get_legend() is not None:
                        ax.get_legend().remove()
                else:
                    if val_col and agg_func != "count":
                        s_val = getattr(sub.groupby(cat_col)[val_col], agg_func)().sort_values(ascending=False)
                        s_val.index = s_val.index.astype(str)
                    else:
                        s_val = sub[cat_col].fillna("NA").astype(str).value_counts()
                    if stat_mode != "raw":
                        s_val = s_val / max(float(s_val.sum()), 1.0) * 100
                    if ctype == "bar_h":
                        bars = ax.barh(s_val.index[::-1], s_val.values[::-1], color=OKABE_ITO[0])
                        ax.bar_label(bars, fmt="%.1f%%" if stat_mode != "raw" else "%g", padding=3, fontsize=8.5)
                    else:
                        bars = ax.bar(s_val.index, s_val.values, color=OKABE_ITO[0])
                        ax.bar_label(bars, fmt="%.1f%%" if stat_mode != "raw" else "%g", padding=3, fontsize=8.5)
                ax.set_title(f"{facet_col} = {fv}", fontweight="bold", fontsize=10)
                _apply_labels_and_legend(ax, xlabel, ylabel or (default_lbl if ctype != "bar_h" else ""), show_legend)
                _apply_ch3_style(ax, "x" if ctype == "bar_h" else "y")
            fig.suptitle(title, fontweight="bold", y=1.03)
            plt.tight_layout()
            ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig)}
            subtitle = f"{ctype} ({stat_mode}): {cat_col} | {facet_col}"
            code_ctx = {"cat_col": cat_col, "subcat_col": subcat_col, "facet_col": facet_col, "facet_vals": f_vals, "val_col": val_col}
        elif ctype in ("grouped_bar", "stacked_bar") and subcat_col:
            work_2 = df_in.copy()
            work_2[cat_col] = work_2[cat_col].fillna("NA").astype(str)
            work_2[subcat_col] = work_2[subcat_col].fillna("NA").astype(str)
            cat_capped = False
            if limit_colors and work_2[cat_col].nunique() > 5:
                work_2[cat_col], cat_capped = _limit_top_categories(work_2[cat_col], 5)
            if limit_colors and work_2[subcat_col].nunique() > 5:
                work_2[subcat_col], _ = _limit_top_categories(work_2[subcat_col], 5)
            if val_col and agg_func != "count":
                ct = work_2.pivot_table(index=cat_col, columns=subcat_col, values=val_col, aggfunc=agg_func, fill_value=0)
            else:
                ct = pd.crosstab(work_2[cat_col], work_2[subcat_col])
            if stat_mode == "pct_group":
                ct = ct.div(ct.sum(axis=1).replace(0, 1), axis=0) * 100
            elif stat_mode == "pct_total":
                ct = ct / max(float(ct.to_numpy().sum()), 1.0) * 100
            fig, ax = plt.subplots(figsize=(8.2, 4.6))
            ct.plot(kind="bar", stacked=(ctype == "stacked_bar"), color=OKABE_ITO[: ct.shape[1]], ax=ax)
            ax.set_title(title, fontweight="bold")
            default_lbl = "Tỷ lệ (%)" if stat_mode != "raw" else (f"{val_col} ({agg_func})" if val_col and agg_func != "count" else "Số lượng")
            _apply_labels_and_legend(ax, xlabel, ylabel or default_lbl, show_legend)
            plt.xticks(rotation=20, ha="right")
            _apply_ch3_style(ax, "y")
            plt.tight_layout()
            ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig)}
            subtitle = f"{ctype}: {cat_col} × {subcat_col}"
            code_ctx = {"cat_col": cat_col, "subcat_col": subcat_col, "val_col": val_col, "cat_capped": cat_capped}
        else:
            if val_col and agg_func != "count":
                agg_s = getattr(df_in.groupby(cat_col)[val_col], agg_func)().sort_values(ascending=False)
                agg_s.index = agg_s.index.astype(str)
            else:
                agg_s = df_in[cat_col].fillna("NA").astype(str).value_counts()

            cat_capped = False
            if limit_colors and len(agg_s) > 5:
                agg_s = pd.concat([agg_s.iloc[:4], pd.Series({"Khác": agg_s.iloc[4:].sum()})])
                cat_capped = True

            if stat_mode != "raw" and ctype not in ("pie", "donut"):
                agg_s = agg_s / max(float(agg_s.sum()), 1.0) * 100

            default_lbl = "Tỷ lệ (%)" if stat_mode != "raw" else ""
            fmt_str = "%.1f%%" if stat_mode != "raw" else "%g"
            fig, ax = plt.subplots(figsize=(7.6, 4.6))
            if ctype in ("pie", "donut"):
                if (agg_s <= 0).any():
                    raise ValueError("Biểu đồ tròn/Donut yêu cầu mọi giá trị đều > 0.")
                wedge = dict(width=0.45) if ctype == "donut" else None
                ax.pie(
                    agg_s.values,
                    labels=agg_s.index,
                    autopct="%.1f%%",
                    colors=OKABE_ITO[: len(agg_s)],
                    startangle=90,
                    counterclock=False,
                    wedgeprops=wedge,
                )
            elif ctype == "dot":
                y_pos = list(agg_s.index[::-1])
                x_vals = agg_s.values[::-1]
                xmin = min(x_vals) * 0.9 if not log_scale else max(min(x_vals) * 0.8, 1e-3)
                ax.hlines(y=y_pos, xmin=xmin, xmax=x_vals, color="#cbd5e1", linewidth=1.6)
                ax.scatter(x_vals, y_pos, color=OKABE_ITO[0], s=85, zorder=3)
                if log_scale:
                    ax.set_xscale("log")
                _apply_labels_and_legend(ax, xlabel or default_lbl, ylabel, show_legend)
                _apply_ch3_style(ax, "x")
            elif ctype == "bar_h":
                bars = ax.barh(agg_s.index[::-1], agg_s.values[::-1], color=OKABE_ITO[0])
                ax.bar_label(bars, fmt=fmt_str, padding=4, fontsize=9)
                if log_scale:
                    ax.set_xscale("log")
                _apply_labels_and_legend(ax, xlabel or default_lbl, ylabel, show_legend)
                _apply_ch3_style(ax, "x")
            else:
                bars = ax.bar(agg_s.index, agg_s.values, color=OKABE_ITO[0])
                ax.bar_label(bars, fmt=fmt_str, padding=3, fontsize=9)
                if log_scale:
                    ax.set_yscale("log")
                plt.xticks(rotation=20, ha="right")
                _apply_labels_and_legend(ax, xlabel, ylabel or default_lbl, show_legend)
                _apply_ch3_style(ax, "y")

            ax.set_title(title, fontweight="bold")
            plt.tight_layout()
            ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig)}
            subtitle = f"{ctype}: {cat_col}"
            code_ctx = {"cat_col": cat_col, "subcat_col": subcat_col, "val_col": val_col, "cat_capped": cat_capped}
        df_out, profile_out = df_in, profile_in

    elif ntype == "trend_chart":
        groups = get_columns_by_role_and_scale(profile_in)
        ctype = params.get("chart_type", "line")
        raw_x = str(params.get("x_col") or "")
        if raw_x == "__index__":
            x_col = ""
        elif raw_x in df_in.columns:
            x_col = raw_x
        else:
            time_names = {"year", "nam", "năm", "date", "ngay", "month", "thang", "time", "quarter", "period"}
            dt_cols = groups.get("datetime_cols", [])
            x_col = dt_cols[0] if dt_cols else next((c for c in df_in.columns if str(c).lower() in time_names), "")

        raw_group = str(params.get("group_col") or "")
        if raw_group == "__none__":
            group_col = ""
        elif raw_group in df_in.columns and raw_group != x_col:
            group_col = raw_group
        else:
            group_col = ""

        skip_metric = {"year", "nam", "năm", "lat", "latitude", "vi_do", "lon", "lng", "longitude", "kinh_do"}
        all_num = groups["numeric_features"] or groups["numeric_all"]
        metric_pool = [c for c in all_num if c != x_col and c.lower() not in skip_metric] or [c for c in all_num if c != x_col] or all_num

        y_cols = [c for c in (params.get("y_cols") or []) if c in df_in.columns and pd.api.types.is_numeric_dtype(df_in[c])]
        if not y_cols:
            if ctype in ("radar", "radar_plotly"):
                y_cols = metric_pool[:4]
            elif ctype == "slopegraph":
                y_cols = metric_pool[:2] if len(metric_pool) >= 2 else metric_pool[:1]
            elif ctype in ("area_stacked", "stream_wiggle"):
                has_dup_x = bool(x_col and df_in[x_col].duplicated().any())
                has_auto_grp = bool(group_col or (raw_group == "" and has_dup_x and any(c != x_col and 2 <= df_in[c].nunique(dropna=True) <= 8 for c in groups["categorical_all"])))
                y_cols = metric_pool[:1] if has_auto_grp else metric_pool[:3]
            else:
                y_cols = metric_pool[:1]
        if not y_cols:
            raise ValueError("Cần ít nhất 1 cột định lượng để vẽ biểu đồ xu thế / radar.")

        x_duplicated = bool(x_col and df_in[x_col].duplicated().any())
        if raw_group == "" and not group_col and ctype in ("line", "area_overlap", "area_stacked", "stream_wiggle") and x_duplicated and len(y_cols) == 1:
            for c in groups["categorical_all"]:
                if c != x_col and 2 <= df_in[c].nunique(dropna=True) <= 8:
                    group_col = c
                    break

        agg_func = params.get("agg_func", "mean")
        if agg_func not in ("mean", "sum", "median"):
            agg_func = "mean"
        limit_colors = bool(params.get("limit_colors", True))
        smooth_window = int(params.get("smooth_window", 0) or 0)
        xlabel = str(params.get("xlabel") or "")
        ylabel = str(params.get("ylabel") or "")
        show_legend = bool(params.get("show_legend", True))
        title = params.get("title") or f"Xu thế & Hệ cực ({ctype})"

        warnings.extend(check_chart_guardrails("trend_chart", {**params, "x_col": x_col, "group_col": group_col}, df_in, profile_in))

        extra_note = ""
        group_capped = False
        slope_ctx: dict[str, Any] = {}
        if ctype == "radar_plotly":
            if len(y_cols) < 3:
                warnings.append("Radar Chart hoạt động tốt nhất khi có từ 3 biến định lượng trở lên.")
                y_cols = (groups["numeric_features"] or groups["numeric_all"])[:5]
            closed_theta = y_cols + [y_cols[0]]
            fig = go.Figure()
            if group_col:
                rdf = df_in.groupby(group_col)[y_cols].mean().head(5)
                for idx, (name, row) in enumerate(rdf.iterrows()):
                    r_vals = row.tolist()
                    r_vals = r_vals + r_vals[:1] if r_vals else r_vals
                    fig.add_trace(go.Scatterpolar(r=r_vals, theta=closed_theta, fill="toself", name=str(name), line=dict(color=OKABE_ITO[idx % len(OKABE_ITO)])))
            else:
                means = df_in[y_cols].mean().tolist()
                means = means + means[:1] if means else means
                fig.add_trace(go.Scatterpolar(r=means, theta=closed_theta, fill="toself", name="Trung bình"))
            fig.update_layout(title=title, showlegend=show_legend, height=460, polar=dict(radialaxis=dict(visible=True)))
            ui = {"kind": "chart", "render_mode": "plotly", "plotly_json": json.loads(fig.to_json())}
        elif ctype == "radar":
            if len(y_cols) < 3:
                y_cols = (groups["numeric_features"] or groups["numeric_all"])[:5]
            angles = np.linspace(0, 2 * np.pi, len(y_cols), endpoint=False).tolist()
            angles += angles[:1]
            fig, ax = plt.subplots(figsize=(6, 5.8), subplot_kw=dict(polar=True))
            if group_col:
                rdf = df_in.groupby(group_col)[y_cols].mean().head(5)
                for idx, (name, row) in enumerate(rdf.iterrows()):
                    vals = row.tolist() + [row.iloc[0]]
                    ax.plot(angles, vals, color=OKABE_ITO[idx], linewidth=2, label=str(name))
                    ax.fill(angles, vals, color=OKABE_ITO[idx], alpha=0.15)
                if show_legend:
                    ax.legend(loc="upper right", bbox_to_anchor=(1.22, 1.1))
            else:
                vals = df_in[y_cols].mean().tolist()
                vals += vals[:1]
                ax.plot(angles, vals, color=OKABE_ITO[0], linewidth=2)
                ax.fill(angles, vals, color=OKABE_ITO[0], alpha=0.2)
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(y_cols)
            ax.set_title(title, fontweight="bold", pad=16)
            plt.tight_layout()
            ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig)}
        elif ctype == "spiral":
            y0 = y_cols[0]
            if x_col and x_duplicated:
                plot_df = df_in.groupby(x_col, as_index=False)[y0].agg(agg_func).sort_values(x_col)
                extra_note = f"Trục X '{x_col}' có nhiều dòng trùng nhau → đã gộp theo {agg_func.upper()}."
            else:
                plot_df = df_in.sort_values(x_col) if x_col else df_in
            vals = pd.to_numeric(plot_df[y0], errors="coerce").dropna().to_numpy(dtype=float)
            if len(vals) < 4:
                raise ValueError("Spiral plot cần ít nhất 4 điểm dữ liệu định lượng.")
            turns = max(2, min(6, max(2, len(vals) // 14)))
            theta = np.linspace(0, 2 * np.pi * turns, len(vals), endpoint=False)
            r_base = 1.2 + theta / (2 * np.pi)
            vmin, vmax = float(vals.min()), float(vals.max())
            heights = 0.25 + 0.65 * (vals - vmin) / max(vmax - vmin, 1e-9)
            fig, ax = plt.subplots(figsize=(6.8, 6.2), subplot_kw=dict(polar=True))
            ax.plot(theta, r_base, color="#cbd5e1", linewidth=0.9)
            bars = ax.bar(theta, heights, width=(2 * np.pi * turns / len(vals)) * 0.82, bottom=r_base, alpha=0.88)
            cmap = plt.get_cmap("viridis")
            for b, v in zip(bars, vals):
                b.set_facecolor(cmap((v - vmin) / max(vmax - vmin, 1e-9)))
            if show_legend:
                fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(vmin, vmax), cmap=cmap), ax=ax, shrink=0.75, pad=0.08, label=y0)
            ax.set_yticklabels([])
            ax.set_title(title, fontweight="bold", pad=16)
            plt.tight_layout()
            ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig), "extra_note": extra_note}
        elif ctype == "slopegraph":
            y0 = y_cols[0]
            eff_group = group_col or (_pick_default_cat(groups, profile_in, 0) if x_col else "")
            if x_col and eff_group and df_in[x_col].nunique(dropna=True) >= 2:
                s_sorted = df_in.dropna(subset=[x_col, eff_group, y0]).sort_values(x_col)
                uniq_x = s_sorted[x_col].drop_duplicates().tolist()
                if len(uniq_x) >= 2:
                    t0, t1 = uniq_x[0], uniq_x[-1]
                    sub = s_sorted[s_sorted[x_col].isin([t0, t1])]
                    pv = sub.groupby([eff_group, x_col])[y0].mean().unstack().dropna().head(7)
                    if not pv.empty:
                        slope_ctx = {"slope_mode": "time_endpoints", "t0": t0.item() if hasattr(t0, "item") else t0, "t1": t1.item() if hasattr(t1, "item") else t1, "group_col": eff_group}
                        group_col = eff_group
                        left_vals = pv[t0].tolist()
                        right_vals = pv[t1].tolist()
                        lbls = pv.index.astype(str).tolist()
                        left_lbl, right_lbl = f"{x_col}: {t0}", f"{x_col}: {t1}"
            if not slope_ctx:
                if len(y_cols) >= 2:
                    y1 = y_cols[1]
                    if eff_group:
                        pv = df_in.groupby(eff_group)[[y0, y1]].mean().dropna().head(7)
                        group_col = eff_group
                    else:
                        pv = df_in[[y0, y1]].dropna().head(7)
                    left_vals = pv[y0].tolist()
                    right_vals = pv[y1].tolist()
                    lbls = pv.index.astype(str).tolist()
                    left_lbl, right_lbl = y0, y1
                    slope_ctx = {"slope_mode": "two_vars"}
                else:
                    s = df_in[y0].dropna()
                    mid = max(1, len(s) // 2)
                    left_vals = [float(s.iloc[:mid].mean())]
                    right_vals = [float(s.iloc[mid:].mean())]
                    lbls = [y0]
                    left_lbl, right_lbl = "Nửa đầu", "Nửa sau"
                    slope_ctx = {"slope_mode": "half_split"}
            fig, ax = plt.subplots(figsize=(7.6, 5.0))
            for i, (lbl, v0, v1) in enumerate(zip(lbls, left_vals, right_vals)):
                c = OKABE_ITO[i % len(OKABE_ITO)]
                ax.plot([0, 1], [v0, v1], marker="o", linewidth=2.2, color=c)
                ax.text(-0.04, v0, f"{lbl}: {v0:.2g}", ha="right", va="center", fontsize=9, color=c, fontweight="bold")
                ax.text(1.04, v1, f"{v1:.2g} ({lbl})", ha="left", va="center", fontsize=9, color=c, fontweight="bold")
            ax.set_xlim(-0.42, 1.42)
            ax.set_xticks([0, 1])
            ax.set_xticklabels([left_lbl, right_lbl], fontweight="bold")
            ax.set_title(title, fontweight="bold", pad=12)
            sbn.despine(ax=ax, bottom=True, left=True)
            plt.tight_layout()
            ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig)}
        else:
            fig, ax = plt.subplots(figsize=(8.2, 4.6))
            if group_col:
                y0 = y_cols[0]
                if len(y_cols) > 1:
                    warnings.append(f"Đang tách nhiều đường theo nhóm '{group_col}' nên chỉ vẽ biến đầu tiên '{y0}'.")
                plot_df = df_in.copy()
                if limit_colors:
                    plot_df[group_col], group_capped = _limit_top_categories(plot_df[group_col], 5)
                else:
                    plot_df[group_col] = plot_df[group_col].fillna("NA").astype(str)
                idx_arg = x_col if x_col else plot_df.index
                pv = plot_df.pivot_table(index=idx_arg, columns=group_col, values=y0, aggfunc=agg_func).sort_index()
                if ctype == "line":
                    mk = "o" if len(pv) <= 25 else None
                    for i, col in enumerate(pv.columns[:5]):
                        c_ok = OKABE_ITO[i % len(OKABE_ITO)]
                        ax.plot(pv.index, pv[col], color=c_ok, linewidth=2, marker=mk, markersize=4, label=str(col))
                        if smooth_window > 1:
                            ax.plot(pv.index, pv[col].rolling(smooth_window).mean(), linestyle="--", color=c_ok, alpha=0.65, label=f"{col} (SMA-{smooth_window})")
                elif ctype == "area_overlap":
                    for i, col in enumerate(pv.columns[:5]):
                        c_ok = OKABE_ITO[i % len(OKABE_ITO)]
                        ax.plot(pv.index, pv[col], color=c_ok, linewidth=1.6, label=str(col))
                        ax.fill_between(pv.index, pv[col], color=c_ok, alpha=0.22)
                else:
                    baseline = "wiggle" if ctype == "stream_wiggle" else "zero"
                    pv_fill = pv.iloc[:, :5].fillna(0)
                    ys = [pv_fill[c] for c in pv_fill.columns]
                    ax.stackplot(pv_fill.index, *ys, labels=[str(c) for c in pv_fill.columns], colors=OKABE_ITO[: len(pv_fill.columns)], alpha=0.82, baseline=baseline)
                default_ylbl = y0
                if raw_group == "":
                    extra_note = f"Trục X '{x_col}' có nhiều dòng theo '{group_col}' → đã tự động tách thành {min(5, len(pv.columns))} đường riêng theo '{group_col}'."
            else:
                if x_col and x_duplicated:
                    plot_df = df_in.groupby(x_col, as_index=False)[y_cols[:5]].agg(agg_func).sort_values(x_col)
                    extra_note = f"Trục X '{x_col}' có nhiều dòng trùng nhau → đã gộp theo {agg_func.upper()} để tránh nối răng cưa."
                else:
                    plot_df = df_in.sort_values(x_col) if x_col else df_in
                x_vals = plot_df[x_col] if x_col else plot_df.index
                if ctype == "line":
                    mk = "o" if len(plot_df) <= 25 else None
                    for i, yc in enumerate(y_cols[:5]):
                        ax.plot(x_vals, plot_df[yc], color=OKABE_ITO[i], linewidth=2, marker=mk, markersize=4, label=yc)
                        if smooth_window > 1:
                            ax.plot(x_vals, plot_df[yc].rolling(smooth_window).mean(), linestyle="--", color=OKABE_ITO[i], alpha=0.75, label=f"{yc} (SMA-{smooth_window})")
                elif ctype == "area_overlap":
                    for i, yc in enumerate(y_cols[:5]):
                        ax.plot(x_vals, plot_df[yc], color=OKABE_ITO[i], linewidth=1.5, label=yc)
                        ax.fill_between(x_vals, plot_df[yc], color=OKABE_ITO[i], alpha=0.25)
                else:
                    baseline = "wiggle" if ctype == "stream_wiggle" else "zero"
                    ys = [plot_df[yc].fillna(0) for yc in y_cols[:5]]
                    ax.stackplot(x_vals, *ys, labels=y_cols[:5], colors=OKABE_ITO[: len(y_cols[:5])], alpha=0.82, baseline=baseline)
                default_ylbl = y_cols[0] if len(y_cols) == 1 else ""
            if show_legend:
                ax.legend(frameon=False)
            ax.set_title(title, fontweight="bold")
            _apply_labels_and_legend(ax, xlabel or x_col, ylabel or default_ylbl, show_legend)
            _apply_ch3_style(ax, "y")
            plt.tight_layout()
            ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig), "extra_note": extra_note}

        subtitle = f"{ctype}: {y_cols[0]}" + (f" theo {group_col}" if group_col else (f" × {', '.join(y_cols[:2])}" if len(y_cols) > 1 else ""))
        code_ctx = {"x_col": x_col, "y_cols": y_cols, "group_col": group_col, "group_capped": group_capped, "x_duplicated": x_duplicated, "agg_func": agg_func, **slope_ctx}
        df_out, profile_out = df_in, profile_in

    elif ntype == "corr_chart":
        groups = get_columns_by_role_and_scale(profile_in)
        ctype = params.get("chart_type", "scatter")
        x_col = params.get("x_col") if params.get("x_col") in df_in.columns else _pick_default_num(groups, 0)
        y_col = params.get("y_col") if params.get("y_col") in df_in.columns else _pick_default_num(groups, 1)
        hue_col = params.get("hue_col") if params.get("hue_col") in df_in.columns else ""
        size_col = params.get("size_col") if params.get("size_col") in df_in.columns else ""
        facet_col = params.get("facet_col") if params.get("facet_col") in df_in.columns else ""
        corr_cols = [c for c in (params.get("corr_cols") or []) if c in df_in.columns and pd.api.types.is_numeric_dtype(df_in[c])]
        if not corr_cols:
            corr_cols = groups["numeric_all"][:8]
        alpha = float(params.get("alpha", 0.45 if len(df_in) > 500 else 0.78))
        jitter = float(params.get("jitter", 0.0))
        reg_line = bool(params.get("reg_line", False))
        limit_colors = bool(params.get("limit_colors", True))
        xlabel = str(params.get("xlabel") or "")
        ylabel = str(params.get("ylabel") or "")
        show_legend = bool(params.get("show_legend", True))
        title = params.get("title") or f"Tương quan ({ctype})"

        warnings.extend(check_chart_guardrails("corr_chart", {**params, "alpha": alpha, "hue_col": hue_col}, df_in, profile_in))

        hue_capped = False
        if ctype == "heatmap":
            if len(corr_cols) < 2:
                raise ValueError("Correlogram cần ít nhất 2 cột định lượng.")
            method = params.get("corr_method", "pearson")
            corr_mat = df_in[corr_cols].corr(method=method)
            fig, ax = plt.subplots(figsize=(7.4, 5.8))
            sbn.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
            ax.set_title(title, fontweight="bold")
            _apply_labels_and_legend(ax, xlabel, ylabel, show_legend)
            plt.tight_layout()
            ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig)}
            subtitle = f"Correlogram ({method}, {len(corr_cols)} biến)"
        elif ctype == "scatter_matrix":
            if len(corr_cols) < 2:
                raise ValueError("Scatterplot matrix cần ít nhất 2 biến định lượng.")
            if len(corr_cols) > 5:
                warnings.append("Scatterplot matrix giới hạn 5 biến đầu để giữ bố cục dễ đọc.")
            cols_use = corr_cols[:5]
            cols_need = cols_use + ([hue_col] if hue_col and hue_col not in cols_use else [])
            pair_df = df_in[cols_need].dropna().copy()
            if hue_col and limit_colors:
                pair_df[hue_col], hue_capped = _limit_top_categories(pair_df[hue_col], 5)
            elif hue_col:
                pair_df[hue_col] = pair_df[hue_col].fillna("NA").astype(str)
            pal = OKABE_ITO[: max(1, pair_df[hue_col].nunique())] if hue_col else None
            g = sbn.pairplot(pair_df, vars=cols_use, hue=hue_col or None, palette=pal, diag_kind="hist", plot_kws={"alpha": alpha, "s": 24}, height=2.0)
            g.figure.suptitle(title, y=1.02, fontweight="bold")
            ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(g.figure)}
            subtitle = f"Scatterplot matrix ({len(cols_use)} biến)"
        elif ctype == "parallel_coords":
            if len(corr_cols) < 2:
                raise ValueError("Parallel Coordinates cần ít nhất 2 cột định lượng.")
            pcol = hue_col or _pick_default_cat(groups, profile_in, 0)
            if not pcol:
                raise ValueError("Parallel Coordinates cần 1 cột phân nhóm (Hue) để tô màu đường.")
            hue_col = pcol
            norm_axes = bool(params.get("normalize_axes", True))
            num_pc = [c for c in corr_cols if c != pcol]
            cols_need = num_pc + [pcol]
            pc_df = df_in[cols_need].dropna().copy()
            pc_df[pcol], hue_capped = _limit_top_categories(pc_df[pcol], 5)
            if norm_axes and num_pc:
                for col in num_pc:
                    mn, mx = float(pc_df[col].min()), float(pc_df[col].max())
                    pc_df[col] = (pc_df[col] - mn) / (mx - mn) if mx > mn else 0.0
            fig, ax = plt.subplots(figsize=(8.6, 4.6))
            pd.plotting.parallel_coordinates(pc_df, class_column=pcol, color=OKABE_ITO[: max(1, pc_df[pcol].nunique())], alpha=0.5, ax=ax)
            ax.set_title(title, fontweight="bold")
            _apply_labels_and_legend(ax, xlabel, ylabel or ("Giá trị chuẩn hóa [0, 1]" if norm_axes else ""), show_legend)
            _apply_ch3_style(ax, "x")
            plt.tight_layout()
            ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig)}
            subtitle = f"Parallel Coords ({len(num_pc)} trục)"
        elif ctype == "small_multiples":
            if not x_col or not y_col:
                raise ValueError("Cần chọn X và Y là biến định lượng.")
            fcol = facet_col or hue_col or _pick_default_cat(groups, profile_in, 0)
            if not fcol:
                raise ValueError("Small Multiples cần 1 cột phân nhóm (Facet).")
            facet_col = fcol
            plot_df = df_in.copy()
            plot_df[fcol], _ = _limit_top_categories(plot_df[fcol], 6)
            g = sbn.relplot(data=plot_df, x=x_col, y=y_col, col=fcol, col_wrap=3, height=3.1, alpha=alpha, color=OKABE_ITO[0])
            g.figure.suptitle(title, y=1.03, fontweight="bold")
            if xlabel or ylabel:
                g.set_axis_labels(xlabel or x_col, ylabel or y_col)
            ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(g.figure)}
            subtitle = f"Small Multiples theo {fcol}"
        elif ctype == "hexbin":
            if not x_col or not y_col:
                raise ValueError("Hexbin cần 2 biến định lượng X và Y.")
            sub = df_in[[x_col, y_col]].dropna()
            fig, ax = plt.subplots(figsize=(7.4, 5.0))
            hb = ax.hexbin(sub[x_col], sub[y_col], gridsize=24, cmap="Blues", mincnt=1)
            fig.colorbar(hb, ax=ax, label="Số điểm")
            ax.set_xlabel(xlabel or x_col)
            ax.set_ylabel(ylabel or y_col)
            ax.set_title(title, fontweight="bold")
            _apply_ch3_style(ax, "both")
            plt.tight_layout()
            ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig)}
            subtitle = f"Hexbin: {x_col} vs {y_col}"
        else:
            if not x_col or not y_col:
                raise ValueError("Scatter / Bubble cần 2 biến định lượng X và Y.")
            if ctype == "bubble" and not size_col:
                cand = [c for c in (groups["numeric_features"] or groups["numeric_all"]) if c not in (x_col, y_col) and c.lower() not in ("year", "nam", "năm")]
                size_col = cand[0] if cand else y_col
            plot_df = df_in.copy()
            if jitter > 0:
                rng = np.random.default_rng(42)
                sx = float(plot_df[x_col].std() or 1.0)
                sy = float(plot_df[y_col].std() or 1.0)
                plot_df[x_col] = plot_df[x_col].astype(float) + rng.normal(0, jitter * sx, len(plot_df))
                plot_df[y_col] = plot_df[y_col].astype(float) + rng.normal(0, jitter * sy, len(plot_df))
            hue_kw: dict[str, Any] = {}
            if hue_col:
                if limit_colors:
                    plot_df[hue_col], hue_capped = _limit_top_categories(plot_df[hue_col], 5)
                else:
                    plot_df[hue_col] = plot_df[hue_col].fillna("NA").astype(str)
                hue_kw = {"hue": hue_col, "style": hue_col, "palette": OKABE_ITO[: max(1, plot_df[hue_col].nunique())]}
            if ctype == "bubble" and size_col:
                hue_kw["size"] = size_col
                hue_kw["sizes"] = (30, 320)

            fig, ax = plt.subplots(figsize=(7.4, 4.9))
            sbn.scatterplot(data=plot_df, x=x_col, y=y_col, alpha=alpha, ax=ax, **hue_kw)
            if reg_line and ctype == "scatter":
                sbn.regplot(data=plot_df, x=x_col, y=y_col, scatter=False, color="#1e293b", ax=ax)
            ax.set_title(title, fontweight="bold")
            _apply_labels_and_legend(ax, xlabel, ylabel, show_legend)
            _apply_ch3_style(ax, "both")
            plt.tight_layout()
            ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig)}
            subtitle = f"{ctype}: {x_col} vs {y_col}"

        code_ctx = {
            "x_col": x_col,
            "y_col": y_col,
            "hue_col": hue_col,
            "size_col": size_col,
            "facet_col": facet_col,
            "corr_cols": corr_cols,
            "hue_capped": hue_capped,
        }
        df_out, profile_out = df_in, profile_in

    elif ntype == "geo_chart":
        groups = get_columns_by_role_and_scale(profile_in)
        ctype = params.get("chart_type", "choropleth")
        agg_func = params.get("agg_func", "mean")
        show_legend = bool(params.get("show_legend", True))
        all_cols = list(df_in.columns)
        lat_col = params.get("lat_col") if params.get("lat_col") in all_cols else next((c for c in all_cols if c.lower() in ("lat", "latitude", "vi_do")), "")
        lon_col = params.get("lon_col") if params.get("lon_col") in all_cols else next((c for c in all_cols if c.lower() in ("lon", "lng", "longitude", "kinh_do")), "")

        loc_col = params.get("location_col") if params.get("location_col") in all_cols else ""
        if not loc_col:
            for c in all_cols:
                if c.lower() in ("iso_alpha", "iso", "iso3", "country", "nation", "quoc_gia", "state", "region"):
                    loc_col = c
                    break
            if not loc_col:
                for c in groups["categorical_all"]:
                    _, matched_cnt = resolve_iso3_series(df_in[c].head(20))
                    if matched_cnt > 0:
                        loc_col = c
                        break
            if not loc_col:
                loc_col = _pick_default_cat(groups, profile_in, 0)

        num_candidates = [c for c in (groups["numeric_features"] or groups["numeric_all"]) if c.lower() not in ("lat", "latitude", "vi_do", "lon", "lng", "longitude", "kinh_do", "year", "nam", "năm")]
        val_col = params.get("val_col") if params.get("val_col") in all_cols and pd.api.types.is_numeric_dtype(df_in[params.get("val_col")]) else (num_candidates[0] if num_candidates else "")
        size_col = params.get("size_col") if params.get("size_col") in all_cols and pd.api.types.is_numeric_dtype(df_in[params.get("size_col")]) else val_col
        color_col = params.get("color_col") if params.get("color_col") in all_cols else ""
        title = params.get("title") or (f"Bubble map: {size_col or loc_col}" if ctype == "bubble_map" else f"Choropleth: {val_col or loc_col}")

        if ctype == "bubble_map":
            fig, geo_meta = render_bubble_map(df_in, loc_col, size_col, color_col, lat_col, lon_col, agg_func, title, show_legend, OKABE_ITO)
            subtitle = f"Bubble map: {size_col or loc_col}"
        else:
            fig, geo_meta = render_choropleth(df_in, loc_col, val_col, agg_func, title, show_legend)
            subtitle = f"Choropleth: {val_col or loc_col}"

        ui = {"kind": "chart", "render_mode": "image", "image_base64": _fig_to_base64(fig), "extra_note": geo_meta.get("note", "")}
        code_ctx = {
            "location_col": loc_col,
            "val_col": val_col,
            "size_col": size_col,
            "color_col": color_col,
            "color_agg": "mean" if (color_col and pd.api.types.is_numeric_dtype(df_in[color_col])) else "first",
            "lat_col": lat_col,
            "lon_col": lon_col,
        }
        df_out, profile_out = df_in, profile_in

    elif ntype == "feature_selection":
        groups = get_columns_by_role_and_scale(profile_in)
        method = params.get("method", "anova_f")
        target_col = params.get("target_col") or profile_in.get("target_col") or ""
        num_feats = [c for c in groups["numeric_features"] if c != target_col] or [c for c in groups["numeric_all"] if c != target_col]
        if len(num_feats) < 2:
            raise ValueError("Cần ít nhất 2 cột định lượng để chọn lọc thuộc tính.")
        k_req = max(1, min(int(params.get("k_features", 5)), len(num_feats)))
        thresh = float(params.get("threshold", 0.85))

        work = df_in[num_feats + ([target_col] if target_col in df_in.columns else [])].dropna().copy()
        if len(work) < 5:
            raise ValueError("Quá ít dòng hợp lệ sau khi bỏ giá trị thiếu. Hãy nối qua Làm Sạch Dữ Liệu trước.")
        X = work[num_feats]
        scores_dict: dict[str, float] = {}

        if method == "variance":
            vars_s = X.var().sort_values(ascending=False)
            selected = vars_s.head(k_req).index.tolist()
            scores_dict = {k: round(float(v), 4) for k, v in vars_s.items()}
        elif method == "correlation":
            corr_m = X.corr().abs()
            upper = corr_m.where(np.triu(np.ones(corr_m.shape), k=1).astype(bool))
            to_drop = [col for col in upper.columns if any(upper[col] > thresh)]
            selected = [c for c in num_feats if c not in to_drop][:k_req]
            if not selected:
                selected = num_feats[:1]
            mean_corr = corr_m.mean().sort_values()
            scores_dict = {k: round(float(v), 4) for k, v in mean_corr.items()}
        else:
            if not target_col or target_col not in work.columns:
                raise ValueError(f"Phương pháp '{method}' cần chọn Biến mục tiêu (Target).")
            y = work[target_col]
            is_cls = target_col in groups["categorical_all"] or y.nunique() <= 12
            if method == "chi2":
                X_pos = MinMaxScaler().fit_transform(X)
                sc, _ = chi2(X_pos, y.astype(str) if is_cls else y)
                s_ser = pd.Series(sc, index=num_feats).fillna(0).sort_values(ascending=False)
                selected = s_ser.head(k_req).index.tolist()
                scores_dict = {k: round(float(v), 4) for k, v in s_ser.items()}
            elif method == "mutual_info":
                fn = mutual_info_classif if is_cls else mutual_info_regression
                sc = fn(X, y.astype(str) if is_cls else y, random_state=42)
                s_ser = pd.Series(sc, index=num_feats).sort_values(ascending=False)
                selected = s_ser.head(k_req).index.tolist()
                scores_dict = {k: round(float(v), 4) for k, v in s_ser.items()}
            elif method == "rfe":
                est = RandomForestClassifier(n_estimators=40, random_state=42) if is_cls else RandomForestRegressor(n_estimators=40, random_state=42)
                rfe = RFE(est, n_features_to_select=k_req)
                rfe.fit(X, y.astype(str) if is_cls else y)
                selected = [c for c, keep in zip(num_feats, rfe.support_) if keep]
                ranks = pd.Series(1.0 / rfe.ranking_, index=num_feats).sort_values(ascending=False)
                scores_dict = {k: round(float(v), 4) for k, v in ranks.items()}
            else:  # anova_f
                fn = f_classif if is_cls else f_regression
                sc, _ = fn(X, y.astype(str) if is_cls else y)
                s_ser = pd.Series(sc, index=num_feats).fillna(0).sort_values(ascending=False)
                selected = s_ser.head(k_req).index.tolist()
                scores_dict = {k: round(float(v), 4) for k, v in s_ser.items()}

        keep_cols = selected + ([target_col] if target_col and target_col in df_in.columns and target_col not in selected else [])
        df_out = df_in[keep_cols].copy()
        profile_out = infer_column_profiles(df_out, target_col=target_col or None)

        fig, ax = plt.subplots(figsize=(7.4, 4.0))
        s_plot = pd.Series(scores_dict).sort_values()
        colors_bar = [OKABE_ITO[0] if idx in selected else "#cbd5e1" for idx in s_plot.index]
        s_plot.plot(kind="barh", color=colors_bar, ax=ax)
        ax.set_title(f"Chọn lọc thuộc tính ({method}) — Giữ {len(selected)}/{len(num_feats)} cột", fontweight="bold")
        _apply_ch3_style(ax, "x")
        plt.tight_layout()

        ui = {
            "kind": "feature_selection_result",
            "selected_features": selected,
            "scores": scores_dict,
            "image_base64": _fig_to_base64(fig),
            "preview": _df_preview_payload(df_out, 8),
        }
        subtitle = f"{method}: giữ {len(selected)}/{len(num_feats)} cột"
        code_ctx = {"selected_features": selected, "target_col": target_col, "scores_dict": scores_dict}

    elif ntype == "dim_reduction":
        groups = get_columns_by_role_and_scale(profile_in)
        algo = params.get("algorithm", "pca")
        n_comp_req = int(params.get("n_components", 2))
        color_col = params.get("color_col") if params.get("color_col") in df_in.columns else (profile_in.get("target_col") or "")
        fcols = [c for c in (params.get("feature_cols") or []) if c in df_in.columns and pd.api.types.is_numeric_dtype(df_in[c])]
        if not fcols:
            fcols = [c for c in groups["numeric_features"] if c != color_col] or [c for c in groups["numeric_all"] if c != color_col]
        if len(fcols) < 2:
            raise ValueError("Giảm chiều dữ liệu cần ít nhất 2 cột định lượng đầu vào.")

        auto_std = bool(params.get("auto_standardize", True))
        if not auto_std:
            stds = df_in[fcols].std(numeric_only=True).dropna()
            if len(stds) >= 2 and (stds.max() / max(stds.min(), 1e-6)) > 3.5:
                warnings.append("Chương 5: Độ lệch chuẩn giữa các chiều chênh lệch >3.5× nhưng chưa bật Chuẩn hóa (StandardScaler). Kết quả chiếu dễ bị chi phối bởi biến có thang đo lớn.")

        cols_needed = fcols + ([color_col] if color_col and color_col not in fcols else [])
        work = df_in[cols_needed].dropna().copy()
        if len(work) < 5:
            raise ValueError("Quá ít mẫu hợp lệ sau khi bỏ Missing. Hãy nối qua Làm Sạch Dữ Liệu trước.")

        X_in = work[fcols].to_numpy(dtype=float)
        if auto_std:
            X_in = StandardScaler().fit_transform(X_in)

        n_comp_eff = min(n_comp_req, len(fcols))
        umap_neighbors = min(int(params.get("n_neighbors", 15)), max(2, len(work) - 1))
        var_thresh = min(0.99, max(0.50, float(params.get("variance_threshold", 0.95))))
        perp_eff = min(float(params.get("perplexity", 30)), max(2.0, float(len(work) - 1) / 3.0))

        if algo == "pca_scree":
            pca_full = PCA(random_state=42).fit(X_in)
            cum_var = np.cumsum(pca_full.explained_variance_ratio_) * 100.0
            k_thresholds = []
            for thr in (0.80, 0.90, 0.95, 0.99):
                hits = np.where(cum_var >= thr * 100.0 - 1e-9)[0]
                k_thr = int(hits[0] + 1) if len(hits) > 0 else len(fcols)
                k_thresholds.append({"threshold_pct": int(thr * 100), "k": k_thr, "actual_pct": round(float(cum_var[k_thr - 1]), 2)})

            hits_req = np.where(cum_var >= var_thresh * 100.0 - 1e-9)[0]
            k_opt = int(hits_req[0] + 1) if len(hits_req) > 0 else len(fcols)
            n_comp_eff = k_opt
            coords = pca_full.transform(X_in)[:, :k_opt]
            dim_names = [f"PC{i+1}" for i in range(k_opt)]
            var_info = [round(float(v * 100), 2) for v in pca_full.explained_variance_ratio_[:k_opt]]
            df_out = pd.DataFrame(coords, columns=dim_names, index=work.index)
            if color_col:
                df_out[color_col] = work[color_col].astype(str).values

            points = np.insert(cum_var, 0, 0.0)
            x_k = np.arange(len(points))
            fig, ax = plt.subplots(figsize=(7.6, 4.5))
            ax.plot(x_k, points, marker="o", color=OKABE_ITO[0], linewidth=2)
            for xi, yi in zip(x_k, points):
                ax.text(xi, yi + 1.8, f"{yi:.1f}%", ha="center", fontsize=8.2)
            ax.axhline(var_thresh * 100.0, color="#dc2626", linestyle="--", label=f"Ngưỡng {var_thresh * 100:.0f}%")
            ax.axvline(k_opt, color="#009E73", linestyle=":", linewidth=1.6, label=f"Chọn k = {k_opt}")
            ax.set_ylim(0, 112)
            ax.set_xlabel("Số thành phần chính (k)")
            ax.set_ylabel("Phương sai tích lũy (%)")
            ax.set_title("Chọn số chiều k tối ưu cho PCA (Scree & Tích lũy)", fontweight="bold")
            ax.legend(frameon=False)
            _apply_ch3_style(ax, "both")
            plt.tight_layout()

            ui = {
                "kind": "dim_reduction_result",
                "render_mode": "image",
                "image_base64": _fig_to_base64(fig),
                "explained_variance_pct": var_info,
                "k_thresholds": k_thresholds,
                "k_opt": k_opt,
                "preview": _df_preview_payload(df_out, 8),
            }
            profile_out = infer_column_profiles(df_out, target_col=color_col or None)
            subtitle = f"PCA Scree → k={k_opt} ({sum(var_info):.1f}% var)"
            code_ctx = {
                "feature_cols": fcols,
                "color_col": color_col,
                "n_components_eff": k_opt,
                "var_thresh": var_thresh,
                "k_opt": k_opt,
            }
        else:
            if algo == "pca":
                model = PCA(n_components=n_comp_eff, random_state=42)
                coords = model.fit_transform(X_in)
                prefix = "PC"
                var_info = [round(float(v * 100), 2) for v in model.explained_variance_ratio_]
            elif algo == "truncated_svd":
                model = TruncatedSVD(n_components=n_comp_eff, random_state=42)
                coords = model.fit_transform(X_in)
                prefix = "SVD"
                var_info = [round(float(v * 100), 2) for v in model.explained_variance_ratio_]
            elif algo == "umap":
                import umap
                mdist = float(params.get("min_dist", 0.5))
                metric = str(params.get("metric", "manhattan"))
                model = umap.UMAP(
                    n_neighbors=umap_neighbors,
                    n_components=n_comp_eff,
                    min_dist=mdist,
                    metric=metric,
                    random_state=42,
                )
                coords = model.fit_transform(X_in)
                prefix = "UMAP"
                var_info = []
            elif algo == "tsne":
                model = TSNE(n_components=n_comp_eff, perplexity=perp_eff, random_state=42)
                coords = model.fit_transform(X_in)
                prefix = "tSNE"
                var_info = []
            elif algo == "lda":
                if not color_col:
                    raise ValueError("Thuật toán LDA là giám sát (supervised) nên bắt buộc phải có cột Nhãn/Target.")
                y_lbl = work[color_col].astype(str)
                n_classes = int(y_lbl.nunique())
                if n_classes < 2:
                    raise ValueError("LDA cần ít nhất 2 lớp phân biệt trong cột Target.")
                n_comp_eff = min(n_comp_req, len(fcols), n_classes - 1)
                if n_comp_req > n_comp_eff:
                    warnings.append(f"Chương 5 (Slide 71–72): LDA bị giới hạn số chiều k ≤ (c - 1) = {n_classes - 1}. Đã tự động chiếu xuống {n_comp_eff}D.")
                model = LinearDiscriminantAnalysis(n_components=n_comp_eff)
                coords = model.fit_transform(X_in, y_lbl)
                prefix = "LD"
                var_info = [round(float(v * 100), 2) for v in getattr(model, "explained_variance_ratio_", [])]
            else:
                raise ValueError(f"Thuật toán giảm chiều không hợp lệ: {algo}")

            dim_names = [f"{prefix}{i+1}" for i in range(n_comp_eff)]
            df_out = pd.DataFrame(coords, columns=dim_names, index=work.index)
            color_capped = False
            if color_col:
                df_out[color_col] = work[color_col].astype(str).values
                plot_df = df_out.copy()
                plot_df[color_col], color_capped = _limit_top_categories(plot_df[color_col], 5)
                hue_kw = {"hue": color_col, "palette": OKABE_ITO[: max(1, plot_df[color_col].nunique())]}
            else:
                plot_df = df_out
                hue_kw = {}

            if n_comp_eff == 1:
                fig, ax = plt.subplots(figsize=(7.5, 4.4))
                sbn.kdeplot(data=plot_df, x=dim_names[0], fill=True, alpha=0.4, ax=ax, **hue_kw)
                ax.set_title(f"Giảm chiều {algo.upper()} (1D: {dim_names[0]})", fontweight="bold")
                _apply_ch3_style(ax, "y")
                plt.tight_layout()
                ui = {
                    "kind": "dim_reduction_result",
                    "render_mode": "image",
                    "image_base64": _fig_to_base64(fig),
                    "explained_variance_pct": var_info,
                    "preview": _df_preview_payload(df_out, 8),
                }
            elif n_comp_eff == 3:
                c_arg = {"color": color_col, "color_discrete_sequence": OKABE_ITO} if color_col else {}
                fig = px.scatter_3d(
                    plot_df,
                    x=dim_names[0],
                    y=dim_names[1],
                    z=dim_names[2],
                    title=f"Giảm chiều {algo.upper()} (3D)",
                    **c_arg,
                )
                fig.update_layout(height=480, margin=dict(l=10, r=10, t=45, b=10))
                ui = {
                    "kind": "dim_reduction_result",
                    "render_mode": "plotly",
                    "plotly_json": json.loads(fig.to_json()),
                    "explained_variance_pct": var_info,
                    "preview": _df_preview_payload(df_out, 8),
                }
            else:
                if algo == "pca":
                    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
                    bars = axes[0].bar(range(1, len(var_info) + 1), var_info, color=OKABE_ITO[0])
                    axes[0].bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
                    axes[0].set_title(f"Phương sai giải thích (Tổng {sum(var_info):.1f}%)", fontweight="bold")
                    axes[0].set_xlabel("Thành phần chính")
                    axes[0].set_ylabel("% Phương sai")
                    axes[0].set_xticks(range(1, len(var_info) + 1))
                    _apply_ch3_style(axes[0], "y")

                    sbn.scatterplot(data=plot_df, x="PC1", y="PC2", alpha=0.82, ax=axes[1], **hue_kw)
                    axes[1].set_title("Không gian chiếu 2D PCA", fontweight="bold")
                    _apply_ch3_style(axes[1], "both")
                    plt.tight_layout()
                else:
                    fig, ax = plt.subplots(figsize=(7.2, 4.8))
                    sbn.scatterplot(data=plot_df, x=dim_names[0], y=dim_names[1], alpha=0.82, ax=ax, **hue_kw)
                    ax.set_title(f"Kết quả giảm chiều {algo.upper()} (2D)", fontweight="bold")
                    _apply_ch3_style(ax, "both")
                    plt.tight_layout()

                ui = {
                    "kind": "dim_reduction_result",
                    "render_mode": "image",
                    "image_base64": _fig_to_base64(fig),
                    "explained_variance_pct": var_info,
                    "preview": _df_preview_payload(df_out, 8),
                }

            profile_out = infer_column_profiles(df_out, target_col=color_col or None)
            subtitle = f"{algo.upper()} → {n_comp_eff}D" + (f" ({sum(var_info):.1f}% var)" if var_info else "")
            code_ctx = {
                "feature_cols": fcols,
                "color_col": color_col,
                "n_components_eff": n_comp_eff,
                "umap_neighbors": umap_neighbors,
                "tsne_perplexity": round(perp_eff, 1),
            }

    elif ntype == "clustering_viz":
        groups = get_columns_by_role_and_scale(profile_in)
        viz_mode = params.get("viz_mode", "kmeans_silhouette")
        linkage_method = str(params.get("linkage_method", "ward"))
        if linkage_method not in ("ward", "complete", "average", "single"):
            linkage_method = "ward"

        fcols = [c for c in (params.get("feature_cols") or []) if c in df_in.columns and pd.api.types.is_numeric_dtype(df_in[c])]
        if not fcols:
            fcols = groups["numeric_features"] or groups["numeric_all"]
        if len(fcols) < 2:
            raise ValueError("Gom cụm cần ít nhất 2 cột định lượng đầu vào.")

        work = df_in.dropna(subset=fcols).copy()
        if len(work) < 6:
            raise ValueError("Cần ít nhất 6 dòng hợp lệ sau khi bỏ Missing để thực hiện gom cụm.")

        k_eff = max(2, min(int(params.get("n_clusters", 3)), min(8, len(work) - 1)))
        auto_std = bool(params.get("auto_standardize", True))
        if not auto_std:
            stds = work[fcols].std(numeric_only=True).dropna()
            if len(stds) >= 2 and (stds.max() / max(stds.min(), 1e-6)) > 3.5:
                warnings.append("Chương 5 (Slide 10): Các biến có độ lệch chuẩn chênh lệch >3.5×; gom cụm theo khoảng cách Euclidean nên bật StandardScaler.")
        if k_eff > 5 and viz_mode != "elbow_silhouette_k":
            warnings.append("Chương 3 (Slide 79): Số cụm k > 5 vượt giới hạn ≤ 5 màu sắc trực quan; nên cân nhắc k ≤ 5 để dễ phân biệt cụm.")

        X_in = work[fcols].to_numpy(dtype=float)
        if auto_std:
            X_in = StandardScaler().fit_transform(X_in)

        k_range: list[int] = []
        if viz_mode in ("kmeans_silhouette", "kmeans_scatter"):
            km = KMeans(n_clusters=k_eff, n_init=10, random_state=42)
            labels = km.fit_predict(X_in)
            sil_avg = float(silhouette_score(X_in, labels))
            if len(fcols) > 2:
                pca_2d = PCA(n_components=2, random_state=42)
                pts_2d = pca_2d.fit_transform(X_in)
                centers_2d = pca_2d.transform(km.cluster_centers_)
                xlab, ylab = "PC1", "PC2"
            else:
                pts_2d = X_in
                centers_2d = km.cluster_centers_
                xlab, ylab = fcols[0], fcols[1]

            if viz_mode == "kmeans_silhouette":
                sil_vals = silhouette_samples(X_in, labels)
                fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
                y_lower = 10
                for i in range(k_eff):
                    vals_i = np.sort(sil_vals[labels == i])
                    y_upper = y_lower + len(vals_i)
                    axes[0].fill_betweenx(
                        np.arange(y_lower, y_upper),
                        0,
                        vals_i,
                        facecolor=OKABE_ITO[i % len(OKABE_ITO)],
                        alpha=0.82,
                    )
                    axes[0].text(-0.04, y_lower + 0.5 * len(vals_i), str(i), fontsize=9, fontweight="bold")
                    y_lower = y_upper + 10
                axes[0].axvline(sil_avg, color="#dc2626", linestyle="--", label=f"TB = {sil_avg:.3f}")
                axes[0].set_title(f"Biểu đồ Silhouette (k = {k_eff}, TB = {sil_avg:.3f})", fontweight="bold")
                axes[0].set_xlabel("Hệ số Silhouette")
                axes[0].set_yticks([])
                axes[0].legend(frameon=False)
                _apply_ch3_style(axes[0], "x")

                for i in range(k_eff):
                    mask = labels == i
                    axes[1].scatter(pts_2d[mask, 0], pts_2d[mask, 1], color=OKABE_ITO[i % len(OKABE_ITO)], alpha=0.78, label=f"Cụm {i}")
                axes[1].scatter(centers_2d[:, 0], centers_2d[:, 1], marker="X", s=170, c="#0f172a", edgecolor="white", linewidth=1.4, label="Tâm cụm")
                axes[1].set_title(f"Gom cụm k-Means (k = {k_eff})", fontweight="bold")
                axes[1].set_xlabel(xlab)
                axes[1].set_ylabel(ylab)
                axes[1].legend(frameon=False)
                _apply_ch3_style(axes[1], "both")
            else:
                fig, ax = plt.subplots(figsize=(7.6, 4.8))
                for i in range(k_eff):
                    mask = labels == i
                    ax.scatter(pts_2d[mask, 0], pts_2d[mask, 1], color=OKABE_ITO[i % len(OKABE_ITO)], alpha=0.78, label=f"Cụm {i}")
                ax.scatter(centers_2d[:, 0], centers_2d[:, 1], marker="X", s=170, c="#0f172a", edgecolor="white", linewidth=1.4, label="Tâm cụm")
                ax.set_title(f"Gom cụm k-Means (k = {k_eff}, Silhouette = {sil_avg:.3f})", fontweight="bold")
                ax.set_xlabel(xlab)
                ax.set_ylabel(ylab)
                ax.legend(frameon=False)
                _apply_ch3_style(ax, "both")
            plt.tight_layout()

        elif viz_mode == "hac_dendrogram":
            hac = AgglomerativeClustering(n_clusters=k_eff, linkage=linkage_method)
            labels = hac.fit_predict(X_in)
            sil_avg = float(silhouette_score(X_in, labels))
            Z = hierarchy.linkage(X_in, method=linkage_method)
            fig, ax = plt.subplots(figsize=(8.6, 4.8))
            cut_dist = float(0.5 * (Z[-(k_eff - 1), 2] + Z[-k_eff, 2])) if len(Z) >= k_eff else 0.0
            trunc = {"truncate_mode": "lastp", "p": 30} if len(X_in) > 50 else {}
            hierarchy.dendrogram(Z, ax=ax, color_threshold=cut_dist, **trunc)
            if cut_dist > 0:
                ax.axhline(cut_dist, color="#dc2626", linestyle="--", linewidth=1.3, label=f"Ngưỡng cắt {k_eff} cụm")
                ax.legend(frameon=False)
            ax.set_title(f"HAC Dendrogram ({linkage_method}, k = {k_eff}, Silhouette = {sil_avg:.3f})", fontweight="bold")
            ax.set_ylabel("Khoảng cách gộp cụm")
            _apply_ch3_style(ax, "y")
            plt.tight_layout()

        else:  # elbow_silhouette_k
            max_k = min(9, len(work))
            k_range = list(range(2, max_k))
            inertias, sil_scores = [], []
            for kv in k_range:
                km_tmp = KMeans(n_clusters=kv, n_init=10, random_state=42)
                lbl_tmp = km_tmp.fit_predict(X_in)
                inertias.append(float(km_tmp.inertia_))
                sil_scores.append(float(silhouette_score(X_in, lbl_tmp)))

            km = KMeans(n_clusters=k_eff, n_init=10, random_state=42)
            labels = km.fit_predict(X_in)
            sil_avg = float(silhouette_score(X_in, labels))

            fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
            axes[0].plot(k_range, inertias, marker="o", color=OKABE_ITO[0], linewidth=2)
            axes[0].set_title("Phương pháp Elbow (Inertia theo k)", fontweight="bold")
            axes[0].set_xlabel("Số cụm k")
            axes[0].set_ylabel("Inertia")
            _apply_ch3_style(axes[0], "both")

            best_k = k_range[int(np.argmax(sil_scores))]
            axes[1].plot(k_range, sil_scores, marker="s", color=OKABE_ITO[2], linewidth=2)
            axes[1].axvline(best_k, color="#dc2626", linestyle="--", alpha=0.75, label=f"Tốt nhất: k={best_k}")
            axes[1].set_title("Đánh giá Silhouette trung bình theo k", fontweight="bold")
            axes[1].set_xlabel("Số cụm k")
            axes[1].set_ylabel("Silhouette Score")
            axes[1].legend(frameon=False)
            _apply_ch3_style(axes[1], "both")
            plt.tight_layout()

        df_out = work.copy()
        df_out["cluster"] = [f"Cụm {lbl}" for lbl in labels]
        profile_out = infer_column_profiles(df_out, target_col="cluster")
        cluster_counts = {str(k_name): int(v_cnt) for k_name, v_cnt in df_out["cluster"].value_counts().sort_index().items()}

        ui = {
            "kind": "clustering_result",
            "render_mode": "image",
            "image_base64": _fig_to_base64(fig),
            "n_clusters": k_eff,
            "silhouette_avg": round(sil_avg, 4),
            "n_samples": int(len(df_out)),
            "cluster_counts": cluster_counts,
            "preview": _df_preview_payload(df_out, 8),
        }
        mode_short = {"kmeans_silhouette": "k-Means + Silhouette", "kmeans_scatter": "k-Means", "hac_dendrogram": "HAC Dendrogram", "elbow_silhouette_k": "Chọn k (Elbow/Sil)"}.get(viz_mode, viz_mode)
        subtitle = f"{mode_short} (k={k_eff}, Sil={sil_avg:.2f})"
        code_ctx = {"feature_cols": fcols, "k_eff": k_eff, "k_range": k_range}

    elif ntype == "classifier_eval":
        groups = get_columns_by_role_and_scale(profile_in)
        model_type = str(params.get("model_type") or "knn")
        target_col = params.get("target_col") if params.get("target_col") in df_in.columns else (profile_in.get("target_col") or _pick_default_cat(groups, profile_in, 0))
        if not target_col or target_col not in df_in.columns:
            raise ValueError("Phân lớp cần chọn 1 cột Nhãn/Target hợp lệ.")
        fcols = [c for c in (params.get("feature_cols") or []) if c in df_in.columns and c != target_col and pd.api.types.is_numeric_dtype(df_in[c])]
        if not fcols:
            fcols = [c for c in groups["numeric_features"] if c != target_col] or [c for c in groups["numeric_all"] if c != target_col]
        if not fcols:
            raise ValueError("Phân lớp cần ít nhất 1 cột đặc trưng định lượng.")

        work = df_in.dropna(subset=fcols + [target_col]).copy()
        if len(work) < 10:
            raise ValueError("Cần ít nhất 10 dòng hợp lệ sau khi bỏ Missing.")
        y_lbl = work[target_col].astype(str)
        if y_lbl.nunique() < 2:
            raise ValueError("Cột Target phải có ít nhất 2 lớp khác nhau.")

        test_size = min(0.45, max(0.1, float(params.get("test_size", 0.2))))
        auto_std = bool(params.get("auto_standardize", True))
        X_mat = work[fcols].to_numpy(dtype=float)
        can_stratify = int(y_lbl.value_counts().min()) >= 2
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_mat,
            y_lbl,
            test_size=test_size,
            random_state=42,
            stratify=y_lbl if can_stratify else None,
        )
        scaler = None
        if auto_std:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)

        k_req = max(1, int(params.get("k_neighbors", 5)))
        k_eff = min(k_req, len(X_tr))
        if model_type == "knn":
            clf = KNeighborsClassifier(n_neighbors=k_eff)
        elif model_type == "logreg":
            clf = LogisticRegression(max_iter=1000, random_state=42)
        else:
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)

        acc = round(float(accuracy_score(y_te, y_pred)), 4)
        rep = classification_report(y_te, y_pred, output_dict=True, zero_division=0)
        report_rows = []
        for lbl_name, metrics in rep.items():
            if isinstance(metrics, dict):
                report_rows.append(
                    {
                        "label": str(lbl_name),
                        "precision": round(float(metrics.get("precision", 0)), 3),
                        "recall": round(float(metrics.get("recall", 0)), 3),
                        "f1": round(float(metrics.get("f1-score", 0)), 3),
                        "support": int(metrics.get("support", 0)),
                    }
                )

        predicted_label = None
        parsed_sample = None
        raw_sample = str(params.get("new_sample") or "").strip()
        if raw_sample:
            try:
                vals = [float(x.strip()) for x in raw_sample.split(",") if x.strip() != ""]
                if len(vals) != len(fcols):
                    warnings.append(f"Mẫu mới cần đúng {len(fcols)} giá trị tương ứng với {fcols}, nhưng nhận được {len(vals)} giá trị.")
                else:
                    parsed_sample = vals
                    x_new = np.array([vals], dtype=float)
                    if scaler is not None:
                        x_new = scaler.transform(x_new)
                    predicted_label = str(clf.predict(x_new)[0])
            except ValueError:
                warnings.append("Mẫu mới không hợp lệ. Hãy nhập các số cách nhau bằng dấu phẩy (vd: 6.4, 3.2, 5.3, 2.3).")

        fig, ax = plt.subplots(figsize=(5.6, 4.5))
        ConfusionMatrixDisplay.from_predictions(y_te, y_pred, cmap="Blues", ax=ax, colorbar=False)
        ax.set_title(f"Confusion Matrix — {model_type.upper()} (Acc={acc:.2%})", fontweight="bold")
        plt.tight_layout()

        ui = {
            "kind": "classifier_eval_result",
            "render_mode": "image",
            "image_base64": _fig_to_base64(fig),
            "accuracy": acc,
            "model_type": model_type,
            "feature_cols": fcols,
            "report_rows": report_rows,
            "predicted_label": predicted_label,
        }
        subtitle = f"{model_type.upper()}: Acc = {acc:.1%}" + (f" | Pred: {predicted_label}" if predicted_label else "")
        code_ctx = {
            "target_col": target_col,
            "feature_cols": fcols,
            "test_size": test_size,
            "k_eff": k_eff,
            "can_stratify": can_stratify,
            "parsed_sample": parsed_sample,
        }
        df_out, profile_out = df_in, profile_in
    else:
        raise ValueError(f"Loại widget không hợp lệ: {ntype}")

    code_info = _build_node_code(ntype, in_var, out_var, params, code_ctx)
    resolved_params = {k: v for k, v in code_ctx.items() if k in ("x_col", "y_cols", "y_col", "group_col", "cat_col", "subcat_col", "val_col", "hue_col", "size_col", "facet_col", "location_col", "lat_col", "lon_col")}
    return {
        "df_out": df_out,
        "profile_out": profile_out,
        "subtitle": subtitle,
        "warnings": warnings,
        "ui": ui,
        "resolved_params": resolved_params,
        "cell_preview": {
            "markdown": code_info["markdown"],
            "code": code_info["code"],
            "imports": sorted(code_info["imports"]),
            "needs_okabe_ito": code_info["needs_okabe_ito"],
        },
        "available_columns": [c["name"] for c in profile_in["columns"]] if profile_in else [c["name"] for c in profile_out["columns"]],
        "column_profiles": profile_in["columns"] if profile_in else profile_out["columns"],
    }


def execute_pipeline(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    target_node_id: str | None = None,
) -> dict[str, Any]:
    order, parents_map = _topological_sort(nodes, edges)
    results: dict[str, dict[str, Any]] = {}
    runtime_state: dict[str, tuple[pd.DataFrame, dict[str, Any], str, str]] = {}

    # Variable name allocator matching notebook_exporter
    var_counts: dict[str, int] = {}
    base_var_map = {
        "data_source": "df",
        "filter_compute": "df_sub",
        "clean_missing": "df_clean",
        "outlier_handler": "df_outlier",
        "transform_scale": "df_scaled",
        "composition_chart": "df_comp",
        "geo_chart": "df_geo",
        "feature_selection": "df_selected",
        "dim_reduction": "df_reduced",
        "clustering_viz": "df_cluster",
    }

    def next_var(ntype: str, params: dict[str, Any]) -> str:
        base = base_var_map.get(ntype, "df")
        if ntype == "dim_reduction":
            algo = params.get("algorithm", "pca")
            base = f"df_{'svd' if algo == 'truncated_svd' else ('pca' if algo == 'pca_scree' else algo)}"
        cnt = var_counts.get(base, 0) + 1
        var_counts[base] = cnt
        return base if cnt == 1 else f"{base}_{cnt}"

    for node in order:
        nid = node["id"]
        ntype = node["type"]
        params = node.get("params") or {}
        p_ids = parents_map.get(nid, [])

        if ntype == "data_source":
            in_var = ""
            out_var = next_var(ntype, params)
            df_in, profile_in, parent_hash = None, None, "ROOT"
        else:
            if not p_ids:
                results[nid] = {
                    "status": "idle",
                    "subtitle": "Chờ nối dây dữ liệu đầu vào",
                    "warnings": [],
                    "ui": {"kind": "unconnected"},
                    "cell_preview": {"markdown": "", "code": "", "imports": [], "needs_okabe_ito": False},
                    "available_columns": [],
                    "column_profiles": [],
                }
                continue
            pid = p_ids[0]
            if pid not in runtime_state:
                results[nid] = {
                    "status": "error",
                    "subtitle": "Node đầu vào chưa chạy thành công",
                    "error": results.get(pid, {}).get("error", "Thiếu dữ liệu từ node cha."),
                    "warnings": [],
                    "ui": {"kind": "error"},
                    "cell_preview": {"markdown": "", "code": "", "imports": [], "needs_okabe_ito": False},
                    "available_columns": [],
                    "column_profiles": [],
                }
                continue
            df_in, profile_in, in_var, parent_hash = runtime_state[pid]
            if ntype in ("data_audit", "error_viz", "desc_stats", "chart_advisor", "dist_chart", "amount_chart", "composition_chart", "trend_chart", "corr_chart", "geo_chart", "classifier_eval"):
                out_var = in_var
            else:
                out_var = next_var(ntype, params)

        cache_payload = json.dumps(
            {"type": ntype, "params": params, "in_var": in_var, "out_var": out_var, "parent": parent_hash},
            sort_keys=True,
            default=str,
        )
        cache_key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()

        try:
            if cache_key in _NODE_CACHE:
                cached = _NODE_CACHE[cache_key]
            else:
                cached = _execute_single_node(node, df_in, profile_in, in_var, out_var)
                if len(_NODE_CACHE) > 80:
                    _NODE_CACHE.clear()
                _NODE_CACHE[cache_key] = cached

            runtime_state[nid] = (cached["df_out"], cached["profile_out"], out_var, cache_key)
            results[nid] = {
                "status": "ok",
                "subtitle": cached["subtitle"],
                "warnings": cached["warnings"],
                "ui": cached["ui"],
                "resolved_params": cached.get("resolved_params", {}),
                "cell_preview": cached["cell_preview"],
                "available_columns": cached["available_columns"],
                "column_profiles": cached["column_profiles"],
                "in_var": in_var,
                "out_var": out_var,
            }
        except Exception as exc:
            results[nid] = {
                "status": "error",
                "subtitle": "Lỗi cấu hình / dữ liệu",
                "error": str(exc),
                "warnings": [],
                "ui": {"kind": "error", "message": str(exc)},
                "cell_preview": {"markdown": "", "code": "", "imports": [], "needs_okabe_ito": False},
                "available_columns": [c["name"] for c in profile_in["columns"]] if profile_in else [],
                "column_profiles": profile_in["columns"] if profile_in else [],
            }

    return {
        "order": [n["id"] for n in order],
        "nodes": results,
    }
