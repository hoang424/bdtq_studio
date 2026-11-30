from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from .datasets import get_columns_by_role_and_scale


def _cramers_v_or_1to1(s1: pd.Series, s2: pd.Series) -> float:
    ct = pd.crosstab(s1.fillna("__NA__").astype(str), s2.fillna("__NA__").astype(str))
    if ct.empty or ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0
    total = float(ct.to_numpy().sum())
    if total == 0:
        return 0.0
    row_sums = ct.sum(axis=1).to_numpy()[:, None]
    col_sums = ct.sum(axis=0).to_numpy()[None, :]
    expected = (row_sums @ col_sums) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum(np.where(expected > 0, (ct.to_numpy() - expected) ** 2 / expected, 0.0))
    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    if min_dim <= 0:
        return 0.0
    return float(np.sqrt(chi2 / (total * min_dim)))


def _detect_multimodal(series: pd.Series) -> bool:
    vals = series.dropna().to_numpy(dtype=float)
    if len(vals) < 30 or np.std(vals) < 1e-9 or len(np.unique(vals)) < 12:
        return False
    try:
        kde = gaussian_kde(vals)
        grid = np.linspace(vals.min(), vals.max(), 120)
        density = kde(grid)
        peaks = 0
        thresh = density.max() * 0.15
        for i in range(1, len(density) - 1):
            if density[i] > density[i - 1] and density[i] > density[i + 1] and density[i] >= thresh:
                peaks += 1
        if peaks >= 2:
            return True
    except Exception:
        pass
    n = len(vals)
    s = pd.Series(vals)
    skew = float(s.skew())
    kurt = float(s.kurt())  # excess kurtosis
    denom = kurt + 3.0 * ((n - 1) ** 2) / max((n - 2) * (n - 3), 1)
    if denom > 0:
        bc = (skew ** 2 + 1.0) / denom
        return bc > 0.58
    return False


def run_data_audit(df: pd.DataFrame, profile: dict[str, Any]) -> dict[str, Any]:
    groups = get_columns_by_role_and_scale(profile)
    target_col = profile.get("target_col")
    n_rows, n_cols = df.shape
    findings: list[dict[str, Any]] = []

    # 1. Empty / Unnamed ghost columns & ID columns
    if groups["empty_cols"] or groups["id_cols"]:
        bad_cols = groups["empty_cols"] + groups["id_cols"]
        findings.append(
            {
                "id": "ghost_or_id_cols",
                "category": "structure",
                "severity": "high",
                "title": f"Phát hiện {len(bad_cols)} cột thừa (cột rỗng hoặc cột chỉ số ID)",
                "columns": bad_cols,
                "metric_summary": ", ".join(bad_cols),
                "lecture_ref": "Chương 1 (Phân loại dữ liệu) & Chương 4.1 (EDA - Tiền xử lý)",
                "theory_explanation": (
                    "Các cột trống hoàn toàn (thường dư khi xuất CSV từ Excel) hoặc cột chỉ số thứ tự (ID) "
                    "không mang thông tin phân tích, dễ gây nhiễu khi vẽ biểu đồ hay giảm chiều dữ liệu."
                ),
                "quick_actions": [
                    {
                        "label": "Tạo Widget Làm sạch (Xóa cột thừa)",
                        "widget_type": "clean_missing",
                        "preset_params": {
                            "drop_empty_unnamed": True,
                            "drop_id_cols": True,
                            "drop_cols": bad_cols,
                            "missing_strategy": "none",
                        },
                    }
                ],
            }
        )

    # 2. Duplicate rows
    n_dups = int(df.duplicated().sum()) if n_rows > 0 else 0
    if n_dups > 0:
        findings.append(
            {
                "id": "duplicate_rows",
                "category": "structure",
                "severity": "medium",
                "title": f"Có {n_dups} dòng dữ liệu bị trùng lặp hoàn toàn",
                "columns": [],
                "metric_summary": f"{n_dups}/{n_rows} dòng ({round(n_dups / max(n_rows, 1) * 100, 1)}%)",
                "lecture_ref": "Chương 3 (Data Richness) & Chương 4.1 (EDA - Đánh giá chất lượng)",
                "theory_explanation": "Các bản ghi trùng lặp làm sai lệch tần suất trên biểu đồ Histogram/Bar và trọng số khi tính PCA/tương quan.",
                "quick_actions": [
                    {
                        "label": "Tạo Widget Làm sạch (Xóa dòng trùng)",
                        "widget_type": "clean_missing",
                        "preset_params": {"drop_duplicates": True},
                    },
                    {
                        "label": "Kiểm tra Trùng lặp (Bảng & Biểu đồ)",
                        "widget_type": "error_viz",
                        "preset_params": {"error_type": "duplicates", "output_mode": "both"},
                    },
                ],
            }
        )

    # 3. Missing values (Ch4.1 Slide 6)
    missing_cols = [
        c for c in profile["columns"] if c["n_missing"] > 0 and c["scale"] != "empty"
    ]
    if missing_cols:
        high_miss = [c["name"] for c in missing_cols if c["missing_pct"] > 50.0]
        mod_miss = [c["name"] for c in missing_cols if c["missing_pct"] <= 50.0]
        desc_parts = [f"{c['name']} ({c['missing_pct']}%)" for c in missing_cols[:6]]
        findings.append(
            {
                "id": "missing_values",
                "category": "eda_quality",
                "severity": "high" if high_miss else "medium",
                "title": f"Có {len(missing_cols)} cột bị thiếu dữ liệu (Missing Values)",
                "columns": [c["name"] for c in missing_cols],
                "metric_summary": ", ".join(desc_parts) + ("..." if len(missing_cols) > 6 else ""),
                "lecture_ref": "Chương 4.1 (Slide 6: Thể hiện & xử lý Missing Value trong EDA)",
                "theory_explanation": (
                    "Cần đánh giá tỷ lệ và phân bố dữ liệu thiếu bằng biểu đồ tổng số/tỷ lệ: cột thiếu >50% nên cân nhắc loại bỏ, "
                    "cột thiếu ít hơn có thể điền bằng trung vị (median) hoặc giá trị phổ biến nhất (mode)."
                ),
                "quick_actions": [
                    {
                        "label": "Tạo Widget Làm sạch Missing",
                        "widget_type": "clean_missing",
                        "preset_params": {
                            "drop_empty_unnamed": True,
                            "drop_id_cols": True,
                            "missing_strategy": "impute_median_mode",
                            "high_missing_thresh": 50.0,
                        },
                    },
                    {
                        "label": "Kiểm tra Missing (Bảng & Biểu đồ)",
                        "widget_type": "error_viz",
                        "preset_params": {"error_type": "missing", "output_mode": "both"},
                    },
                ],
            }
        )

    # 4. Outliers via IQR (Ch2 Slide 72 & Ch4.1 Slide 10-11)
    outlier_summary = []
    outlier_cols = []
    for col in groups["numeric_all"]:
        s = df[col].dropna()
        if len(s) < 8:
            continue
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        cnt = int(((s < low) | (s > high)).sum())
        if cnt > 0:
            outlier_cols.append(col)
            outlier_summary.append(f"{col}: {cnt} điểm ({round(cnt / len(s) * 100, 1)}%)")

    if outlier_cols:
        findings.append(
            {
                "id": "iqr_outliers",
                "category": "eda_quality",
                "severity": "medium",
                "title": f"Phát hiện giá trị ngoại lai (Outliers IQR) ở {len(outlier_cols)} cột",
                "columns": outlier_cols,
                "metric_summary": "; ".join(outlier_summary[:4]),
                "lecture_ref": "Chương 2 (Slide 72: Boxplot) & Chương 4.1 (Slide 10–11: Nhận diện Outlier)",
                "theory_explanation": (
                    "Các điểm nằm ngoài rào Tukey [Q1 - 1.5×IQR, Q3 + 1.5×IQR] kéo lệch giá trị trung bình, "
                    "gây méo thang trục tuyến tính và làm sai hướng thành phần chính PCA."
                ),
                "quick_actions": [
                    {
                        "label": "Kiểm tra Ngoại lai (Bảng & Biểu đồ)",
                        "widget_type": "error_viz",
                        "preset_params": {
                            "error_type": "outliers",
                            "output_mode": "both",
                            "outlier_rule": "iqr",
                            "columns": outlier_cols[:4],
                        },
                    },
                    {
                        "label": f"Vẽ Boxplot ({outlier_cols[0]})",
                        "widget_type": "dist_chart",
                        "preset_params": {
                            "chart_type": "boxplot",
                            "x_col": outlier_cols[0],
                            "group_col": target_col if target_col in groups["categorical_all"] else "",
                            "title": f"Kiểm tra ngoại lai của {outlier_cols[0]}",
                        },
                    },
                    {
                        "label": "Tạo Widget Xử lý Ngoại lai (Clip IQR)",
                        "widget_type": "outlier_handler",
                        "preset_params": {
                            "columns": outlier_cols,
                            "method": "clip_iqr",
                            "iqr_factor": 1.5,
                        },
                    },
                ],
            }
        )

    # 5. Skewness & Multimodality (Ch4.2 Slide 29-32 & Ch2 Slide 61)
    skewed_cols = []
    skew_notes = []
    multimodal_cols = []
    for col in groups["numeric_all"]:
        s = df[col].dropna()
        if len(s) < 12 or s.std() == 0:
            continue
        sk = float(s.skew())
        if abs(sk) >= 1.0:
            skewed_cols.append(col)
            direction = "lệch phải" if sk > 0 else "lệch trái"
            skew_notes.append(f"{col} ({direction}, skew={sk:.2f})")
        if _detect_multimodal(s):
            multimodal_cols.append(col)

    if skewed_cols:
        col0 = skewed_cols[0]
        can_log = bool(df[col0].dropna().min() >= 0)
        actions = [
            {
                "label": "Kiểm tra Độ lệch (Bảng & Biểu đồ)",
                "widget_type": "error_viz",
                "preset_params": {
                    "error_type": "skewness",
                    "output_mode": "both",
                    "columns": skewed_cols[:6],
                },
            },
            {
                "label": f"Vẽ Density/Histogram ({col0})",
                "widget_type": "dist_chart",
                "preset_params": {
                    "chart_type": "kde",
                    "x_col": col0,
                    "title": f"Phân phối lệch của {col0}",
                },
            },
        ]
        if can_log:
            actions.append(
                {
                    "label": f"Tạo Widget Biến đổi Log1p ({col0})",
                    "widget_type": "transform_scale",
                    "preset_params": {
                        "log_cols": [c for c in skewed_cols if df[c].dropna().min() >= 0],
                        "scale_method": "none",
                    },
                }
            )
        findings.append(
            {
                "id": "skewed_distribution",
                "category": "eda_quality",
                "severity": "medium",
                "title": f"Phân phối bị lệch mạnh (Skewness) ở {len(skewed_cols)} cột",
                "columns": skewed_cols,
                "metric_summary": "; ".join(skew_notes[:4]),
                "lecture_ref": "Chương 4.2 (Slide 29–31: Độ lệch phân phối) & Chương 2 (Slide 15–16)",
                "theory_explanation": (
                    "Khi dữ liệu lệch dương mạnh (mean > median), phần lớn điểm dồn về một phía khiến biểu đồ khó quan sát. "
                    "Có thể dùng thang đo Log hoặc biến đổi Log1p để đưa phân phối về cân đối hơn."
                ),
                "quick_actions": actions,
            }
        )

    if multimodal_cols:
        mc0 = multimodal_cols[0]
        findings.append(
            {
                "id": "multimodal_distribution",
                "category": "visual_design",
                "severity": "info",
                "title": f"Dữ liệu có dấu hiệu đa đỉnh (Multimodal) ở {len(multimodal_cols)} cột",
                "columns": multimodal_cols,
                "metric_summary": ", ".join(multimodal_cols[:5]),
                "lecture_ref": "Chương 2 (Slide 60–61: Violin plot cho Multi-modal data)",
                "theory_explanation": (
                    "Bài giảng lưu ý Boxplot che mất cấu trúc nhiều đỉnh (bimodal/multimodal). "
                    "Nên dùng Violin plot hoặc Density plot để thấy rõ các đỉnh mật độ."
                ),
                "quick_actions": [
                    {
                        "label": f"Vẽ Violin plot ({mc0})",
                        "widget_type": "dist_chart",
                        "preset_params": {
                            "chart_type": "violin",
                            "x_col": mc0,
                            "group_col": target_col if target_col in groups["categorical_all"] else "",
                            "title": f"Violin plot phát hiện đa đỉnh ({mc0})",
                        },
                    }
                ],
            }
        )

    # 6. Binning opportunity for high-cardinality numeric/discrete (Ch4.1 Slide 9, 13)
    high_card_num = [
        c["name"]
        for c in profile["columns"]
        if c["scale"] in ("numerical_discrete", "numerical_continuous") and c["n_unique"] > 20
    ]
    if high_card_num:
        hc0 = high_card_num[0]
        findings.append(
            {
                "id": "binning_opportunity",
                "category": "eda_quality",
                "severity": "info",
                "title": f"{len(high_card_num)} biến số có nhiều giá trị phân biệt (>20) — Phù hợp Binning / Histogram",
                "columns": high_card_num,
                "metric_summary": ", ".join(high_card_num[:5]),
                "lecture_ref": "Chương 4.1 (Slide 9 & 13: Sử dụng Binning khi feature chứa quá nhiều giá trị)",
                "theory_explanation": (
                    "Khi biến rời rạc hoặc liên tục có quá nhiều giá trị khác nhau, vẽ từng điểm riêng lẻ sẽ rối; "
                    "nên gom khoảng (Binning) hoặc dùng Histogram để nhìn rõ phân bố tần số."
                ),
                "quick_actions": [
                    {
                        "label": f"Vẽ Histogram ({hc0})",
                        "widget_type": "dist_chart",
                        "preset_params": {
                            "chart_type": "histogram",
                            "x_col": hc0,
                            "bins": 15,
                            "title": f"Phân bố Histogram của {hc0}",
                        },
                    }
                ],
            }
        )

    # 7. Target Class Imbalance (Ch4.1 Slide 14 & Ch5 Slide 72)
    if target_col and target_col in groups["categorical_all"]:
        vc = df[target_col].dropna().value_counts()
        if len(vc) >= 2:
            ratio = float(vc.iloc[0] / max(vc.iloc[-1], 1))
            min_pct = round(float(vc.iloc[-1] / vc.sum() * 100.0), 1)
            if ratio >= 1.5 or min_pct < 25.0:
                findings.append(
                    {
                        "id": "class_imbalance",
                        "category": "eda_quality",
                        "severity": "medium",
                        "title": f"Biến mục tiêu '{target_col}' bị mất cân bằng lớp (tỷ lệ {ratio:.2f}:1)",
                        "columns": [target_col],
                        "metric_summary": ", ".join([f"{k}: {v}" for k, v in vc.items()]),
                        "lecture_ref": "Chương 4.1 (Slide 14: Trạng thái mất cân bằng Target) & Chương 5 (Slide 72: Hạn chế LDA)",
                        "theory_explanation": (
                            "Lớp thiểu số chiếm ít hơn đáng kể sẽ ảnh hưởng đến việc đánh giá mô hình phân lớp và làm giảm hiệu quả thuật toán LDA."
                        ),
                        "quick_actions": [
                            {
                                "label": "Kiểm tra Mất cân bằng (Bảng & Biểu đồ)",
                                "widget_type": "error_viz",
                                "preset_params": {
                                    "error_type": "imbalance",
                                    "output_mode": "both",
                                    "target_col": target_col,
                                },
                            },
                            {
                                "label": f"Vẽ Bar phân bố Target ({target_col})",
                                "widget_type": "amount_chart",
                                "preset_params": {
                                    "chart_type": "bar_v",
                                    "cat_col": target_col,
                                    "title": f"Phân bố các lớp của biến mục tiêu {target_col}",
                                },
                            },
                        ],
                    }
                )

    # 8. Multicollinearity & Redundant columns (Ch4.1 Slide 15 & Ch5 Slide 20)
    num_feats = groups["numeric_all"]
    corr_pairs = []
    if len(num_feats) >= 2:
        cmat = df[num_feats].corr(numeric_only=True).abs()
        for i in range(len(num_feats)):
            for j in range(i + 1, len(num_feats)):
                r = float(cmat.iloc[i, j])
                if not np.isnan(r) and r >= 0.85:
                    corr_pairs.append((num_feats[i], num_feats[j], r))

    cat_feats = groups["categorical_all"]
    redundant_cat_pairs = []
    if 2 <= len(cat_feats) <= 15:
        for i in range(len(cat_feats)):
            for j in range(i + 1, len(cat_feats)):
                v = _cramers_v_or_1to1(df[cat_feats[i]], df[cat_feats[j]])
                if v >= 0.92:
                    redundant_cat_pairs.append((cat_feats[i], cat_feats[j], v))

    if corr_pairs or redundant_cat_pairs:
        pair_txt = [f"{a} ↔ {b} (r={r:.2f})" for a, b, r in corr_pairs[:3]] + [
            f"{a} ↔ {b} (trùng thông tin V={v:.2f})" for a, b, v in redundant_cat_pairs[:3]
        ]
        involved = sorted({col for pair in (corr_pairs + redundant_cat_pairs) for col in pair[:2]})
        actions = []
        if len(num_feats) >= 2:
            actions.append(
                {
                    "label": "Vẽ Heatmap Tương quan",
                    "widget_type": "corr_chart",
                    "preset_params": {
                        "chart_type": "heatmap",
                        "corr_cols": num_feats[:12],
                        "corr_method": "pearson",
                        "title": "Ma trận tương quan (Correlogram)",
                    },
                }
            )
        if corr_pairs:
            actions.append(
                {
                    "label": "Tạo Widget Chọn lọc (Khử đa cộng tuyến)",
                    "widget_type": "feature_selection",
                    "preset_params": {
                        "method": "correlation",
                        "threshold": 0.85,
                    },
                }
            )
        findings.append(
            {
                "id": "multicollinearity_redundant",
                "category": "eda_quality",
                "severity": "medium",
                "title": f"Có {len(corr_pairs) + len(redundant_cat_pairs)} cặp biến tương quan rất cao / trùng thông tin",
                "columns": involved,
                "metric_summary": "; ".join(pair_txt),
                "lecture_ref": "Chương 4.1 (Slide 15) & Chương 5 (Slide 20: Đa cộng tuyến Multicollinearity)",
                "theory_explanation": (
                    "Các cặp cột trùng thông tin (như survived–alive, pclass–class) hoặc tương quan tuyến tính >0.85 gây dư thừa dữ liệu "
                    "(redundant data-ink) và làm bất ổn định các mô hình thống kê."
                ),
                "quick_actions": actions,
            }
        )

    # 9. Large value span / Log scale & Dot plot (Ch2 Slide 15-16 & Ch3 Slide 71)
    log_candidates = []
    for col in num_feats:
        s = df[col].dropna()
        pos = s[s > 0]
        if len(pos) >= 10:
            span = float(pos.max() / max(pos.min(), 1e-6))
            if span >= 50.0:
                log_candidates.append((col, span))
    if log_candidates:
        lc0, span0 = log_candidates[0]
        findings.append(
            {
                "id": "large_scale_span",
                "category": "visual_design",
                "severity": "info",
                "title": f"Chênh lệch giá trị rất lớn ở {len(log_candidates)} cột — Nên dùng Log scale / Dot plot",
                "columns": [c for c, _ in log_candidates],
                "metric_summary": ", ".join([f"{c} (max/min+ ≈ {sp:.0f}×)" for c, sp in log_candidates[:3]]),
                "lecture_ref": "Chương 2 (Slide 15–16: Nonlinear Log Scale) & Chương 3 (Slide 71: Proportional Ink)",
                "theory_explanation": (
                    "Khi các giá trị chênh lệch hàng chục đến hàng trăm lần, trục tuyến tính làm các giá trị nhỏ bị bẹp sát gốc 0. "
                    "Hãy chuyển sang Log scale kết hợp Dot plot (không dùng Bar chart trên trục Log vì vi phạm tỷ lệ diện tích)."
                ),
                "quick_actions": [
                    {
                        "label": f"Vẽ Histogram Log-scale ({lc0})",
                        "widget_type": "dist_chart",
                        "preset_params": {
                            "chart_type": "histogram",
                            "x_col": lc0,
                            "log_scale": True,
                            "title": f"Phân phối {lc0} theo thang Log",
                        },
                    }
                ],
            }
        )

    # 10. Too many categories (>5 colors rule in Ch3 Slide 79-80)
    many_cat_cols = [
        c["name"]
        for c in profile["columns"]
        if c["scale"] in ("nominal", "ordinal") and c["n_unique"] > 5
    ]
    if many_cat_cols:
        mc = many_cat_cols[0]
        findings.append(
            {
                "id": "too_many_colors",
                "category": "visual_design",
                "severity": "medium",
                "title": f"{len(many_cat_cols)} cột phân loại có > 5 nhóm — Vi phạm giới hạn ≤ 5 màu",
                "columns": many_cat_cols,
                "metric_summary": ", ".join([f"{c} ({df[c].nunique(dropna=True)} nhóm)" for c in many_cat_cols[:4]]),
                "lecture_ref": "Chương 3 (Slide 79–80: Giới hạn số lượng màu sắc ≤ 5 & tránh Pie chart rối)",
                "theory_explanation": (
                    "Mắt người khó phân biệt nhanh quá 5 màu sắc khác nhau (preattentive processing). "
                    "Khi biểu diễn các cột này, nên gộp nhóm nhỏ thành 'Khác', dùng thanh ngang (Horizontal Bar) hoặc nhãn trực tiếp."
                ),
                "quick_actions": [
                    {
                        "label": f"Vẽ Horizontal Bar top-5 ({mc})",
                        "widget_type": "amount_chart",
                        "preset_params": {
                            "chart_type": "bar_h",
                            "cat_col": mc,
                            "limit_colors": True,
                            "title": f"Top nhóm của {mc} (gộp >5 thành Khác)",
                        },
                    }
                ],
            }
        )

    # 11. Overplotting risk (Ch3 Slide 86-92)
    if n_rows > 500 and len(num_feats) >= 2:
        x0, y0 = num_feats[0], num_feats[1]
        findings.append(
            {
                "id": "overplotting_risk",
                "category": "visual_design",
                "severity": "info",
                "title": f"Tập dữ liệu lớn ({n_rows} dòng) — Nguy cơ chồng lắp điểm (Overplotting)",
                "columns": [x0, y0],
                "metric_summary": f"{n_rows} quan sát — nên giảm alpha, thêm jitter hoặc dùng 2D Hexbin",
                "lecture_ref": "Chương 3 (Slide 86–92: Xử lý sự chồng lắp Overplotting)",
                "theory_explanation": (
                    "Với >500 điểm hoặc giá trị làm tròn, Scatter plot mặc định bị đè khít che mất mật độ thật. "
                    "Bài giảng khuyên dùng độ trong suốt (partial transparency alpha), jittering, hoặc biểu đồ 2D Hexbin."
                ),
                "quick_actions": [
                    {
                        "label": f"Vẽ Hexbin chống chồng lắp ({x0} vs {y0})",
                        "widget_type": "corr_chart",
                        "preset_params": {
                            "chart_type": "hexbin",
                            "x_col": x0,
                            "y_col": y0,
                            "title": f"Mật độ 2D Hexbin: {x0} vs {y0}",
                        },
                    },
                    {
                        "label": f"Vẽ Scatter alpha=0.45 ({x0} vs {y0})",
                        "widget_type": "corr_chart",
                        "preset_params": {
                            "chart_type": "scatter",
                            "x_col": x0,
                            "y_col": y0,
                            "hue_col": target_col if target_col in groups["categorical_all"] else "",
                            "alpha": 0.45,
                            "title": f"Scatter bán trong suốt: {x0} vs {y0}",
                        },
                    },
                ],
            }
        )

    # 12. High Dimensionality & Scale Mismatch (Ch5 Slide 4-12, 32-72)
    num_only_feats = groups["numeric_features"] if len(groups["numeric_features"]) >= 6 else groups["numeric_all"]
    if len(num_only_feats) >= 6:
        stds = df[num_only_feats].std(numeric_only=True).dropna()
        scale_mismatch = float(stds.max() / max(stds.min(), 1e-6)) if len(stds) >= 2 else 1.0
        has_cat_target = bool(target_col and target_col in groups["categorical_all"])
        actions = []
        if scale_mismatch > 3.0:
            actions.append(
                {
                    "label": "Tạo Widget Chuẩn hóa StandardScaler",
                    "widget_type": "transform_scale",
                    "preset_params": {"scale_method": "standard", "scale_cols": num_only_feats},
                }
            )
        actions.append(
            {
                "label": "Tạo Widget Giảm chiều PCA (2D)",
                "widget_type": "dim_reduction",
                "preset_params": {
                    "algorithm": "pca",
                    "n_components": 2,
                    "auto_standardize": True,
                    "color_col": target_col or "",
                },
            }
        )
        actions.append(
            {
                "label": "Tạo Widget Giảm chiều UMAP (Manhattan)",
                "widget_type": "dim_reduction",
                "preset_params": {
                    "algorithm": "umap",
                    "n_components": 2,
                    "metric": "manhattan",
                    "n_neighbors": 15,
                    "min_dist": 0.5,
                    "auto_standardize": True,
                    "color_col": target_col or "",
                },
            }
        )
        if has_cat_target and df[target_col].nunique(dropna=True) >= 3:
            actions.append(
                {
                    "label": "Tạo Widget Giảm chiều LDA (Giám sát)",
                    "widget_type": "dim_reduction",
                    "preset_params": {
                        "algorithm": "lda",
                        "n_components": 2,
                        "auto_standardize": True,
                        "color_col": target_col or "",
                    },
                }
            )
        findings.append(
            {
                "id": "high_dimensionality",
                "category": "high_dim",
                "severity": "high",
                "title": f"Không gian cao chiều ({len(num_only_feats)} biến định lượng) — Cần Giảm chiều dữ liệu",
                "columns": num_only_feats,
                "metric_summary": f"d = {len(num_only_feats)} chiều; chênh lệch độ lệch chuẩn = {scale_mismatch:.1f}×",
                "lecture_ref": "Chương 5 (Slide 4–12: Lời nguyền số chiều; Slide 31–72: PCA, UMAP, LDA)",
                "theory_explanation": (
                    "Khi số chiều cao, khoảng cách Euclidean mất dần độ tương phản (nên ưu tiên khoảng cách Manhattan hoặc Cosine trong UMAP) "
                    "và không thể vẽ trực tiếp. Cần chuẩn hóa dữ liệu rồi chọn lọc thuộc tính hoặc rút trích xuống 2D bằng PCA / SVD / UMAP / LDA."
                ),
                "quick_actions": actions,
            }
        )

    high_cnt = sum(1 for f in findings if f["severity"] == "high")
    med_cnt = sum(1 for f in findings if f["severity"] == "medium")
    info_cnt = sum(1 for f in findings if f["severity"] == "info")

    return {
        "stats": {
            "n_rows": int(n_rows),
            "n_cols": int(n_cols),
            "n_numeric": len(groups["numeric_all"]),
            "n_categorical": len(groups["categorical_all"]),
            "missing_cells": int(df.isna().sum().sum()),
            "duplicate_rows": n_dups,
            "high_issues": high_cnt,
            "medium_issues": med_cnt,
            "info_issues": info_cnt,
            "total_issues": len(findings),
        },
        "findings": findings,
    }
