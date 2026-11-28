from __future__ import annotations

from typing import Any
import pandas as pd


def recommend_charts(
    df: pd.DataFrame,
    profile: dict[str, Any],
    selected_cols: list[str],
) -> dict[str, Any]:
    col_map = {c["name"]: c for c in profile.get("columns", [])}
    valid_cols = [c for c in selected_cols if c in col_map and col_map[c]["scale"] != "empty"]

    if not valid_cols:
        return {
            "selected_cols": [],
            "summary": "Chọn 1 hoặc nhiều cột để hệ thống gợi ý biểu đồ phù hợp theo Chương 2, 3 và 4.",
            "recommendations": [],
        }

    num_cols = [c for c in valid_cols if col_map[c]["scale"] in ("numerical_continuous", "numerical_discrete")]
    cat_cols = [c for c in valid_cols if col_map[c]["scale"] in ("nominal", "ordinal")]
    dt_cols = [c for c in valid_cols if col_map[c]["scale"] == "datetime"]
    recs: list[dict[str, Any]] = []

    # Case 1: 1 Numeric
    if len(num_cols) == 1 and not cat_cols and not dt_cols:
        c0 = num_cols[0]
        s = df[c0].dropna()
        skew = float(s.skew()) if len(s) > 3 else 0.0
        recs.extend(
            [
                {
                    "title": "Histogram (Biểu đồ tần số)",
                    "mackinlay_rank": "Rất cao (Position & Length)",
                    "lecture_ref": "Chương 2 (Slide 44) & Chương 4.1 (Slide 8–9)",
                    "reason": f"Khám phá hình dáng phân phối, khoảng giá trị và độ lệch (skew={skew:.2f}) của '{c0}'.",
                    "widget_type": "dist_chart",
                    "preset_params": {"chart_type": "histogram", "x_col": c0, "bins": 15, "log_scale": bool(skew > 1.5 and s.min() > 0)},
                },
                {
                    "title": "Density plot (KDE)",
                    "mackinlay_rank": "Cao (Position)",
                    "lecture_ref": "Chương 2 (Slide 56) & Chương 4.1 (Slide 12)",
                    "reason": "Ước lượng mật độ xác suất liên tục mượt mà cho biến định lượng.",
                    "widget_type": "dist_chart",
                    "preset_params": {"chart_type": "kde", "x_col": c0},
                },
                {
                    "title": "Boxplot",
                    "mackinlay_rank": "Cao (Position)",
                    "lecture_ref": "Chương 2 (Slide 72) & Chương 4.1 (Slide 10)",
                    "reason": "Nhận diện ngay trung vị (median), IQR và các điểm ngoại lai (outliers).",
                    "widget_type": "dist_chart",
                    "preset_params": {"chart_type": "boxplot", "x_col": c0},
                },
                {
                    "title": "Violin plot (Đa đỉnh / Mật độ)",
                    "mackinlay_rank": "Cao (Position + Area)",
                    "lecture_ref": "Chương 2 (Slide 60–61)",
                    "reason": "Thể hiện rõ cấu trúc nhiều đỉnh (multimodal) mà Boxplot không thấy được.",
                    "widget_type": "dist_chart",
                    "preset_params": {"chart_type": "violin", "x_col": c0},
                },
                {
                    "title": "Q-Q Plot (Kiểm định phân phối chuẩn)",
                    "mackinlay_rank": "Cao (Position)",
                    "lecture_ref": "Chương 2 (Slide 78) & Chương 4.3 (Slide 67)",
                    "reason": "Đối chiếu phân phối thực tế với đường tham chiếu lý thuyết (Normal).",
                    "widget_type": "dist_chart",
                    "preset_params": {"chart_type": "qq", "x_col": c0},
                },
            ]
        )

    # Case 2: 1 Categorical
    elif len(cat_cols) == 1 and not num_cols and not dt_cols:
        c0 = cat_cols[0]
        nunique = int(df[c0].nunique(dropna=True))
        recs.append(
            {
                "title": "Horizontal bar chart" if nunique > 5 else "Bar chart",
                "mackinlay_rank": "Tối ưu #1 (Position & Length)",
                "lecture_ref": "Chương 2 (Slide 36–37) & Chương 3 (Slide 63, 79)",
                "reason": "So sánh chính xác tổng số/tần suất giữa các nhóm phân loại theo chiều dài thanh.",
                "widget_type": "amount_chart",
                "preset_params": {"chart_type": "bar_h" if nunique > 5 else "bar_v", "cat_col": c0, "limit_colors": True},
            }
        )
        recs.append(
            {
                "title": "Dot plot",
                "mackinlay_rank": "Tối ưu #1 (Position)",
                "lecture_ref": "Chương 2 (Slide 29–30)",
                "reason": "Gọn mực (data-ink ratio cao), không ép trục phụ thuộc phải bắt đầu từ 0.",
                "widget_type": "amount_chart",
                "preset_params": {"chart_type": "dot", "cat_col": c0, "limit_colors": True},
            }
        )
        if nunique <= 5:
            recs.append(
                {
                    "title": "Donut chart / Pie chart",
                    "mackinlay_rank": "Trung bình (Angle/Area — chỉ dùng ≤ 5 nhóm)",
                    "lecture_ref": "Chương 2 (Slide 64–65)",
                    "reason": f"Biến '{c0}' chỉ có {nunique} nhóm (≤5), phù hợp thể hiện cơ cấu tỷ lệ phần trăm.",
                    "widget_type": "composition_chart",
                    "preset_params": {"chart_type": "donut", "cat_col": c0, "limit_colors": True},
                }
            )

    # Case 3: 1 Categorical + 1 Numeric
    elif len(cat_cols) == 1 and len(num_cols) == 1:
        c0, n0 = cat_cols[0], num_cols[0]
        recs.extend(
            [
                {
                    "title": "Boxplot theo nhóm",
                    "mackinlay_rank": "Rất cao (Position)",
                    "lecture_ref": "Chương 2 (Slide 73) & Chương 4.1 (Slide 10)",
                    "reason": f"So sánh phân bố & ngoại lai của '{n0}' giữa các nhóm '{c0}'.",
                    "widget_type": "dist_chart",
                    "preset_params": {"chart_type": "boxplot", "x_col": n0, "group_col": c0},
                },
                {
                    "title": "Sina plot / Violin plot theo nhóm",
                    "mackinlay_rank": "Rất cao (Position)",
                    "lecture_ref": "Chương 2 (Slide 57, 60–63)",
                    "reason": f"So sánh mật độ phân phối chi tiết của '{n0}' theo '{c0}'.",
                    "widget_type": "dist_chart",
                    "preset_params": {"chart_type": "violin_strip", "x_col": n0, "group_col": c0},
                },
                {
                    "title": "Bar chart / Dot plot giá trị trung bình",
                    "mackinlay_rank": "Tối ưu #1 (Position/Length)",
                    "lecture_ref": "Chương 2 (Slide 36) & Chương 4.2 (Slide 20)",
                    "reason": f"So sánh trung bình (mean) của '{n0}' theo từng nhóm '{c0}'.",
                    "widget_type": "amount_chart",
                    "preset_params": {"chart_type": "bar_v", "cat_col": c0, "val_col": n0, "agg_func": "mean"},
                },
            ]
        )

    # Case 4: 2 Numeric (+ optional 1 Cat or 1 extra Numeric)
    elif len(num_cols) >= 2 and len(num_cols) <= 3 and len(cat_cols) <= 1 and not dt_cols:
        x0, y0 = num_cols[0], num_cols[1]
        hue = cat_cols[0] if cat_cols else ""
        n_rows = len(df)
        if len(num_cols) == 3:
            recs.append(
                {
                    "title": "Bubble chart (3 biến định lượng)",
                    "mackinlay_rank": "Cao (Position + Size)",
                    "lecture_ref": "Chương 2 (Slide 77: Bubble chart k > 2 biến)",
                    "reason": f"Biểu diễn tương quan '{x0}' – '{y0}' kết hợp kích thước bóng theo '{num_cols[2]}'.",
                    "widget_type": "corr_chart",
                    "preset_params": {"chart_type": "bubble", "x_col": x0, "y_col": y0, "size_col": num_cols[2], "hue_col": hue},
                }
            )
        recs.append(
            {
                "title": "Scatterplot" + (f" phân nhóm '{hue}'" if hue else ""),
                "mackinlay_rank": "Tối ưu #1 cho tương quan (Position)",
                "lecture_ref": "Chương 2 (Slide 75–76) & Chương 3 (Slide 85: Màu + Hình dạng)",
                "reason": "Khám phá mối tương quan tuyến tính/phi tuyến và cụm điểm giữa 2 biến số.",
                "widget_type": "corr_chart",
                "preset_params": {
                    "chart_type": "scatter",
                    "x_col": x0,
                    "y_col": y0,
                    "hue_col": hue,
                    "alpha": 0.45 if n_rows > 500 else 0.8,
                },
            }
        )
        if n_rows > 300:
            recs.append(
                {
                    "title": "2D Hexbin Plot (Chống Overplotting)",
                    "mackinlay_rank": "Cao (Density binning)",
                    "lecture_ref": "Chương 3 (Slide 90–92: 2D Histogram hình lục giác)",
                    "reason": "Tránh chồng lắp điểm trên tập dữ liệu lớn bằng mật độ ô lục giác.",
                    "widget_type": "corr_chart",
                    "preset_params": {"chart_type": "hexbin", "x_col": x0, "y_col": y0},
                }
            )
        if hue:
            recs.append(
                {
                    "title": f"Small Multiples (Trellis theo '{hue}')",
                    "mackinlay_rank": "Rất cao (Tránh Spaghetti/Chồng lắp)",
                    "lecture_ref": "Chương 3 (Slide 51, 93: Biểu đồ ghép Trellis)",
                    "reason": "Tách mỗi nhóm thành 1 panel riêng cùng thang trục để so sánh trực quan.",
                    "widget_type": "corr_chart",
                    "preset_params": {"chart_type": "small_multiples", "x_col": x0, "y_col": y0, "facet_col": hue},
                }
            )
        if not cat_cols:
            recs.append(
                {
                    "title": "Gom cụm k-Means & Biểu đồ Silhouette",
                    "mackinlay_rank": "Phân tích Mô tả (Ch4.2)",
                    "lecture_ref": "Chương 4.2 (Slide 54–56: k-Means Scatter & Silhouette)",
                    "reason": "Tự động phân nhóm các điểm trên biến định lượng và đánh giá chất lượng tách cụm.",
                    "widget_type": "clustering_viz",
                    "preset_params": {"viz_mode": "kmeans_silhouette", "n_clusters": 3, "feature_cols": num_cols},
                }
            )

    # Case 5: Multiple Categorical (>= 2)
    elif len(cat_cols) >= 2 and not num_cols:
        if len(cat_cols) == 2:
            recs.extend(
                [
                    {
                        "title": "Grouped bar plot (2 biến phân loại)",
                        "mackinlay_rank": "Tối ưu #1 (Position & Length)",
                        "lecture_ref": "Chương 2 (Slide 41) & Chương 4.2 (Slide 23)",
                        "reason": f"Đối sánh số lượng giữa '{cat_cols[0]}' và '{cat_cols[1]}' cạnh nhau.",
                        "widget_type": "amount_chart",
                        "preset_params": {"chart_type": "grouped_bar", "cat_col": cat_cols[0], "subcat_col": cat_cols[1]},
                    },
                    {
                        "title": "Stacked bar plot",
                        "mackinlay_rank": "Cao (Length)",
                        "lecture_ref": "Chương 2 (Slide 42) & Chương 4.2 (Slide 23)",
                        "reason": "Thể hiện tổng cộng dồn và cơ cấu thành phần trong từng nhóm.",
                        "widget_type": "amount_chart",
                        "preset_params": {"chart_type": "stacked_bar", "cat_col": cat_cols[0], "subcat_col": cat_cols[1]},
                    },
                    {
                        "title": "Treemap (Phân cấp diện tích)",
                        "mackinlay_rank": "Trung bình (Area)",
                        "lecture_ref": "Chương 2 (Slide 68: Nested Proportions ≤ 2 biến)",
                        "reason": "Chia diện tích hình chữ nhật theo tỷ lệ lồng nhau của 2 biến phân loại.",
                        "widget_type": "composition_chart",
                        "preset_params": {"chart_type": "treemap", "cat_col": cat_cols[0], "subcat_col": cat_cols[1]},
                    },
                ]
            )
        recs.append(
            {
                "title": f"Parallel sets ({len(cat_cols)} biến phân loại)",
                "mackinlay_rank": "Chuyên dụng cho >2 biến phân loại",
                "lecture_ref": "Chương 2 (Slide 69–71) & Chương 4.2 (Slide 24)",
                "reason": "Liên kết luồng tỷ lệ đồng thời qua nhiều biến định danh/thứ hạng bằng dải màu.",
                "widget_type": "composition_chart",
                "preset_params": {
                    "chart_type": "parallel_sets",
                    "cat_col": cat_cols[0],
                    "subcat_col": cat_cols[1],
                    "extra_cat_cols": cat_cols[2:],
                },
            }
        )

    # Case 6: Datetime / Ordered trend
    elif dt_cols and num_cols:
        recs.extend(
            [
                {
                    "title": "Line graph (Xu thế theo thời gian)",
                    "mackinlay_rank": "Tối ưu #1 cho Time Series",
                    "lecture_ref": "Chương 2 (Slide 31) & Chương 4.2 (Slide 43–44)",
                    "reason": "Quan sát xu hướng biến thiên liên tục và đường trung bình động SMA.",
                    "widget_type": "trend_chart",
                    "preset_params": {"chart_type": "line", "x_col": dt_cols[0], "y_cols": num_cols[:3], "smooth_window": 0},
                },
                {
                    "title": "Stacked area / Stream graph",
                    "mackinlay_rank": "Cao (Area)",
                    "lecture_ref": "Chương 2 (Slide 33–35)",
                    "reason": "Thể hiện quy mô tích lũy hoặc dòng chảy của nhiều chuỗi theo thời gian.",
                    "widget_type": "trend_chart",
                    "preset_params": {"chart_type": "area_stacked", "x_col": dt_cols[0], "y_cols": num_cols[:3]},
                },
            ]
        )

    # Case 7: Many variables (>= 3 numeric)
    if len(num_cols) >= 3:
        recs.append(
            {
                "title": "Correlogram (Ma trận tương quan)",
                "mackinlay_rank": "Tối ưu cho k biến định lượng",
                "lecture_ref": "Chương 2 (Slide 45 & 86)",
                "reason": f"Tổng hợp hệ số tương quan Pearson/Spearman giữa {len(num_cols)} biến số.",
                "widget_type": "corr_chart",
                "preset_params": {"chart_type": "heatmap", "corr_cols": num_cols},
            }
        )
        recs.append(
            {
                "title": "Scatterplot matrix",
                "mackinlay_rank": "Cao (Đa biến)",
                "lecture_ref": "Chương 2",
                "reason": "Xem toàn bộ cặp tương quan phân tán và phân phối từng biến trên đường chéo.",
                "widget_type": "corr_chart",
                "preset_params": {"chart_type": "scatter_matrix", "corr_cols": num_cols[:4], "hue_col": cat_cols[0] if cat_cols else ""},
            }
        )
        recs.append(
            {
                "title": "Parallel coordinates",
                "mackinlay_rank": "Cao (Đa chiều)",
                "lecture_ref": "Chương 2 (Slide 81) & Chương 4.2 (Slide 38, 40)",
                "reason": "Quan sát đồng thời hồ sơ dữ liệu qua nhiều trục song song.",
                "widget_type": "corr_chart",
                "preset_params": {"chart_type": "parallel_coords", "corr_cols": num_cols[:6], "hue_col": cat_cols[0] if cat_cols else ""},
            }
        )
        if len(num_cols) >= 4:
            recs.append(
                {
                    "title": "Giảm chiều PCA / UMAP xuống 2D",
                    "mackinlay_rank": "Chuyên dụng không gian cao chiều",
                    "lecture_ref": "Chương 5 (Slide 31–63)",
                    "reason": "Chiếu không gian nhiều chiều xuống mặt phẳng 2D để phân biệt cụm/lớp.",
                    "widget_type": "dim_reduction",
                    "preset_params": {"algorithm": "pca", "n_components": 2, "feature_cols": num_cols, "auto_standardize": True},
                }
            )

    geo_cols = [c for c in valid_cols if c.lower() in ("country", "iso_alpha", "iso", "iso3", "lat", "lon", "latitude", "longitude")]
    if geo_cols:
        recs.append(
            {
                "title": "Choropleth / Bubble map (Không gian địa lý)",
                "mackinlay_rank": "Nhóm 6 (Geospatial)",
                "lecture_ref": "Chương 2 (Nhóm 6: Bản đồ địa lý)",
                "reason": f"Dữ liệu có cột vị trí địa lý ({', '.join(geo_cols[:2])}), phù hợp trực quan hóa trên bản đồ thế giới.",
                "widget_type": "geo_chart",
                "preset_params": {"chart_type": "choropleth", "location_col": geo_cols[0], "val_col": num_cols[0] if num_cols else ""},
            }
        )

    if not recs and valid_cols:
        # Mixed fallback
        if num_cols and cat_cols:
            recs.append(
                {
                    "title": f"Small Multiples / Scatter theo nhóm",
                    "mackinlay_rank": "Cao",
                    "lecture_ref": "Chương 3 (Slide 93)",
                    "reason": "Kết hợp biến định lượng và phân loại thành lưới biểu đồ rõ ràng.",
                    "widget_type": "corr_chart",
                    "preset_params": {
                        "chart_type": "scatter",
                        "x_col": num_cols[0],
                        "y_col": num_cols[1] if len(num_cols) > 1 else num_cols[0],
                        "hue_col": cat_cols[0],
                    },
                }
            )

    return {
        "selected_cols": valid_cols,
        "summary": f"Đã phân tích {len(valid_cols)} cột ({len(num_cols)} định lượng, {len(cat_cols)} phân loại) theo Chương 2–4.",
        "recommendations": recs,
    }


def check_chart_guardrails(
    chart_kind: str,
    params: dict[str, Any],
    df: pd.DataFrame,
    profile: dict[str, Any],
) -> list[str]:
    warnings: list[str] = []
    col_map = {c["name"]: c for c in profile.get("columns", [])}
    chart_type = str(params.get("chart_type", ""))

    # 1. Proportional ink violation: Bar chart + log scale
    if chart_kind in ("amount_chart", "composition_chart") and chart_type in ("bar_v", "bar_h", "grouped_bar", "stacked_bar") and params.get("log_scale"):
        warnings.append(
            "Chương 3 (Slide 71 — Proportional Ink): Không nên dùng Bar chart với thang đo Log vì chiều dài thanh phải tỷ lệ thuận từ gốc 0. Hãy đổi sang Dot plot khi bật Log scale."
        )

    # 2. Pie / Donut rules
    if chart_kind in ("amount_chart", "composition_chart") and chart_type in ("pie", "donut", "nested_pies"):
        cat_col = params.get("cat_col", "")
        if cat_col in df.columns:
            nunique = int(df[cat_col].nunique(dropna=True))
            if nunique > 5 and not params.get("limit_colors", True):
                warnings.append(
                    f"Chương 3 (Slide 79): '{cat_col}' có {nunique} nhóm (>5). Biểu đồ tròn/Donut sẽ rối và vượt giới hạn ≤5 màu. Nên bật gộp 'Khác' hoặc chuyển sang Horizontal Bar."
                )

    # 3. Color limit (>5 categories on hue)
    hue_col = params.get("hue_col") or params.get("group_col") or ""
    if hue_col and hue_col in df.columns and not params.get("limit_colors", True):
        nunique = int(df[hue_col].nunique(dropna=True))
        if nunique > 5:
            warnings.append(
                f"Chương 3 (Slide 79): Cột phân nhóm '{hue_col}' có {nunique} giá trị (>5 màu). Mắt người khó phân biệt quá 5 màu cùng lúc; hãy bật giới hạn Top 4 + 'Khác'."
            )

    # 4. Overplotting on Scatter
    if chart_kind == "corr_chart" and chart_type == "scatter":
        alpha = float(params.get("alpha", 0.75))
        if len(df) > 500 and alpha >= 0.85:
            warnings.append(
                f"Chương 3 (Slide 86–92 — Overplotting): Tập dữ liệu có {len(df)} điểm với alpha={alpha}. Nên giảm alpha (0.3–0.5), thêm jitter hoặc đổi sang Hexbin để thấy mật độ."
            )

    # 5. Line plot on unordered nominal X
    if chart_kind == "trend_chart" and chart_type in ("line", "area_overlap", "area_stacked", "stream_wiggle"):
        x_col = params.get("x_col", "")
        if x_col in col_map and col_map[x_col]["scale"] == "nominal":
            warnings.append(
                f"Chương 2 (Slide 31): Trục X '{x_col}' là biến định danh không có thứ tự tự nhiên; nối đường giữa các nhãn dễ tạo hiểu nhầm về xu thế. Nên dùng Bar/Dot plot."
            )

    return warnings
