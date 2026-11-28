from __future__ import annotations

from typing import Any

import matplotlib.cm as cm
import matplotlib.colors as mcolors
from matplotlib.patches import Polygon
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Simplified offline continental landmass outlines (lon, lat) so maps render with zero network access.
CONTINENT_POLYGONS: list[list[tuple[float, float]]] = [
    # North & Central America
    [(-168, 65), (-150, 71), (-125, 70), (-95, 71), (-80, 63), (-62, 53), (-53, 47), (-66, 44), (-75, 35), (-81, 25), (-89, 21), (-84, 10), (-78, 8), (-85, 11), (-92, 15), (-105, 20), (-115, 32), (-124, 42), (-132, 54), (-152, 60)],
    # Greenland
    [(-52, 60), (-42, 60), (-22, 70), (-18, 81), (-46, 83), (-66, 77), (-55, 68)],
    # South America
    [(-78, 9), (-72, 12), (-61, 10), (-50, 1), (-35, -6), (-39, -15), (-48, -26), (-58, -38), (-67, -53), (-73, -53), (-75, -40), (-71, -30), (-70, -18), (-81, -5)],
    # Europe & Asia (Eurasia)
    [(-9, 36), (-9, 43), (-2, 48), (4, 53), (9, 55), (5, 61), (18, 69), (30, 70), (60, 70), (95, 75), (135, 72), (170, 67), (162, 55), (141, 52), (130, 42), (122, 37), (120, 24), (109, 20), (108, 11), (103, 2), (98, 10), (92, 22), (80, 10), (77, 8), (68, 23), (58, 25), (49, 29), (44, 13), (35, 29), (27, 37), (22, 37), (16, 40), (12, 44), (4, 43), (-5, 36)],
    # Africa
    [(-17, 15), (-13, 28), (-6, 36), (10, 37), (25, 32), (33, 31), (43, 12), (51, 12), (41, -2), (40, -15), (33, -26), (20, -35), (15, -26), (12, -12), (9, 4), (2, 6), (-8, 5)],
    # United Kingdom & Ireland
    [(-6, 50), (1, 51), (2, 55), (-3, 58), (-7, 56)],
    # Japan archipelago
    [(130, 31), (135, 34), (141, 38), (145, 44), (140, 42), (136, 36), (131, 34)],
    # Philippines & Sumatra/Java/Borneo simplified
    [(120, 18), (123, 14), (126, 7), (122, 7), (119, 13)],
    [(96, 5), (106, -6), (114, -8), (105, -2)],
    [(109, 1), (117, 6), (118, -3), (111, -3)],
    # Australia & New Zealand
    [(114, -22), (129, -14), (136, -12), (142, -11), (153, -25), (150, -37), (138, -35), (129, -32), (115, -34)],
    [(167, -46), (173, -41), (178, -37), (175, -35), (171, -43)],
]

# Country metadata with ISO-3, centroid, simplified polygon, and common aliases.
_RAW_COUNTRIES: list[dict[str, Any]] = [
    {"iso": "VNM", "name": "Vietnam", "lat": 14.06, "lon": 108.28, "aliases": ["vietnam", "viet nam", "việt nam", "vnm"], "poly": [(102.2, 22.8), (107.8, 21.5), (109.3, 13.0), (105.0, 8.7), (104.2, 10.5), (106.2, 18.0)]},
    {"iso": "JPN", "name": "Japan", "lat": 36.20, "lon": 138.25, "aliases": ["japan", "nhật bản", "jpn"], "poly": [(130.5, 31.5), (136.5, 34.0), (141.0, 38.0), (145.0, 43.8), (141.0, 44.8), (136.5, 37.5), (131.0, 34.5)]},
    {"iso": "USA", "name": "USA", "lat": 37.09, "lon": -95.71, "aliases": ["usa", "united states", "united states of america", "us", "mỹ", "hoa kỳ"], "poly": [(-124.5, 48.5), (-95.0, 49.0), (-67.5, 45.0), (-80.5, 25.5), (-97.0, 26.0), (-117.0, 32.5), (-124.0, 41.0)]},
    {"iso": "DEU", "name": "Germany", "lat": 51.17, "lon": 10.45, "aliases": ["germany", "đức", "deu"], "poly": [(6.0, 51.0), (8.5, 54.8), (14.2, 53.9), (14.8, 50.8), (13.0, 47.6), (7.5, 47.6)]},
    {"iso": "BRA", "name": "Brazil", "lat": -14.24, "lon": -51.93, "aliases": ["brazil", "brasil", "bra"], "poly": [(-73.0, -7.0), (-60.0, 4.0), (-50.0, 1.5), (-35.0, -6.0), (-40.0, -21.0), (-53.0, -33.0), (-60.0, -20.0)]},
    {"iso": "THA", "name": "Thailand", "lat": 15.87, "lon": 100.99, "aliases": ["thailand", "thái lan", "tha"], "poly": [(98.0, 19.8), (104.5, 18.0), (102.5, 12.5), (100.5, 6.5), (98.4, 9.5)]},
    {"iso": "SGP", "name": "Singapore", "lat": 1.35, "lon": 103.82, "aliases": ["singapore", "sgp"], "poly": [(102.5, 2.3), (105.2, 2.3), (105.2, 0.4), (102.5, 0.4)]},
    {"iso": "IDN", "name": "Indonesia", "lat": -0.79, "lon": 113.92, "aliases": ["indonesia", "idn"], "poly": [(95.5, 5.5), (105.5, -6.5), (118.0, -8.5), (140.5, -8.5), (140.5, -1.5), (118.0, 4.0), (104.0, 1.5)]},
    {"iso": "MYS", "name": "Malaysia", "lat": 4.21, "lon": 101.98, "aliases": ["malaysia", "mys"], "poly": [(100.0, 6.5), (104.2, 2.0), (117.5, 6.5), (115.0, 1.5), (101.5, 2.5)]},
    {"iso": "PHL", "name": "Philippines", "lat": 12.88, "lon": 121.77, "aliases": ["philippines", "phl"], "poly": [(119.5, 18.5), (122.8, 17.5), (126.2, 7.5), (122.0, 6.5), (119.8, 12.5)]},
    {"iso": "CHN", "name": "China", "lat": 35.86, "lon": 104.20, "aliases": ["china", "trung quốc", "chn"], "poly": [(75.0, 39.0), (95.0, 44.0), (122.0, 52.0), (132.0, 45.0), (121.5, 31.0), (110.0, 20.0), (98.0, 23.0), (80.0, 30.0)]},
    {"iso": "IND", "name": "India", "lat": 20.59, "lon": 78.96, "aliases": ["india", "ấn độ", "ind"], "poly": [(68.5, 24.0), (77.5, 34.5), (96.0, 28.0), (88.5, 22.0), (77.5, 8.2), (72.5, 19.0)]},
    {"iso": "KOR", "name": "South Korea", "lat": 35.91, "lon": 127.77, "aliases": ["south korea", "korea", "hàn quốc", "kor"], "poly": [(126.0, 38.0), (129.2, 38.2), (129.5, 35.0), (126.5, 34.5)]},
    {"iso": "AUS", "name": "Australia", "lat": -25.27, "lon": 133.78, "aliases": ["australia", "úc", "aus"], "poly": [(114.0, -22.0), (131.0, -12.0), (143.0, -11.0), (153.5, -26.0), (149.0, -37.5), (137.0, -35.0), (115.0, -34.0)]},
    {"iso": "NZL", "name": "New Zealand", "lat": -40.90, "lon": 174.89, "aliases": ["new zealand", "nzl"], "poly": [(166.5, -46.5), (173.0, -40.5), (178.5, -37.5), (174.5, -35.0), (170.5, -43.0)]},
    {"iso": "GBR", "name": "United Kingdom", "lat": 55.38, "lon": -3.44, "aliases": ["united kingdom", "uk", "britain", "england", "anh", "gbr"], "poly": [(-6.2, 50.1), (1.7, 51.1), (1.0, 54.5), (-3.0, 58.6), (-6.5, 56.8)]},
    {"iso": "FRA", "name": "France", "lat": 46.23, "lon": 2.21, "aliases": ["france", "pháp", "fra"], "poly": [(-4.5, 48.3), (2.5, 51.0), (8.0, 49.0), (7.2, 43.8), (3.0, 42.5), (-1.8, 43.4)]},
    {"iso": "ITA", "name": "Italy", "lat": 41.87, "lon": 12.57, "aliases": ["italy", "ý", "ita"], "poly": [(7.0, 45.8), (13.6, 46.4), (18.4, 40.2), (15.5, 38.0), (11.5, 42.0), (8.2, 44.2)]},
    {"iso": "CAN", "name": "Canada", "lat": 56.13, "lon": -106.35, "aliases": ["canada", "can"], "poly": [(-140.0, 60.0), (-135.0, 69.5), (-82.0, 68.5), (-56.0, 52.0), (-67.0, 45.0), (-95.0, 49.0), (-130.0, 54.5)]},
    {"iso": "MEX", "name": "Mexico", "lat": 23.63, "lon": -102.55, "aliases": ["mexico", "mex"], "poly": [(-117.0, 32.5), (-97.5, 26.0), (-87.0, 21.5), (-92.5, 15.0), (-105.5, 20.5), (-114.5, 28.0)]},
    {"iso": "ARG", "name": "Argentina", "lat": -38.42, "lon": -63.62, "aliases": ["argentina", "arg"], "poly": [(-66.0, -22.0), (-54.0, -26.0), (-58.0, -37.0), (-67.0, -54.0), (-73.0, -50.0), (-70.0, -32.0)]},
    {"iso": "ZAF", "name": "South Africa", "lat": -30.56, "lon": 22.94, "aliases": ["south africa", "nam phi", "zaf"], "poly": [(16.5, -28.5), (22.0, -24.5), (31.5, -22.5), (32.8, -28.0), (26.0, -33.8), (18.5, -34.2)]},
    {"iso": "EGY", "name": "Egypt", "lat": 26.82, "lon": 30.80, "aliases": ["egypt", "ai cập", "egy"], "poly": [(25.0, 31.5), (34.2, 31.2), (35.8, 22.0), (25.0, 22.0)]},
    {"iso": "NGA", "name": "Nigeria", "lat": 9.08, "lon": 8.68, "aliases": ["nigeria", "nga"], "poly": [(3.0, 13.5), (14.2, 13.0), (11.5, 5.0), (3.5, 6.4)]},
    {"iso": "ESP", "name": "Spain", "lat": 40.46, "lon": -3.75, "aliases": ["spain", "tây ban nha", "esp"], "poly": [(-9.2, 43.4), (3.2, 42.4), (-1.0, 37.5), (-7.2, 37.1)]},
    {"iso": "RUS", "name": "Russia", "lat": 61.52, "lon": 105.32, "aliases": ["russia", "nga", "rus"], "poly": [(28.0, 56.0), (45.0, 68.0), (105.0, 75.0), (175.0, 66.0), (140.0, 50.0), (120.0, 52.0), (75.0, 54.0), (42.0, 44.0)]},
    {"iso": "SAU", "name": "Saudi Arabia", "lat": 23.89, "lon": 45.08, "aliases": ["saudi arabia", "sau"], "poly": [(35.0, 29.0), (49.5, 29.0), (55.0, 22.0), (43.0, 16.5), (38.0, 21.0)]},
]

COUNTRY_GEO: dict[str, dict[str, Any]] = {}
for item in _RAW_COUNTRIES:
    for key in [item["iso"].lower(), item["name"].lower(), *item["aliases"]]:
        COUNTRY_GEO[key] = item


def lookup_country_geo(val: Any) -> dict[str, Any] | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    key = str(val).strip().lower()
    return COUNTRY_GEO.get(key)


def resolve_iso3_series(series: pd.Series) -> tuple[pd.Series, int]:
    mapped = series.map(lambda v: (lookup_country_geo(v) or {}).get("iso"))
    matched = int(mapped.notna().sum())
    return mapped, matched


def _draw_world_backdrop(ax: plt.Axes) -> None:
    ax.set_facecolor("#eff6ff")
    for poly_pts in CONTINENT_POLYGONS:
        ax.add_patch(Polygon(poly_pts, closed=True, facecolor="#e2e8f0", edgecolor="#94a3b8", linewidth=0.7, zorder=1))
    ax.set_xlim(-175, 182)
    ax.set_ylim(-60, 84)
    ax.set_xticks([-120, -60, 0, 60, 120])
    ax.set_yticks([-40, -20, 0, 20, 40, 60])
    ax.grid(True, linestyle=":", linewidth=0.6, color="#cbd5e1", zorder=0)
    ax.set_xlabel("Kinh độ (Longitude)")
    ax.set_ylabel("Vĩ độ (Latitude)")


def _aggregate_geo(df: pd.DataFrame, location_col: str, val_col: str, agg_func: str) -> pd.DataFrame:
    work = df.copy()
    work[location_col] = work[location_col].astype(str).str.strip()
    if val_col and val_col in work.columns and pd.api.types.is_numeric_dtype(work[val_col]) and agg_func != "count":
        agg = getattr(work.groupby(location_col, as_index=False)[val_col], agg_func)()
        agg = agg.rename(columns={val_col: "_metric"})
    else:
        agg = work.groupby(location_col, as_index=False).size().rename(columns={"size": "_metric"})
    return agg


def render_choropleth(
    df: pd.DataFrame,
    location_col: str,
    val_col: str,
    agg_func: str,
    title: str,
    show_legend: bool,
) -> tuple[plt.Figure, dict[str, Any]]:
    if not location_col or location_col not in df.columns:
        raise ValueError("Choropleth cần 1 cột quốc gia / mã ISO-3 (location_col).")

    agg = _aggregate_geo(df, location_col, val_col, agg_func)
    agg["_geo"] = agg[location_col].map(lookup_country_geo)
    matched = agg[agg["_geo"].notna()].copy()
    if matched.empty:
        raise ValueError(
            f"Không khớp được tên quốc gia / mã ISO-3 nào trong cột '{location_col}'. Hãy dùng World_Geo.csv, Population.txt hoặc cột tên quốc gia chuẩn (Vietnam, Japan, USA...)."
        )

    vals = matched["_metric"].astype(float).to_numpy()
    vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
    if np.isclose(vmin, vmax):
        vmax = vmin + 1.0
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("YlGnBu")

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    _draw_world_backdrop(ax)

    for _, row in matched.iterrows():
        geo = row["_geo"]
        val = float(row["_metric"])
        color = cmap(norm(val))
        ax.add_patch(Polygon(geo["poly"], closed=True, facecolor=color, edgecolor="#334155", linewidth=0.9, alpha=0.92, zorder=3))
        ax.text(geo["lon"], geo["lat"], geo["iso"], fontsize=7, fontweight="bold", ha="center", va="center", color="#0f172a", zorder=4)

    if show_legend:
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        metric_lbl = f"{val_col} ({agg_func})" if val_col and agg_func != "count" else "Số lượng"
        fig.colorbar(sm, ax=ax, shrink=0.78, pad=0.02, label=metric_lbl)

    ax.set_title(title, fontweight="bold", pad=10)
    plt.tight_layout()
    return fig, {
        "matched_count": int(len(matched)),
        "total_locations": int(len(agg)),
        "note": f"Đã tô màu {len(matched)}/{len(agg)} quốc gia khớp bản đồ.",
    }


def render_bubble_map(
    df: pd.DataFrame,
    location_col: str,
    size_col: str,
    color_col: str,
    lat_col: str,
    lon_col: str,
    agg_func: str,
    title: str,
    show_legend: bool,
    okabe_ito: list[str],
) -> tuple[plt.Figure, dict[str, Any]]:
    has_coords = (
        bool(lat_col)
        and bool(lon_col)
        and lat_col in df.columns
        and lon_col in df.columns
        and pd.api.types.is_numeric_dtype(df[lat_col])
        and pd.api.types.is_numeric_dtype(df[lon_col])
    )

    work = df.copy()
    if has_coords and not location_col:
        work["_lat"] = pd.to_numeric(work[lat_col], errors="coerce")
        work["_lon"] = pd.to_numeric(work[lon_col], errors="coerce")
        work["_label"] = [f"P{i+1}" for i in range(len(work))]
    elif location_col and location_col in work.columns:
        agg_spec: dict[str, Any] = {}
        if has_coords:
            agg_spec[lat_col] = "mean"
            agg_spec[lon_col] = "mean"
        if size_col and size_col in work.columns and pd.api.types.is_numeric_dtype(work[size_col]) and agg_func != "count":
            agg_spec[size_col] = agg_func
        if color_col and color_col in work.columns and color_col != size_col:
            if pd.api.types.is_numeric_dtype(work[color_col]):
                agg_spec[color_col] = "mean"
            else:
                agg_spec[color_col] = "first"
        work[location_col] = work[location_col].astype(str).str.strip()
        if agg_spec:
            grouped = work.groupby(location_col, as_index=False).agg(agg_spec)
        else:
            grouped = work.groupby(location_col, as_index=False).size().rename(columns={"size": "_count"})
        if "_count" not in grouped.columns and (not size_col or size_col not in grouped.columns):
            counts = work.groupby(location_col).size().rename("_count")
            grouped = grouped.merge(counts, on=location_col, how="left")
        work = grouped
        if has_coords:
            work["_lat"] = pd.to_numeric(work[lat_col], errors="coerce")
            work["_lon"] = pd.to_numeric(work[lon_col], errors="coerce")
        else:
            geos = work[location_col].map(lookup_country_geo)
            work["_lat"] = geos.map(lambda g: g["lat"] if g else np.nan)
            work["_lon"] = geos.map(lambda g: g["lon"] if g else np.nan)
        work["_label"] = work[location_col]
    else:
        raise ValueError("Bubble map cần cặp cột tọa độ (lat/lon) hoặc cột quốc gia / mã ISO-3.")

    matched = work.dropna(subset=["_lat", "_lon"]).copy()
    if matched.empty:
        raise ValueError("Không có điểm tọa độ hoặc quốc gia hợp lệ để vẽ Bubble map.")

    s_col = size_col if (size_col and size_col in matched.columns and agg_func != "count") else ("_count" if "_count" in matched.columns else "")
    if s_col:
        s_raw = pd.to_numeric(matched[s_col], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
        s_min, s_max = float(s_raw.min()), float(s_raw.max())
        if np.isclose(s_min, s_max):
            sizes = np.full(len(matched), 260.0)
        else:
            sizes = 85.0 + 780.0 * (s_raw - s_min) / (s_max - s_min)
    else:
        sizes = np.full(len(matched), 220.0)

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    _draw_world_backdrop(ax)

    if color_col and color_col in matched.columns:
        if pd.api.types.is_numeric_dtype(matched[color_col]):
            cvals = pd.to_numeric(matched[color_col], errors="coerce").fillna(0.0)
            sc = ax.scatter(matched["_lon"], matched["_lat"], s=sizes, c=cvals, cmap="viridis", alpha=0.82, edgecolors="#0f172a", linewidths=0.9, zorder=4)
            if show_legend:
                fig.colorbar(sc, ax=ax, shrink=0.78, pad=0.02, label=color_col)
        else:
            cats = matched[color_col].fillna("NA").astype(str)
            uniq = cats.value_counts().index.tolist()[:5]
            for idx, cat in enumerate(uniq):
                sub = matched[cats == cat]
                sub_sizes = sizes[cats == cat]
                ax.scatter(sub["_lon"], sub["_lat"], s=sub_sizes, color=okabe_ito[idx % len(okabe_ito)], alpha=0.82, edgecolors="#0f172a", linewidths=0.9, label=cat, zorder=4)
            if show_legend:
                ax.legend(title=color_col, frameon=True, fontsize=8, loc="lower left")
    else:
        ax.scatter(matched["_lon"], matched["_lat"], s=sizes, color=okabe_ito[0], alpha=0.78, edgecolors="#0f172a", linewidths=0.9, zorder=4)

    # Annotate top 12 bubbles by size
    top_idx = np.argsort(sizes)[::-1][:12]
    lons = matched["_lon"].to_numpy()
    lats = matched["_lat"].to_numpy()
    labels = matched["_label"].astype(str).tolist()
    for i in top_idx:
        ax.text(lons[i], lats[i] + 2.5, labels[i], fontsize=7.5, fontweight="bold", ha="center", color="#0f172a", zorder=5)

    ax.set_title(title, fontweight="bold", pad=10)
    plt.tight_layout()
    return fig, {
        "matched_count": int(len(matched)),
        "note": f"Hiển thị {len(matched)} điểm địa lý trên bản đồ thế giới.",
    }
