from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient
import matplotlib.pyplot as plt
import plotly.graph_objects as go

STUDIO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA_DIR = STUDIO_ROOT / "sample_data"
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from backend.main import app


def _exec_notebook_cells(nb: dict, work_dir: Path = SAMPLE_DATA_DIR) -> None:
    ns: dict = {}
    orig_cwd = Path.cwd()
    orig_plt_show = plt.show
    orig_go_show = go.Figure.show
    plt.show = lambda *args, **kwargs: None
    go.Figure.show = lambda self, *args, **kwargs: None
    try:
        os.chdir(work_dir)
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            code = "".join(cell["source"])
            assert str(STUDIO_ROOT) not in code, f"Absolute path leaked in cell {idx}: {code}"
            exec(compile(code, f"<nb_cell_{idx}>", "exec"), ns)
    finally:
        os.chdir(orig_cwd)
        plt.show = orig_plt_show
        go.Figure.show = orig_go_show
        plt.close("all")


def main() -> None:
    client = TestClient(app)

    # 1. Verify HTML & offline Plotly vendor route & samples
    r_idx = client.get("/")
    assert r_idx.status_code == 200 and "BDTQDL Studio" in r_idx.text
    r_plotly = client.get("/vendor/plotly.min.js")
    assert r_plotly.status_code == 200 and len(r_plotly.content) > 100_000
    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    samples = r_samples.json()["samples"]
    assert len(samples) == 8 and all(s["exists"] for s in samples)

    # 2. Verify Iris audit catches ghost Unnamed columns
    iris_resp = client.post(
        "/api/execute",
        json={
            "nodes": [
                {"id": "s", "type": "data_source", "params": {"source_type": "sample", "sample_id": "iris", "auto_strip_empty": False}},
                {"id": "a", "type": "data_audit", "params": {}},
            ],
            "edges": [{"id": "e1", "source": "s", "target": "a"}],
        },
    ).json()
    iris_findings = {f["id"]: f for f in iris_resp["nodes"]["a"]["ui"]["findings"]}
    assert "ghost_or_id_cols" in iris_findings, "Iris should catch Unnamed empty columns"

    # 3. Verify Titanic audit catches ID, missing, outliers, skewness, redundant cols + all EDA & Chart widgets
    titanic_graph = {
        "nodes": [
            {"id": "src", "type": "data_source", "params": {"source_type": "sample", "sample_id": "titanic"}},
            {"id": "aud", "type": "data_audit", "params": {}},
            {"id": "cln", "type": "clean_missing", "params": {"drop_empty_unnamed": True, "drop_id_cols": True, "drop_cols": ["alive", "class", "embark_town"], "drop_duplicates": True, "missing_strategy": "impute_median_mode", "high_missing_thresh": 50}},
            {"id": "out", "type": "outlier_handler", "params": {"columns": ["fare"], "method": "clip_iqr", "iqr_factor": 1.5}},
            {"id": "adv", "type": "chart_advisor", "params": {"selected_cols": ["pclass", "sex", "survived"]}},
            {"id": "dist", "type": "dist_chart", "params": {"chart_type": "violin", "x_col": "age", "group_col": "survived"}},
            {"id": "amt", "type": "amount_chart", "params": {"chart_type": "parallel_sets", "cat_col": "pclass", "subcat_col": "sex", "extra_cat_cols": ["survived"]}},
            {"id": "hex", "type": "corr_chart", "params": {"chart_type": "hexbin", "x_col": "age", "y_col": "fare"}},
            {"id": "sm", "type": "corr_chart", "params": {"chart_type": "small_multiples", "x_col": "age", "y_col": "fare", "facet_col": "pclass"}},
            {"id": "lda1d", "type": "dim_reduction", "params": {"algorithm": "lda", "n_components": 2, "color_col": "survived", "auto_standardize": True}},
            {"id": "orphan", "type": "dist_chart", "params": {"chart_type": "histogram", "x_col": "age"}},
        ],
        "edges": [
            {"id": "e1", "source": "src", "target": "aud"},
            {"id": "e2", "source": "aud", "target": "cln"},
            {"id": "e3", "source": "cln", "target": "out"},
            {"id": "e4", "source": "cln", "target": "adv"},
            {"id": "e5", "source": "out", "target": "dist"},
            {"id": "e6", "source": "cln", "target": "amt"},
            {"id": "e7", "source": "out", "target": "hex"},
            {"id": "e8", "source": "out", "target": "sm"},
            {"id": "e9", "source": "out", "target": "lda1d"},
        ],
    }
    t_res = client.post("/api/execute", json=titanic_graph).json()["nodes"]
    t_findings = {f["id"]: f for f in t_res["aud"]["ui"]["findings"]}
    for expected in ("ghost_or_id_cols", "missing_values", "iqr_outliers", "skewed_distribution", "multicollinearity_redundant"):
        assert expected in t_findings, f"Missing Titanic finding: {expected}"
    for nid in ("src", "aud", "cln", "out", "adv", "dist", "amt", "hex", "sm", "lda1d"):
        assert t_res[nid]["status"] == "ok", f"Titanic node {nid} failed: {t_res[nid]}"
    assert t_res["orphan"]["status"] == "idle"
    assert any("k ≤ (c - 1)" in w for w in t_res["lda1d"]["warnings"]), "Expected LDA binary 1D fallback warning"

    # Export Titanic clean & with-outputs notebooks and execute all cells
    nb_clean = client.post("/api/export-ipynb", json={**titanic_graph, "include_outputs": False}).json()
    assert nb_clean["skipped_node_count"] == 1
    cell0 = "".join(nb_clean["notebook"]["cells"][1]["source"])
    assert "import umap" not in cell0, "Unused umap import leaked into Titanic notebook"
    _exec_notebook_cells(nb_clean["notebook"])

    nb_with_out = client.post("/api/export-ipynb", json={**titanic_graph, "include_outputs": True}).json()
    assert any(
        out.get("output_type") == "display_data" and "image/png" in out.get("data", {})
        for cell in nb_with_out["notebook"]["cells"]
        for out in cell.get("outputs", [])
    )

    # 4. Verify IQ dataset + Trend & Radar
    iq_graph = {
        "nodes": [
            {"id": "src", "type": "data_source", "params": {"source_type": "sample", "sample_id": "iq"}},
            {"id": "tr", "type": "trend_chart", "params": {"chart_type": "radar", "y_cols": ["diem_1", "diem_2", "diem_3", "diem_4", "diem_5"]}},
            {"id": "hm", "type": "corr_chart", "params": {"chart_type": "heatmap", "corr_cols": ["diem_1", "diem_2", "diem_3", "IQ"]}},
        ],
        "edges": [
            {"id": "e1", "source": "src", "target": "tr"},
            {"id": "e2", "source": "src", "target": "hm"},
        ],
    }
    iq_nb = client.post("/api/export-ipynb", json={**iq_graph, "include_outputs": False}).json()["notebook"]
    _exec_notebook_cells(iq_nb)

    # 5. Verify Classification_12f + Feature Selection + PCA + SVD + UMAP + LDA
    hd_graph = {
        "nodes": [
            {"id": "src", "type": "data_source", "params": {"source_type": "sample", "sample_id": "classification_12f"}},
            {"id": "aud", "type": "data_audit", "params": {}},
            {"id": "scl", "type": "transform_scale", "params": {"scale_method": "standard"}},
            {"id": "fs", "type": "feature_selection", "params": {"method": "anova_f", "k_features": 6, "target_col": "Class"}},
            {"id": "pca", "type": "dim_reduction", "params": {"algorithm": "pca", "n_components": 2, "auto_standardize": False, "color_col": "Class"}},
            {"id": "svd", "type": "dim_reduction", "params": {"algorithm": "truncated_svd", "n_components": 2, "auto_standardize": False, "color_col": "Class"}},
            {"id": "umap", "type": "dim_reduction", "params": {"algorithm": "umap", "n_components": 2, "metric": "manhattan", "auto_standardize": False, "color_col": "Class"}},
            {"id": "lda", "type": "dim_reduction", "params": {"algorithm": "lda", "n_components": 2, "auto_standardize": False, "color_col": "Class"}},
        ],
        "edges": [
            {"id": "e1", "source": "src", "target": "aud"},
            {"id": "e2", "source": "src", "target": "scl"},
            {"id": "e3", "source": "scl", "target": "fs"},
            {"id": "e4", "source": "scl", "target": "pca"},
            {"id": "e5", "source": "scl", "target": "svd"},
            {"id": "e6", "source": "scl", "target": "umap"},
            {"id": "e7", "source": "scl", "target": "lda"},
        ],
    }
    hd_res = client.post("/api/execute", json=hd_graph).json()["nodes"]
    assert any(f["id"] == "high_dimensionality" for f in hd_res["aud"]["ui"]["findings"])
    for nid in ("fs", "pca", "svd", "umap", "lda"):
        assert hd_res[nid]["status"] == "ok", f"HighDim node {nid} failed: {hd_res[nid]}"
    hd_nb = client.post("/api/export-ipynb", json={**hd_graph, "include_outputs": False}).json()["notebook"]
    _exec_notebook_cells(hd_nb)

    # 5b. Verify Clustering (Ch4.2 Slide 54-56): k-Means+Silhouette, k-Means Scatter (2-col), HAC Dendrogram, Elbow+Silhouette
    cl_graph = {
        "nodes": [
            {"id": "src", "type": "data_source", "params": {"source_type": "sample", "sample_id": "iris", "auto_strip_empty": True}},
            {"id": "km_sil", "type": "clustering_viz", "params": {"viz_mode": "kmeans_silhouette", "n_clusters": 3, "auto_standardize": True}},
            {"id": "km_2d", "type": "clustering_viz", "params": {"viz_mode": "kmeans_scatter", "n_clusters": 3, "feature_cols": ["petallength", "petalwidth"], "auto_standardize": False}},
            {"id": "hac", "type": "clustering_viz", "params": {"viz_mode": "hac_dendrogram", "n_clusters": 3, "linkage_method": "ward"}},
            {"id": "elb", "type": "clustering_viz", "params": {"viz_mode": "elbow_silhouette_k", "n_clusters": 3}},
        ],
        "edges": [
            {"id": "e1", "source": "src", "target": "km_sil"},
            {"id": "e2", "source": "src", "target": "km_2d"},
            {"id": "e3", "source": "src", "target": "hac"},
            {"id": "e4", "source": "src", "target": "elb"},
        ],
    }
    cl_res = client.post("/api/execute", json=cl_graph).json()["nodes"]
    for nid in ("km_sil", "km_2d", "hac", "elb"):
        assert cl_res[nid]["status"] == "ok", f"Clustering node {nid} failed: {cl_res[nid]}"
        assert cl_res[nid]["ui"]["kind"] == "clustering_result"
        assert cl_res[nid]["ui"]["silhouette_avg"] > 0.3
    cl_nb = client.post("/api/export-ipynb", json={**cl_graph, "include_outputs": True}).json()["notebook"]
    _exec_notebook_cells(cl_nb)

    # 6. Verify Upload endpoint (.csv and .txt)
    csv_bytes = io.BytesIO(b"cat,val1,val2\nA,10,20\nB,15,30\nA,12,24\nC,19,38\n")
    up = client.post("/api/upload", files={"file": ("test_upload.csv", csv_bytes, "text/csv")})
    assert up.status_code == 200
    up_name = up.json()["upload_filename"]
    up_res = client.post(
        "/api/execute",
        json={
            "nodes": [{"id": "u", "type": "data_source", "params": {"source_type": "upload", "upload_filename": up_name}}],
            "edges": [],
        },
    ).json()["nodes"]
    assert up_res["u"]["status"] == "ok" and up_res["u"]["ui"]["profile"]["n_rows"] == 4
    (STUDIO_ROOT / "uploads" / up_name).unlink(missing_ok=True)

    # 7. Verify Exam Features: Population.txt (filter_compute, multi_bins_hist, multi_boxplot)
    pop_graph = {
        "nodes": [
            {"id": "src", "type": "data_source", "params": {"source_type": "sample", "sample_id": "population"}},
            {"id": "flt", "type": "filter_compute", "params": {"filter_col": "year", "filter_op": "<=", "filter_val": "2026", "source_col": "income", "math_op": "mul", "math_const": 0.514, "new_col_name": "income_scaled", "calc_mode": "travel_time_km", "speed_col": "life_expectancy", "speed_unit": "knot", "distance_km": 9300}},
            {"id": "mbins", "type": "dist_chart", "params": {"chart_type": "multi_bins_hist", "x_col": "life_expectancy", "bins_list": "5, 10, 20", "title": "Tuổi thọ 3 mức bins", "xlabel": "Tuổi thọ", "ylabel": "Tần số"}},
            {"id": "mbox", "type": "dist_chart", "params": {"chart_type": "multi_boxplot", "x_col": "income", "multi_cols": ["population", "income", "life_expectancy"], "title": "Quét Boxplot"}},
        ],
        "edges": [
            {"id": "e1", "source": "src", "target": "flt"},
            {"id": "e2", "source": "flt", "target": "mbins"},
            {"id": "e3", "source": "src", "target": "mbox"},
        ],
    }
    pop_res = client.post("/api/execute", json=pop_graph).json()["nodes"]
    for nid in ("src", "flt", "mbins", "mbox"):
        assert pop_res[nid]["status"] == "ok", f"Pop node {nid} failed: {pop_res[nid]}"
    assert pop_res["flt"]["ui"]["quick_calc"]["days"] > 0
    assert "outlier" in pop_res["mbox"]["ui"]["extra_note"].lower()
    pop_nb = client.post("/api/export-ipynb", json={**pop_graph, "include_outputs": True}).json()["notebook"]
    _exec_notebook_cells(pop_nb)

    # 8. Verify Exam Features: Insurance.txt + Titanic 3-var Facet + Parallel Coords (Pandas 3.0 fix)
    ins_graph = {
        "nodes": [
            {"id": "src", "type": "data_source", "params": {"source_type": "sample", "sample_id": "insurance"}},
            {"id": "pie", "type": "amount_chart", "params": {"chart_type": "pie", "cat_col": "sex", "val_col": "charges", "agg_func": "sum", "stat_mode": "pct_total", "title": "Tỷ lệ chi trả"}},
        ],
        "edges": [{"id": "e1", "source": "src", "target": "pie"}],
    }
    ins_res = client.post("/api/execute", json=ins_graph).json()["nodes"]
    assert ins_res["pie"]["status"] == "ok"
    _exec_notebook_cells(client.post("/api/export-ipynb", json=ins_graph).json()["notebook"])

    t3_graph = {
        "nodes": [
            {"id": "src", "type": "data_source", "params": {"source_type": "sample", "sample_id": "titanic"}},
            {"id": "bin", "type": "transform_scale", "params": {"bin_col": "age", "bin_method": "quantile", "n_bins": 3, "scale_method": "none"}},
            {"id": "facet", "type": "amount_chart", "params": {"chart_type": "stacked_bar", "cat_col": "age_bin", "subcat_col": "alive", "facet_col": "sex", "stat_mode": "pct_group", "title": "Tỷ lệ sống sót 3 biến"}},
            {"id": "pc", "type": "corr_chart", "params": {"chart_type": "parallel_coords", "corr_cols": ["age", "fare"], "hue_col": "survived"}},
        ],
        "edges": [
            {"id": "e1", "source": "src", "target": "bin"},
            {"id": "e2", "source": "bin", "target": "facet"},
            {"id": "e3", "source": "src", "target": "pc"},
        ],
    }
    t3_res = client.post("/api/execute", json=t3_graph).json()["nodes"]
    for nid in ("src", "bin", "facet", "pc"):
        assert t3_res[nid]["status"] == "ok", f"Titanic3 node {nid} failed: {t3_res[nid]}"
    _exec_notebook_cells(client.post("/api/export-ipynb", json=t3_graph).json()["notebook"])

    # 9. Verify Dem_xe.txt (no header) + desc_stats + 3-Sigma + contradiction detection
    dx_graph = {
        "nodes": [
            {"id": "src", "type": "data_source", "params": {"source_type": "sample", "sample_id": "dem_xe"}},
            {"id": "ds", "type": "desc_stats", "params": {"columns": ["so_xe"]}},
            {"id": "sig", "type": "outlier_handler", "params": {"columns": ["so_xe"], "method": "detect_3sigma", "sigma_k": 3.0}},
            {"id": "rem", "type": "outlier_handler", "params": {"columns": ["so_xe"], "method": "remove_3sigma", "sigma_k": 3.0}},
        ],
        "edges": [
            {"id": "e1", "source": "src", "target": "ds"},
            {"id": "e2", "source": "src", "target": "sig"},
            {"id": "e3", "source": "sig", "target": "rem"},
        ],
    }
    dx_res = client.post("/api/execute", json=dx_graph).json()["nodes"]
    for nid in ("src", "ds", "sig", "rem"):
        assert dx_res[nid]["status"] == "ok", f"Dem_xe node {nid} failed: {dx_res[nid]}"
    assert dx_res["sig"]["ui"]["outlier_details"][0]["count"] >= 2
    assert dx_res["rem"]["ui"]["after_rows"] < dx_res["rem"]["ui"]["before_rows"]
    _exec_notebook_cells(client.post("/api/export-ipynb", json=dx_graph).json()["notebook"])

    # Contradiction test for desc_stats (Mean < Median yet Skewness > 0)
    contra_txt = io.BytesIO(b"val\n0\n9\n10\n10\n10\n10\n10\n10\n10\n10\n10\n10\n10\n10\n10\n10\n25\n")
    up_c = client.post("/api/upload", files={"file": ("contra_test.txt", contra_txt, "text/plain")})
    assert up_c.status_code == 200
    c_name = up_c.json()["upload_filename"]
    c_res = client.post(
        "/api/execute",
        json={
            "nodes": [
                {"id": "u", "type": "data_source", "params": {"source_type": "upload", "upload_filename": c_name}},
                {"id": "d", "type": "desc_stats", "params": {"columns": ["val"]}},
            ],
            "edges": [{"id": "e1", "source": "u", "target": "d"}],
        },
    ).json()["nodes"]
    (STUDIO_ROOT / "uploads" / c_name).unlink(missing_ok=True)
    assert c_res["d"]["status"] == "ok" and len(c_res["d"]["ui"]["skew_analyses"]) == 1

    # 10. Verify PCA Scree + t-SNE + Classifier Eval (KNN + X_new)
    ch5_graph = {
        "nodes": [
            {"id": "src", "type": "data_source", "params": {"source_type": "sample", "sample_id": "iris", "auto_strip_empty": True}},
            {"id": "scree", "type": "dim_reduction", "params": {"algorithm": "pca_scree", "variance_threshold": 0.95, "color_col": "species"}},
            {"id": "tsne", "type": "dim_reduction", "params": {"algorithm": "tsne", "n_components": 2, "perplexity": 20, "color_col": "species"}},
            {"id": "knn", "type": "classifier_eval", "params": {"model_type": "knn", "target_col": "species", "k_neighbors": 5, "new_sample": "6.4, 3.2, 5.3, 2.3"}},
        ],
        "edges": [
            {"id": "e1", "source": "src", "target": "scree"},
            {"id": "e2", "source": "src", "target": "tsne"},
            {"id": "e3", "source": "src", "target": "knn"},
        ],
    }
    ch5_res = client.post("/api/execute", json=ch5_graph).json()["nodes"]
    for nid in ("src", "scree", "tsne", "knn"):
        assert ch5_res[nid]["status"] == "ok", f"Ch5 node {nid} failed: {ch5_res[nid]}"
    assert ch5_res["scree"]["ui"]["k_opt"] == 2
    assert ch5_res["knn"]["ui"]["predicted_label"] is not None
    _exec_notebook_cells(client.post("/api/export-ipynb", json=ch5_graph).json()["notebook"])

    # 11. Verify Column Fit Stats, Violin+Strip, Ridgeline (normal & fallback), Multi-Boxplot default filter, Closed Radar Plotly
    fit_graph = {
        "nodes": [
            {"id": "src", "type": "data_source", "params": {"source_type": "sample", "sample_id": "population"}},
            {"id": "vstrip", "type": "dist_chart", "params": {"chart_type": "violin_strip", "x_col": "life_expectancy", "group_col": "country"}},
            {"id": "ridge", "type": "dist_chart", "params": {"chart_type": "ridgeline", "x_col": "life_expectancy", "group_col": "country"}},
            {"id": "mbox_auto", "type": "dist_chart", "params": {"chart_type": "multi_boxplot", "x_col": "population", "multi_cols": []}},
            {"id": "radar_p", "type": "trend_chart", "params": {"chart_type": "radar_plotly", "group_col": "country", "y_cols": ["population", "income", "life_expectancy"]}},
        ],
        "edges": [
            {"id": "e1", "source": "src", "target": "vstrip"},
            {"id": "e2", "source": "src", "target": "ridge"},
            {"id": "e3", "source": "src", "target": "mbox_auto"},
            {"id": "e4", "source": "src", "target": "radar_p"},
        ],
    }
    fit_res = client.post("/api/execute", json=fit_graph).json()["nodes"]
    for nid in ("src", "vstrip", "ridge", "mbox_auto", "radar_p"):
        assert fit_res[nid]["status"] == "ok", f"Fit/Dist node {nid} failed: {fit_res[nid]}"
    pop_cols = {c["name"]: c for c in fit_res["src"]["column_profiles"]}
    assert pop_cols["life_expectancy"]["n_valid"] == 80
    assert pop_cols["life_expectancy"]["skew"] is not None
    assert "outlier_count" in pop_cols["life_expectancy"] and "is_multimodal" in pop_cols["life_expectancy"]
    assert fit_res["mbox_auto"]["subtitle"] == "multi_boxplot: 3 cột"
    assert "cols = ['population', 'income', 'life_expectancy']" in fit_res["mbox_auto"]["cell_preview"]["code"]
    r_trace = fit_res["radar_p"]["ui"]["plotly_json"]["data"][0]
    assert len(r_trace["r"]) == 4 and r_trace["r"][0] == r_trace["r"][-1] and r_trace["theta"][0] == r_trace["theta"][-1]
    _exec_notebook_cells(client.post("/api/export-ipynb", json=fit_graph).json()["notebook"])

    # Ridgeline fallback when dataset has no categorical column (dem_xe)
    rfb_graph = {
        "nodes": [
            {"id": "src", "type": "data_source", "params": {"source_type": "sample", "sample_id": "dem_xe"}},
            {"id": "rfb", "type": "dist_chart", "params": {"chart_type": "ridgeline", "x_col": "so_xe"}},
        ],
        "edges": [{"id": "e1", "source": "src", "target": "rfb"}],
    }
    rfb_res = client.post("/api/execute", json=rfb_graph).json()["nodes"]
    assert rfb_res["rfb"]["status"] == "ok" and any("Ridgeline" in w for w in rfb_res["rfb"]["warnings"])
    _exec_notebook_cells(client.post("/api/export-ipynb", json=rfb_graph).json()["notebook"])

    # 12. Verify Nhóm 1–6 Complete Taxonomy: Composition (Nested pies, Marimekko), Trend (Spiral, Slopegraph), Relationship (Scatterplot matrix), Geospatial (Bubble map, Choropleth)
    tax_graph = {
        "nodes": [
            {"id": "src", "type": "data_source", "params": {"source_type": "sample", "sample_id": "titanic"}},
            {"id": "npie", "type": "composition_chart", "params": {"chart_type": "nested_pies", "cat_col": "pclass", "subcat_col": "survived"}},
            {"id": "meko", "type": "composition_chart", "params": {"chart_type": "marimekko", "cat_col": "pclass", "subcat_col": "sex"}},
            {"id": "smat", "type": "corr_chart", "params": {"chart_type": "scatter_matrix", "corr_cols": ["age", "fare", "sibsp"], "hue_col": "survived"}},
            {"id": "pop", "type": "data_source", "params": {"source_type": "sample", "sample_id": "population"}},
            {"id": "spr", "type": "trend_chart", "params": {"chart_type": "spiral", "x_col": "year", "y_cols": ["life_expectancy"]}},
            {"id": "slp", "type": "trend_chart", "params": {"chart_type": "slopegraph", "x_col": "year", "group_col": "country", "y_cols": ["life_expectancy"]}},
            {"id": "wg", "type": "data_source", "params": {"source_type": "sample", "sample_id": "world_geo"}},
            {"id": "choro", "type": "geo_chart", "params": {"chart_type": "choropleth", "location_col": "country", "val_col": "gdp_per_capita", "agg_func": "mean"}},
            {"id": "bmap", "type": "geo_chart", "params": {"chart_type": "bubble_map", "location_col": "country", "size_col": "population_m", "color_col": "life_expectancy", "lat_col": "lat", "lon_col": "lon"}},
            {"id": "pop_choro", "type": "geo_chart", "params": {"chart_type": "choropleth", "location_col": "country", "val_col": "income", "agg_func": "mean"}},
        ],
        "edges": [
            {"id": "e1", "source": "src", "target": "npie"},
            {"id": "e2", "source": "src", "target": "meko"},
            {"id": "e3", "source": "src", "target": "smat"},
            {"id": "e4", "source": "pop", "target": "spr"},
            {"id": "e5", "source": "pop", "target": "slp"},
            {"id": "e6", "source": "pop", "target": "pop_choro"},
            {"id": "e7", "source": "wg", "target": "choro"},
            {"id": "e8", "source": "wg", "target": "bmap"},
        ],
    }
    tax_res = client.post("/api/execute", json=tax_graph).json()["nodes"]
    for nid in ("npie", "meko", "smat", "spr", "slp", "choro", "bmap", "pop_choro"):
        assert tax_res[nid]["status"] == "ok", f"Taxonomy node {nid} failed: {tax_res[nid]}"
        assert tax_res[nid]["ui"]["image_base64"], f"Missing image for {nid}"
    assert "Scatterplot matrix" in tax_res["smat"]["subtitle"]
    assert "Marimekko" in tax_res["meko"]["subtitle"]
    assert "Choropleth" in tax_res["choro"]["subtitle"]
    assert "Bubble map" in tax_res["bmap"]["subtitle"]
    _exec_notebook_cells(client.post("/api/export-ipynb", json=tax_graph).json()["notebook"])

    # 13. Verify Line auto-grouping/aggregation, Amount val_col+agg_func, Corr normalize_axes & bubble/jitter fixes
    audit_graph = {
        "nodes": [
            {"id": "pop", "type": "data_source", "params": {"source_type": "sample", "sample_id": "population"}},
            {"id": "line_auto", "type": "trend_chart", "params": {"chart_type": "line"}},
            {"id": "line_agg", "type": "trend_chart", "params": {"chart_type": "line", "x_col": "year", "group_col": "__none__", "y_cols": ["population"], "agg_func": "sum"}},
            {"id": "area_grp", "type": "trend_chart", "params": {"chart_type": "area_stacked", "x_col": "year", "group_col": "country", "y_cols": ["population"]}},
            {"id": "pcoord_norm", "type": "corr_chart", "params": {"chart_type": "parallel_coords", "corr_cols": ["population", "income", "life_expectancy"], "hue_col": "country", "normalize_axes": True}},
            {"id": "ins", "type": "data_source", "params": {"source_type": "sample", "sample_id": "insurance"}},
            {"id": "gbar_val", "type": "amount_chart", "params": {"chart_type": "grouped_bar", "cat_col": "region", "subcat_col": "smoker", "val_col": "charges", "agg_func": "mean"}},
            {"id": "fbar_val", "type": "amount_chart", "params": {"chart_type": "bar_v", "cat_col": "region", "facet_col": "sex", "val_col": "charges", "agg_func": "mean"}},
            {"id": "bub_auto", "type": "corr_chart", "params": {"chart_type": "bubble", "x_col": "age", "y_col": "charges", "size_col": "", "jitter": 0.08}},
            {"id": "scat_jit", "type": "corr_chart", "params": {"chart_type": "scatter", "x_col": "children", "y_col": "charges", "jitter": 0.1}},
        ],
        "edges": [
            {"id": "e1", "source": "pop", "target": "line_auto"},
            {"id": "e2", "source": "pop", "target": "line_agg"},
            {"id": "e3", "source": "pop", "target": "area_grp"},
            {"id": "e4", "source": "pop", "target": "pcoord_norm"},
            {"id": "e5", "source": "ins", "target": "gbar_val"},
            {"id": "e6", "source": "ins", "target": "fbar_val"},
            {"id": "e7", "source": "ins", "target": "bub_auto"},
            {"id": "e8", "source": "ins", "target": "scat_jit"},
        ],
    }
    audit_res = client.post("/api/execute", json=audit_graph).json()["nodes"]
    for nid in ("line_auto", "line_agg", "area_grp", "pcoord_norm", "gbar_val", "fbar_val", "bub_auto", "scat_jit"):
        assert audit_res[nid]["status"] == "ok", f"Audit node {nid} failed: {audit_res[nid]}"
    assert audit_res["line_auto"]["resolved_params"]["x_col"] == "year"
    assert audit_res["line_auto"]["resolved_params"]["group_col"] == "country"
    assert audit_res["line_auto"]["resolved_params"]["y_cols"] == ["population"]
    assert audit_res["line_agg"]["resolved_params"]["group_col"] == ""
    assert "gộp theo SUM" in audit_res["line_agg"]["ui"]["extra_note"]
    assert "pivot_table" in audit_res["gbar_val"]["cell_preview"]["code"]
    assert audit_res["bub_auto"]["resolved_params"]["size_col"] in ("bmi", "children")
    _exec_notebook_cells(client.post("/api/export-ipynb", json=audit_graph).json()["notebook"])

    # 14. Verify error_viz widget (6 error types x table / chart / both modes & notebook export)
    err_graph = {
        "nodes": [
            {"id": "tit", "type": "data_source", "params": {"source_type": "sample", "sample_id": "titanic"}},
            {"id": "ev_over_both", "type": "error_viz", "params": {"error_type": "overview", "output_mode": "both"}},
            {"id": "ev_miss_tbl", "type": "error_viz", "params": {"error_type": "missing", "output_mode": "table"}},
            {"id": "ev_miss_cht", "type": "error_viz", "params": {"error_type": "missing", "output_mode": "chart"}},
            {"id": "ev_out_box", "type": "error_viz", "params": {"error_type": "outliers", "output_mode": "both", "outlier_rule": "iqr", "outlier_chart_style": "boxplot", "columns": ["age", "fare"]}},
            {"id": "ev_imb_both", "type": "error_viz", "params": {"error_type": "imbalance", "output_mode": "both", "target_col": "survived"}},
            {"id": "ev_skw_cht", "type": "error_viz", "params": {"error_type": "skewness", "output_mode": "chart", "columns": ["fare", "age"]}},
            {"id": "ir", "type": "data_source", "params": {"source_type": "sample", "sample_id": "iris", "auto_strip_empty": False}},
            {"id": "ev_dup_both", "type": "error_viz", "params": {"error_type": "duplicates", "output_mode": "both"}},
            {"id": "dx", "type": "data_source", "params": {"source_type": "sample", "sample_id": "dem_xe", "sep_mode": "whitespace", "has_header": False, "col_names": "so_xe"}},
            {"id": "ev_out_3s", "type": "error_viz", "params": {"error_type": "outliers", "output_mode": "both", "outlier_rule": "3sigma", "outlier_chart_style": "scatter", "columns": ["so_xe"]}},
        ],
        "edges": [
            {"id": "e1", "source": "tit", "target": "ev_over_both"},
            {"id": "e2", "source": "tit", "target": "ev_miss_tbl"},
            {"id": "e3", "source": "tit", "target": "ev_miss_cht"},
            {"id": "e4", "source": "tit", "target": "ev_out_box"},
            {"id": "e5", "source": "tit", "target": "ev_imb_both"},
            {"id": "e6", "source": "tit", "target": "ev_skw_cht"},
            {"id": "e7", "source": "ir", "target": "ev_dup_both"},
            {"id": "e8", "source": "dx", "target": "ev_out_3s"},
        ],
    }
    err_res = client.post("/api/execute", json=err_graph).json()["nodes"]
    for nid in ("ev_over_both", "ev_miss_tbl", "ev_miss_cht", "ev_out_box", "ev_imb_both", "ev_skw_cht", "ev_dup_both", "ev_out_3s"):
        assert err_res[nid]["status"] == "ok", f"ErrorViz node {nid} failed: {err_res[nid]}"
    assert err_res["ev_miss_tbl"]["ui"]["table"] is not None
    assert err_res["ev_miss_tbl"]["ui"]["image_base64"] is None
    assert "plt." not in err_res["ev_miss_tbl"]["cell_preview"]["code"]
    assert err_res["ev_miss_cht"]["ui"]["table"] is None
    assert err_res["ev_miss_cht"]["ui"]["image_base64"] is not None
    assert err_res["ev_skw_cht"]["ui"]["table"] is None and err_res["ev_skw_cht"]["ui"]["image_base64"]
    assert err_res["ev_over_both"]["ui"]["table"] and err_res["ev_over_both"]["ui"]["image_base64"]
    assert err_res["ev_dup_both"]["ui"]["extra_table"] is not None
    assert "3-Sigma" in err_res["ev_out_3s"]["subtitle"]
    err_nb_resp = client.post("/api/export-ipynb", json={**err_graph, "include_outputs": True}).json()
    _exec_notebook_cells(err_nb_resp["notebook"])

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
