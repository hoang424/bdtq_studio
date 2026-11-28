from __future__ import annotations

import io
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient
import matplotlib.pyplot as plt
import plotly.graph_objects as go

STUDIO_ROOT = Path(__file__).resolve().parents[1]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from backend.main import app


def _exec_notebook_cells(nb: dict) -> None:
    ns: dict = {}
    orig_plt_show = plt.show
    orig_go_show = go.Figure.show
    plt.show = lambda *args, **kwargs: None
    go.Figure.show = lambda self, *args, **kwargs: None
    try:
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            code = "".join(cell["source"])
            exec(compile(code, f"<nb_cell_{idx}>", "exec"), ns)
    finally:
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
    assert len(samples) == 4 and all(s["exists"] for s in samples)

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

    # 6. Verify Upload endpoint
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
    # Cleanup test upload
    (STUDIO_ROOT / "uploads" / up_name).unlink(missing_ok=True)

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
