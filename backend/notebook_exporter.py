from __future__ import annotations

import json
import uuid
from typing import Any

from .executor import OKABE_ITO, execute_pipeline

IMPORT_LINES = {
    "np": "import numpy as np",
    "pd": "import pandas as pd",
    "plt": "import matplotlib.pyplot as plt",
    "sbn": "import seaborn as sbn",
    "px": "import plotly.express as px",
    "go": "import plotly.graph_objects as go",
    "stats": "from scipy import stats",
    "hierarchy": "from scipy.cluster import hierarchy",
    "StandardScaler": "from sklearn.preprocessing import StandardScaler",
    "MinMaxScaler": "from sklearn.preprocessing import MinMaxScaler",
    "LabelEncoder": "from sklearn.preprocessing import LabelEncoder",
    "train_test_split": "from sklearn.model_selection import train_test_split",
    "SelectKBest": "from sklearn.feature_selection import SelectKBest, RFE, f_classif, f_regression, chi2, mutual_info_classif, mutual_info_regression",
    "KMeans": "from sklearn.cluster import KMeans",
    "AgglomerativeClustering": "from sklearn.cluster import AgglomerativeClustering",
    "silhouette": "from sklearn.metrics import silhouette_samples, silhouette_score",
    "cls_metrics": "from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay",
    "LogisticRegression": "from sklearn.linear_model import LogisticRegression",
    "KNeighborsClassifier": "from sklearn.neighbors import KNeighborsClassifier",
    "RandomForest": "from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor",
    "PCA": "from sklearn.decomposition import PCA",
    "TruncatedSVD": "from sklearn.decomposition import TruncatedSVD",
    "LinearDiscriminantAnalysis": "from sklearn.discriminant_analysis import LinearDiscriminantAnalysis",
    "TSNE": "from sklearn.manifold import TSNE",
    "umap": "import umap",
}

IMPORT_ORDER = [
    "np",
    "pd",
    "plt",
    "sbn",
    "px",
    "go",
    "stats",
    "hierarchy",
    "StandardScaler",
    "MinMaxScaler",
    "LabelEncoder",
    "train_test_split",
    "SelectKBest",
    "KMeans",
    "AgglomerativeClustering",
    "silhouette",
    "cls_metrics",
    "LogisticRegression",
    "KNeighborsClassifier",
    "RandomForest",
    "PCA",
    "TruncatedSVD",
    "LinearDiscriminantAnalysis",
    "TSNE",
    "umap",
]


def _make_markdown_cell(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:12],
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()[:-1]] + ([text.splitlines()[-1]] if text.splitlines() else []),
    }


def _make_code_cell(code: str, outputs: list[dict[str, Any]] | None = None, exec_count: int | None = None) -> dict[str, Any]:
    lines = code.splitlines()
    source = [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else [])
    return {
        "cell_type": "code",
        "id": uuid.uuid4().hex[:12],
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs or [],
        "source": source,
    }


def _build_cell_outputs(node_res: dict[str, Any]) -> list[dict[str, Any]]:
    ui = node_res.get("ui") or {}
    outputs: list[dict[str, Any]] = []

    if ui.get("render_mode") == "image" or ui.get("image_base64"):
        img_b64 = ui.get("image_base64")
        if img_b64:
            outputs.append(
                {
                    "output_type": "display_data",
                    "data": {
                        "image/png": img_b64,
                        "text/plain": ["<Figure>"],
                    },
                    "metadata": {},
                }
            )

    if ui.get("kind") == "data_overview":
        prev = ui.get("preview") or {}
        outputs.append(
            {
                "output_type": "stream",
                "name": "stdout",
                "text": [f"Kích thước: ({prev.get('total_rows')}, {prev.get('total_cols')})\n"],
            }
        )
    elif ui.get("kind") == "table_transform":
        outputs.append(
            {
                "output_type": "stream",
                "name": "stdout",
                "text": [
                    f"Kích thước: {tuple(ui.get('after_shape', []))} | Missing còn lại: {ui.get('after_missing', 0)}\n"
                ],
            }
        )
    elif ui.get("kind") == "audit_report":
        st = ui.get("stats") or {}
        outputs.append(
            {
                "output_type": "stream",
                "name": "stdout",
                "text": [
                    f"Tổng quan: {st.get('n_rows')} dòng × {st.get('n_cols')} cột | "
                    f"Missing cells: {st.get('missing_cells')} | Duplicate rows: {st.get('duplicate_rows')}\n"
                ],
            }
        )
    elif ui.get("kind") == "filter_compute_result":
        qc = ui.get("quick_calc") or {}
        msg = f"Kích thước sau lọc/tính: {tuple(ui.get('after_shape', []))}\n"
        if qc.get("summary"):
            msg += f"{qc['summary']}\n"
        outputs.append({"output_type": "stream", "name": "stdout", "text": [msg]})
    elif ui.get("kind") == "desc_stats_result":
        analyses = ui.get("skew_analyses") or []
        lines = [
            f"{a['col']}: Mean={a['mean']}, Median={a['median']}, Skew={a['skew']} -> {a['skew_conclusion']}\n"
            for a in analyses[:5]
        ]
        if lines:
            outputs.append({"output_type": "stream", "name": "stdout", "text": lines})
    elif ui.get("kind") == "error_viz_result":
        kpis = ui.get("kpis") or []
        summary_note = ui.get("summary_note") or ""
        parts = [f"{k['label']}: {k['value']}" for k in kpis]
        if summary_note:
            parts.append(summary_note)
        if parts:
            outputs.append({"output_type": "stream", "name": "stdout", "text": [" | ".join(parts) + "\n"]})
    elif ui.get("kind") == "classifier_eval_result":
        msg = f"Accuracy: {ui.get('accuracy')}\n"
        if ui.get("predicted_label") is not None:
            msg += f"Dự đoán mẫu mới: {ui['predicted_label']}\n"
        outputs.append({"output_type": "stream", "name": "stdout", "text": [msg]})
    return outputs


def compile_notebook(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    include_outputs: bool = False,
    notebook_title: str = "Phân tích & Trực quan hóa Dữ liệu (BDTQDL Studio)",
) -> dict[str, Any]:
    exec_result = execute_pipeline(nodes, edges)
    node_map = {n["id"]: n for n in nodes}

    active_steps: list[tuple[str, dict[str, Any]]] = []
    all_imports: set[str] = set()
    needs_okabe = False

    for nid in exec_result["order"]:
        res = exec_result["nodes"].get(nid)
        if not res or res.get("status") != "ok":
            continue
        cp = res.get("cell_preview") or {}
        code = (cp.get("code") or "").strip()
        if not code:
            continue
        active_steps.append((nid, res))
        all_imports.update(cp.get("imports") or [])
        if cp.get("needs_okabe_ito"):
            needs_okabe = True

    cells: list[dict[str, Any]] = []
    cells.append(
        _make_markdown_cell(
            f"# {notebook_title}\n\n"
            f"> Notebook được tạo tự động bởi **BDTQDL Studio** — mỗi khối trên sơ đồ tương ứng 1 cell gọn sạch, không code thừa."
        )
    )

    # Cell 0: consolidated minimal imports
    import_lines = [IMPORT_LINES[k] for k in IMPORT_ORDER if k in all_imports and k in IMPORT_LINES]
    if needs_okabe:
        import_lines.append("")
        import_lines.append("# Bảng màu thân thiện mù màu Okabe & Ito (Chương 3)")
        import_lines.append(f"OKABE_ITO = {json.dumps(OKABE_ITO)}")
    if import_lines:
        cells.append(_make_code_cell("\n".join(import_lines), exec_count=1 if include_outputs else None))

    exec_idx = 2
    for nid, res in active_steps:
        cp = res["cell_preview"]
        md = cp.get("markdown", "").strip()
        if md:
            cells.append(_make_markdown_cell(md))
        outputs = _build_cell_outputs(res) if include_outputs else []
        cells.append(
            _make_code_cell(
                cp["code"],
                outputs=outputs,
                exec_count=exec_idx if include_outputs else None,
            )
        )
        exec_idx += 1

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "cells": cells,
    }

    return {
        "notebook": notebook,
        "active_node_count": len(active_steps),
        "skipped_node_count": len(nodes) - len(active_steps),
    }
