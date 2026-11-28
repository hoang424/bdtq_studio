from __future__ import annotations

from pathlib import Path
from typing import Any
import re
import numpy as np
import pandas as pd

STUDIO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA_DIR = STUDIO_ROOT / "sample_data"
UPLOADS_DIR = STUDIO_ROOT / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_DATASETS: dict[str, dict[str, Any]] = {
    "titanic": {
        "id": "titanic",
        "name": "Titanic.csv",
        "path": SAMPLE_DATA_DIR / "Titanic.csv",
        "default_target": "survived",
        "description": "Dữ liệu hành khách Titanic (891 dòng, 16 cột) — giàu lỗi thực tế để thực hành EDA & trực quan Ch2–Ch4.",
        "chapter_hint": "Ch2–Ch4",
    },
    "iris": {
        "id": "iris",
        "name": "Iris.csv",
        "path": SAMPLE_DATA_DIR / "Iris.csv",
        "default_target": "species",
        "description": "Dữ liệu hoa Iris (150 dòng) — kèm 4 cột Unnamed rỗng ở cuối file để thử nghiệm Bắt bệnh dữ liệu.",
        "chapter_hint": "Ch1–Ch3",
    },
    "iq": {
        "id": "iq",
        "name": "IQ.csv",
        "path": SAMPLE_DATA_DIR / "IQ.csv",
        "default_target": "IQ",
        "description": "Điểm thành phần & chỉ số IQ (20 dòng, 7 cột) — phù hợp kiểm tra tương quan & Heatmap.",
        "chapter_hint": "Ch2",
    },
    "classification_12f": {
        "id": "classification_12f",
        "name": "Classification_12f_C.csv",
        "path": SAMPLE_DATA_DIR / "Classification_12f_C.csv",
        "default_target": "Class",
        "description": "Dữ liệu không gian 12 chiều & 6 lớp (1000 dòng) — chuẩn thực hành Giảm chiều PCA, SVD, UMAP, LDA.",
        "chapter_hint": "Ch5",
    },
}

SCALE_LABELS = {
    "empty": "Rỗng (Empty)",
    "id_index": "Chỉ số / ID",
    "nominal": "Định danh (Nominal)",
    "ordinal": "Thứ hạng (Ordinal)",
    "numerical_discrete": "Định lượng rời rạc",
    "numerical_continuous": "Định lượng liên tục",
    "datetime": "Thời gian (Datetime)",
}


def list_sample_datasets() -> list[dict[str, Any]]:
    items = []
    for item in SAMPLE_DATASETS.values():
        p: Path = item["path"]
        items.append(
            {
                "id": item["id"],
                "name": item["name"],
                "exists": p.exists(),
                "default_target": item["default_target"],
                "description": item["description"],
                "chapter_hint": item["chapter_hint"],
            }
        )
    return items


def sanitize_filename(filename: str) -> str:
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._\-\u00C0-\u1EF9 ]+", "_", base).strip()
    return cleaned or "uploaded_data.csv"


def resolve_data_source(params: dict[str, Any]) -> tuple[Path, str, str | None]:
    source_type = params.get("source_type", "sample")
    if source_type == "upload":
        fname = sanitize_filename(str(params.get("upload_filename", "")))
        path = UPLOADS_DIR / fname
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file đã tải lên: {fname}")
        return path, fname, None

    sample_id = str(params.get("sample_id", "titanic"))
    if sample_id not in SAMPLE_DATASETS:
        sample_id = "titanic"
    meta = SAMPLE_DATASETS[sample_id]
    path = Path(meta["path"])
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu mẫu: {path}")
    return path, meta["name"], meta.get("default_target")


def read_tabular_file(path: Path, auto_strip_empty: bool = False) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif suffix == ".tsv":
        df = pd.read_csv(path, sep="\t")
    else:
        df = pd.read_csv(path)

    if auto_strip_empty:
        empty_unnamed = [
            c
            for c in df.columns
            if str(c).startswith("Unnamed:") and df[c].isna().all()
        ]
        if empty_unnamed:
            df = df.drop(columns=empty_unnamed)
    return df


def _is_categorical_series(s: pd.Series) -> bool:
    return (
        pd.api.types.is_bool_dtype(s)
        or pd.api.types.is_string_dtype(s)
        or isinstance(s.dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(s)
    )


def _looks_ordinal_name(col_name: str, non_null: pd.Series) -> bool:
    low = col_name.lower()
    if any(k in low for k in ("pclass", "class", "grade", "level", "rank", "tier", "rating")):
        if pd.api.types.is_numeric_dtype(non_null) or non_null.nunique() <= 8:
            return True
    vals = {str(v).strip().lower() for v in non_null.unique()[:12]}
    ordinal_sets = [
        {"first", "second", "third"},
        {"low", "medium", "high"},
        {"small", "medium", "large"},
    ]
    return any(vals and vals.issubset(oset) for oset in ordinal_sets)


def infer_column_profiles(
    df: pd.DataFrame,
    target_col: str | None = None,
    scale_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    overrides = scale_overrides or {}
    n_rows = len(df)
    columns_info: list[dict[str, Any]] = []

    for col in df.columns:
        col_str = str(col)
        s = df[col]
        n_missing = int(s.isna().sum())
        missing_pct = round((n_missing / n_rows * 100.0), 2) if n_rows else 0.0
        non_null = s.dropna()
        n_unique = int(non_null.nunique())

        inferred_scale = "nominal"
        quantitative_subtype = None

        if n_rows == 0 or n_missing == n_rows:
            inferred_scale = "empty"
        elif pd.api.types.is_datetime64_any_dtype(s):
            inferred_scale = "datetime"
        elif pd.api.types.is_bool_dtype(s):
            inferred_scale = "nominal"
        elif pd.api.types.is_numeric_dtype(s):
            is_int = pd.api.types.is_integer_dtype(s)
            is_whole_float = (
                pd.api.types.is_float_dtype(s)
                and len(non_null) > 0
                and bool(np.all(np.isclose(non_null.to_numpy(dtype=float) % 1.0, 0.0)))
            )
            is_id_name = col_str.startswith("Unnamed:") or col_str.lower() in {"id", "index", "stt"}
            if (is_int or is_whole_float) and n_unique == n_rows and n_rows >= 20 and (is_id_name or non_null.is_monotonic_increasing):
                inferred_scale = "id_index"
            elif (is_int or is_whole_float) and n_unique <= 10 and (
                col_str == target_col
                or col_str.lower() in {"survived", "pclass", "class", "sex", "gender", "label", "target", "status"}
                or set(non_null.unique()).issubset({0, 1})
            ):
                inferred_scale = "ordinal" if _looks_ordinal_name(col_str, non_null) else "nominal"
            elif is_int or is_whole_float:
                if n_unique <= 25:
                    inferred_scale = "numerical_discrete"
                else:
                    inferred_scale = "numerical_continuous"
                quantitative_subtype = "ratio" if float(non_null.min()) >= 0 else "interval"
            else:
                inferred_scale = "numerical_continuous"
                quantitative_subtype = "ratio" if float(non_null.min()) >= 0 else "interval"
        elif _is_categorical_series(s):
            if col_str.lower() in {"id", "passengerid", "name", "ticket"} and n_unique >= max(20, int(0.95 * len(non_null))):
                inferred_scale = "id_index"
            elif _looks_ordinal_name(col_str, non_null):
                inferred_scale = "ordinal"
            else:
                inferred_scale = "nominal"

        scale = overrides.get(col_str, inferred_scale)
        if scale not in SCALE_LABELS:
            scale = inferred_scale

        if scale in ("numerical_continuous", "numerical_discrete") and quantitative_subtype is None and pd.api.types.is_numeric_dtype(s) and len(non_null) > 0:
            quantitative_subtype = "ratio" if float(non_null.min()) >= 0 else "interval"

        sample_vals = [str(v) for v in non_null.head(3).tolist()]
        role = "target" if target_col and col_str == target_col else ("ignore" if scale in ("empty", "id_index") else "feature")

        columns_info.append(
            {
                "name": col_str,
                "dtype": str(s.dtype),
                "scale": scale,
                "scale_label": SCALE_LABELS.get(scale, scale),
                "quantitative_subtype": quantitative_subtype,
                "role": role,
                "n_missing": n_missing,
                "missing_pct": missing_pct,
                "n_unique": n_unique,
                "sample_values": sample_vals,
            }
        )

    valid_target = target_col if target_col in [c["name"] for c in columns_info] else None
    return {
        "n_rows": int(n_rows),
        "n_cols": int(df.shape[1]),
        "target_col": valid_target,
        "columns": columns_info,
    }


def get_columns_by_role_and_scale(profile: dict[str, Any]) -> dict[str, list[str]]:
    cols = profile.get("columns", [])
    target = profile.get("target_col")
    numeric_all = [
        c["name"]
        for c in cols
        if c["scale"] in ("numerical_continuous", "numerical_discrete")
    ]
    numeric_features = [c for c in numeric_all if c != target]
    categorical_all = [
        c["name"]
        for c in cols
        if c["scale"] in ("nominal", "ordinal")
    ]
    categorical_features = [c for c in categorical_all if c != target]
    empty_cols = [c["name"] for c in cols if c["scale"] == "empty"]
    id_cols = [c["name"] for c in cols if c["scale"] == "id_index"]
    usable_cols = [c["name"] for c in cols if c["scale"] != "empty"]
    return {
        "numeric_all": numeric_all,
        "numeric_features": numeric_features,
        "categorical_all": categorical_all,
        "categorical_features": categorical_features,
        "empty_cols": empty_cols,
        "id_cols": id_cols,
        "usable_cols": usable_cols,
    }
