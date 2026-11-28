from __future__ import annotations

from pathlib import Path
from typing import Any
import json

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import plotly
from pydantic import BaseModel

from .datasets import UPLOADS_DIR, list_sample_datasets, sanitize_filename
from .executor import execute_pipeline
from .notebook_exporter import compile_notebook

STUDIO_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = STUDIO_ROOT / "frontend"

app = FastAPI(title="BDTQDL Studio API", version="1.0.0")


class WorkflowPayload(BaseModel):
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    target_node_id: str | None = None


class ExportPayload(BaseModel):
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    include_outputs: bool = False
    notebook_title: str = "Phân tích & Trực quan hóa Dữ liệu (BDTQDL Studio)"


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/vendor/plotly.min.js")
async def serve_plotly_js() -> FileResponse:
    js_path = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"
    if not js_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy plotly.min.js trong môi trường Python.")
    return FileResponse(js_path, media_type="application/javascript")


@app.get("/api/samples")
async def api_samples() -> dict[str, Any]:
    return {"samples": list_sample_datasets()}


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Tên file không hợp lệ.")
    safe_name = sanitize_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in (".csv", ".tsv", ".txt", ".xlsx", ".xls"):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ định dạng .csv, .tsv, .txt, .xlsx hoặc .xls.")
    dest = UPLOADS_DIR / safe_name
    content = await file.read()
    dest.write_bytes(content)
    return {"upload_filename": safe_name, "size_bytes": len(content)}


@app.post("/api/execute")
async def api_execute(payload: WorkflowPayload) -> dict[str, Any]:
    return execute_pipeline(payload.nodes, payload.edges, payload.target_node_id)


@app.post("/api/export-ipynb")
async def api_export_ipynb(payload: ExportPayload) -> JSONResponse:
    compiled = compile_notebook(
        payload.nodes,
        payload.edges,
        include_outputs=payload.include_outputs,
        notebook_title=payload.notebook_title,
    )
    return JSONResponse(content=compiled)


app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
