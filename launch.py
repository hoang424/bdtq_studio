from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import webbrowser

CORE_PACKAGES: list[tuple[tuple[str, ...], str]] = [
    (("fastapi",), "fastapi>=0.110.0"),
    (("uvicorn",), "uvicorn>=0.29.0"),
    (("multipart", "python_multipart"), "python-multipart>=0.0.9"),
    (("pandas",), "pandas>=2.0.0"),
    (("numpy",), "numpy>=1.24.0"),
    (("openpyxl",), "openpyxl>=3.1.0"),
    (("xlrd",), "xlrd>=2.0.1"),
    (("plotly",), "plotly>=5.20.0"),
    (("matplotlib",), "matplotlib>=3.8.0"),
    (("seaborn",), "seaborn>=0.13.0"),
    (("sklearn",), "scikit-learn>=1.3.0"),
    (("scipy",), "scipy>=1.11.0"),
]

OPTIONAL_PACKAGES: list[tuple[tuple[str, ...], str]] = [
    (("umap",), "umap-learn>=0.5.5"),
]


def _is_installed(import_names: tuple[str, ...]) -> bool:
    return any(importlib.util.find_spec(name) is not None for name in import_names)


def _pip_install(specs: list[str]) -> bool:
    cmd = [sys.executable, "-m", "pip", "install", *specs]
    if subprocess.call(cmd) == 0:
        return True
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    if not in_venv:
        if subprocess.call([sys.executable, "-m", "pip", "install", "--user", *specs]) == 0:
            return True
    return False


def _open_browser_delayed(url: str, delay_seconds: float = 2.0) -> None:
    time.sleep(delay_seconds)
    webbrowser.open(url)


def main() -> int:
    os.chdir(Path(__file__).resolve().parent)

    missing_core = [spec for names, spec in CORE_PACKAGES if not _is_installed(names)]
    if missing_core:
        print(f"[BDTQDL Studio] Thieu {len(missing_core)} goi bat buoc: {', '.join(missing_core)}")
        print("[BDTQDL Studio] Dang cai dat tu dong cac goi con thieu...")
        if not _pip_install(missing_core):
            print("[BDTQDL Studio] Loi khi cai dat thu vien bat buoc. Hay kiem tra mang hoac phien ban Python.")
            return 1

    missing_opt = [spec for names, spec in OPTIONAL_PACKAGES if not _is_installed(names)]
    if missing_opt:
        print(f"[BDTQDL Studio] Dang cai goi tuy chon: {', '.join(missing_opt)}")
        if not _pip_install(missing_opt):
            print(
                "[BDTQDL Studio] Canh bao: Khong cai duoc umap-learn. "
                "Widget UMAP se tam khong kha dung, cac tinh nang khac van hoat dong binh thuong."
            )

    if "--check-only" in sys.argv[1:]:
        print("[BDTQDL Studio] Environment check OK")
        return 0

    url = "http://127.0.0.1:8000"
    print(f"[BDTQDL Studio] Dang khoi dong server va mo trinh duyet tai {url} ...")
    threading.Thread(target=_open_browser_delayed, args=(url, 2.0), daemon=True).start()
    return subprocess.call(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"]
    )


if __name__ == "__main__":
    raise SystemExit(main())
