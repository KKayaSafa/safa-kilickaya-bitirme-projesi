from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import yaml


PATH_KEYS = [
    "source_docs_dir",
    "artifacts_dir",
    "cache_dir",
    "nodes_jsonl",
    "chunk_chroma_dir",
    "summary_chroma_dir",
    "chunk_faiss_dir",
    "summary_faiss_dir",
]


def _resolve_project_path(base_dir: Path, value: str) -> str:
    p = Path(value)
    if p.is_absolute():
        return str(p)
    return str((base_dir / p).resolve())


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    config_file = Path(config_path).resolve()
    with config_file.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_dir = config_file.parent
    for key in PATH_KEYS:
        if key in cfg.get("paths", {}):
            cfg["paths"][key] = _resolve_project_path(base_dir, cfg["paths"][key])

    return cfg
