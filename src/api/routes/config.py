"""GET/PATCH /config for pipeline and bot settings."""

from __future__ import annotations

from pathlib import Path

import yaml
from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()

_ROOT = Path(__file__).resolve().parents[3]
_PIPELINE_PATH = _ROOT / "config" / "pipeline.yaml"


class ConfigPatchRequest(BaseModel):
    values: dict


@router.get("/config")
def get_config():
    if _PIPELINE_PATH.exists():
        data = yaml.safe_load(_PIPELINE_PATH.read_text(encoding="utf-8")) or {}
    else:
        data = {}
    return {"pipeline": data, "bot": {}}


@router.patch("/config")
def patch_config(req: ConfigPatchRequest):
    existing = {}
    if _PIPELINE_PATH.exists():
        existing = yaml.safe_load(_PIPELINE_PATH.read_text(encoding="utf-8")) or {}
    merged = {**existing, **req.values}
    _PIPELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    _PIPELINE_PATH.write_text(yaml.safe_dump(merged, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return {"ok": True, "pipeline": merged, "bot": {}}
