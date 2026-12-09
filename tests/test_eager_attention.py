"""The loader pins eager attention: transformers 5.x defaults Pix2Struct to sdpa, and eager reproduces the
4.57.6 training numerics. A valid snapshot reaches the model load with the real model classes replaced by
recorders, so no weights are needed."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

transformers = pytest.importorskip("transformers")

from pix2struct_ai2d_pipeline.pipeline import (  # noqa: E402  -- after the importorskip guard
    MANIFEST_NAME,
    MODEL_ID,
    MODEL_REVISION,
    Pix2StructAI2DPipeline,
)

_CONFIG = json.dumps({"model_type": "pix2struct"}).encode()


class _Loaded(Exception):
    """Raised by the recording model class once from_pretrained has been called."""


def _snapshot(root):
    (root / "config.json").write_bytes(_CONFIG)
    digest = hashlib.sha256(_CONFIG).hexdigest()
    manifest = {
        "modelId": MODEL_ID,
        "revision": MODEL_REVISION,
        "files": [{"path": "config.json", "bytes": len(_CONFIG), "sha256": digest}],
    }
    (root / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")


def test_from_pretrained_requests_eager_attention(tmp_path, monkeypatch):
    _snapshot(tmp_path)
    calls = []

    def _processor(cls, location, **kwargs):
        return SimpleNamespace(image_processor=SimpleNamespace(is_vqa=True))

    def _model(cls, location, **kwargs):
        calls.append(kwargs)
        raise _Loaded

    # Patch the real classes' loaders; transformers' lazy module resolves the names itself.
    model_cls = transformers.Pix2StructForConditionalGeneration
    monkeypatch.setattr(transformers.Pix2StructProcessor, "from_pretrained", classmethod(_processor))
    monkeypatch.setattr(model_cls, "from_pretrained", classmethod(_model))
    with pytest.raises(_Loaded):
        Pix2StructAI2DPipeline.from_pretrained(device="cpu", weights_dir=tmp_path, allow_download=False)
    assert len(calls) == 1
    assert calls[0]["attn_implementation"] == "eager"
    assert calls[0]["local_files_only"] is True
