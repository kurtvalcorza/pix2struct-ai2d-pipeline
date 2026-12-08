"""The question header on the real VQA processor path: rendered in Pillow's bundled font (never the Hub's
Arial download) for single-question inference and for adaptation batches, and actually drawn onto the
diagram. Built offline from the committed snapshot config, processor and tokenizer with a small randomly
initialised model."""

from __future__ import annotations

import pytest
from PIL import Image, ImageDraw

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from pix2struct_ai2d_pipeline import (  # noqa: E402  -- after the importorskip guards
    DEFAULT_WEIGHTS_DIR,
    Pix2StructAI2DPipeline,
    header_font_bytes,
)


def _tiny_pipeline() -> Pix2StructAI2DPipeline:
    from transformers import Pix2StructConfig, Pix2StructForConditionalGeneration, Pix2StructProcessor

    processor = Pix2StructProcessor.from_pretrained(str(DEFAULT_WEIGHTS_DIR), local_files_only=True)
    processor.image_processor.max_patches = 64
    config = Pix2StructConfig.from_pretrained(str(DEFAULT_WEIGHTS_DIR), local_files_only=True)
    text, vision = config.text_config, config.vision_config
    text.hidden_size, text.d_kv, text.num_heads, text.d_ff, text.num_layers = 32, 8, 4, 64, 1
    vision.hidden_size, vision.d_kv, vision.num_attention_heads, vision.d_ff = 32, 8, 4, 64
    vision.num_hidden_layers = 1
    config.text_config, config.vision_config = text, vision
    torch.manual_seed(0)
    return Pix2StructAI2DPipeline._from_model(
        Pix2StructForConditionalGeneration(config), processor, "cpu", "tiny-random"
    )


def _diagram(path=None) -> Image.Image:
    image = Image.new("RGB", (256, 192), "white")
    ImageDraw.Draw(image).rectangle([80, 30, 176, 126], fill="blue")
    if path is not None:
        image.save(path, format="PNG")
    return image


@pytest.fixture
def font_calls(monkeypatch):
    """Record every header render and refuse the processor's Hub font fallback."""
    import huggingface_hub
    from transformers.models.pix2struct import image_processing_pil_pix2struct, image_processing_pix2struct

    calls = []

    def refuse(*args, **kwargs):
        raise AssertionError("the processor tried to download a font from the Hub")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)
    monkeypatch.setattr(huggingface_hub.HfApi, "hf_hub_download", refuse)
    for module in (image_processing_pix2struct, image_processing_pil_pix2struct):
        original = module.render_text

        def spy(text, *args, _original=original, **kwargs):
            calls.append((text, kwargs.get("font_bytes"), kwargs.get("font_path")))
            return _original(text, *args, **kwargs)

        monkeypatch.setattr(module, "render_text", spy)
    return calls


def test_inference_renders_the_question_in_the_bundled_font(font_calls):
    pipe = _tiny_pipeline()
    out = pipe.answer(_diagram(), "What colour is the square?", ["red", "blue"], max_new_tokens=2)
    assert isinstance(out["answer"], str)
    assert len(font_calls) == 1
    text, font_bytes, font_path = font_calls[0]
    assert "What colour is the square?" in text
    assert font_bytes == header_font_bytes() and font_path is None


def test_adaptation_batches_render_each_question_in_the_bundled_font(font_calls, tmp_path):
    pipe = _tiny_pipeline()
    path = str(tmp_path / "d.png")
    _diagram(path)
    records = [
        {"image": path, "question": "Which label is blue?", "options": ["A", "B"]},
        {"image": path, "question": "How many shapes?", "options": ["1", "2", "3"]},
    ]
    hidden, mask = pipe._encode_batch(records)
    assert hidden.shape[0] == 2 and mask.shape == (2, 64)
    assert [call[1] == header_font_bytes() and call[2] is None for call in font_calls] == [True, True]
    assert "Which label is blue?" in font_calls[0][0] and "How many shapes?" in font_calls[1][0]


def test_the_header_is_drawn_onto_the_diagram(font_calls):
    from pix2struct_ai2d_pipeline.pipeline import encode_vqa_inputs

    pipe = _tiny_pipeline()
    image_processor = pipe._processor.image_processor
    image, font = _diagram(), header_font_bytes()
    first = encode_vqa_inputs(image_processor, [image], ["What colour is the square?"], font)
    second = encode_vqa_inputs(image_processor, [image], ["Which shape is on the left?"], font)
    bare = image_processor(image, is_vqa=False, return_tensors="pt")
    assert first["flattened_patches"].shape == bare["flattened_patches"].shape
    assert not torch.equal(first["flattened_patches"], second["flattened_patches"])
    assert not torch.equal(first["flattened_patches"], bare["flattened_patches"])
    assert image_processor.is_vqa  # the shared processor's VQA flag is left as loaded
