"""DeepEyes v1 images for Qwen3-VL. Used by the training reader and the final evaluation."""
from __future__ import annotations

import hashlib
import io
import math
import os
import tempfile
from pathlib import Path
from PIL import Image

FACTOR = 28
MIN_PIXELS = 4 * FACTOR**2
MAX_PIXELS = 16384 * FACTOR**2
# Qwen3-VL-8B-Thinking preprocessor_config.json. Keep these independent of the v1 input budget.
MODEL_FACTOR = 16 * 2
MODEL_MIN = 65536
MODEL_MAX = 16777216
FOLLOWUP = "\nThink first, call **image_zoom_in_tool** if needed, then answer. Format strictly as:  <think>...</think>  <tool_call>...</tool_call> (if tools needed)  <answer>...</answer> "


def target_wh(width, height, factor=FACTOR, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    """Return the width and height in PIL order, using DeepEyes smart_resize."""
    if min(width, height) <= 0:
        raise ValueError("Non-positive image dimensions")
    w = max(factor, round(width / factor) * factor)
    h = max(factor, round(height / factor) * factor)
    if w * h > max_pixels:
        beta = math.sqrt(width * height / max_pixels)
        w = math.floor(width / beta / factor) * factor
        h = math.floor(height / beta / factor) * factor
    elif w * h < min_pixels:
        beta = math.sqrt(min_pixels / (width * height))
        w = math.ceil(width * beta / factor) * factor
        h = math.ceil(height * beta / factor) * factor
    if min(w, h) < factor:
        raise ValueError("Image aspect ratio exceeds the valid range")
    return w, h


def model_wh(size):
    return target_wh(*size, MODEL_FACTOR, MODEL_MIN, MODEL_MAX)


def prepare_pixels(image, *, vstar_full=False):
    """Apply reference resampling before the model grid. V* sends the original full frame."""
    im = image if image.mode == "RGB" else image.convert("RGB")
    original = im.size
    reference = original if vstar_full else target_wh(*original)
    native = model_wh(reference)
    for wh in (reference, native):
        if im.size != wh:
            im = im.resize(wh, Image.Resampling.BICUBIC)
    return im, dict(source_wh=original, reference_wh=reference, model_wh=native,
                    vision_tokens=native[0] * native[1] // MODEL_FACTOR**2)


def materialize_original(source):
    """Keep a lossless handle to the original. Persist embedded training bytes once, outside the prompt."""
    if isinstance(source, dict):
        source = source['bytes'] if source.get('bytes') is not None else source['path']
    if isinstance(source, (str, Path)):
        path = Path(str(source).removeprefix('file://')).resolve(strict=True)
        return path
    if isinstance(source, Image.Image):
        buf = io.BytesIO()
        source.save(buf, format="PNG")
        source = buf.getvalue()
    if not isinstance(source, (bytes, bytearray)):
        raise TypeError("Expected a local path or an embedded image")
    digest = hashlib.sha256(source).hexdigest()
    base = Path(os.environ['DEEPEYES_ORIGINALS']).resolve() / digest[:2]
    base.mkdir(parents=True, exist_ok=True)
    path = base / digest
    if path.exists():
        if path.stat().st_size != len(source) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("DeepEyes source cache is corrupt")
        return path
    with tempfile.NamedTemporaryFile(dir=base, delete=False) as buf:
        buf.write(source)
    try:
        os.link(buf.name, path)
    except FileExistsError:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("DeepEyes source cache collision")
    finally:
        os.unlink(buf.name)
    return path


def prepare_row(prompt, data):
    """Relax --custom-prompt-path hook. Leave the encoded original in the dataset row unchanged."""
    meta = dict(data.get("extra_info") or {})
    entries = list(data.get("images") or [])
    if len(entries) != 1:
        raise ValueError(f"DeepEyes v1 expects one original, got {len(entries)}")
    path = materialize_original(entries[0])
    with Image.open(path) as original:
        im, dims = prepare_pixels(original.convert("RGB"), vstar_full=meta.get("final_dataset") == "vstar")
    meta["v1_source"] = str(path)
    meta["v1_dims"] = dims
    data["extra_info"] = meta
    data["images"] = [im]
    return prompt
