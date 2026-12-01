"""RefPack file format: one reference (a picture or a clip) VAE-encoded once, kept as a safetensors file.

Standard library only, so the app (which has no numpy/mlx) and the runner (which has) read the same
definition. The runner writes and loads the tensors; this module defines the manifest in the file header
and the checks on it. Idea and field set from BExplains' MIT ComfyUI RefPacks (latent + the frames the text
encoder sees + timestamps); the container is our own (mlx-written, uint8 frames, no torch).

File layout (safetensors):
  tensor "latent": float32 (1, 24, T, H', W') -- the normalised latent exactly as `--ref2va-reference` would
                   encode it at render time (fixed keyframe seed), at the size recorded; float32 so a pack's
                   rows are bit-identical to a fresh encode (a clip is a few MB, so nothing is saved by rounding)
  tensor "vision": uint8 (N, H, W, 3) -- the unique frames the text encoder is shown
  header metadata "immichring_refpack": the manifest below, as JSON
"""

from __future__ import annotations

import json
import math

FORMAT = "immichring.refpack"
VERSION = 1
META_KEY = "immichring_refpack"
LATENT_CHANNELS = 24
LATENT_RATIO = 16        # pixels per latent cell, per side
FPS = 24.0
CANVAS_MULTIPLE = 32
ROLES = ("character", "item", "outfit", "location", "style", "motion")
KINDS = ("image", "video")


def reference_size(w: int, h: int, width: int, height: int, size: str = "match") -> tuple:
    """(width, height) a reference of w x h is encoded at for a render of width x height. The same arithmetic
    as refmod_encode.reference_size ('match' scales down to the render's pixel area, never up; 'max' is a
    2048 px short edge), kept here so the app can say whether a pack fits without importing mlx."""
    if w > 4 * h or h > 4 * w:
        raise ValueError(f"a reference must be within 1:4 and 4:1, got {w}x{h}")
    scale = 2048 / min(w, h) if size == "max" else min(1.0, math.sqrt(width * height / (w * h)))
    return (max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
            max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))


def latent_frames_for_clip(frames: int) -> int:
    """Latent time steps of a 17n+5 frame clip (the video VAE's own convention: 5n+2)."""
    if frames < 5 or frames % 17 != 5:
        raise ValueError(f"a clip is stored on the 17n+5 frame grid, got {frames} frames")
    return 5 * ((frames - 5) // 17) + 2


def window_plan(manifest: dict, output_frames: int) -> dict:
    """What a render of `output_frames` frames reads from a stored clip: the latent steps and the text
    blocks (by index) that start inside the window. A picture, or a clip no longer than the window, is
    read whole. Pure arithmetic; the runner applies it to the tensors."""
    n_blocks = len(manifest["text_blocks"])
    if manifest["kind"] == "image" or manifest["frame_count"] <= output_frames:
        return {"latent_t": manifest["latent"]["t"], "text_blocks": list(range(n_blocks)), "cut": False}
    if output_frames < 5 or output_frames % 17 != 5:
        raise ValueError(f"the render window must be 17n+5 frames, got {output_frames}")
    keep = [i for i, b in enumerate(manifest["text_blocks"]) if b["t"] < output_frames / FPS]
    if not keep:
        raise ValueError("no text-encoder frames fall inside the render window")
    return {"latent_t": latent_frames_for_clip(output_frames), "text_blocks": keep, "cut": True}


def validate_manifest(meta) -> dict:
    """Return `meta` if it is a usable version-1 manifest; ValueError with one plain sentence otherwise."""
    def bad(why):
        raise ValueError(f"not a usable RefPack: {why}")
    if not isinstance(meta, dict) or meta.get("format") != FORMAT:
        bad("wrong format marker")
    if meta.get("version") != VERSION:
        bad(f"unsupported version {meta.get('version')!r}")
    if meta.get("kind") not in KINDS:
        bad("kind must be image or video")
    role = meta.get("role", "")
    if role not in ("",) + ROLES:
        bad(f"unknown role {role!r}")
    if role == "motion" and meta["kind"] != "video":
        bad("motion needs a clip")
    size = meta.get("size")
    lat = meta.get("latent")
    src = meta.get("source_size")
    if not (isinstance(size, dict) and isinstance(lat, dict) and isinstance(src, dict)):
        bad("size, source_size and latent are missing")
    if not all(type(src.get(k)) is int and src[k] > 0 for k in ("width", "height")):
        bad("source_size must be whole pixel counts")
    w, h = size.get("width"), size.get("height")
    if not all(type(v) is int and v > 0 and v % 32 == 0 for v in (w, h)):
        bad("encoded size must be whole multiples of 32")
    if (lat.get("c"), lat.get("h"), lat.get("w")) != (LATENT_CHANNELS, h // LATENT_RATIO, w // LATENT_RATIO):
        bad("latent size does not match the encoded size")
    t = lat.get("t")
    if type(t) is not int or t < 1:
        bad("latent time steps missing")
    frames = meta.get("frame_count")
    if meta["kind"] == "image":
        if t != 1 or frames not in (None, 1):
            bad("a picture has exactly one latent step")
    else:
        try:
            expected = latent_frames_for_clip(frames)
        except (TypeError, ValueError) as e:
            bad(str(e))
        if t != expected:
            bad(f"{frames} frames should give {expected} latent steps, file says {t}")
    blocks = meta.get("text_blocks")
    n = meta.get("vision_frames")
    if type(n) is not int or n < 1 or not isinstance(blocks, list) or not blocks:
        bad("text-encoder frames missing")
    last = -math.inf
    for b in blocks:
        ok = isinstance(b, dict) and isinstance(b.get("frames"), list) and len(b["frames"]) == 2 \
            and all(type(i) is int and 0 <= i < n for i in b["frames"]) \
            and isinstance(b.get("t"), (int, float)) and math.isfinite(b["t"])
        if not ok:
            bad("a text block is malformed")
        if b["t"] < last:
            bad("text blocks are not in time order")
        last = b["t"]
    return meta


def check_tensor_headers(meta: dict, header: dict) -> None:
    """The safetensors header (name -> {dtype, shape}) must hold exactly the tensors the manifest promises."""
    lat, size = meta["latent"], meta["size"]
    want = {"latent": ("F32", [1, lat["c"], lat["t"], lat["h"], lat["w"]]),
            "vision": ("U8", [meta["vision_frames"], size["height"], size["width"], 3])}
    for name, (dtype, shape) in want.items():
        got = header.get(name)
        if not isinstance(got, dict):
            raise ValueError(f"not a usable RefPack: tensor {name!r} is missing")
        if got.get("dtype") != dtype or got.get("shape") != shape:
            raise ValueError(f"not a usable RefPack: tensor {name!r} is {got.get('dtype')} {got.get('shape')}, "
                             f"expected {dtype} {shape}")


def read_header(path) -> tuple:
    """-> (manifest, tensor header) of a pack file, reading only the header. ValueError if unusable."""
    with open(path, "rb") as fh:
        raw = fh.read(8)
        size = int.from_bytes(raw, "little") if len(raw) == 8 else 0
        if not 0 < size <= 100 * 1024 * 1024:
            raise ValueError("not a safetensors file")
        try:
            header = json.loads(fh.read(size))
        except ValueError:
            raise ValueError("not a safetensors file") from None
    if not isinstance(header, dict):
        raise ValueError("not a safetensors file")
    raw_meta = (header.get("__metadata__") or {}).get(META_KEY)
    if not raw_meta:
        raise ValueError("not a usable RefPack: no RefPack manifest in this file")
    try:
        meta = validate_manifest(json.loads(raw_meta))
    except json.JSONDecodeError:
        raise ValueError("not a usable RefPack: the manifest is not valid JSON") from None
    check_tensor_headers(meta, header)
    return meta, header
