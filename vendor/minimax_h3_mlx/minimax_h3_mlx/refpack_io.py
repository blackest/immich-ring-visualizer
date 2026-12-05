"""Write and load RefPack files (the format and its checks are in refpack_format.py, stdlib only).

A pack holds what a reference costs to prepare: the normalised VAE latent and the frames the text encoder is
shown. Loading one gives a `PackReference`, a drop-in for refmod_encode.Reference whose rows need no VAE.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import refpack_format as fmt
from .refmod_encode import Reference


@dataclass
class PackReference(Reference):
    """A Reference read from a pack: `latent` is the encoded (1, 24, T, H', W') float32 array and
    `text_blocks` what the text encoder reads (a picture: its PIL image in `image`; a clip: the
    (t, frame_a, frame_b) triples `sample_text_blocks` would produce)."""

    latent: np.ndarray | None = None
    text_blocks: list | None = None
    name: str = ""
    role: str = ""
    pixel_size: tuple = (0, 0)  # (width, height) the pack was encoded at

    @property
    def size(self) -> tuple[int, int]:
        return self.pixel_size


def build_manifest(*, name, kind, role, source_name, source_size, size, latent_shape, frame_count,
                   text_blocks, vision_frames, encode_args) -> dict:
    meta = {"format": fmt.FORMAT, "version": fmt.VERSION, "name": name, "kind": kind, "role": role,
            "source_name": str(source_name)[:200], "source_size": {"width": source_size[0], "height": source_size[1]},
            "size": {"width": size[0], "height": size[1]},
            "latent": {"c": latent_shape[1], "t": latent_shape[2], "h": latent_shape[3], "w": latent_shape[4]},
            "frame_count": frame_count, "vision_frames": vision_frames, "text_blocks": text_blocks,
            "encode": encode_args, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    return fmt.validate_manifest(meta)


def save_pack(path, meta: dict, latent: np.ndarray, vision: np.ndarray) -> Path:
    """Write atomically (temp file in the same folder, then replace)."""
    fmt.validate_manifest(meta)
    if latent.dtype != np.float32 or vision.dtype != np.uint8:
        raise ValueError("latent must be float32 and vision uint8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".refpack-", suffix=".safetensors", dir=path.parent)
    os.close(fd)
    try:
        mx.save_safetensors(tmp, {"latent": mx.array(latent), "vision": mx.array(vision)},
                            metadata={fmt.META_KEY: json.dumps(meta)})
        fmt.read_header(tmp)  # what we wrote must read back as a usable pack
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def load_pack(path, ref_frames: int | None = None) -> PackReference:
    """Read a pack. `ref_frames` (a 17n+5 count, the render window's reference length) cuts a stored clip that is
    longer than that to its leading frames: the first latent steps and the text-encoder blocks that start inside
    the window (fmt.window_plan). A picture, or a clip no longer than the window, is read whole."""
    from PIL import Image

    meta, _ = fmt.read_header(path)
    arrays = mx.load(str(path))
    latent = np.array(arrays["latent"], dtype=np.float32)
    vision = np.array(arrays["vision"], dtype=np.uint8)
    size = (meta["size"]["width"], meta["size"]["height"])
    blocks_meta = meta["text_blocks"]
    if ref_frames is not None and meta["kind"] == "video":
        plan = fmt.window_plan(meta, ref_frames)
        if plan["cut"]:
            latent = np.ascontiguousarray(latent[:, :, :plan["latent_t"]])
            blocks_meta = [blocks_meta[i] for i in plan["text_blocks"]]
    common = dict(latent=latent, name=meta["name"], role=meta.get("role", ""), pixel_size=size)
    if meta["kind"] == "image":
        return PackReference("image", image=Image.fromarray(vision[0]), **common)
    blocks = [(b["t"], vision[b["frames"][0]], vision[b["frames"][1]]) for b in blocks_meta]
    return PackReference("video", text_blocks=blocks, **common)


def load_pack_references(paths, width: int, height: int, num_frames: int, size: str = "match") -> list:
    """`--ref2va-pack` files -> references, in order, after checking each fits THIS render: it must have been
    encoded at the size a render of this canvas would give its source. A clip longer than the window is cut to
    its leading window; one cut SHORTER than the window when the pack was made is refused."""
    from .refmod_encode import trim_reference_frames

    out = []
    for path in paths:
        meta, _ = fmt.read_header(path)
        want = fmt.reference_size(meta["source_size"]["width"], meta["source_size"]["height"], width, height, size)
        have = (meta["size"]["width"], meta["size"]["height"])
        if want != have:
            raise ValueError(f"{Path(path).name}: encoded at {have[0]}x{have[1]}, but a {width}x{height} render "
                             f"would encode its source at {want[0]}x{want[1]}; make the pack again for this size")
        cap = (meta.get("encode") or {}).get("num_frames")
        if (meta["kind"] == "video" and cap and cap < num_frames
                and meta["frame_count"] == trim_reference_frames(cap)):
            raise ValueError(f"{Path(path).name}: the clip was cut at {cap} frames when the pack was made, but this "
                             f"window reads {num_frames}; make the pack again for this render")
        # a stored clip longer than the window is cut to its leading window (a valid sample, not the same
        # noise draw a fresh encode of the cut clip would give; the posterior mean is exact)
        out.append(load_pack(path, trim_reference_frames(num_frames)))
    return out
