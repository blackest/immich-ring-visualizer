"""immichRingNG -- read a ComfyUI RefPack file (BExplains, MIT) and recover what can be recovered (item 4 of
docs/refpacks-run-2026-12-05.md).

A ComfyUI pack holds, per entry, a VAE latent, the "vision" frames the text encoder saw (float 0..1, N x H x W x 3)
and metadata. Its latent is NOT trusted here: it was made by a different runtime, so it is not used. What the
file can give us is the PICTURE in an image entry (its single vision frame, at the size it was encoded at), which
becomes an ordinary library asset; make its pack with our own encoder afterwards. A VIDEO entry only keeps a few
text-encoder frames (2 per second), not the clip, so it cannot be turned back into a motion reference: it is
reported as skipped and the user needs the original clip. Audio entries are skipped too (we do not use audio
references; see the run notes).

Standard library only (the app has no numpy/safetensors), plus Pillow to write the PNG. Reads the safetensors
header and the one vision tensor per entry by byte offset; never loads the latents.
Format fields come from ComfyUI-RefPacks/storage.py: header metadata key `bexplains_refpack` = JSON manifest
{entries: [{kind, name, role, vision_key, ...}]}; tensors named `references.<i>.vision`.
"""

from __future__ import annotations

import json
import re
import struct
from array import array
from pathlib import Path

META_KEY = "bexplains_refpack"
REFS_META_KEY = "bexplains_references"          # a bundle file that groups several packs
MAX_HEADER = 100 * 1024 * 1024
_NAME_BAD = re.compile(r"[^A-Za-z0-9_-]+")
_ROLES = ("character", "item", "outfit", "location", "style", "motion")


def read_header(path) -> tuple:
    """-> (safetensors header dict, data offset). ValueError with one plain sentence if not safetensors."""
    with open(path, "rb") as fh:
        raw = fh.read(8)
        size = int.from_bytes(raw, "little") if len(raw) == 8 else 0
        if not 0 < size <= MAX_HEADER:
            raise ValueError("not a safetensors file")
        try:
            header = json.loads(fh.read(size))
        except ValueError:
            raise ValueError("not a safetensors file") from None
    if not isinstance(header, dict):
        raise ValueError("not a safetensors file")
    return header, 8 + size


def _vision_bytes(path, header: dict, offset: int, key: str) -> tuple:
    """-> (dtype, shape, raw bytes) of one tensor, read by offset."""
    t = header.get(key)
    if not isinstance(t, dict) or "data_offsets" not in t:
        raise ValueError(f"the tensor {key!r} is missing")
    a, b = t["data_offsets"]
    with open(path, "rb") as fh:
        fh.seek(offset + a)
        raw = fh.read(b - a)
    if len(raw) != b - a:
        raise ValueError(f"the tensor {key!r} is cut short")
    return t.get("dtype"), t.get("shape"), raw


def _to_uint8(dtype: str, raw: bytes) -> bytes:
    """Float vision values 0..1 -> bytes 0..255 (F32, F16, BF16, or already U8)."""
    if dtype == "U8":
        return raw
    if dtype == "F32":
        vals = array("f"); vals.frombytes(raw)
        if struct.pack("=I", 1) != struct.pack("<I", 1):
            vals.byteswap()
    elif dtype == "F16":
        n = len(raw) // 2
        vals = array("f", struct.unpack(f"<{n}e", raw))
    elif dtype == "BF16":
        n = len(raw) // 2
        hi = struct.unpack(f"<{n}H", raw)
        vals = array("f", struct.unpack(f"<{n}f", b"".join(struct.pack("<HH", 0, h) for h in hi)))
    else:
        raise ValueError(f"unsupported vision dtype {dtype!r}")
    return bytes(0 if v <= 0 else 255 if v >= 1 else int(v * 255 + 0.5) for v in vals)


def inspect_ng(path) -> dict:
    """What a ComfyUI pack file holds, without reading any tensor: {ok, reason, entries:[{index, kind, name,
    role, importable, why}]}. Never raises."""
    out = {"ok": False, "reason": "", "entries": []}
    try:
        header, _ = read_header(path)
    except (OSError, ValueError) as e:
        out["reason"] = str(e)
        return out
    meta = header.get("__metadata__") or {}
    raw = meta.get(META_KEY)
    if not raw:
        out["reason"] = ("this is a RefPack bundle; import the single packs inside it" if meta.get(REFS_META_KEY)
                         else "this is not a ComfyUI RefPack file (no bexplains_refpack manifest)")
        return out
    try:
        manifest = json.loads(raw)
        records = manifest["entries"]
    except (ValueError, KeyError, TypeError):
        out["reason"] = "the pack manifest is not readable"
        return out
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue
        kind = str(rec.get("kind") or "")
        key = rec.get("vision_key")
        t = header.get(key) if key else None
        ok, why = False, ""
        if kind == "image":
            shape = (t or {}).get("shape")
            if not t:
                why = "no picture stored in this entry"
            elif not (isinstance(shape, list) and len(shape) == 4 and shape[0] == 1 and shape[3] == 3):
                why = "its picture is not one RGB frame"
            elif t.get("dtype") not in ("F32", "F16", "BF16", "U8"):
                why = f"unsupported picture dtype {t.get('dtype')}"
            else:
                ok = True
        elif kind == "video":
            why = "a clip keeps only a few text-encoder frames, not the clip itself; add the original clip as an asset"
        elif kind == "audio":
            why = "audio references are not used here"
        else:
            why = f"unknown entry kind {kind!r}"
        role = str(rec.get("role") or "")
        out["entries"].append({"index": i, "kind": kind, "name": str(rec.get("name") or f"entry{i}"),
                               "role": role if role in _ROLES else "", "importable": ok, "why": why})
    out["ok"] = True
    return out


def extract_pictures_ng(path, prefix: str = "") -> list:
    """The picture of every importable image entry -> [{name, role, png bytes, width, height}]. ValueError for
    a file that is not a usable pack. Names are `<prefix>_<entry name>` cleaned to the asset-name rule."""
    from io import BytesIO

    from PIL import Image

    info = inspect_ng(path)
    if not info["ok"]:
        raise ValueError(info["reason"])
    header, offset = read_header(path)
    manifest = json.loads(header["__metadata__"][META_KEY])
    pics = []
    for e in info["entries"]:
        if not e["importable"]:
            continue
        rec = manifest["entries"][e["index"]]
        dtype, shape, raw = _vision_bytes(path, header, offset, rec["vision_key"])
        _, h, w, _ = shape
        rgb = _to_uint8(dtype, raw)
        if len(rgb) != h * w * 3:
            raise ValueError(f"{e['name']}: the picture data does not match its shape")
        buf = BytesIO()
        Image.frombytes("RGB", (w, h), rgb).save(buf, "PNG")
        base = _NAME_BAD.sub("_", f"{prefix}_{e['name']}" if prefix else e["name"]).strip("_-")[:63] or "imported"
        pics.append({"name": base, "role": e["role"], "png": buf.getvalue(), "width": w, "height": h})
    return pics
