"""immichRingNG -- reads RefPack files (the format lives in vendor/minimax_h3_mlx/.../refpack_format.py).

App side only: no tensors are loaded here (the app has no numpy/mlx), the header is enough to list a pack,
say whether it is usable, and whether it fits a render. Writing a pack and loading it into a render are the
runner's job. A pack lives inside its asset folder (h3_ref_assetsNG.py) as `pack.safetensors`.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_FORMAT_PATH = Path(__file__).resolve().parent / "vendor" / "minimax_h3_mlx" / "minimax_h3_mlx" / "refpack_format.py"
_spec = importlib.util.spec_from_file_location("refpack_format_ng", _FORMAT_PATH)
fmt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fmt)

PACK_FILE = "pack.safetensors"


def pack_info_ng(path) -> dict:
    """Summary of one pack file: {ok, reason, ...}. Never raises."""
    path = Path(path)
    out = {"ok": False, "reason": "", "kind": "", "role": "", "width": 0, "height": 0, "frames": 0,
           "size_mb": 0.0}
    try:
        meta, _ = fmt.read_header(path)
        out["size_mb"] = round(path.stat().st_size / 1e6, 2)
    except (OSError, ValueError) as e:
        out["reason"] = str(e)
        return out
    out.update(ok=True, source_width=meta["source_size"]["width"], source_height=meta["source_size"]["height"],
               kind=meta["kind"], role=meta.get("role", ""), width=meta["size"]["width"],
               height=meta["size"]["height"], frames=meta.get("frame_count") or 1)
    return out


def fits_render_ng(path, render_width: int, render_height: int, size_mode: str = "match") -> str:
    """"" if a render at this size would encode this pack's source at the pack's size, else one sentence.
    A reference is scaled to the render's pixel area, so a pack made for one canvas is the wrong size for
    another; refusing is safer than silently resampling a latent."""
    try:
        meta, _ = fmt.read_header(path)
        want = fmt.reference_size(meta["source_size"]["width"], meta["source_size"]["height"],
                                  render_width, render_height, size_mode)
    except (OSError, ValueError) as e:
        return str(e)
    have = (meta["size"]["width"], meta["size"]["height"])
    if want != have:
        return (f"this pack was encoded at {have[0]}x{have[1]}, but a {render_width}x{render_height} render "
                f"would encode its source at {want[0]}x{want[1]}; make the pack again for this render size")
    return ""
