"""Make a RefPack from one picture or clip: encode it once, exactly as a render's --ref2va-reference would.

    python scripts/make_refpack.py photo.png --name me_as_knight --role character \\
        --compact-root <models>/ddalcu-q8 --out <library>/me_as_knight --width 768 --height 448

The reference is scaled to the render canvas given by --width/--height (the 'match' rule: down to that pixel
area, never up), so a pack fits renders of about that size. Writes <out>/pack.safetensors.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from minimax_h3_mlx import refpack_format as fmt  # noqa: E402
from minimax_h3_mlx.conditioning import encode_video_latent  # noqa: E402
from minimax_h3_mlx.load import load_compact_video_vae  # noqa: E402
from minimax_h3_mlx.media import probe_media  # noqa: E402
from minimax_h3_mlx.refmod_encode import IMAGE_SUFFIXES, encode_images, load_references, sample_text_blocks  # noqa: E402
from minimax_h3_mlx.refpack_io import build_manifest, save_pack  # noqa: E402


def make_pack(source: Path, name: str, role: str, vae, width: int, height: int, num_frames: int, size: str,
              out_dir: Path) -> Path:
    from PIL import Image, ImageOps

    ref = load_references([source], width, height, num_frames, size)[0]
    if ref.kind == "image":
        with Image.open(source) as src:
            src_size = ImageOps.exif_transpose(src).size
        latent = encode_images(vae, [ref.image], ref.image.width, ref.image.height, sample=True)
        vision = np.asarray(ref.image.convert("RGB"), dtype=np.uint8)[None]
        blocks, frame_count = [{"t": 0.0, "frames": [0, 0]}], None
    else:
        info = probe_media(source)
        src_size = (info["width"], info["height"])
        latent = np.array(encode_video_latent(vae, ref.frames, sample=True), dtype=np.float32)
        triples = sample_text_blocks(ref.frames)
        vision = np.stack([f for _, a, b in triples for f in (a, b)]).astype(np.uint8)
        blocks = [{"t": float(t), "frames": [2 * i, 2 * i + 1]} for i, (t, _, _) in enumerate(triples)]
        frame_count = int(ref.frames.shape[0])
    meta = build_manifest(
        name=name, kind=ref.kind, role=role, source_name=source.name, source_size=src_size, size=ref.size,
        latent_shape=latent.shape, frame_count=frame_count, text_blocks=blocks, vision_frames=int(vision.shape[0]),
        encode_args={"canvas": [width, height], "size": size, "num_frames": num_frames, "sample": True})
    return save_pack(out_dir / "pack.safetensors", meta, np.asarray(latent, dtype=np.float32), vision)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="a picture or a clip")
    ap.add_argument("--name", required=True)
    ap.add_argument("--role", default="", choices=("",) + fmt.ROLES)
    ap.add_argument("--compact-root", type=Path, required=True, help="folder holding video_vae.safetensors")
    ap.add_argument("--out", type=Path, required=True, help="folder to write pack.safetensors into")
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--height", type=int, default=448)
    ap.add_argument("--num-frames", type=int, default=121, help="a clip is cut to this many frames, then to 17n+5")
    ap.add_argument("--size", choices=("match", "max"), default="match")
    args = ap.parse_args()
    if not args.source.is_file():
        ap.error(f"no such file: {args.source}")
    vae = load_compact_video_vae(args.compact_root / "video_vae.safetensors")
    out = make_pack(args.source, args.name, args.role, vae, args.width, args.height, args.num_frames, args.size,
                    args.out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
