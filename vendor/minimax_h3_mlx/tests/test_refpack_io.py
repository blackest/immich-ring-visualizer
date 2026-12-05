"""RefPack files: write/read round trip, fit checks against a render, and that a packed reference becomes
exactly the rows its latent patchifies to. No model: the latent is random, only the plumbing is checked."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minimax_h3_mlx import refpack_format as fmt
from minimax_h3_mlx.packing import patchify_video_latents
from minimax_h3_mlx.refmod_encode import encode_reference_rows
from minimax_h3_mlx.refpack_io import build_manifest, load_pack, load_pack_references, save_pack

PATCH = (1, 2, 2)


def make(tmp: Path, kind="image", src=(1024, 768), size=(672, 512), frames=None, name="p"):
    rng = np.random.default_rng(1)
    t = 1 if kind == "image" else fmt.latent_frames_for_clip(frames)
    latent = rng.standard_normal((1, 24, t, size[1] // 16, size[0] // 16)).astype(np.float32)
    n = 1 if kind == "image" else 4
    vision = rng.integers(0, 255, (n, size[1], size[0], 3), dtype=np.uint8)
    blocks = [{"t": 0.0, "frames": [0, 0]}] if kind == "image" else \
        [{"t": 0.5 * i, "frames": [2 * i, 2 * i + 1]} for i in range(2)]
    meta = build_manifest(name=name, kind=kind, role="character", source_name="s.png", source_size=src, size=size,
                          latent_shape=latent.shape, frame_count=frames, text_blocks=blocks, vision_frames=n,
                          encode_args={})
    return save_pack(tmp / f"{name}.safetensors", meta, latent, vision), latent, vision


def test_round_trip_is_bit_exact_for_a_picture_and_a_clip():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for kind, frames in (("image", None), ("video", 107)):
            path, latent, vision = make(d, kind, frames=frames, name=kind)
            ref = load_pack(path)
            assert ref.kind == kind and ref.role == "character" and ref.size == (672, 512)
            assert np.array_equal(ref.latent, latent)
            if kind == "image":
                assert np.array_equal(np.asarray(ref.image), vision[0])
            else:
                assert [b[0] for b in ref.text_blocks] == [0.0, 0.5]
                assert np.array_equal(ref.text_blocks[1][1], vision[2]) and np.array_equal(ref.text_blocks[1][2], vision[3])


def test_a_packed_reference_gives_the_rows_of_its_latent_without_a_vae():
    with tempfile.TemporaryDirectory() as d:
        path, latent, _ = make(Path(d), "video", frames=107)
        rows, geoms = encode_reference_rows(None, [load_pack(path)], PATCH)   # no VAE passed
        assert np.array_equal(np.array(rows), np.array(patchify_video_latents(mx.array(latent), PATCH)))
        assert (geoms[0].kind, geoms[0].num_frames if hasattr(geoms[0], "num_frames") else 32) and rows.shape[0] > 0


def test_fit_checks_say_why():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        ok, _, _ = make(d, name="ok")
        assert len(load_pack_references([ok], 768, 448, 121)) == 1
        for args, word in (((1280, 704, 121), "make the pack again for this size"),):
            try:
                load_pack_references([ok], *args); raise SystemExit("should have refused")
            except ValueError as e:
                assert word in str(e), e
        clip, _, _ = make(d, "video", frames=107, name="clip")
        assert load_pack_references([clip], 768, 448, 121)
        cut = load_pack_references([clip], 768, 448, 56)[0]   # a window of 56 reads the leading 56 frames
        assert cut.latent.shape[2] == fmt.latent_frames_for_clip(56)


def test_a_stored_clip_longer_than_the_window_is_cut_to_its_leading_window():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rng = np.random.default_rng(3)
        frames = 124                                          # a 5.2 s clip stored whole
        t = fmt.latent_frames_for_clip(frames)
        lat = rng.standard_normal((1, 24, t, 24, 40)).astype(np.float32)
        vis = rng.integers(0, 255, (10, 384, 640, 3), dtype=np.uint8)
        blocks = [{"t": float(i), "frames": [2 * i, 2 * i + 1]} for i in range(5)]   # one block per second
        meta = build_manifest(name="long", kind="video", role="motion", source_name="s.mp4", source_size=(640, 384),
                              size=(640, 384), latent_shape=lat.shape, frame_count=frames, text_blocks=blocks,
                              vision_frames=10, encode_args={"num_frames": 124})
        path = save_pack(d / "long.safetensors", meta, lat, vis)
        whole = load_pack_references([path], 768, 448, 124)[0]
        assert whole.latent.shape[2] == t and len(whole.text_blocks) == 5
        np.testing.assert_array_equal(whole.latent, lat)
        short = load_pack_references([path], 768, 448, 73)[0]       # a 73-frame window (3.04 s)
        n = fmt.latent_frames_for_clip(73)
        assert short.latent.shape == (1, 24, n, 24, 40)
        np.testing.assert_array_equal(short.latent, lat[:, :, :n])  # the LEADING steps, untouched
        assert [b[0] for b in short.text_blocks] == [0.0, 1.0, 2.0, 3.0]   # blocks starting before 73/24 s
        np.testing.assert_array_equal(short.text_blocks[3][1], vis[6])


def test_a_clip_cut_shorter_than_the_window_is_refused_but_a_short_clip_is_not():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rng = np.random.default_rng(2)

        def clip(name, frames, cap):
            t = fmt.latent_frames_for_clip(frames)
            lat = rng.standard_normal((1, 24, t, 24, 40)).astype(np.float32)
            vis = rng.integers(0, 255, (2, 384, 640, 3), dtype=np.uint8)
            meta = build_manifest(name=name, kind="video", role="motion", source_name="s.mp4", source_size=(640, 384),
                                  size=(640, 384), latent_shape=lat.shape, frame_count=frames,
                                  text_blocks=[{"t": 0.0, "frames": [0, 1]}], vision_frames=2,
                                  encode_args={"num_frames": cap})
            return save_pack(d / f"{name}.safetensors", meta, lat, vis)
        cut = clip("cut", 107, 121)      # a long clip cut at 121 frames -> 107
        short = clip("short", 22, 121)   # the clip itself was only 22 frames: nothing was cut
        try:
            load_pack_references([cut], 768, 448, 124); raise SystemExit("should have refused")
        except ValueError as e:
            assert "cut at 121 frames" in str(e), e
        assert load_pack_references([cut], 768, 448, 121)    # right window: fine
        assert load_pack_references([short], 768, 448, 124)  # short clip: fine


def test_a_file_that_is_not_a_pack_is_refused():
    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / "x.safetensors"
        mx.save_safetensors(str(bad), {"a": mx.zeros((2,))})
        try:
            load_pack(bad); raise SystemExit("should have refused")
        except ValueError as e:
            assert "RefPack" in str(e), e


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("ok", name)
