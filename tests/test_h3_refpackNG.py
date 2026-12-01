"""Unit tests for the RefPack format and its app-side header reader (h3_refpackNG.py). Pure Python: the tensor
bytes are zeros, only headers matter.

Run with: python3 -m unittest tests.test_h3_refpackNG -v
"""

import copy
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h3_refpackNG as rp

fmt = rp.fmt


def manifest(kind="image", role="character", src=(1024, 768), size=(512, 384), frames=None):
    w, h = size
    t = 1 if kind == "image" else fmt.latent_frames_for_clip(frames)
    n = 1 if kind == "image" else 5
    blocks = [{"t": 0.0, "frames": [0, 0]}] if kind == "image" else \
        [{"t": float(i), "frames": [i, i]} for i in range(n)]
    return {"format": fmt.FORMAT, "version": 1, "name": "x", "kind": kind, "role": role,
            "source_size": {"width": src[0], "height": src[1]}, "size": {"width": w, "height": h},
            "latent": {"c": 24, "t": t, "h": h // 16, "w": w // 16}, "frame_count": frames,
            "vision_frames": n, "text_blocks": blocks}


def write_pack(path, meta, tensors=True):
    lat, size = meta["latent"], meta["size"]
    header = {"__metadata__": {fmt.META_KEY: json.dumps(meta)}}
    if tensors:
        header["latent"] = {"dtype": "F32", "shape": [1, lat["c"], lat["t"], lat["h"], lat["w"]], "data_offsets": [0, 0]}
        header["vision"] = {"dtype": "U8", "shape": [meta["vision_frames"], size["height"], size["width"], 3],
                            "data_offsets": [0, 0]}
    raw = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(raw)) + raw)


class Format(unittest.TestCase):
    def test_clip_latent_steps_follow_the_vae_convention(self):
        self.assertEqual([fmt.latent_frames_for_clip(f) for f in (5, 22, 39, 107)], [2, 7, 12, 32])
        for bad in (4, 6, 120):
            with self.assertRaises(ValueError):
                fmt.latent_frames_for_clip(bad)

    def test_good_manifests_pass(self):
        fmt.validate_manifest(manifest())
        fmt.validate_manifest(manifest("video", "motion", frames=107))
        fmt.validate_manifest(manifest(role=""))

    def test_bad_manifests_are_refused_with_a_reason(self):
        def broken(fn, kind="image", **kw):
            m = manifest(kind, **kw); fn(m)
            with self.assertRaises(ValueError) as c:
                fmt.validate_manifest(m)
            return str(c.exception)
        self.assertIn("format", broken(lambda m: m.update(format="other")))
        self.assertIn("version", broken(lambda m: m.update(version=2)))
        self.assertIn("role", broken(lambda m: m.update(role="wizard")))
        self.assertIn("motion needs a clip", broken(lambda m: m.update(role="motion")))
        self.assertIn("multiples of 32", broken(lambda m: m["size"].update(width=500)))
        self.assertIn("does not match", broken(lambda m: m["latent"].update(w=3)))
        self.assertIn("one latent step", broken(lambda m: m["latent"].update(t=2)))
        self.assertIn("latent steps", broken(lambda m: m["latent"].update(t=8), "video", frames=107))
        self.assertIn("time order", broken(lambda m: m["text_blocks"].reverse(), "video", frames=107))
        self.assertIn("malformed", broken(lambda m: m["text_blocks"][0].update(frames=[0, 9])))
        self.assertIn("source_size", broken(lambda m: m.pop("source_size")))

    def test_reference_size_matches_the_runner_rule(self):
        # values taken from the runner's own refmod_encode.reference_size (scale down to the render's pixel area, never up, 32 grid)
        self.assertEqual(fmt.reference_size(1024, 768, 768, 448), (672, 512))
        self.assertEqual(fmt.reference_size(400, 300, 768, 448), (384, 288))
        self.assertEqual(fmt.reference_size(1920, 1080, 768, 448), (768, 448))
        self.assertEqual(fmt.reference_size(1000, 2000, 768, 448, "max"), (2048, 4096))
        with self.assertRaises(ValueError):
            fmt.reference_size(100, 1000, 768, 448)

    def test_window_plan(self):
        m = manifest("video", frames=107)           # the longest clip under 5 s on the grid
        self.assertEqual(fmt.window_plan(m, 107), {"latent_t": 32, "text_blocks": [0, 1, 2, 3, 4], "cut": False})
        cut = fmt.window_plan(m, 56)                # 56 = 17*3+5 -> 2.33 s
        self.assertEqual((cut["latent_t"], cut["cut"]), (17, True))
        self.assertEqual(cut["text_blocks"], [0, 1, 2])
        self.assertFalse(fmt.window_plan(manifest(), 56)["cut"])
        with self.assertRaises(ValueError):
            fmt.window_plan(m, 60)


class Reader(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, self.dir, True)

    def test_info_for_a_good_pack(self):
        write_pack(self.dir / "p", manifest("video", "motion", frames=107, size=(256, 224), src=(256, 224)))
        info = rp.pack_info_ng(self.dir / "p")
        self.assertTrue(info["ok"], info)
        self.assertEqual((info["kind"], info["role"], info["frames"], info["width"]), ("video", "motion", 107, 256))

    def test_unusable_files_say_why_and_never_raise(self):
        (self.dir / "junk").write_bytes(b"hello")
        self.assertIn("safetensors", rp.pack_info_ng(self.dir / "junk")["reason"])
        self.assertIn("No such file", rp.pack_info_ng(self.dir / "none")["reason"])
        write_pack(self.dir / "notensors", manifest(), tensors=False)
        self.assertIn("missing", rp.pack_info_ng(self.dir / "notensors")["reason"])
        m = manifest(); write_pack(self.dir / "p", m)
        h = json.dumps({"__metadata__": {}}).encode()
        (self.dir / "nometa").write_bytes(struct.pack("<Q", len(h)) + h)
        self.assertIn("no RefPack manifest", rp.pack_info_ng(self.dir / "nometa")["reason"])

    def test_tensor_shape_mismatch_is_caught(self):
        m = manifest(); write_pack(self.dir / "p", m)
        raw = (self.dir / "p").read_bytes(); n = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8:8 + n]); header["latent"]["shape"][3] = 99
        h = json.dumps(header).encode(); (self.dir / "p").write_bytes(struct.pack("<Q", len(h)) + h)
        self.assertIn("expected", rp.pack_info_ng(self.dir / "p")["reason"])

    def test_fits_render(self):
        # source 1024x768 at a 768x448 render encodes at 672x512 -> pack made at 512x384 does not fit
        write_pack(self.dir / "ok", manifest(size=(672, 512)))
        write_pack(self.dir / "old", manifest(size=(512, 384)))
        self.assertEqual(rp.fits_render_ng(self.dir / "ok", 768, 448), "")
        self.assertIn("make the pack again", rp.fits_render_ng(self.dir / "old", 768, 448))
        self.assertNotEqual(rp.fits_render_ng(self.dir / "absent", 768, 448), "")


if __name__ == "__main__":
    unittest.main()
