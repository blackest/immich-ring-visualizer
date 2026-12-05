"""Tests for reading ComfyUI RefPack files (h3_refpack_comfyNG.py). The files are built by hand in the layout
described by ComfyUI-RefPacks/storage.py (safetensors, manifest under 'bexplains_refpack'); no torch needed.
NOT checked against a real file from ComfyUI: none exists on this machine.

Run with: python3 -m unittest tests.test_h3_refpack_comfyNG -v
"""

import json
import os
import struct
import sys
import tempfile
import unittest
from array import array
from io import BytesIO
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h3_refpack_comfyNG as C

DTYPE_BYTES = {"F32": 4, "F16": 2, "U8": 1}


def write_pack(path, entries, tensors, meta_key=C.META_KEY):
    """entries: manifest records; tensors: {key: (dtype, shape, raw bytes)}."""
    header, blobs, pos = {}, [], 0
    for key, (dtype, shape, raw) in tensors.items():
        header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [pos, pos + len(raw)]}
        blobs.append(raw)
        pos += len(raw)
    header["__metadata__"] = {meta_key: json.dumps({"format": "bexplains.refpack", "version": 1, "entries": entries})}
    h = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def f32(vals):
    return array("f", vals).tobytes()


class Importer(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.path = Path(self.d.name) / "p.safetensors"

    def test_picture_entry_is_recovered_with_its_pixels_and_role(self):
        # 2x1 picture: pure red, then half grey (0.5 -> 128)
        vals = [1.0, 0.0, 0.0, 0.5, 0.5, 0.5]
        write_pack(self.path, [{"kind": "image", "name": "Burgundy Model", "role": "character",
                                "vision_key": "references.0.vision"}],
                   {"references.0.vision": ("F32", [1, 1, 2, 3], f32(vals))})
        info = C.inspect_ng(self.path)
        self.assertTrue(info["ok"])
        self.assertEqual([(e["kind"], e["importable"], e["role"]) for e in info["entries"]], [("image", True, "character")])
        pics = C.extract_pictures_ng(self.path, prefix="bex")
        self.assertEqual(len(pics), 1)
        self.assertEqual((pics[0]["name"], pics[0]["role"], pics[0]["width"], pics[0]["height"]),
                         ("bex_Burgundy_Model", "character", 2, 1))
        from PIL import Image
        im = Image.open(BytesIO(pics[0]["png"])).convert("RGB")
        self.assertEqual((im.getpixel((0, 0)), im.getpixel((1, 0))), ((255, 0, 0), (128, 128, 128)))

    def test_half_float_and_byte_pictures(self):
        h = struct.pack("<3e", 1.0, 0.0, 0.25)
        write_pack(self.path, [{"kind": "image", "name": "a", "vision_key": "k"}], {"k": ("F16", [1, 1, 1, 3], h)})
        pic = C.extract_pictures_ng(self.path)[0]
        from PIL import Image
        self.assertEqual(Image.open(BytesIO(pic["png"])).convert("RGB").getpixel((0, 0)), (255, 0, 64))
        write_pack(self.path, [{"kind": "image", "name": "a", "vision_key": "k"}], {"k": ("U8", [1, 1, 1, 3], bytes([9, 8, 7]))})
        pic = C.extract_pictures_ng(self.path)[0]
        self.assertEqual(Image.open(BytesIO(pic["png"])).convert("RGB").getpixel((0, 0)), (9, 8, 7))

    def test_clip_and_audio_entries_are_skipped_with_a_reason(self):
        write_pack(self.path, [{"kind": "video", "name": "dance", "role": "motion", "vision_key": "v"},
                               {"kind": "audio", "name": "voice"},
                               {"kind": "image", "name": "me", "vision_key": "i"}],
                   {"v": ("F32", [4, 1, 1, 3], f32([0.0] * 12)), "i": ("F32", [1, 1, 1, 3], f32([0.1, 0.2, 0.3]))})
        info = C.inspect_ng(self.path)
        self.assertEqual([e["importable"] for e in info["entries"]], [False, False, True])
        self.assertIn("original clip", info["entries"][0]["why"])
        self.assertEqual([p["name"] for p in C.extract_pictures_ng(self.path)], ["me"])

    def test_unknown_role_is_dropped_and_names_are_cleaned(self):
        write_pack(self.path, [{"kind": "image", "name": "../Evil name!", "role": "wizard", "vision_key": "i"}],
                   {"i": ("F32", [1, 1, 1, 3], f32([0, 0, 0]))})
        pic = C.extract_pictures_ng(self.path)[0]
        self.assertEqual(pic["role"], "")
        self.assertRegex(pic["name"], r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

    def test_bad_files_are_explained_not_raised(self):
        self.path.write_bytes(b"not a pack at all")
        self.assertFalse(C.inspect_ng(self.path)["ok"])
        write_pack(self.path, [], {}, meta_key="something_else")
        self.assertIn("not a ComfyUI RefPack", C.inspect_ng(self.path)["reason"])
        write_pack(self.path, [], {}, meta_key=C.REFS_META_KEY)
        self.assertIn("bundle", C.inspect_ng(self.path)["reason"])
        self.assertFalse(C.inspect_ng(Path(self.d.name) / "missing")["ok"])
        with self.assertRaises(ValueError):
            C.extract_pictures_ng(self.path)

    def test_truncated_tensor_data_is_refused(self):
        write_pack(self.path, [{"kind": "image", "name": "a", "vision_key": "k"}], {"k": ("F32", [1, 1, 1, 3], f32([0, 0, 0]))})
        self.path.write_bytes(self.path.read_bytes()[:-5])
        with self.assertRaisesRegex(ValueError, "cut short"):
            C.extract_pictures_ng(self.path)


class Route(unittest.TestCase):
    def setUp(self):
        from unittest import mock
        from flask import Flask
        from routes.h3RefAssetsNG import h3RefAssetsNG_bp
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        p = mock.patch.dict(os.environ, {"LTX_H3_REF_ASSETS": str(Path(self.d.name) / "lib")})
        p.start(); self.addCleanup(p.stop)
        app = Flask(__name__); app.register_blueprint(h3RefAssetsNG_bp)
        self.c = app.test_client()
        self.path = Path(self.d.name) / "p.safetensors"

    def post(self, prefix="bex"):
        return self.c.post("/api/ng/h3/ref-assets/import-comfy", data={"prefix": prefix, "file": (BytesIO(self.path.read_bytes()), "p.safetensors")},
                           content_type="multipart/form-data")

    def test_import_makes_assets_and_reports_skips(self):
        write_pack(self.path, [{"kind": "image", "name": "me", "role": "character", "vision_key": "i"},
                               {"kind": "video", "name": "dance", "role": "motion", "vision_key": "v"}],
                   {"i": ("F32", [1, 1, 1, 3], f32([0.1, 0.2, 0.3])), "v": ("F32", [2, 1, 1, 3], f32([0.0] * 6))})
        r = self.post()
        self.assertEqual(r.status_code, 201)
        j = r.get_json()
        self.assertEqual([(a["name"], a["role"]) for a in j["imported"]], [("bex_me", "character")])
        self.assertEqual([s["name"] for s in j["skipped"]], ["dance"])
        listed = self.c.get("/api/ng/h3/ref-assets").get_json()["assets"]
        self.assertEqual([(a["name"], a["kind"], a["ok"]) for a in listed], [("bex_me", "image", True)])
        again = self.post().get_json()           # the same names already exist: skipped with the reason, nothing overwritten
        self.assertEqual(again["imported"], [])
        self.assertIn("already exists", [s for s in again["skipped"] if s["name"] == "bex_me"][0]["why"])

    def test_bad_upload_is_400(self):
        self.path.write_bytes(b"nope")
        r = self.post()
        self.assertEqual(r.status_code, 400)
        self.assertIn("safetensors", r.get_json()["error"])
        self.assertEqual(self.c.post("/api/ng/h3/ref-assets/import-comfy").status_code, 400)


if __name__ == "__main__":
    unittest.main()
