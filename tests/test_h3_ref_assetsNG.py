"""Unit tests for the named reference asset library (h3_ref_assetsNG.py) and its routes. Nothing runs a
model; the library folder is a temp dir.

Run with: python3 -m unittest tests.test_h3_ref_assetsNG -v
"""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask

import h3_ref_assetsNG as A
from routes.h3RefAssetsNG import h3RefAssetsNG_bp


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        p = mock.patch.dict(os.environ, {"LTX_H3_REF_ASSETS": str(self.dir / "lib")})
        p.start(); self.addCleanup(p.stop)


class Library(Base):
    def test_save_list_resolve_delete(self):
        e = A.save_asset_ng("Me_as_Knight", "Character 2", b"png", "me.PNG")
        self.assertEqual((e["name"], e["kind"], e["role"], e["ok"]), ("Me_as_Knight", "image", "character", True))
        self.assertEqual([x["name"] for x in A.list_assets_ng()], ["Me_as_Knight"])
        self.assertEqual(Path(A.resolve_asset_ng("Me_as_Knight")["path"]).read_bytes(), b"png")
        self.assertTrue(A.delete_asset_ng("Me_as_Knight"))
        self.assertEqual(A.list_assets_ng(), [])
        self.assertFalse(A.delete_asset_ng("Me_as_Knight"))

    def test_role_is_stored_without_number_and_may_be_empty(self):
        self.assertEqual(A.save_asset_ng("a", "outfit:2", b"x", "a.jpg")["role"], "outfit")
        self.assertEqual(A.save_asset_ng("b", "", b"x", "b.jpg")["role"], "")

    def test_motion_needs_a_clip(self):
        with self.assertRaisesRegex(ValueError, "motion"):
            A.save_asset_ng("m", "motion", b"x", "m.png")
        self.assertEqual(A.save_asset_ng("m", "motion", b"x", "m.mp4")["kind"], "video")

    def test_refuses_bad_input_and_leaves_nothing(self):
        for name, role, data, fn in [("bad name", "", b"x", "a.png"), ("../x", "", b"x", "a.png"),
                                      ("ok", "wizard", b"x", "a.png"), ("ok", "", b"", "a.png"),
                                      ("ok", "", b"x", "a.txt")]:
            with self.assertRaises(ValueError, msg=(name, role, fn)):
                A.save_asset_ng(name, role, data, fn)
        self.assertEqual(A.list_assets_ng(), [])
        self.assertEqual([p.name for p in (self.dir / "lib").iterdir()] if (self.dir / "lib").exists() else [], [])

    def test_duplicate_name_refused_and_original_kept(self):
        A.save_asset_ng("dup", "", b"one", "a.png")
        with self.assertRaisesRegex(ValueError, "already exists"):
            A.save_asset_ng("dup", "", b"two", "a.png")
        self.assertEqual(Path(A.resolve_asset_ng("dup")["path"]).read_bytes(), b"one")

    def test_size_cap(self):
        with mock.patch.object(A, "MAX_BYTES", 3):
            with self.assertRaisesRegex(ValueError, "at most"):
                A.save_asset_ng("big", "", b"abcd", "a.png")

    def test_broken_folders_are_listed_unusable_not_resolved(self):
        lib = self.dir / "lib"; (lib / "empty").mkdir(parents=True)
        A.save_asset_ng("good", "", b"x", "g.png")
        (lib / "good" / "source.png").unlink()
        got = {e["name"]: e for e in A.list_assets_ng()}
        self.assertFalse(got["empty"]["ok"]); self.assertFalse(got["good"]["ok"])
        self.assertIsNone(A.resolve_asset_ng("good"))
        self.assertFalse(A.delete_asset_ng("../lib"))

    def test_meta_cannot_point_outside_its_folder(self):
        A.save_asset_ng("esc", "", b"x", "e.png")
        meta = self.dir / "lib" / "esc" / "asset.json"
        meta.write_text(meta.read_text().replace("source.png", "../esc/source.png"))
        self.assertFalse(A.list_assets_ng()[0]["ok"])


class Packs(Base):
    def make(self, name, role, fn="a.png", pack=True, kind_size=(672, 512)):
        from tests.test_h3_refpackNG import manifest, write_pack
        A.save_asset_ng(name, role, b"src", fn)
        if pack:
            kind = "video" if fn.endswith(".mp4") else "image"
            write_pack(self.dir / "lib" / name / "pack.safetensors",
                       manifest(kind, role, size=kind_size, frames=107 if kind == "video" else None))

    def test_an_asset_reports_its_pack(self):
        self.make("with", "character"); self.make("without", "character", pack=False)
        got = {e["name"]: e for e in A.list_assets_ng()}
        self.assertTrue(got["with"]["pack"]["ok"]); self.assertEqual(got["with"]["pack"]["width"], 672)
        self.assertIsNone(got["without"]["pack"])

    def test_a_broken_pack_says_why(self):
        self.make("bad", "", pack=False)
        (self.dir / "lib" / "bad" / "pack.safetensors").write_bytes(b"junk")
        self.assertFalse(A.list_assets_ng()[0]["pack"]["ok"])
        with self.assertRaisesRegex(ValueError, "unusable"):
            A.pack_references_ng(["bad"])

    def test_pack_references_in_order_with_kind_suffixes(self):
        self.make("me", "character"); self.make("dance", "motion", "d.mp4"); self.make("me2", "character")
        refs_out, base = A.pack_references_ng(["me", "dance", "me2"])
        self.assertEqual([s for _b, s in refs_out], [".pack-image.safetensors", ".pack-video.safetensors", ".pack-image.safetensors"])
        self.assertEqual(base, ["character", "motion", "character"])
        self.assertEqual(A.numbered_roles_ng(base + [""]), ["character 1", "motion 1", "character 2", ""])

    def test_unknown_asset_and_missing_pack(self):
        self.make("nopack", "", pack=False)
        for name, text in (("ghost", "no asset named"), ("nopack", "no pack yet")):
            with self.assertRaisesRegex(ValueError, text):
                A.pack_references_ng([name])


class Routes(Base):
    def setUp(self):
        super().setUp()
        app = Flask(__name__); app.register_blueprint(h3RefAssetsNG_bp)
        self.c = app.test_client()

    def post(self, name="k", role="character", fn="k.png", data=b"png"):
        import io
        return self.c.post("/api/ng/h3/ref-assets", data={"name": name, "role": role,
                           "file": (io.BytesIO(data), fn)}, content_type="multipart/form-data")

    def test_round_trip(self):
        r = self.post(); self.assertEqual(r.status_code, 201); self.assertNotIn("path", r.get_json())
        lst = self.c.get("/api/ng/h3/ref-assets").get_json()["assets"]
        self.assertEqual([a["name"] for a in lst], ["k"]); self.assertNotIn("path", lst[0])
        self.assertEqual(self.c.get("/api/ng/h3/ref-assets/k/file").data, b"png")
        self.assertEqual(self.c.delete("/api/ng/h3/ref-assets/k").status_code, 200)
        self.assertEqual(self.c.get("/api/ng/h3/ref-assets/k/file").status_code, 404)
        self.assertEqual(self.c.delete("/api/ng/h3/ref-assets/k").status_code, 404)

    def test_errors_are_400_with_a_sentence(self):
        self.assertEqual(self.post(role="wizard").status_code, 400)
        self.assertIn("role", self.post(role="wizard").get_json()["error"])
        self.assertEqual(self.c.post("/api/ng/h3/ref-assets", data={"name": "x"}).status_code, 400)

    def test_file_route_only_serves_listed_names(self):
        self.assertEqual(self.c.get("/api/ng/h3/ref-assets/..%2Fx/file").status_code, 404)


if __name__ == "__main__":
    unittest.main()
