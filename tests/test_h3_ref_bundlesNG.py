"""Unit tests for reference bundles (h3_ref_bundlesNG.py) and their routes. No model runs; the library is a temp dir.

Run with: python3 -m unittest tests.test_h3_ref_bundlesNG -v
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
import h3_ref_bundlesNG as B
from routes.h3RefAssetsNG import h3RefAssetsNG_bp


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        p = mock.patch.dict(os.environ, {"LTX_H3_REF_ASSETS": str(self.dir / "lib")})
        p.start(); self.addCleanup(p.stop)
        A.save_asset_ng("knight", "character", b"x", "k.png")
        A.save_asset_ng("castle", "location", b"x", "c.png")
        A.save_asset_ng("fight", "motion", b"x", "f.mp4")


class Bundles(Base):
    def test_save_list_resolve_delete_keeps_order(self):
        e = B.save_bundle_ng("Knight_Castle", ["castle", "knight", "fight"], "a test")
        self.assertEqual((e["name"], e["assets"], e["ok"]), ("Knight_Castle", ["castle", "knight", "fight"], True))
        self.assertEqual(e["kinds"], {"image": 2, "video": 1})
        self.assertEqual([b["name"] for b in B.list_bundles_ng()], ["Knight_Castle"])
        self.assertEqual(B.resolve_bundle_ng("Knight_Castle")["description"], "a test")
        self.assertTrue(B.delete_bundle_ng("Knight_Castle"))
        self.assertEqual(B.list_bundles_ng(), [])
        self.assertFalse(B.delete_bundle_ng("Knight_Castle"))

    def test_bundle_folder_is_not_an_asset_and_deleting_a_bundle_keeps_assets(self):
        B.save_bundle_ng("b", ["knight"])
        self.assertEqual(sorted(a["name"] for a in A.list_assets_ng()), ["castle", "fight", "knight"])
        B.delete_bundle_ng("b")
        self.assertEqual(len(A.list_assets_ng()), 3)

    def test_refuses_bad_input_and_writes_nothing(self):
        for name, names in [("bad name", ["knight"]), ("../x", ["knight"]), ("ok", []), ("ok", "knight"),
                            ("ok", ["knight", "knight"]), ("ok", ["nobody"])]:
            with self.assertRaises(ValueError, msg=(name, names)):
                B.save_bundle_ng(name, names)
        self.assertEqual(B.list_bundles_ng(), [])
        self.assertEqual(list(B.bundles_dir_ng().glob("*")) if B.bundles_dir_ng().exists() else [], [])

    def test_tray_limits(self):
        for i in range(4):
            A.save_asset_ng(f"clip{i}", "", b"x", f"c{i}.mp4")
        with self.assertRaisesRegex(ValueError, "at most 9 pictures and 3 clips"):
            B.save_bundle_ng("toomany", [f"clip{i}" for i in range(4)])

    def test_duplicate_name_refused_and_original_kept(self):
        B.save_bundle_ng("dup", ["knight"])
        with self.assertRaisesRegex(ValueError, "already exists"):
            B.save_bundle_ng("dup", ["castle"])
        self.assertEqual(B.resolve_bundle_ng("dup")["assets"], ["knight"])

    def test_deleted_asset_makes_the_bundle_unusable_not_gone(self):
        B.save_bundle_ng("b", ["knight", "castle"])
        A.delete_asset_ng("castle")
        e = B.list_bundles_ng()[0]
        self.assertFalse(e["ok"])
        self.assertEqual(e["missing"], ["castle"])
        self.assertIn("castle", e["reason"])
        self.assertIsNone(B.resolve_bundle_ng("b"))
        self.assertTrue(B.delete_bundle_ng("b"))

    def test_unreadable_file_is_listed_unusable(self):
        B.save_bundle_ng("b", ["knight"])
        (B.bundles_dir_ng() / "b.json").write_text("{not json")
        e = B.list_bundles_ng()[0]
        self.assertFalse(e["ok"])


class Routes(Base):
    def setUp(self):
        super().setUp()
        app = Flask(__name__)
        app.register_blueprint(h3RefAssetsNG_bp)
        self.c = app.test_client()

    def test_roundtrip(self):
        r = self.c.post("/api/ng/h3/ref-bundles", json={"name": "kc", "assets": ["knight", "castle"]})
        self.assertEqual(r.status_code, 201)
        self.assertEqual(r.get_json()["assets"], ["knight", "castle"])
        got = self.c.get("/api/ng/h3/ref-bundles").get_json()["bundles"]
        self.assertEqual([b["name"] for b in got], ["kc"])
        self.assertEqual(self.c.delete("/api/ng/h3/ref-bundles/kc").status_code, 200)
        self.assertEqual(self.c.delete("/api/ng/h3/ref-bundles/kc").status_code, 404)

    def test_bad_post_is_400_with_a_sentence(self):
        r = self.c.post("/api/ng/h3/ref-bundles", json={"name": "kc", "assets": ["nobody"]})
        self.assertEqual(r.status_code, 400)
        self.assertIn("nobody", r.get_json()["error"])
        self.assertEqual(self.c.post("/api/ng/h3/ref-bundles", data="not json").status_code, 400)


if __name__ == "__main__":
    unittest.main()
