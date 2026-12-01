"""Unit tests for making a RefPack from a library asset (h3_refpack_makeNG.py) and its route. The subprocess is
faked: no model runs.

Run with: python3 -m unittest tests.test_h3_refpack_makeNG -v
"""

import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask

import h3_ref_assetsNG as assets
import h3_refpack_makeNG as mk
from routes.h3RefAssetsNG import h3RefAssetsNG_bp
from tests.test_h3_refpackNG import manifest, write_pack


class FakeProc:
    def __init__(self, lines, code, write=None):
        self.stdout = io.StringIO("".join(l + "\n" for l in lines))
        self.code, self.write = code, write

    def wait(self):
        if self.write:
            self.write()
        return self.code


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        p = mock.patch.dict(os.environ, {"LTX_H3_REF_ASSETS": str(self.tmp / "lib")})
        p.start(); self.addCleanup(p.stop)
        self.queued = {}

        def fake_start(task, label, run, meta=None):
            self.queued = dict(task=task, label=label, run=run, meta=meta)
            return SimpleNamespace(job_id="p1", meta=meta)

        (self.tmp / "scripts").mkdir()
        (self.tmp / "scripts" / "make_refpack.py").write_text("#")
        for target, name, val in (
                (mk, "script_path_ng", lambda: self.tmp / "scripts" / "make_refpack.py"),
                (mk.h3, "_resolve_h3_python_ng", lambda c: "/venv/bin/python"),
                (mk.h3, "_resolve_h3_compact_root_ng", lambda c: "/models/ddalcu-q8"),
                (mk.h3_jobs, "start_task_job_ng", fake_start)):
            p = mock.patch.object(target, name, val); p.start(); self.addCleanup(p.stop)
        assets.save_asset_ng("knight", "character", b"png", "k.png")
        assets.save_asset_ng("dance", "motion", b"mp4", "d.mp4")
        self.folder = self.tmp / "lib" / "knight"

    def run_job(self, proc, name="knight", **kw):
        mk.start_pack_job_ng(name, **kw)
        log = []
        job = SimpleNamespace(job_dir=self.tmp / "job", cancelled=False, _proc=None,
                              append_log=log.append, log_tail=lambda n: log[-n:])
        with mock.patch.object(mk.subprocess, "Popen", return_value=proc) as popen:
            try:
                return self.queued["run"](job), popen
            except RuntimeError as e:
                return e, popen


class Validate(Base):
    def test_refusals(self):
        for args, text in ((("ghost", 768, 448, 121, "match"), "no asset named"),
                           (("knight", "x", 448, 121, "match"), "whole numbers"),
                           (("knight", 770, 448, 121, "match"), "multiple"),
                           (("knight", 768, 448, 121, "huge"), "size must be"),
                           (("dance", 768, 448, 10, "match"), "between 22 and 361")):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, text):
                mk.validate_ng(*args)

    def test_a_missing_script_is_reported_at_once(self):
        (self.tmp / "scripts" / "make_refpack.py").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "make_refpack"):
            mk.start_pack_job_ng("knight")


class Run(Base):
    def good_pack(self):
        write_pack(self.folder / "pack.safetensors", manifest(role="character", size=(672, 512)))

    def test_queues_a_refpack_task(self):
        mk.start_pack_job_ng("knight", 768, 448)
        self.assertEqual((self.queued["task"], self.queued["meta"]["name"], self.queued["meta"]["width"]),
                         ("refpack", "knight", 768))

    def test_the_command_encodes_the_asset_into_its_own_folder(self):
        result, popen = self.run_job(FakeProc(["wrote"], 0, write=self.good_pack), width=768, height=448)
        self.assertIsNone(result)
        cmd = popen.call_args.args[0]
        self.assertEqual(cmd[2], str(self.folder / "source.png"))
        for flag, want in (("--name", "knight"), ("--role", "character"), ("--out", str(self.folder)),
                           ("--width", "768"), ("--height", "448"), ("--num-frames", "124"), ("--size", "match"),
                           ("--compact-root", "/models/ddalcu-q8")):
            self.assertEqual(cmd[cmd.index(flag) + 1], want, flag)

    def test_failures_say_why(self):
        result, _ = self.run_job(FakeProc(["boom"], 2))
        self.assertIn("exit 2", str(result))
        result, _ = self.run_job(FakeProc([], 0))   # exit 0 but no pack written
        self.assertIsInstance(result, RuntimeError)

    def test_the_library_shows_the_new_pack(self):
        self.run_job(FakeProc([], 0, write=self.good_pack))
        self.assertTrue(assets.resolve_asset_ng("knight")["pack"]["ok"])


class Route(Base):
    def setUp(self):
        super().setUp()
        app = Flask(__name__); app.register_blueprint(h3RefAssetsNG_bp)
        self.c = app.test_client()

    def test_queues_with_defaults_and_with_a_chosen_canvas(self):
        r = self.c.post("/api/ng/h3/ref-assets/knight/pack")
        self.assertEqual((r.status_code, r.get_json()), (202, {"job_id": "p1"}))
        self.assertEqual((self.queued["meta"]["width"], self.queued["meta"]["height"]), (768, 448))
        self.c.post("/api/ng/h3/ref-assets/knight/pack", json={"width": 1024, "height": 576})
        self.assertEqual(self.queued["meta"]["width"], 1024)

    def test_errors_map_to_400_and_404(self):
        self.assertEqual(self.c.post("/api/ng/h3/ref-assets/ghost/pack").status_code, 400)
        (self.tmp / "scripts" / "make_refpack.py").unlink()
        self.assertEqual(self.c.post("/api/ng/h3/ref-assets/knight/pack").status_code, 404)

    def test_the_listing_hides_paths_but_shows_the_pack(self):
        write_pack(self.folder / "pack.safetensors", manifest(size=(672, 512)))
        a = [x for x in self.c.get("/api/ng/h3/ref-assets").get_json()["assets"] if x["name"] == "knight"][0]
        self.assertNotIn("pack_path", a); self.assertNotIn("path", a); self.assertTrue(a["pack"]["ok"])


if __name__ == "__main__":
    unittest.main()
