"""Unit tests for H3 `--ref2va-reference` (h3_referencesNG.py): what is refused, the runner arguments, the
job queue storing the uploaded pictures and clips, the /generate fields, and the health flag.
Nothing renders and no real model files are read.

Run with: python3 -m unittest tests.test_h3_referencesNG -v
"""

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask

import h3_engineNG as eng
import h3_jobsNG as jobs
import h3_referencesNG as refs
import routes.h3NG as h3_routes
from tests.test_h3_tristepNG import _Base, RUNNER

REF_RUNNER = RUNNER + "--ref2va-reference PICTURE|CLIP\n--ref2va-reference-size match|max\n"


class _RefBase(_Base):
    def setUp(self):
        super().setUp()
        self.runner.write_text(REF_RUNNER)
        self.pic = self.tmp / "portrait.png"
        self.pic.write_bytes(b"png")
        self.clip = self.tmp / "scene.mp4"
        self.clip.write_bytes(b"mp4")

    def _validate(self, paths=None, size="match", **kw):
        args = dict(model="h3ref", image_path=None, runner=str(self.runner))
        args.update(kw)
        return refs.validate_references_ng([str(self.pic), str(self.clip)] if paths is None else paths,
                                           size, **args)


class ValidationTests(_RefBase):
    def test_none_is_always_fine(self):
        self.assertEqual(self._validate([], model="h3q8"), [])

    def test_a_picture_and_a_clip_pass_in_order(self):
        self.assertEqual(self._validate(), [str(self.pic), str(self.clip)])

    def test_refusals(self):
        for kw, text in (
                (dict(model="h3q8"), "Ref2VA"),
                (dict(image_path="keyframe"), "first, last or keyframe"),
                (dict(last_frame_path="last"), "first, last or keyframe"),
                (dict(keyframes=[("a", "1")]), "first, last or keyframe"),
                (dict(extend_from="x"), "extending"),
                (dict(refmods=[{"path": "r"}]), "RefMod"),
                (dict(turbo=True), "Turbo"),
                (dict(v13=True), "Turbo"),
                (dict(chain_windows=2), "single 5 s window"),
                (dict(size="huge"), "size must be")):
            with self.subTest(kw=kw):
                with self.assertRaisesRegex(ValueError, text):
                    self._validate(**kw)

    def test_a_runner_without_the_flag_is_refused(self):
        self.runner.write_text(RUNNER)
        with self.assertRaisesRegex(ValueError, "no --ref2va-reference support"):
            self._validate()

    def test_limits_and_unknown_files(self):
        many = [str(self.pic)] * (refs.MAX_PICTURES + 1)
        with self.assertRaisesRegex(ValueError, "at most 9 picture"):
            self._validate(many)
        with self.assertRaisesRegex(ValueError, "at most 3 clip"):
            self._validate([str(self.clip)] * 4)
        with self.assertRaisesRegex(ValueError, "picture or a clip"):
            self._validate([str(self.tmp / "notes.txt")])
        with self.assertRaises(FileNotFoundError):
            self._validate([str(self.tmp / "gone.png")])
        self.assertEqual(self._validate([str(self.tmp / "gone.png")], check_files=False),
                         [str(self.tmp / "gone.png")])

    def test_kind_and_extension(self):
        self.assertEqual((refs.kind_of_ng("a.PNG"), refs.kind_of_ng("b.mov"), refs.kind_of_ng("c.wav")),
                         ("image", "video", None))
        self.assertEqual(refs.clean_ext_ng("Face.JPG"), ".jpg")
        with self.assertRaises(ValueError):
            refs.clean_ext_ng("face")


class PackTests(_RefBase):
    """Saved RefPacks ride the same reference path as files; the stored name carries the kind."""

    def setUp(self):
        super().setUp()
        self.runner.write_text(REF_RUNNER + "--ref2va-pack PACK\n")
        self.p_img = self.tmp / "reference_0.pack-image.safetensors"
        self.p_vid = self.tmp / "reference_1.pack-video.safetensors"
        for p in (self.p_img, self.p_vid):
            p.write_bytes(b"x")

    def test_the_name_says_the_kind(self):
        self.assertEqual((refs.kind_of_ng("reference_0.pack-image.safetensors"),
                          refs.kind_of_ng("reference_1.PACK-VIDEO.safetensors"),
                          refs.kind_of_ng("model.safetensors")), ("image", "video", None))
        self.assertTrue(refs.is_pack_ng("x.pack-image.safetensors"))
        self.assertFalse(refs.is_pack_ng("x.png"))
        self.assertEqual(refs.pack_suffix_ng("video"), ".pack-video.safetensors")

    def test_packs_pass_and_get_their_own_flag(self):
        paths = [str(self.p_img), str(self.p_vid)]
        self.assertEqual(self._validate(paths), paths)
        self.assertEqual(refs.reference_argv_ng(paths), ["--ref2va-pack", paths[0], "--ref2va-pack", paths[1]])
        self.assertEqual(refs.reference_argv_ng(paths[:1], "max"),
                         ["--ref2va-pack", paths[0], "--ref2va-reference-size", "max"])

    def test_packs_and_files_do_not_mix(self):
        with self.assertRaisesRegex(ValueError, "do not mix"):
            self._validate([str(self.p_img), str(self.pic)])

    def test_an_old_runner_without_the_flag_is_refused(self):
        self.runner.write_text(REF_RUNNER)
        with self.assertRaisesRegex(ValueError, "no --ref2va-pack"):
            self._validate([str(self.p_img)])

    def test_the_same_limits_apply_and_faces_mode_refuses_a_pack(self):
        with self.assertRaisesRegex(ValueError, "at most 3 clip"):
            self._validate([str(self.p_vid)] * 4)
        with self.assertRaisesRegex(ValueError, "faces mode"):
            self._validate([str(self.p_img)], model="h3q8", mode="faces")


class PackEngineTests(_RefBase):
    def setUp(self):
        super().setUp()
        from tests.test_h3_refpackNG import manifest, write_pack
        self.runner.write_text(REF_RUNNER + "--ref2va-pack PACK\n")
        self.good = self.tmp / "reference_0.pack-image.safetensors"
        self.stale = self.tmp / "reference_1.pack-image.safetensors"
        write_pack(self.good, manifest(size=(672, 512)))   # what a 1024x768 source gets at 768x448
        write_pack(self.stale, manifest(size=(512, 384)))

    def test_the_command_carries_the_pack_flag(self):
        cmd = self._cmd(references=[str(self.good)], width=768, height=448)
        self.assertEqual(self._value(cmd, "--ref2va-pack"), str(self.good))
        self.assertNotIn("--ref2va-reference", cmd)

    def test_a_pack_made_for_another_size_is_refused_before_the_runner_starts(self):
        with self.assertRaisesRegex(ValueError, "make the pack again"):
            self._cmd(references=[str(self.stale)], width=768, height=448)


class ArgvTests(_RefBase):
    def test_one_flag_per_file_in_order_and_size_only_when_not_match(self):
        self.assertEqual(refs.reference_argv_ng(["a.png", "b.mp4"]),
                         ["--ref2va-reference", "a.png", "--ref2va-reference", "b.mp4"])
        self.assertEqual(refs.reference_argv_ng(["a.png"], "max"),
                         ["--ref2va-reference", "a.png", "--ref2va-reference-size", "max"])
        self.assertEqual(refs.reference_argv_ng([], "max"), [])

    def test_engine_command_carries_them(self):
        cmd = self._cmd(references=[str(self.pic), str(self.clip)], tristep=True)
        flags = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--ref2va-reference"]
        self.assertEqual(flags, [str(self.pic), str(self.clip)])
        self.assertNotIn("--ref2va-reference-size", cmd)
        self.assertEqual(self._value(self._cmd(references=[str(self.pic)], reference_size="max"),
                                     "--ref2va-reference-size"), "max")

    def test_engine_writes_the_six_section_prompt_for_roles(self):
        cmd = self._cmd(prompt="<Character 1> walks.", references=[str(self.pic), str(self.clip)],
                        reference_roles=["character", "motion"], tristep=True)
        self.assertTrue(cmd[2].startswith("subject_definitions:\n<Subject 1> is the person in <Picture 1>"))
        self.assertIn("[Shot 1] <Subject 1> walks.", cmd[2])
        self.assertEqual(self._cmd(prompt="plain", references=[str(self.pic)], tristep=True)[2], "plain")

    def test_engine_without_references_adds_nothing(self):
        self.assertNotIn("--ref2va-reference", self._cmd())

    def test_engine_refuses_the_wrong_model(self):
        with self.assertRaisesRegex(ValueError, "Ref2VA"):
            self._cmd(model="h3q8", references=[str(self.pic)])

    def test_health_reports_support(self):
        self.assertTrue(eng.h3_health_ng("h3ref")["reference_supported"])
        self.runner.write_text(RUNNER)
        self.assertFalse(eng.h3_health_ng("h3ref")["reference_supported"])


class JobTests(_RefBase):
    def setUp(self):
        super().setUp()
        for target, name, val in (
                (jobs, "H3GEN_DIR", str(self.tmp / "gen")),
                (jobs, "_QUEUE", mock.MagicMock()),
                (jobs, "_ensure_worker_started", lambda: None),
                (jobs.h3, "_resolve_h3_runner_ng", lambda c: str(self.runner))):
            p = mock.patch.object(target, name, val)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(lambda: jobs._JOBS.clear())

    def _start(self, **kw):
        args = dict(image_bytes=None, image_ext=".jpg", prompt="p", duration_s=5.0, model="h3ref",
                    tristep=True, references=[(b"PNGDATA", ".png"), (b"MP4DATA", ".MP4")])
        args.update(kw)
        return jobs.start_h3_job_ng(**args)

    def test_files_are_stored_in_order_and_reported(self):
        job = self._start(reference_size="max")
        self.assertEqual(job.references, ["reference_0.png", "reference_1.mp4"])
        self.assertEqual((job.job_dir / "reference_0.png").read_bytes(), b"PNGDATA")
        self.assertEqual((job.job_dir / "reference_1.mp4").read_bytes(), b"MP4DATA")
        self.assertEqual((job.reference_size, jobs.job_status_ng(job.job_id)["references"]), ("max", 2))

    def test_a_job_without_references_says_zero(self):
        job = self._start(references=None)
        self.assertEqual(jobs.job_status_ng(job.job_id)["references"], 0)

    def test_bad_combinations_fail_the_post_synchronously(self):
        for kw, text in (
                (dict(model="h3q8"), "Ref2VA"),
                (dict(image_bytes=b"x"), "first, last or keyframe"),
                (dict(last_bytes=b"x"), "first, last or keyframe"),
                (dict(extend_bytes=b"x"), "extending"),
                (dict(turbo=True, tristep=False, model="h3ref"), "turbo"),
                (dict(duration_s=20.0), "single 5 s window"),
                (dict(references=[(b"x", ".txt")]), "picture"),
                (dict(reference_size="huge"), "size must be")):
            with self.subTest(kw=kw), self.assertRaisesRegex((ValueError, FileNotFoundError), text):
                self._start(**kw)
        self.assertEqual(jobs._JOBS, {})  # nothing queued, nothing written for a refused job

    def test_status_shows_the_roles_and_the_finished_tag_map(self):
        self.runner.write_text(REF_RUNNER + "--reference PICTURE\n--reference-size N\n")
        job = self._start(prompt="<Character 1> dances like <Motion 1>.", reference_roles=["character", "motion"])
        status = jobs.job_status_ng(job.job_id)
        self.assertEqual((status["reference_roles"], status["reference_map"]), (["character", "motion"], None))
        job.reference_map = "<Character 1> = <Subject 1> (character): <Picture 1>"
        self.assertEqual(jobs.job_status_ng(job.job_id)["reference_map"], job.reference_map)

    def test_roles_are_checked_and_kept(self):
        self.runner.write_text(REF_RUNNER + "--reference PICTURE\n--reference-size N\n")  # faces mode too
        job = self._start(prompt="<Character 1> dances like <Motion 1>.", reference_roles=["character", "motion"])
        self.assertEqual(job.reference_roles, ["character", "motion"])
        self.assertEqual(self._start(reference_roles=["", ""]).reference_roles, [])
        for kw, text in ((dict(reference_roles=["villain", ""]), "unknown reference role"),
                         (dict(reference_roles=["motion", ""]), "must be a clip"),
                         (dict(prompt="<Location 1>", reference_roles=["character", ""]), "<Location 1>"),
                         (dict(reference_roles=["character"]), "one role per reference"),
                         (dict(model="h3q8", reference_mode="faces", references=[(b"x", ".png")],
                               reference_roles=["character"]), "faces")):
            with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, text):
                self._start(**kw)


class RouteTests(_RefBase):
    def setUp(self):
        super().setUp()
        app = Flask(__name__)
        app.register_blueprint(h3_routes.h3NG_bp)
        self.client = app.test_client()

    def _post(self, **data):
        with mock.patch.object(h3_routes.h3_jobs, "start_h3_job_ng") as start:
            start.return_value = mock.Mock(job_id="j1")
            r = self.client.post("/api/ng/h3/generate", data={"prompt": "p", **data},
                                 content_type="multipart/form-data")
        return r, start

    def test_files_and_size_are_forwarded_in_order(self):
        import io
        r, start = self._post(model="h3ref", reference_size="MAX", reference_files=[
            (io.BytesIO(b"a"), "face.png"), (io.BytesIO(b"b"), "scene.mp4")])
        self.assertEqual(r.status_code, 202)
        kw = start.call_args.kwargs
        self.assertEqual(kw["references"], [(b"a", ".png"), (b"b", ".mp4")])
        self.assertEqual(kw["reference_size"], "max")

    def test_roles_are_forwarded_in_order(self):
        import io
        _r, start = self._post(model="h3ref", reference_roles=["character", "motion"], reference_files=[
            (io.BytesIO(b"a"), "face.png"), (io.BytesIO(b"b"), "dance.mp4")])
        self.assertEqual(start.call_args.kwargs["reference_roles"], ["character", "motion"])
        self.assertEqual(self._post()[1].call_args.kwargs["reference_roles"], [])

    def test_packs_by_name_become_references_with_numbered_roles(self):
        with mock.patch.object(h3_routes.h3_ref_assets, "pack_references_ng",
                               return_value=([(b"p", ".pack-image.safetensors"), (b"q", ".pack-image.safetensors")],
                                             ["character", "character"])) as pr:
            _r, start = self._post(model="h3ref", reference_packs=["a", "b"])
        pr.assert_called_once_with(["a", "b"])
        kw = start.call_args.kwargs
        self.assertEqual(kw["references"][0], (b"p", ".pack-image.safetensors"))
        self.assertEqual(kw["reference_roles"], ["character 1", "character 2"])

    def test_explicit_roles_win_and_files_do_not_mix_with_packs(self):
        import io
        with mock.patch.object(h3_routes.h3_ref_assets, "pack_references_ng",
                               return_value=([(b"p", ".pack-image.safetensors")], ["character"])):
            _r, start = self._post(model="h3ref", reference_packs=["a"], reference_roles=["outfit"])
            self.assertEqual(start.call_args.kwargs["reference_roles"], ["outfit"])
            r, _ = self._post(model="h3ref", reference_packs=["a"], reference_files=[(io.BytesIO(b"x"), "f.png")])
            self.assertEqual(r.status_code, 400)

    def test_an_unknown_pack_name_is_a_400(self):
        r, _ = self._post(model="h3ref", reference_packs=["ghost"])
        self.assertEqual(r.status_code, 400)
        self.assertIn("no asset named", r.get_json()["error"])

    def test_absent_means_none_and_match(self):
        _r, start = self._post()
        self.assertEqual(start.call_args.kwargs["references"], [])
        self.assertEqual(start.call_args.kwargs["reference_size"], "match")

    def test_a_refusal_comes_back_as_400(self):
        with mock.patch.object(h3_routes.h3_jobs, "start_h3_job_ng", side_effect=ValueError("nope")):
            r = self.client.post("/api/ng/h3/generate", data={"prompt": "p"})
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main()
