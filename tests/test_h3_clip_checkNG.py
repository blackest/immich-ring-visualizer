"""Unit tests for "Check this clip" (h3_clip_checkNG.py): frame picking, prompt splitting, reading the model's JSON,
and the describe -> judge -> confirm -> rewrite flow with the Qwen server and ffmpeg faked.

Run with: python3 -m unittest tests.test_h3_clip_checkNG -v
"""

import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h3_clip_checkNG as cc

PROMPT = ("integrated_multimodal_description: [Shot 1] A woman climbs out of the window onto an iron fire escape.\n"
          "overall_soundscape: Creaking metal.\nnon_diegetic_music: N/A")


class Helpers(unittest.TestCase):
    def test_indices_are_even_unique_and_in_range(self):
        got = cc.indices_ng(124, 16)
        self.assertEqual(got[0], 0)
        self.assertEqual(got[-1], 123)
        self.assertEqual(len(got), len(set(got)))
        self.assertEqual(got, sorted(got))

    def test_indices_over_a_stretch_and_tiny_counts(self):
        got = cc.indices_ng(124, 8, 40, 60)
        self.assertEqual((got[0], got[-1]), (40, 60))
        self.assertEqual(cc.indices_ng(5, 20), [0, 1, 2, 3, 4])
        self.assertEqual(cc.indices_ng(1, 8), [0])

    def test_visual_part_drops_field_name_and_sound_sections(self):
        self.assertEqual(cc.visual_part_ng(PROMPT), "[Shot 1] A woman climbs out of the window onto an iron fire escape.")

    def test_with_rewrite_keeps_sound_and_music(self):
        out = cc.with_rewrite_ng(PROMPT, "[Shot 1] She steps onto the landing.")
        self.assertTrue(out.startswith("integrated_multimodal_description: [Shot 1] She steps onto the landing."))
        self.assertIn("overall_soundscape: Creaking metal.", out)
        self.assertIn("non_diegetic_music: N/A", out)
        self.assertNotIn("climbs out", out)

    def test_json_found_inside_wrapping_text_and_bad_input(self):
        self.assertEqual(cc.json_ng('Sure:\n```json\n{"a": 1}\n```'), {"a": 1})
        self.assertIsNone(cc.json_ng("no json here"))
        self.assertIsNone(cc.json_ng('{"a": '))
        self.assertIsNone(cc.json_ng(None))

    def test_beats_are_cleaned(self):
        beats = cc._beats({"beats": [
            {"intended": "lands safely", "observed": "falls", "outcome": "FAILED", "frames": [3, "x", 5], "why": "no platform"},
            {"intended": "x", "outcome": "weird"},
            "junk", {"outcome": "achieved"}]})
        self.assertEqual([b["outcome"] for b in beats], ["failed", "unclear"])
        self.assertEqual(beats[0]["frames"], [3, 5])


class Describe(unittest.TestCase):
    NOTES = ("picture 1 (0.0 s): a woman stands at a window, supported by the floor.\n"
             "* Picture 2 (0.3 s): she is on the sill, gripping the frame.\n"
             "picture 9 (3.0 s): out of range, ignored\n"
             "ending: not visible after picture 2")

    def test_parse_notes_pairs_lines_with_pictures(self):
        by, ending = cc.parse_notes_ng(self.NOTES, 2)
        self.assertEqual(sorted(by), [1, 2])
        self.assertIn("gripping the frame", by[2])
        self.assertEqual(ending, "not visible after picture 2")

    def test_parse_notes_keeps_unnumbered_text_rather_than_hiding_it(self):
        by, ending = cc.parse_notes_ng("The woman falls out of the window.", 4)
        self.assertEqual(by, {})
        self.assertIn("falls out", ending)

    def run_describe(self, notes, busy=None):
        with mock.patch.object(cc, "target_ng", return_value=("/x/clip.mp4", PROMPT, "the clip")), \
                mock.patch.object(cc.h3_jobs, "busy_ng", return_value=busy), \
                mock.patch.object(cc.stitch, "probe_frames_ng", return_value=124), \
                mock.patch.object(cc, "frames_ng", side_effect=lambda clip, numbers, width: [b"jpg"] * len(numbers)), \
                mock.patch.object(cc, "start_server_ng", return_value=None), \
                mock.patch.object(cc, "ask_ng", return_value=notes) as ask, \
                mock.patch.object(cc.configNG, "get_qwen_review_base_url", return_value="http://q"):
            return cc.describe_clip_ng("job1"), ask

    def test_describe_refuses_while_a_render_runs(self):
        with self.assertRaises(cc.GpuBusy):
            self.run_describe("", busy=object())

    def test_describe_returns_a_row_per_frame_and_never_sends_the_prompt(self):
        res, ask = self.run_describe(self.NOTES)
        self.assertEqual(len(res["rows"]), 17)
        self.assertIn("supported by the floor", res["rows"][0]["note"])
        self.assertEqual(res["rows"][5]["note"], "")
        self.assertIn("fire escape", res["prompt"])          # shown to the person ...
        for call in ask.call_args_list:                       # ... but never to the model
            self.assertNotIn("fire escape", " ".join(str(a) for a in call.args))

    def test_describe_has_no_verdict_fields(self):
        res, _ = self.run_describe(self.NOTES)
        self.assertFalse({"beats", "rewrite", "failed_confirmed"} & set(res))


class Flow(unittest.TestCase):
    """check_clip_ng with every outside thing replaced."""

    def run_check(self, judge, confirm, rewrite=None, busy=None):
        replies = {cc.DESCRIBE_SYSTEM: "picture 1 (0.0 s): a woman at a window, supported by the sill.\nending: nothing beneath her",
                   cc.JUDGE_SYSTEM: json.dumps(judge), cc.CONFIRM_SYSTEM: json.dumps(confirm),
                   cc.REWRITE_SYSTEM: json.dumps(rewrite or {})}
        calls = []

        def fake_ask(base, system, text, jpegs, max_tokens=1800):
            calls.append(system)
            return replies[system]

        with mock.patch.object(cc, "target_ng", return_value=("/x/clip.mp4", PROMPT, "the clip")), \
                mock.patch.object(cc.h3_jobs, "busy_ng", return_value=busy), \
                mock.patch.object(cc.stitch, "probe_frames_ng", return_value=124), \
                mock.patch.object(cc, "frames_ng", side_effect=lambda clip, numbers, width: [b"jpg"] * len(numbers)), \
                mock.patch.object(cc, "start_server_ng", return_value=None), \
                mock.patch.object(cc, "ask_ng", side_effect=fake_ask), \
                mock.patch.object(cc.configNG, "get_qwen_review_base_url", return_value="http://q"):
            return cc.check_clip_ng("job1"), calls

    BEAT = {"intended": "she lands on the fire escape", "observed": "nothing beneath her", "outcome": "failed",
            "frames": [2, 4], "why": "she falls"}

    def test_refuses_while_a_render_runs(self):
        with self.assertRaises(cc.GpuBusy):
            self.run_check({"beats": []}, {}, busy=object())

    def test_all_achieved_makes_no_confirm_or_rewrite_call(self):
        res, calls = self.run_check({"beats": [dict(self.BEAT, outcome="achieved")]}, {})
        self.assertEqual(calls, [cc.DESCRIBE_SYSTEM, cc.JUDGE_SYSTEM])
        self.assertEqual(res["failed_confirmed"], 0)
        self.assertIsNone(res["rewrite"])

    def test_refuted_failure_is_shown_but_gets_no_rewrite(self):
        res, calls = self.run_check({"beats": [self.BEAT]}, {"verdict": "refuted", "evidence": "she is on the landing"})
        self.assertNotIn(cc.REWRITE_SYSTEM, calls)
        self.assertEqual(res["beats"][0]["verdict"], "refuted")
        self.assertEqual(res["failed_confirmed"], 0)
        self.assertIsNone(res["rewrite"])
        self.assertTrue(res["beats"][0]["thumbs"])

    def test_confirmed_failure_gets_a_rewrite_that_keeps_the_sound_sections(self):
        res, calls = self.run_check({"beats": [self.BEAT]}, {"verdict": "confirmed", "evidence": "nothing beneath her"},
                                    {"rewrite": "[Shot 1] She steps onto the landing and grips the rail."})
        self.assertIn(cc.REWRITE_SYSTEM, calls)
        self.assertEqual(res["failed_confirmed"], 1)
        self.assertIn("grips the rail", res["rewrite"])
        self.assertIn("overall_soundscape: Creaking metal.", res["rewrite"])

    def test_unclear_beat_also_gets_the_zoomed_confirm_look(self):
        res, calls = self.run_check({"beats": [dict(self.BEAT, outcome="unclear")]}, {"verdict": "unclear", "evidence": "hidden"})
        self.assertIn(cc.CONFIRM_SYSTEM, calls)
        self.assertEqual(res["beats"][0]["verdict"], "unclear")

    def test_unusable_rewrite_is_dropped_with_a_warning(self):
        res, _ = self.run_check({"beats": [self.BEAT]}, {"verdict": "confirmed", "evidence": "x"}, {"rewrite": "nonsense"})
        self.assertIsNone(res["rewrite"])
        self.assertIn("not usable", res["warning"])

    def test_the_describe_step_is_never_shown_the_prompt(self):
        seen = []
        real_describe = cc.describe_ng

        def spy(base, clip, numbers, width, extra=""):
            seen.append(extra)
            return real_describe(base, clip, numbers, width, extra)

        with mock.patch.object(cc, "describe_ng", side_effect=spy):
            self.run_check({"beats": []}, {})
        self.assertTrue(all("fire escape" not in e for e in seen))


if __name__ == "__main__":
    unittest.main()
