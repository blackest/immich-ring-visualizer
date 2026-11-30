"""Unit tests for reference roles (h3_ref_rolesNG.py): role parsing, grouping and subject numbering,
the six-section prompt written around a plain instruction or this app's three-section prompt, alias
replacement in a prompt that is already full-reference, and the refusals. Pure text: nothing renders.

Run with: python3 -m unittest tests.test_h3_ref_rolesNG -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h3_ref_rolesNG as roles


def compile_(prompt, refs, rls, **kw):
    return roles.compile_reference_prompt_ng(prompt, refs, rls, **kw)


def section(text, name):
    found = roles._sections(text)
    return found[name]


class ParseRole(unittest.TestCase):
    def test_forms(self):
        self.assertEqual(roles.parse_role_ng("character"), ("character", 1))
        self.assertEqual(roles.parse_role_ng("Character 2"), ("character", 2))
        self.assertEqual(roles.parse_role_ng("outfit:3"), ("outfit", 3))
        self.assertEqual(roles.parse_role_ng(" motion#1 "), ("motion", 1))

    def test_empty_is_no_role(self):
        for text in ("", None, "none", " - "):
            self.assertIsNone(roles.parse_role_ng(text))

    def test_unknown_refused(self):
        for text in ("villain", "character two", "character 0"):
            with self.assertRaises(ValueError):
                roles.parse_role_ng(text)


class NoRoles(unittest.TestCase):
    def test_prompt_unchanged(self):
        self.assertEqual(compile_("a woman walks", ["a.png"], []), ("a woman walks", ""))
        self.assertEqual(compile_("a woman walks", ["a.png"], ["", "none"][:1]), ("a woman walks", ""))
        self.assertEqual(compile_("a woman walks", [], ["character"]), ("a woman walks", ""))


class PlainInstruction(unittest.TestCase):
    REFS = ["a.png", "b.png", "fit.png", "dance.mp4", "room.jpg"]
    ROLES = ["character", "character", "outfit", "motion", "location"]

    def setUp(self):
        self.prompt, self.map = compile_(
            "<Character 1> dances the routine from <Motion 1> in <Location 1>, the camera slowly circling.",
            self.REFS, self.ROLES)

    def test_six_sections_in_order(self):
        heads = [line[:-1] for line in self.prompt.splitlines() if line.endswith(":") and " " not in line]
        self.assertEqual(heads, list(roles.SIX))

    def test_labels_follow_kind_order(self):
        defs = section(self.prompt, "subject_definitions")
        self.assertIn("<Subject 1> is the person in <Picture 1> and <Picture 2>", defs)
        self.assertIn("<Subject 2> is the outfit in <Picture 3>, worn by <Subject 1>", defs)
        self.assertIn("<Subject 3> is the location in <Picture 4>", defs)  # room.jpg: 4th picture
        self.assertIn("<Subject 4> is the movement, poses and timing in <Video 1>, performed by <Subject 1>", defs)

    def test_aliases_replaced(self):
        desc = section(self.prompt, "detailed_description")
        self.assertTrue(desc.startswith("[Shot 1] <Subject 1> dances the routine from <Subject 4> in <Subject 3>"))
        self.assertNotRegex(self.prompt, r"<(Character|Motion|Location|Outfit) \d>")

    def test_auto_outfit(self):
        self.assertIn("<Subject 1> wears <Subject 2>.", section(self.prompt, "detailed_description"))

    def test_retention_markers(self):
        ret = section(self.prompt, "retention_analysis").splitlines()
        self.assertEqual(len(ret), 4)
        self.assertTrue(ret[0].startswith("<Subject 1> (appears in [Shot 1]): fully_preserved"))
        self.assertIn("attribute_transfer - the clothing and accessories are worn by <Subject 1>", ret[1])
        self.assertIn("attribute_transfer - the movement, poses and timing are performed by <Subject 1>", ret[3])

    def test_summary_and_sound_defaults(self):
        self.assertTrue(section(self.prompt, "summary").startswith("[reference generation] <Subject 1> dances"))
        self.assertEqual(section(self.prompt, "overall_soundscape"), roles.DEFAULT_SOUNDSCAPE)
        self.assertEqual(section(self.prompt, "non_diegetic_music"), roles.DEFAULT_MUSIC)

    def test_reference_map(self):
        self.assertEqual(self.map.splitlines()[0], "<Character 1> = <Subject 1> (character): <Picture 1>, <Picture 2>")
        self.assertIn("<Motion 1> = <Subject 4> (motion): <Video 1>", self.map)


class Details(unittest.TestCase):
    def test_outfit_named_in_prompt_not_added_again(self):
        p, _ = compile_("<Character 1> in <Outfit 1> waves.", ["a.png", "o.png"], ["character", "outfit"])
        self.assertNotIn("wears", p)
        p, _ = compile_("<Character 1> waves.", ["a.png", "o.png"], ["character", "outfit"], auto_outfit=False)
        self.assertNotIn("wears", p)

    def test_two_characters_no_wearer(self):
        p, _ = compile_("<Character 1> hugs <Character 2>.", ["a.png", "b.png", "o.png"],
                        ["character", "character 2", "outfit"])
        self.assertNotIn("worn by", p)
        self.assertNotIn("wears", p)
        self.assertIn("<Subject 3> (appears in [Shot 1]): fully_preserved - the clothing", p)

    def test_location_not_named_is_placed(self):
        p, _ = compile_("<Character 1> waves.", ["a.png", "room.png"], ["character", "location"])
        self.assertIn("The scene takes place in <Subject 2>.", section(p, "detailed_description"))

    def test_style_opening(self):
        p, _ = compile_("<Character 1> waves.", ["a.png", "s.png"], ["character", "style"])
        desc = section(p, "detailed_description")
        self.assertTrue(desc.startswith("The target video follows the visual style of <Subject 2>.\n[Shot 1]"))
        self.assertTrue(section(p, "summary").startswith("[reference generation] <Subject 1> waves."))

    def test_reference_without_role_is_its_own_subject(self):
        p, m = compile_("<Character 1> holds <Picture 2>.", ["a.png", "cup.png"], ["character", ""])
        self.assertIn("<Subject 2> is the content shown in <Picture 2>.", p)
        self.assertIn("<Subject 2> (subject): <Picture 2>", m)

    def test_shots_named_in_retention(self):
        p, _ = compile_("[Shot 1] <Character 1> enters <Location 1>. [Shot 2] At 00:03.000, a close-up of <Character 1>.",
                        ["a.png", "r.png"], ["character", "location"])
        ret = section(p, "retention_analysis")
        self.assertIn("<Subject 1> (appears in [Shot 1], [Shot 2])", ret)
        self.assertIn("<Subject 2> (appears in [Shot 1])", ret)


class ThreeSectionPrompt(unittest.TestCase):
    def test_converted_keeping_sound(self):
        src = ("integrated_multimodal_description: [Shot 1] Live-action, cinematic. <Character 1> walks into the bar.\n\n"
               "overall_soundscape: Rain on the window.\n\nnon_diegetic_music: A muted trumpet over brushed snare.")
        p, _ = compile_(src, ["a.png"], ["character"])
        self.assertNotIn("integrated_multimodal_description", p)
        self.assertEqual(section(p, "detailed_description"),
                         "[Shot 1] Live-action, cinematic. <Subject 1> walks into the bar.")
        self.assertEqual(section(p, "summary"), "[reference generation] <Subject 1> walks into the bar.")
        self.assertEqual(section(p, "overall_soundscape"), "Rain on the window.")
        self.assertEqual(section(p, "non_diegetic_music"), "A muted trumpet over brushed snare.")

    def test_sound_without_description_refused(self):
        with self.assertRaises(ValueError):
            compile_("overall_soundscape: rain", ["a.png"], ["character"])


class FullReferencePrompt(unittest.TestCase):
    def test_only_aliases_replaced(self):
        src = ("subject_definitions:\n<Character 1> is the man in <Picture 1>.\n\nsummary:\n[reference generation] x\n\n"
               "detailed_description:\n[Shot 1] <Character 1> sits.")
        p, _ = compile_(src, ["a.png"], ["character"])
        self.assertEqual(p, src.replace("<Character 1>", "<Subject 1>"))


class Refusals(unittest.TestCase):
    def test_role_count_must_match(self):
        with self.assertRaises(ValueError):
            compile_("x", ["a.png", "b.png"], ["character"])

    def test_motion_must_be_a_clip(self):
        with self.assertRaisesRegex(ValueError, "motion reference must be a clip"):
            compile_("x", ["a.png"], ["motion"])

    def test_missing_role_named(self):
        with self.assertRaisesRegex(ValueError, "<Location 1>"):
            compile_("<Character 1> in <Location 1>", ["a.png"], ["character"])

    def test_missing_picture_named(self):
        with self.assertRaisesRegex(ValueError, "<Picture 3>"):
            compile_("<Character 1> holds <Picture 3>", ["a.png"], ["character"])

    def test_empty_prompt(self):
        with self.assertRaises(ValueError):
            compile_("  ", ["a.png"], ["character"])

    def test_not_a_reference_file(self):
        with self.assertRaises(ValueError):
            compile_("x", ["a.txt"], ["character"])


class CostumeAndMotionLeak(unittest.TestCase):
    """A character picture of a person in costume keeps the costume (unless an outfit reference carries
    the clothing), and a motion clip lends only its movement (a dance clip's clothes, set and camera leaked
    into a real render)."""

    def test_character_keeps_the_clothing_without_an_outfit(self):
        out, _ = compile_("<Character 1> dances like <Motion 1>.", ["a.jpg", "b.mp4"], ["character", "motion"])
        defs = section(out, "subject_definitions")
        self.assertIn("same face, hair, body proportions and clothing", defs)
        self.assertIn("body proportions and clothing are retained", section(out, "retention_analysis"))

    def test_character_clothing_comes_from_the_outfit_when_there_is_one(self):
        out, _ = compile_("<Character 1> dances.", ["a.jpg", "o.jpg"], ["character", "outfit"])
        self.assertIn("same face, hair and body proportions", section(out, "subject_definitions"))
        self.assertNotIn("proportions and clothing", section(out, "retention_analysis"))

    def test_motion_lends_only_the_movement(self):
        out, _ = compile_("<Character 1> dances like <Motion 1>.", ["a.jpg", "b.mp4"], ["character", "motion"])
        defs = section(out, "subject_definitions")
        self.assertIn("Only the movement is taken from it: the clothing, background, lighting and camera", defs)
        self.assertIn("the clothing, background and camera of the reference are not retained",
                      section(out, "retention_analysis"))


if __name__ == "__main__":
    unittest.main()
