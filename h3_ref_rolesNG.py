"""immichRingNG -- reference roles: name what each Ref2VA reference IS, and write the six-section prompt.

A Ref2VA render (h3_referencesNG.py) hands the runner pictures and clips; the text encoder calls
them <Picture n> and <Video n>, numbered in order within each kind. The model was trained on
MiniMax's full-reference prompt format (docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md in the
MiniMax-H3 repo): six sections, subject_definitions / summary / retention_analysis /
detailed_description / overall_soundscape / non_diegetic_music, with every referenced thing
defined once as a <Subject N>.

This module lets a reference carry a role -- character, item, outfit, location, style, motion --
so a prompt can say "<Character 1> dances like <Motion 1> in <Location 1>" and get the definitions,
the retention lines and the label checks written for it. References with the same role and number
are one subject (three pictures of one person = <Character 1>). The idea and the role vocabulary
come from BExplains' ComfyUI-MiniMax-H3-RefPacks (MIT, Copyright (c) 2026 Bjørn Furuknap); the
wording here follows MiniMax's guide rather than that package's.

Three kinds of prompt come in:

* a plain shot instruction -> the six sections are written around it;
* the three-section T2VA prompt this app writes (integrated_multimodal_description,
  overall_soundscape, non_diegetic_music) -> converted: the description becomes
  detailed_description, the sound sections are kept;
* a prompt that already has subject_definitions -> only the role aliases are replaced.

Pure text: nothing here reads a file or runs a model. With no roles the prompt is returned as it
came, so a render without roles is exactly what it was before.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import h3_referencesNG as h3_references

ROLES = ("character", "item", "outfit", "location", "style", "motion")
#: subject numbering follows this order, then the role's own number
_ROLE_ORDER = {"character": 0, "item": 1, "subject": 2, "outfit": 3, "location": 4, "style": 5, "motion": 6}
_ALIAS = {"character": "Character", "item": "Item", "outfit": "Outfit", "location": "Location",
          "style": "Style", "motion": "Motion"}
_ROLE_RE = re.compile(r"^\s*([a-z]+)\s*(?:[ :#]\s*(\d+))?\s*$", re.IGNORECASE)
_NO_ROLE = ("", "none", "-")

SIX = ("subject_definitions", "summary", "retention_analysis", "detailed_description",
       "overall_soundscape", "non_diegetic_music")
THREE = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
_HEADER = re.compile(r"^[ \t]*(" + "|".join(sorted(set(SIX + THREE))) + r")[ \t]*:", re.MULTILINE | re.IGNORECASE)
_SHOT = re.compile(r"\[Shot (\d+)\]")

DEFAULT_SOUNDSCAPE = "Natural ambient sound that matches the scene."
DEFAULT_MUSIC = "N/A"


@dataclass
class _Group:
    role: str            # one of ROLES, or "subject" for a reference given no role
    number: int          # the role's own number: <Character 2> -> 2
    labels: list = field(default_factory=list)  # "<Picture 1>", "<Video 1>", in reference order
    subject: int = 0     # <Subject N>, assigned after grouping

    @property
    def alias(self) -> str | None:
        return f"<{_ALIAS[self.role]} {self.number}>" if self.role in _ALIAS else None

    @property
    def tag(self) -> str:
        return f"<Subject {self.subject}>"


def parse_role_ng(text) -> tuple[str, int] | None:
    """'character', 'Character 2', 'outfit:1' -> (role, number); '' / 'none' -> None.
    ValueError for anything else."""
    text = "" if text is None else str(text)
    if text.strip().lower() in _NO_ROLE:
        return None
    m = _ROLE_RE.match(text)
    if not m or m.group(1).lower() not in ROLES:
        raise ValueError(f"unknown reference role {text!r}: use one of {', '.join(ROLES)}, "
                         "optionally with a number (character 2), or leave it empty")
    number = int(m.group(2) or 1)
    if number < 1:
        raise ValueError(f"a role number starts at 1, got {text!r}")
    return m.group(1).lower(), number


def has_roles_ng(roles) -> bool:
    return any(parse_role_ng(r) is not None for r in roles or [])


def _join(labels) -> str:
    labels = list(labels)
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


def _groups(references, roles) -> list[_Group]:
    if len(roles) != len(references):
        raise ValueError(f"give one role per reference ({len(references)} references, {len(roles)} roles); "
                         "leave a role empty for a reference that has none")
    counts = {"image": 0, "video": 0}
    by_key: dict = {}
    loose = []
    for ref, role in zip(references, roles):
        kind = h3_references.kind_of_ng(ref)
        if kind is None:
            raise ValueError(f"a reference must be a picture or a clip; got {str(ref)!r}")
        counts[kind] += 1
        label = f"<{'Picture' if kind == 'image' else 'Video'} {counts[kind]}>"
        parsed = parse_role_ng(role)
        if parsed is None:
            loose.append(_Group("subject", len(loose) + 1, [label]))
            continue
        if parsed[0] == "motion" and kind != "video":
            raise ValueError(f"{label} is a picture: a motion reference must be a clip")
        by_key.setdefault(parsed, _Group(*parsed)).labels.append(label)
    groups = sorted(list(by_key.values()) + loose, key=lambda g: (_ROLE_ORDER[g.role], g.number))
    for n, g in enumerate(groups, 1):
        g.subject = n
    return groups


def _sections(prompt: str) -> dict:
    """{section name: body} for the H3 headers present; {} for a plain instruction."""
    found = list(_HEADER.finditer(prompt))
    out = {}
    for i, m in enumerate(found):
        end = found[i + 1].start() if i + 1 < len(found) else len(prompt)
        out[m.group(1).lower()] = prompt[m.end():end].strip()
    return out


def _replace_aliases(text: str, groups) -> str:
    for g in groups:
        if g.alias:
            text = re.sub(re.escape(g.alias), g.tag, text, flags=re.IGNORECASE)
    stray = re.search(r"<(Character|Item|Outfit|Location|Style|Motion) \d+>", text, re.IGNORECASE)
    if stray:
        raise ValueError(f"the prompt names {stray.group(0)}, but no reference has that role")
    return text


def _check_labels(text: str, groups) -> None:
    known = {label.lower() for g in groups for label in g.labels} | {g.tag.lower() for g in groups}
    for m in re.finditer(r"<(Picture|Video|Subject) (\d+)>", text, re.IGNORECASE):
        if m.group(0).lower() not in known:
            raise ValueError(f"the prompt names {m.group(0)}, but there is no such reference")


def _first_sentence(text: str) -> str:
    """The first sentence that names a subject (this app's prompts open on a style line such as
    'Live-action, cinematic.'), else the first sentence."""
    body = " ".join(_SHOT.sub("", text).split())
    sentences = [s for s in re.findall(r".+?(?:[.!?](?=\s|$)|$)", body) if s.strip()]
    if not sentences:
        return body
    named = [s for s in sentences if "<subject " in s.lower()]
    return (named or sentences)[0].strip()


def _shots_with(description: str, tag: str) -> list[str]:
    """[Shot n] markers of the shots that name `tag`; every shot when none does (a location or a style
    holds for the whole clip unless the prompt says otherwise)."""
    parts = list(_SHOT.finditer(description))
    if not parts:
        return ["[Shot 1]"]
    hits = []
    for i, m in enumerate(parts):
        end = parts[i + 1].start() if i + 1 < len(parts) else len(description)
        if tag.lower() in description[m.start():end].lower():
            hits.append(m.group(0))
    return hits or [m.group(0) for m in parts]


def _definition(g: _Group, wearer: _Group | None, outfit_separate: bool = False) -> str:
    src = _join(g.labels)
    same = "; these references show the same {}".format
    many = len(g.labels) > 1
    if g.role == "character":
        # A picture of a person in costume shows the costume too: it is part of the character unless an outfit
        # reference carries the clothing on its own.
        looks = "face, hair and body proportions" if outfit_separate else "face, hair, body proportions and clothing"
        line = f"{g.tag} is the person in {src}, with the same {looks}"
        return line + (same("person") if many else "") + "."
    if g.role == "item":
        return (f"{g.tag} is the object in {src}, with the same shape, proportions, colours, materials and details"
                + (same("object") if many else "") + ".")
    if g.role == "outfit":
        worn = f", worn by {wearer.tag}" if wearer else ""
        return f"{g.tag} is the outfit in {src}{worn}: the clothing and accessories only, not an additional person."
    if g.role == "location":
        return f"{g.tag} is the location in {src}, with the same environment, layout and architecture."
    if g.role == "style":
        return (f"{g.tag} is the visual style of {src}: its look, colours, lighting and rendering, "
                "not an additional subject.")
    if g.role == "motion":
        by = f", performed by {wearer.tag}" if wearer else ""
        return (f"{g.tag} is the movement, poses and timing in {src}{by}, not an additional person. "
                "Only the movement is taken from it: the clothing, background, lighting and camera in it are not used.")
    return f"{g.tag} is the content shown in {src}."


def _retention(g: _Group, wearer: _Group | None, description: str, outfit_separate: bool = False) -> str:
    where = f"{g.tag} (appears in {', '.join(_shots_with(description, g.tag))})"
    if g.role == "character":
        looks = "identity, face, hair and body proportions" if outfit_separate else "identity, face, hair, body proportions and clothing"
        return f"{where}: fully_preserved - the person's {looks} are retained."
    if g.role == "item":
        return f"{where}: fully_preserved - the object's shape, proportions, colours, materials and details are retained."
    if g.role == "outfit" and wearer:
        return f"{where}: attribute_transfer - the clothing and accessories are worn by {wearer.tag}."
    if g.role == "outfit":
        return f"{where}: fully_preserved - the clothing and accessories are retained."
    if g.role == "location":
        return f"{where}: fully_preserved - the environment, layout and architecture are retained."
    if g.role == "style":
        return f"{where}: fully_preserved - the look, colours, lighting and rendering are applied."
    if g.role == "motion" and wearer:
        return (f"{where}: attribute_transfer - the movement, poses and timing are performed by {wearer.tag}; "
                "the clothing, background and camera of the reference are not retained.")
    if g.role == "motion":
        return f"{where}: fully_preserved - the movement, poses and timing are retained."
    return f"{where}: fully_preserved - the referenced content is retained."


def reference_map_ng(groups) -> str:
    lines = []
    for g in groups:
        alias = f"{g.alias} = " if g.alias else ""
        lines.append(f"{alias}{g.tag} ({g.role}): {', '.join(g.labels)}")
    return "\n".join(lines)


def compile_reference_prompt_ng(prompt: str, references, roles, *, auto_outfit: bool = True) -> tuple[str, str]:
    """The prompt the Ref2VA model reads, and a short reference map for the job log.

    `references`: file names or paths in runner order; `roles`: one role string per reference
    (see parse_role_ng). With no roles, returns (prompt, "") unchanged."""
    references = [str(r) for r in references or []]
    roles = list(roles or [])
    if not references or not has_roles_ng(roles):
        return prompt, ""
    groups = _groups(references, roles)
    if not (prompt or "").strip():
        raise ValueError("write a shot prompt for the references")

    characters = [g for g in groups if g.role == "character"]
    lone = characters[0] if len(characters) == 1 else None
    outfits = [g for g in groups if g.role == "outfit"]
    styles = [g for g in groups if g.role == "style"]
    sections = _sections(prompt)

    if "subject_definitions" in sections:
        # Already written in the full-reference format: names only.
        compiled = _replace_aliases(prompt, groups)
        _check_labels(compiled, groups)
        return compiled, reference_map_ng(groups)

    if sections:
        if "integrated_multimodal_description" not in sections:
            raise ValueError("the prompt has sound sections but no integrated_multimodal_description")
        description = sections["integrated_multimodal_description"]
        soundscape = sections.get("overall_soundscape") or DEFAULT_SOUNDSCAPE
        music = sections.get("non_diegetic_music") or DEFAULT_MUSIC
    else:
        description, soundscape, music = prompt.strip(), DEFAULT_SOUNDSCAPE, DEFAULT_MUSIC

    explicit_outfit = any(g.alias.lower() in description.lower() for g in outfits)
    description = _replace_aliases(description, groups)
    soundscape = _replace_aliases(soundscape, groups)
    music = _replace_aliases(music, groups)
    if not _SHOT.search(description):
        description = "[Shot 1] " + description
    summary = "[reference generation] " + _first_sentence(description)
    if styles and not description.lstrip().startswith("The target video"):
        description = f"The target video follows the visual style of {_join([g.tag for g in styles])}.\n" + description
    if auto_outfit and lone and len(outfits) == 1 and not explicit_outfit:
        description = description.rstrip() + f" {lone.tag} wears {outfits[0].tag}."
    for g in groups:
        if g.role == "location" and g.tag.lower() not in description.lower():
            description = description.rstrip() + f" The scene takes place in {g.tag}."

    outfit_separate = bool(outfits)
    definitions = [_definition(g, lone if g.role in ("outfit", "motion") else None, outfit_separate) for g in groups]
    retention = [_retention(g, lone if g.role in ("outfit", "motion") else None, description, outfit_separate)
                 for g in groups]
    compiled = "\n\n".join(f"{name}:\n{body}" for name, body in (
        ("subject_definitions", "\n".join(definitions)),
        ("summary", summary),
        ("retention_analysis", "\n".join(retention)),
        ("detailed_description", description.strip()),
        ("overall_soundscape", soundscape),
        ("non_diegetic_music", music),
    ))
    _check_labels(compiled, groups)
    return compiled, reference_map_ng(groups)
