"""immichRingNG -- the named reference asset library for Ref2VA renders (Phase A of docs/reference-packs-design.md).

An asset is a name, a role and the source picture or clip, kept in ONE global library shared by every
project (like RefMods). The Enhanced H3 pane picks an asset instead of re-attaching the file, and the
role travels with it into the prompt compiler (h3_ref_rolesNG.py). Nothing is encoded here: the file is
encoded at render time as before. (Phase B, cached latents, would add to the same folder.)

Layout: `<library>/<name>/asset.json` + `<library>/<name>/source<ext>`. Names come from the listing only,
so a client-supplied name never becomes an arbitrary path. Library folder: `<H3_MODELS_ROOT>/ref-assets`,
or LTX_H3_REF_ASSETS if set.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Optional

import h3_engineNG as h3
import h3_ref_rolesNG as roles
import h3_referencesNG as refs
import h3_refpackNG as refpack

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$")  # same rule as RefMods
META = "asset.json"
FORMAT = 1
MAX_BYTES = 512 * 1024 * 1024  # a 15 s clip is far below this; stops a wrong file filling the drive


def assets_dir_ng() -> Path:
    env = os.environ.get("LTX_H3_REF_ASSETS")
    return Path(env).expanduser() if env else h3.H3_MODELS_ROOT / "ref-assets"


def _clean_role_ng(role, kind: str) -> str:
    """The base role name ('character'), or '' for none. The number is picked when the asset is used,
    because 'same role and number = one subject' is a per-render decision."""
    parsed = roles.parse_role_ng(role)
    if parsed is None:
        return ""
    name = parsed[0]
    if name == "motion" and kind != "video":
        raise ValueError("a picture cannot be a motion reference; motion needs a clip")
    return name


def validate_ng(name, role, data: bytes, filename: str) -> tuple:
    """-> (clean name, kind, base role, ext). Raises ValueError with one plain sentence."""
    name = str(name or "").strip()
    if not NAME_RE.match(name):
        raise ValueError("the name must be letters, digits, - or _ (at most 63 characters, "
                         "starting with a letter or digit)")
    ext = refs.clean_ext_ng(filename)
    kind = "image" if ext in refs.PICTURE_EXTS else "video"
    if not data:
        raise ValueError("the file is empty")
    if len(data) > MAX_BYTES:
        raise ValueError(f"the file is {len(data) // 2**20} MiB; an asset can be at most {MAX_BYTES // 2**20}")
    if (assets_dir_ng() / name).exists():
        raise ValueError(f"an asset named {name} already exists; pick another name")
    return name, kind, _clean_role_ng(role, kind), ext


def save_asset_ng(name, role, data: bytes, filename: str, description: str = "") -> dict:
    """Write one asset. Raises ValueError for a bad name/file/role. Built in a temp folder and moved
    into place, so a failure never leaves half an asset in the list."""
    name, kind, role_name, ext = validate_ng(name, role, data, filename)
    root = assets_dir_ng()
    root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".new-", dir=root))
    try:
        (work / f"source{ext}").write_bytes(data)
        meta = {"format": FORMAT, "name": name, "kind": kind, "role": role_name, "source": f"source{ext}",
                "original_name": Path(filename).name[:200], "size_bytes": len(data),
                "description": str(description or "")[:200], "created": time.strftime("%Y-%m-%d %H:%M:%S")}
        (work / META).write_text(json.dumps(meta, indent=2))
        work.rename(root / name)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return _entry_ng(root / name)


def _entry_ng(folder: Path) -> dict:
    out = {"name": folder.name, "kind": "", "role": "", "path": "", "size_mb": 0.0, "description": "",
           "created": "", "ok": False, "reason": "", "pack": None}
    try:
        meta = json.loads((folder / META).read_text())
        source = folder / str(meta["source"])
    except (OSError, ValueError, KeyError):
        out["reason"] = "no readable asset.json"
        return out
    if source.parent != folder or not source.is_file():
        out["reason"] = "the source file is missing"
        return out
    kind = refs.kind_of_ng(source.name)
    if kind is None:
        out["reason"] = "the source is not a picture or clip"
        return out
    out.update(kind=kind, role=str(meta.get("role") or ""), path=str(source),
               size_mb=round(source.stat().st_size / 1e6, 2), description=str(meta.get("description") or ""),
               created=str(meta.get("created") or ""), ok=True)
    pack = folder / refpack.PACK_FILE
    if pack.is_file():
        info = refpack.pack_info_ng(pack)
        out["pack"] = {k: info[k] for k in ("ok", "reason", "width", "height", "frames", "size_mb")}
        out["pack_path"] = str(pack)
    return out


def list_assets_ng() -> list:
    """Every asset folder, usable first, then by name."""
    root = assets_dir_ng()
    if not root.is_dir():
        return []
    entries = [_entry_ng(p) for p in sorted(root.iterdir())
               if p.is_dir() and not p.name.startswith(".") and NAME_RE.match(p.name)]
    entries.sort(key=lambda e: (not e["ok"], e["name"].lower()))
    return entries


def resolve_asset_ng(name: str) -> Optional[dict]:
    """The usable entry for `name`, or None. Only names in the listing resolve."""
    for e in list_assets_ng():
        if e["ok"] and e["name"] == name:
            return e
    return None


def delete_asset_ng(name: str) -> bool:
    """Remove one asset. False if there is no such asset; never touches a path outside the library."""
    if not any(e["name"] == name for e in list_assets_ng()):
        return False
    shutil.rmtree(assets_dir_ng() / name)
    return True


def numbered_roles_ng(roles) -> list:
    """Base roles ("character", "character", "outfit", "") -> numbered ones for one render ("character 1",
    "character 2", "outfit 1", ""): the same role and number would mean one subject, which two different
    characters are not."""
    seen: dict = {}
    out = []
    for role in roles:
        if not role:
            out.append("")
            continue
        seen[role] = seen.get(role, 0) + 1
        out.append(f"{role} {seen[role]}")
    return out


def pack_references_ng(names) -> tuple:
    """Asset names -> ([(pack bytes, stored suffix)], [base role]) for a render, in the order given.
    ValueError for an unknown asset or one with no usable pack."""
    refs_out, base_roles = [], []
    for name in names:
        entry = resolve_asset_ng(name)
        if entry is None:
            raise ValueError(f"no asset named {name}")
        pack = entry.get("pack")
        if not pack:
            raise ValueError(f"{name} has no pack yet; make its pack first")
        if not pack["ok"]:
            raise ValueError(f"{name}: its pack is unusable ({pack['reason']})")
        refs_out.append((Path(entry["pack_path"]).read_bytes(), refs.pack_suffix_ng(entry["kind"])))
        base_roles.append(entry["role"])
    return refs_out, base_roles
