"""immichRingNG -- named bundles of reference assets (item 2 of docs/refpacks-run-2026-12-05.md).

A bundle is a name and an ordered list of asset names from the library (h3_ref_assetsNG.py), e.g. "knight in
the castle" = the knight picture + the castle picture + a sword-fight clip. Picking a bundle in the Enhanced H3
pane adds all of its assets to the tray in one go. A bundle holds NO pictures or latents of its own: the assets
(and their packs) stay the single copy, so deleting or remaking an asset needs no bundle update; a bundle that
names a missing asset just lists it as missing and is not usable until fixed.

Layout: `<library>/.bundles/<name>.json`. The dot folder keeps it out of the asset listing (which skips names
starting with a dot). Names follow the asset rule; names only come from the listing, never a client path.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

import h3_ref_assetsNG as assets

FORMAT = 1
MAX_ASSETS = 12          # 9 pictures + 3 clips is the most a tray holds
MAX_PICTURES = 9
MAX_CLIPS = 3
SUBDIR = ".bundles"


def bundles_dir_ng() -> Path:
    return assets.assets_dir_ng() / SUBDIR


def _entry_ng(path: Path, by_name: dict) -> dict:
    out = {"name": path.stem, "assets": [], "missing": [], "kinds": {"image": 0, "video": 0},
           "description": "", "created": "", "ok": False, "reason": ""}
    try:
        meta = json.loads(path.read_text())
        names = [str(n) for n in meta["assets"]]
    except (OSError, ValueError, KeyError, TypeError):
        out["reason"] = "no readable bundle file"
        return out
    out["assets"] = names
    out["description"] = str(meta.get("description") or "")
    out["created"] = str(meta.get("created") or "")
    for n in names:
        e = by_name.get(n)
        if e is None:
            out["missing"].append(n)
        else:
            out["kinds"][e["kind"]] += 1
    if out["missing"]:
        out["reason"] = "missing asset: " + ", ".join(out["missing"])
    elif not names:
        out["reason"] = "the bundle is empty"
    else:
        out["ok"] = True
    return out


def list_bundles_ng() -> list:
    root = bundles_dir_ng()
    if not root.is_dir():
        return []
    by_name = {e["name"]: e for e in assets.list_assets_ng() if e["ok"]}
    entries = [_entry_ng(p, by_name) for p in sorted(root.glob("*.json")) if assets.NAME_RE.match(p.stem)]
    entries.sort(key=lambda e: (not e["ok"], e["name"].lower()))
    return entries


def resolve_bundle_ng(name: str) -> Optional[dict]:
    """The usable bundle entry for `name`, or None."""
    for e in list_bundles_ng():
        if e["ok"] and e["name"] == name:
            return e
    return None


def save_bundle_ng(name, asset_names, description: str = "") -> dict:
    """Write one bundle. ValueError with one plain sentence for a bad name, an unknown or repeated asset,
    or a tray that could not hold it."""
    name = str(name or "").strip()
    if not assets.NAME_RE.match(name):
        raise ValueError("the name must be letters, digits, - or _ (at most 63 characters, "
                         "starting with a letter or digit)")
    if isinstance(asset_names, str) or not isinstance(asset_names, (list, tuple)):
        raise ValueError("assets must be a list of asset names")
    names = [str(n) for n in asset_names]
    if not names:
        raise ValueError("pick at least one asset for the bundle")
    if len(names) > MAX_ASSETS:
        raise ValueError(f"a bundle holds at most {MAX_ASSETS} assets")
    if len(set(names)) != len(names):
        raise ValueError("an asset can be in a bundle only once")
    by_name = {e["name"]: e for e in assets.list_assets_ng() if e["ok"]}
    for n in names:
        if n not in by_name:
            raise ValueError(f"no asset named {n}")
    pictures = sum(1 for n in names if by_name[n]["kind"] == "image")
    clips = len(names) - pictures
    if pictures > MAX_PICTURES or clips > MAX_CLIPS:
        raise ValueError(f"a bundle holds at most {MAX_PICTURES} pictures and {MAX_CLIPS} clips")
    root = bundles_dir_ng()
    target = root / f"{name}.json"
    if target.exists():
        raise ValueError(f"a bundle named {name} already exists; pick another name")
    root.mkdir(parents=True, exist_ok=True)
    meta = {"format": FORMAT, "name": name, "assets": names, "description": str(description or "")[:200],
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    fd, tmp = tempfile.mkstemp(prefix=".new-", suffix=".json", dir=root)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(meta, f, indent=2)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return _entry_ng(target, by_name)


def delete_bundle_ng(name: str) -> bool:
    """Remove one bundle file (never the assets in it). False if there is no such bundle."""
    if not any(e["name"] == name for e in list_bundles_ng()):
        return False
    (bundles_dir_ng() / f"{name}.json").unlink()
    return True
