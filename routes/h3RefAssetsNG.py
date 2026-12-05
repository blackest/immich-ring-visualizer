"""NG: /api/ng/h3/ref-assets -- the named reference asset library (h3_ref_assetsNG.py).

GET list, GET <name>/file (the source, for thumbnails and for filling the tray), POST save (multipart:
name, role, file), DELETE <name>. Names resolve through the listing only.
"""

import os
import tempfile

from flask import Blueprint, jsonify, request, send_file

import h3_ref_assetsNG as assets
import h3_ref_bundlesNG as bundles
import h3_refpack_comfyNG as comfy
import h3_refpack_makeNG as pack_make

h3RefAssetsNG_bp = Blueprint("h3RefAssetsNG", __name__)


@h3RefAssetsNG_bp.route("/api/ng/h3/ref-assets", methods=["GET"])
def ref_assets_list_ng():
    return jsonify({"assets": [{k: v for k, v in e.items() if k not in ("path", "pack_path")}
                               for e in assets.list_assets_ng()]})


@h3RefAssetsNG_bp.route("/api/ng/h3/ref-assets", methods=["POST"])
def ref_assets_save_ng():
    upload = request.files.get("file")
    if upload is None:
        return jsonify({"error": "attach the picture or clip as the 'file' field"}), 400
    try:
        entry = assets.save_asset_ng(request.form.get("name"), request.form.get("role"),
                                     upload.read(assets.MAX_BYTES + 1), upload.filename or "",
                                     request.form.get("description", ""))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({k: v for k, v in entry.items() if k not in ("path", "pack_path")}), 201


@h3RefAssetsNG_bp.route("/api/ng/h3/ref-assets/<name>/file", methods=["GET"])
def ref_assets_file_ng(name):
    entry = assets.resolve_asset_ng(name)
    if entry is None:
        return jsonify({"error": f"no asset named {name}"}), 404
    return send_file(entry["path"])


@h3RefAssetsNG_bp.route("/api/ng/h3/ref-assets/<name>", methods=["DELETE"])
def ref_assets_delete_ng(name):
    if not assets.delete_asset_ng(name):
        return jsonify({"error": f"no asset named {name}"}), 404
    return jsonify({"deleted": name})


@h3RefAssetsNG_bp.route("/api/ng/h3/ref-assets/<name>/pack", methods=["POST"])
def ref_assets_make_pack_ng(name):
    """Queue the encode that makes (or remakes) this asset's pack, for a render canvas (default 768x448)."""
    form = request.form if request.form else (request.get_json(silent=True) or {})
    try:
        job = pack_make.start_pack_job_ng(
            name, form.get("width") or pack_make.DEFAULT_WIDTH, form.get("height") or pack_make.DEFAULT_HEIGHT,
            form.get("num_frames") or pack_make.DEFAULT_FRAMES, str(form.get("size") or "match").strip().lower())
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"job_id": job.job_id}), 202



# ---- bundles: a named, ordered list of asset names (h3_ref_bundlesNG.py) ----

@h3RefAssetsNG_bp.route("/api/ng/h3/ref-bundles", methods=["GET"])
def ref_bundles_list_ng():
    return jsonify({"bundles": bundles.list_bundles_ng()})


@h3RefAssetsNG_bp.route("/api/ng/h3/ref-bundles", methods=["POST"])
def ref_bundles_save_ng():
    body = request.get_json(silent=True) or {}
    try:
        entry = bundles.save_bundle_ng(body.get("name"), body.get("assets"), body.get("description", ""))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(entry), 201


@h3RefAssetsNG_bp.route("/api/ng/h3/ref-bundles/<name>", methods=["DELETE"])
def ref_bundles_delete_ng(name):
    if not bundles.delete_bundle_ng(name):
        return jsonify({"error": f"no bundle named {name}"}), 404
    return jsonify({"deleted": name})


# ---- import a ComfyUI RefPack (h3_refpack_comfyNG.py): recovers the pictures, skips clips/audio with a reason ----

@h3RefAssetsNG_bp.route("/api/ng/h3/ref-assets/import-comfy", methods=["POST"])
def ref_assets_import_comfy_ng():
    upload = request.files.get("file")
    if upload is None:
        return jsonify({"error": "attach the ComfyUI RefPack as the 'file' field"}), 400
    fd, tmp = tempfile.mkstemp(suffix=".safetensors")
    try:
        with os.fdopen(fd, "wb") as f:
            while True:
                chunk = upload.stream.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        info = comfy.inspect_ng(tmp)
        if not info["ok"]:
            return jsonify({"error": info["reason"]}), 400
        prefix = (request.form.get("prefix") or "").strip()
        imported, skipped = [], [{"name": e["name"], "why": e["why"]} for e in info["entries"] if not e["importable"]]
        try:
            pics = comfy.extract_pictures_ng(tmp, prefix)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        for pic in pics:
            try:
                entry = assets.save_asset_ng(pic["name"], pic["role"], pic["png"], pic["name"] + ".png",
                                             "imported from a ComfyUI RefPack")
                imported.append({"name": entry["name"], "role": entry["role"],
                                 "size": f"{pic['width']}x{pic['height']}"})
            except ValueError as e:
                skipped.append({"name": pic["name"], "why": str(e)})
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    return jsonify({"imported": imported, "skipped": skipped}), (201 if imported else 200)
