"""NG: /api/ng/h3/ref-assets -- the named reference asset library (h3_ref_assetsNG.py).

GET list, GET <name>/file (the source, for thumbnails and for filling the tray), POST save (multipart:
name, role, file), DELETE <name>. Names resolve through the listing only.
"""

from flask import Blueprint, jsonify, request, send_file

import h3_ref_assetsNG as assets

h3RefAssetsNG_bp = Blueprint("h3RefAssetsNG", __name__)


@h3RefAssetsNG_bp.route("/api/ng/h3/ref-assets", methods=["GET"])
def ref_assets_list_ng():
    return jsonify({"assets": [{k: v for k, v in e.items() if k != "path"} for e in assets.list_assets_ng()]})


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
    return jsonify({k: v for k, v in entry.items() if k != "path"}), 201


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
