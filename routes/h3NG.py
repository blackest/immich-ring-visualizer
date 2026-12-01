"""immichRingNG -- HTTP layer for the H3 view (MiniMax-H3 prompt/image-
to-video, see h3_engineNG.py / h3_jobsNG.py).

Twin of routes/videogenNG.py's job-queue shape: POST enqueues and
returns a job id immediately, the frontend polls GET .../jobs/<id> for
progress. Trimmed relative to videogenNG.py -- no /enhance, /discuss,
/chat (those are LTX's own Gemma-side features, out of scope here; see
h3_engineNG.py's docstring for what's deliberately not built yet) and
no speed-adapter dropdown (turbo / v1.3 are checkboxes). User style/
character LoRAs are listed by GET /api/ng/h3/loras and sent to /generate
as a `loras` JSON field.
"""

import json
import os

from flask import Blueprint, jsonify, request, send_file

import engine_installNG
import h3_engineNG
import h3_installNG
import h3_job_logsNG
import h3_ref_assetsNG as h3_ref_assets
import h3_jobsNG as h3_jobs
import h3_rerollNG as h3_reroll
from h3_lora_libraryNG import list_h3_loras_ng, resolve_h3_lora_path_ng
from h3_refmod_libraryNG import list_h3_refmods_ng, refmods_dir_ng, resolve_h3_refmod_ng
from video_analysisNG import find_cache_frame_ng

h3NG_bp = Blueprint("h3NG", __name__)

_CONTENT_TYPE_EXT = {
    "image/jpeg": ".jpg", "image/jpg": ".jpg",
    "image/png": ".png", "image/webp": ".webp",
}


def _resolve_ref_image_bytes():
    """Same shape as routes/videogenNG.py's own helper -- ref_frame_id
    (a live curation-session frame already cached server-side) takes
    priority over an uploaded `file` field, resolved in-process rather
    than round-tripping the browser. Returns (bytes, ext) or (None,
    None) if neither field was sent."""
    ref_frame_id = request.form.get("ref_frame_id")
    if ref_frame_id:
        img_bytes, mimetype = find_cache_frame_ng(ref_frame_id)
        if img_bytes is None:
            raise LookupError(
                f"reference frame {ref_frame_id!r} is no longer cached -- "
                f"pick the reference again")
        return img_bytes, _CONTENT_TYPE_EXT.get((mimetype or "").lower(), ".jpg")
    fld = request.files.get("file")
    if fld is not None:
        ext = os.path.splitext(fld.filename or "")[1].lower()
        if ext not in (".png", ".jpg", ".jpeg", ".webp"):
            ext = _CONTENT_TYPE_EXT.get((fld.mimetype or "").lower(), ".jpg")
        return fld.read(), ext
    return None, None


@h3NG_bp.route("/api/ng/h3/status", methods=["GET"])
def h3_status_ng():
    """Reports whether the requested model (h3, h3q8 or h3ref, default h3q8)
    is reachable -- the frontend gates the Generate button on this and
    uses it to grey out whichever model isn't installed on this Mac."""
    model = request.args.get("model", "h3q8")
    if model not in ("h3", "h3q8", "h3ref"):
        return jsonify({"error": f"model must be 'h3', 'h3q8' or 'h3ref' (got {model!r})"}), 400
    health = h3_engineNG.h3_health_ng(model)
    platform_ok, platform_reason = engine_installNG.mac_apple_silicon_ok()
    ram_ok, ram_reason = h3_installNG.ram_ok()
    installable = platform_ok and ram_ok and not health["ready"]
    return jsonify({
        "reachable": health["ready"],
        **health,
        "default_width": h3_engineNG.H3_WIDTH,
        "default_height": h3_engineNG.H3_HEIGHT,
        "default_steps": h3_engineNG.H3_STEPS,
        "qualities": h3_engineNG.H3_QUALITIES,
        "quality_timeouts_s": h3_engineNG.H3_QUALITY_TIMEOUTS,
        "dim_step": h3_engineNG.H3_DIM_STEP,
        "min_dim": h3_engineNG.H3_MIN_DIM,
        "max_dim": h3_engineNG.H3_MAX_DIM,
        "min_duration_s": h3_engineNG.H3_MIN_DURATION_S,
        "max_duration_s": h3_engineNG.H3_MAX_DURATION_S,
        # H3 is an explicit opt-in (see h3_installNG.py's own docstring):
        # ~75 GB, a 36 GB RAM floor, and MiniMax's own Community License
        # (territory restrictions) -- the frontend must show that notice
        # and get a ticked checkbox before /install will even start.
        "installable": installable,
        "install_blocked_reason": None if health["ready"] else (platform_reason or ram_reason),
        "license_name": "MiniMax Community License",
        "license_note": "Territory restrictions apply -- see the license before installing.",
        "install_size_gb": 75,
    })


@h3NG_bp.route("/api/ng/h3/install", methods=["POST"])
def h3_install_ng():
    """Kicks off the background install job (clone+pin -> venv -> deps ->
    weights -> local Q8 build, see h3_installNG.py). Requires
    confirm_license: true in the JSON body -- H3 stays an explicit opt-in,
    never started from a bare click the way Music/LTX's buttons are.
    Same "needs a restart to actually pick it up" caveat as the other
    engines' /install routes."""
    body = request.get_json(silent=True) or {}
    if not body.get("confirm_license"):
        return jsonify({"error": "confirm_license must be true to install H3"}), 400
    ram_ok, ram_reason = h3_installNG.ram_ok()
    if not ram_ok:
        return jsonify({"error": ram_reason}), 400
    try:
        job = engine_installNG.start_install_job("h3", h3_installNG.build_steps())
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({
        "ok": True,
        "job_id": job.job_id,
        "poll_url": f"/api/ng/h3/install/{job.job_id}",
    }), 202


@h3NG_bp.route("/api/ng/h3/install/<job_id>", methods=["GET"])
def h3_install_status_ng(job_id):
    try:
        return jsonify(engine_installNG.install_job_status(job_id))
    except LookupError as e:
        return jsonify({"error": str(e)}), 404


@h3NG_bp.route("/api/ng/h3/loras", methods=["GET"])
def h3_loras_ng():
    """User style/character LoRAs in the H3 library (see
    h3_lora_libraryNG.py), plus how many this runner can stack with and
    without a speed adapter -- drives the rail's LoRA rows."""
    runner = h3_engineNG._resolve_h3_runner_ng(h3_engineNG.H3Config())
    return jsonify({
        "loras": [{k: v for k, v in e.items() if k != "path"} for e in list_h3_loras_ng()],
        "max_stack": h3_engineNG.h3_lora_limit_ng(runner or h3_engineNG.H3_RUNNER, speed_adapter=False),
        "max_stack_with_speed": h3_engineNG.h3_lora_limit_ng(runner or h3_engineNG.H3_RUNNER, speed_adapter=True),
    })


@h3NG_bp.route("/api/ng/h3/refmods", methods=["GET"])
def h3_refmods_ng():
    """RefMod reference files in the H3 refmods folder (see
    h3_refmod_libraryNG.py), plus whether this install can use them at all:
    `ready` needs a Ref2VA DiT on disk AND a runner that takes --refmod.
    Drives the rail's RefMod rows; `rows` is what each file costs (a step
    gets slower with every reference row, ~3x for a 2,800-row file)."""
    health = h3_engineNG.h3_health_ng("h3ref")
    return jsonify({
        "refmods": [{k: v for k, v in e.items() if k != "path"} for e in list_h3_refmods_ng()],
        "dir": str(refmods_dir_ng()),
        "ready": health["refmod_ready"],
        "ref2va_ok": health["ref2va_ok"],
        "refmod_supported": health["refmod_supported"],
        "max_images": h3_engineNG.h3_ref2va.MAX_REF_IMAGES,
        "max_videos": h3_engineNG.h3_ref2va.MAX_REF_VIDEOS,
    })


def _refmods_from_form() -> list:
    """The `refmods` form field -> [{"name", "path", "strength", "images",
    "videos"}], every name resolved against the real library listing. Raises
    ValueError (-> 400) for malformed JSON, an unknown/unusable name, a
    duplicate or a strength outside 0..1."""
    raw = (request.form.get("refmods") or "").strip()
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except ValueError:
        raise ValueError("refmods must be a JSON array of {name, strength}") from None
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise ValueError("refmods must be a JSON array of {name, strength}")
    out, seen = [], set()
    for item in items:
        name = str(item.get("name") or "").strip()
        entry = resolve_h3_refmod_ng(name)
        if entry is None:
            raise ValueError(f"unknown or unusable RefMod {name!r}")
        if name in seen:
            raise ValueError(f"RefMod {name!r} is listed twice")
        seen.add(name)
        strength = item.get("strength", 1.0)
        if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not 0.0 <= strength <= 1.0:
            raise ValueError(f"RefMod {name!r} needs a strength between 0 and 1")
        out.append({"name": name, "path": entry["path"], "strength": float(strength),
                    "images": entry["images"], "videos": entry["videos"]})
    return out


def _loras_from_form() -> list:
    """The `loras` form field -> [{"name", "path", "strength"}], every name
    resolved against the real library listing. Raises ValueError (-> 400)
    for malformed JSON, an unknown/unrunnable name, or a duplicate."""
    raw = (request.form.get("loras") or "").strip()
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except ValueError:
        raise ValueError("loras must be a JSON array of {name, strength}") from None
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise ValueError("loras must be a JSON array of {name, strength}")
    out, seen = [], set()
    for item in items:
        name = str(item.get("name") or "").strip()
        path = resolve_h3_lora_path_ng(name)
        if path is None:
            raise ValueError(f"unknown or unrunnable LoRA {name!r}")
        if name in seen:
            raise ValueError(f"LoRA {name!r} is listed twice")
        seen.add(name)
        strength = item.get("strength", 1.0)
        if isinstance(strength, bool) or not isinstance(strength, (int, float)):
            raise ValueError(f"LoRA {name!r} needs a numeric strength")
        out.append({"name": name, "path": path, "strength": float(strength)})
    return out


def _chain_prompts_from_form() -> list:
    """The `chain_prompts` form field -> a list of prompt strings, one per
    chained window. Raises ValueError (-> 400) for anything but a JSON array
    of non-empty strings; the window count is checked by the engine."""
    raw = (request.form.get("chain_prompts") or "").strip()
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except ValueError:
        raise ValueError("chain_prompts must be a JSON array of strings") from None
    if not isinstance(items, list) or not all(isinstance(i, str) and i.strip() for i in items):
        raise ValueError("chain_prompts must be a JSON array of non-empty strings")
    return [i.strip() for i in items]


@h3NG_bp.route("/api/ng/h3/generate", methods=["POST"])
def h3_generate_ng():
    """Form fields: file (multipart -- the keyframe image) OR
    ref_frame_id (a live curation-session frame) -- omit both for a
    text-to-video job with no keyframe. Also: prompt (required),
    duration_s (optional float, default 5.0), model (optional,
    "h3"|"h3q8"|"h3ref", default "h3q8"), seed (optional int), quality
    (optional, one of h3_engineNG.H3_QUALITIES -- resolved to width/
    height and to that tier's watchdog budget, H3_QUALITY_TIMEOUTS,
    here), width/height (optional ints, multiples of 32, override
    quality's dims when given -- the tier's timeout still applies since
    it's resolved from `quality` alone), steps (optional int), turbo
    (optional bool -- the 4-step distilled LoRA; forces steps to
    h3_engineNG.H3_TURBO_STEPS regardless of a passed `steps`), v13
    (optional bool -- lightx2v v1.3 faster-Best, 7 steps, high canvas
    + bf16 only; mutually exclusive with turbo), tristep (optional bool --
    "Fast", the TaoMate 3-step adapter: forces steps to
    h3_engineNG.H3_TRISTEP_STEPS, works on the quantized DiTs, and is the one
    speed adapter allowed with a RefMod; not with turbo or v13), flex (optional bool --
    Pika H3 Flex, six forwards on its own sampler; text or first frame only, no RefMod or
    reference pictures, not with another speed option), loras (optional JSON
    array of {"name": str, "strength": float} -- library names from
    GET /api/ng/h3/loras; strength defaults to 1.0; resolved to paths
    here, never taken from the client), refmods (optional JSON array of
    {"name": str, "strength": 0..1} -- library names from GET
    /api/ng/h3/refmods; needs model "h3ref", a single 5 s window, no
    keyframe and no LightX2V speed adapter -- Fast (tristep) is allowed),
    chain_prompts (optional JSON array of strings -- one prompt per chained
    5 s window, exactly as many as the clip has windows; replaces `prompt`,
    which is then optional), extend_file (optional multipart mp4 -- a finished
    clip to continue; duration_s is then the NEW time added after it, and no
    keyframe or RefMod is allowed), last_file (optional multipart image -- the still
    the clip ends on; not with a RefMod), keyframe_files + keyframe_times (optional
    images and one time each, a frame number or seconds like "2.5s" -- stills the clip
    passes through; not with a RefMod or extend_file), reference_files (optional pictures
    and clips for a Ref2VA render, in order: the first picture is <Picture 1>, the first clip
    <Video 1>; needs model "h3ref", a single 5 s window, and no keyframe, RefMod or extend),
    reference_size ("match", the default, or "max": upstream's 2048 px, several times slower),
    reference_roles (optional, one per reference_files entry, in order: "character", "item", "outfit",
    "location", "style" or "motion", with a number for a second one ("character 2"), or empty; the prompt may
    then say <Character 1>, <Outfit 1>... and is written as MiniMax's six-section full-reference prompt,
    see h3_ref_rolesNG.py; Ref2VA mode only),
    reference_packs (optional, repeatable: names of assets in the reference library that have a made pack, in
    order, INSTEAD of reference_files; no VAE runs for them; roles default to each asset's own, numbered),
    reference_mode ("ref2va", the default, or "faces": up to three pictures kept in EVERY window of a
    chained clip on the first-frame model (model "h3q8" or "h3"; a first frame may come with them, or an
    extend_file; not with a last or timed frame, RefMod, Turbo or v1.3)),
    adaln_blocks (optional block range such as "45-49" -- the hybrid "clean look": the FL2VA Q8 runs
    everywhere and Ref2VA's AdaLN is used for those blocks only; needs model "h3ref", not with Flex,
    Turbo or v1.3).

    Same "no scratch temp file" reasoning as videogenNG_generate_ng:
    h3_jobs.start_h3_job_ng() writes the keyframe bytes straight into
    the job's own permanent-for-its-lifetime directory."""
    try:
        chain_prompts = _chain_prompts_from_form()
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    prompt = str(request.form.get("prompt") or "").strip() or "\n\n".join(chain_prompts)
    if not prompt:
        return jsonify({"error": "prompt is required"}), 400

    duration_s = request.form.get("duration_s", 5.0, type=float)
    model = str(request.form.get("model") or "h3q8").strip()
    seed = request.form.get("seed", type=int)
    width = request.form.get("width", type=int)
    height = request.form.get("height", type=int)
    quality = request.form.get("quality")
    if quality and width is None and height is None:
        try:
            width, height = h3_engineNG.resolve_h3_quality_ng(quality)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
    steps = request.form.get("steps", type=int)
    turbo = str(request.form.get("turbo") or "").strip().lower() in ("1", "true", "on")
    v13 = str(request.form.get("v13") or "").strip().lower() in ("1", "true", "on")
    tristep = str(request.form.get("tristep") or "").strip().lower() in ("1", "true", "on")
    flex = str(request.form.get("flex") or "").strip().lower() in ("1", "true", "on")
    flex_turbo = str(request.form.get("flex_turbo") or "").strip().lower() in ("1", "true", "on")
    timeout_s = h3_engineNG.resolve_h3_quality_timeout_ng(quality, duration_s)

    try:
        loras = _loras_from_form()
        refmods = _refmods_from_form()
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    try:
        img_bytes, ext = _resolve_ref_image_bytes()
    except LookupError as e:
        return jsonify({"error": str(e)}), 404

    try:
        extend_file = request.files.get("extend_file")
        last_file = request.files.get("last_file")
        audio_file = request.files.get("audio_drive")
        kf_files = request.files.getlist("keyframe_files")
        kf_times = [t.strip() for t in request.form.getlist("keyframe_times")]
        ref_files = request.files.getlist("reference_files")
        if len(kf_files) != len(kf_times):
            return jsonify({"error": "each keyframe image needs a time"}), 400
        references = [(f.read(), os.path.splitext(f.filename or "")[1]) for f in ref_files]
        reference_roles = request.form.getlist("reference_roles")
        pack_names = [n.strip() for n in request.form.getlist("reference_packs") if n.strip()]
        if pack_names:
            if references:
                return jsonify({"error": "saved packs and plain reference files do not mix in one render"}), 400
            references, base_roles = h3_ref_assets.pack_references_ng(pack_names)
            if not any(r.strip() for r in reference_roles):  # no roles sent: each pack brings its own, numbered
                reference_roles = h3_ref_assets.numbered_roles_ng(base_roles)
        job = h3_jobs.start_h3_job_ng(
            img_bytes, ext or ".jpg", prompt, duration_s, seed,
            model=model, width=width, height=height, steps=steps, turbo=turbo, v13=v13,
            loras=loras, refmods=refmods, timeout_s=timeout_s, tristep=tristep, flex=flex,
            flex_turbo=flex_turbo, chain_prompts=chain_prompts,
            extend_bytes=extend_file.read() if extend_file else None,
            last_bytes=last_file.read() if last_file else None,
            last_ext=os.path.splitext(last_file.filename or "")[1] if last_file else ".jpg",
            keyframes=[(f.read(), os.path.splitext(f.filename or "")[1], t)
                       for f, t in zip(kf_files, kf_times)],
            references=references,
            reference_size=str(request.form.get("reference_size") or "match").strip().lower(),
            reference_mode=str(request.form.get("reference_mode") or "ref2va").strip().lower(),
            reference_roles=reference_roles,
            adaln_blocks=str(request.form.get("adaln_blocks") or "").strip(),
            fast_vae=str(request.form.get("fast_vae") or "").strip().lower() in ("1", "true", "on"),
            low_memory=str(request.form.get("low_memory") or "").strip().lower() in ("1", "true", "on"),
            vae_v2=str(request.form.get("vae_v2") or "").strip().lower() in ("1", "true", "on"),
            audio_bytes=audio_file.read() if audio_file else None,
            audio_ext=os.path.splitext(audio_file.filename or "")[1] if audio_file else ".wav")
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({
        "ok": True,
        "job_id": job.job_id,
        "poll_url": f"/api/ng/h3/jobs/{job.job_id}",
    }), 202


@h3NG_bp.route("/api/ng/h3/jobs", methods=["GET"])
def h3_jobs_list_ng():
    """What the server holds right now (queued, rendering, finished), oldest first. The H3
    page rebuilds its render queue from this, so a reload or a lost submit can't hide a job."""
    return jsonify({"jobs": h3_jobs.list_jobs_ng()})


@h3NG_bp.route("/api/ng/h3/jobs/<job_id>", methods=["GET"])
def h3_job_status_ng(job_id):
    try:
        status = h3_jobs.job_status_ng(job_id)
    except LookupError as e:
        return jsonify({"error": str(e)}), 404
    return jsonify(status)


@h3NG_bp.route("/api/ng/h3/jobs/<job_id>", methods=["DELETE"])
def h3_cancel_job_ng(job_id):
    """Same semantics as videogenNG's cancel route -- `ok: false` just
    means there was nothing left to cancel."""
    cancelled = h3_jobs.cancel_h3_job_ng(job_id)
    return jsonify({"ok": cancelled})


@h3NG_bp.route("/api/ng/h3/jobs/<job_id>/video", methods=["GET"])
def h3_serve_video_ng(job_id):
    """Inline playback -- fed to the queue row's <video src>. After a restart a chained job is
    still found by its saved settings, so its latest film version keeps playing."""
    job = h3_jobs.get_job_ng(job_id)
    if job is None:
        try:
            job = h3_reroll.resolve_source_ng(job_id)
        except (LookupError, ValueError):
            return jsonify({"error": f"no such job {job_id!r}"}), 404
    if not job.mp4_path or not os.path.isfile(job.mp4_path):
        return jsonify({"error": "video not ready"}), 404
    return send_file(job.mp4_path, mimetype="video/mp4")


@h3NG_bp.route("/api/ng/h3/jobs/<job_id>/download", methods=["GET"])
def h3_download_video_ng(job_id):
    """Same file as .../video, forced as an attachment -- same reasoning
    as videogenNG's own download route (iPad Safari's inline-playback
    save affordance is unreliable)."""
    job = h3_jobs.get_job_ng(job_id)
    if job is None:
        return jsonify({"error": f"no such job {job_id!r}"}), 404
    if not job.mp4_path or not os.path.isfile(job.mp4_path):
        return jsonify({"error": "video not ready"}), 404
    return send_file(
        job.mp4_path,
        mimetype="video/mp4",
        as_attachment=True,
        download_name=f"h3-{job_id}.mp4",
    )


# ---- Durable job log (h3_job_logsNG.py) -- separate from the queue
# above: a permanent, never-pruned history of finished renders (prompt,
# seed, settings, the mp4 and the full log), browsable by day (recent) or
# drilled down by year/month (archive). Twin of musicNG's own job-log
# routes -- see h3_job_logsNG.py's module docstring for the on-disk layout.

@h3NG_bp.route("/api/ng/h3/logs", methods=["GET"])
def h3_logs_recent_ng():
    return jsonify({"ok": True, "entries": h3_job_logsNG.list_recent_logs_ng()})


@h3NG_bp.route("/api/ng/h3/logs/archive", methods=["GET"])
def h3_logs_archive_years_ng():
    return jsonify({"ok": True, "years": h3_job_logsNG.list_archive_years_ng()})


@h3NG_bp.route("/api/ng/h3/logs/archive/<year>", methods=["GET"])
def h3_logs_archive_months_ng(year):
    return jsonify({"ok": True, "months": h3_job_logsNG.list_archive_months_ng(year)})


@h3NG_bp.route("/api/ng/h3/logs/archive/<year>/<month>", methods=["GET"])
def h3_logs_archive_day_entries_ng(year, month):
    return jsonify({"ok": True, "entries": h3_job_logsNG.list_archive_day_entries_ng(year, month)})


@h3NG_bp.route("/api/ng/h3/logs/<date>/<job_id>/video", methods=["GET"])
def h3_log_video_ng(date, job_id):
    path = h3_job_logsNG.log_video_path_ng(date, job_id)
    if path is None:
        return jsonify({"error": "no such log entry or video"}), 404
    return send_file(path, mimetype="video/mp4")


@h3NG_bp.route("/api/ng/h3/logs/<date>/<job_id>/ref", methods=["GET"])
def h3_log_ref_ng(date, job_id):
    path = h3_job_logsNG.log_ref_path_ng(date, job_id)
    if path is None:
        return jsonify({"error": "no such log entry or reference image"}), 404
    return send_file(path)


@h3NG_bp.route("/api/ng/h3/logs/<date>/<job_id>/text", methods=["GET"])
def h3_log_text_ng(date, job_id):
    path = h3_job_logsNG.log_text_path_ng(date, job_id)
    if path is None:
        return jsonify({"error": "no such log entry or log text"}), 404
    return send_file(path, mimetype="text/plain")


@h3NG_bp.route("/api/ng/h3/logs/<date>/<job_id>/notes", methods=["PATCH"])
def h3_log_update_notes_ng(date, job_id):
    body = request.get_json(silent=True) or {}
    notes = str(body.get("notes") or "")
    entry = h3_job_logsNG.update_log_notes_ng(date, job_id, notes)
    if entry is None:
        return jsonify({"error": "no such log entry"}), 404
    return jsonify({"ok": True, "entry": entry})


@h3NG_bp.route("/api/ng/h3/logs/<date>/<job_id>", methods=["DELETE"])
def h3_log_delete_ng(date, job_id):
    ok = h3_job_logsNG.delete_log_ng(date, job_id)
    if not ok:
        return jsonify({"error": "no such log entry"}), 404
    return jsonify({"ok": True})
