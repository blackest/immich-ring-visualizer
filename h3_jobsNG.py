"""NG job queue for MiniMax-H3 prompt/image-to-video renders (see
h3_engineNG.py).

Twin of video_jobsNG.py's queue design -- same reasoning throughout
(FIFO queue not a busy-error lock, own worker thread, ring-buffer
eviction), just pointed at h3_engineNG instead of ltx_engineNG. Kept
as its own file rather than folded into video_jobsNG.py: H3 is a
different subprocess/venv/model with its own field (model: "h3" |
"h3q8"), and per [[modular-engine-files]] a second engine gets a
sibling module, not a branch inside the first one's queue.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import h3_audio_driveNG as h3_audio_drive
import h3_engineNG as h3
import h3_flexNG as h3_flex
import h3_ref2vaNG as h3_ref2va
import h3_referencesNG as h3_references
import h3_ref_rolesNG as h3_ref_roles
import h3_job_logsNG
from configNG import H3GEN_DIR

EXTEND_SOURCE_NAME = "extend_src.mp4"
SETTINGS_NAME = "settings.json"  # what a re-roll needs to render one window the same way (h3_rerollNG.py)

_MAX_JOBS_KEPT = 20  # ring-buffer cap, same reasoning as video_jobsNG


@dataclass
class H3JobNG:
    job_id: str
    prompt: str
    duration_s: float
    seed: Optional[int]
    job_dir: Path
    model: h3.H3Model = "h3q8"
    has_image: bool = True  # False = text-to-video, no keyframe
    keyframe_times: list = field(default_factory=list)  # one "when" per kf_N.* file in the job dir
    has_last_frame: bool = False  # last.* in the job dir is the still the clip ends on
    has_audio_drive: bool = False  # drive.* in the job dir is the soundtrack the picture is generated to (lip-sync)
    width: int = h3.H3_WIDTH
    height: int = h3.H3_HEIGHT
    steps: int = h3.H3_STEPS
    turbo: bool = False  # 4-step distilled LoRA -- forces steps to H3_TURBO_STEPS
    v13: bool = False  # lightx2v v1.3 faster-Best -- forces steps to H3_V13_STEPS
    tristep: bool = False  # TaoMate 3-step "Fast" -- forces steps to H3_TRISTEP_STEPS; allowed with RefMods
    flex: bool = False  # Pika H3 Flex -- six forwards, forces steps to its seven knots; no RefMods
    flex_turbo: bool = False  # Pika H3 Flex Turbo -- four forwards, FL2VA only, forces steps to its five knots
    loras: list = field(default_factory=list)  # [{"name", "path", "strength"}] user LoRAs
    refmods: list = field(default_factory=list)  # [{"name", "path", "strength", "images", "videos"}] RefMods
    references: list = field(default_factory=list)  # reference_N.<ext> file names in the job dir, in order
    reference_size: str = "match"  # "max" = upstream's 2048 px picture size (several times slower)
    reference_mode: str = "ref2va"  # "faces": pictures kept in every window of a chain on the first-frame model
    reference_map: str = ""  # which <Character 1>... became which <Subject n> and <Picture n>, set when the render finishes
    reference_roles: list = field(default_factory=list)  # one role per reference ("character", "outfit 2", ""), h3_ref_rolesNG
    adaln_blocks: str = ""  # hybrid "clean look" (model h3ref): FL2VA base + Ref2VA AdaLN on these blocks, e.g. "45-49"
    fast_vae: bool = False  # opt-in: decode the video in float16 (H3_VAE_DTYPE) instead of float32; off = the old path
    low_memory: bool = False  # opt-in: stream the DiT blocks from disk (runner --stream-dit): same output, far less memory
    vae_v2: bool = False  # opt-in: the vendored image3 decoder (H3_VAE_IMPL=v2); wins over fast_vae
    chain_prompts: list = field(default_factory=list)  # one prompt per chained window; empty = `prompt` for every window
    extends: bool = False  # continue extend_src.mp4 in the job dir; duration_s is the new time added
    timeout_s: Optional[float] = None  # None = H3Config's own default (3600s)
    reroll: Optional[dict] = None  # {"source", "window", "joins", "version"} on a one-window re-roll job
    on_done: Optional[Callable] = field(default=None, repr=False)  # called with the job after a clean render
    task: Optional[str] = None  # "upscale": not an H3 render but another GPU task sharing this queue
    run: Optional[Callable] = field(default=None, repr=False)  # task jobs: run(job) -> the output mp4 path
    meta: dict = field(default_factory=dict)  # task jobs: what the UI shows (source, estimate)
    queued_at: float = field(default_factory=time.time)
    dispatched_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: Optional[str] = None
    error_type: Optional[str] = None
    mp4_path: Optional[str] = None
    log_lines: list = field(default_factory=list)
    cancelled: bool = False
    _log_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _proc: Optional[subprocess.Popen] = field(default=None, repr=False)

    def append_log(self, line: str) -> None:
        with self._log_lock:
            self.log_lines.append(line)
            if len(self.log_lines) > 2000:  # durable log copies this whole list
                self.log_lines = self.log_lines[-2000:]

    def log_tail(self, n: int = 40) -> list:
        with self._log_lock:
            return list(self.log_lines[-n:])


_JOBS: dict = {}
_JOBS_LOCK = threading.Lock()
_QUEUE: "queue.Queue[str]" = queue.Queue()
_WORKER_STARTED = False
_WORKER_LOCK = threading.Lock()


def _prune_old_jobs_locked() -> None:
    if len(_JOBS) <= _MAX_JOBS_KEPT:
        return
    finished = sorted(
        (j for j in _JOBS.values() if j.finished_at is not None),
        key=lambda j: j.finished_at)
    while len(_JOBS) > _MAX_JOBS_KEPT and finished:
        oldest = finished.pop(0)
        _JOBS.pop(oldest.job_id, None)
        shutil.rmtree(oldest.job_dir, ignore_errors=True)


# Other GPU users (the Klein picture queue) register a "am I running?" check here, so a video render
# waits for them the way they wait for it. Registered by the other module, so there is no import loop.
_GPU_GUARDS: list = []


def add_gpu_guard_ng(is_busy: Callable[[], bool]) -> None:
    if is_busy not in _GPU_GUARDS:
        _GPU_GUARDS.append(is_busy)


def _wait_for_other_gpu_work_ng(job) -> None:
    """Hold a queued job back while another queue is on the GPU. A cancel ends the wait."""
    while not job.cancelled and any(g() for g in _GPU_GUARDS):
        time.sleep(2)


def _worker_loop() -> None:
    while True:
        job_id = _QUEUE.get()
        job = _JOBS.get(job_id)
        if job is None:
            continue
        _wait_for_other_gpu_work_ng(job)
        if job.cancelled:
            job.finished_at = time.time()
            job.error = "cancelled before it started rendering"
            job.error_type = "H3JobCancelled"
            continue
        job.dispatched_at = time.time()
        image_path = next(job.job_dir.glob("ref.*"), None)
        extend_path = job.job_dir / EXTEND_SOURCE_NAME
        last_path = next(job.job_dir.glob("last.*"), None)
        audio_path = next(job.job_dir.glob("drive.*"), None)
        keyframes = [(str(next(job.job_dir.glob(f"kf_{n}.*"))), when)
                     for n, when in enumerate(job.keyframe_times)]
        if job.run is not None:  # a task job: its own runner instead of the H3 engine
            try:
                job.mp4_path = job.run(job)
            except Exception as e:  # noqa: BLE001 -- job.error is the report
                job.error = str(e)
                job.error_type = type(e).__name__
            finally:
                job.finished_at = time.time()
            continue
        try:
            if job.has_image and image_path is None:
                raise FileNotFoundError("keyframe image went missing before render")
            if job.has_last_frame and last_path is None:
                raise FileNotFoundError("last-frame image went missing before render")
            if job.has_audio_drive and audio_path is None:
                raise FileNotFoundError("audio-drive file went missing before render")
            cfg_kwargs = {"model": job.model}
            if job.timeout_s is not None:
                cfg_kwargs["timeout_s"] = job.timeout_s
            result = h3.generate_h3_video_ng(
                prompt=job.prompt, image_path=str(image_path) if image_path else None,
                duration_s=job.duration_s, output_dir=job.job_dir,
                seed=job.seed, config=h3.H3Config(**cfg_kwargs),
                width=job.width, height=job.height, steps=job.steps,
                turbo=job.turbo, v13=job.v13, tristep=job.tristep, flex=job.flex,
                flex_turbo=job.flex_turbo,
                loras=[(l["path"], l["strength"]) for l in job.loras],
                refmods=job.refmods, chain_prompts=job.chain_prompts,
                references=[str(job.job_dir / n) for n in job.references],
                reference_size=job.reference_size, reference_mode=job.reference_mode,
                reference_roles=job.reference_roles or None,
                adaln_blocks=job.adaln_blocks,
                fast_vae=job.fast_vae, vae_v2=job.vae_v2, low_memory=job.low_memory,
                extend_from=str(extend_path) if job.extends else None,
                last_frame_path=str(last_path) if last_path else None,
                audio_drive_path=str(audio_path) if audio_path else None,
                keyframes=keyframes,
                on_log=job.append_log,
                on_proc_start=lambda p: setattr(job, "_proc", p))
            job.mp4_path = result["mp4_path"]
            job.reference_map = result.get("reference_map") or ""
            if job.reference_map:
                job.append_log("[h3] reference roles:\n" + job.reference_map)
            if job.on_done is not None:
                try:
                    job.on_done(job)
                except Exception as e:  # noqa: BLE001
                    raise RuntimeError(f"the render finished but the follow-up failed: {e}") from e
        except Exception as e:  # noqa: BLE001 -- job.error is the report
            job.error = str(e)
            job.error_type = type(e).__name__
        finally:
            job.finished_at = time.time()
            try:
                h3_job_logsNG.record_job_ng(job)
            except Exception:
                pass  # the durable log must never take the render pipeline down


def _ensure_worker_started() -> None:
    global _WORKER_STARTED
    with _WORKER_LOCK:
        if _WORKER_STARTED:
            return
        t = threading.Thread(target=_worker_loop, name="h3-job-worker-ng", daemon=True)
        t.start()
        _WORKER_STARTED = True


def start_h3_job_ng(image_bytes: Optional[bytes], image_ext: str, prompt: str,
                     duration_s: float, seed: Optional[int] = None,
                     model: h3.H3Model = "h3q8",
                     width: Optional[int] = None, height: Optional[int] = None,
                     steps: Optional[int] = None, turbo: bool = False,
                     v13: bool = False, loras: Optional[list] = None,
                     refmods: Optional[list] = None,
                     timeout_s: Optional[float] = None,
                     tristep: bool = False,
                     flex: bool = False,
                     flex_turbo: bool = False,
                     chain_prompts: Optional[list] = None,
                     extend_bytes: Optional[bytes] = None,
                     last_bytes: Optional[bytes] = None,
                     last_ext: str = ".jpg",
                     keyframes: Optional[list] = None,
                     references: Optional[list] = None,
                     reference_size: str = "match",
                     reference_mode: str = h3_references.MODE_REF2VA,
                     reference_roles: Optional[list] = None,
                     adaln_blocks: str = "",
                     fast_vae: bool = False,
                     low_memory: bool = False,
                     vae_v2: bool = False,
                     audio_bytes: Optional[bytes] = None,
                     audio_ext: str = ".wav",
                     reroll: Optional[dict] = None,
                     on_done: Optional[Callable] = None) -> H3JobNG:
    """Writes image_bytes directly into a fresh per-job directory under
    H3GEN_DIR -- same "this write IS the job's own copy" shape as
    video_jobsNG.start_video_job_ng (see its own docstring for the full
    reasoning). `loras` is an optional [{"name", "path", "strength"}] list
    (paths resolved from h3_lora_libraryNG by the route). image_bytes may be None for a text-to-video job -- H3
    generates from the prompt alone, no --first-frame keyframe. extend_bytes is
    a finished clip to continue (--extend-from): duration_s is then the time
    added after it, and no keyframe image or RefMod is allowed. last_bytes is a
    still the clip ends on (--last-frame); it may join a first frame or an extend.
    keyframes is a [(bytes, ext, when)] list of stills the clip passes through
    (--keyframe); not with an extend or a RefMod. references is a [(bytes, ext)] list of
    pictures and clips for a Ref2VA render (--reference), stored as reference_N.<ext> in
    the job dir; see h3_referencesNG.py for what they do not combine with."""
    prompt = (prompt or "").strip()
    if not prompt:
        raise ValueError("prompt is required")
    if model not in ("h3", "h3q8", "h3ref"):
        raise ValueError(f"model must be 'h3', 'h3q8' or 'h3ref' (got {model!r})")
    if turbo and model != "h3":
        # Same guard generate_h3_video_ng enforces -- checked here too so
        # this fails the POST synchronously (400) instead of wasting a
        # queued job slot on something the worker will reject anyway.
        raise ValueError(
            "turbo requires model='h3' (bf16) -- the turbo LoRA silently "
            "fails to apply against the quantized 'h3q8' DiT")
    if turbo and v13:
        raise ValueError("turbo and v13 are separate speed adapters -- pick one")
    if v13 and model != "h3":
        raise ValueError("v13 requires model='h3' (bf16) -- same limitation as turbo")
    if tristep and (turbo or v13):
        raise ValueError("Fast (3-step) is its own speed adapter -- not with turbo or v13")
    if tristep and h3._resolve_h3_tristep_ng() is None:
        raise FileNotFoundError(
            "Fast (TaoMate 3-step) adapter not found in the H3 turbo-lora folder")
    speed_refs = None if reference_mode == h3_references.MODE_FACES else references  # kept faces are not Ref2VA refs
    if flex:
        h3_flex.check_flex_ng(turbo=turbo, v13=v13, tristep=tristep, refmods=refmods, references=speed_refs,
                              model=model)
        if h3_flex.resolve_flex_for_model_ng(h3.H3_MODELS_ROOT, model) is None:
            raise FileNotFoundError("the Pika H3 Flex Ref2VA adapter is not built (scripts/build_pika_ref2va_adapter.py)"
                                    if model == "h3ref" else
                                    "the Pika H3 Flex adapter is not in the H3 models folder (pika-h3-flex/)")
    if flex_turbo:
        h3_flex.check_flex_turbo_ng(flex=flex, turbo=turbo, v13=v13, tristep=tristep, refmods=refmods,
                                    references=speed_refs, model=model)
        if h3_flex.resolve_flex_turbo_ng(h3.H3_MODELS_ROOT) is None:
            raise FileNotFoundError("the Pika H3 Flex Turbo LoRA is not in the H3 models folder (pika-h3-flex/)")
    h3._validate_h3_duration_ng(duration_s)
    if audio_bytes is not None:
        if not audio_bytes or len(audio_bytes) > h3_audio_drive.MAX_AUDIO_BYTES:
            raise ValueError("the audio-drive file is empty or too large")
        h3_audio_drive.check_audio_drive_ng(
            "audio", refmods=refmods, references=references, extend_from="extend" if extend_bytes is not None else None,
            runner=h3._resolve_h3_runner_ng(h3.H3Config()) or h3.H3_RUNNER, check_file=False)
    if (last_bytes is not None or keyframes) and refmods:
        raise ValueError("a RefMod render takes no first, last or keyframe images")
    if keyframes and extend_bytes is not None:
        raise ValueError("keyframes do not combine with an extend")
    for _b, _e, when in keyframes or []:
        if not h3.H3_KEYFRAME_WHEN_RE.fullmatch(when):
            raise ValueError(f"keyframe time must be a frame number or seconds like 2.5s (got {when!r})")
    if extend_bytes is not None and (image_bytes is not None or refmods):
        raise ValueError("extend continues the source clip's own last frame -- "
                         "no keyframe image or RefMod with it")
    # RefMods are checked here too, so a combination the runner cannot do (a speed
    # adapter, a keyframe, a chained length, the wrong model) fails the POST
    # synchronously instead of after the DiT has loaded.
    refmods = h3_ref2va.validate_refmods_ng(
        refmods, model=model, image_path="keyframe" if image_bytes is not None else None,
        turbo=turbo, v13=v13, chain_windows=h3._h3_chain_plan_ng(duration_s)[1],
        runner=h3._resolve_h3_runner_ng(h3.H3Config()) or h3.H3_RUNNER, tristep=tristep)

    reference_names = [f"reference_{n}{h3_references.clean_ext_ng('x' + ext)}"
                       for n, (_b, ext) in enumerate(references or [])]
    h3_references.validate_references_ng(
        reference_names, reference_size, model=model, image_path="keyframe" if image_bytes is not None else None,
        last_frame_path="last" if last_bytes is not None else None, keyframes=keyframes,
        extend_from="extend" if extend_bytes is not None else None, refmods=refmods, turbo=turbo, v13=v13,
        chain_windows=h3._h3_chain_plan_ng(duration_s)[1],
        runner=h3._resolve_h3_runner_ng(h3.H3Config()) or h3.H3_RUNNER, check_files=False, mode=reference_mode)
    reference_roles = [str(r or "").strip() for r in reference_roles or []]
    if h3_ref_roles.has_roles_ng(reference_roles):
        if reference_mode != h3_references.MODE_REF2VA:
            raise ValueError("reference roles are for a Ref2VA render; faces mode names its pictures itself")
        # Refuse a bad role or a missing <Character n> now, not after the render has queued.
        h3_ref_roles.compile_reference_prompt_ng(prompt, reference_names, reference_roles)
    else:
        reference_roles = []

    width = h3.H3_WIDTH if width is None else int(width)
    height = h3.H3_HEIGHT if height is None else int(height)
    # Same override generate_h3_video_ng itself applies -- computed here
    # too so job.steps (and the status API) reports the step count that
    # will actually run, not whatever default was requested before turbo
    # was known.
    steps = (h3.H3_TURBO_STEPS if turbo else h3.H3_V13_STEPS if v13
             else h3.H3_TRISTEP_STEPS if tristep
             else h3_flex.FLEX_STEPS if flex
             else h3_flex.FLEX_TURBO_STEPS if flex_turbo
             else (h3.H3_STEPS if steps is None else int(steps)))
    h3._validate_h3_dims_ng(width, height)
    if v13 and (width, height) != (h3.H3_WIDTH, h3.H3_HEIGHT):
        raise ValueError(
            f"v13 is only validated at the 'high' {h3.H3_WIDTH}x{h3.H3_HEIGHT} canvas")
    if v13 and not h3.H3_V13_LORA_PATH.is_file():
        raise FileNotFoundError(
            f"lightx2v v1.3 adapter not found at {h3.H3_V13_LORA_PATH}")

    loras = loras or []
    cleaned = h3._validate_h3_loras_ng([(l["path"], l["strength"]) for l in loras])
    loras = [{"name": l["name"], "path": p, "strength": st}
             for l, (p, st) in zip(loras, cleaned)]
    if loras:
        limit = h3.h3_lora_limit_ng(h3.H3_RUNNER, speed_adapter=bool(turbo or v13 or tristep or flex or flex_turbo))
        if len(loras) > limit:
            raise ValueError(
                f"this H3 runner takes at most {limit} LoRA(s) with this setup "
                f"(got {len(loras)})")

    has_image = image_bytes is not None

    _ensure_worker_started()
    job_id = uuid.uuid4().hex[:12]
    job_dir = Path(H3GEN_DIR) / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    if has_image:
        ext = image_ext.lower() if image_ext and image_ext.lower() in (".png", ".jpg", ".jpeg", ".webp") else ".jpg"
        (job_dir / f"ref{ext}").write_bytes(image_bytes)
    if last_bytes is not None:
        ext = last_ext.lower() if last_ext.lower() in (".png", ".jpg", ".jpeg", ".webp") else ".jpg"
        (job_dir / f"last{ext}").write_bytes(last_bytes)
    for n, (kf_bytes, kf_ext, _when) in enumerate(keyframes or []):
        kf_ext = kf_ext.lower() if kf_ext.lower() in (".png", ".jpg", ".jpeg", ".webp") else ".jpg"
        (job_dir / f"kf_{n}{kf_ext}").write_bytes(kf_bytes)
    if extend_bytes is not None:
        (job_dir / EXTEND_SOURCE_NAME).write_bytes(extend_bytes)
    if audio_bytes is not None:
        (job_dir / f"drive{h3_audio_drive.clean_ext_ng(audio_ext)}").write_bytes(audio_bytes)
    for name, (ref_bytes, _ext) in zip(reference_names, references or []):
        (job_dir / name).write_bytes(ref_bytes)

    job = H3JobNG(job_id=job_id, prompt=prompt, duration_s=duration_s,
                  seed=seed, job_dir=job_dir, model=model, has_image=has_image,
                  has_last_frame=last_bytes is not None, has_audio_drive=audio_bytes is not None,
                  keyframe_times=[w for _b, _e, w in keyframes or []], width=width, height=height, steps=steps, turbo=turbo, v13=v13,
                  tristep=tristep, flex=flex, flex_turbo=flex_turbo, loras=loras, refmods=refmods,
                  timeout_s=timeout_s, chain_prompts=chain_prompts or [], extends=extend_bytes is not None,
                  references=reference_names, reference_size=reference_size, reference_mode=reference_mode,
                  reference_roles=reference_roles,
                  adaln_blocks=adaln_blocks,
                  fast_vae=bool(fast_vae), vae_v2=bool(vae_v2), low_memory=bool(low_memory),
                  reroll=reroll, on_done=on_done)
    (job_dir / SETTINGS_NAME).write_text(json.dumps({
        "model": model, "width": width, "height": height, "steps": steps, "turbo": turbo, "v13": v13,
        "tristep": tristep, "flex": flex, "flex_turbo": flex_turbo, "has_image": has_image, "timeout_s": timeout_s,
        "adaln_blocks": adaln_blocks, "fast_vae": bool(fast_vae), "vae_v2": bool(vae_v2), "low_memory": bool(low_memory),
        "has_audio_drive": audio_bytes is not None,
        "loras": [{"name": l["name"], "path": l["path"], "strength": l["strength"]} for l in loras],
        # The kept reference pictures live in this folder as reference_N.<ext>; a re-roll reads them back by name.
        "references": list(reference_names), "reference_size": reference_size, "reference_mode": reference_mode,
        "reference_roles": list(reference_roles),
    }, indent=2), encoding="utf-8")
    with _JOBS_LOCK:
        _JOBS[job_id] = job
        _prune_old_jobs_locked()
    _QUEUE.put(job_id)
    return job


def start_task_job_ng(task: str, label: str, run: Callable, meta: Optional[dict] = None) -> H3JobNG:
    """Queue a non-render GPU task (see h3_upscaleNG.py) behind whatever is rendering. `run(job)`
    does the work in the worker thread, writes into job.job_dir, logs with job.append_log, keeps
    its subprocess in job._proc so cancel works, and returns the path of the mp4 it made."""
    _ensure_worker_started()
    job_id = uuid.uuid4().hex[:12]
    job_dir = Path(H3GEN_DIR) / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    job = H3JobNG(job_id=job_id, prompt=label, duration_s=0.0, seed=None, job_dir=job_dir,
                  has_image=False, task=task, run=run, meta=meta or {})
    with _JOBS_LOCK:
        _JOBS[job_id] = job
        _prune_old_jobs_locked()
    _QUEUE.put(job_id)
    return job


def busy_ng() -> Optional[H3JobNG]:
    """A job that is on the GPU right now (rendering or running a task), else None."""
    with _JOBS_LOCK:
        return next((j for j in _JOBS.values() if j.dispatched_at is not None and j.finished_at is None), None)


def get_job_ng(job_id: str) -> Optional[H3JobNG]:
    with _JOBS_LOCK:
        return _JOBS.get(job_id)


def cancel_h3_job_ng(job_id: str) -> bool:
    """Same semantics as video_jobsNG.cancel_video_job_ng: a queued job
    is flagged and skipped, a rendering job's subprocess is killed
    (surfaces as the usual H3JobCancelled)."""
    job = get_job_ng(job_id)
    if job is None or job.finished_at is not None:
        return False
    job.cancelled = True
    if job.dispatched_at is not None and job._proc is not None:
        try:
            os.killpg(os.getpgid(job._proc.pid), signal.SIGKILL)
        except Exception:
            try:
                job._proc.kill()
            except Exception:
                pass
    return True


def job_status_ng(job_id: str) -> dict:
    job = get_job_ng(job_id)
    if job is None:
        raise LookupError(f"no such job {job_id!r}")

    if job.dispatched_at is None and job.finished_at is None:
        status = "queued"
    elif job.finished_at is None:
        status = "rendering"
    elif job.error:
        status = "failed"
    else:
        status = "completed"

    return {
        "job_id": job.job_id,
        "status": status,
        "prompt": job.prompt,
        "duration_s": job.duration_s,
        "model": job.model,
        "width": job.width,
        "height": job.height,
        "steps": job.steps,
        "turbo": job.turbo,
        "v13": job.v13,
        "tristep": job.tristep,
        "flex": job.flex,
        "flex_turbo": job.flex_turbo,
        "fast_vae": job.fast_vae,
        "low_memory": job.low_memory,
        "vae_v2": job.vae_v2,
        "has_audio_drive": job.has_audio_drive,
        "loras": [{"name": l["name"], "strength": l["strength"]} for l in job.loras],
        "refmods": [{"name": r["name"], "strength": r["strength"]} for r in job.refmods],
        "references": len(job.references),
        "reference_roles": list(job.reference_roles),
        "reference_map": job.reference_map or None,
        "reference_mode": job.reference_mode if job.references else None,
        "reroll": job.reroll,
        "task": job.task,
        "meta": job.meta,
        "error": job.error,
        "error_type": job.error_type,
        "queued_at": job.queued_at,
        "dispatched_at": job.dispatched_at,
        "finished_at": job.finished_at,
        "log_tail": job.log_tail(40),
        "cancelled": bool(job.cancelled),
        "video_url": (f"/api/ng/h3/jobs/{job.job_id}/video"
                      if status == "completed" else None),
    }


def list_jobs_ng() -> list:
    """Every job the server still holds (the in-memory ring buffer), oldest first, each as
    the same status dict a single-job poll returns but without the log tail -- so a page
    that lost its own list (reload, lost submit, another view's batch) can rebuild it from
    the server, which is the only source of truth for what is queued, rendering or done."""
    with _JOBS_LOCK:
        ids = sorted(_JOBS, key=lambda jid: _JOBS[jid].queued_at or 0)
    out = []
    for jid in ids:
        try:
            st = job_status_ng(jid)
        except LookupError:
            continue
        st.pop("log_tail", None)
        out.append(st)
    return out
