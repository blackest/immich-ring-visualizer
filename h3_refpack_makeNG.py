"""immichRingNG -- make (or remake) the RefPack of a library asset, as a queued task job.

The asset (h3_ref_assetsNG.py) keeps the source picture or clip; this runs the runner's own
scripts/make_refpack.py on it in the H3 python, so the encode is exactly what a render's --ref2va-reference
would do, and drops pack.safetensors in the asset's folder. It runs in the H3 queue so it never shares the GPU
with a render. A pack is made for a render canvas: a reference is scaled to that pixel area, so a pack made at
768x448 fits renders at 768x448 and is refused for another size (make it again for that size).
"""

import subprocess
from pathlib import Path

import h3_engineNG as h3
import h3_jobsNG as h3_jobs
import h3_ref_assetsNG as assets
import h3_referencesNG as refs
import h3_refpackNG as refpack

DEFAULT_WIDTH, DEFAULT_HEIGHT = 768, 448   # the canvas most reference renders use
DEFAULT_FRAMES = h3._align_h3_frames_ng(h3.H3_CHAIN_WINDOW_S)  # the render window (124 for 5 s): a clip is cut to it, as a render does
SIZES = refs.SIZES


def script_path_ng() -> Path:
    return Path(h3.H3_RUNNER).with_name("make_refpack.py")


def validate_ng(name, width, height, num_frames, size) -> tuple:
    """-> (asset entry, width, height, num_frames, size). Raises ValueError with one plain sentence."""
    entry = assets.resolve_asset_ng(str(name or ""))
    if entry is None:
        raise ValueError(f"no asset named {name}")
    try:
        width, height, num_frames = int(width), int(height), int(num_frames)
    except (TypeError, ValueError):
        raise ValueError("width, height and frames must be whole numbers") from None
    h3._validate_h3_dims_ng(width, height)
    if size not in SIZES:
        raise ValueError(f"size must be one of {', '.join(SIZES)} (got {size!r})")
    if entry["kind"] == "video" and not 22 <= num_frames <= 361:
        raise ValueError("a clip pack is cut to between 22 and 361 frames")
    return entry, width, height, num_frames, size


def start_pack_job_ng(name, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, num_frames=DEFAULT_FRAMES, size="match"):
    """Queue the encode. Raises ValueError / FileNotFoundError at once; returns the job."""
    entry, width, height, num_frames, size = validate_ng(name, width, height, num_frames, size)
    script = script_path_ng()
    python = h3._resolve_h3_python_ng(h3.H3Config())
    if not script.is_file():
        raise FileNotFoundError(f"this H3 install has no {script.name} (the vendored runner with RefPacks)")
    if not python:
        raise FileNotFoundError("the H3 python was not found")
    compact = h3._resolve_h3_compact_root_ng(h3.H3Config())
    if not compact:
        raise FileNotFoundError("the H3 video VAE was not found")
    out_dir = Path(entry["path"]).parent

    def run(job):
        cmd = [python, str(script), entry["path"], "--name", entry["name"], "--role", entry["role"],
               "--compact-root", str(compact), "--out", str(out_dir), "--width", str(width),
               "--height", str(height), "--num-frames", str(num_frames), "--size", size]
        job.append_log("[refpack] " + " ".join(cmd[1:]))
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                start_new_session=True, env=h3._clean_subprocess_env_ng(),
                                cwd=str(script.parent.parent))
        job._proc = proc
        for line in proc.stdout:
            job.append_log(line.rstrip())
        code = proc.wait()
        if job.cancelled:
            raise RuntimeError("cancelled")
        info = refpack.pack_info_ng(out_dir / refpack.PACK_FILE)
        if code != 0 or not info["ok"]:
            raise RuntimeError(f"making the pack failed (exit {code}): " + (info["reason"] or " | ".join(job.log_tail(4))))
        return None  # no video: the result is pack.safetensors in the asset's folder

    return h3_jobs.start_task_job_ng(
        "refpack", f"RefPack {entry['name']} at {width}x{height}", run,
        meta={"name": entry["name"], "kind": entry["kind"], "width": width, "height": height, "size": size})
