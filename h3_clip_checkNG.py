"""immichRingNG -- "Check this clip": does what happened in a finished H3 clip match what the prompt meant?

Judged by OUTCOME, the way a director watches a take, not by ticking objects off a list: a beat meant as a
safe escape that came out as a fall is a failure even though every named object is in the picture.
Four calls to the Qwen vision model (see the 2026-11-26 tests in the memory notes). The pictures and the
prompt are kept APART on purpose: shown the prompt, the model describes what it expects and calls a fall a
climb down a fire escape; shown only the frames it says "nothing beneath her".

  1. DESCRIBE  16-24 frames across the clip, NO prompt: a literal line per picture on where the character is
               and what physically supports their body.
  2. JUDGE     text only: the prompt against those notes, beat by beat: what was intended, what the notes say
               happened, achieved / failed / unclear, which pictures. A safe ending that the notes do not show
               is "unclear", never "achieved".
  3. CONFIRM   for each failed or unclear beat: that stretch of the clip again, denser and larger, described
               blind the same way, then a text-only verdict (confirmed / refuted / unclear). The first pass
               over-calls (it once called a clean landing a fall), so a failure counts only when this agrees.
               Refuted claims are shown as such, not dropped.
  4. REWRITE   only if something was confirmed: the visual description is rewritten for the failed beat,
               describing the physical contact and the intended safe result, not just adding a missing
               object. The sound and music sections are kept as they were.

Nothing renders and nothing is replaced: the reply carries the frames each verdict rests on (so the person
can check it by eye) and a rewrite that the pane puts in the window's prompt box for them to read and edit.
Frames live in memory only (nothing is written to disk). The Qwen server holds ~15 GB, so it is started
here only when it is not already answering, and stopped again afterwards if this call started it. It
must not overlap a render.
"""

import base64
import json
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

import configNG
import h3_jobsNG as h3_jobs
import h3_rerollNG as h3_reroll
import h3_stitchNG as stitch

FPS = 24.0
SAMPLE_FPS = 3.2            # first look: a frame every ~0.3 s (8 frames at 0.6 s missed a fall)
MIN_FRAMES, MAX_FRAMES = 8, 24
REVIEW_WIDTH = 512
CONFIRM_WIDTH = 640
CONFIRM_MAX_FRAMES = 8
THUMBS_PER_BEAT = 6
TIMEOUT_S = 400
START_WAIT_S = 240
SECTION = "integrated_multimodal_description"
SOUND = "overall_soundscape"
MODEL = os.environ.get("RINGVIZ_QWEN_REVIEW_MODEL", "/Volumes/AI/models/Qwen3.8-27B-4bit")
PYTHON = os.environ.get("RINGVIZ_GEMMA_PYTHON", os.path.expanduser("~/mlxenv/bin/python"))
OUTCOMES = ("achieved", "failed", "unclear")
VERDICTS = ("confirmed", "refuted", "unclear")

_lock = threading.Lock()


class QwenUnavailable(RuntimeError):
    pass


class GpuBusy(RuntimeError):
    pass


DESCRIBE_SYSTEM = """You describe frames from a video, literally and neutrally. You are NOT told what was meant to happen; do not guess a \
story. For each picture write one line: "picture N (t s): who or what is where; what is physically supporting the main character's \
body (floor, a sill, a platform, a rail, their hands gripping something, or NOTHING); how the pose changed since the previous picture". \
Be literal about position and support: if a person is in the air, falling, or has nothing beneath them, say so in those words. If \
the character cannot be seen, say that. Finish with one line "ending: where the character is and what supports them in the last \
picture they can be seen in"."""

JUDGE_SYSTEM = """You compare what an AI-generated video was MEANT to show with a literal description of what it shows. Judge by OUTCOME, \
like a director watching a take, not by checking that listed objects appear. For each beat of the prompt (one action that matters to \
the story):
- intended: what the prompt meant to happen to the character, and why (their goal, and whether it should end safely).
- observed: what the notes say really happens, in plain physical terms.
- outcome: "achieved", "failed" or "unclear". "achieved" ONLY if the notes show the intended result, including a safe ending where \
one was meant: if the character is meant to land on, stand on or hold something and the notes do not show that contact, it is \
"unclear", not "achieved". "failed" when the notes show a result that is physically dangerous, impossible, or contradicts the \
character's goal (a planned escape that is really a fall, passing through a solid thing, an object appearing or vanishing for no reason).
- frames: [first, last] picture numbers (1-based) from the notes.
- why: for a failed or unclear beat, one sentence on what went wrong or could not be seen.
Reply with JSON only: {"beats": [{"intended": "...", "observed": "...", "outcome": "...", "frames": [a, b], "why": "..."}]}"""

CONFIRM_SYSTEM = """You settle one question about a short stretch of an AI-generated video, from a literal description of its frames. \
verdict: "confirmed" if the description shows the intended outcome did NOT happen (for example the character is falling where they were \
meant to land safely), "refuted" if it shows the intended outcome did happen, "unclear" if the description cannot settle it. Be strict: \
use only what the description says. Reply with JSON only: {"verdict": "confirmed|refuted|unclear", "evidence": "one or two sentences quoting the description"}"""

REWRITE_SYSTEM = """You fix a video prompt for the MiniMax H3 model. The description below produced a video in which some beats failed \
(listed). Rewrite ONLY the visual description so those beats work: do not just add a missing object. Describe the physical contact and \
the safe, intended result: what the character stands on or holds, how they move, and where they end up, in plain concrete words the \
model cannot read as a fall or a glitch. Keep everything that worked, the shot structure ([Shot 1] ...) and the wording of the other \
beats. Write the whole description, starting at "[Shot 1]". Reply with JSON only: {"rewrite": "..."}"""


def visual_part_ng(prompt: str) -> str:
    """The shot description of an H3 prompt, without its field name or its sound and music sections."""
    text = prompt.split(SOUND)[0]
    return text.replace(SECTION + ":", "").strip()


def with_rewrite_ng(prompt: str, rewrite: str) -> str:
    """The original prompt with its visual description replaced and the sound and music sections kept."""
    tail = prompt[prompt.index(SOUND):] if SOUND in prompt else ""
    return f"{SECTION}: {rewrite.strip()}" + (f"\n{tail}" if tail else "")


def json_ng(text: str):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        data = json.loads(m.group(0)) if m else None
    except ValueError:
        data = None
    return data if isinstance(data, dict) else None


def indices_ng(count: int, n: int, first: int = 0, last: int = None) -> list:
    """n frame numbers spread evenly over first..last (inclusive), each used once."""
    last = count - 1 if last is None else min(last, count - 1)
    if n <= 1 or last <= first:
        return [first]
    return sorted({round(first + i * (last - first) / (n - 1)) for i in range(n)})


def frames_ng(clip, numbers, width) -> list:
    """JPEG bytes for each frame number of the clip, in memory."""
    out = []
    for n in numbers:
        res = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(clip), "-vf", f"select=eq(n\\,{n}),scale={width}:-1",
             "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "3", "-"],
            capture_output=True, timeout=120, check=True)
        if res.stdout:
            out.append(res.stdout)
    return out


def _image(jpeg: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}


def _times(numbers) -> str:
    return ", ".join(f"picture {i + 1} = {n / FPS:.1f} s" for i, n in enumerate(numbers))


def ask_ng(base, system, text, jpegs, max_tokens=1800) -> str:
    body = {"model": MODEL, "temperature": 0.2, "max_tokens": max_tokens, "messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": [{"type": "text", "text": text}] + [_image(j) for j in jpegs]}]}
    try:
        reply = requests.post(f"{base}/v1/chat/completions", json=body, timeout=TIMEOUT_S).json()
        return reply["choices"][0]["message"]["content"]
    except (requests.exceptions.RequestException, KeyError, IndexError, ValueError) as e:
        raise QwenUnavailable(f"could not get an answer from the Qwen server at {base}: {e}") from e


def _answering(base) -> bool:
    try:
        requests.get(base + "/v1/models", timeout=2)
        return True
    except requests.exceptions.RequestException:
        return False


def start_server_ng(base):
    """None when the server is already answering; else a started process (stop it with stop_server_ng)."""
    if _answering(base):
        return None
    parsed = urlparse(base)
    if parsed.hostname not in ("127.0.0.1", "localhost") or not Path(MODEL).is_dir():
        raise QwenUnavailable(f"the Qwen server is not answering at {base}, and it cannot be started here "
                              f"(model folder {MODEL} {'is missing -- is /Volumes/AI mounted?' if parsed.hostname in ('127.0.0.1', 'localhost') else 'is on another machine'})")
    log = open(os.path.join(os.environ.get("TMPDIR", "/tmp"), "h3-clip-check-qwen.log"), "ab")
    proc = subprocess.Popen([PYTHON, "-m", "mlx_vlm.server", "--model", MODEL, "--host", "127.0.0.1",
                             "--port", str(parsed.port or 8082)],
                            stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
    deadline = time.time() + START_WAIT_S
    while time.time() < deadline:
        if _answering(base):
            return proc
        if proc.poll() is not None:
            break
        time.sleep(2)
    stop_server_ng(proc)
    raise QwenUnavailable(f"the Qwen server did not start (see {log.name})")


def stop_server_ng(proc) -> None:
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass


def target_ng(job_id: str, window: int = None):
    """(clip path, prompt, label) for the job's film, or one window of a chained film."""
    src = h3_reroll.resolve_source_ng(job_id)
    job_dir = Path(src.job_dir)
    try:
        man = h3_reroll.load_manifest_ng(src)
    except ValueError:
        man = None                                   # a single window: the film is the clip
    if man is not None:
        count = len(man["windows"])
        if window is None:
            raise ValueError(f"this film has {count} windows; say which one to check")
        if not 1 <= window <= count:
            raise ValueError(f"window must be 1 to {count} (got {window})")
        w = man["windows"][window - 1]
        return job_dir / w["clip"], str(w.get("prompt") or ""), f"window {window}"
    metrics = next(job_dir.glob("*.metrics.json"), None)
    prompt = str(json.loads(metrics.read_text(encoding="utf-8")).get("prompt") or "") if metrics else ""
    if not src.mp4_path or not Path(src.mp4_path).is_file():
        raise LookupError("the film for that job is not on disk")
    return Path(src.mp4_path), prompt, "the clip"


def _beats(data) -> list:
    beats = []
    for b in (data or {}).get("beats") or []:
        if not isinstance(b, dict):
            continue
        outcome = str(b.get("outcome") or "unclear").strip().lower()
        fr = b.get("frames") if isinstance(b.get("frames"), list) else []
        nums = [int(x) for x in fr if isinstance(x, (int, float))][:2]
        beats.append({"intended": str(b.get("intended") or "").strip(),
                      "observed": str(b.get("observed") or "").strip(),
                      "outcome": outcome if outcome in OUTCOMES else "unclear",
                      "frames": nums, "why": str(b.get("why") or "").strip()})
    return [b for b in beats if b["intended"] or b["observed"]]


def describe_ng(base, clip, numbers, width, extra="") -> tuple:
    """(literal notes, the JPEGs shown). The model is given the frames and their times and NOT the prompt."""
    jpegs = frames_ng(clip, numbers, width)
    notes = ask_ng(base, DESCRIBE_SYSTEM,
                   f"These {len(numbers)} frames are in time order from one video ({_times(numbers)}).{extra} Describe them.",
                   jpegs, max_tokens=2500)
    return notes, jpegs


_PICTURE = re.compile(r"^\W*picture\s+(\d+)\b[^:]*:\s*(.*)$", re.I)
THUMB_WIDTH = 288


def parse_notes_ng(notes: str, count: int) -> tuple:
    """The model's lines -> ({picture number: its line}, the 'ending' line or ''). Anything it wrote that is not a
    numbered picture line is kept in the ending/extra text so nothing it said is hidden."""
    by_picture, ending, extra = {}, "", []
    for line in (notes or "").splitlines():
        line = line.strip().lstrip("*-• ").strip()
        if not line:
            continue
        m = _PICTURE.match(line)
        if m and 1 <= int(m.group(1)) <= count:
            by_picture[int(m.group(1))] = m.group(2).strip()
        elif line.lower().startswith("ending"):
            ending = line.split(":", 1)[-1].strip()
        else:
            extra.append(line)
    return by_picture, (ending or " ".join(extra)).strip()


def describe_clip_ng(job_id: str, window: int = None) -> dict:
    """What the model literally sees in a finished clip, frame by frame, WITHOUT being told the prompt and WITHOUT
    any verdict: each row is a thumbnail and its note, for the person to read. (The judging steps over-called
    failures in testing; the blind description was the useful part.) Same refusals as check_clip_ng."""
    clip, prompt, label = target_ng(job_id, window)
    if h3_jobs.busy_ng() is not None:
        raise GpuBusy("a render is running; describe the clip when it has finished (both need the GPU memory)")
    count = stitch.probe_frames_ng(clip)
    seconds = count / FPS
    numbers = indices_ng(count, max(MIN_FRAMES, min(MAX_FRAMES, round(seconds * SAMPLE_FPS))))
    base = configNG.get_qwen_review_base_url()
    with _lock:
        proc = start_server_ng(base)
        try:
            notes, _ = describe_ng(base, clip, numbers, REVIEW_WIDTH)
        finally:
            if proc is not None:
                stop_server_ng(proc)
    by_picture, ending = parse_notes_ng(notes, len(numbers))
    thumbs = frames_ng(clip, numbers, THUMB_WIDTH)
    rows = [{"n": i + 1, "t": round(numbers[i] / FPS, 1), "note": by_picture.get(i + 1, ""),
             "jpeg": base64.b64encode(thumbs[i]).decode()} for i in range(min(len(numbers), len(thumbs)))]
    return {"target": label, "seconds": round(seconds, 1), "rows": rows, "ending": ending,
            "raw": notes if not by_picture else "", "prompt": visual_part_ng(prompt)}


def check_clip_ng(job_id: str, window: int = None) -> dict:
    """Run the four steps on a finished job's clip. Raises LookupError / ValueError for a bad job or window,
    GpuBusy while a render runs, QwenUnavailable when the model cannot be reached or started."""
    clip, prompt, label = target_ng(job_id, window)
    if not prompt.strip():
        raise ValueError("there is no recorded prompt for this clip to check it against")
    if h3_jobs.busy_ng() is not None:
        raise GpuBusy("a render is running; check the clip when it has finished (both need the GPU memory)")
    count = stitch.probe_frames_ng(clip)
    seconds = count / FPS
    n = max(MIN_FRAMES, min(MAX_FRAMES, round(seconds * SAMPLE_FPS)))
    numbers = indices_ng(count, n)
    visual = visual_part_ng(prompt)
    base = configNG.get_qwen_review_base_url()
    with _lock:
        proc = start_server_ng(base)
        try:
            notes, _ = describe_ng(base, clip, numbers, REVIEW_WIDTH)
            first = json_ng(ask_ng(
                base, JUDGE_SYSTEM,
                f"The prompt the video was made from:\n\n{visual}\n\nA literal description of {len(numbers)} frames of the video "
                f"({seconds:.1f} s):\n\n{notes}\n\nJudge each beat.", [], max_tokens=2500))
            if first is None:
                raise QwenUnavailable("the model's judgement was not in the expected form; check again")
            beats = _beats(first)
            for b in beats:
                b["verdict"], b["evidence"], b["thumbs"] = None, "", []
                if b["outcome"] == "achieved":
                    continue
                a, z = (b["frames"] + b["frames"])[:2] if b["frames"] else (1, len(numbers))
                a, z = max(1, min(a, z) - 1), min(len(numbers), max(a, z) + 1)
                span = indices_ng(count, CONFIRM_MAX_FRAMES, numbers[a - 1], numbers[z - 1])
                zoom, jpegs = describe_ng(base, clip, span, CONFIRM_WIDTH,
                                          " Pay particular attention to what supports the character's body in each picture.")
                got = json_ng(ask_ng(
                    base, CONFIRM_SYSTEM,
                    f"The intended outcome: {b['intended']}\n"
                    + (f"A first look says it did not happen: {b['why'] or b['observed']}\n"
                       if b["outcome"] == "failed" else
                       f"A first look could not tell whether it happened ({b['why'] or 'the ending was not clear'}).\n")
                    + f"\nLiteral description of the frames:\n{zoom}\n\nDid the intended outcome happen?", [], max_tokens=700)) or {}
                verdict = str(got.get("verdict") or "unclear").strip().lower()
                b["verdict"] = verdict if verdict in VERDICTS else "unclear"
                b["evidence"] = str(got.get("evidence") or "").strip()
                step = max(1, len(jpegs) // THUMBS_PER_BEAT)
                b["thumbs"] = [{"t": round(span[i] / FPS, 1), "jpeg": base64.b64encode(jpegs[i]).decode()}
                               for i in range(0, len(jpegs), step)][:THUMBS_PER_BEAT]
            confirmed = [b for b in beats if b["verdict"] == "confirmed"]
            rewrite, warning = None, None
            if confirmed:
                got = json_ng(ask_ng(
                    base, REWRITE_SYSTEM,
                    f"The description:\n{visual}\n\nBeats that failed:\n" + "\n".join(
                        f"- intended: {b['intended']}\n  what happened: {b['observed']}\n  evidence: {b['evidence']}"
                        for b in confirmed), [], max_tokens=1800)) or {}
                text = str(got.get("rewrite") or "").strip()
                if text.startswith("[Shot"):
                    rewrite = with_rewrite_ng(prompt, text)
                else:
                    warning = "the model's rewrite was not usable, so none is offered"
        finally:
            if proc is not None:
                stop_server_ng(proc)
    return {"target": label, "seconds": round(seconds, 1), "frames_used": len(numbers), "beats": beats,
            "failed_confirmed": len(confirmed), "rewrite": rewrite if rewrite != prompt else None, "warning": warning}
