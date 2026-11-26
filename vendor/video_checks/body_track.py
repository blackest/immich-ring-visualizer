#!/usr/bin/env python3
"""Child process: MediaPipe hand + pose tracks for one video, every frame.

    venv/bin/python vendor/video_checks/body_track.py CLIP.mp4 [--json OUT.json]

Prints one summary on stdout and (with --json) the per-frame numbers. Pure CPU, no language model.

Measures, per frame: hands found (and which side), whether a body was found, and the hips' height
(0 = top of picture, 1 = bottom) in body-heights (hip-to-shoulder distance) so speed means the same
at any zoom. Flags:
  fall      hips move DOWN faster than FALL_BH_PER_S body-heights a second for at least FALL_MIN_S
            (walking and climbing down a ladder stay well below it)
  body_lost the body was tracked and then vanished mid-picture (not at an edge), for BODY_LOST_MIN_S
  hands     frames with more hands than the 2 a single person has
Nothing here judges the story; these are measurements for a person (or a later step) to read.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

HERE = Path(__file__).resolve().parent
HAND_MODEL = HERE / "models" / "hand_landmarker.task"
POSE_MODEL = HERE / "models" / "pose_landmarker_heavy.task"

FALL_BH_PER_S = 1.5      # hips: body-heights a second, downward
FALL_MIN_S = 0.4
BODY_LOST_MIN_S = 0.3
EDGE = 0.05              # within this of the picture edge counts as "left the frame"
L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24


def track(path: str):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO, num_hands=4))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=vision.RunningMode.VIDEO, num_poses=1))
    rows, i = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ts = int(i * 1000 / fps)
        h = hands.detect_for_video(img, ts)
        p = pose.detect_for_video(img, ts)
        row = {"t": round(i / fps, 3), "hands": len(h.hand_landmarks), "body": False}
        if p.pose_landmarks:
            lm = p.pose_landmarks[0]
            hip = np.mean([[lm[k].x, lm[k].y] for k in (L_HIP, R_HIP)], axis=0)
            sh = np.mean([[lm[k].x, lm[k].y] for k in (L_SH, R_SH)], axis=0)
            row.update(body=True, hip_x=float(hip[0]), hip_y=float(hip[1]),
                       trunk=float(np.linalg.norm(hip - sh)))
        rows.append(row)
        i += 1
    cap.release()
    return fps, rows


def analyse(fps, rows):
    out = {"fps": fps, "frames": len(rows), "flags": []}
    seen = [r for r in rows if r["body"]]
    out["body_frames"] = len(seen)
    out["max_hands"] = max((r["hands"] for r in rows), default=0)
    extra = [r["t"] for r in rows if r["hands"] > 2]
    if extra:
        out["flags"].append({"kind": "hands", "t": extra[0], "note": f"{len(extra)} frames show more than 2 hands"})
    if len(seen) >= 3:
        trunk = float(np.median([r["trunk"] for r in seen]))
        # downward speed of the hips between tracked frames, smoothed over ~0.25 s
        win = max(2, int(round(fps * 0.25)))
        ts = np.array([r["t"] for r in seen])
        ys = np.array([r["hip_y"] for r in seen]) / max(trunk, 1e-6)
        run_start, best = None, None
        for a in range(0, len(seen) - win):
            b = a + win
            v = (ys[b] - ys[a]) / max(ts[b] - ts[a], 1e-6)     # body-heights / s, + = down
            if v > FALL_BH_PER_S:
                run_start = ts[a] if run_start is None else run_start
                if ts[b] - run_start >= FALL_MIN_S:
                    best = (run_start, float(ts[b]), float(v)) if best is None else (best[0], float(ts[b]), max(best[2], float(v)))
            else:
                run_start = None
        if best:
            out["flags"].append({"kind": "fall", "t": round(best[0], 2), "until": round(best[1], 2),
                                 "note": f"hips drop {best[2]:.1f} body-heights/s (threshold {FALL_BH_PER_S})"})
        out["peak_down_speed"] = round(float(max(((ys[min(a + win, len(seen) - 1)] - ys[a]) /
                                                   max(ts[min(a + win, len(seen) - 1)] - ts[a], 1e-6))
                                                  for a in range(len(seen) - 1))), 2)
        # body vanishing mid-picture: last tracked frame is not at an edge and the clip goes on
        last = seen[-1]
        gap = rows[-1]["t"] - last["t"]
        if gap >= BODY_LOST_MIN_S and EDGE < last["hip_x"] < 1 - EDGE and last["hip_y"] < 1 - EDGE:
            out["flags"].append({"kind": "body_lost", "t": last["t"],
                                 "note": f"body last seen at x={last['hip_x']:.2f}, y={last['hip_y']:.2f}, "
                                         f"then not found for {gap:.1f} s"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--json")
    a = ap.parse_args()
    fps, rows = track(a.video)
    res = analyse(fps, rows)
    if a.json:
        Path(a.json).write_text(json.dumps({"summary": res, "frames": rows}))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
