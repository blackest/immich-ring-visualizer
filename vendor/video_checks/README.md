# video_checks

Cheap, model-free checks on a finished clip. Runs on the app's own venv (Python 3.14), CPU only.

    venv/bin/python vendor/video_checks/body_track.py CLIP.mp4 [--json OUT.json]

`body_track.py` uses MediaPipe's hand and pose landmarkers on every frame and prints hands found, body
found, hip speed (in body-heights a second) and flags: `fall`, `body_lost`, `hands` (more than 2).

What it can and cannot do (tested 2026-11-26 on the film-noir fire-escape clips): it loses the person when
she is hidden by a sill or steam, so it does not see that fall; hands and pose need a large, visible person.
Measurements to read, not a verdict.

## Models (not in git, 38 MB)

    cd vendor/video_checks/models
    B=https://storage.googleapis.com/mediapipe-models
    curl -fLO $B/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
    curl -fLO $B/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task

## Install

    uv pip install --python venv/bin/python --no-deps mediapipe absl-py sounddevice cffi pycparser
    uv pip install --python venv/bin/python matplotlib      # mediapipe imports it on load

Or just rebuild from requirements.lock (pinned, installed with --no-deps). Plain `pip install mediapipe` adds
opencv-contrib-python beside opencv-python, which is the duplicate-cv2 trouble to avoid.
