#!/usr/bin/env python3
"""
Immich Ring Visualizer
-----------------------
A small local tool: pick a reference face, see nearest matches arranged
in confidence rings around it. Click any thumbnail to recenter.

Run:
    pip install flask psycopg2-binary requests --break-system-packages
    python3 ring_viz.py

Then open http://localhost:5050
"""

from flask import Flask

from routes.video import video_bp
from routes.folder import folder_bp
from routes.export import export_bp
from routes.immich import immich_bp
from routes.main import main_bp
from routes.charsheet import charsheet_bp
from routes.mainNG import mainNG_bp  # NG: new blueprint, no changes to existing ones
from routes.videoNG import videoNG_bp  # NG: new blueprint, no changes to existing ones
from routes.immichNG import immichNG_bp  # NG: new blueprint, no changes to existing ones
from routes.folderNG import folderNG_bp  # NG: new blueprint, no changes to existing ones
from routes.exportNG import exportNG_bp  # NG: new blueprint, no changes to existing ones
from routes.generateNG import generateNG_bp  # NG: new blueprint, no changes to existing ones
from routes.settingsNG import settingsNG_bp  # NG: new blueprint, no changes to existing ones
from routes.chatNG import chatNG_bp  # NG: new blueprint, no changes to existing ones
from routes.rachelNG import rachelNG_bp  # NG: new blueprint, no changes to existing ones
from routes.charactersNG import charactersNG_bp  # NG: new blueprint, no changes to existing ones
from routes.videogenNG import videogenNG_bp  # NG: new blueprint, no changes to existing ones
from routes.hdmultiNG import hdmultiNG_bp  # NG: new blueprint, no changes to existing ones
from routes.kleinNG import kleinNG_bp  # NG: new blueprint, FLUX 3 Klein pictures
from routes.outpaintNG import outpaintNG_bp  # NG: new blueprint, Make vertical (AI fill) for Animate clips
from routes.comfyNG import comfyNG_bp  # NG: new blueprint, no changes to existing ones
from routes.h3NG import h3NG_bp  # NG: new blueprint, no changes to existing ones
from routes.h3RefAssetsNG import h3RefAssetsNG_bp  # NG: /api/ng/h3/ref-assets (named reference assets)
from routes.enhancedh3NG import enhancedh3NG_bp  # NG: new blueprint, no changes to existing ones
from routes.h3libraryNG import h3libraryNG_bp  # NG: new blueprint, no changes to existing ones
from routes.h3_rerollNG import h3RerollNG_bp  # NG: new blueprint, no changes to existing ones
from routes.h3BatchNG import h3BatchNG_bp  # NG: new blueprint, no changes to existing ones
from routes.h3_toolsNG import h3ToolsNG_bp  # NG: new blueprint, no changes to existing ones
from routes.musicNG import musicNG_bp  # NG: new blueprint, no changes to existing ones
from routes.speechNG import speechNG_bp  # NG: new blueprint, no changes to existing ones
from routes.talkNG import talkNG_bp  # NG: new blueprint, no changes to existing ones
from routes.finishNG import finishNG_bp  # NG: new blueprint, no changes to existing ones
from routes.sceneNG import sceneNG_bp  # NG: new blueprint, no changes to existing ones

app = Flask(__name__)
app.register_blueprint(video_bp)
app.register_blueprint(folder_bp)
app.register_blueprint(export_bp)
app.register_blueprint(immich_bp)
app.register_blueprint(main_bp)
app.register_blueprint(charsheet_bp)
app.register_blueprint(mainNG_bp)  # NG: /immichRingNG, additive only
app.register_blueprint(videoNG_bp)  # NG: /api/ng/preview-video etc, additive only
app.register_blueprint(immichNG_bp)  # NG: /api/ng/find-by-filename etc, additive only
app.register_blueprint(folderNG_bp)  # NG: /api/ng/analyze-folder, additive only
app.register_blueprint(exportNG_bp)  # NG: /api/ng/export-job (full Export Settings support), additive only
app.register_blueprint(generateNG_bp)  # NG: /api/ng/generate/* (character-sheet job queue), additive only
app.register_blueprint(settingsNG_bp)  # NG: /api/ng/settings/* (venv maintenance actions), additive only
app.register_blueprint(chatNG_bp)  # NG: /api/ng/chat/* (Ollama chat proxy), additive only
app.register_blueprint(rachelNG_bp)  # NG: /api/ng/rachel/* (Hermes agent chat proxy), additive only
app.register_blueprint(charactersNG_bp)  # NG: /api/ng/characters (picker grid), additive only
app.register_blueprint(videogenNG_bp)  # NG: /api/ng/videogen/* (LTX image-to-video job queue), additive only
app.register_blueprint(outpaintNG_bp)  # NG: /api/ng/outpaint/* (Make vertical: a finished Animate clip made tall with AI fill), additive only
app.register_blueprint(kleinNG_bp)  # NG: /api/ng/klein/* (Klein pictures from text or up to three references), additive only
app.register_blueprint(hdmultiNG_bp)  # NG: /api/ng/hdmulti/* (HiDream edit/multi-ref one-off jobs), additive only
app.register_blueprint(comfyNG_bp)  # NG: /api/ng/comfy/* (arbitrary ComfyUI workflow from a PNG's metadata), additive only
app.register_blueprint(h3NG_bp)  # NG: /api/ng/h3/* (MiniMax-H3 prompt/image-to-video job queue), additive only
app.register_blueprint(h3ToolsNG_bp)  # NG: /api/ng/h3/loras/<name>/convert and the other H3 prep tools, additive only
app.register_blueprint(h3RerollNG_bp)  # NG: /api/ng/h3/jobs/<id>/windows|reroll|restitch (re-roll one window of a chain), additive only
app.register_blueprint(h3BatchNG_bp)  # NG: /api/ng/h3/batch* (a scene of 5 s windows, each with its own reference pictures), additive only
app.register_blueprint(h3RefAssetsNG_bp)  # NG: /api/ng/h3/ref-assets/* (named reference assets), additive only
app.register_blueprint(enhancedh3NG_bp)  # NG: /api/ng/enhanced-h3/* (OpenH3-IR brief compiler, split per chained window), additive only
app.register_blueprint(h3libraryNG_bp)  # NG: /api/ng/h3-library/* (browse the 1,000-clip H3 prompt dataset), additive only
app.register_blueprint(musicNG_bp)  # NG: /api/ng/music/* (YuE2 style+lyrics-to-song job queue), additive only
app.register_blueprint(speechNG_bp)  # NG: /api/ng/speech/* (text-to-speech job queue: preset, character voice or clip), additive only
app.register_blueprint(talkNG_bp)  # NG: /api/ng/talk/* (speak a script on a character's face: Speech then an H3 audio-drive render), additive only
app.register_blueprint(finishNG_bp)  # NG: /api/ng/finish/* (soft finish: a per-frame colour pass on a finished clip via ComfyUI), additive only
app.register_blueprint(sceneNG_bp)  # NG: /api/ng/scene/* (a script of lines said by different characters, rendered as one joined clip), additive only
if __name__ == "__main__":
    # use_reloader on its own (without debug=True) restarts the process
    # when a .py file changes -- picks up backend fixes without a manual
    # restart -- without also turning on the in-browser interactive
    # debugger, which would be a real remote-code-execution surface given
    # this binds 0.0.0.0 and is reachable over Tailscale, not just
    # localhost. Note: a reload triggered mid-job (HiDream render, video
    # analysis) still kills it silently -- job state is in-memory only,
    # nothing here makes that safe.
    app.run(host="0.0.0.0", port=5050, debug=False, use_reloader=True, threaded=True)
