# RefPacks run-through, 2026-12-05 (working notes, kept in the repo so a reboot cannot wipe them)

Scratch files for this run live in ~/refpack-work (home, durable), not in /tmp.
Plan from the user: do items 1-5 of "what's left", test renders allowed.

1. Real render through the Enhanced H3 pane library picker (UI used for real, not stubbed)
2. Bundles (character + set as one saved unit)
3. Audio references (packer ready, nothing loads them)
4. Import from ComfyUI packs (re-encode natively)
5. Prefix cut of a stored clip longer than the window (v1 refuses)

## Log
- App was not running at start; started with `venv/bin/python ring_viz.py`, log in ~/refpack-work/server.log.

## Item 1: real render through the pane picker
- Browser (Chrome tab) -> Enhanced H3 -> "Add from library": bex_burgundy_front + bex_charleston_dance, "use saved packs" ticked,
  Standard 768x448, Fast, Clean hybrid, Low memory, seed 7, prompt "<Character 1> dances like <Motion 1> in a plain grey studio."
- Job 46f06b1abbad: job dir holds reference_0.pack-image.safetensors + reference_1.pack-video.safetensors, so the pane DID send packs.
- UI finding: clicking "Add from library" twice in quick succession (pick A, click, pick B, click) only added the first;
  the second click was dropped (probably ignored while the first fetch was in flight). Clicking again after ~3 s worked.
  Tray rows show "Reference role: none" even for library assets (role is numbered at render; prompt tags <Character 1>/<Motion 1> still worked).
- RESULT item 1: DONE. Job 46f06b1abbad finished: reference_encode 0.001 s, peaks text 0.8 / denoise 5.2 / decode 2.3 GiB (Low memory), denoise 519 s, 124 frames 768x448.
  Frames checked by eye (first/middle/last, ~/refpack-work/frames): identity + burgundy outfit hold, plain grey studio, NO caption text leak, dance motion present.
  Compared with cbfd5103157e (same two packs, byte-identical pack files, seed 7): the videos differ (PSNR 21 dB) because the compiled prompt differs
  (951 vs 905 chars; the pane restored an older brief), so this is NOT a determinism test; the earlier files-vs-packs identity proof (175d16ae0ef2 vs 88217136017d) stands.

## Item 2: bundles -- DONE
- `h3_ref_bundlesNG.py`: a bundle = name + ordered list of asset names, one JSON file in `<library>/.bundles/<name>.json`
  (dot folder, so the asset listing ignores it). No pictures or latents inside; assets and their packs stay the single copy.
  A bundle naming a deleted asset is listed unusable ("missing asset: x"), not removed. Limits: 9 pictures + 3 clips, no repeats.
- Routes in `routes/h3RefAssetsNG.py`: GET/POST `/api/ng/h3/ref-bundles`, DELETE `.../<name>`.
- UI: RefPacks page has a bundle form (tick assets, name, Save bundle) and a Bundles list; the Enhanced H3 library menu has a
  "Bundles" group; picking one adds every asset to the tray in order. Adds are now a one-at-a-time chain (`adding` flag), a click
  during an add says so instead of being lost.
- Browser-checked on the real page: made zz_test_bundle (front view + dance clip), picked it in Enhanced H3, ONE click put the
  picture and the clip in the tray. Test bundle deleted afterwards. 9 new tests; all 530 H3 tests pass.
- Earlier "second Add from library click was dropped" finding: most likely the page shifted as the tray grew under the automated
  click, not an app bug. The add path is now a guarded chain either way.
- Not done: bundles are not yet reachable from the MCP render_video tool (it takes asset names; a bundle is just a list of them).

## Item 5: a stored clip longer than the window is cut -- DONE
- `refpack_io.load_pack(path, ref_frames)` + `load_pack_references` now apply `fmt.window_plan`: a clip pack longer than the render's
  reference window is cut to its leading window (first latent steps; text-encoder blocks that start inside the window). The old
  "longer than this window" refusal is gone. Still refused: a pack that was CUT SHORTER than the window when it was made.
- A cut is a valid sample, not the same noise draw a fresh encode of the cut clip would give (posterior mean is exact, sampling is not).
- Tests: vendor/minimax_h3_mlx/tests/test_refpack_io.py (new cut test; the old "refuses longer" test now expects a cut). Run with
  the H3 venv python: `PYTHONPATH=. <h3 venv>/bin/python tests/test_refpack_io.py`.
- Real render: asset zz_test_longdance (zz_test_dance looped to 10.3 s / 248 frames; scratch file ~/refpack-work/zz_longdance.mp4), pack made
  through the app with num_frames=248 -> 243 frames, 22.9 MB. Pane render (Add from library: zz_test_char + zz_test_longdance, hybrid, Fast,
  Low memory, seed 7, 768x448): job 91dfe0e14cab, reference_encode 0.001 s, denoise 745 s, peak 6.2 GiB, 124 frames / 5.17 s, identity +
  outfit hold, grey studio, dance motion present (frames checked by eye, ~/refpack-work/frames/91dfe0e14cab.png). Not compared to a
  files render, so "same as a fresh cut" is not claimed.
- zz_test_longdance is left in the library (22.9 MB pack); delete it from the RefPacks page if not wanted.
- The pane's "Make pack" button uses the render window (124 frames), so an in-app pack is never longer than the window. A long pack
  needs POST .../<name>/pack with num_frames (up to 361). No UI field for it yet.

## Item 4: import from ComfyUI packs -- DONE for pictures, clips cannot be imported
- `h3_refpack_comfyNG.py` (stdlib + Pillow; reads the safetensors header and the one vision tensor per image entry by offset; never loads
  latents). Route POST `/api/ng/h3/ref-assets/import-comfy` (multipart file, optional prefix); RefPacks rail has "Import pictures".
- What is recoverable: the PICTURE of an image entry (its vision frame at the size it was encoded) -> a normal asset with the entry's role;
  make our own pack from it. NOT recoverable: a clip (a ComfyUI pack keeps only ~2 fps text-encoder frames, not the clip) -> skipped with
  "add the original clip as an asset". Audio and unknown entries skipped. ComfyUI latents are never used (different runtime).
- Tests: 8 (hand-built safetensors in the layout of ComfyUI-RefPacks/storage.py: F32/F16/U8, skips, bad files, truncation, route). Live: a
  synthetic pack posted to the running server imported its picture (role item, 2x2) and skipped its clip; the test asset was deleted.
- NOT verified against a REAL ComfyUI-written file: none exists on this machine (BExplains published none; checked 2026-12-01). Reader follows
  storage.py by reading, so the first real file may need a fix (vision dtype/layout are the likely spots).

## Item 3: audio references -- NOT BUILT, on purpose
- Evidence: GUIDE.md item 8: a scratch audio-RefMod prototype gave "a suggestive but unproven pitch transfer", and the pack author says voice
  transfer is not validated. refmod_io.py refuses audio RefMods with "voice transfer is unreliable". The model's packing layer
  (ref2va_packing.py) does accept audio reference rows, but the runner has no audio-reference encode path, and the pack format has no audio tensor
  (the design note's "packer is ready for audio" was wrong: refpack_format.py holds only a latent and vision frames).
- Voices already have a working route here: Speech (Qwen3-TTS voice clones) + Talk (--audio-drive lip sync). An audio reference would duplicate
  that with a result that is not validated.
- If wanted later, the honest first step is an experiment, not a feature: encode one voice clip with the audio VAE, pack it as an audio row
  next to a character, render twice (with / without), and measure pitch/timbre against the clip. Only if that shows transfer is a pack kind worth adding.
