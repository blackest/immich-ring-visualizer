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
