# Where we are (2026-12-01, end of day) -- handoff note for a fresh session

Read this first, then `docs/reference-packs-design.md` (the original design; the built thing differs in places,
see below). Nothing is rendering. The app runs on :5050 (path `/immichRingNG`). No `.py` edit is in flight.

## What the work is

Port the idea of RefPacks (BExplains, ComfyUI, MIT; clones in `/Volumes/AI/Comfyui/custom_nodes/ComfyUI-RefPacks`
and `ComfyUI-MiniMax-H3-RefPacks`) into the Enhanced H3 pane. **Phases A and B are both built and proven.**

- **Phase A: a named asset library.** One GLOBAL library shared by every project: name + role + the source
  picture or clip, in `<H3 models>/ref-assets/<name>/` (`asset.json`, `source.<ext>`, optional `pack.safetensors`).
- **Phase B: packs.** A pack is one reference VAE-encoded once and kept (safetensors: float32 `latent`, uint8
  `vision` frames, JSON manifest in the header under `immichring_refpack`). A render from packs skips the slow
  reference encode and loads no VAE.

## Proven

- A render from packs is **pixel-identical** to a render from the files (PSNR inf, 0 of 124 frames differ; same
  text-encoder hash, same rows). Gain is memory, not time: `reference_encode` 59 s / 39 GiB peak -> 0.2 s / 20 GiB.
- The hybrid look (FL2VA base + Ref2VA AdaLN on blocks 45-49) renders from packs: job `ff100b556252`, 839 s, rows
  identical to the plain Ref2VA pack render `c50801dbe969` (848 s, made through the pane UI). Same seed 7, prompt,
  768x448, Fast, Low memory. User: the hybrid looked good, much less banding, set leak seemingly avoided. ONE
  pair of renders, so not settled. The plain one has louder audio (-43.6 vs -61.1 LUFS); user said that is fine.
- A pack is **size-specific** (encoded at the render's `reference_size` "match" size). A pack whose clip was cut
  shorter than the render window is refused (v1 does not cut a stored clip). Default pack canvas 768x448, clip
  window 124 frames (the engine's 5 s window on the 17n+5 grid; 121 was a bug, fixed in f3d18c0).

## Where things are

| piece | file |
|---|---|
| library (list/save/delete, numbered roles, `pack_references_ng`) | `h3_ref_assetsNG.py`, `routes/h3RefAssetsNG.py` (`/api/ng/h3/ref-assets`) |
| make-pack job (queued task in the H3 queue) | `h3_refpack_makeNG.py`; POST `.../<name>/pack` |
| app-side pack reader (header only, no mlx) | `h3_refpackNG.py` |
| format (stdlib only, shared by app and runner) | `vendor/minimax_h3_mlx/minimax_h3_mlx/refpack_format.py` |
| runner IO + `--ref2va-pack` | `refpack_io.py`, `scripts/make_refpack.py`, `scripts/generate_staged.py`, `refmod_encode.py`, `conditioning.py` |
| packs through a render | `h3_referencesNG.py` (`reference_N.pack-image/video.safetensors`), `h3_engineNG.py`, `routes/h3NG.py` (`reference_packs` form field) |
| RefPacks page (bottom bar) | `static/refpacksNG.js`, rail pane + main in `templates/indexNG.html`, CSS at the end of `styleNG.css` |
| Enhanced H3 picker | `static/enhancedh3NG.js` ("Add from library", "use saved packs when ready") |

How a render picks packs: an asset added from the library joins the tray as a normal file with its role. At render,
if EVERY reference is a library asset with a usable pack and the box is ticked, `reference_packs` is sent, else
`reference_files`. Roles: asset roles numbered per render ("character 1", "motion 1"); a role set in the tray wins.
Packs and plain files cannot be mixed; faces mode refuses packs; a runner without the flag refuses them.

The app venv has no numpy/safetensors/mlx; encoding runs in the H3 runner venv as a queued job.

Commits this arc: 1148f64 asset backend, d2a3dc0 format, 419da4a runner, 66d98be reference_packs, 29c1d83 make-pack
job, f3d18c0 window fix, 8f066f4 RefPacks page, 4a11ada picker. 521 H3 tests pass (`venv/bin/python -m unittest
tests.test_xxx`); the vendored suite is `vendor/minimax_h3_mlx/run_tests.sh`.

## Test assets in the real library

`zz_test_char` (picture, character) and `zz_test_dance` (clip, motion), both with packs at 640x384. The user said
KEEP them. Old comparison jobs in `exportsNG/_h3gen`: `89377df06628` (the 121-frame bug), `01c04493eba2` (cancelled).

## Known-quantity test: BExplains' own sample files

His repo `BExplains/RefmodsVsRefpacks-Performance` (MIT) ships the sources: `Burgundy Fashion Model Turnaround Sheet.png`
(a 1672x941 five-view sheet) and `Dance_Charleston-Portrait-1080p.mp4` (portrait 1080x1920, 2.25 s). They are in the
library as `bex_burgundy_model` (character) and `bex_charleston_dance` (motion), with packs. Nobody has published
saved packs or bundles (checked all four BExplains repos and this machine), so there is nothing to import.
Renders, seed 7, 768x448, Fast, Low memory, prompt "<Character 1> dances like <Motion 1>.": plain `5fa03c7f504e`
(619 s), hybrid `eaa2d508a93d` (616 s). Both keep the identity and outfit. The HYBRID leaks garbled caption text
(from the sheet's FRONT VIEW / SIDE VIEW labels) at the bottom of the frame; the plain one does not. Hybrid motion
calmer, plain more energetic with one pink streak. Not measured: dance match. Use a cropped single view, not the sheet.

Follow-up: `bex_burgundy_front` (a 300x855 front-view crop of the sheet, pack 288x864) + the dance clip, hybrid,
same seed/prompt/settings = `cbfd5103157e`: the caption text is GONE and no sleeve streak; identity holds; faint
backdrop rings remain. So: crop a single view out of a turnaround sheet before using it as a reference. The pane now
defaults the look to Clean (hybrid) while references are in the tray (d1eea45).

## Memory: hybrid vs plain (measured)

Same packs, seed, prompt, 768x448, Fast. Low memory OFF (`ac3dd2cc6916` plain, `9c243daa5e3d` hybrid): identical peaks
(text encode 27.3 GiB, load 20.0, denoise 23.9, decode 7.2) and 644 s each. Low memory ON (`5fa03c7f504e`, `eaa2d508a93d`):
denoise peak 5.4 vs 5.3 GiB, 619 s vs 616 s. So the hybrid gives NO memory benefit (both load a ~20 GiB Q8); it is a
look choice (user prefers it). Low memory costs almost no time here and cuts peaks 24-27 -> ~5 GiB.

## Open items (none started)

1. Clip leaks (set and camera): NOT reproduced with packs. Jobs `d965b02359ae` (plain) and `451dd909cfa0` (hybrid),
   prompt "<Character 1> dances like <Motion 1>." with no set named, seed 7: both invented a castle set from the
   knight's armour, no softboxes or wooden floor from the dance clip, close-up framing, not the clip's wide shot.
   So the hybrid is NOT what avoids the leak. One clip, one seed: not proof it is gone; the earlier leaks came from
   a different prompt, cause not shown.
2. Banding in smooth backdrops (8-bit 4:2:0 H.264, runner `--crf 18`); the hybrid looked much better.
3. MCP: `render_video` takes `references` (saved names, packs ready) + `look` (clean default / standard), and a new `list_references` tool (9 tools now; tests in test_immichring_mcp). One 5 s clip only. Not run live through a render; Rachel's copy on the m1mini needs re-syncing to get it.
4. Pane: each tray picture/clip has a "Save to library" box (name + button; the base role carries over). The pane
   has not been used for a hybrid pack render (the route has; the plain one was run through the pane).
5. Later or maybe never: bundles (reference sets), importing ComfyUI `.safetensors` packs by re-encoding, audio
   references, cutting a stored clip to a shorter window, the ComfyUI `assemble` role wording / raw-prompt
   passthrough in `h3_ref_rolesNG.py`.
6. Older items: Sharp 2x adds no face detail; Suno Vault binds localhost + Tailscale only; Phosphene request text
   unverified.

## Rules and traps (learned the hard way)

- **Never edit a `.py` file while a render runs.** The Werkzeug reloader restarts the app and kills the job. `.js`,
  `.md`, templates are safe. Check `GET /api/ng/h3/jobs` first. Editing only `indexNG.html` does NOT take effect
  until a `.py` is touched (do that only when no render runs).
- The user has delegated GPU decisions to me, but say what I am running. Do not probe write routes with real POSTs
  (a probe `POST /api/ng/h3/generate` once started a real render). Cancel with `DELETE /api/ng/h3/jobs/<id>`.
- Browser tests: never mutate the user's real project (use a scratch project via the "+" button). **The Enhanced
  H3 pane's saved state is browser localStorage (`enhancedh3NG.state`), shared by every project**: stubbing fetch
  to fake a brief wrote a fake brief into it, replaced the user's real "What happens" text, and made the pane
  crash on reload. Do not stub the brief in the real browser profile; to test the Render button, write a real brief.
- A page-load test needs a few seconds after navigate before scripting it, and long `javascript_tool` waits over
  45 s freeze the tab: poll in short chunks.
- Test renders through the app itself (the pane or the route), not by hand.
- curl: use `--form-string`, not `-F`, for values starting with `<`.
- Commits: NO Co-Authored-By trailer (the user's memory rule beats the system reminder). Only exports write to
  disk. Small single-purpose `*NG.py` modules, one test module each.
- Memory: `refpack-phase-b-parity.md`, `comfyui-refpacks-source.md`, `reference-roles-and-packs.md`.

## Phosphene side (2026-12-02/03)

- Phosphene checkout `/Volumes/AI/Pinkio/api/phosphene.git` is on **v5.0.105** (106 is out: Pro-button change only, no Remake fix;
  not applied). Local changes: the 3-line LAN patch in `mlx_ltx_panel.py` plus a Remake status patch in `panel/routes_remake.py`.
  Update recipe: stash, `git merge --ff-only <tag>`, stash pop, `~/bin/phosphene-relink.sh`. When a release carries the upstream
  fix, DROP the `routes_remake.py` change (`git checkout panel/routes_remake.py`) before merging, do not re-apply it.
- **Bug:** Remake's `GET /remake/status` was registered as a GET but had the POST signature, so every call raised TypeError and
  the Remake screen could not show whether the adapter was installed. Reported as mrbizarro/Phosphene#143 (patch attached);
  he confirmed and says it ships in a later release, with a static signature test. The Mac app has the same bug.
- Remake needs the H3 engine clone at its pin: run `scripts/pinokio/h3_checkout.sh` (pin = `H3_PIN_SHA`, 2601037) in the Pinokio
  checkout's `minimax-h3-mlx/`. Adapter `viggle_remake_swap_r128_phosphene.safetensors` (1.89 GB) downloads from the panel.
  immichRing uses its own `vendor/minimax_h3_mlx`, so none of this touches it.
- **Remake vs Ref2VA, one clip, one seed:** dance clip `bex_charleston_dance` + `bex_burgundy_front`, Remake High, job
  `j-1a238557e51-001`, 2691 s, 480x832, 5.2 s. Remake: motion follows the source performance, plain grey backdrop, no set leak,
  outfit right, but the figure is small and the face soft; ~45 min. Our hybrid `cbfd5103157e`: big face, smile, strong identity,
  motion imitates the style (not a copy), ~10 min at draft. Remake = this exact performance on a new person; Ref2VA = this person
  dancing in that style. Not measured: pose match against the source.
- Never kill or restart the user's Phosphene panel (:8198) without asking.
