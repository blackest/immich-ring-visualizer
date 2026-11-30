# Saved reference packs (H3 Ref2VA) -- design note

Status: proposal, nothing built. Written 2026-11-30. Follows the reference roles commit (590183e).

## Reframe (2026-11-30, user): this is named, reusable assets

The point is a library of named things ("Me as Knight", "Charleston", "Grey studio"), each with a role, that
can be picked instead of re-attached. The encoded latent is an optimisation that lives inside an asset.
So the work splits in two:

- **Phase A, assets (no runner change):** an asset = name + role + the source picture or clip, saved in a
  library folder; the Enhanced H3 pane picks assets; the role travels with the asset into the existing
  compiler; encoding still happens at render time. Low risk, ships first.
- **Phase B, cached latents:** add the encoded rows and text frames to the same asset so a render skips the
  122 s encode and its 15.7 GiB peak (the rest of this note). Gated by the parity test.

**Decided (user, 2026-11-30): one global library**, shared by every project, like RefMods.

## What it is for

A reference picture or clip is VAE-encoded at the start of every Ref2VA render. A saved pack is that
encode done once, kept as a named library item, with the role it plays, so a character, a location or a
dance can be picked from a list instead of re-attached.

## What it buys (measured, not assumed)

Render `c34ff06ce3c0` (768x448, 16 steps, picture + 5 s clip, low memory), from its metrics file:

| phase | seconds | peak memory |
|---|---|---|
| reference_encode | 122 | 15.7 GiB |
| joint_denoise | 3754 | 5.9 GiB |
| whole render | 3972 | |

- **Speed:** about 2 minutes of 66 (3%). Not a reason by itself.
- **Memory:** the encode is the render's highest peak, 2.6 times the denoise. A pack skips the video-VAE
  encoder for that reference, so a low-memory machine no longer needs that headroom.
- **Convenience and repeatability:** named, reusable, with the role stored (roles are already in the
  compiler, h3_ref_rolesNG.py).

So this is a library feature with a memory benefit, not a speed feature. Say so when describing it.

## What a pack holds

A folder `<packs dir>/<name>/`:

- `pack.json`: name, kind (image | video), role (character, item, outfit, location, style, motion),
  encoded size (w x h), frame count (clips), source file name, created date, format version.
- `latent.safetensors`: the normalised latent, laid out like a RefMod standalone file (header `refmod_meta`)
  so the existing reader (refmod_io.py) can open it.
- `text_frames/NN.jpg`: the pictures the text encoder sees, written by `sample_text_blocks` (a picture:
  one frame used twice; a clip: 2 fps frames merged in pairs, each pair with its time label). Without
  these the text side would not see the reference at all, which is what a plain RefMod loses.

These are user-saved library assets, like RefMods, not a cache. (The no-disk-cache rule is about
caching.)

## Where it plugs in

- Runner: a new flag `--ref2va-pack DIR` next to `--ref2va-reference`. Same order rules (pictures first,
  then clips, single 5 s window). It loads the rows and the text frames instead of encoding. The vendored
  runner is ours (vendor/minimax_h3_mlx); the Phosphene updater does not touch these flags.
- Engine/jobs/route: `reference_packs` (names) next to `reference_files`; roles come from the pack, an
  explicit role still wins. Compiled prompt unchanged.
- Library: `h3_packNG.py` (list, make, delete), modelled on h3_refmod_makeNG.py / h3_refmod_libraryNG.py;
  make runs in the H3 queue so it never shares the GPU.
- UI: "Save as pack" on a tray reference and a pack picker in the Enhanced H3 pane.

## Decisions to settle with the user

1. **Size is baked in.** A reference is scaled to the render's pixel area ("match"); a pack made for
   768x448 is the wrong size for 1024x576. Choices: (a) store the size, and refuse a mismatch with a clear
   message; (b) encode packs at one fixed size. Proposal: (a).
2. **Clip length.** A clip is cut to the window (17n+5 frames). Packs hold the 5 s window only.
3. **Keep the source file?** A pack without its source cannot be re-encoded at another size. Proposal:
   keep a small copy of the source inside the pack folder (it is a library asset).
4. **ComfyUI RefPacks import:** later, and by re-encoding natively, not by trusting their latents to match
   this VAE.
5. **Audio references and bundles:** separate notes; the packer is ready for audio, nothing loads it.

## Order of work

0. Read the roles render result (job 572579b76697); adjust the compiler wording if it needs it.
1. Small and pure: re-rolls carry roles; the MCP render tool passes roles. Tests only.
2. Browser-check the role picker on a scratch project (never the real active one).
A. **Phase A:** `h3_assetsNG.py` (list, save, delete; name rules as RefMods), route, "Save as asset" on a
   tray reference, an asset picker that fills the tray with the file and its role. Tests; browser check.
3. **Phase B:** pack format and loader in the runner, with a **parity test**: rows loaded from a pack equal rows
   encoded at render time (the keyframe seed is fixed, so they should match exactly), and a render from a
   pack matches a render from the same files.
4. `h3_packNG.py` library + make job + tests.
5. Route fields, then the UI.

Steps 3 to 5 touch engine/runner files: the app restarts on every edit, so they need a window with no
render running.

## Not decided here

Whether to offer this upstream. The Phosphene request (RefPacks) is open; its owner liked encode-once and
roles, no date. The measurement above (encode is 3% of a render; the real saving is memory) belongs in that
conversation if it comes up.
