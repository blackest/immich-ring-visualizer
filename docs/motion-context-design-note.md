# Motion Context: what it does, what our runner already does, what a port would be (2026-12-04)

Source of the idea: NikoDemon80/ComfyUI-H3-Motion-Context (GPL-3.0, ComfyUI nodes, README only read; none of its code
was opened). Our licence is PolyForm Small Business, so nothing may be copied from it: this note works from the README's
description of the problem and from our own runner. Any port is clean-room.

## What the README claims

Chaining H3 clips through ComfyUI's stock "Add Guide" has two losses:

1. **Pixel round trip at every join.** The previous clip is decoded, resized and re-encoded. He says that is where colour
   drift and softening down a long chain come from. His fix: slice the previous clip's tail out of its LATENT, so the carried
   frames are exactly what the model made.
2. **Sound restarts.** He says stock anchoring runs audio forward from a frame, so the model writes new audio that resembles
   the old. His fix: the carried audio window must END at the join and reach backwards into sound already played.

He also admits: quality still degrades down a chain (audio goes dull first), joins were verified narrowly (beat-driven music,
spoken word, one Windows machine, one resolution, one sampler), and resolution cannot change mid-chain on the latent path.

## What our runner already does (generate_staged.py, vendored)

- The chain hands over the previous window's last decoded frame as the next window's first-frame keyframe, and
  `--chain-context-frames` (a multiple of 17, defaults to 17 for extend and video-to-audio) carries the frames BEFORE it as
  `history_frames`, plus `history_audio` (the previous window's audio tail at 32 kHz) as history rows "just before the target
  on the clock, so motion and voice continue instead of restarting". (Correction: I said earlier our windows restart the
  sound. They do not; the audio history is already carried.)
- The audio history is encoded and positioned with a fractional offset (`history_audio_offset`), the same 5/3-frame
  arithmetic his README calls a bug he fixed (an 8 ms lateness).
- Seams: the duplicate first frame is dropped, the colour is matched across the seam (`seam_colour_match`), and the audio is
  cross-faded over one frame (42 ms) in the join.
- ComfyUI-side joins are not comparable; this is our own pipeline.

## The real difference

Only the video history (and the keyframe) take the round trip: the previous window is VAE-decoded to 8-bit pixels, then the
tail is VAE-encoded again (`encode_video_rows(..., sample=True)`) in the `media_encode` phase. The audio history is also
decoded to a waveform and re-encoded. Carrying the latent rows instead would skip those round trips. At the decode site
(`video_rows[n_cond_v:]` after the denoise) the generated rows still exist, in the same normalised, patchified form the encode
path produces (the decode step de-normalises them with the VAE's mean and std).

## What a port would need (not started)

1. Keep the last latent frames (and last audio latents) of each window in memory next to its decoded output.
2. Feed them as `history_rows` / `history_audio_rows` for the next window, skipping `media_encode`.
3. Same canvas size required (a latent cannot be resized): refuse or fall back to pixels when the size differs.
4. Time bookkeeping to settle: the VAE is causal (1 frame, then 4 per latent). Our history is 17 frames per step
   (1+4x4) encoded from scratch, so its first latent is a single frame; a tail sliced from the middle of a clip is whole
   4-frame groups. The row positions in `packing.py` would need checking, and the first-frame keyframe stays pixel-based
   unless the last latent can stand in for it.
5. A parity test: same seed, same prompt, latent carry vs pixel carry, compare seam statistics (colour step, softness).

## Value for us, honestly

- **Speed: none.** `media_encode` is about 6.6 s per window in our metrics (of roughly 390 s a window): under 2%.
- **Quality: unproven and probably small.** Our chains are 2 or 3 windows (10 s, 15 s), so at most two round trips. His
  drift argument is about chains of "as long as you like". We already match colour at the seam.
- **Audio:** the one place that might matter, since audio loses its top end per round trip, and our audio history is also
  decoded and re-encoded. Unmeasured.

## Verdict

Low priority. The ingredient he is proud of (audio continuing across the join) is something we already do. The latent carry
is a modest cleanliness gain that would pay off only for chains much longer than our 15 s. Cheap first step if wanted:
measure it. Render a 4-window chain, then look at colour drift (mean/contrast per window) and the high-frequency audio level
per window, to see whether there is any drift to fix. If there is none, drop the idea.

## Measured, no GPU (2026-12-04)

The drift measurement turned out not to need a render: two existing 6-window chains with every window saved separately
(`exportsNG/_h3gen/7872f1c32d9b`, `7e12b7561168`, same settings, 768x448 Fast Low memory). Per window, from ffmpeg: mean
luma, saturation, an edge-strength proxy for sharpness, overall audio RMS and the level above 8 kHz.

- No monotonic trend in any of them down the six windows. Luma 69/75/62/64/69/75, edge 16/17/13/18/10/11 (first chain);
  audio >8 kHz -88/-88/-71/-92/-82/-82 dB and -84/-76/-76/-73/-72/-78 dB. The audio RMS is flat.
- Caveat: each window has its own prompt, so the content changes, which moves these numbers more than drift would. A
  compounding loss ("photocopy of a photocopy") would still show as a slide, and there is none, over 6 windows against our
  usual 2 to 3.
- So there is no measured problem for a latent carry to fix. Decision: shelved. Revisit only if long chains (well past 15 s)
  become a use and drift shows up there.

## The other three videos in the same video (Beyond Frame AI, 2026-12-03)

- pi-H3 (Lakonik): 2/4-step adapters, first-frame and first+last-frame only, H3 community licence (excludes EU/UK/KR/US).
  Phosphene 5.0.111 already has a clean-room MLX loader (`scripts/h3_drafts_lib/pih3_adapter.py`) behind its Fast and
  Ultra-fast drafts. Our vendored runner has no pi-H3. Not for reference renders (needs FL2VA, not Ref2VA).
- RefMod Pilot (vavo): ComfyUI workflows over Luisacaotica's RefMod nodes; nothing we lack.
- Relay VSR (kopperx, Apache-2.0): 4x video upscaler, Wan sparse references plus a compact decoder; Linux and NVIDIA only.
  Our Sharp 2x remains the Mac option.
