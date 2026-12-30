<p align="center"><img src="docs/logo/anahd.png" alt="AnaHD logo" width="128"></p>

# AnaHD

Turns analog and HDZero FPV goggle DVR recordings into clean HD video, offline, on an NVIDIA GPU.

Analog FPV video is soft, grainy and full of transmission damage: rolling scan-line bands,
rainbow colour snow, dropped colour, sparkle. AnaHD repairs that damage from the
neighbouring frames, cleans and upscales the picture with a small video network distilled
from a large diffusion restorer, and keeps the OSD readable. For **HDZero** recordings,
AnaHD switches to an HDZero mode that rebuilds digital breakup sparkles from surrounding
frames and upscales the video without applying analog cleaning. Nothing is uploaded; it all
runs on your PC.

**[⬇ Download AnaHD for Windows](https://github.com/dominic-salas/AnaHD/releases/latest)**  ·  [Project page](https://dvsalas.com/anahd)

Windows 10 or 11, NVIDIA GTX 16 or RTX 20 series or newer. 1.8 GB download, about 5 GB
installed. A 3-minute flight takes about 10 minutes on an RTX 4070 Ti.

<p align="center"><img src="docs/before_after.png" alt="One frame at a playground, with a band of breakup: the recording (left) and AnaHD (right)"></p>

One frame with a band of breakup: the recording on the left, AnaHD at its default settings on
the right. In motion: [before/after video](https://dvsalas.com/assets/video/anahd-before-after.mp4).

**Who it is for.** Pilots who fly analog or HDZero without an action camera and want the
recording they already have to look as good as it can. It does not turn goggle DVR into
GoPro footage: if you need clean video from every flight, carry an action camera.

> **Other cameras and DVRs.** AnaHD started on BetaFPV C03 analog footage and now covers
> multiple setups and HDZero recordings as well. Because every camera, VTX and DVR looks a
> bit different, compare **Learned** with **Classic** on a short clip first.
> [What that means for yours](#cameras-dvrs-and-hdzero-mode)

## Download

**[Download the latest installer](https://github.com/dominic-salas/AnaHD/releases/latest)**
(`AnaHD-<version>-setup.exe`, under Assets) and run it. It installs for your user (no
admin rights), offers a desktop shortcut and a Start-menu entry with an uninstaller, and
brings everything it needs to run: FFmpeg, PyTorch's CUDA libraries and the model.
TensorRT (below) is the one optional extra and is not part of the installer.

The installer isn't code-signed, so Windows may show "Windows protected your PC" when you
run it: press **More info**, then **Run anyway**. To check the file first, compare its
SHA-256 (`Get-FileHash AnaHD-<version>-setup.exe` in PowerShell) with `SHA256SUMS.txt` on
the release page.

**Needs**
- Windows 10 or 11, 64-bit.
- An NVIDIA GeForce GTX 16 or RTX 20 series card or newer (RTX 30, 40 and 50 included)
  and a current driver (one that supports CUDA 12.8). Older cards such as the GTX 10
  series are not supported; AnaHD says so instead of starting. It is tested on an
  RTX 4070 Ti, where PyTorch used at most 1.2 GB of graphics memory, and a user confirmed
  Learned cleaning on a GTX 1660. On GTX 16 cards the learned model runs in full precision
  (half precision can fail on them), which is slower; that GTX 1660 ran at about 3.3 fps for
  1920x1440, without TensorRT.
- Recommended, free: **NVIDIA TensorRT 10.15** for CUDA 12 (the build that goes with the
  app's CUDA 12.8 PyTorch). It makes the GPU steps that support it faster. Without it
  AnaHD runs the same steps in plain PyTorch, with the same picture, just slower; nothing
  is blocked. It is about 2.2 GB, too big for the installer, so the app shows a "Download
  TensorRT" button under its header, once clips are added, that fetches it from NVIDIA into your own AnaHD folder
  (`%LOCALAPPDATA%\AnaHD\tensorrt`, no admin rights). You can also get it from
  [NVIDIA's TensorRT page](https://developer.nvidia.com/tensorrt-getting-started)
  (download the CUDA 12 build, version 10.15). The first time a step uses it, it builds a
  GPU-specific engine (about a minute) and keeps it for later clips.
- About 7 GB of free memory (RAM plus page file) while a clip is cleaned. Games and
  virtual machines running at the same time can use that up; AnaHD then retries the clip
  once and tells you if it still could not finish.
- About 5 GB of disk for the app, and room for the outputs (H.264 at high quality: a
  3-minute flight comes out at about 0.8 GB in 4:3, 2 GB in 16:9).

## Use

<p align="center"><img src="docs/app.png" alt="AnaHD: the clips page with a cut on the timeline, the before/after preview and the remaster settings"></p>

**1 Clips.** Drop recordings (or folders, or the DVR's SD card) on the window or on the
desktop shortcut.

- Pick a clip to play it and scrub through it.
- **Cut** leaves a stretch out: it drops a cut marker at the playhead; drag its edges, or
  select it and type the exact start and end, step either edge by half a second, or set
  it from the playhead. A cut at the very start or end trims the clip. Playback skips the
  cuts, so you see what you will get.
- Choose, at the bottom: the **cleaning** (Learned or Classic), the **export** (one file
  per clip with the cut parts removed, or each kept part as its own file) and where the
  outputs go (next to each recording, or a folder of your choice).
- Recordings with no OSD are taken for digital ones (analog goggle recordings have the
  OSD burned in) and left out; **Include anyway** puts one back.

**Remaster settings**, on the right, apply to every clip you clean:
- **Clean**: the overall clean-up strength, scan-line removal, noise and grain, breakup
  repair and colour noise.
- **Colour**: the C03 lens colour fix, warmth, tint, saturation, contrast, black level and
  the purple-shadow fix.
- **Look**: a film-style grade with vignette and glow, on by default, with its strength.
- **Effects**: smoothness, on by default, which takes out wobble (jello) and small shakes
  (0 = off, for a faster clean); and, off unless you pick them, sharpening, SuperView (4:3
  stretched to 16:9) and motion blur. Each shows what it costs in speed.
- **Advanced / Experimental**, folded: redraw the OSD crisply from your Betaflight font
  (.mcm), off by default. It can draw wrong characters; "Also redraw moving numbers" is
  off as well.

While paused, the preview shows the playhead frame before and after with your settings;
drag the line across it. It updates as you move the sliders. Under the settings is an
estimated speed, highlighted when the chosen effects would take a 3-minute flight past
thirteen minutes. **Reset to defaults** brings back the approved look; the settings are remembered
between runs.

Everything is decided before you press **Clean**, and the clean renders exactly what the
preview showed. Clips are then cleaned one after another in the background, each with its
progress and time left, and the header says when the batch should be done; nothing asks
you anything until they are done. **While a clip is cleaned you watch it:** the preview
shows the frame just cleaned against the recording's, every second and a half (drag the
line), with the frame number and a Stop under it, so a setting that looks wrong in motion
can be stopped a minute in. The view follows the batch from clip to clip unless you pick
another clip to look at.

**2 Results.** Each output against its recording at the same moment: drag the line across
the picture, slide through the clip. **Open output** and **Show in folder** are there too,
with the output's full path. **Clean again** (here or on the Clips page) unlocks a finished
clip, so you can change the settings or cuts and clean it once more.

Closing the window while it works hides it to the notification area: the work goes on,
the PC stays awake, a Windows notification says when it is done, and the AnaHD icon brings
the window back. AnaHD never quits by itself; it quits on **Quit** (window or tray menu) or
when you close the window while nothing is being cleaned.

**Outputs** are named `AnaHD_<recording>.mp4` (with separate parts: `AnaHD_<recording>_part1.mp4`,
...; cleaned again: `AnaHD_<recording> (2).mp4`). They are never overwritten, and your recordings are never changed: renders go to a
`.partial.mp4` that is renamed only once its frame count checks out, so a failed or stopped
run leaves nothing behind. 1440 lines at the picture's own shape: 1920x1440 for 4:3 pictures (2560x1440 for 16:9), the recording's
frame rate, H.264, with the recording's sound (AAC, kept in sync through cuts and parts).

**Command line** (`anahd-cli.exe` in the install folder, or `anahd` from source):

```
anahd flight.mp4                              # -> AnaHD_flight.mp4 next to it
anahd a.mp4 b.mp4 --out-dir D:\clean
anahd flight.mp4 --cut 0-4.5 --cut 2:10-2:31  # leave these stretches out
anahd flight.mp4 --cut 60-75 --parts          # AnaHD_flight_part1.mp4, _part2.mp4
anahd flight.mp4 --no-learned                 # Classic cleaning
```

Other flags: `--no-repair`, `--cpu` (slow, ~3 fps, Classic only), `--nvenc` (GPU encode,
faster, softer), `--model PATH`, `--force` (overwrite), `-o`, `--start`, `--duration`.
Every remaster setting has a flag (`--look-warmth 20`, `--look-motion-blur 39`,
`--look-superview stretch`, `--look-osd-redraw`, ...; `anahd --help` lists them), and
`--no-look` gives the cleaning alone.

## If something goes wrong

- **AnaHD says it needs an NVIDIA card, or that the card or driver is too old.** It needs a
  GTX 16 or RTX 20 series card or newer.
  With such a card, install the newest [NVIDIA driver](https://www.nvidia.com/en-us/drivers/)
  and restart the PC.
- **"Can't be read" on a clip.** The file is damaged, not fully copied, or was cut off when
  the DVR lost power. Copy it from the SD card again, then remove the clip and add it
  again.
- **A clip is left out as digital.** See [below](#cameras-dvrs-and-hdzero-mode):
  select it and press **Include anyway**.
- **It is slow, or stops for lack of memory.** Close games and other programs that use the
  graphics card. Classic cleaning and fewer effects are lighter.
- **The result looks wrong.** Compare **Learned** with **Classic** (bottom of the window) on a
  short clip.

## Report a bug or ask for something

- **A bug:** in the app, **Help > Report a problem**, or
  [open the form](https://github.com/dominic-salas/AnaHD/issues/new?template=bug_report.yml).
- **An idea or request:** in the app, **Help > Suggest an idea**, or
  [open the form](https://github.com/dominic-salas/AnaHD/issues/new?template=feature_request.yml).

Both open a short form on GitHub in your browser (a free GitHub account is needed). From the
app, the bug form comes with the version, Windows, graphics card and last error filled in,
without folders or the names of your recordings. Read it, add what happened, and submit it
yourself; nothing is posted until you do. Errors are also kept in
`%LOCALAPPDATA%\AnaHD\anahd.log` on your PC.

**Help test AnaHD.** Reports from other hardware and DVR setups are especially helpful right now:
- **Other GTX 16-series cards** (GTX 1650, 1650 Super, 1660 Super, 1660 Ti): Learned
  cleaning is confirmed on a GTX 1660, and more 16-series tests help verify speed and stability.
- **Visor and Tinkerglass analog DVR recordings** (analog modules on DJI Goggles 3 and
  similar setups), plus other analog DVRs and HDZero modes (such as 60 fps). If AnaHD takes an
  analog recording for HDZero, press **Clean as analog**.

If you try any of these, open a quick note through
[Suggest an idea](https://github.com/dominic-salas/AnaHD/issues/new?template=feature_request.yml)
or [Report a problem](https://github.com/dominic-salas/AnaHD/issues/new?template=bug_report.yml)
with your card, DVR and how it looked or ran.

## Cameras, DVRs and HDZero mode

AnaHD started on BetaFPV C03 analog recordings and is no longer limited to just C03 footage:
it now includes a dedicated **HDZero mode** trained on HDZero recordings with real breakup noise added to
them, and handles several analog DVR formats, across indoor, outdoor, day and night flights.

**What depends on your setup**
- **The Learned cleaning** (the default for analog). Its network was trained on C03
  recordings. Another camera (different colour, sharpness or noise), VTX or DVR (such as
  Visor or Tinkerglass DVR recordings) can look different from those: it
  will run, but it may over-smooth, invent texture or shift colour. Compare it with
  **Classic** on a short clip (cut the rest) and keep whichever you prefer.
- **The tone and colour look.** Levels are measured per clip, but the default curve and
  vibrance were tuned on C03 footage. The colour sliders change the look from there.
- **The breakup repair thresholds**, tuned on real analog and HDZero breakup recordings.

**What does not**
- **The Classic cleaning** (hand-made: motion-aligned fusion of neighbouring frames,
  stripe and rainbow removal, upscaling) behaves the same on any analog recording.
- **OSD protection** finds the burned-in OSD by its strokes (bright with a dark outline),
  whatever its font or layout, and keeps it sharp while it is on screen; the cleaned picture
  fades in around it, so no box shows. A moving element (the horizon while rolling) is not
  protected.
- **Other DVR formats**: tested on synthetic recordings at 1280x720 (4:3 in bars), 720x480
  NTSC (pixel shape tagged or not), 720x576 PAL at 50 fps, 640x480 MJPEG 4:2:2 (older
  DVRs) and full-frame 16:9: all come out at the right shape (4:3 as 1920x1440, 16:9 as
  2560x1440) with every frame, at the recording's frame rate.

**The digital check assumes a burned-in OSD.** If you fly analog with the OSD off, every
clip will be flagged as digital: use **Include anyway**. If your digital system burns its
OSD into the recording, those clips will not be flagged and will be cleaned like any other
(HDZero recordings are the exception, see below).

**HDZero recordings** are recognised by their frame rate, picture size or detail, and get a
mode of their own: the "sparkles" (coloured blocks and bands) of a weak link are rebuilt from
the frames around them, and the video is upscaled; nothing made for analog video is applied.
**Remove breakup sparkles**, in the HDZero settings, switches the repair off. Where a whole
stretch of frames was lost, what you see there is an estimate from the frames before and
after it. Made on 720p, 90 fps goggle recordings; other HDZero modes are not tested.

## Known limitations

Measured on synthetic recordings with a known clean picture (see `tests/`):
- **Very fast rolls** (a 720°/s flip): the motion is kept exactly (no smoothing or lag),
  but hard edges smear and fine texture flattens. It still measures closer to the true
  picture than a plain upscale (31.8 against 29.8 dB); at 180°/s it is clearly better.
- **Smoothness** leaves wobble where there is little to follow: plain ground close by, open
  sky, heavy breakup and the outer edge of the picture. A pilot name too faint for the OSD
  protection can move slightly with the picture. It isn't used on HDZero recordings.
- **Faint dark halos** along hard edges with the Learned cleaning.
- Breakup lasting more than 3 frames is not rebuilt; whole frames rebuilt during fast moves
  can look painted.
- Content that changes completely from one frame to the next outside the OSD (a strobing
  light) can be taken for breakup and repaired away.
- **The OSD redraw is experimental** and checked on one font and one OSD layout. It can
  draw a wrong character; values that change fast stay as recorded.

## How it works

Per recording, a few sampled frames give the picture area (the DVR adds black borders), the
OSD mask (detail that stays put while the picture moves) and a tone curve. Then, per frame,
on the GPU:

1. **Align.** RAFT-small optical flow at half size, refined with Lucas-Kanade at full size,
   warps the neighbours at -3..+3 onto the current frame.
2. **Repair breakup.** Rows hit by a breakup band are found from row statistics against the
   aligned neighbours and rebuilt from them, weighted by how well they agree. Colour snow
   is found per pixel (analog colour is band-limited, so local chroma noise far above the
   cleanest neighbour's is damage) and replaced from the neighbours; frames that lost
   colour get it back from them.
3. **Restore and upscale** (Learned). A 5-frame U-Net (3.0 M parameters) sees the repaired
   frame and its aligned neighbours at -2..+2 and predicts a residual on a bicubic 2x of
   the frame, giving 1920x1440 (2560x1440 for 16:9) directly. A faint 4 px line pattern the
   network leaves in its 2x output is filtered out of the luma. (Classic: fusion, destripe
   and derainbow, then the SPAN 2x upscaler, or a Lanczos upscale with clamped sharpening
   if that cannot run.)
4. **Protect the OSD.** OSD pixels keep the current frame instead of a blend of moved
   neighbours, so readouts don't smear or ghost.
5. **Remaster.** The colour fixes and the look, then the effects you chose
   (stabilisation, sharpening, SuperView, motion blur, the OSD redraw), then x264.
   Stabilisation moves each row of the picture by itself: the camera reads a picture line
   by line, so vibration bends it, and one shift per frame cannot straighten that.

**Where the network's look comes from.** SeedVR2 7B (a diffusion video restorer,
Apache-2.0) makes analog footage look much better but runs at about 0.3 fps and redraws
texture differently in every frame. It was run once, offline, on 117 short spans of my DVR
footage. The small network was then trained to reproduce its look from the real input:
targets are the teacher's frames t-1, t, t+1 warped onto t and averaged where they agree
(which removes the teacher's frame-to-frame texture pulsing), plus a texture term against
the raw teacher so fine detail is not averaged away.

## Speed

On an RTX 4070 Ti, the Learned cleaning and the look, with every effect off (Smoothness
at 0), a 30 s 1280x720 recording (1,800 frames) is cleaned to 1440 lines in 95 s for a 4:3 picture
(1920x1440, **18.9 fps**, so about 9.5 minutes for a 3-minute flight) and in 147 s for a 16:9
picture (2560x1440, **12.3 fps**, about 15 minutes for a 3-minute flight), including
start-up, measuring and the x264 encode. Each effect adds to that; the settings panel shows
each one's cost and the estimated speed before you start. Slower cards will be slower.
Clips of 10 seconds or more also use TensorRT for the restorer (built once per picture size,
about 10 s) for about 5% more speed.

## Building from source

With [uv](https://docs.astral.sh/uv/) and FFmpeg on PATH:

```
git clone https://github.com/dominic-salas/AnaHD && cd AnaHD
uv sync --extra app          # PyTorch with CUDA (~4 GB), PySide6, dev tools
uv sync --extra app --extra ai   # the same plus TensorRT 10.15 (pip `tensorrt-cu12`)
uv run anahd-app             # the app; or: uv run anahd flight.mp4
uv run pytest                # ~10 min with a GPU; GPU tests skip without one
uv run ruff check . && uv run mypy
```

From source the model is found in this order: `--model`, the `ANAHD_MODEL` environment
variable, `%LOCALAPPDATA%\AnaHD\models`, then a download from this repository's releases,
checked against a pinned SHA-256. Building the installer and making a release:
[docs/RELEASING.md](docs/RELEASING.md). Retraining needs the `train` extra and the code in
`anahd.learn` (the app never imports it).

## Support

AnaHD is free. If it saved your footage and you'd like to say thanks, you can
[buy me a coffee on Ko-fi](https://ko-fi.com/dvsalas) or support me on
[Patreon](https://www.patreon.com/dvsalas). A star on the repository makes it easier for
other pilots to find.

## Licences and credits

AnaHD is MIT licensed, model weights included. The installer also contains FFmpeg (GPL
build), PyTorch and torchvision (BSD) with NVIDIA's CUDA libraries, Qt for Python (LGPL),
NumPy, OpenCV and their dependencies: every component and its licence is listed in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md), and the licence texts are in the
install folder under `licenses`.

- Optical flow: RAFT-small (Teed and Deng) with torchvision's weights.
- Teacher for the restorer: [SeedVR2](https://github.com/ByteDance-Seed/SeedVR) 7B sharp
  (ByteDance Seed, Apache-2.0), run through
  [ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler).
- Classic path upscaler (`--no-learned`; `--no-ai` for Lanczos): [2xNomosUni_span_multijpg_ldl](https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl)
  by Philip Hofmann (CC BY 4.0), a [SPAN](https://github.com/hongyuanyu/SPAN) model.
