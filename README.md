<table border="0" cellspacing="0" cellpadding="0">
<tr>
<td align="left" valign="middle" width="172">
  <img src="docs/assets/logo.png" width="144" alt="Zografos logo">
</td>
<td align="left" valign="middle">
  <h1>Zografos</h1>
  <p><strong>Real-time anime upscaling with OpenGL compute shaders</strong></p>
  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-b3ffce?style=flat-square" alt="MIT license"></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-778ce4?style=flat-square" alt="Python 3.10+">
    <img src="https://img.shields.io/badge/OpenGL-4.5-f7d271?style=flat-square" alt="OpenGL 4.5">
    <a href="https://github.com/by-n0ez/Zografos/releases"><img src="https://img.shields.io/github/v/release/by-n0ez/Zografos?style=flat-square" alt="Latest release"></a>
  </p>
  <p><a href="#demo">Demo</a> · <a href="#quick-start">Get started</a> · <a href="#models">Choose a model</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#python-api">Python API</a></p>
</td>
</tr>
</table>

Zografos runs locally. Open a video, drag the dividers over a face or subtitle, then step through the motion frame by frame. The preview uses the same decoded frame for every pane. All model parameters ship with the package. No PyTorch, CUDA toolkit or API key is required.

## Demo

**480p input → Zografos v6 1080p output**

![Motion demo: 480p input on the left and Zografos v6 1080p output on the right](docs/demo/demo.gif)

<sub>2-second motion loop: 480p input on the left, Zografos v6 1080p output on the right. The divider splits the frame at the center.</sub>

![480p input on the left and Zografos v6 1080p output on the right](docs/demo/split-input-output.png)

<sub>Still frame — left: 480p input (854 × 358, shown enlarged with bilinear filtering). Right: Zografos v6 rendered at 1920 × 804 from the same frame. The divider splits the frame at the center.</sub>

![Face detail: 480p input on the left and Zografos v6 1080p output on the right](docs/demo/detail-input-output.png)

<sub>1:1 face crop: 480p input on the left, Zografos v6 1080p result on the right.</sub>

[Full output](docs/demo/zografos-v6-1080p.png) · [Demo notes and render details](docs/demo/README.md)

## Quick start

Use Python 3.10+ and a desktop GPU driver with **OpenGL 4.5**. Tested on Windows with a GeForce GTX 1650. Other systems are unverified. macOS does not provide the required OpenGL version natively.

~~~sh
git clone https://github.com/by-n0ez/Zografos.git
cd Zografos
python -m pip install .
python -m zografos "episode.mp4" --triple
~~~

The three panes show **original · v4 · v6**. Omit `--triple` for a single divider. The preview is silent and uses the file’s nominal frame rate. It exits at the end of the video.

| Control | Action |
|:--|:--|
| Drag | Move the nearest divider |
| Space | Pause or resume |
| Period | Advance one frame |
| R | Reset dividers |
| Esc | Close |

## Models

| Mode | What runs | Good first test |
|:--|:--|:--|
| **v4 Classic** | Original 7,965-parameter luminance network with phase-aware chroma reconstruction | Thin ink outlines and color boundaries |
| **v5 Hybrid** | Anime4K M features, fused projection and direct three-phase 1.5× reconstruction | Spatial detail without frame history |
| **v6 Temporal** | v5 with one frame of history, motion rejection and an input-guided stroke mask | Static lettering against a moving background |

One pass scales each axis by 1.5×. Two passes give 2.25×. The preview pads input dimensions as needed, crops the padding in the display shader and fits the image to the window.

~~~sh
# 1280 × 720 → 1920 × 1080
python -m zografos "720p.mp4" --model v5 --passes 1

# 640 × 480 → 1440 × 1080
python -m zografos "480p.mp4" --model v6 --passes 2
~~~

The stroke mask detects local contrast. It can affect line art as well as text. Temporal filtering can leave faint traces on cuts or fine motion. For a history-free comparison, use v5.

## Benchmarks

**GTX 1650 · 480p → 1080p · 300 frames · 270 consecutive pairs**

| Method | PSNR ↑ | SSIM ↑ | Gradient error ↓ | Temporal error ↓ | Median ms ↓ | P95 ms ↓ |
|:--|--:|--:|--:|--:|--:|--:|
| ArtCNN C4F16 | **34.587** | **0.96763** | **3.289** | **0.4423** | 4.99 | 5.59 |
| Anime4K M | 34.275 | 0.96267 | 3.531 | 0.4701 | 1.40 | 1.67 |
| **Zografos v6** | 34.116 | 0.96028 | 3.460 | 0.4723 | 2.88 | 3.30 |
| **Zografos v5** | 34.071 | 0.96014 | 3.465 | 0.4746 | 2.49 | 2.89 |
| Lanczos3 | 33.470 | 0.95756 | 3.757 | 0.5118 | 0.35 | 0.49 |
| Bicubic | 33.323 | 0.95643 | 3.792 | 0.5125 | **0.29** | **0.41** |

ArtCNN led on all four quality metrics. V6 improved average temporal error slightly over v5, with gains in three of ten scenes. V4 is available in the player and was outside this benchmark.

<details>
<summary>How to interpret these results</summary>

These are development measurements on ten familiar scenes from one film. Each scene contributed three bursts of ten frames. We downsampled 1920 × 804 frames to 854 × 358 with area interpolation, padded to 856 × 400 and cropped the scaled output to 1920 × 804. The player processes the supplied frame size, so its timing may differ.

Zografos used two 1.5× passes. Anime4K M and ArtCNN used 2× followed by Lanczos3 to reach 2.25×. Timings cover one method at a time in randomized order after warm-up, with GPU synchronization. Decode, input upload and presentation are excluded.

PSNR uses RGB. SSIM uses luma and an 11 × 11 Gaussian window. Gradient error sums mean absolute horizontal and vertical luma gradient errors. Temporal error measures how much frame-to-frame luma changes differ from the reference. We excluded eight border pixels and reset history between bursts. This test does not measure OCR accuracy or guarantee playback speed.

</details>

[Download per-scene results](docs/benchmark.csv)

## Python API

~~~python
import moderngl
import zografos

ctx = moderngl.create_standalone_context(require=450)
src = ctx.texture((640, 480), 4, dtype="f1")
render, output = zografos.build(ctx, src, version="v6", passes=2)

# Replace the zero buffer with a decoded RGBA8 frame.
src.write(bytes(640 * 480 * 4))
render(reset=True)
print(output.size)  # (1440, 1080)
~~~

Build once per resolution. Upload each new frame to the same texture and call `render()`. Pass `reset=True` on seeks and cuts. Input dimensions must be multiples of two for one pass or four for two. Keep the output on the GPU for playback.

## Credits and license

[MIT](LICENSE) © 2026 by-n0ez. The v4 weights and chroma tables are included as NumPy arrays. V5 and v6 incorporate [Anime4K CNN x2 M by bloc97](https://github.com/bloc97/Anime4K/blob/7684e9586f8dcc738af08a1cdceb024cc184f426/glsl/Upscale/Anime4K_Upscale_CNN_x2_M.glsl). The [vendored shader](zografos/anime.glsl) retains its original MIT notice and copyright. ArtCNN appears only as a benchmark reference. No training data or video clips are distributed. The demo stills and GIF in [docs/demo](docs/demo/) are third-party animation material included for illustration only and are not covered by the MIT license.
