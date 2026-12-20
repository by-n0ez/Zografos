# Zografos demo

Animated and still comparisons of the 480p input and the Zografos v6 1080p result.

![Motion demo: 480p input on the left and Zografos v6 1080p output on the right](demo.gif)

The GIF loops over 2.0 seconds at 25 fps (960 × 402, 50 frames). It was rendered from 120 consecutive source frames (frames 160–279, 2.0 s) of `agent-2/clip_011.mp4`, then sampled to 25 fps. **Left:** 480p input, shown with bilinear filtering. **Right:** Zografos v6 rendered at 1920 × 804 from the same frames, with temporal history carried across the sequence. The divider splits each frame at the center.

The stills below show the 480p input and the Zografos v6 1080p result from the same frame.

![480p input on the left and Zografos v6 1080p output on the right](split-input-output.png)

**Left:** 480p input (854 × 358), shown at 1920 × 804 with bilinear filtering. **Right:** Zografos v6 rendered at 1926 × 810 and center-cropped to 1920 × 804. The frame is split 50/50 at the center.

![Face detail: 480p input on the left and Zografos v6 1080p output on the right](detail-input-output.png)

The detail above is a 1:1 crop (640 × 420) around the face: 480p input on the left, Zografos v6 1080p result on the right.

[Full Zografos v6 output (1920 × 804)](zografos-v6-1080p.png)

## Render details

- Model: Zografos v6, 2 passes (2.25×)
- Input: 854 × 358 area-downsampled from the 1920 × 804 source frame, padded with a 1 px replicate border to 856 × 360
- Raw render: 1926 × 810; center-cropped to 1920 × 804
- GIF: 960 × 402, 25 fps, 50 frames, 2.0 s loop; left 480p input, right Zografos v6 output, split at the center
- Timing: about 25 ms on a GeForce GTX 1650 for pipeline build, upload, and the first frame (decode and readback excluded)
- Source: `agent-2/clip_011.mp4` from the local evaluation set — GIF from frames 160–279; stills from frame 480 (8.008 s)

The source stills and GIF are third-party animation material included only to illustrate the output. The MIT license applies to Zografos, not to them.
