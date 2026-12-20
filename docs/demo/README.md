# Zografos demo

A real 1920 × 804 anime frame rendered at 1080p from a 480p input with **Zografos v6** (two 1.5× passes).

![Before and after: full-frame split comparison](before-after-split.png)

**Before:** 854 × 358 input upscaled with Lanczos3 to 1920 × 804. **After:** Zografos v6 rendered at 1926 × 810 and center-cropped to 1920 × 804. The frame is split 50/50 at the center; both halves come from the same input frame and line up at the divider.

![Before and after: 1:1 face detail](before-after-detail.png)

The detail above is a 1:1 crop (640 × 420) around the face. Sharpness measured as Laplacian variance in that crop rises from **1536.5** (Lanczos3) to **3718.3** (Zografos v6), about **2.4×**. Full-frame Laplacian variance rises from **435.1** to **1042.0**.

[Full Zografos v6 output (1920 × 804)](zografos-v6-1080p.png)

## Render details

- Model: Zografos v6, 2 passes (2.25×)
- Input: 854 × 358 area-downsampled from the 1920 × 804 source frame, padded with a 1 px replicate border to 856 × 360
- Raw render: 1926 × 810; center-cropped to 1920 × 804
- Timing: about 25 ms on a GeForce GTX 1650 for pipeline build, upload, and the first frame (decode and readback excluded)
- Source: frame 480 (8.008 s) of `agent-2/clip_011.mp4` from the local evaluation set
- Baseline: Lanczos3 upscale from 854 × 358 to 1920 × 804

The source still is third-party animation material included only to illustrate the output. The MIT license applies to Zografos, not to this still.
