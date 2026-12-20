"""Run with python -m demo from a source checkout."""

import cv2
import moderngl
import numpy as np
import zografos

ctx = moderngl.create_standalone_context(require=450)
src = ctx.texture((224, 128), 4, dtype="f1")
src.repeat_x = src.repeat_y = False
runs = [zografos.build(ctx, src, v) for v in ("v4", "v6")]
panels = []
for shift in (0, 1, 2):
    frame = np.full((576, 1008, 3), (37, 23, 15), np.uint8)
    for i in range(8):
        cv2.line(
            frame, (0, 160 + i * 40), (1008, 80 + i * 40), (78, 54, 37), 3, cv2.LINE_AA
        )
    cv2.circle(frame, (682 + shift, 277), 210, (113, 210, 247), -1, cv2.LINE_AA)
    for i, color in enumerate([(161, 99, 80), (141, 74, 49), (44, 27, 19)]):
        x = np.arange(1008)
        y = (
            305
            + 90 * i
            + 68 * np.sin(x * 0.007 + i + shift * 0.01)
            + 32 * np.cos(x * 0.013)
        ).astype(int)
        points = np.vstack((np.c_[x, y], [1007, 575], [0, 575])).astype(np.int32)
        cv2.fillPoly(frame, [points], color, cv2.LINE_AA)
        cv2.polylines(frame, [points], False, (26, 20, 12), 5, cv2.LINE_AA)
    cv2.putText(
        frame,
        "Z / 06",
        (45, 132),
        cv2.FONT_HERSHEY_DUPLEX,
        2.5,
        (235, 250, 251),
        4,
        cv2.LINE_AA,
    )
    for i in range(5):
        cv2.line(
            frame,
            (70 + 29 * i, 575),
            (239 + 12 * i, 182),
            (202, 255, 170),
            4,
            cv2.LINE_AA,
        )
    low = cv2.resize(frame, src.size, interpolation=cv2.INTER_AREA)
    src.write(cv2.cvtColor(low, cv2.COLOR_BGR2RGBA))
    panels = [cv2.resize(low, (504, 288), interpolation=cv2.INTER_LINEAR)]
    for run, out in runs:
        run()
        panels.append(
            np.frombuffer(out.read(), np.uint8).reshape(288, 504, 4)[:, :, 2::-1].copy()
        )
    if shift == 0:
        first = panels[-1].copy()
for run, out in runs:
    run(reset=True)
    assert out.size == (504, 288)
assert not np.array_equal(first, panels[-1])
for panel, label in zip(panels, ["INPUT / BILINEAR", "V4 / CLASSIC", "V6 / TEMPORAL"]):
    cv2.rectangle(panel, (0, 287), (503, 243), (31, 22, 16), -1)
    cv2.putText(panel, label, (18, 273), 0, 0.6, (206, 255, 179), 1, cv2.LINE_AA)
cv2.imwrite("docs/comparison.png", np.hstack(panels))
