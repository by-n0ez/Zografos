"""Interactive local preview. All three panes share a decoded frame."""

import argparse
import time
import cv2
import glfw as g
import moderngl as gl
from . import build

VERT = """#version 450
out vec2 uv;
void main(){
 vec2 q=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
 uv=vec2(q.x,1.-q.y);
 gl_Position=vec4(q*2.-1.,0.,1.);
}"""
FRAG = """#version 450
in vec2 uv;
out vec4 color;
layout(binding=0) uniform sampler2D original;
layout(binding=1) uniform sampler2D classic;
layout(binding=2) uniform sampler2D result;
uniform vec2 split;
uniform vec2 crop;
uniform bool triple;
void main(){
 vec2 p=uv*crop;
 vec3 c=texture(original,p).rgb;
 if(triple && uv.x>=split.x)c=texture(classic,p).rgb;
 if(uv.x>=split.y)c=texture(result,p).rgb;
 float d=abs(uv.x-split.y);
 if(triple)d=min(d,abs(uv.x-split.x));
 color=vec4(d<fwidth(uv.x)?vec3(1.):c,1.);
}"""


def play(cap, args):
    ok, img = cap.read()
    if not ok:
        raise SystemExit("Cannot decode the first video frame")
    h, w = img.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < fps < 1000:
        fps = 24
    unit = 2**args.passes
    pw, ph = w + (-w) % unit, h + (-h) % unit
    g.window_hint(g.CONTEXT_VERSION_MAJOR, 4)
    g.window_hint(g.CONTEXT_VERSION_MINOR, 5)
    g.window_hint(g.OPENGL_PROFILE, g.OPENGL_CORE_PROFILE)
    if args.smoke:
        g.window_hint(g.VISIBLE, False)
    title = (
        "Original  |  "
        + ("v4  |  " if args.triple else "")
        + args.model
        + "    •    Zografos"
    )
    win = g.create_window(
        960, min(720, max(320, round(960 * h / w))), title, None, None
    )
    if not win:
        raise SystemExit("OpenGL 4.5 desktop context required")
    g.make_context_current(win)
    g.swap_interval(1)
    ctx = gl.create_context(require=450)
    src = ctx.texture((pw, ph), 4, dtype="f1")
    src.repeat_x = src.repeat_y = False
    run, out = build(ctx, src, args.model, args.passes)
    if args.triple:
        classic, old = build(ctx, src, "v4", args.passes)
    program = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
    program["crop"] = (w / pw, h / ph)
    program["triple"] = args.triple
    vao = ctx.vertex_array(program, [])
    initial = [1 / 3, 2 / 3] if args.triple else [0.0, 0.5]
    split = initial.copy()
    paused = False
    advance = False
    drag = None

    def key(window, k, scan, action, mods):
        nonlocal paused, advance
        if action != g.PRESS:
            return
        if k == g.KEY_ESCAPE:
            g.set_window_should_close(win, True)
        if k == g.KEY_SPACE:
            paused = not paused
        if k == g.KEY_PERIOD:
            paused = advance = True
        if k == g.KEY_R:
            split[:] = initial

    g.set_key_callback(win, key)
    start = time.perf_counter()
    count = 0
    while not g.window_should_close(win):
        g.poll_events()
        W, H = g.get_framebuffer_size(win)
        if not W or not H or g.get_window_attrib(win, g.ICONIFIED):
            g.wait_events_timeout(0.1)
            start = time.perf_counter()
            continue
        now = time.perf_counter()
        if not paused and now < start and count:
            g.wait_events_timeout(start - now)
            continue
        if not count or not paused or advance:
            if count:
                ok, img = cap.read()
                if not ok:
                    break
            if img.shape[:2] != (h, w):
                raise SystemExit("Video resolution changed")
            buf = cv2.copyMakeBorder(img, 0, ph - h, 0, pw - w, cv2.BORDER_REPLICATE)
            src.write(cv2.cvtColor(buf, cv2.COLOR_BGR2RGBA))
            run(reset=count == 0)
            if args.triple:
                classic()
            count += 1
            advance = False
            start = max(start + 1 / fps, now)
        else:
            start = now
        width = max(1, min(W, round(H * w / h)))
        height = max(1, round(width * h / w))
        x = (W - width) // 2
        if g.get_mouse_button(win, 0):
            p = (
                g.get_cursor_pos(win)[0] * W / max(1, g.get_window_size(win)[0]) - x
            ) / width
            if drag is None:
                drag = 0 if args.triple and abs(p - split[0]) < abs(p - split[1]) else 1
            split[drag] = (
                max(0, min(split[1], p)) if drag == 0 else min(1, max(split[0], p))
            )
        else:
            drag = None
        ctx.screen.use()
        ctx.clear(0, 0, 0)
        ctx.viewport = (x, (H - height) // 2, width, height)
        src.use(0)
        (old if args.triple else src).use(1)
        out.use(2)
        program["split"] = tuple(split)
        vao.render(vertices=3)
        g.swap_buffers(win)
        if paused:
            g.wait_events_timeout(0.02)
        if args.smoke and count >= 5:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--model", choices=["v4", "v5", "v6"], default="v6")
    parser.add_argument("--passes", type=int, choices=[1, 2], default=2)
    parser.add_argument(
        "--triple", action="store_true", help="Add a v4 pane in the middle"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Render five frames in a hidden window"
    )
    args = parser.parse_args()
    if not g.init():
        raise SystemExit("GLFW needs a desktop display")
    cap = cv2.VideoCapture(args.video)
    try:
        play(cap, args)
    finally:
        cap.release()
        g.terminate()


if __name__ == "__main__":
    main()
