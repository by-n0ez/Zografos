from pathlib import Path
import numpy as np, re


def filters():
    # 2x pixel shuffle -> 1.5x output, three phases per pair of input pixels
    i = np.arange(-4, 8)
    d = (i[None, :] + 0.5) * 0.75 - (np.arange(3)[:, None] + 0.5)
    a = np.sinc(d) * np.sinc(d / 3) * (abs(d) < 3)
    a /= a.sum(1, keepdims=True)
    b = np.maximum(0, 1 - abs((i[:, None] + 0.5) * 0.5 - 0.5 - np.arange(-2, 4)))
    return a, a @ b


def shader(axis, gain):
    a, b = filters()
    ax = "xy"[axis]
    code = "void main(){ivec2 q=P; q." + ax + "*=2;"
    for k in range(6):
        off = k - 2
        code += f"ivec2 p{k}=clamp(q+ivec2({0 if axis else off},{off if axis else 0}),ivec2(0),textureSize(R_raw,0)-1);"
        code += f"vec4 r{k}=texelFetch(R_raw,p{k},0);"
        if not axis:
            code += (
                f"float y{k}=dot(texelFetch(C_raw,p{k},0).rgb,vec3(.299,.587,.114));"
            )
    for j in range(3):
        code += "{ivec2 o=P;o." + ax + f"=3*o.{ax}+{j};"
        code += (
            "float y="
            + "+".join(
                f"{w:.9f}*" + (f"r{k}.z" if axis else f"y{k}")
                for k, w in enumerate(b[j])
                if w
            )
            + ";"
        )
        code += (
            ("float" if axis else "vec2")
            + " r="
            + "+".join(
                f"{w:.9f}*r{k // 2}." + (("x", "y") if axis else ("xz", "yw"))[k % 2]
                for k, w in enumerate(a[j])
                if w
            )
            + ";"
        )
        if axis:
            code += f"vec3 c=C_tex((vec2(o)+.5)/vec2(imageSize(out_image))).rgb; imageStore(out_image,o,vec4(c+(y-dot(c,vec3(.299,.587,.114))+r*{gain:.6f}),1));"
        else:
            code += "imageStore(out_image,o,vec4(r,y,1));"
        code += "}"
    return code + "}"


def hybrid(add, src, gain=0.75):
    w, h = src.size
    assert w % 2 == h % 2 == 0
    seq = []
    table = {"MAIN": src}
    blocks = Path(__file__).with_name("anime.glsl").read_text().split("//!DESC")[1:-1]
    for block in blocks:
        if "//!SAVE conv2d_6_tf" in block:
            continue
        ins = {k: table.get(k) for k in re.findall(r"//!BIND (\w+)", block)}
        key = re.search(r"//!SAVE (\w+)", block)[1]
        body = block[block.index("\n") + 1 :]
        if key == "conv2d_last_tf":
            # Inline the seventh convolution into the projection.
            ins.pop("conv2d_6_tf")
            prev = blocks[-2].split("\n", 1)[1].replace("vec4 hook()", "vec4 last()")
            body = (
                prev + "\n" + body.replace("conv2d_6_tf_tex(conv2d_6_tf_pos)", "last()")
            )
        for k in ins:
            body = (
                f"#undef {k}_tex\n#define {k}_tex(p) texelFetch({k}_raw,P,0)\n#undef {k}_texOff\n#define {k}_texOff(p) textureLodOffset({k}_raw,UV,0.,ivec2(p))\n"
                + body
            )
        t = table[key] = add(seq, ins, src.size, body)
    t = add(seq, {"R": t, "C": src}, (3 * w // 2, h), shader(0, gain), step=(48, 8))
    out = add(
        seq,
        {"R": t, "C": src},
        (3 * w // 2, 3 * h // 2),
        shader(1, gain),
        step=(16, 24),
        dtype="f1",
    )

    def run():
        for f in seq:
            f()

    return run, out
