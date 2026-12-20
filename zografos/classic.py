import numpy as np

from pathlib import Path


def vector(a):
    return ",".join(f"{x:.9f}" for x in a.flatten())


def build(ctx, source, *, color=True):
    w, h = source.size
    if w % 2 or h % 2:
        raise ValueError("Even input dimensions required")
    small = (w // 2, h // 2)
    size = (3 * w // 2, 3 * h // 2)
    with np.load(Path(__file__).with_name("fastv4.npz"), allow_pickle=False) as archive:
        params = dict(archive)
    passes = []

    def stage(inputs, outputs, body, extent=small, fmt="rgba16f"):
        code = "#version 450\nlayout(local_size_x=16,local_size_y=8) in;\n"
        for i in range(len(inputs)):
            code += f"layout(binding={i}) uniform sampler2D s{i};\n"
        for i in range(len(outputs)):
            code += f"layout({fmt},binding={i}) writeonly uniform image2D o{i};\n"
        code += "void main(){ivec2 p=ivec2(gl_GlobalInvocationID.xy);"
        code += f"if(any(greaterThanEqual(p,ivec2({extent[0]},{extent[1]}))))return;"
        prog = ctx.compute_shader(code + body + "}")

        def run():
            for i, tex in enumerate(inputs):
                tex.use(i)
            for i, tex in enumerate(outputs):
                tex.bind_to_image(i, read=False, write=True)
            prog.run((extent[0] + 15) // 16, (extent[1] + 7) // 8)
            ctx.memory_barrier()

        passes.append(run)

    packed = ctx.texture(small, 4, dtype="f2")
    samples = [
        f"dot(texelFetch(s0,p*2+ivec2({i % 2},{i // 2}),0).rgb,vec3(.2126,.7152,.0722))"
        for i in range(4)
    ]
    stage([source], [packed], "imageStore(o0,p,vec4(" + ",".join(samples) + ")-.5);")
    current = [packed]
    first, mid_features = [], []
    depth = len(params) // 2
    planes = params["layers.0.bias"].size // 4
    if (depth, planes) not in ((6, 2), (7, 3)):
        raise ValueError("Unexpected weight shapes")
    for layer in range(depth):
        head = layer == depth - 1
        kernel = params[f"layers.{layer}.weight"]
        bias = params[f"layers.{layer}.bias"]
        groups = 3 if head else planes
        pad = groups * 4 - len(bias)
        kernel = np.pad(kernel, ((0, pad), (0, 0), (0, 0), (0, 0)))
        bias = np.pad(bias, (0, pad))
        body = "".join(
            f"vec4 r{g}=vec4({vector(bias[4 * g : 4 * g + 4])});" for g in range(groups)
        )
        for i in range(len(current)):
            for y in range(3):
                for x in range(3):
                    body += f"{{ivec2 q=p+ivec2({x - 1},{y - 1});vec4 a=texelFetch(s{i},q,0);"
                    if head:
                        body += f"a+=texelFetch(s{i + planes},q,0);"
                        if depth == 7:
                            body += f"a+=texelFetch(s{i + 2 * planes},q,0);"
                    elif layer:
                        body += "a=max(a,.1*a);"
                    if x != 1 or y != 1:
                        body += "if(any(lessThan(q,ivec2(0)))||any(greaterThanEqual(q,textureSize(s0,0))))a=vec4(0);"
                    for g in range(groups):
                        mat = kernel[4 * g : 4 * g + 4, 4 * i : 4 * i + 4, y, x].T
                        body += f"r{g}+=mat4({vector(mat)})*a;"
                    body += "}"
        if head:
            delta = ctx.texture(size, 1, dtype="f2")
            for j in range(9):
                body += f"imageStore(o0,3*p+ivec2({j % 3},{j // 3}),vec4(.1*r{j // 4}[{j % 4}]));"
            stage(
                current + first + (mid_features if depth == 7 else []),
                [delta],
                body,
                fmt="r16f",
            )
        else:
            target = [ctx.texture(small, 4, dtype="f2") for _ in range(planes)]
            stage(
                current,
                target,
                body + "".join(f"imageStore(o{i},p,r{i});" for i in range(planes)),
            )
            current = target
            if layer == 0:
                first = target
            if layer == 2:
                mid_features = target
    # Separable bicubic interpolation with three phases, matching PyTorch a=-0.75.
    d = np.abs(np.array([5 / 6, 0.5, 1 / 6])[:, None] - np.arange(-1, 3))
    coeff = np.where(
        d < 1, 1 - 2.25 * d * d + 1.25 * d**3, -0.75 * (d - 1) * (d - 2) ** 2
    )
    mid = ctx.texture((size[0], h), 4, dtype="f2")
    target = ctx.texture(size, 4, dtype="f1")
    if color:
        chroma = np.load(Path(__file__).parent / "chroma.npz")
    for axis in ("x", "y"):
        if color:
            table = chroma["w" if axis == "x" else "v"]
            taps = np.stack(
                [
                    row[i * 2 // 3 + 1 : i * 2 // 3 + 5]
                    if i % 3 != 0
                    else row[i * 2 // 3 : i * 2 // 3 + 4]
                    for i, row in enumerate(table)
                ]
            )
            taps /= taps.sum(1, keepdims=True)

        body = f"ivec2 q=p;int k=p.{axis}%3;q.{axis}=2*(p.{axis}/3)+k-1;vec4 c=vec4(0);"
        for j in range(4):
            body += f"{{vec4 z=texelFetch(s0,clamp(q+ivec2({j - 1 if axis == 'x' else 0},{j - 1 if axis == 'y' else 0}),ivec2(0),textureSize(s0,0)-1),0); float l=vec3({vector(coeff[:, j])})[k]; c+=z*l;"
            if color:
                body += f"float w=(p.{axis}%6<3?vec3({vector(taps[:3, j])}):vec3({vector(taps[3:, j])}))[k]; c.rgb+=(z.rgb-vec3(dot(z.rgb,vec3(.299,.587,.114))))*(w-l);"
            body += "}"
        if axis == "x":
            stage([source], [mid], body + "imageStore(o0,p,c);", mid.size)
        else:
            stage(
                [mid, delta],
                [target],
                body + "imageStore(o0,p,vec4(c.rgb+texelFetch(s1,p,0).r,1));",
                size,
                "rgba8",
            )

    def run():
        for fn in passes:
            fn()

    return run, target
