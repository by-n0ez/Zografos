import moderngl as gl
from .hybrid import hybrid


def build(ctx, src):
    """Build once with an RGBA8 input texture. Returns (render, RGBA8 output)."""
    if src.width % 2 or src.height % 2 or src.components != 4 or src.dtype != "f1":
        raise ValueError("Expected even width and height and RGBA8 input")
    src.repeat_x = src.repeat_y = False
    src.filter = (gl.LINEAR, gl.LINEAR)

    def tex(size, dtype="f2"):
        t = ctx.texture(size, 4, dtype=dtype)
        t.repeat_x = t.repeat_y = False
        return t

    def add(seq, ins, size, body, local=(16, 8), step=None, dtype="f2"):
        out = tex(size, dtype)
        head = f"""#version 450
     layout(local_size_x={local[0]},local_size_y={local[1]}) in;
     layout({"rgba16f" if dtype == "f2" else "rgba8"},binding=0) writeonly uniform image2D out_image;
     #define P ivec2(gl_GlobalInvocationID.xy)
     #define UV ((vec2(P)+0.5)/vec2(imageSize(out_image)))
     """
        for i, key in enumerate(ins):
            head += f"""
     layout(binding={i}) uniform sampler2D {key}_raw;
     #define {key}_size vec2(textureSize({key}_raw,0))
     #define {key}_pt (1./{key}_size)
     #define {key}_mul 1.0
     #define {key}_pos UV
     #define {key}_tex(p) textureLod({key}_raw,p,0.)
     #define {key}_texOff(p) {key}_tex(UV+(p)*{key}_pt)
     """
        if "vec4 hook()" in body:
            body += "\nvoid main(){imageStore(out_image,P,hook());}"
        elif "void hook()" in body:
            body += "\nvoid main(){hook();}"
        prog = ctx.compute_shader(head + body)
        sx, sy = step or local

        def run():
            for i, t in enumerate(ins.values()):
                t.use(i)
            out.bind_to_image(0, read=False, write=True)
            prog.run((size[0] + sx - 1) // sx, (size[1] + sy - 1) // sy)
            ctx.memory_barrier(gl.TEXTURE_FETCH_BARRIER_BIT)

        seq.append(run)
        return out

    return hybrid(add, src)
