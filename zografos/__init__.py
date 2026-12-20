from . import compute, classic, temporal


def build(ctx, source, version="v6", passes=2):
    """Return a render(reset=False) function and its persistent output texture."""
    if version not in ("v4", "v5", "v6") or passes not in (1, 2):
        raise ValueError("Select v4/v5/v6 and one or two passes")
    if (
        source.components != 4
        or source.dtype != "f1"
        or any(n % (2**passes) for n in source.size)
    ):
        raise ValueError("Use RGBA8 with dimensions divisible by 2**passes")
    scale = classic.build if version == "v4" else compute.build
    steps = []
    out = source
    for _ in range(passes):
        step, out = scale(ctx, out)
        steps.append(step)
    if version == "v6":
        enhance, out = temporal.build(ctx, source, out)
    out.repeat_x = out.repeat_y = False

    def render(reset=False):
        for fn in steps:
            fn()
        if version == "v6":
            enhance(reset)

    return render, out
