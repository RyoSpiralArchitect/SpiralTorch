"""Migration: fit one closed wire with fish and swallow shadows.

Run: python autograd_two_shadows.py [--angle 45] [--ascii]
Two fixed outlines, a discrete alignment, and a differentiable fit. Only the
3-D vertices are learned. No image library, asset files or trained weights.
"""

import argparse
import math
import sys

import spiraltorch as st

# Two independent outlines, nose first, positive y up. No 3-D control points.
# fmt: off
FISH = [
    (31, 0), (29, 2), (25, 5), (19, 7), (12, 8), (6, 8),
    (1, 13), (-6, 16), (-5, 12), (-7, 9), (-11, 6), (-16, 4),
    (-21, 2), (-24, 5), (-28, 9), (-33, 11), (-30, 5), (-29, 0),
    (-30, -5), (-33, -11), (-28, -9), (-24, -5), (-21, -2),
    (-15, -4), (-11, -6), (-6, -8), (-7, -13), (0, -11), (4, -9),
    (11, -9), (18, -7.5), (24, -5), (29, -2), (28, -1),
]
SWALLOW = [
    (32, 0), (26, 1.4), (24, 3.5), (21, 4.5), (17, 4.5), (14, 4),
    (8, 10), (1, 14), (-7, 17), (-14, 18), (-21, 18),
    (-12, 14), (-6, 9), (-3, 4), (-10, 2.5), (-17, 2),
    (-33, 10), (-22, 0), (-33, -10),
    (-17, -2), (-10, -2.5), (-3, -4), (-6, -9), (-12, -14),
    (-21, -18), (-14, -18), (-7, -17), (1, -14), (8, -10),
    (14, -4), (17, -4.5), (21, -4.5), (24, -3.5), (26, -1.4),
]
# fmt: on


def loop(points):
    return zip(points, points[1:] + points[:1])


def sample(points, n):
    edges = [(a, b, math.dist(a, b)) for a, b in loop(points)]
    step = sum(length for _, _, length in edges) / n
    result = []
    i = 0
    s = 0
    for k in range(n):
        while s + edges[i][2] < k * step:
            s += edges[i][2]
            i += 1
        a, b, length = edges[i]
        t = (k * step - s) / length
        result.append(tuple(x + (y - x) * t for x, y in zip(a, b)))
    return result


def align(a, b):
    """Both pencils go forward around their outlines; either may wait."""
    cost = {(-1, -1): 0.0}
    prev = {}
    for i, (_, y) in enumerate(a):
        for j, (_, h) in enumerate(b):
            moves = [((i - 1, j - 1), 0), ((i - 1, j), 0.8), ((i, j - 1), 0.8)]
            price, p = min((cost[q] + wait, q) for q, wait in moves if q in cost)
            cost[i, j] = price + (y - h) ** 2
            prev[i, j] = p
    path = []
    i, j = len(a) - 1, len(b) - 1
    while (i, j) in prev:
        path.append((a[i], b[j]))
        i, j = prev[i, j]
    return path[::-1]


def join(pairs):
    """Use the height midpoint as a baseline without gradient descent."""
    return [[x, (y + h) / 2, z] for (x, y), (z, h) in pairs]


def norm2(x):
    return x.hadamard(x).sum()


def const(x):
    return st.AutogradTensor.constant(st.Tensor(x))


def slide(outline, points):
    """Vote both ways. A foreshortened edge gets less say in this view."""
    drawing = sample(outline, 256)
    span = [math.dist(*edge) for edge in loop(points)]
    unit = sum(span) / len(points)
    pins = []
    for i, p in enumerate(points):
        x, y = min(drawing, key=lambda q: math.dist(p, q))
        w = (span[i - 1] + span[i]) / (2 * unit)
        pins.append([x * w, y * w, w])
    for q in drawing:
        i = min(range(len(points)), key=lambda j: math.dist(q, points[j]))
        pins[i][0] += q[0]
        pins[i][1] += q[1]
        pins[i][2] += 1
    # Collapse squared distances to each vertex's weighted centroid.
    target = const([(x / w, y / w) for x, y, w in pins])
    weight = const([[math.sqrt(w / 3)] * 2 for x, y, w in pins])
    return lambda v: norm2(v.sub(target).hadamard(weight))


def bend(pairs):
    """Fit the two projections of a closed ring, resisting sharp bends."""
    front = const([[1, 0], [0, 1], [0, 0]])
    side = const([[0, 0], [0, 1], [1, 0]])
    fish, bird = (const(list(outline)) for outline in zip(*pairs))
    n = len(pairs)
    shift = [*range(1, n), 0]
    seed = [[9 * math.cos(i * math.tau / n), 9 * math.sin(i * math.tau / n), 0] for i in range(n)]
    opt = st.AutogradSgd([st.AutogradTensor.variable(st.Tensor(seed))], 0.075)
    for step in range(180):
        # After step() the optimizer owns a new leaf. Re-fetch it each time.
        p = opt.parameter(0)
        edge = p.gather_rows(shift).sub(p)
        turn = edge.gather_rows(shift).sub(edge)
        f, b = p.matmul(front), p.matmul(side)
        fit = norm2(f.sub(fish)).add(norm2(b.sub(bird)))
        # First establish the ordering, then let pins slide every ten steps.
        if step >= 60:
            if step % 10 == 0:
                opt.set_learning_rate(0.035)
                fp = slide(FISH, f.value().tolist())
                bp = slide(SWALLOW, b.value().tolist())
            # Pins stay constant during backprop; matching is not differentiated.
            trace = fp(f).add(bp(b))
            fit = fit.scale(0.06).add(trace.scale(0.94))
        loss = fit.add(norm2(turn).scale(0.28))
        loss.backward()
        opt.step()
        opt.zero_grad()
    return opt.parameter(0).value().tolist()


def view(wire, deg):
    a = math.radians(deg)
    return [(x * math.cos(a) + z * math.sin(a), y) for x, y, z in wire]


def picture(points, ascii_only=False):
    """Render a silhouette into 38 x 11 terminal cells, four by two dots each."""
    cells = [[0] * 38 for _ in range(11)]
    bits = ((1, 2, 4, 64), (8, 16, 32, 128))
    xs, ys = zip(*points)
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    scale = min(1.0, 74 / max(1.0, max(xs) - min(xs)), 42 / max(1.0, max(ys) - min(ys)))
    for a, b in loop(points):
        count = max(1, math.ceil(4 * math.dist(a, b)))
        for k in range(count):
            x = round(37.5 + scale * (a[0] - cx + (b[0] - a[0]) * k / count))
            y = round(21.5 - scale * (a[1] - cy + (b[1] - a[1]) * k / count))
            cells[y // 4][x // 2] |= bits[x % 2][y % 4]
    if ascii_only:
        return ["".join("#" if b else " " for b in row) for row in cells]
    return ["".join(chr(0x2800 + b) if b else " " for b in row) for row in cells]


def rms(points, outline):
    """Symmetric distance between curves, sampled at uniform arc length."""
    a, b = sample(points, 512), sample(outline, 512)

    def miss(p, q):
        return sum(min(math.dist(x, y) for y in q) ** 2 for x in p)

    return math.sqrt((miss(a, b) + miss(b, a)) / 1024)


def errors(wire):
    fish = rms(view(wire, 0), FISH)
    bird = rms(view(wire, 90), SWALLOW)
    return fish, bird, math.hypot(fish, bird) / math.sqrt(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angle", type=int, help="third view in degrees (default: narrowest)")
    parser.add_argument("--ascii", action="store_true", help="use # instead of Braille dots")
    args = parser.parse_args()
    st.init_backend("cpu")
    fish, bird = sample(FISH, 128), sample(SWALLOW, 128)
    pairs = align(fish, bird)
    wire = bend(pairs)

    def width(deg):
        xs = [x for x, _ in view(wire, deg)]
        return max(xs) - min(xs)

    angle = min(range(-90, 90), key=width) if args.angle is None else args.angle % 360
    ascii_only = args.ascii
    if not ascii_only:
        try:
            "\u28ff".encode(getattr(sys.stdout, "encoding", None) or "ascii")
        except (UnicodeEncodeError, LookupError):
            ascii_only = True
    print("Migration | one closed wire, two shadows")
    print("Fish (0 degrees)".center(38), "Swallow (90 degrees)".center(38))
    left = picture(view(wire, 0), ascii_only)
    right = picture(view(wire, 90), ascii_only)
    for a, b in zip(left, right):
        print((a + " " + b).rstrip())
    print(f"\n{len(wire)} vertices at {angle} degrees | width {width(angle):.2f}")
    for line in picture(view(wire, angle), ascii_only):
        print(line.rstrip())

    print("\nSymmetric RMS           fish   swallow   joint")
    for label, w in [
        ("Uniform", join(zip(fish, bird))),
        ("Aligned", join(pairs)),
        ("Fitted", wire),
    ]:
        x, y, joint = errors(w)
        print(f"{label:20}  {x:6.3f}   {y:6.3f}  {joint:6.3f}")


if __name__ == "__main__":
    main()
