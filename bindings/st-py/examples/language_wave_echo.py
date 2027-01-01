"""Echo chamber: what repeats in a poem, and what depends on line order?

Run: python language_wave_echo.py [--alpha 0.35]
Edit POEM or try --alpha 1. This is a signal comparison, not semantic search.
"""

import argparse
import math
import sys

import spiraltorch as st

POEM = (
    "the room remembers every word I swallowed",
    "a kettle cooling is also a kind of speech",
    "I practice listening to what the wall returns",
    "some evenings the silence answers first",
    "the room remembers every word I swallowed",
    "my voice comes back wearing different shoes",
    "I practice listening to what the wall returns",
    "and what returns, I learn to call a door",
)
WIDTH = 48
CURVATURE = -1.0
MIN_ALPHA = 1e-6  # lower bound of TemporalResonanceBuffer
LIFTED = hasattr(st.LanguageWaveEncoder, "encode_lifted_z_space")
STRICT = hasattr(st.Tensor, "poincare_distances")


def separation(left, right):
    if STRICT:
        return left.poincare_distances(right, CURVATURE)[0]
    # Older builds expose a dimension-dependent score, not the row metric.
    return left.hyperbolic_distance(right, CURVATURE)


def echoes(lines, alpha=0.35):
    """Compare projected rows, then track the movement of a coordinate EMA."""
    if not lines or any(not s.strip() or len(s) > WIDTH for s in lines):
        raise ValueError(f"Use nonblank lines of at most {WIDTH} characters")
    if not MIN_ALPHA <= alpha <= 1:
        raise ValueError(f"alpha must be in [{MIN_ALPHA:g}, 1]")

    # Right padding makes the Fourier grids match. Spaces are part of the signal.
    # Both encoders already project the wave into the Poincare ball.
    encoder = st.LanguageWaveEncoder(CURVATURE, 1.0)
    encode = encoder.encode_lifted_z_space if LIFTED else encoder.encode_z_space
    rows = [encode(s.ljust(WIDTH)) for s in lines]
    distances = [[separation(left, right) for right in rows] for left in rows]

    # The first line seeds the buffer. This is ordinary L2 motion of the
    # smoothed coordinates, not another hyperbolic distance.
    room = st.TemporalResonanceBuffer(capacity=4, alpha=alpha)
    shifts = []
    previous = None
    for row in rows:
        state = room.update([row.tolist()])[0][0]
        shifts.append(None if previous is None else math.dist(previous, state))
        previous = state
    return distances, shifts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=0.35, help="EMA weight, 1e-6 to 1")
    args = parser.parse_args()
    if not MIN_ALPHA <= args.alpha <= 1:
        parser.error(f"--alpha must be in [{MIN_ALPHA:g}, 1]")
    st.init_backend("cpu")
    distances, shifts = echoes(POEM, args.alpha)
    peak = max(map(max, distances)) or 1.0
    shades = "@%#*+=-:. "
    metric = "Poincare distance" if STRICT else "legacy estimate (width-dependent)"
    wave = "lifted" if LIFTED else "legacy (character codes modulo 1024)"
    print(f"Echo chamber | {wave} wave | {metric}")
    print(f"@ = closest, blank = farthest | EMA shift (alpha={args.alpha})")
    for i, (line, row, shift) in enumerate(zip(POEM, distances, shifts), 1):
        cells = "".join(shades[round(d / peak * (len(shades) - 1))] for d in row)
        movement = "seed" if shift is None else f"{shift:.4g}"
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        display = line.encode(encoding, errors="backslashreplace").decode(encoding)
        print(f"{i:2} |{cells}| {movement:>10}  {display}")

    print("\nRepeated lines: compare these scores with the shifts above")
    for i, line in enumerate(POEM):
        for j in range(i):
            if line == POEM[j]:
                print(f"{j+1} and {i+1}: {metric}={distances[j][i]:.6f}")


if __name__ == "__main__":
    main()
