# SPDX-License-Identifier: AGPL-3.0-or-later
"""Learn what connects two fair bells from destination frequencies alone."""

import spiraltorch as st

A = st.AutogradTensor


def const(rows, data):
    return A.constant(st.Tensor(rows, len(data) // rows, data))


def main():
    # The first three letters move one step in either direction. A fourth,
    # outside the ring, stays put in every history.
    edits = [[1, 2, 0, 3], [2, 0, 1, 3]]
    paths = [[x, y] for x in edits for y in edits]
    last = st.choice_paths(paths)["frames"][-1]
    assert last["unanimous"] == [None, None, None, 3]
    destination = const(4, [
        float(where == p[0]) for p in last["candidates"] for where in range(3)
    ])
    counts = [1, 1]  # both directions equally frequent at each bell
    target = const(2, [.75, .125, .125, .25, .375, .375])
    scores = A.variable(st.Tensor(2, 2, [0.] * 4))
    opt = st.AutogradSgd([scores], learning_rate=2.)

    def read():
        probabilities = opt.parameter(0).row_entmax15()
        joint = st.choice_weave(probabilities, counts, counts)
        return joint, joint.matmul(destination)

    print("before", read()[1].value().tolist())
    for _ in range(40):
        opt.zero_grad()
        _, prediction = read()
        prediction.mean_squared_error(target).backward()
        opt.step()
    joint, prediction = read()
    assert prediction.mean_squared_error(target).item() < 1e-8
    for name, row, end in zip(("brass", "glass"), joint.value().tolist(),
                              prediction.value().tolist()):
        # Row and column totals are the two single-bell distributions.
        a, b, c, d = row
        assert all(abs(p - .5) < 1e-6 for p in (a+b, c+d, a+c, b+d))
        print(name, "pair weights", [round(v, 4) for v in row],
              "destinations", [round(v, 4) for v in end])


if __name__ == "__main__":
    main()
