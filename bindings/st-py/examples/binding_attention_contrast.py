# SPDX-License-Identifier: AGPL-3.0-or-later
"""Does a binding readout retrieve the right person's item, or just boost both?

Use a local NativeCausalLm, its GPT-2 config and single-token IDs from its
own vocabulary. See docs/query_binding_attention.md. No network, tokenizer,
torch or numpy dependency. Fit, prediction and scoring are separate.
"""
from array import array
from itertools import combinations
import math
import struct
import sys


CUE = 8
STEPS = 10
ARMS = ("plain", "geometry", "aligned", "exchanged")


def _prompts(names, verb, period, pairs):
    """Two complete rounds of the six item matchups; four rows per block.

    pairs = [item0, alias0, item1, alias1, ...]. Only the canonical tokens
    occur in prompts and answers. Each block asks for both people with
    both assignments. Keep the two splits' names disjoint.
    """
    tokens = [*names, verb, period, *pairs]
    if (len(names) != 24 or len(pairs) != 8
            or any(type(t) is not int or t < 0 for t in tokens)
            or len(set(tokens)) != len(tokens)):
        raise ValueError("need 24 names, verb, period and four item pairs, all distinct IDs")
    ids = []
    for i, (x, y) in enumerate(list(combinations(pairs[::2], 2)) * 2):
        a, b = names[2*i:2*i+2]
        for left, right in ((x, y), (y, x)):
            prefix = [a, verb, left, period, b, verb, right, period]
            for person in (a, b):
                ids.extend([*prefix, person, verb])
    return ids


def _answers(ids):
    return [ids[i+j] for i in range(0, len(ids), 2 * STEPS) for j in (2, 6)]


def prepare(train_names, test_names, verb, period, pairs):
    """The reader gets only the first result. Hold the second out for scoring."""
    train_ids = _prompts(train_names, verb, period, pairs)
    test_ids = _prompts(test_names, verb, period, pairs)
    if set(train_names).intersection(test_names):
        raise ValueError("training and test names overlap")
    packet = dict(train_ids=train_ids, labels=_answers(train_ids), test_ids=test_ids, pairs=list(pairs))
    return packet, _answers(test_ids)


def _swap(labels):
    return [labels[i ^ 1] for i in range(len(labels))]


def _packed(values, count):
    if len(values) != count:
        raise ValueError("unexpected number of values")
    buf = array("f", values)
    if buf.itemsize != 4 or not all(map(math.isfinite, buf)):
        raise ValueError("expected finite float32 values")
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tobytes()


def run(model, config, packet, layer, emit):
    """Call emit(phase, bytes) for each result. A failure propagates immediately.

    Heads are stored before any test read. In particular, never refit on
    test prompts. The base and soft geometry controls have no side head.
    """
    heads = config["n_head"]
    width = config["n_embd"]
    vocab = config["vocab_size"]
    train, labels = packet["train_ids"], packet["labels"]
    test, pairs = packet["test_ids"], packet["pairs"]
    shape = [48, STEPS]
    if (len(train) != 48 * STEPS or len(test) != 48 * STEPS or len(labels) != 48
            or any(type(t) is not int or not 0 <= t < vocab for seq in packet.values() for t in seq)):
        raise ValueError("expected two complete panels of in-vocabulary IDs")
    # Reject mismatched controls before running any decoder pass.
    def names(ids):
        return [ids[i+j] for i in range(0, len(ids), 4 * STEPS) for j in (0, 4)]

    if (set(packet) != {"train_ids", "test_ids", "labels", "pairs"}
            or set(names(train)).intersection(names(test)) or labels != _answers(train)
            or any(ids != _prompts(names(ids), train[1], train[3], pairs) for ids in (train, test))):
        raise ValueError("inconsistent name, assignment or label order")

    gate = model.query_geometry(layer, [0.] * (width + heads), curvature=-1.,
                                radius=0.75, raw_gain=0., decay=0.5)
    blend = gate.blend(gate.with_score_basis("signed_tangent"),
                       gate.with_score_basis("signed_poincare"), [0.] * (6 * heads))
    before = blend.checkpoint_with_id()
    emit("blend", before[0])
    fitted = {}
    for arm, targets in (("aligned", labels), ("exchanged", _swap(labels))):
        head = blend.fit_binding_attention(train, shape, targets, pairs, CUE)
        emit(arm + ".head", _packed(head, blend.binding_attention_parameter_count()))
        fitted[arm] = head

    for arm in ARMS:
        if arm == "plain":
            logits = model.forward(test, shape, last_only=True).values()
        elif arm == "geometry":
            logits, _ = blend.forward(test, shape, last_only=True)
        else:
            logits, weights = blend.forward_binding_attention(test, shape, pairs, CUE, fitted[arm])
            emit(arm + ".positions", _packed(weights, len(test)))
        emit(arm + ".logits", _packed(logits, 48 * vocab))
        del logits
    if blend.checkpoint_with_id() != before:
        raise RuntimeError("decoder policy changed during readout fit")
    return before[1]


def score(raw, vocab, answers):
    """Score one arm from saved little-endian f32 rows, no model needed."""
    from spiraltorch import score_token_logits_f32le

    if (len(answers) != 48 or vocab <= 0 or len(raw) != 48 * vocab * 4
            or any(type(t) is not int or not 0 <= t < vocab for t in answers)):
        raise ValueError("invalid score panel")
    for start in range(0, 48, 4):
        a, b, c, d = answers[start:start+4]
        if a == b or (c, d) != (b, a):
            raise ValueError("expected both questions under both allocations")
    margins, losses, wins = [], [], 0
    for i, (target, rival) in enumerate(zip(answers, _swap(answers))):
        row = raw[4*i*vocab:4*(i+1)*vocab]
        right = score_token_logits_f32le(row, target)
        other = struct.unpack_from("<f", row, 4 * rival)[0]
        margins.append(right["target_logit"] - other)
        losses.append(right["nll"])
        wins += int(right["greedy_id"] == target)
    weaker = [min(margins[i:i+2]) for i in range(0, 48, 2)]
    return dict(both=sum(m > 0 for m in weaker),
                complete=sum(min(weaker[i:i+2]) > 0 for i in range(0, 24, 2)),
                correct=sum(m > 0 for m in margins), greedy=wins,
                weaker_margin=math.fsum(weaker) / 24, nll=math.fsum(losses) / 48,
                margins=margins)
