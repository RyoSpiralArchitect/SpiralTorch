# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross the decoder's query bias at fit and read time, on disjoint names.

Put this examples directory on the Python path. Rust owns the frozen
decoder, fitting and calibration. This module only assembles the panels,
saves outputs, and scores them separately. See docs/binding_geometry_ablation.md.
"""
import math

import binding_attention_contrast as panel


def prepare(train_names, calibration_names, test_names, verb, period, pairs):
    """Return a runner packet and separate answers (never pass answers to run)."""
    train, answers = panel.prepare(train_names, test_names, verb, period, pairs)
    cal, _ = panel.prepare(calibration_names, test_names, verb, period, pairs)
    if set(train_names).intersection(calibration_names):
        raise ValueError("training and calibration names overlap")
    train.update(cal_ids=cal["train_ids"], cal_labels=cal["labels"])
    return train, answers


def _validate(packet, vocab):
    if (type(vocab) is not int or vocab <= 0
            or set(packet) != {"train_ids", "labels", "cal_ids", "cal_labels", "test_ids", "pairs"}
            or any(not isinstance(seq, list) or any(type(t) is not int or not 0 <= t < vocab
                                                   for t in seq) for seq in packet.values())):
        raise ValueError("expected three panels of in-vocabulary IDs")
    train = packet["train_ids"]
    names = []
    for key in ("train_ids", "cal_ids", "test_ids"):
        ids = packet[key]
        if len(ids) != 48 * panel.STEPS:
            raise ValueError("incomplete panel")
        names.append([ids[i+j] for i in range(0, len(ids), 4 * panel.STEPS) for j in (0, 4)])
        if ids != panel._prompts(names[-1], train[1], train[3], packet["pairs"]):
            raise ValueError("inconsistent name or assignment order")
    if (len(set().union(*names)) != 72 or packet["labels"] != panel._answers(train)
            or packet["cal_labels"] != panel._answers(packet["cal_ids"])):
        raise ValueError("overlapping names or inconsistent labels")


def run(blend, vocab, packet, emit):
    """Emit checkpoints and little-endian f32 arrays. No test-time fitting.

    fit_OFF.read_ON means: fit on ordinary attention, then apply those same
    parameters to the supplied query blend. Calibrate only on the diagonal.
    """
    _validate(packet, vocab)
    shape = [48, panel.STEPS]
    pairs, cue = packet["pairs"], panel.CUE
    policies = {"off": blend.without_query_bias(), "on": blend}
    pins, fitted, readers = {}, {}, {}
    labels = packet["labels"]
    for route, policy in policies.items():
        pin = policy.checkpoint_with_id()
        pins[route] = pin[1]
        emit(route + ".blend", pin[0])
        for kind, targets in (("aligned", labels), ("exchanged", panel._swap(labels))):
            head = policy.fit_matched_binding_attention(
                packet["train_ids"], shape, targets, pairs, cue)
            tag = f"{kind}.fit_{route}"
            emit(tag + ".head", panel._packed(head, policy.binding_attention_parameter_count()))
            fitted[tag] = head
        reader = policy.calibrate_binding_readout(
            packet["cal_ids"], shape, packet["cal_labels"], pairs, cue, fitted[f"aligned.fit_{route}"])
        payload, digest = reader.checkpoint_with_id()
        emit(route + ".readout", payload)
        pins[route + ".readout"] = digest
        readers[route] = reader

    def save(name, result):
        logits, positions = result
        emit(name + ".positions", panel._packed(positions, len(test)))
        emit(name + ".logits", panel._packed(logits, 48 * vocab))

    test = packet["test_ids"]
    for route, policy in policies.items():
        suffix = ".read_" + route
        raw, _ = policy.forward(test, shape, last_only=True)
        emit("base" + suffix + ".logits", panel._packed(raw, 48 * vocab))
        for tag, head in fitted.items():
            save(tag + suffix, policy.forward_binding_attention(test, shape, pairs, cue, head))
        reader = readers[route]
        save("gain" + suffix, policy.forward_binding_attention(test, shape, pairs, cue, reader.parameters))
        save("prior" + suffix, reader.forward(test, shape, cue))
        if policy.checkpoint_with_id()[1] != pins[route]:
            raise RuntimeError("decoder policy changed during readout fit")
    return pins


def score(raw, vocab, answers):
    """Keep strict two-answer wins separate from assignment log loss."""
    result = panel.score(raw, vocab, answers)
    margins = result["margins"]
    differences = [a + b for a, b in zip(margins[::2], margins[1::2])]
    result["assignment_nll"] = math.fsum(
        max(-d, 0.) + math.log1p(math.exp(-abs(d))) for d in differences) / 24
    return result
