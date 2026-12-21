"""Inspect rows and optional across-position comparisons in a saved byte-decoder diagnostic."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


EDGES = "spiraltorch.byte_residual_edges.v1"
ACCEPTED_EDGES = "spiraltorch.byte_accepted_residual_edges.v1"
GRAPH = "spiraltorch.byte_decoder_graph_diagnostic.v1"
SITES = (
    "block_input",
    "projected_attention",
    "first_add_output",
    "feed_bound_input",
    "feed_output",
    "second_add_output",
    "successor_bound_input",
)
BINDINGS = {
    "first_add_to_feed": ("first_add_output", "feed_bound_input"),
    "second_add_to_successor": ("second_add_output", "successor_bound_input"),
}
MAX_INPUT = 16 * 1024**2
MAX_EDGE_BYTES = 1024**2
MAX_SPAN_WIDTH = 4096
U32 = 2**32 - 1


def require(condition, message):
    if not condition:
        raise ValueError(message)


def word(value):
    return type(value) is int and 0 <= value <= U32


def f32_from_bits(value):
    return struct.unpack(">f", struct.pack(">I", value))[0]


def counter(value):
    return (
        type(value) is str
        and 1 <= len(value) <= 20
        and value.isascii()
        and value.isdecimal()
        and str(int(value)) == value
        and int(value) < 2**64
    )


def possible_forward(start, step, restored, submitted):
    """Without the full request, require at least one valid study schedule."""
    local = step - start
    extra = submitted - local
    for every in range(1, 65):
        # Training forwards include step; validation on step has not run yet.
        evaluations = int(not restored) + (step - 1) // every - start // every
        if not evaluations:
            if extra == 0:
                return True
        elif extra % evaluations == 0 and 1 <= extra // evaluations <= 128:
            return True
    return False


def validate_shape(shape):
    require(
        type(shape) is list and len(shape) == 3 and all(word(n) and n > 0 for n in shape),
        "expected a nonempty [batch,time,width] tensor",
    )


def row_slice(shape, data, batch, position):
    require(
        type(data) is list and len(data) == math.prod(shape) and all(map(word, data)),
        "value_bits do not match shape or raw u32 encoding",
    )
    batches, length, width = shape
    require(
        word(batch) and batch < batches and word(position) and position < length,
        "row index out of range",
    )
    start = (batch * length + position) * width
    return data[start : start + width]


def describe(words, guard_scope, guards):
    nonfinite = sum((x & 0x7F800000) == 0x7F800000 for x in words)
    result = {
        "width": len(words),
        "first_bits": words[0],
        "last_bits": words[-1],
        "zero_words": sum((x & 0x7FFFFFFF) == 0 for x in words),
        "negative_zero_words": words.count(0x80000000),
        "nonfinite_words": nonfinite,
        "guard_scope": guard_scope,
        "guards": guards,
        "all_guards_clear": not any(guards),
    }
    if nonfinite:
        result.update(pattern="nonfinite", first_minus_last=None, distance_to_constant_linf=None)
    else:
        values = [f32_from_bits(x) for x in words]
        lo, hi = min(values), max(values)
        result.update(
            pattern="varying" if lo != hi else ("all_zero" if lo == 0 else "constant_nonzero"),
            first_minus_last=values[0] - values[-1],
            distance_to_constant_linf=(hi - lo) / 2.0,
        )
    return result


def _compare_feed_channels(payload, entry, selection, batch, guards):
    """Compare a recorded activation to a channel parameter in that same feed graph."""
    require(
        isinstance(selection, (tuple, list)) and len(selection) == 2 and all(map(word, selection)),
        "expected two nonnegative feed indices",
    )
    ai, pi = selection
    g = entry["diagnostic"]
    shapes, data = g["activation_shapes"], g["activation_bits"]
    pshapes, params, slots = (
        g.get("parameter_shapes"),
        g.get("parameter_bits"),
        entry.get("model_slots"),
    )
    require(
        ai < len(shapes)
        and all(type(x) is list for x in (pshapes, params, slots))
        and pi < len(pshapes) == len(params) == len(slots),
        "missing feed activation, parameter or slot",
    )
    shape = shapes[ai]
    validate_shape(shape)
    batches, length, width = shape
    require(
        shape[:2] == shapes[0][:2] and word(batch) and batch < batches,
        "feed batch/time layout differs",
    )
    slot = slots[pi]
    owner = payload.get("model_parameter_shapes")
    direct = payload.get("direct_model_slots")
    require(
        type(owner) is list
        and word(slot)
        and slot < len(owner)
        and type(direct) is list
        and all(map(word, direct))
        and slot not in direct
        and all(map(word, slots))
        and slots.count(slot) == 1,
        "invalid captured feed parameter slot",
    )
    for other in payload["graphs"]:
        if other is not entry:
            used = other.get("model_slots")
            require(
                type(used) is list and all(map(word, used)) and slot not in used,
                "missing or ambiguous model slot ownership",
            )
    for s in (pshapes[pi], owner[slot]):
        require(
            type(s) is list and len(s) == 1 and word(s[0]) and s[0] == width,
            "expected a channel vector matching the activation width",
        )
    values, channels = data[ai], params[pi]
    require(
        type(values) is list
        and len(values) == math.prod(shape)
        and all(map(word, values))
        and type(channels) is list
        and len(channels) == width
        and all(map(word, channels)),
        "invalid captured feed comparison words",
    )
    require(
        payload.get("counter_encoding") == "u64_decimal_strings"
        and all(counter(g.get(k)) for k in ("submitted_forward", "parameter_revision")),
        "missing feed graph counters",
    )
    different = finite_different = nonfinite = different_rows = 0
    first = None
    for t in range(length):
        start = (batch * length + t) * width
        mismatched = False
        for k, channel in enumerate(channels):
            v = values[start + k]
            unequal = v != channel
            if unequal and first is None:
                first = {"position": t, "channel": k}
            different += unequal
            mismatched |= unequal
            if (v & 0x7F800000) == 0x7F800000 or (channel & 0x7F800000) == 0x7F800000:
                nonfinite += 1
            elif unequal and (v | channel) & 0x7FFFFFFF:
                finite_different += 1  # Opposite signed zeros compare equal numerically.
        different_rows += mismatched
    return {
        "activation_index": ai,
        "parameter_index": pi,
        "model_slot": slot,
        "batch": batch,
        "positions": length,
        "width": width,
        "pairs": length * width,
        "word_differences": different,
        "positions_with_word_differences": different_rows,
        "first_word_difference": first,
        "unequal_finite_pairs": finite_different,
        "nonfinite_pairs": nonfinite,
        "all_finite_equal": None if nonfinite else not finite_different,
        "graph_submitted_forward": g["submitted_forward"],
        "graph_parameter_revision": g["parameter_revision"],
        "guard_scope": "whole_feed_graph",
        "guards": guards,
    }


def _batch_evidence(shape, batch, values, guards, scope, **source):
    """The caller validates the full buffer, shape and guards before selecting a batch."""
    _, length, width = shape
    start = batch * length * width
    nonfinite = sum(
        (values[i] & 0x7F800000) == 0x7F800000 for i in range(start, start + length * width)
    )
    info = {
        **source,
        "batch": batch,
        "positions": length,
        "width": width,
        "guard_scope": scope,
        "guards": guards,
        "nonfinite_words": nonfinite,
    }
    return info, None if nonfinite or any(guards) else values


def _edge_binding(frame, shape, batch):
    return _batch_evidence(
        shape, batch, frame["value_bits"], [frame["guard_bits"]], "bound_input", site=frame["name"]
    )


def _graph_activation(payload, name, stage, batch, feed_shape, *, packed=False):
    matches = [entry.get("diagnostic") for entry in payload["graphs"] if entry.get("name") == name]
    require(len(matches) == 1 and type(matches[0]) is dict, f"expected one captured {name} graph")
    g = matches[0]
    shapes, buffers = g.get("activation_shapes"), g.get("activation_bits")
    require(
        type(shapes) is list
        and type(buffers) is list
        and word(stage)
        and stage < len(shapes) == len(buffers),
        f"missing {name} activation",
    )
    if name.endswith((".attention.qkv", ".attention.output")):
        # QKV and the output projection are each a single Linear in the decoder.
        require(len(shapes) == 2, "expected one attention projection")
        validate_shape(shapes[1])
        if name.endswith(".attention.output"):
            require(shapes[1] == feed_shape, "attention output and residual layouts differ")
    validate_shape(shapes[0])
    validate_shape(shapes[stage])
    batches, length, width = shapes[stage]
    require(
        shapes[stage][:2] == shapes[0][:2] == feed_shape[:2] and word(batch) and batch < batches,
        f"{name} batch/time layout differs",
    )
    if name == "head":
        require(shapes[0] == feed_shape, "feed and head input widths differ")
    require(
        width <= MAX_SPAN_WIDTH * (3 if packed else 1),
        f"{name} feature width exceeds span budget",
    )
    values = buffers[stage]
    require(
        type(values) is list and len(values) == batches * length * width and all(map(word, values)),
        f"invalid {name} activation words",
    )
    flags, prediction = g.get("forward_flags"), g.get("prediction_flags")
    # Rust captures four fixed flags plus one per stage; activation 0 is the input.
    require(
        type(flags) is list
        and len(flags) == len(shapes) + 3
        and all(map(word, flags))
        and word(prediction),
        f"invalid {name} graph guards",
    )
    require(
        payload.get("counter_encoding") == "u64_decimal_strings"
        and all(counter(g.get(k)) for k in ("submitted_forward", "parameter_revision")),
        f"missing {name} graph counters",
    )
    return _batch_evidence(
        shapes[stage],
        batch,
        values,
        [*flags, prediction],
        f"whole_{name}_graph",
        activation_index=stage,
        graph_submitted_forward=g["submitted_forward"],
        graph_parameter_revision=g["parameter_revision"],
    )


def _compare_copies(left, right):
    a, x = left
    b, y = right
    require(a["width"] == b["width"], "copy endpoint widths differ")
    if x is None or y is None:
        return None
    width = a["width"]
    size = a["positions"] * width
    start = a["batch"] * size
    first = None
    different = zero_signs = 0
    for i in range(start, start + size):
        if x[i] != y[i]:
            different += 1
            if (x[i] | y[i]) == 0x80000000:
                zero_signs += 1
            if first is None:
                pos, channel = divmod(i - start, width)
                first = {"position": pos, "channel": channel}
    return {
        "words_checked": size,
        "word_differences": different,
        "signed_zero_only": zero_signs,
        "first_difference": first,
    }


def _check_copy_roster(payload, blocks, geometry, queries):
    # The direct slots are the two embeddings plus, when present, decay,
    # phase, one gain per block and any non-contextual router tables.
    owner = payload.get("model_parameter_shapes")
    direct = payload.get("direct_model_slots")
    count = 4 + blocks if geometry else 2
    require(
        type(owner) is list
        and type(direct) is list
        and direct[:2] == [0, 1]
        and (len(direct) == count or (geometry and not queries and len(direct) == count + blocks)),
        "direct parameter slots disagree with captured geometry",
    )
    seen = bytearray(len(owner))
    for slots in [direct, *(g.get("model_slots") for g in payload["graphs"])]:
        require(type(slots) is list, "missing graph parameter slots")
        for slot in slots:
            require(
                word(slot) and slot < len(seen) and not seen[slot], "invalid or repeated model slot"
            )
            seen[slot] = 1
    require(all(seen), "incomplete model slot coverage")


def _decoder_graphs(payload):
    # Match the ordered plan in ByteDecoderGraphDiagnostic. Never infer a
    # source from equal widths or compare local counters across graphs.
    graphs = payload["graphs"]
    require(1 <= len(graphs) <= 256, "invalid graph count")
    names = [g.get("name") for g in graphs]
    require(all(type(n) is str for n in names), "missing graph name")
    blocks = sum(n.endswith(".pre") for n in names)
    geometry = names[0] == "geometry.projection"
    queries = any(n.startswith("geometry.query.") for n in names)
    expected = ["geometry.projection"] if geometry else []
    if queries:
        require(geometry, "query graphs without geometry")
        expected.extend(f"geometry.query.{i}" for i in range(blocks))
    for i in range(blocks):
        expected.extend(
            f"block.{i}.{part}"
            for part in ("pre", "attention.qkv", "attention.output", "feed_forward")
        )
    require(blocks and names == [*expected, "head"], "missing or reordered decoder graph")
    _check_copy_roster(payload, blocks, geometry, queries)
    by_name = {g["name"]: g.get("diagnostic") for g in graphs}
    require(all(type(g) is dict for g in by_name.values()), "missing graph diagnostic")
    return by_name, blocks, geometry, queries


def _endpoint(payload, by_name, name, batch, feed_shape, terminal, layout):
    shapes = by_name[name].get("activation_shapes")
    require(type(shapes) is list and len(shapes) >= 2, f"missing {name} stage")
    stage = len(shapes) - 1 if terminal else 0
    info, words = _graph_activation(payload, name, stage, batch, feed_shape)
    require(layout is None or shapes[stage] == layout, f"{name} copy layout differs")
    return info, words


def _graph_copies(payload, batch, feed_shape):
    by_name, blocks, geometry, queries = _decoder_graphs(payload)
    sites, comparisons = {}, []

    def endpoint(name, terminal=False, layout=None):
        info, words = _endpoint(payload, by_name, name, batch, feed_shape, terminal, layout)
        key = name + (".prediction" if terminal else ".input")
        sites[key] = info
        return key, (info, words)

    def compare(kind, left, right):
        comparisons.append(
            {
                "kind": kind,
                "left": left[0],
                "right": right[0],
                "comparison": _compare_copies(left[1], right[1]),
            }
        )

    if geometry:
        compare(
            "embedding_sum_consumers",
            endpoint("geometry.projection", layout=feed_shape),
            endpoint("block.0.pre", layout=feed_shape),
        )
    if queries:
        # Query projections share the *wave* output, not the preceding
        # geometry projection's output. Only its layout is preserved.
        wave_shape = by_name["geometry.projection"]["activation_shapes"][-1]
        validate_shape(wave_shape)
        first = endpoint("geometry.query.0", layout=wave_shape)
        for i in range(1, blocks):
            compare("wave_consumers", first, endpoint(f"geometry.query.{i}", layout=wave_shape))
    for i in range(blocks):
        compare(
            "pre_to_qkv",
            endpoint(f"block.{i}.pre", terminal=True),
            endpoint(f"block.{i}.attention.qkv"),
        )
    return {"batch": batch, "blocks": blocks, "sites": sites, "comparisons": comparisons}


def _head_position_spans(payload, stage, batch, feed_shape):
    info, values = _graph_activation(payload, "head", stage, batch, feed_shape)
    info["span_by_channel"] = None
    if values is not None:
        length, width = info["positions"], info["width"]
        lo, hi = [math.inf] * width, [-math.inf] * width
        for pos in range(length):
            start = (batch * length + pos) * width
            for channel in range(width):
                v = f32_from_bits(values[start + channel])
                lo[channel] = min(lo[channel], v)
                hi[channel] = max(hi[channel], v)
        info["span_by_channel"] = [b - a for a, b in zip(lo, hi)]
    return info


def _finite_rank(w):
    """Monotone binary32 step index with a single numerical zero."""
    return -(w & 0x7FFFFFFF) if w >> 31 else w


def _attention_values(payload, block, batch, feed_shape):
    prefix = f"block.{block}.attention"
    qkv, packed = _graph_activation(payload, f"{prefix}.qkv", 1, batch, feed_shape, packed=True)
    bound, merged = _graph_activation(payload, f"{prefix}.output", 0, batch, feed_shape)
    width, length = bound["width"], bound["positions"]
    require(qkv["width"] == 3 * width, "fused QKV and merged head widths differ")
    result = {"qkv_prediction": qkv, "projection_bound_input": bound, "comparison": None}
    if packed is None or merged is None:
        return result

    # [B,T,3,H,D] -> V is the last H*D channels of *each row*. The full
    # causal decoder has offset zero; future keys cannot widen this interval.
    lo, hi = [math.inf] * width, [-math.inf] * width
    first = None
    outside = largest = first_row_words = first_row_values = 0
    for pos in range(length):
        row = (batch * length + pos) * width
        for channel in range(width):
            v = packed[3 * row + 2 * width + channel]
            y = merged[row + channel]
            value, actual = _finite_rank(v), _finite_rank(y)
            lo[channel] = min(lo[channel], value)
            hi[channel] = max(hi[channel], value)
            if pos == 0:
                first_row_words += v != y
                first_row_values += value != actual
            gap = max(lo[channel] - actual, actual - hi[channel], 0)
            if gap:
                outside += 1
                largest = max(largest, gap)
                if first is None:
                    first = {"position": pos, "channel": channel, "f32_steps": gap}
    result["comparison"] = {
        "first_query_word_differences": first_row_words,
        "first_query_numeric_differences": first_row_values,
        "channels_checked": length * width,
        "outside_prefix_range": outside,
        "first_outside": first,
        "max_f32_steps_outside": largest,
    }
    return result


def _f32_units(w):
    """A finite f32 as a signed integer multiple of 2^-149."""
    exponent = (w >> 23) & 255
    units = w & 0x7FFFFF
    if exponent:
        units = (units | (1 << 23)) << (exponent - 1)
    return -units if w >> 31 else units


def _centered_sum_numerator(row):
    # Center before converting to float so a large common offset cannot erase a small spread.
    total = squares = 0
    for w in row:
        units = _f32_units(w)
        total += units
        squares += units * units
    return len(row) * squares - total * total


def _with_centered_rms(info, values):
    info = info.copy()
    info["centered_rms"] = None
    if values is None:
        return info
    batch = info["batch"]
    length, width = info["positions"], info["width"]
    low = high = None
    flat = 0
    for pos in range(length):
        start = (batch * length + pos) * width
        n = _centered_sum_numerator(values[start : start + width])
        flat += n == 0
        if low is None or n < low[0]:
            low = n, pos
        if high is None or n > high[0]:
            high = n, pos

    denominator = width * width << 298

    def describe_extreme(pair):
        n, pos = pair
        return {"position": pos, "rms": math.sqrt(n / denominator), "variance_numerator": str(n)}

    info["centered_rms"] = {
        "flat_positions": flat,
        "minimum": describe_extreme(low),
        "maximum": describe_extreme(high),
        "variance_denominator": str(denominator),
    }
    return info


def _epsilon_bits(value):
    message = "each epsilon must round to a positive finite f32"
    require(type(value) in (float, int) and 0 < value < 2**128, message)
    try:
        bits = struct.unpack(">I", struct.pack(">f", value))[0]
    except OverflowError as error:
        raise ValueError(message) from error
    require(0 < bits < 0x7F800000, message)
    return bits


def _paired_input_scales(feed, head, epsilons):
    """Compare both normalization denominators at the same position, never two marginal minima."""
    require(type(epsilons) in (tuple, list) and len(epsilons) == 2, "expected two epsilons")
    ef, eh = map(_epsilon_bits, epsilons)
    feed_info, feed_values = feed
    head_info, head_values = head
    require(feed_info["width"] == head_info["width"], "feed and head input widths differ")
    result = {
        "feed": {**feed_info, "epsilon_bits": ef},
        "head": {**head_info, "epsilon_bits": eh},
        "minimum": None,
    }
    if feed_values is None or head_values is None:
        return result
    width = feed_info["width"]
    length = feed_info["positions"]
    # Variance uses units of 2^-298 / width^2; epsilon uses units of 2^-149.
    denominator = width * width << 298
    ef_scaled = _f32_units(ef) * width * width << 149
    eh_scaled = _f32_units(eh) * width * width << 149
    best = None
    for pos in range(length):
        start = (feed_info["batch"] * length + pos) * width
        f = _centered_sum_numerator(feed_values[start : start + width])
        h = _centered_sum_numerator(head_values[start : start + width])
        squared = (f + ef_scaled) * (h + eh_scaled)
        if best is None or squared < best[0]:
            best = squared, pos, f, h
    squared, pos, f, h = best
    result["minimum"] = {
        "position": pos,
        "feed_centered_rms": math.sqrt(f / denominator),
        "head_centered_rms": math.sqrt(h / denominator),
        "denominator_product": math.sqrt(squared / denominator**2),
        "squared_product_numerator": str(squared),
        "squared_product_denominator": str(denominator**2),
    }
    return result


def _add_rne(left, right):
    """Reference sum of two finite binary32 words, rounded once, ties to even."""
    total = _f32_units(left) + _f32_units(right)
    if not total:
        return left & right & 0x80000000  # Only -0 + -0 yields -0.
    sign = 0x80000000 if total < 0 else 0
    n = abs(total)
    shift = max(0, n.bit_length() - 24)
    step = 1 << shift
    sig, rem = divmod(n, step)
    if 2 * rem > step or (2 * rem == step and sig & 1):
        sig += 1
    # The implicit leading bit contributes one exponent unit. A rounding
    # carry rolls into the next exponent; subnormals have no implicit bit.
    return sign | min((shift << 23) + sig, 0x7F800000)


def _normalized_rne(numerator, squared_denominator):
    """Round numerator / sqrt(squared_denominator) to binary32 without a float sqrt."""
    # Find adjacent floats in units of 2^-149. Compare to the midpoint
    # before rounding: taking the integer square root alone would truncate.
    square = numerator**2 << 298
    floor = math.isqrt(square // squared_denominator)
    shift = max(0, floor.bit_length() - 24)
    sig = floor >> shift
    midpoint = (2 * sig + 1) ** 2 * squared_denominator << (2 * shift)
    if 4 * square > midpoint or (4 * square == midpoint and sig & 1):
        sig += 1
    return (0x80000000 if numerator < 0 else 0) | ((shift << 23) + sig)


def _layer_norm_row(row, gain, bias, epsilon_bits):
    width = len(row)
    total = sum(map(_f32_units, row))
    # Numerator and denominator both in units of 2^-149 / width.
    square = _centered_sum_numerator(row) + (_f32_units(epsilon_bits) * width**2 << 149)
    for x, gamma, beta in zip(row, gain, bias, strict=True):
        z = _normalized_rne(width * _f32_units(x) - total, square)
        # A binary64 product of two finite binary32 inputs is exact.
        product = f32_from_bits(z) * f32_from_bits(gamma)
        product_bits = struct.unpack(">I", struct.pack(">f", product))[0]
        if (product_bits & 0x7FFFFFFF) >= 0x7F800000:
            raise OverflowError("affine product")
        result = _add_rne(product_bits, beta)
        if (result & 0x7FFFFFFF) >= 0x7F800000:
            raise OverflowError("affine sum")
        yield result


def _head_layer_norm(payload, batch, position, shape, epsilon):
    """Test a declared LayerNorm then Linear head, not the device's reduction order."""
    eps = _epsilon_bits(epsilon)
    graphs, _, _, _ = _decoder_graphs(payload)
    head = graphs["head"]
    x_info, inputs = _graph_activation(payload, "head", 0, batch, shape)
    y_info, outputs = _graph_activation(payload, "head", 1, batch, shape)
    batches, length, width = shape
    slots = payload["graphs"][-1]["model_slots"]
    owner = payload["model_parameter_shapes"]
    params = head.get("parameter_bits")
    layouts = [[width], [width], [width, 256], [256]]
    require(
        head["activation_shapes"] == [shape, shape, [batches, length, 256]]
        and slots == list(range(len(owner) - 4, len(owner)))
        and head.get("parameter_shapes") == owner[-4:] == layouts
        and type(params) is list
        and len(params) == 4,
        "expected a terminal gain, bias, weight, bias byte head",
    )
    for actual in (head["activation_shapes"], head["parameter_shapes"], owner[-4:]):
        require(all(word(n) for dims in actual for n in dims), "invalid head dimensions")
    logits = head["activation_bits"][2]
    require(
        type(logits) is list and len(logits) == batches * length * 256 and all(map(word, logits)),
        "invalid head logit words",
    )
    for layout, data in zip(layouts, params, strict=True):
        require(
            type(data) is list and len(data) == math.prod(layout) and all(map(word, data)),
            "invalid head parameter words",
        )
    gain, bias = params[:2]
    nonfinite = sum((w & 0x7F800000) == 0x7F800000 for w in gain + bias)
    result = {
        "assumption": "layer_norm_0_1_then_linear_2_3",
        "reference": "population_variance_rne_f32_normalize_multiply_add_separately",
        "epsilon_bits": eps,
        "affine_slots": slots[:2],
        "input": x_info,
        "output": y_info,
        "nonfinite_affine_words": nonfinite,
        "reference_overflow_at": None,
        "comparison": None,
    }
    if inputs is None or outputs is None or nonfinite:
        return result

    # One selected output versus all candidate inputs, plus every aligned
    # pair. No quadratic search or inferred one-to-one assignment.
    start = batch * length * width
    offset = start + position * width
    selected = list(map(_f32_units, outputs[offset : offset + width]))
    best = own = first = None
    ties = mismatches = maximum = 0
    for pos in range(length):
        i = start + pos * width
        try:
            expected = list(_layer_norm_row(inputs[i : i + width], gain, bias, eps))
        except OverflowError:
            result["reference_overflow_at"] = pos
            return result
        distance = 0
        for channel, ref in enumerate(expected):
            actual = outputs[i + channel]
            units = _f32_units(ref)
            distance = max(distance, abs(units - selected[channel]))
            error = abs(units - _f32_units(actual))
            maximum = max(maximum, error)
            if error:  # Signed zeros are numerically equal.
                mismatches += 1
                if first is None:
                    first = dict(
                        position=pos, channel=channel, expected_bits=ref, actual_bits=actual
                    )
        if pos == position:
            own = distance
        if best is None or distance < best:
            best, nearest, ties = distance, pos, 1
        elif distance == best:
            ties += 1
    result["comparison"] = {
        "aligned_numeric_differences": mismatches,
        "first_aligned_difference": first,
        "max_aligned_abs_error": maximum / (1 << 149),
        "output_position": position,
        "same_position_linf": own / (1 << 149),
        "minimum_linf": best / (1 << 149),
        "minimizer_count": ties,
        "unique_input_position": nearest if ties == 1 else None,
        "strictly_closer_other_input": best < own,
    }
    return result


def _flush_choices(w):
    if 0 < (w & 0x7FFFFFFF) < 0x00800000:
        return (w, w & 0x80000000)
    return (w,)


def _finite_skip_possible(feed, successor):
    """Can adding any finite binary32 word to feed round to successor?"""
    # The rounding cell translated by -feed contains the exact difference.
    # Only its two bracketing floats can be needed. Test the nearest and
    # both neighbors, including max finite on overflow and both zero signs.
    nearest = _add_rne(successor, feed ^ 0x80000000)
    if nearest & 0x7FFFFFFF == 0:
        candidates = (0, 0x80000000)
    else:
        candidates = (nearest, nearest - 1, nearest + 1)
    return any(
        (w & 0x7FFFFFFF) < 0x7F800000 and _add_rne(w, feed) == successor for w in candidates
    )


def _skip_interval(feed, observed):
    """Inclusive extreme skip words for add_rne(skip, feed) == observed."""

    # Unlike _finite_rank, keep -0 immediately before +0. Addition by a
    # fixed finite word is monotone in this order, including at overflow.
    def rank(w):
        return ~(w & 0x7FFFFFFF) if w >> 31 else w

    def bits(index):
        return (0x80000000 | ~index) if index < 0 else index

    def lower_bound(target):
        # Half-open interval from -max_finite through +max_finite.
        low, high = -0x7F800000, 0x7F800000
        while low < high:
            mid = (low + high) // 2
            if rank(_add_rne(bits(mid), feed)) < target:
                low = mid + 1
            else:
                high = mid
        return low

    target = rank(observed)
    left, end = lower_bound(target), lower_bound(target + 1)
    return (bits(left), bits(end - 1)) if left < end else None


def _skip_constraints(buffers, shape, batch, position):
    """Constrain the unobserved bypass independently of the feed input copy."""
    _, length, width = shape
    require(width <= MAX_SPAN_WIDTH, "skip constraint width exceeds limit")
    start = (batch * length + position) * width
    feed = buffers["feed_output"]
    result = {"reference": "binary32_round_to_nearest_ties_even"}
    for site in ("second_add_output", "successor_bound_input"):
        if site not in buffers:
            continue
        observed = buffers[site]
        if feed is None or observed is None:
            result[site] = None
            continue
        lows, highs = [], []
        for i in range(start, start + width):
            interval = _skip_interval(feed[i], observed[i])
            if interval is None:
                result[site] = {"possible": False, "first_impossible_channel": i - start}
                break
            lo, hi = interval
            lows.append(_f32_units(lo))
            highs.append(_f32_units(hi))
        else:
            # Every endpoint is representable. If the cells do not intersect,
            # the gap between the extreme endpoints is attained by clamping.
            low, high = max(lows), min(highs)
            result[site] = {
                "possible": True,
                "zero_row_possible": low <= 0 <= high,
                "zero_row_required": not any(lows) and not any(highs),
                "constant_row_possible": low <= high,
                "min_channel_range": max(0, low - high) / (1 << 149),
            }
    return result


def _graph_residual_endpoints(payload, block, batch, shape):
    by_name, blocks, _, _ = _decoder_graphs(payload)
    prefix = f"block.{block}"
    successor = "head" if block + 1 == blocks else f"block.{block + 1}.pre"
    # These are graph bindings and terminal predictions, not copies of
    # the standalone residual tensors in ResidualTape.
    sites, buffers = {}, {}
    for site, name, terminal in (
        ("block_input", prefix + ".pre", False),
        ("projected_attention", prefix + ".attention.output", True),
        ("feed_bound_input", prefix + ".feed_forward", False),
        ("feed_output", prefix + ".feed_forward", True),
        ("successor_bound_input", successor, False),
    ):
        info, values = _endpoint(payload, by_name, name, batch, shape, terminal, shape)
        sites[name + (".prediction" if terminal else ".input")] = info
        buffers[site] = values
    return successor, sites, buffers


def _row_gap(actual, candidate):
    if candidate is None:
        return None
    # Subtract in exact units before taking the range. A large common
    # offset could otherwise hide all variation between the channels.
    errors = [_f32_units(a) - _f32_units(b) for a, b in zip(actual, candidate)]
    low, high = min(errors), max(errors)
    return {
        "word_differences": sum(a != b for a, b in zip(actual, candidate)),
        "linf": max(abs(low), abs(high)) / 2**149,
        "linf_mod_shift": (high - low) / 2**150,
    }


def _residual_contrasts(buffers, shape, batch, position):
    """Compare one recorded row with alternative skips, never recomputing the feed."""
    unavailable = [site for site, values in buffers.items() if values is None]
    result = {
        "unavailable_sites": unavailable,
        "reference": "binary32_round_to_nearest_ties_even",
        "comparison": None,
    }
    if unavailable:
        return result
    _, length, width = shape
    start = (batch * length + position) * width
    rows = {site: values[start : start + width] for site, values in buffers.items()}

    def add(left, right):
        if left is None:
            return None
        words = [_add_rne(x, y) for x, y in zip(left, right)]
        return None if any(w & 0x7FFFFFFF == 0x7F800000 for w in words) else words

    zero = [0] * width
    x, attention = rows["block_input"], rows["projected_attention"]
    skips = {"reference": add(x, attention), "block_input": x, "zero": zero}
    comparison = {"projected_attention": {"zero": _row_gap(attention, zero)}}
    for site in ("first_add_output", "feed_bound_input"):
        if site in rows:
            comparison[site] = {key: _row_gap(rows[site], ref) for key, ref in skips.items()}
            skips[site] = rows[site]
    # The bypass need not equal the feed binding. Test all alternatives,
    # including a direct producer only if the recording actually has one.
    sums = {key: add(skip, rows["feed_output"]) for key, skip in skips.items()}
    for site in ("second_add_output", "successor_bound_input"):
        if site in rows:
            comparison[site] = {key: _row_gap(rows[site], ref) for key, ref in sums.items()}
    result["comparison"] = comparison
    return result


def _graph_residuals(block, batch, shape, successor, sites, buffers):
    result = {
        "block": block,
        "batch": batch,
        "successor": successor,
        "sites": sites,
        "reference": "binary32_round_to_nearest_ties_even",
        "comparison": None,
    }
    if any(values is None for values in buffers.values()):
        return result

    _, length, width = shape
    size = length * width
    start = batch * size
    counts = dict(
        same_both_match=0,
        different_both_match=0,
        reference_only=0,
        feed_input_only=0,
        neither_other_skip_possible=0,
        no_finite_skip=0,
        first_sum_overflow=0,
    )
    first = {}
    differences = zero_signs = 0
    zero = dict(reference_words=0, feed_input_words=0, shared_matches=0, reference_disagrees=0)
    for i in range(start, start + size):
        x = buffers["block_input"][i]
        attention = buffers["projected_attention"][i]
        bound = buffers["feed_bound_input"][i]
        feed = buffers["feed_output"][i]
        actual = buffers["successor_bound_input"][i]
        ref = _add_rne(x, attention)
        via_bound = _add_rne(bound, feed)
        # A zero at the feed binding alone says nothing about the bypass.
        # Use that same signed word for the hypothetical second addition.
        zero["reference_words"] += (ref & 0x7FFFFFFF) == 0
        if (bound & 0x7FFFFFFF) == 0:
            zero["feed_input_words"] += 1
            if via_bound == actual:
                zero["shared_matches"] += 1
        via_ref = None
        if ref & 0x7FFFFFFF == 0x7F800000:
            kind = "first_sum_overflow"
        else:
            differences += ref != bound
            zero_signs += (ref | bound) == 0x80000000 and ref != bound
            via_ref = _add_rne(ref, feed)
            if via_ref == actual == via_bound:
                kind = "same_both_match" if ref == bound else "different_both_match"
            elif via_ref == actual:
                kind = "reference_only"
            elif via_bound == actual:
                kind = "feed_input_only"
                zero["reference_disagrees"] += (bound & 0x7FFFFFFF) == 0
            elif _finite_skip_possible(feed, actual):
                kind = "neither_other_skip_possible"
            else:
                kind = "no_finite_skip"
        counts[kind] += 1
        if kind != "same_both_match" and kind not in first:
            position, channel = divmod(i - start, width)
            first[kind] = {
                "position": position,
                "channel": channel,
                "pre_input_bits": x,
                "projected_attention_bits": attention,
                "reference_skip_bits": ref,
                "feed_input_bits": bound,
                "feed_output_bits": feed,
                "via_reference_bits": via_ref,
                "via_feed_input_bits": via_bound,
                "successor_input_bits": actual,
            }
    result["comparison"] = {
        "words_checked": size,
        "finite_first_sum_word_differences": differences,
        "signed_zero_only": zero_signs,
        "zero_skip": zero,
        "counts": counts,
        "first_by_kind": first,
    }
    return result


def _difference_kind(left, right, expected, actual):
    if expected & 0x7FFFFFFF == 0x7F800000:
        return "reference_overflow"
    if expected | actual == 0x80000000:
        return "signed_zero_only"
    for x in _flush_choices(left):
        for y in _flush_choices(right):
            if actual in _flush_choices(_add_rne(x, y)):
                return "flush_variant_matches"
    return "other_finite_differences"


def _residual_checks(frames, shape, batch, shared_spans):
    _, length, width = shape
    start = batch * length * width
    end = start + length * width
    data = {f["name"]: f["value_bits"][start:end] for f in frames}
    guards = {f["name"]: f["guard_bits"] for f in frames}
    nonfinite = {
        name: sum((w & 0x7F800000) == 0x7F800000 for w in words) for name, words in data.items()
    }

    def check(left, right, output):
        if any(guards[n] or nonfinite[n] for n in (left, right, output)):
            return None
        counts = dict(
            exact_word_matches=0,
            signed_zero_only=0,
            flush_variant_matches=0,
            reference_overflow=0,
            other_finite_differences=0,
        )
        first = {}
        for i, (x, y, actual) in enumerate(zip(data[left], data[right], data[output])):
            expected = _add_rne(x, y)
            if expected == actual:
                counts["exact_word_matches"] += 1
                continue
            kind = _difference_kind(x, y, expected, actual)
            counts[kind] += 1
            if kind not in first:
                first[kind] = {
                    "position": i // width,
                    "channel": i % width,
                    "left_bits": x,
                    "right_bits": y,
                    "expected_bits": expected,
                    "actual_bits": actual,
                }
        return {"operands": [left, right], "counts": counts, "first_by_kind": first}

    result = {
        "batch": batch,
        "positions": length,
        "words_per_site": length * width,
        "reference": "binary32_round_to_nearest_ties_even",
        "guards": guards,
        "nonfinite_words": nonfinite,
        "first_add_output": check("block_input", "projected_attention", "first_add_output"),
        # The skip path uses the producer itself, not a reconstructed operand.
        "second_add_output": check("first_add_output", "feed_output", "second_add_output"),
        "copy_word_differences": _copy_differences(data),
    }
    if shared_spans is not None:
        # Raw evidence survives a bad guard. Never infer storage identity from
        # equal values, or treat a repeated read as an independent copy.
        result["binding_checks"] = {}
        for key, (source, bound) in BINDINGS.items():
            first = None
            for i, (x, y) in enumerate(zip(data[source], data[bound])):
                if x != y:
                    first = dict(position=i // width, channel=i % width, source_bits=x, bound_bits=y)
                    break
            result["binding_checks"][key] = {
                "shared_value_span": shared_spans[key],
                "first_word_difference": first,
                "guard_bits_differ": guards[source] != guards[bound],
            }
    return result


def _copy_differences(data):
    def compare(left, right):
        if left not in data or right not in data:
            return None
        return sum(x != y for x, y in zip(data[left], data[right]))

    return {key: compare(*pair) for key, pair in BINDINGS.items()}


def summarize(
    payload,
    *,
    block=None,
    batch=0,
    position=0,
    compare_feed_channels_at=None,
    head_position_spans_at=None,
    head_layer_norm_epsilon=None,
    head_input_rms=False,
    check_residual_adds=False,
    check_attention_values=False,
    check_graph_copies=False,
    check_graph_residuals=False,
    residual_contrasts=False,
    skip_constraints=False,
    paired_input_scales=None,
):
    require(
        type(payload) is dict and payload.get("schema") in (EDGES, ACCEPTED_EDGES, GRAPH),
        "expected captured residual edges or graph values, not an outcome or training report",
    )
    require(
        payload.get("diagnostic_only") is True
        and payload.get("release_ready") is False
        and payload.get("value_encoding") == "f32_raw_u32_bits",
        "unsupported diagnostic encoding or status",
    )
    require(
        all(counter(payload.get(k)) for k in ("submitted_forward", "parameter_revision")),
        "expected decimal u64 forward and revision counters",
    )
    require(block is None or word(block), "invalid block index")
    require(type(head_input_rms) is bool, "head_input_rms must be boolean")
    require(type(check_residual_adds) is bool, "check_residual_adds must be boolean")
    require(type(check_attention_values) is bool, "check_attention_values must be boolean")
    require(type(check_graph_copies) is bool, "check_graph_copies must be boolean")
    require(type(check_graph_residuals) is bool, "check_graph_residuals must be boolean")
    require(type(residual_contrasts) is bool, "residual_contrasts must be boolean")
    require(type(skip_constraints) is bool, "skip_constraints must be boolean")
    raw = {}
    sites = dict.fromkeys(SITES)
    extra = {}
    if "shared_value_spans" in payload:
        spans = payload["shared_value_spans"]
        require(
            payload["schema"] in (EDGES, ACCEPTED_EDGES)
            and type(spans) is dict
            and spans.keys() == BINDINGS.keys()
            and all(type(v) is bool for v in spans.values()),
            "invalid residual shared value spans",
        )
        extra["shared_value_spans"] = dict(spans)
    if payload["schema"] == ACCEPTED_EDGES:
        ce = payload.get("accepted_ce_f32_bits")
        require(word(ce) and 0 <= f32_from_bits(ce) < math.inf, "invalid accepted loss")
        extra["accepted_ce_f32_bits"] = ce
    else:
        require("accepted_ce_f32_bits" not in payload, "unexpected post-acceptance loss")
        require("selected_update" not in payload, "unexpected post-acceptance update")

    def capture(name, shape, data, scope, guards):
        require(type(guards) is list and guards and all(map(word, guards)), "invalid guard words")
        raw[name] = row_slice(shape, data, batch, position)
        sites[name] = describe(raw[name], scope, guards)

    if payload["schema"] in (EDGES, ACCEPTED_EDGES):
        require(
            compare_feed_channels_at is None
            and head_position_spans_at is None
            and head_layer_norm_epsilon is None
            and not check_graph_copies
            and not check_graph_residuals
            and not check_attention_values,
            "residual edges do not contain stage or parameter values",
        )
        actual = payload.get("block")
        require(word(actual) and (block is None or actual == block), "wrong block in edge capture")
        block = actual
        require(
            payload.get("successor") in ("head", "next_block_pre"), "unknown residual successor"
        )
        frames = payload.get("sites")
        require(
            type(frames) is list
            and len(frames) == len(SITES)
            and all(type(f) is dict and f.get("name") == n for f, n in zip(frames, SITES)),
            "missing or reordered edge",
        )
        shape = payload.get("shape")
        validate_shape(shape)
        size = 4 * len(SITES) * (math.prod(shape) + 1)
        require(
            word(payload.get("captured_bytes"))
            and payload["captured_bytes"] == size <= MAX_EDGE_BYTES,
            "inconsistent raw edge byte budget",
        )
        for name, frame in zip(SITES, frames):
            capture(name, shape, frame.get("value_bits"), "site", [frame.get("guard_bits")])
        if residual_contrasts or skip_constraints:
            buffers = {f["name"]: _edge_binding(f, shape, batch)[1] for f in frames}
        if check_residual_adds:
            extra["residual_checks"] = _residual_checks(
                frames, shape, batch, extra.get("shared_value_spans")
            )
        if head_input_rms or paired_input_scales is not None:
            require(payload["successor"] == "head", "these edges do not contain the head input")
            head = _edge_binding(frames[-1], shape, batch)
            if paired_input_scales is not None:
                feed = _edge_binding(frames[SITES.index("feed_bound_input")], shape, batch)
    else:
        require(not check_residual_adds, "residual adds require a residual edge capture")
        block = 0 if block is None else block
        graphs = payload.get("graphs")
        require(type(graphs) is list and all(type(g) is dict for g in graphs), "invalid graph list")
        match = [g for g in graphs if g.get("name") == f"block.{block}.feed_forward"]
        require(
            len(match) == 1 and type(match[0].get("diagnostic")) is dict,
            "expected one matching feed graph",
        )
        graph = match[0]["diagnostic"]
        shapes, activations = graph.get("activation_shapes"), graph.get("activation_bits")
        require(
            type(shapes) is list
            and type(activations) is list
            and len(shapes) == len(activations) > 0,
            "missing feed graph activations",
        )
        shape = shapes[0]
        validate_shape(shape)
        flags = graph.get("forward_flags")
        require(type(flags) is list and len(flags) == len(shapes) + 3, "invalid feed graph guards")
        capture(
            "feed_bound_input",
            shape,
            activations[0],
            "whole_feed_graph",
            [*flags, graph.get("prediction_flags")],
        )
        if compare_feed_channels_at is not None:
            extra["feed_channel_comparison"] = _compare_feed_channels(
                payload,
                match[0],
                compare_feed_channels_at,
                batch,
                sites["feed_bound_input"]["guards"],
            )
        if head_position_spans_at is not None:
            extra["head_position_spans"] = _head_position_spans(
                payload, head_position_spans_at, batch, shape
            )
        if head_layer_norm_epsilon is not None:
            extra["head_layer_norm"] = _head_layer_norm(
                payload, batch, position, shape, head_layer_norm_epsilon
            )
        if check_attention_values:
            extra["attention_values"] = _attention_values(payload, block, batch, shape)
        if check_graph_copies:
            extra["graph_copies"] = _graph_copies(payload, batch, shape)
        if check_graph_residuals or residual_contrasts or skip_constraints:
            successor, endpoints, buffers = _graph_residual_endpoints(payload, block, batch, shape)
        if check_graph_residuals:
            extra["graph_residuals"] = _graph_residuals(
                block, batch, shape, successor, endpoints, buffers
            )
        if head_input_rms or paired_input_scales is not None:
            head = _graph_activation(payload, "head", 0, batch, shape)
        if paired_input_scales is not None:
            # Rust serializes each block's feed last, then the terminal head.
            require(
                len(graphs) >= 2 and graphs[-2] is match[0] and graphs[-1].get("name") == "head",
                "expected the terminal feed graph immediately before the head",
            )
            require(
                all(counter(graph.get(k)) for k in ("submitted_forward", "parameter_revision")),
                "missing feed graph counters",
            )
            feed = _batch_evidence(
                shape,
                batch,
                activations[0],
                sites["feed_bound_input"]["guards"],
                "whole_feed_graph",
                activation_index=0,
                graph_submitted_forward=graph["submitted_forward"],
                graph_parameter_revision=graph["parameter_revision"],
            )

    if residual_contrasts:
        extra["residual_contrasts"] = _residual_contrasts(buffers, shape, batch, position)
    if skip_constraints:
        extra["skip_constraints"] = _skip_constraints(buffers, shape, batch, position)
    if head_input_rms:
        extra["head_input_rms"] = _with_centered_rms(*head)
    if paired_input_scales is not None:
        extra["paired_input_scales"] = _paired_input_scales(feed, head, paired_input_scales)

    return {
        "schema": "spiraltorch.byte_residual_row_summary.v1",
        "source_schema": payload["schema"],
        "diagnostic_only": True,
        "release_ready": False,
        "block": block,
        "batch": batch,
        "position": position,
        "shape": shape,
        "submitted_forward": payload["submitted_forward"],
        "parameter_revision": payload["parameter_revision"],
        "sites": sites,
        "copy_word_differences": _copy_differences(raw),
        **extra,
    }


def read_bytes(path, expected, limit):
    require(type(limit) is int and limit > 0, "invalid byte limit")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    require(0 < len(raw) <= limit, f"empty diagnostic or input exceeds {limit} bytes")
    digest = hashlib.sha256(raw).hexdigest()
    require(expected is None or digest == expected, "input SHA-256 mismatch")
    return digest, raw


def decode_payload(raw):
    def fields(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON field")
        return obj

    def invalid(constant):
        raise ValueError("nonfinite JSON literal: " + constant)

    def finite(token):
        value = float(token)
        require(math.isfinite(value), "nonfinite JSON number")
        if value == 0 and any(c in "123456789" for c in token.lower().partition("e")[0]):
            raise ValueError("nonzero JSON number underflows float64")
        return value

    return json.loads(
        raw, object_pairs_hook=fields, parse_constant=invalid, parse_float=finite,
        parse_int=lambda token: -0.0 if token == "-0" else int(token),
    )


def read_payload(path, expected=None):
    digest, raw = read_bytes(path, expected, MAX_INPUT)
    return digest, decode_payload(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "--block", type=int, help="defaults to the captured block, or 0 in a graph capture"
    )
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--position", type=int, default=0)
    parser.add_argument(
        "--check-graph-copies",
        action="store_true",
        help="check pre-to-QKV and shared geometry input copies across all blocks of --batch",
    )
    parser.add_argument(
        "--residual-contrasts",
        action="store_true",
        help="compare skips at the selected row, with and without a common channel shift",
    )
    parser.add_argument(
        "--skip-constraints",
        action="store_true",
        help="test whether the selected row requires, permits or excludes a zero bypass",
    )
    parser.add_argument(
        "--check-graph-residuals",
        action="store_true",
        help="compare hypothetical skips against the successor's input (full graph only)",
    )
    parser.add_argument(
        "--check-attention-values",
        action="store_true",
        help="compare the output projection input to the causal prefix of V (graph captures only)",
    )
    parser.add_argument(
        "--compare-feed-channels",
        type=int,
        nargs=2,
        metavar=("ACTIVATION", "PARAMETER"),
        help="compare every position of --batch to one channel vector in the same saved feed graph",
    )
    parser.add_argument(
        "--head-position-spans",
        type=int,
        metavar="ACTIVATION",
        help="read each head channel's range over every position of --batch (0 is the head input)",
    )
    parser.add_argument(
        "--head-layer-norm",
        type=float,
        metavar="EPS",
        help="assume LayerNorm then Linear; check every aligned row and compare --position "
        "to all normalized inputs in --batch (reference only, not kernel equivalence)",
    )
    parser.add_argument(
        "--head-input-rms",
        action="store_true",
        help="report the smallest and largest centered row RMS at the head input in --batch",
    )
    parser.add_argument(
        "--check-residual-adds",
        action="store_true",
        help="check residual sums and bindings over --batch; shared spans are not independent copies",
    )
    parser.add_argument(
        "--paired-input-scales",
        type=float,
        nargs=2,
        metavar=("FEED_EPS", "HEAD_EPS"),
        help="minimize the same-position product of final feed and head normalization denominators",
    )
    parser.add_argument("--expect-sha256", help="optional digest of the exact input bytes")
    args = parser.parse_args()
    try:
        digest, payload = read_payload(args.input, args.expect_sha256)
        out = summarize(
            payload,
            block=args.block,
            batch=args.batch,
            position=args.position,
            compare_feed_channels_at=args.compare_feed_channels,
            head_position_spans_at=args.head_position_spans,
            head_layer_norm_epsilon=args.head_layer_norm,
            head_input_rms=args.head_input_rms,
            check_residual_adds=args.check_residual_adds,
            check_attention_values=args.check_attention_values,
            check_graph_copies=args.check_graph_copies,
            check_graph_residuals=args.check_graph_residuals,
            residual_contrasts=args.residual_contrasts,
            skip_constraints=args.skip_constraints,
            paired_input_scales=args.paired_input_scales,
        )
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(2, f"invalid diagnostic: {error}\n")
    out["input_sha256"] = digest
    print(json.dumps(out, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
