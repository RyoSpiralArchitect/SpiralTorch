"""Route a fixed two-slot decoder between first-position and even-token reads."""

import argparse
from array import array
import itertools
import json
import math
from pathlib import Path
import runpy

# Also usable with python -I and the extension installed outside the source tree.
fixture = runpy.run_path(str(Path(__file__).with_name("metric_policy_selector.py")))
error = fixture["error"]
predictions = fixture["predictions"]


def plan(archive, mask_cues=False):
    p = fixture["plan"](archive)
    train, test = [], []
    for a, b in itertools.permutations(range(6), 2):
        if a % 2 == b % 2:
            continue
        split = test if a // 2 == b // 2 else train
        split.extend([[a, b, 6, a], [a, b, 7, b if a % 2 else a]])
    # Neither projection initially sees the cue (token axes 12 and 13).
    position = [0.0] * 19
    position[15], position[17] = 0.5, 0.35
    token = [0.0] * 19
    for i in range(6):
        token[1 + 2 * i] = 0.9 if i % 2 else 0.15
    result = dict(
        config=p["config"],
        sha256=p["sha256"],
        position=position,
        token=token,
        radius=0.9,
        raw_gain=0.0,
        decay=0.5,
        steps=16,
        min_margin=0.1,
        tolerance=fixture["TOL"],
        # Both chart rates, intercept rate, slope rate. Gains and curvature fixed.
        rates=dict(
            offset=[0, 1, 0],
            energy=[0, 1, 1],
            signed=[0, 1, 1],
            charts=[1 / 256, 0, 0],
            joint=[1 / 256, 1, 1],
        ),
        windows=[x for row in train for x in row],
        labels=[x for row in train for x in [-100, -100, -100, row[-1]]],
        prompts=[row[:3] for row in test],
        answers=[row[-1] for row in test],
    )
    if mask_cues:
        result["masked_tokens"] = [6, 7]
        result["rates"] = {k: result["rates"][k] for k in ("charts", "joint")}
    return result


def native(p, archive):
    import spiraltorch as st

    model = st.NativeCausalLm.from_gpt2(
        json.dumps(p["config"]), st.SafeTensorArchive.from_bytes(archive)
    )

    def factor(source, distance=None, chart_key="shared"):
        if distance is None:
            return model.metric_encoder(
                0, 1, p[source], [p["raw_gain"]], curvature=-1, radius=p["radius"]
            ).with_chart_source(source)
        name, gain = distance
        return (
            model.metric_encoder(
                0, p.get("dimension", 2), p[chart_key], [gain],
                curvature=-1, radius=p["radius"]
            )
            .with_chart_source("token")
            .with_masked_chart_tokens(p["masked_tokens"])
            .with_product_metric(name)
        )

    batch = len(p["windows"]) // 4
    ids = list(itertools.chain.from_iterable(p["prompts"]))
    shape = [len(p["prompts"]), 3]
    results = {}
    for mode, (chart, offset, slope) in p["rates"].items():
        energy = mode == "energy"
        factory = model.query_energy if energy else model.query_geometry
        gate = factory(
            0,
            [0.0] * (2 if energy else 1 + p["config"]["n_embd"]),
            curvature=-1,
            radius=p["radius"],
            raw_gain=p["raw_gain"],
            decay=p["decay"],
        )
        distances = p.get("distances", {}).get(mode)
        a_spec, b_spec = distances or (None, None)
        left = factor("position", a_spec).with_query_policy(gate)
        plane = p.get("planes", {}).get(mode)
        rotation = p.get("tangent", {}).get(mode)
        ray = p.get("rays", {}).get(mode)
        rays, passes = [], []
        slopes, limits = [], []
        right = factor("token", b_spec, plane["map"] if plane else "shared")
        if plane:
            i, j = p["axes"]
            right = right.rotated_projective_plane(i, j, plane["angle"])
            initial = right
            angular = []
        masked = p.get("masked_tokens", [])
        if masked and not distances:
            right = right.with_masked_chart_tokens(masked)
        cue_gradients = []
        trace = []
        trial = p.get("probes", {}).get(mode)
        adaptive = p.get("adaptive", {}).get(mode)
        search = p.get("search", {}).get(mode)
        select_steps = p.get("metric_search", {}).get(mode, 0)
        decisions = []
        right_metric = right.product_metric if select_steps else None
        race_steps = p.get("metric_races", {}).get(mode, 0)
        horizon = race_steps or p.get("metric_fits", {}).get(mode, 0)
        limit = p.get("update_limits", {}).get(mode, p["steps"])
        budget = p.get("policy_budgets", {}).get(mode, 0)
        if budget:
            proposal = left.product(right).budget_metric_policy(
                p["windows"], [batch, 4], 1, budget, intercept_rate=offset,
                slope_rate=slope, labels=p["labels"],
            )
            decision = proposal.search
            if decision.metrics != p["metrics"] or decision.target_tokens != batch:
                raise ValueError("unexpected budget candidates or target count")
            left, right = proposal.left, proposal.right
            i = decision.selected
            right_metric = decision.metrics[i]
            start = sum(n + 1 for n in decision.updates[:i])
            trace.extend(decision.trace[start:start + decision.updates[i]])
            trace.extend(proposal.continuation)
            limit = 0  # Rust already continued training the winner.
        elif horizon:
            pair = left.product(right)
            run = pair.race_metric_policy if race_steps else pair.fit_metric_policy
            fit = run(
                p["windows"], [batch, 4], 1, horizon, intercept_rate=offset,
                slope_rate=slope, labels=p["labels"],
            )
            updates = fit.updates if race_steps else [fit.steps] * len(fit.metrics)
            if fit.metrics != p["metrics"] or updates[fit.selected] != horizon or fit.target_tokens != batch:
                raise ValueError("unexpected policy fit plan")
            if race_steps:
                # Count discarded updates too. Never repeat the winner's steps.
                limit -= fit.backward_passes - horizon
                if limit < horizon:
                    raise ValueError("policy race exceeded update budget")
            left, right = fit.left, fit.right
            right_metric = fit.metrics[fit.selected]
            start = sum(n + 1 for n in updates[:fit.selected])
            trace.extend(fit.trace[start:start + horizon])
        selected = []
        attempts = []
        spent = False
        for step in range(horizon + 1, limit + 1):
            if trial and step == trial["step"]:
                probe = left.product(right).probe_projective_plane(
                    p["windows"], [batch, 4], 1, *trial["axes"], trial["radius"],
                    labels=p["labels"],
                )
                if trial["apply"]:
                    right = probe.encoder
            pair = left.product(right)
            if step <= select_steps:
                a, b, choice = pair.select_metric_gradients(
                    p["windows"], [batch, 4], 1, labels=p["labels"]
                )
                keys, losses = choice.metrics, choice.losses
                if keys[0] != right_metric or choice.target_tokens != batch:
                    raise ValueError("unexpected incumbent or target count")
                right_metric = keys[choice.selected]
                right = choice.encoder
                decisions.extend([
                    p["metrics"].index(right_metric), choice.forward_passes,
                    *(losses[keys.index(name)] for name in p["metrics"]),
                ])
            elif ray:
                # All arms evaluate the policy derivative AFTER the chart update.
                args = (p["windows"], [batch, 4])
                if ray["search"]:
                    a, b, result = pair.search_projective_tangent(
                        *args, 1, ray["radius"], labels=p["labels"]
                    )
                    right = result.encoder
                    lengths, losses = result.lengths, result.losses
                    index, norm = result.selected, result.gradient_norm
                    passes.extend([result.forward_passes, result.backward_passes])
                else:
                    _, origin = pair.loss_gradients(*args, labels=p["labels"])
                    norm = math.hypot(*origin.projective_tangent_gradients())
                    right = origin.sgd_projective_tangent(plane["rate"], ray["radius"])
                    a, b = left.product(right).loss_gradients(*args, labels=p["labels"])
                    index = 1
                    lengths = [0, min(ray["radius"], plane["rate"] * norm)]
                    losses = [origin.loss, b.loss]
                pad = [0] * (3 - len(lengths))
                rays.extend([len(lengths), index, norm, *lengths, *pad, *losses, *pad])
                slopes.extend(b.projective_tangent_gradients())
            elif search is not None and step == 1:
                args = (p["windows"], [batch, 4], 1)
                if search:
                    a, b, choice = pair.select_projective_gradients(
                        *args, p["trial_radius"], search, labels=p["labels"]
                    )
                    i, j = choice.axes
                    selected = [i, j, choice.candidates, choice.initial_gradient]
                    proposal = choice.probe
                else:
                    a, b, proposal = pair.adaptive_projective_gradients(
                        *args, i, j, p["trial_radius"], labels=p["labels"]
                    )
                    selected = [i, j, 1, 0]
                selected.extend(
                    [0] * 5 if proposal is None
                    else [proposal.target_tokens, *proposal.losses, proposal.angle]
                )
            elif adaptive and not spent:
                a, b, proposal = pair.adaptive_projective_gradients(
                    p["windows"], [batch, 4], 1, *p["axes"], adaptive, labels=p["labels"]
                )
                spent = p.get("once", False) and proposal is not None
            else:
                a, b = pair.loss_gradients(p["windows"], [batch, 4], labels=p["labels"])
                proposal = None
            if adaptive:
                attempts.extend(
                    [0] * 5 if proposal is None
                    else [proposal.target_tokens, *proposal.losses, proposal.angle]
                )
            if a.target_tokens != batch or b.target_tokens != batch or a.loss != b.loss:
                raise ValueError("expected one joint objective, one target per prompt")
            trace.append(a.loss)
            if masked and not distances:
                # The two cue axes follow the intercept and 12 value axes.
                cue_gradients.extend(b.gradients[13:15])
            if plane:
                angular.append(b.projective_plane_gradient(i, j))
                left = a.sgd_policy(offset, slope)
                if rotation:
                    slopes.extend(b.projective_tangent_gradients())
                if ray:
                    continue
                if rotation and rotation["joint"]:
                    limit = rotation["limit"]
                    if rotation["cap_from"]:
                        control = results[rotation["cap_from"]]["angular"][step - 1]
                        limit = min(limit, abs(control * plane["rate"]))
                    limits.append(limit)
                    right = b.sgd_projective_tangent(
                        plane["rate"] if limit else 0, limit or rotation["limit"]
                    )
                else:
                    right = b.sgd_projective_plane(i, j, plane["rate"])
            elif chart:
                if slope != offset:
                    raise ValueError("joint update needs equal gate rates")
                left = a.sgd_joint(chart, 0, 0, slope)
                right = b.sgd(chart, 0, 0)
            else:
                left = a.sgd_policy(offset, slope)
        pair = left.product(right)
        if right.masked_chart_tokens != masked:
            raise ValueError("chart token mask changed during training")
        z, mix = pair.forward(ids, shape)
        cached, branches = [], []
        for first, second in zip(p["prompts"][::2], p["prompts"][1::2], strict=True):
            prefix = pair.prefill(first[:2])
            for prompt in [first, second]:
                tail = prefix.with_suffix(prompt[2:])
                cached.extend(tail.next_logits())
                branches.extend(tail.last_weights)
        results[mode] = dict(
            trace=trace,
            params=left.policy_parameters,
            logits=z,
            mix=mix,
            cached=cached,
            branches=branches,
            coords=right.coordinates(ids, shape),
            reset=left.with_query_policy(gate).product(right).forward(ids, shape)[0],
        )
        if selected:
            results[mode]["selected"] = selected
        if decisions:
            results[mode]["decisions"] = decisions
        if budget:
            results[mode]["allocation"] = [
                decision.selected, proposal.forward_passes, proposal.backward_passes,
                int(proposal.reused_endpoint), *decision.updates, *proposal.horizons,
                *decision.trace, *proposal.continuation,
            ]
        if race_steps:
            results[mode]["race"] = [
                fit.selected, fit.forward_passes, fit.backward_passes, *fit.updates, *fit.trace,
            ]
        elif horizon:
            results[mode]["fit"] = [
                fit.selected, fit.forward_passes, fit.backward_passes, *fit.losses, *fit.trace,
            ]
        if ray:
            results[mode].update(rays=rays, slopes=slopes)
            if ray["search"]:
                results[mode]["passes"] = passes
        if rotation:
            results[mode]["slopes"] = slopes
            if limits:
                results[mode]["limits"] = limits
        if adaptive:
            results[mode]["attempts"] = attempts
        if trial:
            results[mode]["probe"] = [
                *probe.losses, probe.angle, probe.angular_curvature, probe.target_tokens,
            ]
        if distances:
            if plane:
                results[mode].update(
                    angular=angular,
                    initial=initial.parameters,
                    unrotated=left.product(initial).forward(ids, shape)[0],
                )
            if mode == "signed" and "regrouped" in p:
                # Same learned policy, different pairing of real coordinates.
                frozen = factory(
                    0, left.policy_parameters, curvature=-1, radius=p["radius"],
                    raw_gain=p["raw_gain"], decay=p["decay"],
                )
                x = factor("position", a_spec, "regrouped").with_query_policy(frozen)
                y = factor("token", b_spec, "regrouped")
                rz, rw = x.product(y).forward(ids, shape)
                results[mode].update(regrouped=rz, regrouped_mix=rw)
            expected = distances if right_metric is None else (a_spec, (right_metric, b_spec[1]))
            for encoder, (name, gain) in zip((left, right), expected, strict=True):
                if (
                    encoder.product_metric != name
                    or encoder.masked_chart_tokens != masked
                    or encoder.raw_gain != [gain]
                ):
                    raise ValueError("distance, gain or chart visibility changed")
            results[mode].update(
                left=left.parameters,
                right=right.parameters,
                left_coords=left.coordinates(ids, shape),
            )
        else:
            results[mode].update(position=left.parameters, token=right.parameters)
            if masked:
                results[mode]["cue_gradients"] = cue_gradients
    return results


def score(p, mode, r):
    n = len(p["answers"])
    if (
        len(r["mix"]) != 6 * n
        or len(r["coords"]) != 3 * n
        or len(r["trace"]) != p["steps"]
    ):
        raise ValueError("unexpected observations")
    read = [x for i, x in enumerate(r["mix"]) if i % 6 >= 4]
    delta = max(error(r["logits"], r["cached"]), error(read, r["branches"]))
    stats = predictions(p, r["logits"])
    reset = predictions(p, r["reset"])
    # Rust receives f32. Compare to the values it actually starts with;
    # even a single changed f32 in a frozen chart must fail this check.
    drift = [
        error(array("f", p[key]).tolist(), r[key]) for key in ("position", "token")
    ]
    cue = error(r["coords"][2::6], r["coords"][5::6])
    tol = p["tolerance"]
    passed = delta <= tol and all(bool(d) == bool(p["rates"][mode][0]) for d in drift)
    if mode in ("offset", "energy", "signed"):
        passed &= cue <= tol and reset["cue_delta"] <= tol and reset["correct"] <= 9
        if mode == "signed":
            passed &= (
                stats["min_margin"] >= p["min_margin"]
                and r["trace"][-1] < r["trace"][0]
            )
        else:
            passed &= stats["cue_delta"] <= tol and stats["correct"] <= 9
    # Without a mask these same two arms can read the cue through the chart.
    if p.get("masked_tokens"):
        passed &= (
            r["cue_gradients"] == [0.0] * (2 * p["steps"])
            and r["token"][13:15] == [0.0, 0.0]
            and cue == 0.0
            and reset["cue_delta"] <= tol
            and reset["correct"] <= 9
        )
        if mode == "charts":
            passed &= (
                not any(r["params"])
                and stats["cue_delta"] <= tol
                and stats["correct"] <= 9
                and r["logits"] == r["reset"]
            )
        elif mode == "joint":
            passed &= (
                stats["min_margin"] >= p["min_margin"]
                and r["trace"][-1] < r["trace"][0]
            )
    return dict(
        **stats,
        reset=reset,
        chart_changes=drift,
        token_cue_delta=cue,
        left_weights=[read[0], read[2]],
        cache_error=delta,
        passed=passed,
    )


def evaluate(p, results):
    scores = {mode: score(p, mode, results[mode]) for mode in p["rates"]}
    return dict(
        scores=scores,
        passed=all(s["passed"] for s in scores.values()),
        observations=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    parser.add_argument(
        "--mask-cues",
        action="store_true",
        help="hide both instructions from the trainable token chart only",
    )
    args = fixture["comparison_args"](parser, __file__)
    archive = fixture["weights"]()
    p = plan(archive, args.mask_cues)
    if args.plan:
        print(json.dumps(p))
        return
    args.compare(
        p, archive, args.wasm, native, evaluate, "metric_product_routing.cjs"
    )


if __name__ == "__main__":
    main()
