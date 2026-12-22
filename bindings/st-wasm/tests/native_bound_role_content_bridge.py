"""Replay and return content-role artifacts and checkpoints through Python."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys
import tempfile

from native_bound_role_bridge import checkpoint, setup

if not __debug__:
    raise RuntimeError("content-role checks require Python assertions; run without -O")

HERE = Path(__file__).resolve().parent


def wire(role):
    payload = role.to_json()
    assert role.artifact_id == "sha256:" + sha256(payload.encode()).hexdigest()
    return dict(payload=payload, id=role.artifact_id)


def step(cursor):
    report = cursor.step()
    return {key: report[key] for key in ("token_id", "logit", "evaluated_tokens")}


def f32_bytes(row):
    return struct.pack(f"<{len(row)}f", *row)


def row_words(data):
    return [word for word, in struct.iter_unpack("<I", data)]


def scored_step(cursor):
    report, row = cursor.step_with_logits()
    data = row.to_f32le_bytes()
    words = row_words(data)
    token = report["token_id"]
    values = struct.unpack(f"<{len(words)}f", data)
    assert token == max(range(len(values)), key=values.__getitem__)
    assert words[token] == row_words(f32_bytes([report["logit"]]))[0]
    return dict(token_id=token, evaluated_tokens=report["evaluated_tokens"], row_words=words)


def companion_witness(role_type, primary, view, spec, case, peer):
    history = spec["prefix"] + spec["suffix"]

    def observe(positions):
        return view.observe_companions(history, positions, key_decision=1, apply_decision=3)

    observed, reverse = observe([1, 3]), observe([3, 1])
    linked = primary.with_companion_link(observed)
    swapped = primary.with_companion_link(reverse)
    assert wire(linked.without_companion_link()) == wire(primary)
    a, b = (history[i] for i in spec["binding"]["positions"])
    rows = []
    for key in (a, b, 4):
        advanced = observed.with_suffix([key, 4])
        plain = primary.role_logits_after(advanced, 2)
        matched = linked.role_logits_after(advanced, 2)
        opposite = swapped.role_logits_after(reverse.with_suffix([key, 4]), 2)
        for i, z in enumerate(plain):
            if key == 4 or i not in (history[1], history[3]):
                assert matched[i] == opposite[i] == z
            else:
                assert (matched[i] - z) * (opposite[i] - z) < 0
        rows.append(dict(key=key, plain=plain, matched=matched, swapped=opposite))
    prepared = observed.prepare_continuation(case["continuation_json"])
    release = '{"hold_steps":1,"fade_steps":2,"final_scale":0.5}'
    live, control = ([s["target_logit"] for s in prepared.score(
        role, role_release_json=release)["steps"]] for role in (linked, primary))
    assert live[:2] == control[:2] and live[2] != control[2]
    cursor = linked.greedy_generator(observed, 3)
    reports = [step(cursor), step(cursor)]
    cut = checkpoint(cursor)
    reports.append(step(cursor))
    artifact = wire(linked) if peer is None else peer["artifact"]
    received = role_type.from_json(artifact["payload"], expected_id=artifact["id"])
    sent = cut if peer is None else peer["checkpoint"]
    replay = received.restore_generator(observed, sent["payload"], expected_id=sent["id"])
    assert checkpoint(replay) == cut and step(replay) == reports[2] and replay.finished
    result = dict(artifact=wire(linked), swapped=wire(swapped), rows=rows, live=live,
                  checkpoint=cut, reports=reports)
    if peer is not None:
        assert result == peer
        for ours, theirs in zip(rows, peer["rows"]):
            for name in ("plain", "matched", "swapped"):
                assert f32_bytes(ours[name]) == f32_bytes(theirs[name])
    return result


def matched_witness(role_type, scheduled, view, spec, peer):
    history=spec["prefix"]+spec["suffix"]
    a,b=[history[i] for i in spec["binding"]["positions"]]
    linked=scheduled.with_companion_link(view.observe_companions(history,[1,3],key_decision=1,apply_decision=3))
    x,y=(history+[k] for k in [4,6])
    low,high=(view.with_suffix([ids[-1]]).observe_companions(ids,[1,3],key_decision=1,apply_decision=3) for ids in (x,y))
    pair=linked.prepare_matched_contrast(low,high,x,y,low_target=a,high_target=b)
    origin=linked.with_prefix_rotation(low,high)
    zero,none=pair.propose(origin.with_prefix_rotation_mode("static"),mix=1.,max_distance=1/64)
    assert none is None and zero["status"]=="no_active_gradient"
    match=dict(preparation=pair.preparation_id,zero=zero,trials=[])
    for alpha in [0,0.5]:
        r,n=pair.propose(origin,mix=alpha,max_distance=1/64)
        assert r["before"]==pair.score(origin,mix=alpha) and r["before"]["interaction"]==0
        assert r["interaction_gradient_l2"]>0 and (n is not None)==(r["status"]=="accepted")
        if alpha==0: assert n is not None
        result=None
        if n is not None:
            assert r["trial"]==pair.score(n,mix=alpha) and n.without_prefix_rotation().artifact_id==linked.artifact_id
            cur=n.greedy_generator(low,2);step(cur)
            result=dict(role=wire(n),cut=checkpoint(cur),next=step(cur))
        match["trials"].append(dict(report=r,result=result))
    if "match_contract" in peer or "match" in peer:
        assert peer["match_contract"]=="spiraltorch.matched_prefix_bridge.v1" and match==peer["match"]
        for item in peer["match"]["trials"]:
            if item["result"] is not None:
                w=item["result"];r=role_type.from_json(w["role"]["payload"],expected_id=w["role"]["id"])
                assert step(r.restore_generator(low,w["cut"]["payload"],expected_id=w["cut"]["id"]))==w["next"]
    carrier = {}
    for mode in ("muted", "route_odd", "route_even"):
        wide = origin.with_prefix_cue_carrier(mode)
        assert wide.without_prefix_cue_carrier().artifact_id == origin.artifact_id
        report, candidate = pair.propose(wide, mix=0.5, max_distance=1/64)
        assert candidate is not None and report["trial"] == pair.score(candidate, mix=0.5)
        cursor = candidate.greedy_generator(low, 2)
        step(cursor)
        cut = checkpoint(cursor)
        carrier[mode] = dict(role=wire(candidate), cut=cut, next=step(cursor),
                             muted=candidate.with_prefix_cue_carrier("muted").artifact_id,
                             features=list(wide.prefix_rotation_observation(low)[2]))
    if "cue_carrier" in peer or "cue_carrier_contract" in peer:
        assert peer["cue_carrier_contract"] == "spiraltorch.prefix_cue_carrier_bridge.v1"
        assert carrier == peer["cue_carrier"]
        for item in peer["cue_carrier"].values():
            role = role_type.from_json(item["role"]["payload"], expected_id=item["role"]["id"])
            resumed = role.restore_generator(low, item["cut"]["payload"], expected_id=item["cut"]["id"])
            assert step(resumed) == item["next"]
    def prepared(key):
        return low.prepare_continuation(json.dumps({"targets": [{"token_id": key}, {"token_id": 1}]}))

    training, other = prepared(a), prepared(b)
    query = json.dumps(dict(decision=2, sharpness=4, basis="angular", scope="selected"))
    release = '{"hold_steps":1,"fade_steps":3,"final_scale":0}'
    base = origin.with_prefix_cue_carrier("route_even")
    fit = base.with_decision_landmarks([training, other], query)
    report, updated = training.propose_decision_landmark_step(fit, 2, max_distance=0.25, role_release_json=release)
    assert updated is not None and report["trial"]["nll"] < report["before"]["nll"]
    assert report["trial"] == training.score_decision(updated, 2, role_release_json=release)
    def raw(role, n):
        return training.decision_logits(role, n, role_release_json=release)

    assert f32_bytes(raw(updated, 1)) == f32_bytes(raw(base, 1))
    assert f32_bytes(raw(updated, 2)) != f32_bytes(raw(base, 2))
    assert updated.without_decision_landmarks().artifact_id == base.artifact_id
    assert f32_bytes(raw(updated.with_decision_landmark_policy("angular", "muted"), 2)) == f32_bytes(raw(base, 2))
    # Match the trained release and the actual generated prefix, not the anchor label.
    # Only two decisions fit here. Encode the first two scales of the four-step fade.
    prefix_release = dict(hold_steps=1, fade_steps=1, final_scale=2 / 3)
    config = json.dumps(dict(max_new_tokens=2, role_release=prefix_release))
    deployed = updated.generator(low, x, config)
    emitted = deployed.step()
    assert emitted["role_scale"] == 1
    initial = raw(updated, 1)
    assert emitted["token_id"] == max(range(len(initial)), key=initial.__getitem__)
    assert emitted["logit"] == initial[emitted["token_id"]]
    boundary = checkpoint(deployed)
    resumed = updated.restore_generator(low, boundary["payload"], expected_id=boundary["id"], prompt_ids=x)
    decision = resumed.step()
    assert decision == deployed.step()
    teacher = prepared(emitted["token_id"])
    expected = teacher.decision_logits(updated, 2, role_release_json=release)
    served = teacher.decision_logits(updated, 2, role_release_json=json.dumps(prefix_release))
    assert f32_bytes(served) == f32_bytes(expected)
    assert decision["role_scale"] == report["trial"]["role_scale"]
    assert f32_bytes([decision["role_scale"]]) == f32_bytes([2 / 3])
    assert decision["token_id"] == max(range(len(expected)), key=expected.__getitem__)
    assert decision["logit"] == expected[decision["token_id"]]

    cursor = updated.greedy_generator(low, 2)
    step(cursor)
    cut = checkpoint(cursor)
    landmarks = dict(role=wire(updated), cut=cut, next=step(cursor), first=raw(updated, 1),
                     second=raw(updated, 2), weights=report["trial"]["weights"])
    if "decision_landmarks" in peer or "decision_landmark_contract" in peer:
        assert peer["decision_landmark_contract"] == "spiraltorch.decision_landmark_bridge.v1"
        sent = peer["decision_landmarks"]
        assert landmarks == sent
        received = role_type.from_json(sent["role"]["payload"], expected_id=sent["role"]["id"])
        assert step(received.restore_generator(low, sent["cut"]["payload"], expected_id=sent["cut"]["id"])) == sent["next"]
    def reciprocal(key, target, foil):
        return low.prepare_continuation(json.dumps({"targets": [{"token_id": key}, {"token_id": target, "foil_id": foil}]}))

    left, right = reciprocal(a, 1, 2), reciprocal(b, 2, 1)
    opts = dict(role_release_json=release)
    tied = fit.with_decision_landmark_policy("uniform", "selected")
    _, common = left.propose_decision_landmark_step(tied, 2, max_distance=0.25, **opts)
    assert common is not None
    no_grad, nil = left.propose_centered_decision_pair(right, common, 2, mix=1, max_distance=1/64, **opts)
    assert nil is None and no_grad["gradient_l2"] == 0
    split = common.with_centered_decision_residual()
    anchor_score = left.score_centered_decision_pair(right, split, 2, mix=0.5, **opts)
    follow, learned = left.propose_centered_decision_pair(right, split, 2, mix=0, max_distance=1/64, **opts)
    assert learned is not None and follow["trial"]["mean_nll"] < follow["before"]["mean_nll"]
    assert learned.without_centered_decision_residual().to_json() == common.to_json()
    assert raw(learned, 1) == raw(common, 1)
    assert raw(learned.with_centered_decision_policy("muted"), 2) == raw(common, 2)
    c = learned.greedy_generator(low, 2)
    step(c)
    cut = checkpoint(c)
    centered = dict(role=wire(learned), common=common.artifact_id, pair=anchor_score, cut=cut, next=step(c), second=raw(learned, 2))
    if "centered_decision" in peer or "centered_contract" in peer:
        assert peer["centered_contract"] == "spiraltorch.centered_pair_bridge.v1"
        sent = peer["centered_decision"]
        assert sent == centered
        rec = role_type.from_json(sent["role"]["payload"], expected_id=sent["role"]["id"])
        assert step(rec.restore_generator(low, sent["cut"]["payload"], expected_id=sent["cut"]["id"])) == sent["next"]
    forms = list(dict.fromkeys([a, b, 0, 1, 2, 3]))[:4]
    zero = updated.with_source_plane()
    assert f32_bytes(raw(zero, 1)) == f32_bytes(raw(updated, 1))
    report, learned = training.propose_source_plane_step(zero, forms, max_distance=1/64, **opts)
    assert learned is not None and report["status"] == "accepted"
    for obj in ("full", "membership", "conditional"):
        s = training.score_source_plane(learned, forms, objective=obj, **opts)
        assert abs(s["membership_nll"] + s["conditional_nll"] - s["full_nll"]) < 1e-12
    assert learned.without_source_plane().to_json() == updated.to_json()
    assert f32_bytes(raw(learned, 1)) != f32_bytes(raw(updated, 1))
    assert f32_bytes(raw(learned.with_source_plane_policy("muted"), 1)) == f32_bytes(raw(updated, 1))
    assert f32_bytes(raw(learned, 2)) == f32_bytes(raw(updated, 2))
    for invalid in (False, "0", float("nan"), 0.501, 0.5000000000000001):
        try:
            learned.with_source_plane_turn(invalid)
        except (TypeError, ValueError, RuntimeError):
            pass
        else:
            raise AssertionError("source-plane turn accepted an invalid angle")
    quarter = learned.with_source_plane_turn(0.25)
    common, routed = learned.source_plane_gains
    assert f32_bytes(quarter.source_plane_gains) == f32_bytes([-routed, common])
    assert quarter.with_source_plane_turn(-0.25).to_json() == learned.to_json()
    assert row_words(f32_bytes([-0.0, 0.0])) == [0x80000000, 0]
    rotated = quarter.greedy_generator(low, 2)
    turn = dict(role=wire(quarter), cut=checkpoint(rotated), first=scored_step(rotated),
                after=checkpoint(rotated), second=scored_step(rotated))
    assert turn["first"]["row_words"] == row_words(f32_bytes(raw(quarter, 1)))
    # Match the generated prefix and greedy generator's default (no release).
    next_row = prepared(turn["first"]["token_id"]).decision_logits(quarter, 2)
    assert turn["second"]["row_words"] == row_words(f32_bytes(next_row))
    oblique = learned.with_source_plane_turn(0.1)
    sine, cosine = math.sin(math.tau * 0.1), math.cos(math.tau * 0.1)
    target = (cosine * common - sine * routed, sine * common + cosine * routed)
    assert math.dist(oblique.source_plane_gains, target) <= 2**-22 * math.hypot(common, routed)
    angle = dict(id=oblique.artifact_id, row_words=row_words(f32_bytes(raw(oblique, 1))))
    assert angle["id"] not in (quarter.artifact_id, learned.artifact_id)
    assert scored_step(oblique.greedy_generator(low, 1))["row_words"] == angle["row_words"]
    c = learned.greedy_generator(low, 2)
    cut, first = checkpoint(c), step(c)
    after, following = checkpoint(c), step(c)
    plane = dict(role=wire(learned), prior=updated.artifact_id, first_row=raw(learned, 1),
                 cut=cut, first=first, after=after, next=following,
                 turn=turn, oblique=angle)
    version = "spiraltorch.first_source_plane_bridge.v3"
    if "source_plane" in peer or "source_plane_contract" in peer:
        version = peer["source_plane_contract"]
        assert version in {f"spiraltorch.first_source_plane_bridge.v{i}" for i in (1, 2, 3)}
        x = peer["source_plane"]
        expected_plane = plane.copy()
        if not version.endswith(".v3"):
            del expected_plane["oblique"]
            if version.endswith(".v1"):
                del expected_plane["turn"]
            else:
                expected_plane["turn"] = {k: v for k, v in turn.items() if k != "second"}
        assert x == expected_plane
        # Reply in the peer's format, using only locally computed values.
        plane = expected_plane
        if "turn" in x:
            sent = x["turn"]["role"]
            restored_turn = role_type.from_json(sent["payload"], expected_id=sent["id"])
            state = x["turn"]["cut"]
            replay = restored_turn.restore_generator(low, state["payload"], expected_id=state["id"])
            assert scored_step(replay) == x["turn"]["first"]
            assert checkpoint(replay) == x["turn"]["after"]
            after_turn = x["turn"]["after"]
            resumed = restored_turn.restore_generator(low, after_turn["payload"], expected_id=after_turn["id"])
            assert scored_step(resumed) == turn["second"]
            for boundary in (state, after_turn):
                try:
                    learned.restore_generator(low, boundary["payload"], expected_id=boundary["id"])
                except (ValueError, RuntimeError) as error:
                    assert "artifact differs" in str(error)
                else:
                    raise AssertionError("unrotated artifact accepted a rotated checkpoint")
        rec = role_type.from_json(x["role"]["payload"], expected_id=x["role"]["id"])
        for key, expected in [("cut", "first"), ("after", "next")]:
            assert step(rec.restore_generator(low, x[key]["payload"], expected_id=x[key]["id"])) == x[expected]
    return match, carrier, landmarks, centered, version, plane


def run(st, spec, readout, case, peer):
    role_type = st.NativeCausalLmBoundRoleArtifact
    original = role_type.from_readouts(
        [readout], spec["shared"], spec["role"], spec["gain"], site="normalized",
    )
    full = original.with_content_contrast(case["full_json"])
    suffix = original.with_suffix_readout("position", "continuous")
    spans = suffix.with_suffix_value_spans(0, 6, 2)
    assert spans.artifact_id == suffix.with_suffix_value_spans(0, 6, 2, follow=True).artifact_id
    assert spans.artifact_id != suffix.with_suffix_value_spans(0, 6, 2, follow=False).artifact_id
    keyed = spans.with_span_prefix_keys()
    assert keyed.artifact_id == spans.with_span_prefix_keys(True).artifact_id
    assert keyed.artifact_id != spans.with_span_prefix_keys(False).artifact_id
    axes = original.with_content_contrast(case["axes_json"].encode())
    roles = dict(original=original, full=full, axes=axes)
    artifacts = {key: wire(role) for key, role in roles.items()}
    assert wire(full.with_content_contrast(None)) == artifacts["original"]
    assert artifacts["full"]["id"] != artifacts["axes"]["id"]
    for key in ("full", "axes"):
        payload = json.loads(artifacts[key]["payload"])
        assert payload["schema"] == "spiraltorch.bound_role_artifact.v2"
        assert f'{payload["content_contrast"]["radius_bits"]:016x}' == case["radius_hex"]
    logits = {key: role.role_logits(readout) for key, role in roles.items()}
    a, b = [spec["prefix"][i] for i in spec["binding"]["positions"]]
    origin = logits["original"][a] - logits["original"][b]
    shifts = {key: logits[key][a] - logits[key][b] - origin for key in ("full", "axes")}
    assert shifts["full"] > shifts["axes"] > 0
    cursor = full.greedy_generator(readout, case["max_new_tokens"])
    reports = [step(cursor)]
    cut = checkpoint(cursor)
    reports.extend(step(cursor) for _ in range(case["max_new_tokens"] - 1))
    assert reports[0]["logit"] == logits["full"][reports[0]["token_id"]]
    assert cursor.finished and cursor.finish_reason == "length"

    prepared = readout.prepare_continuation(case["continuation_json"])
    report, candidate = full.propose_continuation_nll_step([prepared], case["nll_plan_json"])
    assert report["status"] == "accepted" and report["active_training_cases"] == 1
    release = json.dumps(json.loads(case["nll_plan_json"])["cases"][0]["role_release"])
    check = report["checks"][0]
    assert check["nll_gain"] > 0
    before = prepared.score(full, role_release_json=release)
    after = prepared.score(candidate, role_release_json=release)
    assert (check["before"], check["trial"]) == (before, after)
    assert before["steps"][-1] == after["steps"][-1]
    first = before["steps"][0]
    assert first["target_logit"] == logits["full"][first["target_id"]]
    training = dict(candidate=wire(candidate), before_nll=before["mean_nll"],
                    after_nll=after["mean_nll"])
    assert training["candidate"]["id"] == report["candidate_artifact_id"]
    assert json.loads(training["candidate"]["payload"])["content_contrast"] == json.loads(
        artifacts["full"]["payload"])["content_contrast"]
    assert peer["training"]["candidate"] == training["candidate"]
    for field in ("before_nll", "after_nll"):
        assert abs(peer["training"][field] - training[field]) <= 2e-12

    assert peer["schema"] == case["schema"] and peer["artifacts"] == artifacts
    assert peer["checkpoint"] == cut and peer["reports"] == reports
    for key, row in logits.items():
        assert f32_bytes(peer["logits"][key]) == f32_bytes(row)
    precision = full.normalized_content_precision_json(readout)
    assert precision == peer["precision_json"]
    swap = readout.reversed_binding()
    reverse = role_type.from_readouts(
        [swap], spec["shared"], spec["role"], spec["gain"], site="normalized",
    ).with_content_contrast(case["full_json"])
    reversal = dict(artifact=wire(reverse), logits=reverse.role_logits(swap),
                    precision_json=reverse.normalized_content_precision_json(swap))
    if "reversal" in peer:
        assert reversal["artifact"] == peer["reversal"]["artifact"]
        assert f32_bytes(reversal["logits"]) == f32_bytes(peer["reversal"]["logits"])
        assert reversal["precision_json"] == peer["reversal"]["precision_json"]
    scoped = full.with_content_output_scope("observed_tokens")
    scoped_logits = scoped.role_logits(readout)
    assert f32_bytes(scoped_logits) == f32_bytes([
        logits["full"][i] if i in (a, b) else z for i, z in enumerate(logits["original"])
    ])
    scoped_cursor = scoped.greedy_generator(readout, case["max_new_tokens"])
    scoped_rows = [step(scoped_cursor)]
    scoped_cut = checkpoint(scoped_cursor)
    restored_scope = role_type.from_json(scoped.to_json(), expected_id=scoped.artifact_id)
    scoped_replay = restored_scope.restore_generator(
        readout, scoped_cut["payload"], expected_id=scoped_cut["id"],
    )
    assert checkpoint(scoped_replay) == scoped_cut
    for _ in range(case["max_new_tokens"] - 1):
        row = step(scoped_cursor)
        assert step(scoped_replay) == row
        scoped_rows.append(row)
    scope = dict(artifact=wire(scoped), logits=scoped_logits,
                 checkpoint=scoped_cut, reports=scoped_rows)
    if "scope" in peer:
        for key in ("artifact", "checkpoint", "reports"):
            assert scope[key] == peer["scope"][key]
        assert f32_bytes(scope["logits"]) == f32_bytes(peer["scope"]["logits"])
    for invalid in (0, -1, 1.5, 1025, True, "1"):
        try:
            full.with_observed_content_prefix(invalid)
        except (TypeError, ValueError, OverflowError):
            pass
        else:
            raise AssertionError(f"accepted invalid prefix: {invalid!r}")
    prefix_role = full.with_observed_content_prefix(1)
    prefix_cursor = prefix_role.greedy_generator(readout, case["max_new_tokens"])
    prefix_rows = [step(prefix_cursor)]
    prefix_cut = checkpoint(prefix_cursor)
    prefix_logits = [prefix_role.role_logits_after(readout, 0)]
    assert f32_bytes(prefix_logits[0]) == f32_bytes(scoped_logits)
    prefix_score = prepared.score(prefix_role, role_release_json=release)
    scoped_score = prepared.score(scoped, role_release_json=release)
    assert prefix_score["steps"] == scoped_score["steps"][:1] + before["steps"][1:]
    fit, learned = prefix_role.propose_continuation_nll_step([prepared], case["nll_plan_json"])
    assert fit["status"] == "accepted" and fit["checks"][0]["before"] == prefix_score
    assert fit["checks"][0]["trial"] == prepared.score(learned, role_release_json=release)
    incoming = peer["prefix"]
    imported = role_type.from_json(incoming["artifact"]["payload"], expected_id=incoming["artifact"]["id"])
    resumed = imported.restore_generator(readout, incoming["checkpoint"]["payload"],
                                         expected_id=incoming["checkpoint"]["id"])
    assert checkpoint(resumed) == prefix_cut
    advanced = readout
    for i in range(1, case["max_new_tokens"]):
        advanced = advanced.with_suffix([prefix_rows[-1]["token_id"]])
        row = step(prefix_cursor)
        z = prefix_role.role_logits_after(advanced, i)
        assert f32_bytes(z) == f32_bytes(full.role_logits(advanced))
        assert step(resumed) == row and row["logit"] == z[row["token_id"]] == max(z)
        prefix_rows.append(row)
        prefix_logits.append(z)
    assert resumed.finished
    other = readout.with_suffix([4])
    frame = prefix_role.with_prefix_rotation(readout, other)
    fixed = frame.with_prefix_rotation_mode("static")
    assert wire(frame.without_prefix_rotation()) == wire(prefix_role)
    angles = [list(frame.prefix_rotation_observation(v)) for v in (readout, other)]
    assert angles[0][1] < -0.7 and angles[1][1] > 0.7
    for i, v in enumerate((readout, other)):
        for role in (frame, fixed):
            assert f32_bytes(role.role_logits_after(v, i)) == f32_bytes(prefix_role.role_logits_after(v, i))
    report, residual = frame.propose_continuation_nll_step([prepared], case["nll_plan_json"])
    assert report["status"] == "accepted"
    off = residual.with_prefix_rotation_mode("static")
    assert f32_bytes(off.role_logits(readout)) != f32_bytes(residual.role_logits(readout))
    rot_cursor = residual.greedy_generator(readout, 3)
    rot_first = step(rot_cursor)
    rot_cut = checkpoint(rot_cursor)
    rot_row = residual.role_logits_after(readout.with_suffix([rot_first["token_id"]]), 1)
    rot_second = step(rot_cursor)
    assert rot_second["logit"] == max(rot_row)
    rotation = dict(frame=wire(frame), trained=wire(residual), off=off.artifact_id,
                    angles=angles, cut=rot_cut, row=rot_row, second=rot_second)
    if "rotation_contract" in peer or "rotation" in peer:
        if "rotation_contract" in peer:
            assert peer["rotation_contract"] == "spiraltorch.prefix_rotation_bridge.v1"
        assert rotation == peer["rotation"]
        w, ck = peer["rotation"]["trained"], peer["rotation"]["cut"]
        imported_rot = role_type.from_json(w["payload"], expected_id=w["id"])
        assert step(imported_rot.restore_generator(readout, ck["payload"], expected_id=ck["id"])) == rot_second
    match, carrier, landmarks, centered, plane_version, plane = matched_witness(role_type,prefix_role,readout,spec,peer)
    companion = companion_witness(role_type, prefix_role, readout, spec, case, peer.get("companion"))
    first_only = readout.prepare_continuation(json.dumps({"targets": [{"token_id": a}]}))
    options = '{"cases":[{}],"max_distance":0.015625}'
    recipe = '{"rivals":1,"mix":0.5}'
    report, rival_role = prefix_role.propose_continuation_nll_step([first_only], options, competition_json=recipe)
    assert rival_role is not None
    check = report["checks"][0]
    assert check["nll_gain"] > 0 and check["objective_gain"] > 0
    assert check["before"] == first_only.score(prefix_role, competition_json=recipe)
    assert check["trial"] == first_only.score(rival_role, competition_json=recipe)
    best = max((i for i in range(len(scoped_logits)) if i != a), key=scoped_logits.__getitem__)
    row = check["before"]["steps"][0]["competition"]
    rival = dict(candidate=wire(rival_role), id=best, margin=scoped_logits[a] - scoped_logits[best])
    assert row["strongest_rival_id"] == best and row["target_minus_best_rival"] == rival["margin"]
    if "rival" in peer:
        assert rival == peer["rival"]
    short = prefix_role.role_toward(rival_role, max_distance=1/128)
    endpoint = dict(capped=wire(short), origin=prefix_role.artifact_id, trained=rival_role.artifact_id)
    assert prefix_role.role_toward(rival_role, max_distance=0).artifact_id == prefix_role.artifact_id
    assert prefix_role.role_toward(rival_role, max_distance=1).artifact_id == rival_role.artifact_id
    assert (1/128)*0.9999 < prefix_role.role_distance_to(short) <= 1/128
    for invalid in (True, '1', float('nan'), float('inf'), -1):
        try:
            prefix_role.role_toward(rival_role, max_distance=invalid)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"accepted invalid endpoint cap: {invalid!r}")
    if "endpoint" in peer:
        assert endpoint == peer["endpoint"]
    factors = {}
    for t in [a, next(i for i in range(len(scoped_logits)) if i not in (a, b))]:
        one = readout.prepare_continuation(json.dumps({"targets":[{"token_id": t}]}))
        for name in ("membership", "conditional"):
            objective = json.dumps({"bound_pair": name})
            before = one.score(prefix_role, objective_json=objective)
            group = before["steps"][0]["bound_pair"]
            assert group["bound_ids"] == [a, b] and group["target_in_pair"] == (t == a)
            assert abs(group["membership_nll"] + group["conditional_nll"] - before["mean_nll"]) < 1e-12
            report, new = prefix_role.propose_continuation_nll_step([one], options, objective_json=objective)
            assert (new is not None) == (report["status"] == "accepted")
            assert report["checks"][0]["before"] == before
            factors[f"{t}:{name}"] = dict(status=report["status"], candidate=wire(new) if new else None,
                                          group=group["target_in_pair"], ids=group["bound_ids"])
    if "factors" in peer:
        assert factors == peer["factors"]
    prefix = dict(artifact=wire(prefix_role), checkpoint=prefix_cut, candidate=wire(learned),
                  reports=prefix_rows, logits=prefix_logits)
    assert prefix == incoming
    assert [f32_bytes(z) for z in prefix_logits] == [f32_bytes(z) for z in incoming["logits"]]
    artifact = peer["artifacts"]["full"]
    transferred = role_type.from_json(artifact["payload"], expected_id=artifact["id"])
    state = peer["checkpoint"]
    replay = transferred.restore_generator(readout, state["payload"], expected_id=state["id"])
    assert checkpoint(replay) == state
    assert [step(replay) for _ in reports[1:]] == reports[1:]
    assert replay.finished and replay.step() is None
    return dict(schema=case["schema"], artifacts=artifacts, logits=logits, shifts=shifts,
                checkpoint=cut, reports=reports, training=training, precision_json=precision,
                reversal=reversal, scope=scope, prefix=prefix, companion=companion, rival=rival, factors=factors, endpoint=endpoint,
                rotation_contract="spiraltorch.prefix_rotation_bridge.v1", rotation=rotation,
                match_contract="spiraltorch.matched_prefix_bridge.v1", match=match, peer_replay=True,
                cue_carrier_contract="spiraltorch.prefix_cue_carrier_bridge.v1", cue_carrier=carrier,
                decision_landmark_contract="spiraltorch.decision_landmark_bridge.v1", decision_landmarks=landmarks,
                centered_contract="spiraltorch.centered_pair_bridge.v1", centered_decision=centered,
                source_plane_contract=plane_version, source_plane=plane)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wasm_witness", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--client", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.client.resolve()))
    import spiraltorch as st
    native = Path(sys.modules["spiraltorch.spiraltorch"].__file__).resolve()
    assert native == args.client.resolve() / "spiraltorch/spiraltorch.abi3.so"
    case = json.loads((HERE / "native_bound_role_content_case.json").read_bytes())
    with tempfile.TemporaryDirectory() as temp:
        spec, _, readout, _ = setup(st, Path(temp))
        report = run(st, spec, readout, case, json.loads(args.wasm_witness.read_bytes()))
    assert not {"torch", "numpy", "transformers"} & sys.modules.keys()
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, allow_nan=False)
        output.write("\n")
    print(json.dumps(dict(artifact=report["artifacts"]["full"]["id"],
                          checkpoint=report["checkpoint"]["id"], peer_replay=True)))


if __name__ == "__main__":
    main()
