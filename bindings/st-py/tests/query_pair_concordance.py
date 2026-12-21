# SPDX-License-Identifier: AGPL-3.0-or-later
"""Test signed versus absolute binding calibration on a shifted synthetic switch."""

import argparse
import json

import spiraltorch as st

from query_mass_calibration import padded
from query_mass_distill import compact, pinned, restore
from query_pair_binding import PAIRS, SEEDS, SLOTS, STRIDE, digest, panels, prompts, read
from query_pair_commitment import CHANNELS, check_rows, flipped_copies, metrics, other, subset, tests
from query_pair_frame import serialize


def shifted(plan, *, matched=False, curve=False):
    """Keep the pressures and switch, and vary both instruction magnitudes."""
    out = {}
    seen = set()
    for name, previous in tests(plan).items():
        offsets = ((-1, -1), (1, 1)) if matched else ((-1, 1), (1, -1))
        if curve:
            offsets = ((0, 1), (1, 0))
        for offset, final in offsets:
            rows = []
            for a, cue, x, y, b, label in previous:
                assert (a - 138) % 5 == (b - 138) % 5 == 3
                key = (a + offset, cue, x, y, b + final)
                assert key not in seen
                seen.add(key)
                rows.append([*key, label])
            check_rows(rows)
            out[f"{name}/{3+offset}_{3+final}"] = rows
    return out


def fit(policy, record, train, indices, baseline, *, study):
    rows = [train[i] for i in indices]
    z = padded([record["logits"][i] for i in indices])
    f = [v for i in indices for v in record["features"][i*STRIDE:(i+1)*STRIDE]]
    w = record["weights"]
    axis = policy.binding_pair_concordances(len(rows), z, PAIRS, f, w)
    if study != "concordance":
        assert axis == baseline["concordances"]
    else:
        assert [abs(a) for a in axis] == baseline["commitments"]
    fits = {}
    for channel in CHANNELS:
        labels = [other(r) if copy < flipped_copies(channel, r) else r[-1]
                  for copy in range(8) for r in rows]
        prior = baseline["fits"][channel]
        args = (len(labels), z*8, labels, PAIRS, f*8, w)
        if study == "curve":
            gains = policy.fit_pair_binding_curve(*args)
            assert gains[0] == prior["global_gain"] == prior["opposition"][0]
            fits[channel] = dict(**prior, curve=gains)
        elif study == "opposition":
            gains = policy.fit_pair_binding_opposition(*args)
            assert gains[0] == prior["global_gain"]
            fits[channel] = dict(**prior, opposition=gains)
        else:
            fits[channel] = dict(**prior, signed=policy.fit_pair_binding_concordance(*args))
    return dict(concordances=axis, fits=fits)


def cached(policy, row, params, w, gains, readout):
    head = policy.prefill_pair(row[:1])
    tail = head.with_suffix(row[1:5])
    v = tail.pair_value_contrasts(PAIRS)
    z = policy.tempered_pair_logits(1, tail.next_logits(), PAIRS, v, params["strength"])
    z = policy.coupled_pair_logits(1, z, PAIRS, [tail.pair_signal], [head.pair_signal],
                                   v, params["weights"]["joint"], True)
    f = tail.pair_binding_features(PAIRS, SLOTS)
    return compact(readout(1, z, PAIRS, f, w, gains))[0]


def pack(rows):
    return serialize([v for row in rows for v in row])


def score(policy, rows, params, w, learned, *, study):
    z, f, count = read(policy, rows, params)
    n = len(rows)
    args = (n, z, PAIRS, f, w)
    axis = policy.binding_pair_concordances(*args)
    result = dict(prefixes=count, features=serialize(f), base=pack(compact(z)),
                  concordances=axis, channels={})
    for channel in CHANNELS:
        gains = learned["fits"][channel]
        ref, mag, signed = gains["global_gain"], gains["profile"], gains["signed"]
        arms = dict(scalar=policy.profiled_binding_logits(*args, [ref, ref]))
        if study == "curve":
            endpoint = gains["opposition"]
            r, weak, strong = gains["curve"]
            arms.update(
                signed=policy.concordant_binding_logits(*args, signed),
                opposition=policy.opposition_binding_logits(*args, endpoint),
                curve=policy.curved_binding_logits(*args, gains["curve"]),
                reversed=policy.curved_binding_logits(*args, [r, strong, weak]),
            )
            tied = policy.curved_binding_logits(*args, [r, endpoint[1], endpoint[1]])
            assert tied == arms["opposition"]
        elif study == "opposition":
            endpoint = gains["opposition"]
            arms.update(
                signed=policy.concordant_binding_logits(*args, signed),
                opposition=policy.opposition_binding_logits(*args, endpoint),
                always=policy.profiled_binding_logits(*args, [endpoint[1]]*2),
            )
        else:
            arms.update(
                magnitude=policy.profiled_binding_logits(*args, mag),
                signed=policy.concordant_binding_logits(*args, signed),
                guarded_magnitude=policy.guarded_binding_logits(*args, mag, ref),
                guarded_signed=policy.concordant_binding_logits(*args, signed, reference_gain=ref),
            )
        saved = {}
        for arm, full in arms.items():
            logits = compact(full)
            summary, hits = metrics(rows, logits, channel)
            if arm == "scalar":
                reference = hits
            saved[arm] = dict(summary, logits=pack(logits),
                              lost=sum(a and not b for a, b in zip(reference, hits, strict=True)),
                              gained=sum(b and not a for a, b in zip(reference, hits, strict=True)))
        result["channels"][channel] = saved
    if study == "curve":
        key, readout = "curve", policy.curved_binding_logits
    elif study == "opposition":
        key, readout = "opposition", policy.opposition_binding_logits
    else:
        key, readout = "signed", policy.concordant_binding_logits
    gains = learned["fits"]["high"][key]
    result["cached"] = [cached(policy, rows[i], params, w, gains, readout) for i in (0, 1, n-2, n-1)]
    return result


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    studies = parser.add_mutually_exclusive_group()
    studies.add_argument("--opposition", action="store_true",
                         help="Use a signed fit as the baseline, and test matched magnitudes.")
    studies.add_argument("--curve", action="store_true",
                         help="Compare against a frozen opposition fit on asymmetric instructions.")
    for key in ("cross", "binding", "baseline"):
        parser.add_argument(key)
        parser.add_argument(key + "_sha256")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--fit", action="store_true")
    modes.add_argument("--score", nargs=4, metavar=("TEMPER", "SHA256", "FIT", "SHA256"))
    args = parser.parse_args()
    cross = pinned(args.cross, args.cross_sha256)
    binding = pinned(args.binding, args.binding_sha256)
    baseline = pinned(args.baseline, args.baseline_sha256)
    plan = cross["plan"]
    assert plan["schema"] == "st.query_compass_cross.v1"
    assert binding["schema"] == "st.query_pair_binding.fit.v1"
    if args.curve:
        previous, study = "opposition", "curve"
    elif args.opposition:
        previous, study = "concordance", "opposition"
    else:
        previous, study = "commitment", "concordance"
    assert baseline["schema"] == f"st.query_pair_{previous}.fit.v1"
    assert plan["maps"]["controlled"] == PAIRS
    train, _, _ = prompts(panels(plan))
    assert train == binding["train"]
    ids = subset(train)
    check_rows([train[i] for i in ids])
    source = dict(cross=args.cross_sha256, binding=args.binding_sha256, indices=ids)
    previous_source = dict(baseline["source"])
    if previous != "commitment":
        previous_source.pop("baseline")
    assert previous_source == source
    source["baseline"] = args.baseline_sha256
    result = dict(schema=f"st.query_pair_{study}.fit.v1", source=source, orders=[])
    if args.score:
        temper = pinned(*args.score[:2])
        fitted = pinned(*args.score[2:])
        assert binding["source"]["temper"] == args.score[1]
        assert temper["source"]["cross"] == args.cross_sha256
        assert fitted["schema"] == result["schema"] and fitted["source"] == source
        assert len(fitted["orders"]) == len(temper["orders"]) == len(SEEDS)
        evaluation = shifted(plan, matched=args.opposition, curve=args.curve)
        result.update(schema=f"st.query_pair_{study}.score.v1", fit_sha256=args.score[3],
                      panels=evaluation, panels_sha256=digest(evaluation))
    archive = st.SafeTensorArchive.from_bytes(bytes(plan["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(plan["config"]), archive)
    jobs = zip(SEEDS, plan["parent_ids"], cross["groups"]["orders"],
               binding["orders"], baseline["orders"], strict=True)
    for i, (seed, pin, saved, trained, prior) in enumerate(jobs):
        assert seed == saved["seed"] == trained["seed"] == prior["seed"]
        assert pin == saved["fits"][0]["id"] == trained["parent"] == prior["parent"]
        policy = restore(model, saved["fits"][0])
        entry = dict(seed=seed, parent=pin)
        if args.fit:
            entry.update(fit(policy, trained, train, ids, prior, study=study))
        else:
            learned, temp = fitted["orders"][i], temper["orders"][i]
            assert learned["parent"] == temp["parent"] == pin
            assert learned["seed"] == temp["seed"] == seed
            entry["panels"] = {
                k: score(policy, rows, temp["fits"]["local"], trained["weights"], learned,
                         study=study)
                for k, rows in evaluation.items()
            }
        assert policy.checkpoint_with_id() == (bytes(saved["fits"][0]["checkpoint"]), pin)
        result["orders"].append(entry)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
