# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross final-query exposure and item-label noise with fixed binding references."""

import argparse
import json

import spiraltorch as st

from query_mass_calibration import padded
from query_mass_distill import compact, pinned, restore
from query_pair_binding import PAIRS, SEEDS, STRIDE, digest, panels, prompts, read
from query_pair_commitment import CHANNELS, check_rows, flipped_copies, metrics, other, subset
from query_pair_concordance import cached, pack, shifted
from query_pair_frame import serialize


def stronger(rows):
    # Reuse the same calibration prompts except for the final Q magnitude.
    # Neither the source bit nor the selected symbol depends on that magnitude.
    assert all((r[4] - 138) % 5 == 0 for r in rows)
    out = [[a, cue, x, y, b + 4, j] for a, cue, x, y, b, j in rows]
    check_rows(out)
    return out


def evaluation(plan):
    result = {}
    for name, old in shifted(plan, matched=True).items():
        # Flip the anchor's nuisance bit but not its switch, bank or magnitude.
        rows = []
        for a, cue, x, y, b, label in old:
            assert (a - 138) // 10 % 2 != (b - 138) // 10 % 2
            anchor = a + (10 if (a - 138) // 10 % 2 == 0 else -10)
            rows.append([anchor, cue, x, y, b, label])
        check_rows(rows)
        result[name] = rows
    return result


def fit(policy, record, train, indices, params, prior):
    z0 = padded([record["logits"][i] for i in indices])
    f0 = [v for i in indices for v in record["features"][i*STRIDE:(i+1)*STRIDE]]
    z1, f1, count = read(policy, stronger(train), params)
    # This one-layer fixture uses the same cue and key slots for both Qs.
    assert f0 == f1
    w = record["weights"]
    ref = prior["fits"]["high"]["global_gain"]
    assert ref > 0 and all(prior["fits"][c]["global_gain"] == ref for c in CHANNELS)
    axis = policy.binding_pair_concordances(len(train), z1, PAIRS, f1, w)
    out = dict(prefixes=count, strong=pack(compact(z1)), features=serialize(f1),
               concordances=axis, fits={})
    # Two equal-sized halves in both designs. Within each, integrate the
    # channel exactly with eight copies, without giving either Q more flips.
    n = 16 * len(train)
    features = f0 * 16
    for exposure, second in (("original", z0), ("mixed", z1)):
        scores = z0 * 8 + second * 8
        out["fits"][exposure] = {}
        for channel in CHANNELS:
            labels = [other(r) if k < flipped_copies(channel, r) else r[-1]
                      for k in range(8) for r in train] * 2
            args = (n, scores, labels, PAIRS, features, w)
            single = policy.fit_pair_binding_opposition(*args, reference_gain=ref)
            curve = policy.fit_pair_binding_curve(*args, reference_gain=ref)
            assert single[0] == curve[0] == ref
            out["fits"][exposure][channel] = dict(opposition=single, curve=curve)
    return out


def score(policy, rows, params, w, learned):
    z, f, count = read(policy, rows, params)
    n = len(rows)
    args = (n, z, PAIRS, f, w)
    axis = policy.binding_pair_concordances(*args)
    result = dict(prefixes=count, features=serialize(f), base=pack(compact(z)),
                  concordances=axis, outputs={})
    readers = {"opposition": policy.opposition_binding_logits,
               "curve": policy.curved_binding_logits}
    for exposure in ("original", "mixed"):
        results = result["outputs"][exposure] = {}
        for channel in CHANNELS:
            gains = learned["fits"][exposure][channel]
            results[channel] = {}
            for arm, reader in readers.items():
                logits = compact(reader(*args, gains[arm]))
                summary, _ = metrics(rows, logits, channel)
                results[channel][arm] = dict(summary, logits=pack(logits))
    gains = learned["fits"]["mixed"]["high"]["curve"]
    result["cached"] = [cached(policy, rows[i], params, w, gains, readers["curve"])
                        for i in (0, 1, n-2, n-1)]
    return result


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cross", "binding", "baseline", "temper"):
        parser.add_argument(key)
        parser.add_argument(key + "_sha256")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--fit", action="store_true")
    modes.add_argument("--score", nargs=2, metavar=("FIT", "SHA256"))
    args = parser.parse_args()
    cross = pinned(args.cross, args.cross_sha256)
    binding = pinned(args.binding, args.binding_sha256)
    baseline = pinned(args.baseline, args.baseline_sha256)
    temper = pinned(args.temper, args.temper_sha256)
    plan = cross["plan"]
    assert plan["schema"] == "st.query_compass_cross.v1"
    assert binding["schema"] == "st.query_pair_binding.fit.v1"
    assert baseline["schema"] == "st.query_pair_curve.fit.v1"
    assert temper["schema"] == "st.query_pair_tempering.fit.v1"
    assert binding["source"]["temper"] == args.temper_sha256
    assert temper["source"]["cross"] == args.cross_sha256
    assert plan["maps"]["controlled"] == PAIRS
    train, _, _ = prompts(panels(plan))
    assert train == binding["train"]
    ids = subset(train)
    train = [train[i] for i in ids]
    check_rows(train)
    source = dict(cross=args.cross_sha256, binding=args.binding_sha256, indices=ids)
    previous = dict(baseline["source"])
    previous.pop("baseline")
    assert previous == source
    source.update(baseline=args.baseline_sha256, temper=args.temper_sha256,
                  strong=digest(stronger(train)))
    result = dict(schema="st.query_pair_exposure.fit.v1", source=source, orders=[])
    if args.score:
        fitted = pinned(*args.score)
        assert fitted["schema"] == result["schema"] and fitted["source"] == source
        assert len(fitted["orders"]) == len(SEEDS)
        tests = evaluation(plan)
        result.update(schema="st.query_pair_exposure.score.v1", fit_sha256=args.score[1],
                      panels=tests, panels_sha256=digest(tests))
    archive = st.SafeTensorArchive.from_bytes(bytes(plan["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(plan["config"]), archive)
    jobs = zip(SEEDS, plan["parent_ids"], cross["groups"]["orders"],
               binding["orders"], baseline["orders"], temper["orders"], strict=True)
    for i, (seed, pin, saved, trained, prior, temp) in enumerate(jobs):
        assert seed == saved["seed"] == trained["seed"] == prior["seed"] == temp["seed"]
        assert pin == saved["fits"][0]["id"] == trained["parent"] == prior["parent"] == temp["parent"]
        policy = restore(model, saved["fits"][0])
        entry = dict(seed=seed, parent=pin)
        params = temp["fits"]["local"]
        if args.fit:
            entry.update(fit(policy, trained, train, ids, params, prior))
        else:
            learned = fitted["orders"][i]
            assert learned["parent"] == pin and learned["seed"] == seed
            entry["panels"] = {
                k: score(policy, rows, params, trained["weights"], learned)
                for k, rows in tests.items()
            }
        assert policy.checkpoint_with_id() == (bytes(saved["fits"][0]["checkpoint"]), pin)
        result["orders"].append(entry)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
