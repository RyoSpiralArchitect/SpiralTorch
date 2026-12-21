# SPDX-License-Identifier: AGPL-3.0-or-later
"""One-layer binding fixture with a repeated-token competitor and a neutral row."""
import json
import math
import struct
import unittest

import spiraltorch as st


def synthetic_blend(*, first_position_bias=0.):
    header, data = {}, bytearray()

    def tensor(name, shape, entries=None):
        values = [float("ln_" in name and name.endswith(".weight"))] * math.prod(shape)
        for i, value in (entries or {}).items():
            values[i] = value
        start = len(data)
        data.extend(struct.pack(f"<{len(values)}f", *values))
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])

    # Tokens 2 and 4 carry opposite Q and V codes; the item aliases
    # read channel 2. A prefix of blank tokens has no preferred item.
    tensor("wte.weight", [11, 4], {8: 1, 9: -1, 16: -1, 17: 1,
                                   4*7+2: 1, 4*1+2: 1, 4*9+2: -1, 2: -1})
    tensor("wpe.weight", [8, 4], {0: first_position_bias, 1: -first_position_bias})
    for name in ("ln_f", "h.0.ln_1", "h.0.ln_2"):
        tensor(name + ".weight", [4])
        tensor(name + ".bias", [4])
    for name, width, entries in (("attn.c_attn", 12, {0: 1, 8: 1}),
                                 ("attn.c_proj", 4, {2: .5}),
                                 ("mlp.c_fc", 4, {}), ("mlp.c_proj", 4, {})):
        tensor(f"h.0.{name}.weight", [4, width], entries)
        tensor(f"h.0.{name}.bias", [width])
    meta = json.dumps(header).encode("ascii")
    meta += b" " * (-len(meta) % 8)
    archive = st.SafeTensorArchive.from_bytes(struct.pack("<Q", len(meta)) + meta + data)
    cfg = dict(model_type="gpt2", vocab_size=11, n_positions=8, n_embd=4,
               n_head=2, n_layer=1, n_inner=4, layer_norm_epsilon=.5)
    model = st.NativeCausalLm.from_gpt2(json.dumps(cfg), archive)
    gate = model.query_geometry(0, [0.] * 6, curvature=-1., radius=.75, raw_gain=0., decay=.5)
    return gate.blend(gate, gate, [0.] * 12).without_query_bias()


class BindingItemMass(unittest.TestCase):
    def test_swap_breaks_a_false_match_before_calibration(self):
        blend = synthetic_blend(first_position_bias=2.)
        pairs = [7, 1, 9, 0]
        head = [0.] * blend.binding_attention_parameter_count()
        head[0] = head[-1] = 1.
        raw = blend.calibrate_binding_readout(
            [4, 2, 2, 4, 2, 4, 2, 4, 4, 2], [2, 5], [7, 9], pairs, 2, head)
        # 7 gets the same Q sign as 4 after normalization. The positional
        # term flips that sign at slot 0, exposing the false match.
        present = [4, 4, 4, 2, 2]
        absent = [2, 7, 4, 2, 2]
        flipped = [7, 2, 4, 2, 2]
        ids = present + absent
        self.assertEqual(raw.cue_match_scores(ids, [2, 5], 2), [1., 1.])
        self.assertEqual(raw.cue_match_scores(flipped, [1, 5], 2), [0.])
        with self.assertRaises(ValueError):
            raw.calibrate_cue_match(ids, [2, 5], [1, 0], 2)
        twin = raw.with_cue_swap(0, 1)
        self.assertEqual(twin.cue_match_lags(ids, [2, 5], 2), [1, 0])
        curve = twin.calibrate_cue_match(ids, [2, 5], [1, 0], 2)
        self.assertEqual(curve.cue_match_scores(ids, [2, 5], 2)[1], 0.)
        lifted = curve.calibrate_adaptive_item_mass(
            [2, 2, 2, 4, 4] + [5] * 5, [2, 5], [7, 5], 2)
        self.assertGreater(lifted.item_mass_gain, 0.)
        restored = blend.restore_binding_readout(*lifted.checkpoint_with_id())
        self.assertEqual(restored.cue_swap, [0, 1])
        for row in (absent, flipped):
            ctx = blend.prefill_pair(row[:2]).with_suffix(row[2:])
            expected = raw.forward(row, [1, 5], 2)
            self.assertEqual(restored.forward(row, [1, 5], 2), expected)
            self.assertEqual(restored.cached(ctx, 2), expected)

    def test_literal_cue_contrast_reencodes_only_the_replaced_prompt(self):
        blend = synthetic_blend()
        pairs = [7, 1, 9, 0]
        train = [2, 4, 2, 2, 4, 2, 4, 4, 2, 4]
        head = blend.fit_matched_binding_attention(train, [2, 5], [7, 9], pairs, 2)
        raw = blend.calibrate_binding_readout(
            [4, 2, 2, 4, 2, 4, 2, 4, 4, 2], [2, 5], [7, 9], pairs, 2, head)
        before = raw.checkpoint_with_id()
        ids = [2, 2, 2, 4, 4, 4, 4, 4, 2, 2]
        tokens = raw.mine_cue_negatives(ids, [2, 5], 2)
        self.assertEqual(tokens, [4, 2])
        negative = ids.copy()
        negative[2::5] = tokens
        manual = raw.calibrate_cue_match(ids + negative, [4, 5], [1, 1, 0, 0], 2)
        auto = raw.calibrate_cue_contrast(ids, [2, 5], 2)
        self.assertEqual(auto.checkpoint_with_id(), manual.checkpoint_with_id())
        self.assertEqual(raw.cue_match_lags(ids, [2, 5], 2), [1, 1])
        self.assertEqual(raw.cue_match_lags(negative, [2, 5], 2), [0, 0])
        report = raw.cue_contrast_support(ids, [2, 5], 2)
        self.assertEqual(report, {"pooled": "eligible", "lags": [
            dict(lag=0, positives=0, negatives=2, status="no_projection"),
            dict(lag=1, positives=2, negatives=0, status="sparse_both"),
        ]})
        self.assertEqual(raw.cue_match_support(ids + negative, [4, 5], [1, 1, 0, 0], 2), report)
        reversed_labels = raw.cue_match_support(ids + negative, [4, 5], [0, 0, 1, 1], 2)
        self.assertEqual(reversed_labels["pooled"], "inverted")
        self.assertEqual(raw.cue_match_support(ids, [2, 5], [1, 0], 2)["pooled"], "flat")
        with self.assertRaises(ValueError):
            auto.cue_contrast_support(ids, [2, 5], 2)
        self.assertEqual(raw.checkpoint_with_id(), before)
        self.assertEqual(raw.cue_match_lags(train, [2, 5], 2), [2, 1])
        sparse = raw.calibrate_lagged_cue_contrast(ids, [2, 5], 2)
        self.assertEqual(sparse.calibrated_cue_lags, [])
        self.assertEqual(sparse.checkpoint_with_id(), auto.checkpoint_with_id())
        labeled = raw.calibrate_lagged_cue_match(ids + negative, [4, 5], [1, 1, 0, 0], 2)
        self.assertEqual(labeled.checkpoint_with_id(), auto.checkpoint_with_id())
        shared = raw.calibrate_shared_cue_contrast(ids, [2, 5], 2)
        explicit = raw.calibrate_shared_cue_match(ids + negative, [4, 5], [1, 1, 0, 0], 2)
        self.assertEqual(shared.calibrated_cue_lags, [])
        self.assertEqual(shared.checkpoint_with_id(), auto.checkpoint_with_id())
        self.assertEqual(explicit.checkpoint_with_id(), shared.checkpoint_with_id())
        with self.assertRaises(ValueError):
            shared.calibrate_shared_cue_contrast(ids, [2, 5], 2)
        with self.assertRaises(ValueError):
            sparse.calibrate_lagged_cue_contrast(ids, [2, 5], 2)
        reverse = raw.calibrate_cue_contrast(ids[5:] + ids[:5], [2, 5], 2)
        self.assertEqual(reverse.checkpoint_with_id(), auto.checkpoint_with_id())
        self.assertEqual(raw.checkpoint_with_id(), before)
        self.assertTrue(auto.has_cue_calibration)
        self.assertFalse(auto.uses_cue_match)
        self.assertEqual(auto.cue_match_scores(negative, [2, 5], 2), [0., 0.])
        with self.assertRaises(ValueError):
            auto.calibrate_cue_contrast(ids, [2, 5], 2)
        with self.assertRaises(ValueError):
            raw.calibrate_cue_contrast([5] * 5 + ids[:5], [2, 5], 2)

    def test_selected_odds_and_cached_roundtrip(self):
        blend = synthetic_blend()
        pairs = [7, 1, 9, 0]
        train = [2, 4, 2, 2, 4, 2, 4, 4, 2, 4]
        held = [4, 2, 2, 4, 2, 4, 2, 4, 4, 2]
        head = blend.fit_matched_binding_attention(train, [2, 5], [7, 9], pairs, 2)
        raw = blend.calibrate_binding_readout(held, [2, 5], [7, 9], pairs, 2, head)
        ids = [2, 2, 2, 4, 4] + [5] * 5
        fitted = raw.calibrate_item_mass(ids, [2, 5], [7, 5], 2)
        self.assertEqual(raw.item_mass_gain, 0.)
        self.assertEqual(fitted.item_mass_gain, 8.)
        plain = raw.calibrate_guarded_item_mass(ids, [2, 5], [7, 5], 2, match_cue=False)
        self.assertEqual(plain.checkpoint_with_id(), fitted.checkpoint_with_id())
        gated = raw.calibrate_guarded_item_mass(ids, [2, 5], [7, 5], 2, match_cue=True)
        self.assertTrue(gated.uses_cue_match)
        self.assertEqual(gated.item_mass_gain, 8.)
        pin = gated.checkpoint_with_id()
        self.assertEqual(pin[0][:8], b"STQBRO03")
        gated = blend.restore_binding_readout(*pin)
        self.assertTrue(gated.uses_cue_match)
        self.assertEqual(gated.forward(ids, [2, 5], 2), fitted.forward(ids, [2, 5], 2))
        # A match after the cue cannot authorize a lift. The binding
        # readout itself still uses those slots to rank the items.
        late = [4, 4, 2, 2, 2]
        self.assertEqual(gated.forward(late, [1, 5], 2), raw.forward(late, [1, 5], 2))
        self.assertNotEqual(fitted.forward(late, [1, 5], 2), raw.forward(late, [1, 5], 2))
        prefix = blend.prefill_pair(late[:2]).with_suffix(late[2:])
        self.assertEqual(gated.cached(prefix, 2), raw.cached(prefix, 2))
        examples = ids[:5] + late
        self.assertAlmostEqual(raw.cue_match_scores(examples, [2, 5], 2)[0], 1., places=6)
        with self.assertRaises(ValueError):
            raw.calibrate_cue_match(examples, [2, 5], [0, 1], 2)
        with self.assertRaises(ValueError):
            gated.calibrate_cue_match(examples, [2, 5], [1, 0], 2)
        prepared = raw.calibrate_cue_match(examples, [2, 5], [1, 0], 2)
        self.assertTrue(prepared.has_cue_calibration)
        self.assertFalse(prepared.uses_cue_match)
        self.assertEqual(prepared.forward(ids, [2, 5], 2), raw.forward(ids, [2, 5], 2))
        prepared = blend.restore_binding_readout(*prepared.checkpoint_with_id())
        with self.assertRaises(ValueError):
            prepared.calibrate_cue_match(examples, [2, 5], [1, 0], 2)
        with self.assertRaises(ValueError):
            prepared.calibrate_item_mass(ids, [2, 5], [7, 5], 2)
        with self.assertRaises(ValueError):
            prepared.calibrate_guarded_item_mass(ids, [2, 5], [7, 5], 2, match_cue=False)
        curved = prepared.calibrate_guarded_item_mass(ids, [2, 5], [7, 5], 2, match_cue=True)
        self.assertTrue(curved.uses_cue_match)
        self.assertEqual(curved.item_mass_gain, 8.)
        saved = curved.checkpoint_with_id()
        self.assertEqual(saved[0][:8], b"STQBRO04")
        curved = blend.restore_binding_readout(*saved)
        self.assertEqual(curved.checkpoint_with_id(), saved)
        self.assertEqual(curved.item_mass_mix, 0.)
        adaptive = prepared.calibrate_adaptive_item_mass(ids, [2, 5], [7, 5], 2)
        self.assertEqual(adaptive.item_mass_gain, 8.)
        self.assertGreater(adaptive.item_mass_mix, 0.)
        record = adaptive.checkpoint_with_id()
        self.assertEqual(record[0][:8], b"STQBRO05")
        restored = blend.restore_binding_readout(*record)
        self.assertEqual(restored.checkpoint_with_id(), record)
        active = blend.prefill_pair(ids[:2]).with_suffix(ids[2:5])
        self.assertEqual(restored.cached(active, 2), adaptive.forward(ids[:5], [1, 5], 2))
        self.assertEqual(restored.cached(prefix, 2), raw.cached(prefix, 2))
        with self.assertRaises(ValueError):
            restored.calibrate_adaptive_item_mass(ids, [2, 5], [7, 5], 2)
        yes, no = curved.cue_match_scores(examples, [2, 5], 2)
        self.assertAlmostEqual(yes, 2 / 3, places=6)
        self.assertEqual(no, 0.)
        self.assertEqual(adaptive.cue_lift_weights(examples, [2, 5], 2), [yes, no])
        excess = prepared.calibrate_excess_item_mass(ids, [2, 5], [7, 5], 2)
        self.assertTrue(excess.uses_cue_match and excess.uses_cue_excess)
        self.assertFalse(adaptive.uses_cue_excess)
        evidence = excess.checkpoint_with_id()
        self.assertEqual(evidence[0][:8], b"STQBRO06")
        excess = blend.restore_binding_readout(*evidence)
        self.assertEqual(excess.checkpoint_with_id(), evidence)
        self.assertEqual(excess.cue_match_scores(examples, [2, 5], 2), [yes, no])
        self.assertEqual(excess.cue_lift_weights(examples, [2, 5], 2), [2 * yes - 1, 0.])
        self.assertEqual(excess.cached(active, 2), excess.forward(ids[:5], [1, 5], 2))
        self.assertEqual(excess.cached(prefix, 2), raw.cached(prefix, 2))
        self.assertEqual(excess.forward(ids, [2, 5], 0), raw.forward(ids, [2, 5], 0))
        unchanged = prepared.calibrate_excess_item_mass(ids, [2, 5], [7, 5], 0)
        self.assertEqual(unchanged.checkpoint_with_id(), prepared.checkpoint_with_id())
        with self.assertRaises(ValueError):
            excess.calibrate_excess_item_mass(ids, [2, 5], [7, 5], 2)
        with self.assertRaises(ValueError):
            excess.cue_lift_weights(ids[:-1], [2, 5], 2)
        self.assertEqual(curved.cached(prefix, 2), raw.cached(prefix, 2))
        self.assertEqual(curved.forward(ids, [2, 5], 0), raw.forward(ids, [2, 5], 0))
        self.assertEqual(gated.forward(ids[:5], [1, 5], 0), raw.forward(ids[:5], [1, 5], 0))
        state = fitted.checkpoint_with_id()
        self.assertEqual(state[0][:8], b"STQBRO02")
        reader = blend.restore_binding_readout(*state)
        self.assertEqual(reader.checkpoint_with_id(), state)
        with self.assertRaises(ValueError):
            reader.calibrate_item_mass(ids, [2, 5], [7, 5], 2)
        before, positions = raw.forward(ids, [2, 5], 2)
        after, weights = reader.forward(ids, [2, 5], 2)
        self.assertEqual(positions, weights)
        self.assertEqual(before[11:], after[11:])
        rest = set(range(11)).difference(pairs)
        self.assertGreater(max(before[i] for i in rest), max(before[i] for i in pairs))
        self.assertGreater(max(after[i] for i in pairs), max(after[i] for i in rest))
        masses = [math.exp(before[i]) + math.exp(before[j]) for i, j in ((7, 1), (9, 0))]
        shift = 8 * abs(masses[0] - masses[1]) / sum(masses)
        for i in range(11):
            self.assertAlmostEqual(after[i] - before[i], shift if i in pairs else 0., places=5)
        ctx = blend.prefill_pair(ids[:2]).with_suffix(ids[2:5])
        active = curved.forward(ids[:5], [1, 5], 2)
        self.assertAlmostEqual(active[0][7] - before[7], shift * yes, places=5)
        self.assertEqual(curved.cached(ctx, 2), active)
        self.assertEqual(curved.cached(ctx, 2), active)
        self.assertEqual(gated.cached(ctx, 2), reader.cached(ctx, 2))
        self.assertEqual(reader.cached(ctx, 2), reader.cached(ctx, 2))
        self.assertLess(math.dist(reader.cached(ctx, 2)[0], after[:11]), 1e-5)


if __name__ == "__main__":
    unittest.main()
