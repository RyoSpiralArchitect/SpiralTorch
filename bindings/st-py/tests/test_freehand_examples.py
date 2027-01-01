"""Offline examples for the standard Python wheel (including nn).

Check what is compared, not exact training scores.
"""

from collections import defaultdict
import io
import json
import math
from pathlib import Path
import runpy
import unittest
from unittest.mock import Mock, patch


def example(name):
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / (name + ".py")))


class FreehandExamples(unittest.TestCase):
    def test_wave_cli_shows_a_custom_poem_on_ascii_and_utf8(self):
        main = example("language_wave_echo")["main"]
        poem = ("\u3042", "door", "\u3042")
        for codec, expected in (("ascii", r"\u3042"), ("utf-8", "\u3042")):
            data = io.BytesIO()
            with io.TextIOWrapper(data, encoding=codec) as stream:
                with patch("sys.argv", ["language_wave_echo.py"]), patch("sys.stdout", stream):
                    with patch.dict(main.__globals__, POEM=poem):
                        main()
                stream.flush()
                output = data.getvalue().decode(codec)
            self.assertIn(expected, output)
            self.assertIn("1 and 3", output)

        # A writer can accept ASCII but have no encoding attribute.
        data = io.BytesIO()
        writer = Mock(spec=["write", "flush"])
        writer.write.side_effect = lambda text: data.write(text.encode("ascii"))
        with patch("sys.argv", ["language_wave_echo.py"]), patch("sys.stdout", writer):
            with patch.dict(main.__globals__, POEM=poem):
                main()
        self.assertIn(rb"\u3042", data.getvalue())

    def test_shadows_cli_selects_dots_only_for_capable_writers(self):
        main = example("autograd_two_shadows")["main"]
        for encoding in (None, "ascii", "utf-8"):
            for options in ([], ["--ascii"]):
                with self.subTest(encoding=encoding, options=options):
                    capture = io.StringIO()
                    writer = Mock(spec=["write", "flush"])
                    if encoding:
                        writer.encoding = encoding
                    writer.write.side_effect = capture.write
                    with patch("sys.argv", ["shadows.py", *options]), patch("sys.stdout", writer):
                        main()
                    output = capture.getvalue()
                    self.assertIn("Fitted", output)
                    if encoding == "utf-8" and not options:
                        self.assertRegex(output, r"[\u2801-\u28ff]")
                        self.assertNotIn("#", output)
                    else:
                        self.assertIn("#", output)
                        self.assertTrue(output.isascii())

    def test_recall_cli_keeps_a_small_nonzero_swing_visible(self):
        main = example("native_elliptic_key_recall")["main"]
        display = io.StringIO()
        overrides = {
            "frozen_model": Mock(return_value=object()),
            "dataset": Mock(return_value=([], [], {"sample": [()]})),
            "train": Mock(return_value=(object(), 0)),
            "recall": Mock(side_effect=[(1, 0, 0.0), (1, 0, 1e-6)]),
        }
        with patch("sys.argv", ["recall.py"]), patch("sys.stdout", display):
            with patch.dict(main.__globals__, overrides):
                main()
        values = [float(row.split()[-1]) for row in display.getvalue().splitlines() if "sample" in row]
        self.assertEqual(values, [0.0, 1e-6])

    def test_echo_has_order_independent_distances_but_ordered_state(self):
        echo = example("language_wave_echo")["echoes"]
        distances, shifts = echo(["door", "door", "room", "door"])
        self.assertIsNone(shifts[0])
        self.assertAlmostEqual(shifts[1], 0.0)
        self.assertGreater(shifts[3], 0.0)
        self.assertEqual(distances[0], distances[3])
        self.assertAlmostEqual(distances[0][3], 0.0)
        self.assertGreater(distances[0][2], 0.0)
        with self.assertRaises(ValueError):
            echo([" "])
        for invalid in (1e-9, float("nan"), 1.01):
            with self.assertRaises(ValueError):
                echo(["door"], alpha=invalid)
        _, slow = echo(["door", "room"], alpha=1e-6)
        self.assertGreater(slow[1], 0.0)
        self.assertLess(slow[1], 2e-6)

    def test_echo_identifies_the_actual_encoding_and_metric(self):
        ex = example("language_wave_echo")
        # "B" and hiragana A have equal low ten bits.
        pair, _ = ex["echoes"](["B", "\u3042"])
        if ex["LIFTED"]:
            self.assertGreater(pair[0][1], 0.0)
        else:
            self.assertAlmostEqual(pair[0][1], 0.0)
        tensor = ex["st"].Tensor
        scores = [
            ex["separation"](tensor([[0.0] * n]), tensor([[0.5] + [0.0] * (n - 1)]))
            for n in (2, 96)
        ]
        self.assertTrue(all(math.isfinite(score) for score in scores))
        if ex["STRICT"]:
            for score in scores:
                self.assertAlmostEqual(score, math.log(3), places=5)
        else:
            self.assertNotEqual(*scores)

    def test_two_views_improve_joint_error_over_aligned_baseline(self):
        ex = example("autograd_two_shadows")
        pairs = ex["align"](ex["sample"](ex["FISH"], 128), ex["sample"](ex["SWALLOW"], 128))
        wire = ex["bend"](pairs)
        self.assertEqual(len(wire), len(pairs))
        joint = ex["errors"](wire)[2]
        self.assertTrue(math.isfinite(joint))
        self.assertLess(joint, ex["errors"](ex["join"](pairs))[2])
        for angle in (0, 45, 90, 135):
            dots = ex["picture"](ex["view"](wire, angle), ascii_only=True)
            self.assertEqual([len(s) for s in dots], [38] * 11)
            self.assertIn("#", "".join(dots))

    def test_recall_no_leakage_and_only_the_answer_is_scored(self):
        ex = example("native_elliptic_key_recall")
        docs, labels, splits = ex["dataset"]()
        groups = defaultdict(list)
        self.assertEqual(len(docs), len(labels))
        self.assertEqual(len(docs), 60)
        for doc, targets in zip(docs, labels):
            self.assertEqual(len(doc), ex["CONTEXT"])
            self.assertEqual(len(doc), len(targets))
            q = doc.index(ex["QUERY"])
            self.assertEqual(doc[q + 1], doc[0])
            self.assertEqual(
                [(i, y) for i, y in enumerate(targets) if y != -100], [(q + 1, doc[0])]
            )
            groups[tuple(doc[1:q])].append(doc[0])
        for keys in groups.values():
            self.assertCountEqual(keys, ex["KEYS"])
        order = splits["new order"]
        self.assertEqual(len(set(order)), 8)
        self.assertTrue(set(order).isdisjoint(groups))
        self.assertEqual(splits["new tokens"], [tuple(x + 4 for x in b) for b in order])
        for bridge in splits["new tokens"]:
            self.assertTrue(set(bridge).isdisjoint(x for doc in docs for x in doc))

        class ReadFirst:
            def forward(self, prefix, shape, *, last_only):
                if prefix[1:] != [*order[0], ex["QUERY"]] or shape != [1, len(prefix)]:
                    raise AssertionError("prompt must stop at the query")
                if not last_only:
                    raise AssertionError("only score the query row")
                output = Mock()
                output.values.return_value = [float(k == prefix[0]) for k in range(13)]
                return output

        self.assertEqual(ex["recall"](ReadFirst(), order[:1]), (4, 1, 2.0))

        # A non-key wins every prompt. Restricting argmax to the keys
        # would incorrectly award at least one hit on this row.
        non_key = Mock()
        non_key.forward.return_value.values.return_value = [0.0] * 12 + [1.0]
        self.assertEqual(ex["recall"](non_key, order[:1]), (0, 0, 0.0))

        invalid = Mock()
        for last in [float("nan"), float("-inf"), float("inf")]:
            invalid.forward.return_value.values.return_value = [1.0] + [0.0] * 11 + [last]
            with self.assertRaisesRegex(ValueError, "finite"):
                ex["recall"](invalid, order[:1])
        invalid.forward.return_value.values.return_value = [1.0] * 12
        with self.assertRaisesRegex(ValueError, "complete"):
            ex["recall"](invalid, order[:1])

    def test_recall_changes_only_the_adapter_and_local_cannot_see_the_key(self):
        ex = example("native_elliptic_key_recall")
        if ex["st"].build_info()["features"].get("nn") is False:
            self.skipTest("native model training requires nn")
        base = ex["frozen_model"]()
        identity = base.base_model_identity
        docs, labels, splits = ex["dataset"]()
        specs = []
        for causal in (False, True):
            start = ex["adapter"](base, causal)
            specs.append(json.loads(start.to_json())["placements"])
            model, scored = ex["train"](base, causal, docs, labels, epochs=3)
            self.assertEqual(scored, 60 * 3)
            self.assertEqual(model.base_model_identity, identity)
            self.assertIsNone(base.geometry_artifact_id)
            self.assertIsNotNone(model.geometry_artifact_id)
            self.assertNotEqual(model.geometry_artifact_id, start.artifact_id)
            end = model.geometry_artifact()
            if hasattr(start, "trainable_delta_l2"):
                delta = start.trainable_delta_l2(end)
            else:

                def values(artifact):
                    return [
                        v
                        for site in json.loads(artifact.to_json())["placements"]
                        for t in site["tensors"]
                        if t["requires_grad"]
                        for v in t["values"]
                    ]

                delta = math.dist(values(start), values(end))
            self.assertTrue(math.isfinite(delta))
            self.assertGreater(delta, 0)
            for bridges in splits.values():
                hits, complete, swing = ex["recall"](model, bridges)
                self.assertTrue(math.isfinite(swing))
                if causal:
                    self.assertGreater(swing, 0.0)
                else:
                    self.assertEqual(swing, 0.0)
                    self.assertLessEqual(hits, len(bridges))
                    self.assertEqual(complete, 0)
                    for bridge in bridges:
                        prompts = [[k, *bridge, ex["QUERY"]] for k in ex["KEYS"]]
                        rows = [
                            model.forward(p, [1, len(p)], last_only=True).values() for p in prompts
                        ]
                        self.assertTrue(all(r == rows[0] for r in rows))
        self.assertEqual(len(specs[0]), ex["LAYERS"])
        self.assertEqual(len(specs[1]), ex["LAYERS"])
        for local, causal in zip(*specs):
            self.assertNotEqual(local["recipe"].pop("schema"), causal["recipe"].pop("schema"))
            self.assertEqual(local, causal)


if __name__ == "__main__":
    unittest.main()
