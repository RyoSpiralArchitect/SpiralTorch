import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inspect_byte_embedding_support as inspect


def fixture(version=10):
    settings = {
        "kind": inspect.optimizer.ADAMW,
        "beta1": 0.5,
        "beta2": 0.75,
        "epsilon": 0.001,
        "weight_decay": 0.0,
        "geometry_weight_decay": 0.0,
    }
    req = {
        "schema": f"spiraltorch.byte_corpus.request.v{version}",
        "design_schema": inspect.study.REQUEST,
        "config": {"batch": 1, "steps": 2, "width": 2},
        "rate": 0.01,
        "optimizer": settings,
        "train_documents": [[1, 2, 99], [2, 3, 98]],
        "train_batches": [[[0, 0]], [[1, 0]]],
        "cases": [
            {
                "name": "private-demo",
                "seed": 7,
                "parameters": [
                    {
                        "name": "token_embedding",
                        "shape": [256, 2],
                        "values": [0.0] * 512,
                    }
                ],
            }
        ],
    }
    if version == 10:
        req["gradient_clip"] = {"kind": inspect.clip.DISABLED}
    sha = inspect.study.digest(inspect.study.encoded(req))
    recipe = inspect.optimizer.recipe(req)
    state = {k: recipe[k] for k in ("beta1", "beta2", "epsilon")}
    state["slots"] = [
        {"shape": [256, 2], "steps": 2, "first": [0.0] * 512, "second": [0.0] * 512}
    ]
    baseline = {
        "schema": f"spiraltorch.byte_corpus.result.v{version}",
        "request_sha256": sha,
        "engine": "spiraltorch",
        "design_schema": req["design_schema"],
        "optimizer": recipe,
        "cases": [
            {
                "name": "private-demo",
                "seed": 7,
                "training": [{"revision": 1}, {"revision": 2}],
                "optimizer_state": state,
            }
        ],
    }
    if version == 10:
        baseline["gradient_clip"] = req["gradient_clip"]
    return req, sha, baseline, copy.deepcopy(baseline)


class SupportTests(unittest.TestCase):
    def test_bit_words_and_target_exclusion(self):
        args = fixture()
        left, right = (r["cases"][0]["optimizer_state"]["slots"][0] for r in args[2:])
        left["first"][2] = -0.0
        right["second"][4] = 0.3
        right["first"][6] = right["second"][6] = 0.5
        left["first"][198] = right["first"][198] = 1.0
        result = inspect.compare(*args, 0)
        groups = result["token_rows"]
        self.assertEqual(
            [groups[name]["rows"] for name in inspect.GROUPS], [253, 1, 1, 1]
        )
        self.assertEqual(
            [groups[name]["different_either"] for name in inspect.GROUPS], [0, 1, 1, 1]
        )
        self.assertEqual(groups["first_only"]["different_second"], 0)
        self.assertEqual(groups["both"]["different_first"], 0)
        self.assertEqual(groups["second_only"]["different_second"], 1)
        self.assertEqual(result["unvisited_not_positive_zero"], {"left": 1, "right": 1})
        self.assertNotIn("private-demo", json.dumps(result))

    def test_repeats_and_multiple_windows(self):
        req = fixture()[0]
        req.update(
            train_documents=[[7, 7, 55], [9, 7, 56]],
            train_batches=[[[0, 0], [0, 0]], [[1, 0], [1, 0]]],
        )
        req["config"]["batch"] = 2
        support = inspect.support(req)
        self.assertEqual(
            (support[7], support[9], support[55], support[56]), (3, 2, 0, 0)
        )
        self.assertEqual(support.count(0), 254)

    def test_sign_change_requires_two_nonzero_binary32_first_moments(self):
        args = fixture()
        a, b = (r["cases"][0]["optimizer_state"]["slots"][0]["first"] for r in args[2:])
        # Signed zero and a negative subnormal versus zero are word
        # differences, not two nonzero moments of opposite sign.
        a[2:4], b[2:4] = [-0.0, -(2.0**-149)], [0.0, 0.0]
        a[4], b[4] = -(2.0**-149), 2.0**-149
        a[6:8], b[6:8] = [-0.25, 1.0], [0.25, 1.0 + 2.0**-25]
        groups = inspect.compare(*args, 0)["token_rows"]
        self.assertEqual(groups["first_only"]["different_first"], 2)
        self.assertEqual(groups["first_only"]["opposite_nonzero_first"], 0)
        self.assertEqual(groups["both"]["opposite_nonzero_first"], 1)
        self.assertEqual(groups["second_only"]["different_first"], 1)
        self.assertEqual(groups["second_only"]["opposite_nonzero_first"], 1)

    def test_rejects_underflow_before_counting_sign_changes(self):
        for arm in (2, 3):
            for value in (-(2.0**-150), 2.0**-150):
                with self.subTest(arm=arm, value=value):
                    args = fixture()
                    args[arm]["cases"][0]["optimizer_state"]["slots"][0]["first"][2] = value
                    with self.assertRaisesRegex(ValueError, "optimizer moment underflows"):
                        inspect.compare(*args, 0)

    def test_identical_v9_is_not_a_resume_verdict(self):
        result = inspect.compare(*fixture(9), 0)
        self.assertTrue(
            all(s["different_either"] == 0 for s in result["token_rows"].values())
        )
        self.assertNotIn("passed", result)

    def test_bad_window_and_limits(self):
        for update, config in [
            ([[[True, 0]], [[1, 0]]], {}),
            ([[[0, 1]], [[1, 0]]], {}),
            ([[[0, 0]]], {}),
            ([[[0, 0]], [[1, 0]]], {"steps": inspect.MAX_TOKEN_VISITS}),
        ]:
            req = fixture()[0]
            req["train_batches"] = update
            req["config"].update(config)
            with self.assertRaises(ValueError):
                inspect.support(req)

    def test_bad_case_receipt_clock_or_nonfinite(self):
        for mode in (
            "identity",
            "case",
            "seed",
            "clock",
            "history",
            "slot_shape",
            "nonfinite",
        ):
            with self.subTest(mode=mode):
                args = fixture()
                report = args[3]
                row = report["cases"][0]
                slot = row["optimizer_state"]["slots"][0]
                if mode == "identity":
                    report["request_sha256"] = "wrong"
                elif mode == "case":
                    row["name"] += "_other"
                elif mode == "seed":
                    row["seed"] += 1
                elif mode == "clock":
                    slot["steps"] = True
                elif mode == "history":
                    row["training"][0]["revision"] = True
                elif mode == "slot_shape":
                    slot["shape"] = [512, 1]
                else:
                    slot["first"][9] = float("nan")
                with self.assertRaises(ValueError):
                    inspect.compare(*args, 0)

    def test_duplicate_json_and_exact_request_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "request.json"
            req, sha, a, b = fixture()
            p.write_bytes(inspect.study.encoded(req) + b" ")
            decoded, different = inspect.read(p)
            self.assertNotEqual(sha, different)
            with self.assertRaises(ValueError):
                inspect.compare(decoded, different, a, b, 0)
            p.write_bytes(b'{"a":1,"a":2}')
            with self.assertRaises(ValueError):
                inspect.read(p)

    def test_cli_returns_hashes_but_no_input_or_moment_arrays(self):
        req, _, left, right = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, data in (("request", req), ("left", left), ("right", right)):
                path = Path(tmp) / (name + ".json")
                path.write_bytes(inspect.study.encoded(data))
                paths.append(path)
            cmd = [
                sys.executable,
                "-ISB",
                inspect.__file__,
                *paths,
                "--case-index",
                "0",
            ]
            run = subprocess.run(cmd, capture_output=True, check=True)
            receipt = json.loads(run.stdout)
            self.assertEqual(
                receipt["report_sha256"]["right"],
                inspect.study.digest(paths[2].read_bytes()),
            )
            self.assertNotIn(b"private-demo", run.stdout)
            self.assertNotIn(b"train_documents", run.stdout)
            paths[0].write_bytes(paths[0].read_bytes() + b" ")
            refused = subprocess.run(cmd, capture_output=True)
            self.assertEqual((refused.returncode, refused.stdout), (2, b""))


if __name__ == "__main__":
    unittest.main()
