"""Missing login metadata must not make the Python package unimportable."""
import hashlib
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


META = Path(__file__).resolve().parents[1] / "spiraltorch" / "_meta.py"


class BuildUserTests(unittest.TestCase):
    def test_optional_login_and_fingerprint(self):
        for error in (None, OSError(), KeyError(), ImportError()):
            with self.subTest(error=type(error).__name__):
                with patch("getpass.getuser", side_effect=error, return_value="fixture"):
                    namespace = runpy.run_path(str(META))
                expected = "fixture" if error is None else None
                raw = namespace["BUILD_MANIFEST_JSON"]
                self.assertEqual(namespace["BUILD_MANIFEST"]["user"], expected)
                self.assertEqual(json.loads(raw)["user"], expected)
                self.assertEqual(namespace["BUILD_FINGERPRINT"],
                                 "sha256:" + hashlib.sha256(raw.encode()).hexdigest())


if __name__ == "__main__":
    unittest.main()
