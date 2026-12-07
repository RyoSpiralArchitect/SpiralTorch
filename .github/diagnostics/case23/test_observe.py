"""CPU-only admission and single-call controls."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import observe as m


class Gates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.names = [m.CASE if i == 23 else f"other-{i}" for i in range(25)]
        self.raw = json.dumps({"cases":[{"name":n} for n in self.names],"train_batches":[1,2]}).encode()
        (self.root / "request.json").write_bytes(self.raw)
        for name,val in [("ROOT",self.root),("E",self.root),("REQ",m.sha(self.raw))]:
            p=patch.object(m,name,val); p.start(); self.addCleanup(p.stop)

    def test_image_denial_preserved_before_execution(self):
        with patch.object(m,"current",return_value=dict(m.EXPECTED,build="other")), self.assertRaises(ValueError):
            m.admit()
        self.assertFalse(json.loads((self.root/"environment.json").read_text())["match"])
        self.assertFalse((self.root/"attempt.json").exists())

    def test_exact_request_and_single_dispatch(self):
        self.assertEqual(m.case_names(self.raw),self.names)
        with self.assertRaises(ValueError):
            m.case_names(self.raw+b" ")
        m.roster({"count":1,"ids":[9]},"9")
        for bad in ({"count":2,"ids":[9,10]},{"count":1,"ids":[10]}):
            with self.assertRaises(ValueError):
                m.roster(bad,"9")

    def test_wrong_archive_reason_survives_without_an_attempt(self):
        (self.root/"wheel.zip").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "wrong artifact: wheel.zip"):
            m.run_mode("prepare")
        self.assertEqual(json.loads((self.root/"prepare-failure.json").read_text()),
                         {"stage":"prepare","error":"ValueError","reason":"wrong artifact: wheel.zip"})
        self.assertFalse((self.root/"attempt.json").exists())

    def test_earlier_branch_dispatch_blocks_before_model(self):
        (self.root/"roster.json").write_text('{"count":2,"ids":[5,9]}')
        with patch.dict(os.environ, GITHUB_RUN_ID="9"), self.assertRaises(ValueError):
            m.run_mode("roster")
        self.assertTrue((self.root/"roster-failure.json").is_file())
        self.assertFalse((self.root/"attempt.json").exists())

    def mock_study(self, adapter="Metal", status="completed"):
        native=(self.root/"native.so").resolve()
        study=MagicMock(request_sha256=m.REQ)
        rows=[{"name":name,"training":[{"revision":1},{"revision":2}]} for name in self.names]
        result=NS(run_outcome_json=json.dumps(dict(status=status,all_cases_completed=True,release_ready=False,
            capture_status="copies_submitted",request_sha256=m.REQ,case=m.CASE,requested_before_update=2,start_after_update=0,
            resume_checkpoint_json_sha256=None,report={"cases":rows})),
            read_diagnostic_json=MagicMock(return_value=json.dumps(dict(parameter_revision="1",release_ready=False,graphs=[{}]))))
        study.run_wgpu_with_forward_diagnostic.return_value=result
        st=MagicMock()
        st.nn.ByteCorpusStudy.from_json.return_value=study
        st.wgpu.WgpuTensorDevice.create.return_value.adapter_info.return_value=dict(backend=adapter,device_type="IntegratedGpu",name="Apple Paravirtual device")
        patches=[patch.dict(sys.modules,{"spiraltorch":st,"spiraltorch.spiraltorch":NS(__file__=str(native))}),
                 patch.object(m,"check_package",return_value=native),patch.object(m,"current",return_value=m.EXPECTED)]
        for p in patches:
            p.start(); self.addCleanup(p.stop)
        return study,result

    def test_single_full_order_call_and_one_read(self):
        study,result=self.mock_study()
        m.execute()
        study.run_wgpu_with_forward_diagnostic.assert_called_once_with(m.CASE,2,max_bytes=m.BOUND)
        result.read_diagnostic_json.assert_called_once_with()
        self.assertTrue((self.root/"graph.json").is_file())

    def test_wrong_device_never_starts_study(self):
        study,_=self.mock_study("Vulkan")
        with self.assertRaises(ValueError):
            m.execute()
        study.run_wgpu_with_forward_diagnostic.assert_not_called()
        self.assertFalse((self.root/"attempt.json").exists())

    def test_failed_observation_preserves_outcome_without_rerun(self):
        study,result=self.mock_study(status="error")
        with self.assertRaises(ValueError):
            m.execute()
        self.assertEqual(study.run_wgpu_with_forward_diagnostic.call_count,1)
        result.read_diagnostic_json.assert_called_once_with()
        self.assertTrue((self.root/"outcome.json").is_file())
        self.assertTrue((self.root/"graph.json").is_file())


if __name__=="__main__":
    unittest.main()
