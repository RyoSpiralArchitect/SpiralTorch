import copy
import json
from pathlib import Path
import runpy
import tempfile
import unittest

P=runpy.run_path(str(Path(__file__).with_name("native_lm_release_profile.py")))
SOURCE=Path("/example/source")
HEAD="a"*40

class ProfileTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.rt=Path(tmp.name)
        self.rows=[]
        for k,rel in P["CRATES"].items():
            binding=k=="spiraltorch"
            self.rows.append(dict(reason="compiler-artifact",manifest_path=str(SOURCE/rel/"Cargo.toml"),
                target=dict(name=k,kind=["cdylib" if binding else "lib"],crate_types=["cdylib" if binding else "lib"]),
                features=sorted(P["FEATURES"]) if binding else [],filenames=["/build/release/libspiraltorch.so"] if binding else [],
                profile=dict(opt_level="3",debug_assertions=False,test=False)))
        self.rows.append(dict(reason="build-finished",success=True))
    def log(self,rows):
        log=self.rt/"cargo-messages.jsonl";log.write_text("".join(json.dumps(x)+"\n" for x in rows));return log
    def test_success_covers_all_numerical_crates(self):
        profiles,path=P["audit_messages"](self.log(self.rows),SOURCE)
        self.assertEqual(set(profiles),set(P["CRATES"]));self.assertEqual(path.name,"libspiraltorch.so")
    def test_missing_receipt_stops_before_any_model_load(self):
        with self.assertRaisesRegex(ValueError,"missing release profile"):P["verify"](self.rt,HEAD)
    def test_release_name_does_not_cover_unoptimized_binding_or_core(self):
        for i in range(4):
            with self.subTest(i=i):
                rows=copy.deepcopy(self.rows);rows[i]["profile"]["opt_level"]="0"
                with self.assertRaisesRegex(ValueError,"non-release"):P["audit_messages"](self.log(rows),SOURCE)
    def test_missing_duplicate_unsuccessful_cross_tree_and_wrong_features(self):
        for change in (lambda x:x.pop(1),lambda x:x.append(x[2]),lambda x:x[-1].update(success=False),
                       lambda x:x[1].update(manifest_path="/different/Cargo.toml"),
                       lambda x:x[0]["features"].remove("cpu"),lambda x:x[0]["features"].append("wgpu"),
                       lambda x:x[0]["profile"].update(debug_assertions=True),lambda x:x[0]["profile"].update(test=True)):
            rows=copy.deepcopy(self.rows);change(rows)
            with self.assertRaises(ValueError):P["audit_messages"](self.log(rows),SOURCE)
    def test_changed_message_bytes_extension_source_or_derived_profile_refuse(self):
        log=self.log(self.rows);profiles,_=P["audit_messages"](log,SOURCE)
        ext=self.rt/P["EXT"];ext.parent.mkdir(parents=True);ext.write_bytes(b"fixture-library")
        path=self.rt/"build-profile.json"
        m=dict(schema=P["FORMAT"],source_directory=str(SOURCE),source_commit=HEAD,
               extension_sha256=P["digest"](ext),cargo_messages_sha256=P["digest"](log),profiles=profiles,
               args=["cargo","build","--locked","--offline","--release","--no-default-features"])
        path.write_text(json.dumps(m));P["verify"](self.rt,HEAD)
        with self.assertRaisesRegex(ValueError,"source mismatch"):P["verify"](self.rt,"b"*40)
        m["profiles"]={};path.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,"profiles do not match"):P["verify"](self.rt,HEAD)
        m["profiles"]=profiles;path.write_text(json.dumps(m));ext.write_bytes(b"different-library")
        with self.assertRaisesRegex(ValueError,"extension differs"):P["verify"](self.rt,HEAD)
        with log.open("ab") as fp:fp.write(b"\n")
        with self.assertRaisesRegex(ValueError,"changed Cargo"):P["verify"](self.rt,HEAD)

if __name__=="__main__":unittest.main()
