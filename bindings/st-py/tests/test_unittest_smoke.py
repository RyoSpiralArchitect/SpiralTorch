import contextlib
import json
import os
import shutil
import textwrap
import time
import unittest
import uuid
from pathlib import Path

import spiraltorch as st  # noqa: E402
import spiraltorch.runtime_imports as runtime_imports  # noqa: E402

_TEST_TMP_ROOT = Path(__file__).resolve().parent


@contextlib.contextmanager
def _temp_dir(prefix: str) -> str:
    """Create a short-lived writable directory for tests.

    Python's `tempfile` uses mode=0o700 for directories; on Windows with Python
    3.14 this can yield ACLs that deny file creation in this environment.
    """

    path = _TEST_TMP_ROOT / f"{prefix}_{uuid.uuid4().hex}"
    os.mkdir(path)
    try:
        yield str(path)
    finally:
        shutil.rmtree(path, ignore_errors=True)


class SpiralTorchSmokeTest(unittest.TestCase):
    def test_hf_adapter_executor_generation_plan_exports(self) -> None:
        expected = [
            "HF_ADAPTER_CONTINUATION_EXECUTOR_GENERATION_PLAN_SCHEMA",
            "hf_adapter_continuation_executor_generation_plan_lines",
            "hf_adapter_continuation_executor_generation_plan_report",
        ]
        stub = Path(st.__file__).resolve().with_name("__init__.pyi").read_text(
            encoding="utf-8"
        )
        for name in expected:
            with self.subTest(name=name):
                self.assertTrue(hasattr(st, name))
                self.assertIn(name, st.__all__)
                self.assertIn(name, stub)
        self.assertEqual(
            st.HF_ADAPTER_CONTINUATION_EXECUTOR_GENERATION_PLAN_SCHEMA,
            "spiraltorch.hf_adapter_continuation_executor_generation_plan.v1",
        )

    def test_runtime_import_preflight_top_level_exports(self) -> None:
        report = st.runtime_import_preflight_report(
            runtime_imports=["math"],
            required_runtime_imports=["math"],
        )
        self.assertTrue(report["runtime_import_preflight_passed"])
        self.assertEqual(report["runtime_imports_imported"], "math")
        self.assertIn("runtime_import_preflight_report", st.__all__)

        lines = st.runtime_import_preflight_summary_lines(report)
        self.assertTrue(any("passed=True" in line for line in lines))

        expected_helpers = [
            "RUNTIME_IMPORT_INSTALL_HINTS",
            "runtime_import_install_hint",
            "runtime_import_names_from_source",
            "runtime_import_probe_fields",
            "runtime_import_required_gate_fields",
            "runtime_imports_from_source",
            "required_runtime_imports_from_source",
        ]
        for helper in expected_helpers:
            with self.subTest(helper=helper):
                self.assertTrue(hasattr(st, helper))
                self.assertIn(helper, st.__all__)
                self.assertIs(getattr(st, helper), getattr(runtime_imports, helper))

        source = {
            "runtime_import_presets": ["hf-runtime"],
            "required_runtime_imports": ["math"],
        }
        self.assertEqual(
            st.runtime_import_names_from_source(source),
            ["transformers", "torch", "tokenizers", "math"],
        )
        self.assertEqual(
            st.runtime_import_install_hint("transformers"),
            "pip install transformers",
        )

    def test_plugin_tensor_op(self) -> None:
        events: list[dict] = []
        sub_id = st.plugin.subscribe("TensorOp", lambda e: events.append(e))
        a = st.Tensor.rand(2, 2, seed=1)
        b = st.Tensor.rand(2, 2, seed=2)
        _ = a.add(b)
        st.plugin.unsubscribe("TensorOp", sub_id)
        self.assertTrue(events)
        self.assertEqual(events[-1]["type"], "TensorOp")

    def test_plugin_clear_listeners(self) -> None:
        st.plugin.clear_listeners()

        id_epoch = st.plugin.subscribe("EpochStart", lambda _: None)
        id_any = st.plugin.subscribe("*", lambda _: None)

        self.assertEqual(st.plugin.clear_listeners("EpochStart", strict=True), 1)
        self.assertFalse(st.plugin.unsubscribe("EpochStart", id_epoch))
        self.assertTrue(st.plugin.unsubscribe("*", id_any))

        id_init = st.plugin.subscribe("SystemInit", lambda _: None)
        id_any2 = st.plugin.subscribe("*", lambda _: None)

        self.assertEqual(st.plugin.clear_listeners(strict=True), 2)
        self.assertFalse(st.plugin.unsubscribe("SystemInit", id_init))
        self.assertFalse(st.plugin.unsubscribe("*", id_any2))

        with self.assertRaises(ValueError):
            st.plugin.clear_listeners(strict=True)

    def test_plugin_publish_report(self) -> None:
        event_type = f"DispatchReport_{uuid.uuid4().hex}"
        events: list[dict] = []
        subscription_id = st.plugin.subscribe(event_type, events.append)
        try:
            report = st.plugin.publish_report(event_type, {"ok": True})
        finally:
            st.plugin.unsubscribe(event_type, subscription_id)

        self.assertEqual(report["event_type"], event_type)
        self.assertTrue(report["ok"])
        self.assertEqual(report["matched"], 1)
        self.assertEqual(report["delivered"], 1)
        self.assertEqual(report["panicked"], 0)
        self.assertEqual(report["failures"], [])
        self.assertEqual(events[-1]["payload"], {"ok": True})

    def test_plugin_unregister_service(self) -> None:
        name = f"demo_service_{uuid.uuid4().hex}"
        st.plugin.register_service(name, {"ok": True})
        self.assertIn(name, st.plugin.list_services())
        self.assertIsNotNone(st.plugin.get_service(name))

        removed = st.plugin.unregister_service(name)
        self.assertTrue(removed)
        self.assertNotIn(name, st.plugin.list_services())
        self.assertIsNone(st.plugin.get_service(name))
        self.assertFalse(st.plugin.unregister_service(name))

    def test_plugin_clear_services(self) -> None:
        prefix = f"demo_prefix_{uuid.uuid4().hex}."
        name_a = f"{prefix}a"
        name_b = f"{prefix}b"
        other = f"demo_other_{uuid.uuid4().hex}"

        try:
            st.plugin.register_service(name_a, 1)
            st.plugin.register_service(name_b, 2)
            st.plugin.register_service(other, 3)

            removed = st.plugin.clear_services(prefix=prefix, strict=True)
            self.assertIn(name_a, removed)
            self.assertIn(name_b, removed)
            self.assertNotIn(other, removed)
            self.assertIsNone(st.plugin.get_service(name_a))
            self.assertIsNone(st.plugin.get_service(name_b))
            self.assertIsNotNone(st.plugin.get_service(other))

            removed2 = st.plugin.clear_services(strict=True)
            self.assertIn(other, removed2)
            self.assertIsNone(st.plugin.get_service(other))
        finally:
            for name in (name_a, name_b, other):
                try:
                    st.plugin.unregister_service(name)
                except Exception:
                    pass

    def test_plugin_config_helpers(self) -> None:
        prefix = f"demo_cfg_{uuid.uuid4().hex}."
        key_a = f"{prefix}a"
        key_b = f"{prefix}b"
        other = f"demo_cfg_other_{uuid.uuid4().hex}"

        st.plugin.set_config(key_a, "1")
        st.plugin.set_config(key_b, "2")
        st.plugin.set_config(other, "x")

        snapshot = st.plugin.list_config(prefix=prefix)
        self.assertEqual(snapshot.get(key_a), "1")
        self.assertEqual(snapshot.get(key_b), "2")
        self.assertNotIn(other, snapshot)

        self.assertTrue(st.plugin.unset_config(key_a))
        self.assertFalse(st.plugin.unset_config(key_a))
        self.assertIsNone(st.plugin.get_config(key_a))

        removed = st.plugin.clear_config(prefix=prefix, strict=True)
        self.assertIn(key_b, removed)
        self.assertIsNone(st.plugin.get_config(key_b))
        self.assertEqual(st.plugin.get_config(other), "x")

        removed2 = st.plugin.clear_config(strict=True)
        self.assertIn(other, removed2)
        self.assertIsNone(st.plugin.get_config(other))

    def test_module_trainer_smoke(self) -> None:
        trainer = st.nn.ModuleTrainer(
            backend="cpu",
            curvature=-1.0,
            hyper_learning_rate=1e-2,
            fallback_learning_rate=1e-2,
        )
        schedule = trainer.roundtable(
            2,
            1,
            st.nn.RoundtableConfig(top_k=1, mid_k=1, bottom_k=1, here_tolerance=1e-5),
        )
        model = st.nn.Sequential()
        model.add(st.nn.Linear("l1", 2, 1))
        model.attach_hypergrad(curvature=-1.0, learning_rate=1e-2)
        loss = st.nn.MeanSquaredError()
        x = st.Tensor.rand(2, 2, seed=3)
        y = st.Tensor.rand(2, 1, seed=4)
        stats = trainer.train_epoch(model, loss, [(x, y)], schedule)
        self.assertEqual(stats.batches, 1)

    def test_ops_register_execute(self) -> None:
        @st.ops.signature(2, 1)
        def forward(inputs):
            return [inputs[0].add(inputs[1])]

        st.ops.unregister("py_add")
        st.ops.register("py_add", forward, description="python add operator", backends=["python"])
        a = st.Tensor.rand(1, 1, seed=5)
        b = st.Tensor.rand(1, 1, seed=6)
        out = st.ops.execute("py_add", a, b, return_single=True)
        desc = st.ops.describe("py_add")
        self.assertIsInstance(out, st.Tensor)
        self.assertIn("py_add", desc)

    def test_plugin_record_jsonl(self) -> None:
        with _temp_dir("tmp_jsonl") as tmp:
            path = f"{tmp}/events.jsonl"
            with st.plugin.record(path, event_types="TensorOp"):
                a = st.Tensor.rand(1, 1, seed=7)
                b = st.Tensor.rand(1, 1, seed=8)
                _ = a.add(b)
            with open(path, "r", encoding="utf-8") as handle:
                lines = [line for line in handle.read().splitlines() if line]
        self.assertTrue(lines)
        event = json.loads(lines[-1])
        self.assertEqual(event["type"], "TensorOp")

    def test_python_plugin_registry(self) -> None:
        class DemoPlugin:
            def __init__(self) -> None:
                self.events: list[dict] = []
                self.loaded = False
                self.unloaded = False
                self.service: dict[str, object] = {"ok": True}

            def metadata(self) -> dict:
                return {
                    "id": "demo_py_plugin",
                    "version": "0.0.1",
                    "name": "Demo Python Plugin",
                    "capabilities": ["Telemetry", "Custom:python-demo"],
                    "metadata": {"lang": "py"},
                }

            def on_load(self) -> None:
                self.loaded = True
                st.plugin.set_config("demo_py_plugin.key", "demo-value")
                st.plugin.register_service("demo_py_plugin.service", self.service)

            def on_unload(self) -> None:
                self.unloaded = True

            def on_event(self, event: dict) -> None:
                self.events.append(event)

        plugin = DemoPlugin()
        plugin_id = st.plugin.register_python_plugin(plugin)
        self.assertEqual(plugin_id, "demo_py_plugin")
        self.assertTrue(plugin.loaded)
        self.assertIn(plugin_id, st.plugin.list_plugins())

        meta = st.plugin.plugin_metadata(plugin_id)
        self.assertIsInstance(meta, dict)
        self.assertEqual(meta["id"], plugin_id)
        self.assertEqual(meta["version"], "0.0.1")
        self.assertIn("Telemetry", meta.get("capabilities", []))

        hits = st.plugin.find_by_capability("Telemetry")
        self.assertIn(plugin_id, hits)

        self.assertEqual(st.plugin.get_config("demo_py_plugin.key"), "demo-value")
        self.assertIn("demo_py_plugin.service", st.plugin.list_services())
        service = st.plugin.get_service("demo_py_plugin.service")
        self.assertIs(service, plugin.service)

        plugin.events.clear()
        st.plugin.publish("DemoEvent", {"x": 1})
        self.assertTrue(plugin.events)
        self.assertEqual(plugin.events[-1]["type"], "DemoEvent")
        self.assertEqual(plugin.events[-1]["payload"]["x"], 1)

        st.plugin.unregister_plugin(plugin_id)
        self.assertTrue(plugin.unloaded)
        self.assertNotIn(plugin_id, st.plugin.list_plugins())

    def test_python_plugin_unload_failure_does_not_leave_zombie(self) -> None:
        plugin_id = f"demo_unload_failure_{uuid.uuid4().hex}"

        class FailingUnloadPlugin:
            def metadata(self) -> dict:
                return {"id": plugin_id, "version": "0.0.1"}

            def on_unload(self) -> None:
                raise RuntimeError("intentional unload failure")

        st.plugin.register_python_plugin(FailingUnloadPlugin())
        with self.assertRaisesRegex(RuntimeError, "intentional unload failure"):
            st.plugin.unregister_plugin(plugin_id)

        self.assertNotIn(plugin_id, st.plugin.list_plugins())
        replacement = FailingUnloadPlugin()
        self.assertEqual(st.plugin.register_python_plugin(replacement), plugin_id)
        self.assertIn(plugin_id, st.plugin.list_plugins())

        # The replacement intentionally fails too; the registry should still be clean.
        with self.assertRaises(RuntimeError):
            st.plugin.unregister_plugin(plugin_id)
        self.assertNotIn(plugin_id, st.plugin.list_plugins())

    def test_python_plugin_load_path(self) -> None:
        plugin_id = f"demo_path_plugin_{uuid.uuid4().hex}"
        plugin_source = textwrap.dedent(
            f"""
            import spiraltorch as st

            class PathPlugin:
                def __init__(self) -> None:
                    self.events = []

                def metadata(self) -> dict:
                    return {{
                        "id": "{plugin_id}",
                        "version": "0.0.1",
                        "capabilities": ["Telemetry"],
                    }}

                def on_load(self) -> None:
                    st.plugin.register_service("{plugin_id}.instance", self)

                def on_event(self, event: dict) -> None:
                    self.events.append(event)

            plugin = PathPlugin()
            """
        )

        with _temp_dir("tmp_path") as tmp:
            plugin_path = f"{tmp}/path_plugin.py"
            with open(plugin_path, "w", encoding="utf-8") as handle:
                handle.write(plugin_source)

            loaded = st.plugin.load_path(tmp, recursive=False, strict=True)
            self.assertIn(plugin_id, loaded)

            meta = st.plugin.plugin_metadata(plugin_id)
            self.assertIsInstance(meta, dict)
            self.assertIsInstance(meta.get("metadata"), dict)
            extra = meta["metadata"]
            self.assertEqual(extra.get("spiraltorch.source"), "path")
            self.assertEqual(Path(extra["spiraltorch.source_path"]).resolve(), Path(plugin_path).resolve())
            self.assertTrue(str(extra["spiraltorch.source_module"]).startswith("spiraltorch_path_plugin_"))

            plugin = st.plugin.get_service(f"{plugin_id}.instance")
            self.assertIsNotNone(plugin)

            st.plugin.publish("FromPath", {"v": 123})
            self.assertTrue(plugin.events)
            self.assertEqual(plugin.events[-1]["type"], "FromPath")
            self.assertEqual(plugin.events[-1]["payload"]["v"], 123)

            st.plugin.unregister_plugin(plugin_id)
            self.assertNotIn(plugin_id, st.plugin.list_plugins())

    def test_python_plugin_unload_path(self) -> None:
        plugin_id = f"demo_unload_path_{uuid.uuid4().hex}"
        plugin_source = textwrap.dedent(
            f"""
            class DemoUnloadPlugin:
                def metadata(self) -> dict:
                    return {{
                        "id": "{plugin_id}",
                        "version": "0.0.1",
                    }}

            plugin = DemoUnloadPlugin()
            """
        )

        try:
            with _temp_dir("tmp_unload") as tmp:
                plugin_path = f"{tmp}/unload_plugin.py"
                with open(plugin_path, "w", encoding="utf-8") as handle:
                    handle.write(plugin_source)

                loaded = st.plugin.load_path(plugin_path, recursive=False, strict=True)
                self.assertIn(plugin_id, loaded)
                self.assertIn(plugin_id, st.plugin.list_plugins())

                unloaded = st.plugin.unload_path(plugin_path, strict=True)
                self.assertIn(plugin_id, unloaded)
                self.assertNotIn(plugin_id, st.plugin.list_plugins())
        finally:
            try:
                st.plugin.unregister_plugin(plugin_id)
            except Exception:
                pass

    def test_python_plugin_unload_all_dependency_order(self) -> None:
        plugin_a_id = f"demo_unload_all_a_{uuid.uuid4().hex}"
        plugin_b_id = f"demo_unload_all_b_{uuid.uuid4().hex}"

        class PluginA:
            def __init__(self):
                self.unloaded = False

            def metadata(self) -> dict:
                return {"id": plugin_a_id, "version": "0.0.1"}

            def on_unload(self) -> None:
                self.unloaded = True

        class PluginB:
            def __init__(self):
                self.unloaded = False

            def metadata(self) -> dict:
                return {
                    "id": plugin_b_id,
                    "version": "0.0.1",
                    "dependencies": {plugin_a_id: ">=0"},
                }

            def on_unload(self) -> None:
                self.unloaded = True

        plugin_a = PluginA()
        plugin_b = PluginB()

        try:
            st.plugin.register_python_plugin(plugin_a, replace=True)
            st.plugin.register_python_plugin(plugin_b, replace=True)
            self.assertIn(plugin_a_id, st.plugin.list_plugins())
            self.assertIn(plugin_b_id, st.plugin.list_plugins())

            unloaded = st.plugin.unload_all(strict=True)
            self.assertIn(plugin_a_id, unloaded)
            self.assertIn(plugin_b_id, unloaded)
            self.assertLess(unloaded.index(plugin_b_id), unloaded.index(plugin_a_id))
            self.assertNotIn(plugin_a_id, st.plugin.list_plugins())
            self.assertNotIn(plugin_b_id, st.plugin.list_plugins())
            self.assertTrue(getattr(plugin_a, "unloaded", False))
            self.assertTrue(getattr(plugin_b, "unloaded", False))
        finally:
            for plugin_id in (plugin_b_id, plugin_a_id):
                try:
                    st.plugin.unregister_plugin(plugin_id)
                except Exception:
                    pass

    def test_python_plugin_shutdown_dependency_order(self) -> None:
        plugin_a_id = f"demo_shutdown_a_{uuid.uuid4().hex}"
        plugin_b_id = f"demo_shutdown_b_{uuid.uuid4().hex}"
        unload_log: list[str] = []

        class PluginA:
            def metadata(self) -> dict:
                return {"id": plugin_a_id, "version": "0.0.1"}

            def on_unload(self) -> None:
                unload_log.append(plugin_a_id)

        class PluginB:
            def metadata(self) -> dict:
                return {
                    "id": plugin_b_id,
                    "version": "0.0.1",
                    "dependencies": {plugin_a_id: ">=0"},
                }

            def on_unload(self) -> None:
                unload_log.append(plugin_b_id)

        try:
            st.plugin.register_python_plugin(PluginA(), replace=True)
            st.plugin.register_python_plugin(PluginB(), replace=True)
            self.assertIn(plugin_a_id, st.plugin.list_plugins())
            self.assertIn(plugin_b_id, st.plugin.list_plugins())

            st.plugin.shutdown()
            self.assertLess(unload_log.index(plugin_b_id), unload_log.index(plugin_a_id))
            self.assertNotIn(plugin_a_id, st.plugin.list_plugins())
            self.assertNotIn(plugin_b_id, st.plugin.list_plugins())
        finally:
            for plugin_id in (plugin_b_id, plugin_a_id):
                try:
                    st.plugin.unregister_plugin(plugin_id)
                except Exception:
                    pass

    def test_python_plugin_unregister_safe_dependency_order(self) -> None:
        plugin_a_id = f"demo_unregister_safe_a_{uuid.uuid4().hex}"
        plugin_b_id = f"demo_unregister_safe_b_{uuid.uuid4().hex}"
        plugin_c_id = f"demo_unregister_safe_c_{uuid.uuid4().hex}"

        class PluginA:
            def __init__(self):
                self.unloaded = False

            def metadata(self) -> dict:
                return {"id": plugin_a_id, "version": "0.0.1"}

            def on_unload(self) -> None:
                self.unloaded = True

        class PluginB:
            def __init__(self):
                self.unloaded = False

            def metadata(self) -> dict:
                return {
                    "id": plugin_b_id,
                    "version": "0.0.1",
                    "dependencies": {plugin_a_id: ">=0"},
                }

            def on_unload(self) -> None:
                self.unloaded = True

        class PluginC:
            def __init__(self):
                self.unloaded = False

            def metadata(self) -> dict:
                return {
                    "id": plugin_c_id,
                    "version": "0.0.1",
                    "dependencies": {plugin_b_id: ">=0"},
                }

            def on_unload(self) -> None:
                self.unloaded = True

        a = PluginA()
        b = PluginB()
        c = PluginC()

        try:
            st.plugin.register_python_plugin(a, replace=True)
            st.plugin.register_python_plugin(b, replace=True)
            st.plugin.register_python_plugin(c, replace=True)

            unloaded = st.plugin.unregister_safe(plugin_a_id, strict=True)
            self.assertIn(plugin_a_id, unloaded)
            self.assertIn(plugin_b_id, unloaded)
            self.assertIn(plugin_c_id, unloaded)
            self.assertLess(unloaded.index(plugin_c_id), unloaded.index(plugin_b_id))
            self.assertLess(unloaded.index(plugin_b_id), unloaded.index(plugin_a_id))

            self.assertNotIn(plugin_a_id, st.plugin.list_plugins())
            self.assertNotIn(plugin_b_id, st.plugin.list_plugins())
            self.assertNotIn(plugin_c_id, st.plugin.list_plugins())
            self.assertTrue(getattr(a, "unloaded", False))
            self.assertTrue(getattr(b, "unloaded", False))
            self.assertTrue(getattr(c, "unloaded", False))
        finally:
            for plugin_id in (plugin_c_id, plugin_b_id, plugin_a_id):
                try:
                    st.plugin.unregister_plugin(plugin_id)
                except Exception:
                    pass

    def test_python_plugin_dependency_graph_and_explain(self) -> None:
        plugin_a_id = f"demo_dep_graph_a_{uuid.uuid4().hex}"
        plugin_b_id = f"demo_dep_graph_b_{uuid.uuid4().hex}"
        plugin_c_id = f"demo_dep_graph_c_{uuid.uuid4().hex}"

        class PluginA:
            def metadata(self) -> dict:
                return {"id": plugin_a_id, "version": "0.0.1"}

        class PluginB:
            def metadata(self) -> dict:
                return {
                    "id": plugin_b_id,
                    "version": "0.0.1",
                    "dependencies": {plugin_a_id: ">=0"},
                }

        class PluginC:
            def metadata(self) -> dict:
                return {
                    "id": plugin_c_id,
                    "version": "0.0.1",
                    "dependencies": {plugin_b_id: ">=0"},
                }

        try:
            st.plugin.register_python_plugin(PluginA(), replace=True)
            st.plugin.register_python_plugin(PluginB(), replace=True)
            st.plugin.register_python_plugin(PluginC(), replace=True)

            graph = st.plugin.dependency_graph()
            self.assertEqual(graph.get(plugin_a_id), [])
            self.assertEqual(graph.get(plugin_b_id), [plugin_a_id])
            self.assertEqual(graph.get(plugin_c_id), [plugin_b_id])

            info_a = st.plugin.explain(plugin_a_id)
            self.assertEqual(info_a.get("plugin_id"), plugin_a_id)
            self.assertTrue(info_a.get("registered"))
            self.assertEqual(info_a.get("dependencies"), [])
            self.assertEqual(info_a.get("missing_dependencies"), [])
            self.assertEqual(info_a.get("direct_dependents"), [plugin_b_id])
            self.assertEqual(
                set(info_a.get("transitive_dependents", [])),
                {plugin_b_id, plugin_c_id},
            )

            info_b = st.plugin.explain(plugin_b_id)
            self.assertEqual(info_b.get("dependencies"), [plugin_a_id])
            self.assertEqual(info_b.get("direct_dependents"), [plugin_c_id])
            self.assertEqual(set(info_b.get("transitive_dependents", [])), {plugin_c_id})

            dot = st.plugin.dependency_dot(internal_only=True)
            self.assertIn("digraph SpiralTorchPluginDeps", dot)
            self.assertIn(f"\"{plugin_b_id}\" -> \"{plugin_a_id}\"", dot)
            self.assertIn(f"\"{plugin_c_id}\" -> \"{plugin_b_id}\"", dot)

            with self.assertRaises(ValueError):
                st.plugin.dependency_dot(rankdir="DIAGONAL")  # type: ignore[arg-type]

            summary = st.plugin.validate_dependencies(strict=True)
            self.assertTrue(summary.get("ok"))
            self.assertEqual(summary.get("missing"), {})
            self.assertEqual(summary.get("cycles"), [])
        finally:
            for plugin_id in (plugin_c_id, plugin_b_id, plugin_a_id):
                try:
                    st.plugin.unregister_plugin(plugin_id)
                except Exception:
                    pass

    def test_python_plugin_validate_dependencies_missing(self) -> None:
        dep_id = f"demo_dep_missing_dep_{uuid.uuid4().hex}"
        plugin_id = f"demo_dep_missing_plugin_{uuid.uuid4().hex}"

        class DepPlugin:
            def metadata(self) -> dict:
                return {
                    "id": dep_id,
                    "version": "0.0.1",
                }

        class DemoPlugin:
            def metadata(self) -> dict:
                return {
                    "id": plugin_id,
                    "version": "0.0.1",
                    "dependencies": {dep_id: ">=0"},
                }

        try:
            st.plugin.register_python_plugin(DepPlugin(), replace=True)
            st.plugin.register_python_plugin(DemoPlugin(), replace=True)
            st.plugin.unregister_plugin(dep_id)

            summary = st.plugin.validate_dependencies()
            self.assertFalse(summary.get("ok"))
            self.assertEqual(summary.get("missing", {}).get(plugin_id), [dep_id])

            with self.assertRaises(ValueError):
                st.plugin.validate_dependencies(strict=True)
        finally:
            for pid in (plugin_id, dep_id):
                try:
                    st.plugin.unregister_plugin(pid)
                except Exception:
                    pass

    def test_python_plugin_validate_dependencies_cycle(self) -> None:
        plugin_a_id = f"demo_dep_cycle_a_{uuid.uuid4().hex}"
        plugin_b_id = f"demo_dep_cycle_b_{uuid.uuid4().hex}"

        class PluginA:
            def metadata(self) -> dict:
                return {
                    "id": plugin_a_id,
                    "version": "0.0.1",
                    "dependencies": {plugin_b_id: ">=0"},
                }

        class PluginB0:
            def metadata(self) -> dict:
                return {
                    "id": plugin_b_id,
                    "version": "0.0.1",
                }

        class PluginB1:
            def metadata(self) -> dict:
                return {
                    "id": plugin_b_id,
                    "version": "0.0.2",
                    "dependencies": {plugin_a_id: ">=0"},
                }

        try:
            st.plugin.register_python_plugin(PluginB0(), replace=True)
            st.plugin.register_python_plugin(PluginA(), replace=True)
            st.plugin.register_python_plugin(PluginB1(), replace=True)

            summary = st.plugin.validate_dependencies()
            self.assertFalse(summary.get("ok"))
            self.assertEqual(summary.get("missing"), {})
            cycles = summary.get("cycles", [])
            self.assertTrue(cycles)
            self.assertTrue(any(set(cycle) == {plugin_a_id, plugin_b_id} for cycle in cycles))

            with self.assertRaises(ValueError):
                st.plugin.validate_dependencies(strict=True)
        finally:
            for plugin_id in (plugin_b_id, plugin_a_id):
                try:
                    st.plugin.unregister_plugin(plugin_id)
                except Exception:
                    pass

    def test_plugin_cli_validate_json(self) -> None:
        import io

        import spiraltorch.plugin_cli as plugin_cli

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = plugin_cli.main(["validate", "--json"])
        self.assertEqual(code, 0)

        payload = buf.getvalue().strip()
        self.assertTrue(payload)
        data = json.loads(payload)
        self.assertIn("ok", data)

    def test_python_plugin_reset(self) -> None:
        plugin_id = f"demo_reset_{uuid.uuid4().hex}"
        service = f"{plugin_id}.service"
        cfg_key = f"{plugin_id}.cfg"

        class DemoPlugin:
            def __init__(self):
                self.unloaded = False

            def metadata(self) -> dict:
                return {"id": plugin_id, "version": "0.0.1"}

            def on_load(self) -> None:
                st.plugin.register_service(service, self)
                st.plugin.set_config(cfg_key, "1")

            def on_unload(self) -> None:
                self.unloaded = True

        plugin = DemoPlugin()
        try:
            st.plugin.register_python_plugin(plugin, replace=True)
            self.assertIn(plugin_id, st.plugin.list_plugins())
            self.assertIsNotNone(st.plugin.get_service(service))
            self.assertEqual(st.plugin.get_config(cfg_key), "1")

            summary = st.plugin.reset(strict=True)
            self.assertIn(plugin_id, summary.get("plugins", []))
            self.assertIn(service, summary.get("services", []))
            self.assertIn(cfg_key, summary.get("config", []))

            self.assertNotIn(plugin_id, st.plugin.list_plugins())
            self.assertIsNone(st.plugin.get_service(service))
            self.assertIsNone(st.plugin.get_config(cfg_key))
            self.assertTrue(getattr(plugin, "unloaded", False))
        finally:
            try:
                st.plugin.unregister_plugin(plugin_id)
            except Exception:
                pass
            try:
                st.plugin.unregister_service(service)
            except Exception:
                pass
            try:
                st.plugin.unset_config(cfg_key)
            except Exception:
                pass

    def test_python_plugin_load_entrypoints_dependency_order(self) -> None:
        import importlib.metadata

        plugin_a_id = f"demo_entry_a_{uuid.uuid4().hex}"
        plugin_b_id = f"demo_entry_b_{uuid.uuid4().hex}"
        service_a = f"{plugin_a_id}.value"
        service_b = f"{plugin_b_id}.seen"

        class _EntryPoint:
            def __init__(self, name: str, value: str, plugin):
                self.name = name
                self.value = value
                self._plugin = plugin

            def load(self):
                return self._plugin

        def _make_plugins(version: str):
            class PluginA:
                def __init__(self):
                    self.unloaded = False

                def metadata(self) -> dict:
                    return {"id": plugin_a_id, "version": version}

                def on_load(self) -> None:
                    st.plugin.register_service(service_a, version)
                    st.plugin.register_service(f"{plugin_a_id}.instance", self)

                def on_unload(self) -> None:
                    self.unloaded = True

            class PluginB:
                def __init__(self):
                    self.unloaded = False

                def metadata(self) -> dict:
                    return {
                        "id": plugin_b_id,
                        "version": version,
                        "dependencies": {plugin_a_id: ">=0"},
                    }

                def on_load(self) -> None:
                    st.plugin.register_service(service_b, st.plugin.get_service(service_a))
                    st.plugin.register_service(f"{plugin_b_id}.instance", self)

                def on_unload(self) -> None:
                    self.unloaded = True

            return PluginA(), PluginB()

        original = importlib.metadata.entry_points
        state = {"version": "0.0.1"}

        def fake_entry_points():
            plugin_a, plugin_b = _make_plugins(state["version"])
            group = "spiraltorch.plugins"
            return {
                group: [
                    _EntryPoint("demo_b", f"demo_b={state['version']}", plugin_b),
                    _EntryPoint("demo_a", f"demo_a={state['version']}", plugin_a),
                ]
            }

        try:
            importlib.metadata.entry_points = fake_entry_points  # type: ignore[assignment]

            loaded = st.plugin.load_entrypoints(replace=True)
            self.assertIn(plugin_a_id, loaded)
            self.assertIn(plugin_b_id, loaded)
            self.assertLess(loaded.index(plugin_a_id), loaded.index(plugin_b_id))
            self.assertEqual(st.plugin.get_service(service_b), "0.0.1")

            meta = st.plugin.plugin_metadata(plugin_a_id)
            self.assertIsInstance(meta, dict)
            extra = meta.get("metadata", {})
            self.assertEqual(extra.get("spiraltorch.source"), "entrypoint")
            self.assertEqual(extra.get("spiraltorch.entrypoint_group"), "spiraltorch.plugins")

            old_a = st.plugin.get_service(f"{plugin_a_id}.instance")
            old_b = st.plugin.get_service(f"{plugin_b_id}.instance")
            self.assertIsNotNone(old_a)
            self.assertIsNotNone(old_b)

            state["version"] = "0.0.2"
            loaded2 = st.plugin.load_entrypoints(replace=True)
            self.assertIn(plugin_a_id, loaded2)
            self.assertIn(plugin_b_id, loaded2)
            self.assertEqual(st.plugin.get_service(service_b), "0.0.2")

            new_a = st.plugin.get_service(f"{plugin_a_id}.instance")
            new_b = st.plugin.get_service(f"{plugin_b_id}.instance")
            self.assertIsNot(old_a, new_a)
            self.assertIsNot(old_b, new_b)
            self.assertTrue(getattr(old_a, "unloaded", False))
            self.assertTrue(getattr(old_b, "unloaded", False))
        finally:
            importlib.metadata.entry_points = original  # type: ignore[assignment]
            for plugin_id in (plugin_b_id, plugin_a_id):
                try:
                    st.plugin.unregister_plugin(plugin_id)
                except Exception:
                    pass

    def test_python_plugin_unload_entrypoints(self) -> None:
        import importlib.metadata

        plugin_a_id = f"demo_unload_entry_a_{uuid.uuid4().hex}"
        plugin_b_id = f"demo_unload_entry_b_{uuid.uuid4().hex}"
        service_a = f"{plugin_a_id}.instance"
        service_b = f"{plugin_b_id}.instance"

        class _EntryPoint:
            def __init__(self, name: str, value: str, plugin):
                self.name = name
                self.value = value
                self._plugin = plugin

            def load(self):
                return self._plugin

        class PluginA:
            def __init__(self):
                self.unloaded = False

            def metadata(self) -> dict:
                return {"id": plugin_a_id, "version": "0.0.1"}

            def on_load(self) -> None:
                st.plugin.register_service(service_a, self)

            def on_unload(self) -> None:
                self.unloaded = True

        class PluginB:
            def __init__(self):
                self.unloaded = False

            def metadata(self) -> dict:
                return {
                    "id": plugin_b_id,
                    "version": "0.0.1",
                    "dependencies": {plugin_a_id: ">=0"},
                }

            def on_load(self) -> None:
                st.plugin.register_service(service_b, self)

            def on_unload(self) -> None:
                self.unloaded = True

        original = importlib.metadata.entry_points

        def fake_entry_points():
            group = "spiraltorch.plugins"
            return {
                group: [
                    _EntryPoint("demo_b", "demo_b=0.0.1", PluginB()),
                    _EntryPoint("demo_a", "demo_a=0.0.1", PluginA()),
                ]
            }

        try:
            importlib.metadata.entry_points = fake_entry_points  # type: ignore[assignment]
            loaded = st.plugin.load_entrypoints(replace=True)
            self.assertIn(plugin_a_id, loaded)
            self.assertIn(plugin_b_id, loaded)

            a = st.plugin.get_service(service_a)
            b = st.plugin.get_service(service_b)
            self.assertIsNotNone(a)
            self.assertIsNotNone(b)

            unloaded = st.plugin.unload_entrypoints(strict=True)
            self.assertIn(plugin_a_id, unloaded)
            self.assertIn(plugin_b_id, unloaded)
            self.assertNotIn(plugin_a_id, st.plugin.list_plugins())
            self.assertNotIn(plugin_b_id, st.plugin.list_plugins())

            self.assertLess(unloaded.index(plugin_b_id), unloaded.index(plugin_a_id))
            self.assertTrue(getattr(a, "unloaded", False))
            self.assertTrue(getattr(b, "unloaded", False))
        finally:
            importlib.metadata.entry_points = original  # type: ignore[assignment]
            for plugin_id in (plugin_b_id, plugin_a_id):
                try:
                    st.plugin.unregister_plugin(plugin_id)
                except Exception:
                    pass

    def test_python_plugin_reload_entrypoints(self) -> None:
        import importlib.metadata

        plugin_a_id = f"demo_reload_entry_a_{uuid.uuid4().hex}"
        plugin_b_id = f"demo_reload_entry_b_{uuid.uuid4().hex}"
        plugin_c_id = f"demo_reload_entry_c_{uuid.uuid4().hex}"
        service_a = f"{plugin_a_id}.instance"
        service_b = f"{plugin_b_id}.instance"
        service_c = f"{plugin_c_id}.instance"

        class _EntryPoint:
            def __init__(self, name: str, value: str, plugin):
                self.name = name
                self.value = value
                self._plugin = plugin

            def load(self):
                return self._plugin

        class PluginA:
            def __init__(self, version: str):
                self.unloaded = False
                self._version = version

            def metadata(self) -> dict:
                return {"id": plugin_a_id, "version": self._version}

            def on_load(self) -> None:
                st.plugin.register_service(service_a, self)

            def on_unload(self) -> None:
                self.unloaded = True

        class PluginB:
            def __init__(self, version: str):
                self.unloaded = False
                self._version = version

            def metadata(self) -> dict:
                return {
                    "id": plugin_b_id,
                    "version": self._version,
                    "dependencies": {plugin_a_id: ">=0"},
                }

            def on_load(self) -> None:
                st.plugin.register_service(service_b, self)

            def on_unload(self) -> None:
                self.unloaded = True

        class PluginC:
            def __init__(self, version: str):
                self.unloaded = False
                self._version = version

            def metadata(self) -> dict:
                return {"id": plugin_c_id, "version": self._version}

            def on_load(self) -> None:
                st.plugin.register_service(service_c, self)

            def on_unload(self) -> None:
                self.unloaded = True

        original = importlib.metadata.entry_points
        state = {"version": "0.0.1", "include_c": True}

        def fake_entry_points():
            group = "spiraltorch.plugins"
            plugins = [
                _EntryPoint("demo_b", f"demo_b={state['version']}", PluginB(state["version"])),
                _EntryPoint("demo_a", f"demo_a={state['version']}", PluginA(state["version"])),
            ]
            if state["include_c"]:
                plugins.append(
                    _EntryPoint(
                        "demo_c", f"demo_c={state['version']}", PluginC(state["version"])
                    )
                )
            return {group: plugins}

        try:
            importlib.metadata.entry_points = fake_entry_points  # type: ignore[assignment]

            loaded = st.plugin.load_entrypoints(replace=True)
            self.assertIn(plugin_a_id, loaded)
            self.assertIn(plugin_b_id, loaded)
            self.assertIn(plugin_c_id, loaded)

            old_a = st.plugin.get_service(service_a)
            old_b = st.plugin.get_service(service_b)
            old_c = st.plugin.get_service(service_c)
            self.assertIsNotNone(old_a)
            self.assertIsNotNone(old_b)
            self.assertIsNotNone(old_c)

            state["version"] = "0.0.2"
            state["include_c"] = False

            reloaded = st.plugin.reload_entrypoints(strict=True)
            self.assertIn(plugin_a_id, reloaded)
            self.assertIn(plugin_b_id, reloaded)
            self.assertNotIn(plugin_c_id, reloaded)
            self.assertNotIn(plugin_c_id, st.plugin.list_plugins())

            self.assertTrue(getattr(old_c, "unloaded", False))
            self.assertTrue(getattr(old_a, "unloaded", False))
            self.assertTrue(getattr(old_b, "unloaded", False))
        finally:
            importlib.metadata.entry_points = original  # type: ignore[assignment]
            for plugin_id in (plugin_c_id, plugin_b_id, plugin_a_id):
                try:
                    st.plugin.unregister_plugin(plugin_id)
                except Exception:
                    pass

    def test_python_plugin_reload_path(self) -> None:
        plugin_id = f"demo_reload_path_plugin_{uuid.uuid4().hex}"
        service_name = f"{plugin_id}.instance"

        plugin_source_v1 = textwrap.dedent(
            f"""
            import spiraltorch as st

            class ReloadPlugin:
                def __init__(self) -> None:
                    self.events = []
                    self.unloaded = False

                def metadata(self) -> dict:
                    return {{
                        "id": "{plugin_id}",
                        "version": "0.0.1",
                        "capabilities": ["Telemetry"],
                    }}

                def on_load(self) -> None:
                    st.plugin.register_service("{service_name}", self)

                def on_unload(self) -> None:
                    self.unloaded = True

                def on_event(self, event: dict) -> None:
                    self.events.append({{
                        "marker": "v1",
                        "type": event.get("type"),
                        "payload": event.get("payload"),
                    }})

            plugin = ReloadPlugin()
            """
        )

        plugin_source_v2 = textwrap.dedent(
            f"""
            import spiraltorch as st

            class ReloadPlugin:
                def __init__(self) -> None:
                    self.events = []
                    self.unloaded = False

                def metadata(self) -> dict:
                    return {{
                        "id": "{plugin_id}",
                        "version": "0.0.2",
                        "capabilities": ["Telemetry"],
                    }}

                def on_load(self) -> None:
                    st.plugin.register_service("{service_name}", self)

                def on_unload(self) -> None:
                    self.unloaded = True

                def on_event(self, event: dict) -> None:
                    self.events.append({{
                        "marker": "v2",
                        "type": event.get("type"),
                        "payload": event.get("payload"),
                    }})

            plugin = ReloadPlugin()
            """
        )

        try:
            with _temp_dir("tmp_reload") as tmp:
                plugin_path = f"{tmp}/reload_plugin.py"
                with open(plugin_path, "w", encoding="utf-8") as handle:
                    handle.write(plugin_source_v1)

                loaded = st.plugin.load_path(plugin_path, recursive=False, strict=True)
                self.assertIn(plugin_id, loaded)

                old_plugin = st.plugin.get_service(service_name)
                self.assertIsNotNone(old_plugin)

                meta = st.plugin.plugin_metadata(plugin_id)
                self.assertIsInstance(meta, dict)
                self.assertEqual(meta["version"], "0.0.1")
                self.assertIsInstance(meta.get("metadata"), dict)
                extra = meta["metadata"]
                self.assertEqual(extra.get("spiraltorch.source"), "path")
                self.assertEqual(Path(extra["spiraltorch.source_path"]).resolve(), Path(plugin_path).resolve())
                self.assertTrue(str(extra["spiraltorch.source_module"]).startswith("spiraltorch_path_plugin_"))

                st.plugin.publish("ReloadDemo", {"x": 1})
                self.assertTrue(old_plugin.events)
                self.assertEqual(old_plugin.events[-1]["marker"], "v1")

                with open(plugin_path, "w", encoding="utf-8") as handle:
                    handle.write(plugin_source_v2)

                reloaded = st.plugin.reload_path(plugin_path, recursive=False, strict=True)
                self.assertIn(plugin_id, reloaded)

                meta2 = st.plugin.plugin_metadata(plugin_id)
                self.assertIsInstance(meta2, dict)
                self.assertEqual(meta2["version"], "0.0.2")
                self.assertIsInstance(meta2.get("metadata"), dict)
                extra2 = meta2["metadata"]
                self.assertEqual(extra2.get("spiraltorch.source"), "path")
                self.assertEqual(Path(extra2["spiraltorch.source_path"]).resolve(), Path(plugin_path).resolve())
                self.assertTrue(str(extra2["spiraltorch.source_module"]).startswith("spiraltorch_path_plugin_"))

                new_plugin = st.plugin.get_service(service_name)
                self.assertIsNotNone(new_plugin)
                self.assertIsNot(old_plugin, new_plugin)
                self.assertTrue(old_plugin.unloaded)

                old_plugin.events.clear()
                new_plugin.events.clear()
                st.plugin.publish("ReloadDemo", {"x": 2})
                self.assertFalse(old_plugin.events)
                self.assertTrue(new_plugin.events)
                self.assertEqual(new_plugin.events[-1]["marker"], "v2")

                st.plugin.unregister_plugin(plugin_id)
                self.assertNotIn(plugin_id, st.plugin.list_plugins())
                self.assertTrue(new_plugin.unloaded)
        finally:
            try:
                st.plugin.unregister_plugin(plugin_id)
            except Exception:
                pass

    def test_python_plugin_load_path_dependency_order(self) -> None:
        plugin_a_id = f"demo_dep_a_{uuid.uuid4().hex}"
        plugin_b_id = f"demo_dep_b_{uuid.uuid4().hex}"
        service_a = f"{plugin_a_id}.value"
        service_b = f"{plugin_b_id}.seen"

        plugin_source_v1 = textwrap.dedent(
            f"""
            import spiraltorch as st

            class PluginA:
                def metadata(self) -> dict:
                    return {{
                        "id": "{plugin_a_id}",
                        "version": "0.0.1",
                    }}

                def on_load(self) -> None:
                    st.plugin.register_service("{service_a}", "v1")

            class PluginB:
                def metadata(self) -> dict:
                    return {{
                        "id": "{plugin_b_id}",
                        "version": "0.0.1",
                        "dependencies": {{"{plugin_a_id}": ">=0"}},
                    }}

                def on_load(self) -> None:
                    st.plugin.register_service(
                        "{service_b}",
                        st.plugin.get_service("{service_a}"),
                    )

            plugins = [PluginB(), PluginA()]
            """
        )

        plugin_source_v2 = textwrap.dedent(
            f"""
            import spiraltorch as st

            class PluginA:
                def metadata(self) -> dict:
                    return {{
                        "id": "{plugin_a_id}",
                        "version": "0.0.2",
                    }}

                def on_load(self) -> None:
                    st.plugin.register_service("{service_a}", "v2")

            class PluginB:
                def metadata(self) -> dict:
                    return {{
                        "id": "{plugin_b_id}",
                        "version": "0.0.2",
                        "dependencies": {{"{plugin_a_id}": ">=0"}},
                    }}

                def on_load(self) -> None:
                    st.plugin.register_service(
                        "{service_b}",
                        st.plugin.get_service("{service_a}"),
                    )

            plugins = [PluginB(), PluginA()]
            """
        )

        try:
            with _temp_dir("tmp_deps") as tmp:
                plugin_path = f"{tmp}/deps_plugin.py"
                with open(plugin_path, "w", encoding="utf-8") as handle:
                    handle.write(plugin_source_v1)

                loaded = st.plugin.load_path(plugin_path, recursive=False, strict=True)
                self.assertIn(plugin_a_id, loaded)
                self.assertIn(plugin_b_id, loaded)
                self.assertEqual(st.plugin.get_service(service_b), "v1")

                with open(plugin_path, "w", encoding="utf-8") as handle:
                    handle.write(plugin_source_v2)

                reloaded = st.plugin.reload_path(plugin_path, recursive=False, strict=True)
                self.assertIn(plugin_a_id, reloaded)
                self.assertIn(plugin_b_id, reloaded)
                self.assertEqual(st.plugin.get_service(service_b), "v2")
        finally:
            for plugin_id in (plugin_b_id, plugin_a_id):
                try:
                    st.plugin.unregister_plugin(plugin_id)
                except Exception:
                    pass

    def test_python_plugin_watch_path(self) -> None:
        plugin_id = f"demo_watch_path_plugin_{uuid.uuid4().hex}"
        service_name = f"{plugin_id}.instance"
        errors: list[tuple[str, str]] = []

        plugin_source_v1 = textwrap.dedent(
            f"""
            import spiraltorch as st

            class WatchPlugin:
                def metadata(self) -> dict:
                    return {{
                        "id": "{plugin_id}",
                        "version": "0.0.1",
                        "capabilities": ["Telemetry"],
                    }}

                def on_load(self) -> None:
                    st.plugin.register_service("{service_name}", self)

            plugin = WatchPlugin()
            """
        )

        plugin_source_v2 = textwrap.dedent(
            f"""
            import spiraltorch as st

            class WatchPlugin:
                def metadata(self) -> dict:
                    return {{
                        "id": "{plugin_id}",
                        "version": "0.0.2",
                        "capabilities": ["Telemetry"],
                    }}

                def on_load(self) -> None:
                    st.plugin.register_service("{service_name}", self)

            plugin = WatchPlugin()
            """
        )

        watcher = None
        try:
            with _temp_dir("tmp_watch") as tmp:
                plugin_path = f"{tmp}/watch_plugin.py"
                with open(plugin_path, "w", encoding="utf-8") as handle:
                    handle.write(plugin_source_v1)

                watcher = st.plugin.watch_path(
                    tmp,
                    recursive=False,
                    strict=True,
                    poll_interval=0.01,
                    debounce=0.0,
                    missing_grace=0.0,
                    on_error=lambda exc, filename: errors.append(
                        (exc.__class__.__name__, f"{filename}: {exc}")
                    ),
                )

                deadline = time.time() + 2.0
                while time.time() < deadline:
                    meta = st.plugin.plugin_metadata(plugin_id)
                    if meta and meta.get("version") == "0.0.1":
                        break
                    time.sleep(0.02)
                else:
                    self.fail(f"watch_path did not load plugin {plugin_id}")

                self.assertIsInstance(meta, dict)
                self.assertIsInstance(meta.get("metadata"), dict)
                extra = meta["metadata"]
                self.assertEqual(extra.get("spiraltorch.source"), "path")
                self.assertEqual(Path(extra["spiraltorch.source_path"]).resolve(), Path(plugin_path).resolve())

                # Use an atomic replace so the fast polling watcher never sees
                # the transient empty file created by opening the plugin with "w".
                tmp_plugin_path = f"{plugin_path}.tmp"
                with open(tmp_plugin_path, "w", encoding="utf-8") as handle:
                    handle.write(plugin_source_v2)
                os.replace(tmp_plugin_path, plugin_path)

                deadline = time.time() + 2.0
                while time.time() < deadline:
                    meta = st.plugin.plugin_metadata(plugin_id)
                    if meta and meta.get("version") == "0.0.2":
                        break
                    time.sleep(0.02)
                else:
                    self.fail(f"watch_path did not reload plugin {plugin_id}")

                self.assertIsInstance(meta, dict)
                self.assertIsInstance(meta.get("metadata"), dict)
                extra = meta["metadata"]
                self.assertEqual(extra.get("spiraltorch.source"), "path")
                self.assertEqual(Path(extra["spiraltorch.source_path"]).resolve(), Path(plugin_path).resolve())

                self.assertFalse(errors)
                self.assertIsNotNone(st.plugin.get_service(service_name))
        finally:
            if watcher is not None:
                try:
                    watcher.stop(timeout=1.0)
                except Exception:
                    pass
            try:
                st.plugin.unregister_plugin(plugin_id)
            except Exception:
                pass

    def test_python_plugin_watch_path_unload_on_stop(self) -> None:
        plugin_id = f"demo_watch_unload_{uuid.uuid4().hex}"
        plugin_source = textwrap.dedent(
            f"""
            class WatchUnloadPlugin:
                def metadata(self) -> dict:
                    return {{
                        "id": "{plugin_id}",
                        "version": "0.0.1",
                    }}

            plugin = WatchUnloadPlugin()
            """
        )

        watcher = None
        try:
            with _temp_dir("tmp_watch_unload") as tmp:
                plugin_path = f"{tmp}/watch_unload.py"
                with open(plugin_path, "w", encoding="utf-8") as handle:
                    handle.write(plugin_source)

                watcher = st.plugin.watch_path(
                    plugin_path,
                    recursive=False,
                    strict=True,
                    poll_interval=0.01,
                    debounce=0.0,
                    missing_grace=0.0,
                    unload_on_stop=True,
                )

                deadline = time.time() + 2.0
                while time.time() < deadline:
                    if plugin_id in st.plugin.list_plugins():
                        break
                    time.sleep(0.02)
                else:
                    self.fail(f"watch_path did not load plugin {plugin_id}")

                watcher.stop(timeout=1.0)
                watcher = None
                self.assertNotIn(plugin_id, st.plugin.list_plugins())
        finally:
            if watcher is not None:
                try:
                    watcher.stop(timeout=1.0)
                except Exception:
                    pass
            try:
                st.plugin.unregister_plugin(plugin_id)
            except Exception:
                pass

    def test_mellin_windowed_and_stable_eval_smoke(self) -> None:
        fft = st.frac.fft_real([1.0, 0.0, 0.0, 0.0])
        self.assertEqual(len(fft), 4)
        self.assertTrue(all(abs(re - 1.0) < 1e-6 and abs(im) < 1e-6 for re, im in fft))
        recovered = st.fft_complex32(fft, inverse=True)
        self.assertAlmostEqual(recovered[0][0], 1.0, delta=1e-6)
        self.assertAlmostEqual(recovered[0][1], 0.0, delta=1e-6)
        self.assertTrue(
            all(abs(re) < 1e-6 and abs(im) < 1e-6 for re, im in recovered[1:])
        )
        top, bottom = st.frac.fft_radix2((1.0, 0.0), (0.5, 0.0), (1.0, 0.0))
        self.assertEqual(top, (1.5, 0.0))
        self.assertEqual(bottom, (0.5, 0.0))

        for window in ("hann", "tukey", "blackman"):
            grid = st.frac.MellinLogGrid.exp_decay(
                -3.0,
                0.25,
                64,
                window=window,
                preserve_sum=True,
            )
            z = 2.0 + 0.0j
            direct = grid.evaluate(z)
            stable = grid.evaluate_stable(z)
            self.assertAlmostEqual(abs(direct - stable), 0.0, delta=1e-4)

        value, deriv = grid.evaluate_with_derivative_stable(1.5 + 0.2j)
        self.assertIsInstance(value, complex)
        self.assertIsInstance(deriv, complex)

        vals = st.zspace.zspace_eval_stable([1.0, 2.0], [0.0, 0.0], [1.2], [0.8])
        self.assertEqual(len(vals), 1)

        vals2, derivs2 = st.zspace.zspace_eval_with_derivative_stable(
            [1.0, 2.0],
            [0.0, 0.0],
            [1.2],
            [0.8],
        )
        self.assertEqual(len(vals2), 1)
        self.assertEqual(len(derivs2), 1)

        with self.assertRaisesRegex(RuntimeError, r"series value\[0\] became non-finite"):
            st.zspace.zspace_eval_stable(
                [3.4028235e38, 3.4028235e38],
                [0.0, 0.0],
                [2.0],
                [0.0],
            )

        overflow_grid = st.frac.MellinLogGrid(1.0, 1.0, [complex(3.4028235e38, 0.0)])
        with self.assertRaisesRegex(ValueError, r"Mellin value\[0\] became non-finite"):
            overflow_grid.evaluate_stable(1.0 + 0.0j)

    def test_mellin_public_classes_and_training_direction(self) -> None:
        for name in ("MellinLogGrid", "MellinEvalPlan", "LogZSeries", "FractalFieldGenerator"):
            self.assertIs(getattr(st, name), getattr(st.frac, name))
            self.assertIn(name, st.__all__)
        self.assertEqual(
            st.frac.mellin_exp_decay_samples(0.0, 0.125, 8),
            st.frac.mellin_exp_decay_samples_scaled(0.0, 0.125, len=8, rate=1.0),
        )
        import math

        # The radius overflows float32, but the scaled exponential does not.
        for rate in (2.0**-126, 2.0**-128):
            decay = st.MellinLogGrid.exp_decay_scaled(89.0, 1.0, 2, rate)
            reference = sum(math.exp(t - rate * math.exp(t)) for t in (89, 90)) / 2
            actual = decay.evaluate(1 + 0j)
            self.assertLess(abs(actual / reference - 1), 2e-7)
            self.assertEqual(decay.evaluate_stable(1 + 0j), actual)
        grid = st.MellinLogGrid(0.0, 1.0, [1 + 0j, 1 + 0j])
        coeff = grid.weighted_series()
        self.assertEqual(grid.evaluate_with_series_with_derivative(0j, coeff), (1 + 0j, 0.5 + 0j))
        self.assertEqual(
            grid.evaluate_many_with_series_with_derivative([0j], coeff), ([1 + 0j], [0.5 + 0j])
        )
        self.assertEqual(grid.evaluate_mesh_magnitude_flat([0.0], [0.0]), [1.0])
        self.assertAlmostEqual(grid.evaluate_mesh_log_magnitude_flat([0.0], [0.0])[0], math.log(2))

        a, b = [0j] * 129, [0j] * 129
        big, small = 2.0**114, 2.0**54
        a[1], a[2], a[64], a[126], a[127] = 1j * small, big, -small, -big, -0.5
        b[2], b[64], b[126] = -small, -1.0, 1.0
        grid = st.MellinLogGrid(0.0, 1.0, a)
        target = st.frac.MellinLogGrid(0.0, 1.0, b)
        plan = grid.plan_vertical_line(0.0, [0.0])
        self.assertIsInstance(plan, st.MellinEvalPlan)
        loss, grad = grid.l2_loss_grad_plan_match_grid(plan, target)
        self.assertEqual(loss, small**2)
        self.assertEqual(grad[3], complex(-1.0, 2 * small))
        self.assertEqual(grid.samples, a)
        self.assertEqual(grid.train_step_l2_plan_match_grid(plan, target, lr=0.25), loss)
        self.assertEqual(grid.samples[3], complex(0.25, -0.5 * small))
        self.assertEqual(grid.weighted_series()[3], grid.samples[3])
        self.assertEqual(target.samples, b)

    def test_mellin_self_match_and_failed_training_are_atomic(self) -> None:
        grid = st.frac.MellinLogGrid(0.0, 1.0, [0j, 1j, 0j])
        target = st.frac.MellinLogGrid(0.0, 1.0, [0j] * 3)
        plan = st.MellinEvalPlan.vertical_line(0.0, 1.0, 0.0, [0.0])
        before = (grid.samples, grid.weighted_series())
        self.assertEqual(grid.l2_loss_grad_plan_match_grid(plan, grid), (0.0, [0j] * 3))
        self.assertEqual(grid.train_step_l2_plan_match_grid(plan, grid, 1.0), 0.0)
        wrong = st.frac.MellinEvalPlan.vertical_line(1.0, 1.0, 0.0, [0.0])
        for p, other, lr in [(plan, grid, 0.0), (wrong, grid, 1.0), (plan, target, 3e38)]:
            with self.assertRaises(ValueError):
                grid.train_step_l2_plan_match_grid(p, other, lr)
        self.assertEqual((grid.samples, grid.weighted_series()), before)

    def test_mellin_endpoint_is_scaled_before_rounding(self) -> None:
        import math
        import struct

        grid = st.frac.MellinLogGrid(-64.0, 1.0, [complex(2.0**-149), 0j])
        self.assertEqual(grid.weighted_series(), [0j, 0j])
        point = -2.0 + 0j
        value = struct.unpack("<f", struct.pack("<f", math.exp(128.0) * 2.0**-150))[0]
        self.assertEqual(grid.evaluate(point), value)
        self.assertEqual(grid.evaluate_with_derivative_stable(point), (value, -64.0 * value))
        plan = grid.plan_vertical_line(-2.0, [0.0])
        self.assertEqual(plan.evaluate_with_derivative_stable(grid), ([value], [-64.0 * value]))
        with self.assertRaisesRegex(ValueError, r"Mellin value\[1\]"):
            grid.evaluate_many_stable([point, -4.0 + 0j])

    def test_mellin_stable_zero_padding_and_tail(self) -> None:
        for size in (3, 100):
            with self.subTest(size=size):
                samples = [0j, 1 + 0j] + [0j] * (size - 2)
                grid = st.frac.MellinLogGrid(0.0, 1.0, samples)
                plan = grid.plan_vertical_line(1.0, [0.0])
                point = 1 + 0j
                expected = grid.evaluate(point)
                self.assertAlmostEqual(expected, 2.718281828, delta=1e-6)
                self.assertEqual(grid.evaluate_stable(point), expected)
                self.assertEqual(
                    grid.evaluate_with_derivative_stable(point), (expected, expected)
                )
                self.assertEqual(grid.evaluate_many_stable([point]), [expected])
                self.assertEqual(plan.evaluate_stable(grid), [expected])
                for values, slopes in (
                    grid.evaluate_many_with_derivative_stable([point]),
                    plan.evaluate_with_derivative_stable(grid),
                ):
                    self.assertEqual((values, slopes), ([expected], [expected]))

        # The Python entry takes samples: trapezoidal endpoints count for half.
        samples = [2.0 ** -k for k in range(137)]
        values, slopes = st.zspace.zspace_eval_with_derivative_stable(
            samples, [0.0] * len(samples), [2.0], [0.0]
        )
        self.assertEqual(values, [(136.0, 0.0)])
        self.assertEqual(slopes, [(4624.0, 0.0)])

    def test_mellin_finite_limit_before_and_after_differentiation(self) -> None:
        unit = 2.0**98
        maximum = float.fromhex("0x1.fffffep+127")
        # Trapezoidal endpoints are halved before applying the lattice factors.
        grid = st.frac.MellinLogGrid(0.0, 25.0, [2 * unit, unit, 85_899_336 * unit])
        self.assertEqual(grid.evaluate_stable(0j), maximum)
        for a, b, finite in ((97_612_880, 5, True), (97_612_864, 20, False)):
            samples = [2 * a * unit, 0.0, 0.0, 0.0, 0.0, 2 * b * unit]
            grid = st.frac.MellinLogGrid(11.0, 1.0, samples)
            plan = grid.plan_vertical_line(0.0, [0.0])
            if finite:
                self.assertEqual(plan.evaluate_with_derivative_stable(grid)[1], [maximum])
            else:
                with self.assertRaisesRegex(ValueError, r"Mellin derivative\[0\]"):
                    plan.evaluate_with_derivative_stable(grid)

    def test_drl_safety_metrics_smoke(self) -> None:
        word = {
            "name": "AI",
            "definition_entropy": 0.72,
            "timing_signal": 1.4,
            "base_lambda": 1.0,
            "beta": 1.0,
            "frames": {
                "Normative": {
                    "phi": 0.65,
                    "c": 0.9,
                    "S": 0.8,
                    "a_den": -0.05,
                    "a_con": 0.2,
                    "b_den": 0.4,
                    "b_con": 0.8,
                    "kappa": 0.35,
                    "timing_scale": 1.0,
                    "directional_axes": {
                        "definition_break": {
                            "value_components": [-0.2],
                            "risk_components": [0.9],
                            "kappa_components": [0.6],
                            "value_curvature_components": [0.1],
                            "risk_curvature_components": [0.5],
                            "kappa_slope_components": [0.05],
                        }
                    },
                }
            },
        }
        queries = {
            "Normative": [
                {"axis": "definition_break", "weights": [1.0], "label": "break"}
            ]
        }

        thresholds = st.safety.drl_default_thresholds()
        self.assertIn("Normative", thresholds)
        metrics = st.safety.drl_analyse_word(word, direction_queries=queries)
        alias_metrics = st.drl_analyze_word(word)
        self.assertEqual(metrics["word"]["name"], "AI")
        self.assertIn("Normative", metrics["frame_hazards"])
        self.assertIn("Normative", metrics["safe_radii"])
        self.assertIn("break", metrics["direction_signatures"]["Normative"])
        self.assertAlmostEqual(
            st.drl_existence_load(word),
            metrics["existence_load"],
            delta=1e-6,
        )
        self.assertAlmostEqual(
            st.drl_frame_hazard(word, "Normative"),
            metrics["frame_hazards"]["Normative"],
            delta=1e-6,
        )
        self.assertEqual(
            st.drl_safe_radii(word)["Normative"],
            metrics["safe_radii"]["Normative"],
        )
        penalty = st.safety.drl_trainer_penalty(metrics)
        self.assertGreater(penalty, 0.0)
        self.assertAlmostEqual(
            st.drl_aggregate_penalty([metrics, metrics]),
            2.0 * penalty,
            delta=1e-6,
        )
        summary = st.safety.drl_frame_summary(metrics)
        self.assertGreater(summary["Normative"], 0.0)
        self.assertAlmostEqual(
            alias_metrics["existence_load"],
            metrics["existence_load"],
            delta=1e-6,
        )

    def test_kv_choice_payload_smoke(self) -> None:
        plan = st.plan("topk", 16, 128, 8, backend="wgpu")
        choice = st.kv.kv_choice_from_rank_plan(plan)
        fields = st.kv_choice_schema_fields()
        self.assertIn("use_2ce", fields)
        for field in fields:
            self.assertIn(field, choice)
        self.assertEqual(choice["rank_kind"], "topk")
        self.assertEqual(choice["rows"], 16)
        self.assertEqual(choice["cols"], 128)
        self.assertEqual(choice["k"], 8)
        self.assertEqual(choice["wg"], plan.workgroup)
        self.assertEqual(choice["kl"], plan.lanes)
        self.assertEqual(choice["ch"], plan.channel_stride)

        key = st.kv_rank_choice_key(16, 128, 8, choice["subgroup"])
        self.assertEqual(key, st.kv.kv_choice_key_from_rank_plan(plan))
        self.assertTrue(key.startswith("spiral:heur:v1:sg:"))
        self.assertIn(":c:7:k:3", key)

        options = st.kv_json_set_options(expiry_seconds=30, condition="nx")
        self.assertEqual(options["expiry"]["keyword"], "EX")
        self.assertEqual(options["fragments"], ["EX", 30, "NX"])
        keep_ttl = st.kv.kv_json_set_options(keep_ttl=True, condition="xx")
        self.assertEqual(keep_ttl["fragments"], ["KEEPTTL", "XX"])
        with self.assertRaises(ValueError):
            st.kv_json_set_options(expiry_seconds=1, keep_ttl=True)
        with self.assertRaises(ValueError):
            st.kv_json_set_options(condition="sometimes")

        self.assertIsInstance(st.kv_redis_available(), bool)
        if not st.kv_redis_available():
            with self.assertRaises(NotImplementedError):
                st.kv.kv_redis_get_json("redis://127.0.0.1/", "spiral:test")

    def test_text_token_scale_stack_smoke(self) -> None:
        embeddings = st.Tensor(
            4,
            2,
            [
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                1.0,
                1.0,
                1.0,
            ],
        )
        stack = st.token_scale_stack(
            embeddings,
            [1.0, 2.0, 3.0],
            0.25,
            metric="euclidean",
        )
        self.assertEqual(stack.mode, "semantic::euclidean")
        self.assertEqual(len(stack.samples), 3)
        self.assertGreater(stack.samples[0][1], 0.0)

        levels = st.text.token_coherence_levels(
            embeddings,
            [1.0, 2.0, 3.0],
            0.25,
            [0.25, 0.5, 0.75],
        )
        self.assertEqual(len(levels), 3)
        self.assertEqual(levels[0], 1.0)

        row_stack = st.text.token_scale_stack(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
            ],
            [1.0, 2.0],
            0.1,
            metric="cosine",
        )
        self.assertEqual(row_stack.mode, "semantic::cosine")
        self.assertIn("token_scale_stack", st.__all__)

    def test_wgpu_kernel_catalog_smoke(self) -> None:
        self.assertIsInstance(st.wgpu_kernel_reports_available(), bool)
        if not st.wgpu_kernel_reports_available():
            with self.assertRaises(NotImplementedError):
                st.wgpu.wgpu_kernel_catalog()
            return

        catalog = st.wgpu_kernel_catalog()
        names = {entry["name"] for entry in catalog}
        self.assertIn("softmax_workgroup", names)
        self.assertIn("topk_keepk_workgroup", names)
        self.assertIn("midk_bottomk_apply_subgroup_v2", names)
        self.assertIn("rankk_exact_2ce_row_merge", names)
        self.assertIn("fused_attention_online", names)

        descriptor = st.wgpu.wgpu_kernel_descriptor("softmax_workgroup.wgsl")
        self.assertIsNotNone(descriptor)
        self.assertEqual(descriptor["name"], "softmax_workgroup")
        self.assertTrue(descriptor["portable"])

        plan = st.plan("topk", 16, 128, 8, backend="wgpu")
        report = st.wgpu_kernel_report_from_rank_plan(plan)
        self.assertEqual(report["request"]["kind"], "topk")
        self.assertEqual(report["request"]["rows"], 16)
        self.assertIn(report["primary"]["name"], names)
        self.assertEqual(report["dispatch"]["workgroups"][0], 16)

        bottom = st.wgpu.wgpu_rank_kernel_report(
            "bottomk",
            8,
            1024,
            32,
            subgroup=True,
            use_two_stage=True,
            fft_tile=2048,
            fft_radix=4,
            fft_segments=2,
            rank_tile=512,
        )
        self.assertEqual(bottom["primary"]["name"], "rankk_exact_2ce_row_merge")
        self.assertEqual(bottom["stages"], ["tile_sort", "row_merge"])
        self.assertEqual(bottom["request"]["rank_tile"], 512)
        self.assertEqual(bottom["dispatch"]["workgroups"], (4, 8, 1))
        self.assertEqual(bottom["fft"]["tile_cols"], 2048)

        softmax = st.wgpu_softmax_kernel_report(
            4,
            16,
            subgroup=True,
            hardmax=True,
            mask=True,
        )
        self.assertEqual(softmax["primary"]["name"], "softmax_subgroup")
        self.assertEqual(softmax["fallback"]["name"], "softmax_workgroup")
        self.assertEqual(softmax["flags"], 6)

    def test_vision_transform_pipeline_smoke(self) -> None:
        datasets = st.vision_dataset_catalog()
        self.assertTrue(any(item["name"] == "CIFAR10" for item in datasets))
        self.assertEqual(
            st.vision.vision_dataset_descriptor("cifar10")["task"],
            "classification",
        )
        models = st.vision_model_catalog()
        self.assertTrue(any(item["name"] == "resnet18" for item in models))
        self.assertEqual(
            st.vision.vision_model_descriptor("ResNet18")["default_image_size"],
            (224, 224),
        )

        image = st.ImageTensor(
            1,
            2,
            3,
            [
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
            ],
        )
        self.assertEqual(image.shape(), (1, 2, 3))
        self.assertEqual(image.pixel(0, 1, 2), 6.0)
        image.set_pixel(0, 0, 0, -1.0)
        image.relu_inplace()
        self.assertEqual(image.pixel(0, 0, 0), 0.0)

        tensor = image.to_tensor()
        self.assertEqual(tensor.shape(), (1, 6))
        roundtrip = st.vision.ImageTensor.from_tensor(tensor, 1, 2, 3)
        self.assertEqual(roundtrip.flatten(), image.flatten())

        pipeline = st.TransformPipeline(seed=7)
        pipeline.add_resize(4, 6)
        pipeline.add_center_crop(2, 2)
        pipeline.add_horizontal_flip(1.0)
        pipeline.add_normalize([1.0], [2.0])
        self.assertEqual(
            pipeline.operations(),
            ["Resize", "CenterCrop", "RandomHorizontalFlip", "Normalize"],
        )
        transformed = pipeline.apply(roundtrip)
        self.assertEqual(transformed.shape(), (1, 2, 2))
        self.assertEqual(len(transformed.flatten()), 4)

        audit = pipeline.audit()
        self.assertEqual(audit["summary"]["total_stages"], 4)
        self.assertGreaterEqual(audit["summary"]["gpu_supported"], 3)
        transform_catalog = st.vision_transform_audit_catalog()
        self.assertTrue(any(item["name"] == "ColorJitter" for item in transform_catalog))

        standard = st.vision_standard_classification_pipeline(8, seed=7)
        self.assertIn("Normalize", standard.operations())
        self.assertFalse(standard.has_gpu_dispatcher())

        dataset = st.TensorVisionDataset("CIFAR10")
        dataset.push(roundtrip, target=st.Tensor(1, 2, [1.0, 0.0]), label="left")
        dataset.push(roundtrip, target=st.Tensor(1, 2, [0.0, 1.0]), label="right")
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.descriptor()["name"], "CIFAR10")
        self.assertEqual(dataset.get(0).label, "left")

        loader = dataset.dataloader(2, seed=5, pipeline=pipeline)
        batch = loader.next_batch()
        self.assertIsNotNone(batch)
        self.assertEqual(batch.labels(), ["left", "right"])
        self.assertEqual(batch.stack().shape(), (2, 4))
        self.assertIsNone(loader.next_batch())
        loader.reset()
        self.assertIsNotNone(loader.next_batch())

        model = st.vision_create_classification_model(
            "mobilenet_v3_small",
            3,
            seed=11,
        )
        metadata = model.metadata()
        self.assertEqual(metadata["name"], "mobilenet_v3_small")
        self.assertEqual(metadata["num_classes"], 3)
        logits = model.forward([st.ImageTensor.zeros(3, 224, 224)])
        self.assertEqual(logits.shape(), (1, 3))
        self.assertIn("VisionModel", st.__all__)

    def test_state_dict_io(self) -> None:
        model = st.nn.Linear("l1", 2, 1)
        with _temp_dir("tmp_state") as tmp:
            path = f"{tmp}/linear.json"
            st.nn.save(path, model)
            manifest = path.replace(".json", ".manifest.json")
            loaded = st.nn.load(manifest)
        self.assertIsInstance(loaded, list)
        model.load_state_dict(loaded)


if __name__ == "__main__":
    unittest.main()
