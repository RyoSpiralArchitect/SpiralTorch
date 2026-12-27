# SPDX-License-Identifier: AGPL-3.0-or-later
"""Example discovery must not masquerade as an execution check."""
import io
import inspect
import json
import os
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

import spiraltorch as st
from spiraltorch import example_check as checks


def test_reports_do_not_need_a_device_or_model(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("a static check must not execute a workload")

    monkeypatch.setattr(st, "describe_device", forbidden, raising=False)
    assert checks.main([]) == 0
    assert "choice-trace" in capsys.readouterr().out
    for name in checks._RECIPES:
        result = st.check_example(name)
        assert result["scope"] == "symbols_and_keywords_only"
        assert result["status"] in ("missing", "unverified", "available")
        assert "paths" not in result
        assert result["status"] == (
            "missing" if result["missing"] else "unverified" if result["unverified"] else "available"
        )
        json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="unknown example"):
        st.check_example("third-party-import")


def test_search_uses_local_descriptions_only(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("finding a recipe should not probe or run it")

    monkeypatch.setattr(checks, "_probe", forbidden)
    monkeypatch.setattr(checks, "example_source", forbidden)
    monkeypatch.setattr(st, "_rs", None)
    assert {"find_examples", "tensor", "label_tensor"} <= set(dir(st)) & set(st.__all__)
    assert set(checks._GUIDE) == set(checks._RECIPES)
    assert [r["example"] for r in st.find_examples()] == sorted(checks._RECIPES)
    assert [r["example"] for r in st.find_examples("LINEAR_regression")] == ["linear-fit"]
    assert [r["example"] for r in st.find_examples("history vjp")] == ["choice-sensitivity"]
    assert st.find_examples("gpt-2")[0]["has_source"] is False
    assert st.find_examples("not-a-real-purpose") == []
    with pytest.raises(TypeError):
        st.find_examples(None)
    assert checks.main(["--find", "inventory pairing"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data == st.find_examples("pairing inventory")
    assert {row["example"] for row in data} == {"choice-event-bounds", "choice-limits", "choice-question"}
    assert all(row["description"] and row["has_source"] and "paths" not in row for row in data)
    for flags in (["--all"], ["--paths"], ["--show"], ["sgd"]):
        with pytest.raises(SystemExit) as exc:
            checks.main(["--find", "sgd", *flags])
        assert exc.value.code == 2


def test_bilingual_discovery_is_one_offline_catalogue(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("a lookup must not try the example")

    monkeypatch.setattr(checks, "_probe", forbidden)
    monkeypatch.setattr(checks, "example_source", forbidden)
    monkeypatch.setattr(st, "_rs", None)
    assert "find_examples" in st.__doc__
    assert "route_history" in st.ChoiceLedger.advance.__doc__
    assert set(checks._GUIDE_JA) == set(checks._RECIPES)
    english, japanese = st.find_examples(), st.find_examples(language="ja")
    assert english == st.find_examples(language="en")
    assert len(english) == len(japanese)
    for en, ja in zip(english, japanese):
        assert ja == dict(en, description=checks._GUIDE_JA[en["example"]])
        assert en["description"] == checks._GUIDE[en["example"]]
        assert ja["description"] and not ja["description"].isascii()
    assert st.find_examples("inventory", language="ja") == st.find_examples("在庫")
    assert st.find_examples("閾値", language="en") == st.find_examples("threshold")
    assert [r["example"] for r in st.find_examples("履歴 ＶＪＰ")] == ["choice-sensitivity"]
    assert [r["example"] for r in st.find_examples("在庫_しきい値")] == ["choice-question"]
    assert [r["example"] for r in st.find_examples("在庫 保留")] == ["choice-question"]
    assert [r["example"] for r in st.find_examples("費用 保留")] == ["choice-decide"]
    assert [r["example"] for r in st.find_examples("ｷｬｯｼｭ")] == ["native-generation"]
    assert st.find_examples("訂正 在庫") == []
    with pytest.raises(ValueError, match="language"):
        st.find_examples(language="other")
    assert checks.main(["--find", "inventory", "--language", "ja"]) == 0
    assert json.loads(capsys.readouterr().out) == st.find_examples("在庫")
    for args in (["--language", "ja"], ["--all", "--language", "en"],
                 ["--find", "x", "--language", "other"]):
        with pytest.raises(SystemExit) as exc:
            checks.main(args)
        assert exc.value.code == 2


@pytest.mark.parametrize("encoding", ["ascii", "cp932", "utf-8"])
def test_search_on_a_redirected_console(monkeypatch, encoding):
    with io.TextIOWrapper(io.BytesIO(), encoding=encoding, write_through=True) as sink:
        with monkeypatch.context() as m:
            m.setattr(sys, "stdout", sink)
            assert checks.main(["--find", "訂正"]) == 0
        raw = sink.buffer.getvalue()
        assert raw.isascii() == (encoding != "utf-8")
        decoded = json.loads(raw.decode("utf-8"))
        assert decoded == st.find_examples("訂正")
        assert [hit["example"] for hit in decoded] == ["choice-credit", "choice-sensitivity"]


def test_hints_are_optional_shorter_searches_not_results(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("hints must not probe or run an example")

    monkeypatch.setattr(checks, "_probe", forbidden)
    monkeypatch.setattr(checks, "example_source", forbidden)
    monkeypatch.setattr(st, "_rs", None)
    assert "suggest_example_terms" in st.__all__
    assert all(st.find_examples(t) for t in checks._HINT_TERMS)
    assert st.find_examples("商品の訂正") == []
    assert st.suggest_example_terms("商品の訂正") == ["訂正"]
    assert st.suggest_example_terms("絵の配点と候補") == ["配点", "候補"]
    assert st.suggest_example_terms("復元したい権限") == ["復元", "権限"]
    assert st.suggest_example_terms("notebook ＶＪＰ") == ["vjp"]
    assert st.suggest_example_terms("未知のｷｬｯｼｭの話") == ["キャッシュ"]
    assert st.suggest_example_terms("edgehistory example") == []
    assert st.suggest_example_terms("未知だけ xyz") == []
    assert st.suggest_example_terms("vjp") == []
    assert st.suggest_example_terms("") == []
    assert st.suggest_example_terms("offerNoTerm xyz123") == []
    terms = st.suggest_example_terms("回帰と訂正と在庫と文字と費用")
    assert len(terms) == len(set(terms)) == 3
    counts = [len(st.find_examples(t)) for t in terms]
    assert counts == sorted(counts) and min(counts) > 0
    with pytest.raises(TypeError):
        st.suggest_example_terms(None)
    assert checks.main(["--suggest", "絵の配点と候補"]) == 0
    assert json.loads(capsys.readouterr().out) == ["配点", "候補"]
    for flags in (["--all"], ["--find", "x"], ["--language", "en"], ["--paths"], ["sgd"]):
        with pytest.raises(SystemExit) as exc:
            checks.main(["--suggest", "query", *flags])
        assert exc.value.code == 2


@pytest.mark.parametrize("encoding", ["ascii", "cp932", "utf-8"])
def test_cli_hint_does_not_change_stdout_or_echo_the_query(monkeypatch, capsys, encoding):
    query = "店の名前を含む訂正"
    assert checks.main(["--find", query]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out) == [] and not err
    with io.TextIOWrapper(io.BytesIO(), encoding=encoding, write_through=True) as sink:
        with monkeypatch.context() as m:
            m.setattr(sys, "stderr", sink)
            m.setattr(sink, "isatty", lambda: True)
            assert checks.main(["--find", query]) == 0
        hint = sink.buffer.getvalue().decode(encoding)
        assert "--language ja" in hint and "店" not in hint
        assert json.dumps("店")[1:-1] not in hint
        assert ("訂正" in hint) == (encoding == "utf-8")
    assert json.loads(capsys.readouterr().out) == []


def test_search_usage_error_does_not_repeat_unquoted_words(capsys):
    for action in ("--find", "--suggest"):
        for extra in (["sample-private-word"], ["店舗名", "extra"], ["--private"]):
            with pytest.raises(SystemExit) as exc:
                checks.main([action, "訂正", *extra])
            assert exc.value.code == 2
            out, err = capsys.readouterr()
            assert not out and "quote multiple words" in err
            assert all(t not in err for t in extra)
    assert checks.main(["sgd", "--s"]) == 0
    assert capsys.readouterr().out == st.example_source("sgd")


def test_offline_examples_display_source_without_training(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("source display ran a model")

    monkeypatch.setattr(st.nn, "ModuleTrainer", forbidden, raising=False)
    assert checks.main(["training-basics", "--show"]) == 0
    src = capsys.readouterr().out
    assert src == st.example_source("training-basics")
    assert 'backend="cpu"' in src and "trainer.roundtable(3, 1)" in src
    assert st.check_example("training-basics")["has_source"]
    with pytest.raises(ValueError, match="no offline source"):
        st.example_source("native-generation")
    for flags in (["--paths"], ["--all", "sgd"], ["--show"], ["native-generation", "--show"],
                  ["sgd", "--show", "--paths"]):
        with pytest.raises(SystemExit) as exc:
            checks.main(flags)
        assert exc.value.code == 2


def test_all_reports_missing_native_and_keeps_paths_private(monkeypatch, capsys):
    monkeypatch.setattr(st, "_rs", None)
    assert checks.main(["--all"]) == 1
    rows = json.loads(capsys.readouterr().out)
    assert [r["example"] for r in rows] == sorted(checks._RECIPES)
    assert not any("paths" in r for r in rows)
    assert all(r["status"] == "missing" for r in rows if r["example"] != "usage-provenance")


@pytest.mark.skipif(st._rs is None, reason="native-only")
@pytest.mark.parametrize("name", sorted(checks._SOURCES))
def test_packaged_cpu_example_runs(name):
    if name in ("training-basics", "trainers") and not st._rs.build_info()["features"]["nn"]:
        assert st.check_example(name)["status"] == "missing"
        return
    assert st.check_example(name)["status"] == "available"
    exec(st.example_source(name), {})


@pytest.mark.skipif(st._rs is None, reason="native-only")
def test_trainer_aliases_preserve_the_two_constructor_contracts():
    assert "LinearTrainer" in st.__all__ and "LinearTrainer" in st._rs.__all__
    assert st.LinearTrainer is st._rs.LinearTrainer is st.ModuleTrainer
    assert "linear" in st.LinearTrainer.__doc__.lower()
    assert "shape()" in st.LinearTrainer.predict.__doc__
    prediction = st.LinearTrainer(1, 2).predict([[1.], [2.], [3.]])
    assert prediction.shape() == (3, 2) and len(prediction.tolist()) == 3
    with pytest.raises(TypeError):
        st.LinearTrainer(backend="cpu")
    if not st._rs.build_info()["features"]["nn"]:
        assert "NetworkTrainer" not in st.__all__ and "NetworkTrainer" not in st._rs.__all__
        assert not hasattr(st, "NetworkTrainer")
        assert not hasattr(st.nn, "ModuleTrainer") and "ModuleTrainer" not in dir(st.nn)
        assert st.check_example("trainers")["alternative"]["name"] == "linear-fit"
        return
    from spiraltorch.nn import ModuleTrainer as Network
    assert "NetworkTrainer" in st.__all__ and "NetworkTrainer" in st._rs.__all__
    assert st.NetworkTrainer is st._rs.NetworkTrainer is Network is st.nn.ModuleTrainer
    assert st.LinearTrainer is not st.NetworkTrainer
    assert "module" in st.NetworkTrainer.__doc__.lower()
    assert st.runtime_import_probe("spiraltorch.nn")["imported"] is True
    with pytest.raises(TypeError):
        st.NetworkTrainer(1, 1)


def test_missing_nn_never_masquerades_as_a_network_trainer(monkeypatch):
    root = object()
    monkeypatch.setattr(st, "ModuleTrainer", root, raising=False)
    monkeypatch.setattr(st, "_rs", SimpleNamespace(nn=SimpleNamespace(), ModuleTrainer=root))
    empty = st._ForwardingModule("spiraltorch.nn", "Empty", "nn")
    monkeypatch.setattr(st, "nn", empty)
    assert "ModuleTrainer" not in dir(empty)
    with pytest.raises(AttributeError, match="native nn feature"):
        getattr(empty, "ModuleTrainer")
    with pytest.raises(RuntimeError, match="native nn extension"):
        st.SpiralSession.trainer(SimpleNamespace())


def test_offline_examples_and_choice_functions_are_in_the_type_exports():
    import ast
    from pathlib import Path

    tree = ast.parse(Path(st.__file__).with_suffix(".pyi").read_text(encoding="utf-8"))
    exported = next(ast.literal_eval(s.value) for s in tree.body if isinstance(s, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "__all__" for t in s.targets))
    expected = {"LinearTrainer", "NetworkTrainer", "check_example", "example_source",
                "find_examples", "suggest_example_terms",
                "ChoiceLedger", "ChoiceTrace", "zspace_choice_orbit",
                "encode_zspace_batch", "inspect_zspace_texts", "ZSpaceTextBatch"}
    expected.update(x for x in st.__all__ if x.startswith("choice_"))
    assert expected <= set(exported)


def test_missing_extension_does_not_pass_for_a_python_wrapper(monkeypatch, capsys):
    monkeypatch.setattr(st, "_rs", None)
    assert checks.main(["choice-trace"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "missing"
    assert "_rs._ChoiceTrace.advance" in result["missing"]
    assert result["alternative"] is None
    assert not result["native_loaded"]
    assert st.check_example("choice-patch", include_paths=True)["paths"]["extension"] is None


@pytest.mark.parametrize("version", [None, 0, 2, True])
def test_older_native_does_not_receive_masked_writes(monkeypatch, version):
    calls = []
    native = SimpleNamespace(_choice_patch=lambda *a: calls.append(a))
    if version is not None:
        native.CHOICE_PATCH_WRITE_MASK_VERSION = version
    monkeypatch.setattr(st, "_rs", native)
    with pytest.raises(RuntimeError, match="write_mask"):
        st.choice_patch(None, None, [[0, 1]], write_mask=[False])
    assert not calls
    st.choice_patch(None, None, [[0, 1]])
    assert len(calls) == 1


@pytest.mark.parametrize("recipe,path,key", [
    ("choice-probes", "choice_probe_plan", "budget"),
    ("choice-target", "choice_target_plan", "budget"),
    ("training-basics", "nn.Linear", "name"),
    ("sgd", "AutogradSgd", "learning_rate"),
])
def test_probe_checks_keywords_used_in_examples(recipe, path, key):
    def old(budget, name, learning_rate, /, *, geometry=None, ridge=None):
        raise AssertionError("probing must not run code")

    package = SimpleNamespace(choice_probe_plan=old, choice_target_plan=old,
                              nn=SimpleNamespace(Linear=old), AutogradSgd=old)
    missing, _ = checks._probe(package, recipe)
    assert f"{path}({key}=)" in missing


def test_abbreviated_option_does_not_echo_input(capsys):
    with pytest.raises(SystemExit) as exc:
        checks.main(["--fi", "private-lookup", "business-name"])
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    assert not out and "business-name" not in err and "private-lookup" not in err


@pytest.mark.skipif(not callable(getattr(getattr(st, "nn", None), "Linear", None)),
                    reason="native-only")
def test_linear_public_signature_and_legacy_calls():
    sig = inspect.signature(st.nn.Linear)
    sig.bind(1, 2, name="head")
    with pytest.raises(TypeError):
        sig.bind(input_dim=1, output_dim=2)
    for linear in (st.nn.Linear(1, 2, name="head"), st.nn.Linear("head", 1, 2),
                   st.nn.Linear(1, 2, "head")):
        assert set(dict(linear.state_dict())) == {"head::weight", "head::bias"}


def test_standalone_checker_can_inspect_an_older_installation(monkeypatch, capsys):
    # Running the file directly must not import helpers from the installed wheel.
    standalone = runpy.run_path(checks.__file__)
    old = SimpleNamespace(_rs=SimpleNamespace(CHOICE_PATCH_WRITE_MASK_VERSION=True))
    missing, _ = standalone["_probe"](old, "choice-patch")
    assert "_rs.CHOICE_PATCH_WRITE_MASK_VERSION=1" in missing
    monkeypatch.setattr(st, "_rs", old._rs)
    assert standalone["main"](["choice-patch"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert "_rs.CHOICE_PATCH_WRITE_MASK_VERSION=1" in result["missing"]


@pytest.mark.parametrize("repeat_path", [False, True])
def test_standalone_checker_ignores_adjacent_extension(tmp_path, repeat_path):
    checker = tmp_path / "source" / "spiraltorch"
    installed = tmp_path / "site" / "spiraltorch"
    checker.mkdir(parents=True)
    installed.mkdir(parents=True)
    script = checker / "example_check.py"
    shutil.copyfile(checks.__file__, script)
    # Like a co-located .abi3.so, this must not shadow the installed package.
    (checker / "spiraltorch.py").write_text(
        "raise AssertionError('loaded adjacent module')\n", encoding="utf-8"
    )
    (installed / "__init__.py").write_text(
        "__version__ = '0.4.33'\n_rs = object()\n", encoding="utf-8"
    )
    env = dict(os.environ, PYTHONPATH=str(installed.parent), PYTHONNOUSERSITE="1")
    if repeat_path:
        env["PYTHONPATH"] = os.pathsep.join([str(checker), str(installed.parent)])
        if os.name == "posix":
            loop = tmp_path / "loop"
            loop.symlink_to(loop)
            env["PYTHONPATH"] += os.pathsep + str(loop)
    env.pop("PYTHONSAFEPATH", None)
    result = subprocess.run(
        [sys.executable, "-B", "-S", str(script), "choice-patch"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 1 and not result.stderr, result.stderr
    report = json.loads(result.stdout)
    assert report["module_version"] == "0.4.33" and report["native_loaded"]
    assert "_rs.CHOICE_PATCH_WRITE_MASK_VERSION=1" in report["missing"]


@pytest.mark.skipif(st._rs is None, reason="native-only")
@pytest.mark.parametrize(("recipe", "absent"), [
    ("choice-credit", "detach"),
    ("choice-sensitivity", "state"),
    ("choice-handoff", "write_mask"),
])
def test_checker_partial_ledger(monkeypatch, recipe, absent):
    ledger = st._rs._ChoiceLedger
    old = SimpleNamespace(**{
        k: getattr(ledger, k) for k in dir(ledger) if k != absent and not k.startswith("_")
    })
    monkeypatch.setattr(st._rs, "_ChoiceLedger", old)
    missing, unknown = checks._probe(st, recipe)
    assert missing == ["_rs._ChoiceLedger." + absent] and not unknown


def test_constructor_name_cannot_collide_with_dimensions():
    def old(name, input_dim, output_dim):
        raise AssertionError("probing must not run code")

    package = SimpleNamespace(nn=SimpleNamespace(Linear=old))
    missing, _ = checks._probe(package, "training-basics")
    assert "nn.Linear(name=)" in missing


def test_older_native_does_not_claim_to_protect_rows():
    graph = type("Graph", (), {k: object for k in (
        "variable", "constant", "tolist", "cross_entropy_with_logits", "backward", "grad",
    )})
    fake = SimpleNamespace(AutogradTensor=graph, choice_patch=st.choice_patch,
                           tensor=object, Tensor=type("Tensor", (), {"tolist": object}),
                           _rs=SimpleNamespace(_choice_patch=lambda: None))
    missing, unknown = checks._probe(fake, "choice-patch")
    assert missing == ["_rs.CHOICE_PATCH_WRITE_MASK_VERSION=1"] and not unknown
    fake._rs.CHOICE_PATCH_WRITE_MASK_VERSION = 1
    assert checks._probe(fake, "choice-patch") == ([], [])


def test_keyword_checks_distinguish_unknown_from_missing():
    def ordinary(response):
        raise AssertionError("do not call")

    def variadic(response, **options):
        raise AssertionError("do not call")

    old = SimpleNamespace(api_llm_usage_from_response=ordinary)
    missing, unknown = checks._probe(old, "usage-provenance")
    assert missing == ["api_llm_usage_from_response(derive_total=)"] and not unknown
    old.api_llm_usage_from_response = variadic
    assert checks._probe(old, "usage-provenance") == ([], missing)


def test_legacy_orbit_orders_rejects_mirrored_keyword(monkeypatch, capsys):
    def old_orders(size):
        raise AssertionError("checker must not call native operations")

    monkeypatch.setattr(st, "_rs", SimpleNamespace(_choice_orbit_orders=old_orders,
                                                    _zspace_choice_orbit=object))
    assert checks.main(["choice-orbit"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["missing"] == ["_rs._choice_orbit_orders(mirrored=)"]


def test_only_source_imports_may_use_a_cargo_target(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    binding = root / "bindings" / "st-py"
    binding.mkdir(parents=True)
    (root / "Cargo.toml").touch()
    (root / "target").mkdir()
    monkeypatch.setattr(st, "__file__", str(binding / "spiraltorch" / "__init__.py"))
    assert st._workspace_root_for_dev() is None
    (binding / "Cargo.toml").touch()
    assert st._workspace_root_for_dev() == root.resolve()
    monkeypatch.setattr(st, "__file__", str(root / ".venv/site-packages/spiraltorch/__init__.py"))
    monkeypatch.setenv("SPIRALTORCH_DEV_NATIVE_FROM_TARGET", "true")
    assert st._workspace_root_for_dev() is None


@pytest.mark.parametrize("recipe", ["choice-trace", "choice-weave", "zspace-text"])
def test_recommendations_require_native_support(monkeypatch, recipe):
    native = SimpleNamespace(Tensor=object, LanguageWaveEncoder=object)
    monkeypatch.setattr(st, "_rs", native)
    assert st.check_example(recipe)["alternative"] is None
    native._choice_paths = object
    native.LanguageWaveEncoder = type("Encoder", (), {"encode_z_space": object})
    expected = "encode_zspace" if recipe == "zspace-text" else "choice_paths"
    assert st.check_example(recipe)["alternative"]["name"] == expected


@pytest.mark.skipif(st._rs is None, reason="native-only")
def test_current_native_surface_and_opt_in_paths():
    nn = st._rs.build_info()["features"]["nn"]
    requires_nn = {"trainers", "training-basics", "native-generation", "keyed-prefix-transport"}
    for name in checks._RECIPES:
        result = st.check_example(name, include_paths=True)
        expected = "missing" if not nn and name in requires_nn else "available"
        assert result["status"] == expected, result
        assert result["paths"]["extension"] and result["paths"]["facade"]
        assert result["native_version"] == st._rs.build_info()["version"]
