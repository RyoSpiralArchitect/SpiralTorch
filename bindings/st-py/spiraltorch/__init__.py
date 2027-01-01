"""SpiralTorch: Rust-backed learning and inference.

Start offline with find_examples("inventory") or find_examples("訂正").
No hits? Try suggest_example_terms(query) or find_examples(language="ja").
For each hit, pass hit["example"] to check_example to inspect the installed
API. If hit["has_source"], example_source returns code without executing it.
"""
from __future__ import annotations

import contextlib as _contextlib
import copy as _copy
import json as _json
import math as _math
import os as _os
import pathlib as _pathlib
import time as _time
import threading as _threading
import types as _types
import sys
import importlib.abc as _importlib_abc
import importlib.machinery as _importlib_machinery
import importlib.util as _importlib_util
import weakref as _weakref
from collections import deque as _deque
from collections.abc import Iterable as _IterableABC, Sequence as _SequenceABC
from dataclasses import dataclass as _dataclass
from importlib import import_module
from typing import (
    Any as _Any,
    Callable as _Callable,
    Dict as _Dict,
    Iterable as _Iterable,
    List as _List,
    Literal as _Literal,
    Mapping as _Mapping,
    Optional as _Optional,
    Sequence as _Sequence,
    Tuple as _Tuple,
    NoReturn as _NoReturn,
)
from importlib.metadata import version as _pkg_version, PackageNotFoundError

from .optim import Amegagrad, amegagrad

_dataset: _types.ModuleType | None = None
_DATASET_NATIVE_AVAILABLE = False


def _require_dataset_native(feature: str) -> _NoReturn:
    raise RuntimeError(
        "SpiralTorch dataset helpers require the compiled nn extension; "
        f"{feature} is unavailable in this build."
    )


def _session_tensor_type() -> type | None:
    if isinstance(_TensorFastType, type):
        return _TensorFastType
    tensor_type = globals().get("Tensor")
    return tensor_type if isinstance(tensor_type, type) else None


def _session_require_tensor(value: _Any, *, label: str):
    tensor_type = _session_tensor_type()
    if tensor_type is not None and isinstance(value, tensor_type):
        return value

    if tensor_type is not None:
        try:
            return tensor_type(value)
        except Exception:
            pass

    dlpack_export = getattr(value, "__dlpack__", None)
    if callable(dlpack_export):
        try:
            capsule = dlpack_export()
        except TypeError:
            try:
                capsule = dlpack_export(None)
            except Exception as exc:  # pragma: no cover - defensive, exercised via runtime
                raise TypeError(
                    f"{label} exposes __dlpack__() but raised {exc.__class__.__name__}: {exc}"
                ) from exc
        except Exception as exc:  # pragma: no cover - defensive, exercised via runtime
            raise TypeError(
                f"{label} exposes __dlpack__() but raised {exc.__class__.__name__}: {exc}"
            ) from exc

        converter = None
        if tensor_type is not None:
            converter = getattr(tensor_type, "from_dlpack", None)
        if not callable(converter):
            converter = globals().get("from_dlpack")
        if callable(converter):
            try:
                return converter(capsule)
            except Exception as exc:
                raise TypeError(
                    f"{label} could not be converted from __dlpack__(): {exc}"
                ) from exc
        raise TypeError(
            f"{label} exposes __dlpack__() but SpiralTorch does not provide from_dlpack()"
        )

    raise TypeError(
        f"{label} must be a SpiralTorch Tensor, convertible via Tensor(...), "
        "or expose __dlpack__()"
    )

from ._meta import (
    BUILD_FINGERPRINT,
    BUILD_ID,
    BUILD_MANIFEST,
    BUILD_MANIFEST_JSON,
    _source_workspace,
)
from ._zspace_aliases import (
    PRIMARY_ZSPACE_METRIC_ALIASES,
    ZSPACE_METRIC_ALIASES,
)

_rs: _types.ModuleType | None = None


def _install_spiral_rl_stub() -> None:
    """Populate the public reinforcement-learning namespace with a friendly stub."""

    module = sys.modules.get("spiral_rl")
    if module is None:
        module = _types.ModuleType("spiral_rl")
        sys.modules["spiral_rl"] = module

    module.__doc__ = (
        "SpiralTorch reinforcement learning stub (native extension unavailable)."
    )
    module.__spiraltorch_placeholder__ = True

    def _rl_stub_error(feature: str) -> RuntimeError:
        raise RuntimeError(
            "SpiralTorch reinforcement learning stub: "
            f"'{feature}' requires the native extension. "
            "Install a wheel with compiled components or build the native module from source."
        )

    class _RLStubBase:
        """Base for RL stubs that consistently signal the missing native extension."""

        __slots__ = ()

        def __init__(self, *args: _Any, **kwargs: _Any) -> None:
            _rl_stub_error(f"{self.__class__.__name__}()")

        def _missing(self, feature: str) -> _NoReturn:
            _rl_stub_error(f"{self.__class__.__name__}.{feature}")

        def select_action(self, *args: _Any, **kwargs: _Any) -> _NoReturn:  # pragma: no cover - exercised via tests
            self._missing("select_action")

        def select_actions(self, *args: _Any, **kwargs: _Any) -> _NoReturn:  # pragma: no cover - exercised via tests
            self._missing("select_actions")

        def q_values(self, *args: _Any, **kwargs: _Any) -> _NoReturn:
            self._missing("q_values")

        def greedy_action(self, *args: _Any, **kwargs: _Any) -> _NoReturn:
            self._missing("greedy_action")

        def policy_report(self, *args: _Any, **kwargs: _Any) -> _NoReturn:
            self._missing("policy_report")

        def select_action_trace(self, *args: _Any, **kwargs: _Any) -> _NoReturn:
            self._missing("select_action_trace")

        def update(self, *args: _Any, **kwargs: _Any) -> _NoReturn:  # pragma: no cover - exercised via tests
            self._missing("update")

        def update_batch(self, *args: _Any, **kwargs: _Any) -> _NoReturn:  # pragma: no cover - exercised via tests
            self._missing("update_batch")

        @property
        def epsilon(self) -> float:
            self._missing("epsilon")

        def set_epsilon(self, *args: _Any, **kwargs: _Any) -> _NoReturn:
            self._missing("set_epsilon")

        def set_exploration(self, *args: _Any, **kwargs: _Any) -> _NoReturn:
            self._missing("set_exploration")

        def state_dict(self) -> _Dict[str, _Any]:
            self._missing("state_dict")

        def load_state_dict(self, *args: _Any, **kwargs: _Any) -> _NoReturn:
            self._missing("load_state_dict")

    class stAgent(_RLStubBase):
        """Stub implementation for :class:`spiral_rl.stAgent`."""

    class PpoAgent(_RLStubBase):
        """Stub implementation for :class:`spiral_rl.PpoAgent`."""

        def score_actions(self, *args: _Any, **kwargs: _Any) -> _NoReturn:
            self._missing("score_actions")

        def value(self, *args: _Any, **kwargs: _Any) -> _NoReturn:
            self._missing("value")

    class SacAgent(_RLStubBase):
        """Stub implementation for :class:`spiral_rl.SacAgent`."""

        def sample_action(self, *args: _Any, **kwargs: _Any) -> _NoReturn:
            self._missing("sample_action")

        def jitter(self, *args: _Any, **kwargs: _Any) -> _NoReturn:
            self._missing("jitter")

    exports = {
        "stAgent": stAgent,
        "DqnAgent": stAgent,
        "PyDqnAgent": stAgent,
        "PpoAgent": PpoAgent,
        "SacAgent": SacAgent,
    }

    for name, value in exports.items():
        value.__module__ = "spiral_rl"
        setattr(module, name, value)
        globals()[name] = value

    module.__all__ = sorted(exports)

    spiraltorch_module = globals().get("spiral_rl")
    if isinstance(spiraltorch_module, _types.ModuleType):
        spiraltorch_module.__doc__ = module.__doc__
        forward_exports = set(getattr(spiraltorch_module, "__all__", ()))
        forward_exports.update(exports)
        spiraltorch_module.__all__ = sorted(forward_exports)
        for name, value in exports.items():
            setattr(spiraltorch_module, name, value)

_PREDECLARED_SUBMODULES: list[tuple[str, str]] = [
    ("nn", "SpiralTorch neural network primitives"),
    ("frac", "Fractal & fractional tools"),
    ("dataset", "Datasets & loaders"),
    ("linalg", "Linear algebra utilities"),
    ("optim", "Optimizers / gradient tapes"),
    ("ops", "Custom operator registry"),
    ("planner", "Planning & device heuristics"),
    ("sot", "SoT-3Dφ spiral planners"),
    ("spiralk", "SpiralK DSL & hint bridges"),
    ("psi", "Psi synchro & resonance telemetry"),
    ("text", "Contextual resonance text tools"),
    ("qr", "Quantum reality overlays"),
    ("theory", "Theory models (Z-relativity, metrics, ...)"),
    ("julia", "Julia bridge helpers"),
    ("geometry", "Geometry probe context helpers"),
    ("scale_stack", "Scale persistence helpers"),
    ("rl", "Reinforcement learning primitives"),
    ("robotics", "Robotics & Z-space dynamics"),
    ("spiral_rl", "Reinforcement learning components"),
    ("rec", "Reconstruction / signal processing"),
    ("safety", "Safety and drift-response linguistics helpers"),
    ("kv", "Key-value persistence helpers"),
    ("wgpu", "WGPU kernel catalog and reports"),
    ("telemetry", "Telemetry / dashboards / metrics"),
    ("plugin", "Plugin/event observability"),
    ("ecosystem", "Integrations & ecosystem glue"),
    ("selfsup", "Self-supervised objectives"),
    ("export", "Model export & compression"),
    ("compat", "Interoperability bridges"),
    ("hpo", "Hyper-parameter optimization tools"),
    ("inference", "Safety inference runtime & auditing"),
    ("zspace", "Z-space training helpers"),
    ("vision", "SpiralTorchVision orchestration"),
    ("canvas", "Canvas transformer utilities"),
]

_RENAMED_EXPORTS: dict[str, str] = {
    "DqnAgent": "stAgent",
}

_CANONICAL_METRIC_NAMES: dict[str, str] = {
    str(alias).lower(): str(canonical).lower()
    for alias, canonical in ZSPACE_METRIC_ALIASES.items()
}
for _canonical in set(_CANONICAL_METRIC_NAMES.values()):
    _CANONICAL_METRIC_NAMES.setdefault(_canonical.lower(), _canonical.lower())

_RELEVANT_ZSPACE_METRICS = {"speed", "memory", "stability", "drs", "gradient"}


def _safe_getattr(obj: _Any, name: str, default: _Any = None) -> _Any:
    if obj is None or not name:
        return default
    try:
        return getattr(obj, name)
    except AttributeError:
        return default


def _resolve_rs_attr(candidate: str) -> _Any | None:
    if not candidate:
        return None
    target: _Any = _rs
    for part in candidate.split("."):
        target = _safe_getattr(target, part, None)
        if target is None:
            return None
    return target


def _workspace_root_for_dev() -> _pathlib.Path | None:
    root = _source_workspace(__file__)
    return root if root is not None and (root / "target").is_dir() else None


def _maybe_load_rs_from_target() -> _types.ModuleType | None:
    """Load the freshest in-tree native extension when developing from source.

    This keeps the Python package usable after `cargo build -p spiraltorch-py`
    without copying the compiled dylib/so into `bindings/st-py/spiraltorch/`.
    """

    existing = sys.modules.get("spiraltorch.spiraltorch")
    if isinstance(existing, _types.ModuleType):
        return existing

    root = _workspace_root_for_dev()
    if root is None:
        return None

    target_root = root / "target"
    candidates: list[_pathlib.Path] = []
    for rel in (
        "debug/libspiraltorch.dylib",
        "release/libspiraltorch.dylib",
        "maturin/libspiraltorch.dylib",
        "debug/libspiraltorch.so",
        "release/libspiraltorch.so",
        "maturin/libspiraltorch.so",
        "debug/spiraltorch.abi3.pyd",
        "release/spiraltorch.abi3.pyd",
        "maturin/spiraltorch.abi3.pyd",
        "debug/spiraltorch.pyd",
        "release/spiraltorch.pyd",
        "maturin/spiraltorch.pyd",
        "debug/spiraltorch.dll",
        "release/spiraltorch.dll",
        "maturin/spiraltorch.dll",
    ):
        path = target_root / rel
        if path.is_file():
            candidates.append(path)

    if not candidates:
        return None

    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    packaged_mtime = max(
        (
            packaged.stat().st_mtime
            for packaged in (
                _pathlib.Path(__file__).resolve().with_name("spiraltorch.abi3.so"),
                _pathlib.Path(__file__).resolve().with_name("spiraltorch.abi3.pyd"),
            )
            if packaged.exists()
        ),
        default=0.0,
    )

    force = str(_os.environ.get("SPIRALTORCH_DEV_NATIVE_FROM_TARGET", "")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if not force and newest.stat().st_mtime <= packaged_mtime:
        return None

    module_name = "spiraltorch.spiraltorch"
    loader = _importlib_machinery.ExtensionFileLoader(module_name, str(newest))
    spec = _importlib_util.spec_from_file_location(module_name, str(newest), loader=loader)
    if spec is None:
        return None

    module = _importlib_util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        return None
    return module


_parent_module = sys.modules[__name__]
for _name, _doc in _PREDECLARED_SUBMODULES:
    _fq = f"{__name__}.{_name}"
    _module = sys.modules.get(_fq)
    if _module is None:
        _module = _types.ModuleType(_fq, _doc)
        sys.modules[_fq] = _module
    elif _doc and not getattr(_module, "__doc__", None):
        _module.__doc__ = _doc
    setattr(_parent_module, _name, _module)
    globals()[_name] = _module

if "spiral_rl" not in sys.modules:
    _shim = _types.ModuleType("spiral_rl")
    # 参照される両方の候補名を用意しておく（実体は後で本物に差し替え）
    _shim.DqnAgent = type("DqnAgent", (), {})  # placeholder
    _shim.PyDqnAgent = type("PyDqnAgent", (), {})  # placeholder
    _shim.__spiraltorch_placeholder__ = True
    sys.modules["spiral_rl"] = _shim

_rs = _maybe_load_rs_from_target()
if _rs is not None:
    sys.modules["spiraltorch.spiraltorch"] = _rs

try:
    if _rs is None:
        _rs = import_module("spiraltorch.spiraltorch")
except ModuleNotFoundError as exc:
    if exc.name not in {"spiraltorch.spiraltorch", "spiraltorch"}:
        raise
    try:
        _rs = import_module("spiraltorch.spiraltorch_native")
    except ModuleNotFoundError as _native_exc:
        try:
            _rs = import_module("spiraltorch_native")
        except ModuleNotFoundError as _final_exc:
            if _native_exc.name not in {
                "spiraltorch.spiraltorch_native",
                "spiraltorch_native",
            }:
                raise
            if _final_exc.name not in {"spiraltorch.spiraltorch_native", "spiraltorch_native"}:
                raise
            _rs = None

if _rs is None:
    _install_spiral_rl_stub()


def _matching_native_mps_error(api_name: str) -> RuntimeError:
    return RuntimeError(
        f"{api_name} requires a matching SpiralTorch native extension with MPS report support; "
        "rebuild the native module from the current checkout."
    )


# --- begin: promote real rl submodule & alias DqnAgent->stAgent ---
try:
    _spiral_rl = globals().get("spiral_rl")
    if isinstance(_spiral_rl, _types.ModuleType):
        sys.modules["spiral_rl"] = _spiral_rl
        if hasattr(_spiral_rl, "stAgent") and not hasattr(_spiral_rl, "DqnAgent"):
            setattr(_spiral_rl, "DqnAgent", getattr(_spiral_rl, "stAgent"))
except Exception:
    pass


def _is_valid_rl_module(module: _types.ModuleType | None) -> bool:
    return bool(
        isinstance(module, _types.ModuleType)
        and not getattr(module, "__spiraltorch_placeholder__", False)
        and hasattr(module, "stAgent")
    )


def _spiraltorch_rl_module(*, load: bool) -> _types.ModuleType | None:
    parent = sys.modules.get(__name__)
    module = _safe_getattr(parent, "rl")
    if _is_valid_rl_module(module):
        return module
    for cached in ("spiraltorch.rl", "spiraltorch.spiral_rl"):
        candidate = sys.modules.get(cached)
        if _is_valid_rl_module(candidate):
            return candidate
    if load:
        for candidate in ("spiraltorch.rl", "spiraltorch.spiral_rl"):
            try:
                resolved = import_module(candidate)
            except ModuleNotFoundError:
                continue
            if _is_valid_rl_module(resolved):
                return resolved
    return None


class _SpiralTorchRLLazyLoader(_importlib_abc.Loader):
    def create_module(self, spec):  # type: ignore[override]
        module = _spiraltorch_rl_module(load=True)
        if module is None:
            raise ModuleNotFoundError("spiraltorch.rl module is unavailable")
        sys.modules.setdefault(spec.name, module)
        return module

    def exec_module(self, module):  # type: ignore[override]
        sys.modules.setdefault("rl", module)


class _SpiralTorchRLAliasFinder(_importlib_abc.MetaPathFinder):
    def __init__(self) -> None:
        self._loader = _SpiralTorchRLLazyLoader()

    def find_spec(self, fullname, path, target=None):  # type: ignore[override]
        if fullname != "rl" or fullname in sys.modules:
            return None
        if _spiraltorch_rl_module(load=False) is None:
            return None
        return _importlib_util.spec_from_loader(fullname, self._loader, origin="spiraltorch")


_RL_ALIAS_FINDER: _SpiralTorchRLAliasFinder | None = None


def _ensure_rl_lazy_alias() -> None:
    global _RL_ALIAS_FINDER
    if "rl" in sys.modules:
        return
    if _spiraltorch_rl_module(load=False) is None:
        return
    if _RL_ALIAS_FINDER is None:
        _RL_ALIAS_FINDER = _SpiralTorchRLAliasFinder()
    for finder in sys.meta_path:
        if finder is _RL_ALIAS_FINDER:
            break
    else:
        sys.meta_path.insert(0, _RL_ALIAS_FINDER)


_ensure_rl_lazy_alias()
try:
    __version__ = _pkg_version("spiraltorch")
except PackageNotFoundError:
    __version__ = "0.0.0+local"


def find_examples(
    query: str = "", *, language: _Literal["en", "ja"] | None = None,
) -> list[dict[str, _Any]]:
    """Search by purpose, e.g. find_examples("regression") or find_examples("在庫").

    Match English or Japanese words, including mixed queries like "履歴 VJP".
    Set language="ja" or "en" to select the descriptions, not the matches.
    Each hit has example, description and has_source. Use hit["example"] with
    check_example to check the installed API and example_source to read a
    snippet. Listing examples never runs them.
    If no hits, try suggest_example_terms(query) or find_examples(language="ja").
    """
    from .example_check import find_examples as _find
    return _find(query, language=language)


def suggest_example_terms(query: str) -> list[str]:
    """Return up to three catalogue words to try separately after an empty search.

    No matches are silently added to find_examples. For example, try
    find_examples(term) for each term in suggest_example_terms("宛先の訂正").
    This only matches literal text in a local catalogue, not sentence meaning.
    """
    from .example_check import suggest_example_terms as _suggest
    return _suggest(query)


def check_example(name: str, *, include_paths: bool = False) -> dict[str, _Any]:
    """Check a named example's imports and arguments without running it."""
    from .example_check import check_example as _check
    return _check(name, include_paths=include_paths)


def example_source(name: str) -> str:
    """Return a built-in CPU example as text without executing it."""
    from .example_check import example_source as _source
    return _source(name)


def print_build_id(*, verbose: bool = False) -> None:
    """Display the build identifier embedded in the wheel."""

    if verbose:
        print(f"[SpiralTorch] Build manifest: {BUILD_MANIFEST_JSON}")
    else:
        print(f"[SpiralTorch] Build ID: {BUILD_ID} ({BUILD_FINGERPRINT})")


def build_manifest() -> dict[str, _Any]:
    """Return a copy of the structured build metadata."""

    return dict(BUILD_MANIFEST)

from .zspace_inference import (
    ZMetrics,
    ZSpaceControlGradient,
    ZSpaceDecoded,
    ZSpaceInference,
    ZSpacePosterior,
    ZSpacePartialBundle,
    ZSpaceTelemetryFrame,
    ZSpaceInferenceRuntime,
    ZSpaceInferencePipeline,
    ZSPACE_CANONICAL_METRIC_GRADIENT_BASIS,
    ZSPACE_POSTERIOR_LATENT_GRADIENT_BASIS,
    inference_to_mapping,
    inference_to_zmetrics,
    prepare_trainer_step_payload,
    topos_control_signal,
    topos_optimizer_snapshot,
    topos_training_hints,
    topos_training_plan,
    topos_inference_hints,
    topos_inference_plan,
    topos_runtime_profile,
    topos_runtime_route,
    topos_zspace_projection,
    topos_control_partial,
    canvas_partial_from_snapshot,
    canvas_coherence_partial,
    elliptic_partial_from_telemetry,
    coherence_partial_from_diagnostics,
    zspace_coherence_distribution_witness,
    validate_zspace_coherence_distribution_witness,
    zspace_coherence_project,
    zspace_posterior_decode,
    zspace_posterior_project,
    decode_zspace_embedding,
    blend_zspace_partials,
    zspace_partial_fusion,
    zspace_metric_gradient_projection,
    zspace_telemetry_fusion,
    compile_inference,
    infer_canvas_snapshot,
    infer_canvas_transformer,
    infer_coherence_diagnostics,
    infer_coherence_from_sequencer,
    infer_canvas_with_coherence,
    infer_with_partials,
    infer_from_partial,
    weights_partial_from_dlpack,
    weights_partial_from_compat,
    infer_weights_from_dlpack,
    infer_weights_from_compat,
)
from .training_telemetry import training_telemetry_projection
from .concept_diffusion import zspace_concept_diffusion
from .free_energy import zspace_free_energy
from .zspace_optimizer import (
    ZSPACE_META_OBJECTIVE_FORMULA,
    ZSPACE_META_OPTIMIZER_CONTRACT_VERSION,
    ZSPACE_META_OPTIMIZER_KIND,
    ZSPACE_META_OPTIMIZER_SEMANTIC_BACKEND,
    ZSPACE_META_OPTIMIZER_SEMANTIC_OWNER,
    ZSPACE_OPTIMIZER_FEEDBACK_CONTRACT_VERSION,
    ZSPACE_OPTIMIZER_FEEDBACK_CONTROL_RULE,
    ZSPACE_OPTIMIZER_FEEDBACK_KIND,
    ZSPACE_OPTIMIZER_FEEDBACK_SEMANTIC_BACKEND,
    ZSPACE_OPTIMIZER_FEEDBACK_SEMANTIC_OWNER,
    ZSPACE_PARAMETER_CONTROL_CONTRACT_VERSION,
    ZSPACE_PARAMETER_CONTROL_KIND,
    ZSPACE_PARAMETER_CONTROL_MAX_LEARNING_RATE_SCALE,
    ZSPACE_PARAMETER_CONTROL_MIN_LEARNING_RATE_SCALE,
    ZSPACE_PARAMETER_CONTROL_SEMANTIC_BACKEND,
    ZSPACE_PARAMETER_CONTROL_SEMANTIC_OWNER,
    ZSPACE_PARAMETER_TRAJECTORY_CONTRACT_VERSION,
    ZSPACE_PARAMETER_TRAJECTORY_DOSE_PRESERVING_COMPLEMENT_RULE,
    ZSPACE_PARAMETER_TRAJECTORY_KIND,
    ZSPACE_PARAMETER_TRAJECTORY_POLICIES,
    ZSPACE_PARAMETER_TRAJECTORY_POLICY_CONTRACT_VERSION,
    ZSPACE_PARAMETER_TRAJECTORY_POLICY_KIND,
    ZSPACE_PARAMETER_TRAJECTORY_POLICY_SEMANTIC_BACKEND,
    ZSPACE_PARAMETER_TRAJECTORY_POLICY_SEMANTIC_OWNER,
    ZSPACE_PARAMETER_TRAJECTORY_SEMANTIC_BACKEND,
    ZSPACE_PARAMETER_TRAJECTORY_SEMANTIC_OWNER,
    ZSPACE_POLARITY_EVIDENCE_AGGREGATION_RULE,
    ZSPACE_POLARITY_EVIDENCE_CONTRACT_VERSION,
    ZSPACE_POLARITY_EVIDENCE_CONTRAST_RULE,
    ZSPACE_POLARITY_EVIDENCE_KIND,
    ZSPACE_POLARITY_EVIDENCE_MAX_SAFE_SEED,
    ZSPACE_POLARITY_EVIDENCE_SEMANTIC_BACKEND,
    ZSPACE_POLARITY_EVIDENCE_SEMANTIC_OWNER,
    validate_zspace_parameter_trajectory,
    validate_zspace_parameter_trajectory_policy,
    validate_zspace_polarity_evidence,
    zspace_meta_optimizer_init,
    zspace_meta_optimizer_restore,
    zspace_meta_optimizer_step,
    zspace_optimizer_feedback_control,
    zspace_optimizer_feedback_init,
    zspace_optimizer_feedback_observe,
    zspace_optimizer_feedback_restore,
    zspace_parameter_control,
    zspace_parameter_trajectory,
    zspace_parameter_trajectory_policy,
    zspace_polarity_evidence,
)
from .generation_control import zspace_generation_control
from .generation_evidence import (
    ZSPACE_GENERATION_EVIDENCE_CONTRACT_VERSION,
    ZSPACE_GENERATION_EVIDENCE_KIND,
    ZSPACE_GENERATION_EVIDENCE_LOOP_SCORE_RULE,
    ZSPACE_GENERATION_EVIDENCE_MAX_SAFE_INTEGER,
    ZSPACE_GENERATION_EVIDENCE_MAX_SAMPLES,
    ZSPACE_GENERATION_EVIDENCE_MAX_TOKENS_PER_SAMPLE,
    ZSPACE_GENERATION_EVIDENCE_MAX_TOTAL_TOKENS,
    ZSPACE_GENERATION_EVIDENCE_METRIC_RULE,
    ZSPACE_GENERATION_EVIDENCE_NGRAM_ORDERS,
    ZSPACE_GENERATION_EVIDENCE_PERIODIC_SUFFIX_MAX_PERIOD,
    ZSPACE_GENERATION_EVIDENCE_PERIODIC_SUFFIX_MIN_REPETITIONS,
    ZSPACE_GENERATION_EVIDENCE_SEMANTIC_BACKEND,
    ZSPACE_GENERATION_EVIDENCE_SEMANTIC_OWNER,
    validate_zspace_generation_evidence,
    zspace_generation_evidence,
)
from .runtime_protocol_catalog import (
    ZSPACE_RUNTIME_PROTOCOL_CATALOG_CONTRACT_VERSION,
    ZSPACE_RUNTIME_PROTOCOL_CATALOG_ID_RULE,
    ZSPACE_RUNTIME_PROTOCOL_CATALOG_KIND,
    ZSPACE_RUNTIME_PROTOCOL_CATALOG_SEMANTIC_BACKEND,
    ZSPACE_RUNTIME_PROTOCOL_CATALOG_SEMANTIC_OWNER,
    ZSPACE_RUNTIME_PROTOCOL_CATALOG_STATUS,
    validate_zspace_runtime_protocol_catalog,
    zspace_runtime_protocol_catalog,
)
from .periodicity import (
    ZSPACE_PERIODICITY_ANALYSIS_ID_RULE,
    ZSPACE_PERIODICITY_CONTRACT_VERSION,
    ZSPACE_PERIODICITY_EVIDENCE_BOUNDARY,
    ZSPACE_PERIODICITY_KIND,
    ZSPACE_PERIODICITY_MAX_COMPARISON_WORK,
    ZSPACE_PERIODICITY_MAX_MINIMUM_REPETITIONS,
    ZSPACE_PERIODICITY_MAX_PERIOD,
    ZSPACE_PERIODICITY_MAX_SAFE_INTEGER,
    ZSPACE_PERIODICITY_MAX_TOKENS,
    ZSPACE_PERIODICITY_RULE,
    ZSPACE_PERIODICITY_SEMANTIC_BACKEND,
    ZSPACE_PERIODICITY_SEMANTIC_OWNER,
    ZSPACE_PERIODIC_SUFFIX_MAX_PERIOD,
    ZSPACE_PERIODIC_SUFFIX_MIN_REPETITIONS,
    validate_zspace_periodicity,
    zspace_periodicity,
)
from .zspace_dynamics import (
    ZSPACE_STOCHASTIC_SCHRODINGER_EVIDENCE_BOUNDARY,
    ZSPACE_STOCHASTIC_SCHRODINGER_FORWARD_CONTRACT_VERSION,
    ZSPACE_STOCHASTIC_SCHRODINGER_FORWARD_KIND,
    ZSPACE_STOCHASTIC_SCHRODINGER_ID_RULE,
    ZSPACE_STOCHASTIC_SCHRODINGER_MAX_FEATURES,
    ZSPACE_STOCHASTIC_SCHRODINGER_MAX_ROWS,
    ZSPACE_STOCHASTIC_SCHRODINGER_MAX_VALUES,
    ZSPACE_STOCHASTIC_SCHRODINGER_PROTOCOL_OWNER,
    ZSPACE_STOCHASTIC_SCHRODINGER_SEMANTIC_BACKEND,
    ZSPACE_STOCHASTIC_SCHRODINGER_SEMANTIC_OWNER,
    ZSPACE_STOCHASTIC_SCHRODINGER_VJP_CONTRACT_VERSION,
    ZSPACE_STOCHASTIC_SCHRODINGER_VJP_KIND,
    ZSPACE_STOCHASTIC_SCHRODINGER_VJP_SEMANTICS,
    validate_zspace_stochastic_schrodinger_forward,
    validate_zspace_stochastic_schrodinger_vjp,
    zspace_stochastic_schrodinger_forward,
    zspace_stochastic_schrodinger_vjp,
    zspace_stochastic_schrodinger_complex_step,
    validate_zspace_stochastic_schrodinger_complex,
)
from .semantic_review import (
    ZSPACE_SEMANTIC_REVIEW_CANDIDATE_LABELS,
    ZSPACE_SEMANTIC_REVIEW_DRAFT_CONTRACT_VERSION,
    ZSPACE_SEMANTIC_REVIEW_DRAFT_KIND,
    ZSPACE_SEMANTIC_REVIEW_DRAFT_SCHEMA,
    ZSPACE_SEMANTIC_REVIEW_EVIDENCE_BOUNDARY,
    ZSPACE_SEMANTIC_REVIEW_MAP_COMMITMENT_VERSION,
    ZSPACE_SEMANTIC_REVIEW_MAP_ID_RULE,
    ZSPACE_SEMANTIC_REVIEW_MAP_SCHEMA,
    ZSPACE_SEMANTIC_REVIEW_MAP_STATUS,
    ZSPACE_SEMANTIC_REVIEW_MAX_ARM_NAME_BYTES,
    ZSPACE_SEMANTIC_REVIEW_MAX_CONTINUATION_BYTES,
    ZSPACE_SEMANTIC_REVIEW_MAX_GROUPS,
    ZSPACE_SEMANTIC_REVIEW_MAX_INSTRUCTIONS_BYTES,
    ZSPACE_SEMANTIC_REVIEW_MAX_MAP_ENTRIES,
    ZSPACE_SEMANTIC_REVIEW_MAX_PACKET_TEXT_BYTES,
    ZSPACE_SEMANTIC_REVIEW_MAX_PROMPT_BYTES,
    ZSPACE_SEMANTIC_REVIEW_MAX_SAFE_INTEGER,
    ZSPACE_SEMANTIC_REVIEW_PACKET_CONTRACT_VERSION,
    ZSPACE_SEMANTIC_REVIEW_PACKET_ID_RULE,
    ZSPACE_SEMANTIC_REVIEW_PACKET_KIND,
    ZSPACE_SEMANTIC_REVIEW_PACKET_SCHEMA,
    ZSPACE_SEMANTIC_REVIEW_PACKET_STATUS,
    ZSPACE_SEMANTIC_REVIEW_PACKET_TEXT_BYTE_RULE,
    ZSPACE_SEMANTIC_REVIEW_PREFERENCE_VALUES,
    ZSPACE_SEMANTIC_REVIEW_RESPONSE_CONTRACT_VERSION,
    ZSPACE_SEMANTIC_REVIEW_SCORE_DIMENSIONS,
    ZSPACE_SEMANTIC_REVIEW_SCORE_MAXIMUM,
    ZSPACE_SEMANTIC_REVIEW_SCORE_MINIMUM,
    ZSPACE_SEMANTIC_REVIEW_SEMANTIC_BACKEND,
    ZSPACE_SEMANTIC_REVIEW_SEMANTIC_OWNER,
    ZSPACE_SEMANTIC_REVIEW_UNBLIND_CONTRACT_VERSION,
    ZSPACE_SEMANTIC_REVIEW_UNBLIND_KIND,
    new_zspace_semantic_review_draft,
    seal_zspace_semantic_review_packet,
    summarize_zspace_semantic_review_draft,
    unblind_zspace_semantic_review,
    validate_zspace_semantic_review_draft_receipt,
    validate_zspace_semantic_review_draft_receipt_trusted_legacy_replay,
    validate_zspace_semantic_review_packet,
    validate_zspace_semantic_review_packet_trusted_legacy_replay,
    validate_zspace_semantic_review_packet_receipt,
    validate_zspace_semantic_review_packet_receipt_trusted_legacy_replay,
    validate_zspace_semantic_review_unblind,
    validate_zspace_semantic_review_unblind_trusted_legacy_replay,
    zspace_semantic_review_map_id,
    zspace_semantic_review_map_id_trusted_legacy_replay,
)
from .repetition_objective import zspace_repetition_objective_control
from .hf_causal_labels import HfCausalLabelAlignmentCollator
from .hf_repetition_unlikelihood import (
    HF_REPETITION_UNLIKELIHOOD_BATCH_PLAN_KEY,
    HF_REPETITION_UNLIKELIHOOD_RECEIPT_SCHEMA,
    HfRepetitionUnlikelihoodBatchPlan,
    HfRepetitionUnlikelihoodCollator,
    hf_repetition_unlikelihood_recipe_contract,
    hf_repetition_unlikelihood_trainer_class,
)
from .repetition_unlikelihood import (
    ZSPACE_REPETITION_UNLIKELIHOOD_CANDIDATE_RULE,
    ZSPACE_REPETITION_UNLIKELIHOOD_CONTRACT_VERSION,
    ZSPACE_REPETITION_UNLIKELIHOOD_DIFFERENTIATION_OWNER,
    ZSPACE_REPETITION_UNLIKELIHOOD_KIND,
    ZSPACE_REPETITION_UNLIKELIHOOD_MATERIALIZED_PLAN_BYTE_RULE,
    ZSPACE_REPETITION_UNLIKELIHOOD_MAX_CANDIDATES_PER_POSITION,
    ZSPACE_REPETITION_UNLIKELIHOOD_MAX_CONTEXT_WINDOW,
    ZSPACE_REPETITION_UNLIKELIHOOD_MAX_MATERIALIZED_PLAN_BYTES,
    ZSPACE_REPETITION_UNLIKELIHOOD_MAX_NGRAM_ORDER,
    ZSPACE_REPETITION_UNLIKELIHOOD_MAX_PROPOSAL_TOP_K,
    ZSPACE_REPETITION_UNLIKELIHOOD_MAX_SAFE_INTEGER,
    ZSPACE_REPETITION_UNLIKELIHOOD_MAX_SEQUENCES,
    ZSPACE_REPETITION_UNLIKELIHOOD_MAX_STRENGTH,
    ZSPACE_REPETITION_UNLIKELIHOOD_MAX_TOKENS_PER_SEQUENCE,
    ZSPACE_REPETITION_UNLIKELIHOOD_MAX_TOTAL_TOKENS,
    ZSPACE_REPETITION_UNLIKELIHOOD_MAX_WORK_UNITS,
    ZSPACE_REPETITION_UNLIKELIHOOD_MIN_NGRAM_ORDER,
    ZSPACE_REPETITION_UNLIKELIHOOD_OBJECTIVE_RULE,
    ZSPACE_REPETITION_UNLIKELIHOOD_PERIODIC_SUFFIX_MAX_PERIOD,
    ZSPACE_REPETITION_UNLIKELIHOOD_PERIODIC_SUFFIX_MIN_REPETITIONS,
    ZSPACE_REPETITION_UNLIKELIHOOD_PROBABILITY_EPSILON,
    ZSPACE_REPETITION_UNLIKELIHOOD_PROPOSAL_OWNER,
    ZSPACE_REPETITION_UNLIKELIHOOD_PROPOSAL_RULE,
    ZSPACE_REPETITION_UNLIKELIHOOD_SEMANTIC_BACKEND,
    ZSPACE_REPETITION_UNLIKELIHOOD_SEMANTIC_OWNER,
    ZSPACE_REPETITION_UNLIKELIHOOD_WORK_UNIT_RULE,
    validate_zspace_repetition_unlikelihood_plan,
    validate_zspace_repetition_unlikelihood_plan_trusted_legacy_replay,
    zspace_repetition_scope,
    zspace_repetition_unlikelihood_plan,
)
from .imaginary_time_schrodinger import zspace_imaginary_time_schrodinger
from .temperature_control import zspace_temperature_control

from .zspace_text import ZSpaceTextBatch, encode_zspace_batch, inspect_zspace_texts
from .choice_orbit import (
    ApiLLMChoiceOrbit,
    ChoiceOrbitView,
    ChoiceLedger,
    ChoiceTrace,
    choice_orbit_orders,
    choice_orbit_penalty,
    choice_orbit_prompts,
    choice_orbit_views,
    choice_ledger,
    choice_patch,
    choice_paths,
    choice_trace,
    choice_transport_loss,
    choice_transport_penalty,
    choice_probe_plan,
    choice_target_plan,
    choice_decision,
    choice_event_bounds,
    choice_event_question,
    choice_weave,
    choice_weave_plan,
    zspace_choice_orbit,
)
from .api_llm_runtime import (
    ApiLLMTrace,
    ApiLLMZSpaceRuntime,
    api_llm_geometry_context_partials,
    api_llm_zspace_inference_distortion_adapter,
    api_llm_partial_from_response,
    api_llm_text_from_response,
    api_llm_trace_from_response,
    api_llm_usage_from_response,
    api_llm_wasm_context_partials,
    api_llm_topos_route_policy_selection,
    api_llm_topos_sweep_route_rewards,
    compare_api_llm_matrix_reports,
    compare_api_llm_trace_runs,
    compare_api_llm_topos_sweep_reports,
    format_api_llm_context_prompt,
    load_api_llm_trace_events,
    make_anthropic_messages_invoke,
    make_openai_chat_invoke,
    make_openai_responses_invoke,
    run_api_llm_prompt_suite,
    run_api_llm_prompt_suite_matrix,
    run_api_llm_topos_sweep,
    summarize_api_llm_trace_events,
    api_llm_topos_sweep_report,
    train_stagent_topos_route_policy,
    topos_api_llm_request_kwargs,
    topos_api_llm_request_plan,
    topos_runtime_adapter,
    topos_runtime_request,
    write_api_llm_trace_jsonl,
)

from .zspace_trace import (
    load_zspace_trace_events,
    write_zspace_trace_html,
)

from .trainer_trace import (
    load_trainer_trace_events,
    summarize_trainer_trace_events,
    summarize_transformers_trainer_runtime_bridge,
    write_trainer_trace_html,
)

from .amegagrad_trace import (
    compare_amegagrad_topos_training_traces,
    trace_amegagrad_topos_training_sweep,
)

from .runtime_imports import (
    RUNTIME_IMPORT_INSTALL_HINTS,
    TRANSFORMERS_TRACE_RUNTIME_IMPORT_PRESETS,
    required_runtime_import_presets_from_args,
    required_runtime_import_presets_from_source,
    required_runtime_imports_from_args,
    required_runtime_imports_from_source,
    evaluate_runtime_execution_plan,
    resolve_runtime_execution_config,
    require_executable_runtime_execution_plan,
    observe_runtime_execution_plan_capabilities,
    observe_runtime_device_probe,
    evaluate_runtime_device_route,
    evaluate_runtime_device_route_from_probes,
    project_runtime_device_probe_contract,
    validate_runtime_execution_plan_contract,
    validate_tensor_execution_receipt,
    validate_tensor_execution_receipt_against_runtime_plan,
    validate_runtime_device_probe_contract,
    validate_runtime_device_route_contract,
    runtime_import_coimport_status,
    runtime_import_install_hint,
    runtime_import_install_hints_label,
    runtime_import_kv_label,
    runtime_import_names_from_args,
    runtime_import_names_from_source,
    runtime_import_preflight_report,
    runtime_import_preflight_summary_lines,
    runtime_import_preset_missing_modules_label,
    runtime_import_preset_module_map,
    runtime_import_preset_module_rows,
    runtime_import_requirement_failures,
    runtime_import_probe,
    runtime_import_probe_fields,
    runtime_import_probe_rows,
    runtime_import_preset_modules,
    runtime_import_preset_modules_label,
    runtime_import_preset_status_rows,
    runtime_import_presets_from_args,
    runtime_import_presets_from_source,
    runtime_import_required_gate_fields,
    runtime_imports_from_args,
    runtime_imports_from_source,
    runtime_device_backends_from_source,
    runtime_device_report_fields,
    runtime_device_requirement_failures,
    write_runtime_import_preflight_report,
)

from .hf_optimizer_control import (
    HF_ZSPACE_FACTORIZED_ABLATION_SCHEMA,
    HF_ZSPACE_FEEDBACK_ABLATION_SCHEMA,
    HF_ZSPACE_MATCHED_ABLATION_SCHEMA,
    HF_ZSPACE_POLARITY_ABLATION_SCHEMA,
    HF_ZSPACE_OPTIMIZER_CONTROL_SCHEMA,
    HF_ZSPACE_OPTIMIZER_FEEDBACK_MODES,
    HF_ZSPACE_OPTIMIZER_MODES,
    HF_ZSPACE_OPTIMIZER_RECEIPT_SCHEMA,
    HF_ZSPACE_OPTIMIZER_STATE_FILENAME,
    HF_ZSPACE_OPTIMIZER_STATE_SCHEMA,
    HF_ZSPACE_OPTIMIZER_TRACE_FILENAME,
    HF_ZSPACE_OPTIMIZER_TRACE_SCHEMA,
    HF_ZSPACE_OPTIMIZER_TRAJECTORY_ARMS,
    HF_ZSPACE_OPTIMIZER_TRAJECTORY_FILENAME,
    HF_ZSPACE_OPTIMIZER_TRAJECTORY_POLICY_FILENAME,
    compare_hf_zspace_optimizer_factorized_run_cards,
    compare_hf_zspace_optimizer_feedback_run_cards,
    compare_hf_zspace_optimizer_polarity_run_cards,
    compare_hf_zspace_optimizer_run_cards,
    hf_zspace_optimizer_control_callback,
    hf_zspace_optimizer_recipe_contract,
    write_hf_zspace_optimizer_factorized_ablation_report,
    write_hf_zspace_optimizer_feedback_ablation_report,
    write_hf_zspace_optimizer_polarity_ablation_report,
    write_hf_zspace_optimizer_matched_ablation_report,
)

from .hf_optimizer_study import (
    HF_ZSPACE_FACTORIZED_GAIN_RESPONSE_FILENAME,
    HF_ZSPACE_FACTORIZED_GAIN_RESPONSE_SCHEMA,
    HF_ZSPACE_FACTORIZED_STUDY_ARMS,
    HF_ZSPACE_FACTORIZED_STUDY_EVENT_SCHEMA,
    HF_ZSPACE_FACTORIZED_STUDY_REPORT_FILENAME,
    HF_ZSPACE_FACTORIZED_STUDY_SCHEMA,
    HF_ZSPACE_FACTORIZED_STUDY_SUMMARY_SCHEMA,
    HF_ZSPACE_FEEDBACK_STUDY_ARMS,
    HF_ZSPACE_FEEDBACK_STUDY_EVENT_SCHEMA,
    HF_ZSPACE_FEEDBACK_STUDY_REPORT_FILENAME,
    HF_ZSPACE_FEEDBACK_STUDY_SCHEMA,
    HF_ZSPACE_FEEDBACK_STUDY_SUMMARY_SCHEMA,
    HF_ZSPACE_POLARITY_STUDY_ARMS,
    HF_ZSPACE_POLARITY_CORPUS_REPORT_FILENAME,
    HF_ZSPACE_POLARITY_CORPUS_REPORT_SCHEMA,
    HF_ZSPACE_POLARITY_CORPUS_STUDY_PLAN_FILENAME,
    HF_ZSPACE_POLARITY_CORPUS_STUDY_SCHEMA,
    HF_ZSPACE_POLARITY_CORPUS_STUDY_SUMMARY_FILENAME,
    HF_ZSPACE_POLARITY_CORPUS_STUDY_SUMMARY_SCHEMA,
    HF_ZSPACE_POLARITY_STUDY_EVENT_SCHEMA,
    HF_ZSPACE_POLARITY_STUDY_REPORT_FILENAME,
    HF_ZSPACE_POLARITY_STUDY_SCHEMA,
    HF_ZSPACE_POLARITY_STUDY_SUMMARY_SCHEMA,
    HFZSpaceFactorizedStudyError,
    build_hf_zspace_optimizer_factorized_study_plan,
    build_hf_zspace_optimizer_feedback_study_plan,
    build_hf_zspace_optimizer_polarity_study_plan,
    build_hf_zspace_optimizer_polarity_corpus_study_plan,
    compare_hf_zspace_optimizer_factorized_gain_studies,
    compare_hf_zspace_optimizer_polarity_studies,
    run_hf_zspace_optimizer_factorized_study,
    run_hf_zspace_optimizer_feedback_study,
    run_hf_zspace_optimizer_polarity_study,
    run_hf_zspace_optimizer_polarity_corpus_study,
    write_hf_zspace_optimizer_factorized_gain_response_report,
    write_hf_zspace_optimizer_polarity_corpus_report,
)

from .hf_ft import (
    HF_FINETUNE_DEFAULT_DEVICE_BACKENDS,
    HF_FINETUNE_DEFAULT_MODEL_PROFILE,
    HF_FINETUNE_DEFAULT_MODEL_CONFIGS,
    HF_FINETUNE_MODEL_CONFIG_SCHEMA,
    HF_FINETUNE_RUN_CARD_FILENAME,
    HF_FINETUNE_TRAINER_TRACE_FILENAME,
    HF_FINETUNE_TRAINER_TRACE_LINEAGE_SCHEMA,
    HF_FINETUNE_TRAINER_TRACE_SEGMENT_SCHEMA,
    HF_FINETUNE_REQUIRED_PYTHON_PACKAGES,
    HF_FINETUNE_REQUIRED_RUST_SURFACES,
    HF_GPT2_FT_DEFAULT_DEVICE_BACKENDS,
    HF_GPT2_FT_RUN_CARD_FILENAME,
    HF_GPT2_FT_TRAINER_TRACE_FILENAME,
    HF_GPT2_FT_REQUIRED_PYTHON_PACKAGES,
    HF_GPT2_FT_REQUIRED_RUST_SURFACES,
    hf_finetune_corpus_file_report,
    hf_finetune_corpus_scan_report,
    hf_finetune_checkpoint_resume_lines,
    hf_finetune_checkpoint_resume_report,
    hf_finetune_dataset_fit_report,
    hf_finetune_disk_headroom_plan,
    hf_finetune_eval_report,
    hf_finetune_generation_curve_lines,
    hf_finetune_generation_curve_report,
    hf_finetune_generation_report,
    hf_finetune_inference_distortion_handoff_report,
    hf_finetune_inference_distortion_handoff_lines,
    hf_finetune_inference_distortion_request_kwargs,
    hf_finetune_inference_distortion_runtime_adapter,
    hf_finetune_inference_distortion_runtime_plan,
    hf_finetune_milestone_lines,
    hf_finetune_milestone_report,
    hf_finetune_model_profile_catalog,
    hf_finetune_model_profile_catalog_lines,
    hf_finetune_model_profile_cli_args,
    hf_finetune_model_profile_launch_bundle_lines,
    hf_finetune_model_profile_launch_bundle_report,
    hf_finetune_model_profile_launch_bundle_report_lines,
    hf_finetune_model_profile_launch_plan,
    hf_finetune_model_profile_launch_plan_lines,
    hf_finetune_model_profile_launch_script,
    hf_finetune_model_profile_lines,
    hf_finetune_model_profile_preflight_lines,
    hf_finetune_model_profile_preflight_report,
    hf_finetune_model_profile_runtime_contract_from_artifact,
    hf_finetune_model_profile_runtime_contract,
    hf_finetune_model_profile_runtime_contract_lines,
    hf_finetune_model_profiles,
    hf_finetune_preflight_report,
    hf_finetune_rust_dependency_report,
    hf_finetune_scale_up_command,
    hf_finetune_scale_up_preflight_lines,
    hf_finetune_scale_up_preflight_report,
    hf_finetune_summary_lines,
    hf_finetune_training_telemetry_frame,
    hf_finetune_geometry_guard_horizon_report,
    hf_finetune_geometry_guard_runtime_evidence_report,
    hf_finetune_trainer_trace_callback,
    hf_finetune_trainer_trace_event,
    hf_finetune_trainer_trace_lineage_lines,
    hf_finetune_trainer_trace_lineage_report,
    hf_finetune_trainer_trace_segment_lines,
    hf_finetune_trainer_trace_segment_plan,
    hf_finetune_trainer_trace_segment_receipt,
    hf_finetune_zspace_probe,
    hf_gpt2_finetune_corpus_file_report,
    hf_gpt2_finetune_corpus_scan_report,
    hf_gpt2_finetune_checkpoint_resume_lines,
    hf_gpt2_finetune_checkpoint_resume_report,
    hf_gpt2_finetune_dataset_fit_report,
    hf_gpt2_finetune_disk_headroom_plan,
    hf_gpt2_finetune_eval_report,
    hf_gpt2_finetune_generation_curve_lines,
    hf_gpt2_finetune_generation_curve_report,
    hf_gpt2_finetune_generation_report,
    hf_gpt2_finetune_inference_distortion_handoff_report,
    hf_gpt2_finetune_inference_distortion_handoff_lines,
    hf_gpt2_finetune_inference_distortion_request_kwargs,
    hf_gpt2_finetune_inference_distortion_runtime_adapter,
    hf_gpt2_finetune_inference_distortion_runtime_plan,
    hf_gpt2_finetune_milestone_lines,
    hf_gpt2_finetune_milestone_report,
    hf_gpt2_finetune_preflight_report,
    hf_gpt2_finetune_rust_dependency_report,
    hf_gpt2_finetune_scale_up_command,
    hf_gpt2_finetune_scale_up_preflight_lines,
    hf_gpt2_finetune_scale_up_preflight_report,
    hf_gpt2_finetune_summary_lines,
    hf_gpt2_finetune_training_telemetry_frame,
    hf_gpt2_finetune_geometry_guard_horizon_report,
    hf_gpt2_finetune_geometry_guard_runtime_evidence_report,
    hf_gpt2_finetune_trainer_trace_callback,
    hf_gpt2_finetune_trainer_trace_event,
    hf_gpt2_finetune_trainer_trace_lineage_lines,
    hf_gpt2_finetune_trainer_trace_lineage_report,
    hf_gpt2_finetune_trainer_trace_segment_lines,
    hf_gpt2_finetune_trainer_trace_segment_plan,
    hf_gpt2_finetune_trainer_trace_segment_receipt,
    hf_gpt2_finetune_zspace_probe,
    compare_hf_finetune_run_cards,
    load_hf_finetune_model_configs,
    compare_hf_gpt2_finetune_run_cards,
    load_hf_finetune_run_card,
    load_hf_finetune_model_profile_launch_plan,
    load_hf_finetune_sweep_report,
    load_hf_finetune_trainer_trace,
    load_hf_finetune_trainer_trace_lineage,
    load_hf_gpt2_finetune_run_card,
    load_hf_gpt2_finetune_sweep_report,
    load_hf_gpt2_finetune_trainer_trace,
    load_hf_gpt2_finetune_trainer_trace_lineage,
    summarize_hf_finetune_run_card,
    summarize_hf_finetune_sweep_report,
    summarize_hf_finetune_sweep_report_lines,
    summarize_hf_finetune_trainer_trace,
    summarize_hf_finetune_trainer_trace_lineage,
    summarize_hf_gpt2_finetune_run_card,
    summarize_hf_gpt2_finetune_sweep_report,
    summarize_hf_gpt2_finetune_sweep_report_lines,
    summarize_hf_gpt2_finetune_trainer_trace,
    summarize_hf_gpt2_finetune_trainer_trace_lineage,
    resolve_hf_finetune_model_profile,
    write_hf_finetune_run_card,
    write_hf_finetune_model_profile_launch_bundle,
    write_hf_finetune_model_profile_launch_plan,
    write_hf_finetune_model_profile_launch_script,
    write_hf_finetune_trainer_trace_event,
    write_hf_gpt2_finetune_run_card,
    write_hf_gpt2_finetune_trainer_trace_event,
)

from . import hf_peft as hf_peft
from .hf_peft import (
    HF_CAUSAL_LM_ARTIFACT_KINDS,
    HF_FINETUNE_LORA_TARGET_MODULES,
    HF_FINETUNE_MODES,
    HfCausalLmRuntimeIdentityError,
    export_hf_merged_causal_lm,
    hf_causal_lm_artifact_lines,
    hf_causal_lm_artifact_report,
    hf_finetune_adapter_config,
    hf_finetune_lora_target_report,
    hf_finetune_parameter_report,
    hf_merged_causal_lm_export_lines,
    load_hf_causal_lm_artifact,
    prepare_hf_finetune_model,
    summarize_hf_causal_lm_artifact,
)

from . import hf_runtime_identity as hf_runtime_identity
from .hf_runtime_identity import (
    HF_CAUSAL_LM_RUNTIME_IDENTITY_SCHEMA,
    hf_causal_lm_runtime_identity_lines,
    hf_causal_lm_runtime_identity_report,
)

from . import hf_dataset_identity as hf_dataset_identity
from .hf_dataset_identity import (
    HF_DATASET_INPUT_IDENTITY_SCHEMA,
    HF_DATASET_MATERIALIZATION_IDENTITY_SCHEMA,
    HF_TOKENIZED_DATASET_IDENTITY_SCHEMA,
    hf_dataset_input_identity_lines,
    hf_dataset_input_identity_report,
    hf_dataset_materialization_identity_lines,
    hf_dataset_materialization_identity_report,
    hf_tokenized_dataset_identity_lines,
    hf_tokenized_dataset_identity_report,
)

from . import hf_execution_identity as hf_execution_identity
from .hf_execution_identity import (
    HF_FINETUNE_EXECUTION_IDENTITY_SCHEMA,
    hf_finetune_execution_identity_lines,
    hf_finetune_execution_identity_report,
)

from . import hf_training_identity as hf_training_identity
from .hf_training_identity import (
    HF_FINETUNE_TRAINING_RECIPE_IDENTITY_SCHEMA,
    hf_finetune_training_recipe_identity_lines,
    hf_finetune_training_recipe_identity_report,
)

from . import hf_replay_identity as hf_replay_identity
from .hf_replay_identity import (
    HF_FINETUNE_REPLAY_IDENTITY_SCHEMA,
    hf_finetune_replay_identity_lines,
    hf_finetune_replay_identity_report,
)

from . import hf_input_identity as hf_input_identity
from .hf_input_identity import (
    HF_FINETUNE_INPUT_IDENTITY_SCHEMA,
    hf_finetune_input_identity_lines,
    hf_finetune_input_identity_report,
)

from . import hf_adapter as hf_adapter
from .hf_adapter import (
    HF_ADAPTER_CONFIG_CANONICALIZATION_SCHEMA,
    HF_ADAPTER_LINEAGE_FILENAME,
    HF_ADAPTER_LINEAGE_SCHEMA,
    HF_ADAPTER_PROMOTION_FILENAME,
    HF_ADAPTER_PROMOTION_SCHEMA,
    HF_ADAPTER_PROMOTION_CHAIN_FILENAME,
    HF_ADAPTER_PROMOTION_CHAIN_SCHEMA,
    HF_ADAPTER_CONTINUATION_POLICY_FILENAME,
    HF_ADAPTER_CONTINUATION_POLICY_SCHEMA,
    HF_ADAPTER_INPUT_IDENTITY_SCHEMA,
    canonicalize_hf_adapter_configs,
    hf_adapter_continuation_policy_lines,
    hf_adapter_continuation_policy_report,
    hf_adapter_fingerprint,
    hf_adapter_input_identity_lines,
    hf_adapter_input_identity_report,
    hf_adapter_lineage_lines,
    hf_adapter_lineage_report,
    hf_adapter_promotion_chain_lines,
    hf_adapter_promotion_chain_report,
    hf_adapter_promotion_lines,
    hf_adapter_promotion_report,
    load_hf_adapter_lineage,
    load_hf_adapter_continuation_policy,
    load_hf_adapter_promotion_chain,
    load_hf_adapter_promotion,
    write_hf_adapter_lineage,
    write_hf_adapter_continuation_policy,
    write_hf_adapter_promotion_chain,
    write_hf_adapter_promotion,
)

from . import byte_corpus_runs as byte_corpus_runs
from .byte_corpus_runs import (
    ByteCorpusSavedSegment,
    load_byte_corpus_segment,
    run_byte_corpus_segments,
)
from . import hf_adapter_executor as hf_adapter_executor
from .hf_adapter_executor import (
    HF_ADAPTER_CONTINUATION_EXECUTOR_CONTROL_DIRNAME,
    HF_ADAPTER_CONTINUATION_EXECUTOR_FILENAME,
    HF_ADAPTER_CONTINUATION_EXECUTOR_GENERATION_PLAN_SCHEMA,
    HF_ADAPTER_CONTINUATION_EXECUTOR_LOCK_FILENAME,
    HF_ADAPTER_CONTINUATION_EXECUTOR_LOG_DIRNAME,
    HF_ADAPTER_CONTINUATION_EXECUTOR_SCHEMA,
    HF_ADAPTER_CONTINUATION_EXECUTOR_STOP_REQUEST_SCHEMA,
    hf_adapter_continuation_executor_lines,
    hf_adapter_continuation_executor_generation_plan_lines,
    hf_adapter_continuation_executor_generation_plan_report,
    hf_adapter_continuation_executor_stop_request_lines,
    load_hf_adapter_continuation_executor,
    load_hf_adapter_continuation_executor_stop_request,
    request_hf_adapter_continuation_executor_stop,
    run_hf_adapter_continuation_executor,
)
from . import hf_adapter_executor_status as hf_adapter_executor_status
from .hf_adapter_executor_status import (
    HF_ADAPTER_CONTINUATION_EXECUTOR_STATUS_SCHEMA,
    hf_adapter_continuation_executor_status_lines,
    hf_adapter_continuation_executor_status_report,
)
from . import hf_adapter_executor_launch as hf_adapter_executor_launch
from .hf_adapter_executor_launch import (
    HF_ADAPTER_CONTINUATION_EXECUTOR_LAUNCH_FILENAME,
    HF_ADAPTER_CONTINUATION_EXECUTOR_LAUNCH_LOCK_FILENAME,
    HF_ADAPTER_CONTINUATION_EXECUTOR_LAUNCH_SCHEMA,
    HF_ADAPTER_CONTINUATION_EXECUTOR_LAUNCH_STATUS_SCHEMA,
    HF_ADAPTER_CONTINUATION_EXECUTOR_RESUME_SCHEMA,
    hf_adapter_continuation_executor_launch_lines,
    hf_adapter_continuation_executor_launch_status_lines,
    hf_adapter_continuation_executor_launch_status_report,
    hf_adapter_continuation_executor_resume_lines,
    hf_adapter_continuation_executor_resume_report,
    launch_hf_adapter_continuation_executor,
    load_hf_adapter_continuation_executor_launch,
    resume_hf_adapter_continuation_executor,
)
from . import hf_adapter_executor_supervisor as hf_adapter_executor_supervisor
from .hf_adapter_executor_supervisor import (
    HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISION_SCHEMA,
    HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_FILENAME,
    HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_LOCK_FILENAME,
    HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_SCHEMA,
    HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_STATUS_SCHEMA,
    HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_STOP_REQUEST_SCHEMA,
    hf_adapter_continuation_executor_supervision_lines,
    hf_adapter_continuation_executor_supervision_report,
    hf_adapter_continuation_executor_supervisor_lines,
    hf_adapter_continuation_executor_supervisor_status_lines,
    hf_adapter_continuation_executor_supervisor_status_report,
    hf_adapter_continuation_executor_supervisor_stop_request_lines,
    load_hf_adapter_continuation_executor_supervisor,
    load_hf_adapter_continuation_executor_supervisor_stop_request,
    request_hf_adapter_continuation_executor_supervisor_stop,
    supervise_hf_adapter_continuation_executor,
)
from . import (
    hf_adapter_executor_supervisor_launch as hf_adapter_executor_supervisor_launch,
)
from .hf_adapter_executor_supervisor_launch import (
    HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_LAUNCH_FILENAME,
    HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_LAUNCH_LOCK_FILENAME,
    HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_LAUNCH_SCHEMA,
    HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_LAUNCH_STATUS_SCHEMA,
    hf_adapter_continuation_executor_supervisor_launch_lines,
    hf_adapter_continuation_executor_supervisor_launch_status_lines,
    hf_adapter_continuation_executor_supervisor_launch_status_report,
    launch_hf_adapter_continuation_executor_supervisor,
    load_hf_adapter_continuation_executor_supervisor_launch,
)
from . import hf_adapter_executor_runtime as hf_adapter_executor_runtime
from .hf_adapter_executor_runtime import (
    HF_ADAPTER_CONTINUATION_EXECUTOR_RUNTIME_RECONCILE_SCHEMA,
    HF_ADAPTER_CONTINUATION_EXECUTOR_RUNTIME_SCHEMA,
    hf_adapter_continuation_executor_runtime_lines,
    hf_adapter_continuation_executor_runtime_reconcile_lines,
    hf_adapter_continuation_executor_runtime_report,
    reconcile_hf_adapter_continuation_executor_runtime,
)
from . import hf_adapter_executor_recovery as hf_adapter_executor_recovery
from .hf_adapter_executor_recovery import (
    HF_ADAPTER_CONTINUATION_EXECUTOR_INTERRUPTION_CLAIM_SCHEMA,
    HF_ADAPTER_CONTINUATION_EXECUTOR_OUTPUT_RESOLUTION_SCHEMA,
    HF_ADAPTER_CONTINUATION_EXECUTOR_QUARANTINE_SUFFIX,
    hf_adapter_continuation_executor_output_quarantine_report,
    hf_adapter_continuation_executor_output_resolution_lines,
    quarantine_hf_adapter_continuation_executor_output,
)

from . import hf_ft_status as hf_ft_status
from .hf_ft_status import (
    hf_finetune_monitor_lines,
    hf_finetune_monitor_report,
    hf_finetune_milestone_capture_lines,
    hf_finetune_milestone_capture_report,
    hf_finetune_milestone_handoff_execution_lines,
    hf_finetune_milestone_handoff_execution_report,
    hf_finetune_milestone_handoff_lines,
    hf_finetune_milestone_handoff_report,
    hf_finetune_milestone_runtime_artifact_paths,
    hf_finetune_milestone_runtime_from_run_dir_archive,
    hf_finetune_milestone_runtime_from_run_dir_report,
    hf_finetune_milestone_runtime_lines,
    hf_finetune_milestone_runtime_report,
    hf_finetune_milestone_runtime_sources,
    hf_finetune_run_artifact_manifest,
    hf_finetune_run_artifact_manifest_lines,
    hf_finetune_run_artifact_manifest_paths,
    hf_finetune_run_ops_snapshot_lines,
    hf_finetune_run_ops_snapshot_paths,
    hf_finetune_run_ops_snapshot_report,
    hf_finetune_status_history_lines,
    hf_gpt2_finetune_monitor_lines,
    hf_gpt2_finetune_monitor_report,
    hf_gpt2_finetune_milestone_capture_lines,
    hf_gpt2_finetune_milestone_capture_report,
    hf_gpt2_finetune_milestone_handoff_execution_lines,
    hf_gpt2_finetune_milestone_handoff_execution_report,
    hf_gpt2_finetune_milestone_handoff_lines,
    hf_gpt2_finetune_milestone_handoff_report,
    hf_gpt2_finetune_milestone_runtime_artifact_paths,
    hf_gpt2_finetune_milestone_runtime_from_run_dir_archive,
    hf_gpt2_finetune_milestone_runtime_from_run_dir_report,
    hf_gpt2_finetune_milestone_runtime_lines,
    hf_gpt2_finetune_milestone_runtime_report,
    hf_gpt2_finetune_milestone_runtime_sources,
    hf_gpt2_finetune_run_artifact_manifest,
    hf_gpt2_finetune_run_artifact_manifest_lines,
    hf_gpt2_finetune_run_artifact_manifest_paths,
    hf_gpt2_finetune_run_ops_snapshot_lines,
    hf_gpt2_finetune_run_ops_snapshot_paths,
    hf_gpt2_finetune_run_ops_snapshot_report,
    hf_gpt2_finetune_status_history_lines,
    load_hf_finetune_status_history,
    load_hf_gpt2_finetune_status_history,
    summarize_hf_finetune_status_history,
    summarize_hf_gpt2_finetune_status_history,
    write_hf_finetune_run_artifact_manifest,
    write_hf_finetune_run_ops_snapshot,
    write_hf_finetune_milestone_runtime_report,
    write_hf_gpt2_finetune_run_artifact_manifest,
    write_hf_gpt2_finetune_run_ops_snapshot,
    write_hf_gpt2_finetune_milestone_runtime_report,
)

from .hf_generation import (
    ZSpaceActivationProbeHook,
    ZSpaceCheckpointPromptSpec,
    ZSpaceCheckpointSweepJob,
    ZSpaceRepressionLogitsProcessor,
    build_zspace_activation_probe_hook,
    build_zspace_repression_logits_processor,
    build_zspace_softmax_logits_processor,
    compare_zspace_inference_distortion_probes,
    compare_zspace_generation_control_sweeps,
    default_zspace_checkpoint_generation_prompts,
    hf_causal_lm_artifact_probe_lines,
    hf_causal_lm_artifact_probe_report,
    hf_causal_lm_artifact_subprocess_probe_report,
    hf_generation_batch_size_compat,
    zspace_inference_distortion_sweep_report_from_probes,
    zspace_inference_distortion_geometry_probe,
    zspace_inference_distortion_probe_cli_args,
    zspace_inference_distortion_probe_report,
    zspace_inference_distortion_runtime_cli_args,
    zspace_inference_distortion_runtime_plan,
    zspace_inference_distortion_runtime_preflight,
    zspace_inference_distortion_sweep_cli_args,
    zspace_generation_control_bridge_cli_args,
    zspace_generation_control_profile_config,
    zspace_generation_control_processor_kwargs,
    zspace_generation_control_sweep_cli_args,
    zspace_checkpoint_generation_control_compare_command,
    zspace_checkpoint_generation_control_compare_output_paths,
    zspace_checkpoint_generation_control_curve_command,
    zspace_checkpoint_generation_control_jobs,
    zspace_checkpoint_generation_control_report,
    zspace_checkpoint_generation_control_sweep_command,
    load_zspace_inference_distortion_probe,
    load_zspace_inference_distortion_sweep,
    load_zspace_generation_control_sweep,
    summarize_zspace_inference_distortion_probe,
    summarize_zspace_inference_distortion_probe_comparison_lines,
    summarize_zspace_inference_distortion_probe_lines,
    summarize_zspace_inference_distortion_sweep,
    summarize_zspace_inference_distortion_sweep_lines,
    summarize_zspace_generation_control_run,
    summarize_zspace_generation_control_sweep,
    summarize_zspace_generation_control_sweep_comparison_lines,
    summarize_zspace_generation_control_sweep_lines,
    zspace_inference_distortion_processor_kwargs,
)

from .gnn_trace import (
    load_gnn_band_replay_trace,
    flatten_gnn_band_replay_rows,
    summarize_gnn_band_replays,
    compare_gnn_band_replay_runs,
    write_gnn_band_replay_html,
)

from .kdsl_trace import (
    load_kdsl_trace_events,
    write_kdsl_trace_jsonl,
    write_kdsl_trace_html,
)

from .zspace_atlas import (
    zspace_trace_to_atlas_route,
    zspace_trace_event_to_atlas_frame,
    write_zspace_atlas_noncollapse_html,
    trainer_events_to_atlas_route,
    trainer_step_event_to_atlas_frame,
)

from .zspace_artifacts import (
    load_zspace_artifact_manifest,
    build_zspace_planner_snapshot,
    write_zspace_experiment_artifacts,
    summarize_zspace_experiment_manifest,
    write_zspace_experiment_cockpit_html,
    summarize_zspace_experiment_index,
    write_zspace_experiment_index_html,
    compare_zspace_experiment_manifests,
    write_zspace_experiment_comparison_html,
    build_zspace_downstream_hook,
    build_desire_adapter_from_downstream_hook,
    desire_step_from_downstream_hook,
    run_desire_geometry_bias_validation,
)

from .wasm_reports import (
    audit_wasm_report,
    audit_wasm_report_context,
    build_wasm_report_context,
    build_wasm_report_context_artifact,
    compare_wasm_reports,
    collect_wasm_report_paths,
    load_wasm_report_context_artifact,
    load_wasm_report,
    summarize_wasm_report,
    wasm_report_to_zspace_partial,
    write_wasm_report_context_artifact,
)

from .scale_stack_probe import (
    scale_stack_probe,
    scale_stack_probe_to_zspace_partial,
    scalar_scale_stack_partial,
    scalar_scale_stack_probe,
    semantic_scale_stack_partial,
    semantic_scale_stack_probe,
)

from .fractal_field_probe import (
    fractal_field_partial,
    fractal_field_probe,
    fractal_field_probe_to_zspace_partial,
)

from .log_z_series_probe import (
    log_z_series_partial,
    log_z_series_probe,
    log_z_series_probe_to_zspace_partial,
)

from .geometry_context import (
    build_geometry_probe_context,
    build_geometry_probe_context_artifact,
    geometry_probe_consensus_partial,
    geometry_probe_summary,
    geometry_probe_to_zspace_partial,
    geometry_probes_to_zspace_partials,
    load_geometry_probe_context_artifact,
    write_geometry_probe_context_artifact,
)

from .zspace_live import (
    serve_zspace_trace,
    ZSpaceTraceLiveServer,
)

# 追加API（Rust側とPython補助面で公開できるものだけ拾う）
_EXTRAS = [
    "golden_ratio","golden_angle","set_global_seed",
    "capture","share","compat",
    "fibonacci_pacing","pack_nacci_chunks",
    "pack_tribonacci_chunks","pack_tetranacci_chunks",
    "generate_plan_batch_ex","plan","plan_topk",
    "describe_device","hip_probe","mps_probe","probe_gpu_path","z_space_barycenter",
    "mean_tensors_scaled",
    "hypergrad","realgrad","hypergrad_topos","topos_control_signal",
    "topos_optimizer_snapshot",
    "topos_training_hints","topos_training_plan",
    "topos_inference_hints","topos_inference_plan",
    "topos_runtime_profile",
    "topos_runtime_route",
    "topos_zspace_projection",
    "topos_control_partial","encode_zspace","z_metrics",
    "encode_zspace_batch", "inspect_zspace_texts", "ZSpaceTextBatch",
    "find_examples", "suggest_example_terms", "check_example", "example_source",
    "load_zspace_trace_events","write_zspace_trace_html",
    "load_trainer_trace_events","summarize_trainer_trace_events",
    "summarize_transformers_trainer_runtime_bridge","write_trainer_trace_html",
    "compare_amegagrad_topos_training_traces",
    "trace_amegagrad_topos_training_sweep",
    "RUNTIME_IMPORT_INSTALL_HINTS","TRANSFORMERS_TRACE_RUNTIME_IMPORT_PRESETS",
    "required_runtime_import_presets_from_args",
    "required_runtime_import_presets_from_source",
    "required_runtime_imports_from_args","required_runtime_imports_from_source",
    "runtime_import_coimport_status","runtime_import_install_hint",
    "runtime_import_install_hints_label","runtime_import_kv_label",
    "runtime_import_names_from_args","runtime_import_names_from_source",
    "runtime_import_preflight_report","runtime_import_preflight_summary_lines",
    "runtime_import_preset_missing_modules_label",
    "runtime_import_preset_module_map","runtime_import_preset_module_rows",
    "runtime_import_preset_modules","runtime_import_preset_modules_label",
    "runtime_import_preset_status_rows",
    "runtime_import_presets_from_args","runtime_import_presets_from_source",
    "runtime_import_probe","runtime_import_probe_fields","runtime_import_probe_rows",
    "runtime_import_required_gate_fields","runtime_import_requirement_failures",
    "runtime_imports_from_args","runtime_imports_from_source",
    "evaluate_runtime_execution_plan",
    "resolve_runtime_execution_config",
    "require_executable_runtime_execution_plan",
    "observe_runtime_execution_plan_capabilities",
    "observe_runtime_device_probe",
    "evaluate_runtime_device_route",
    "evaluate_runtime_device_route_from_probes",
    "project_runtime_device_probe_contract",
    "validate_runtime_execution_plan_contract",
    "validate_tensor_execution_receipt",
    "validate_tensor_execution_receipt_against_runtime_plan",
    "validate_runtime_device_probe_contract",
    "validate_runtime_device_route_contract",
    "runtime_device_backends_from_source","runtime_device_report_fields",
    "runtime_device_requirement_failures",
    "write_runtime_import_preflight_report",
    "HF_FINETUNE_DEFAULT_DEVICE_BACKENDS",
    "HF_FINETUNE_DEFAULT_MODEL_PROFILE",
    "HF_FINETUNE_DEFAULT_MODEL_CONFIGS",
    "HF_FINETUNE_MODEL_CONFIG_SCHEMA",
    "HF_FINETUNE_RUN_CARD_FILENAME",
    "HF_FINETUNE_TRAINER_TRACE_FILENAME",
    "HF_FINETUNE_TRAINER_TRACE_LINEAGE_SCHEMA",
    "HF_FINETUNE_TRAINER_TRACE_SEGMENT_SCHEMA",
    "HF_FINETUNE_REQUIRED_PYTHON_PACKAGES",
    "HF_FINETUNE_REQUIRED_RUST_SURFACES",
    "HF_FINETUNE_INPUT_IDENTITY_SCHEMA",
    "HF_DATASET_INPUT_IDENTITY_SCHEMA",
    "HF_DATASET_MATERIALIZATION_IDENTITY_SCHEMA",
    "HF_TOKENIZED_DATASET_IDENTITY_SCHEMA",
    "HF_FINETUNE_EXECUTION_IDENTITY_SCHEMA",
    "HF_FINETUNE_TRAINING_RECIPE_IDENTITY_SCHEMA",
    "HF_FINETUNE_REPLAY_IDENTITY_SCHEMA",
    "HF_CAUSAL_LM_ARTIFACT_KINDS",
    "HF_CAUSAL_LM_RUNTIME_IDENTITY_SCHEMA",
    "HF_ADAPTER_LINEAGE_FILENAME",
    "HF_ADAPTER_LINEAGE_SCHEMA",
    "HF_ADAPTER_PROMOTION_FILENAME",
    "HF_ADAPTER_PROMOTION_SCHEMA",
    "HF_ADAPTER_PROMOTION_CHAIN_FILENAME",
    "HF_ADAPTER_PROMOTION_CHAIN_SCHEMA",
    "HF_ADAPTER_CONTINUATION_POLICY_FILENAME",
    "HF_ADAPTER_CONTINUATION_POLICY_SCHEMA",
    "HF_ADAPTER_INPUT_IDENTITY_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_CONTROL_DIRNAME",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_FILENAME",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_LOCK_FILENAME",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_LOG_DIRNAME",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_LAUNCH_FILENAME",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_LAUNCH_LOCK_FILENAME",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_LAUNCH_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_LAUNCH_STATUS_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_RESUME_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_RUNTIME_RECONCILE_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_RUNTIME_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISION_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_FILENAME",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_LAUNCH_FILENAME",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_LAUNCH_LOCK_FILENAME",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_LAUNCH_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_LAUNCH_STATUS_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_LOCK_FILENAME",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_STATUS_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_SUPERVISOR_STOP_REQUEST_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_INTERRUPTION_CLAIM_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_GENERATION_PLAN_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_OUTPUT_RESOLUTION_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_QUARANTINE_SUFFIX",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_STATUS_SCHEMA",
    "HF_ADAPTER_CONTINUATION_EXECUTOR_STOP_REQUEST_SCHEMA",
    "HF_FINETUNE_MODES",
    "HF_FINETUNE_LORA_TARGET_MODULES",
    "HfCausalLmRuntimeIdentityError",
    "export_hf_merged_causal_lm",
    "hf_causal_lm_artifact_lines",
    "hf_causal_lm_artifact_report",
    "hf_causal_lm_runtime_identity_lines",
    "hf_causal_lm_runtime_identity_report",
    "hf_finetune_execution_identity_lines",
    "hf_finetune_execution_identity_report",
    "hf_adapter",
    "ByteCorpusSavedSegment",
    "byte_corpus_runs",
    "load_byte_corpus_segment",
    "run_byte_corpus_segments",
    "hf_adapter_executor",
    "hf_adapter_executor_launch",
    "hf_adapter_executor_recovery",
    "hf_adapter_executor_runtime",
    "hf_adapter_executor_status",
    "hf_adapter_executor_supervisor",
    "hf_adapter_executor_supervisor_launch",
    "hf_input_identity",
    "hf_execution_identity",
    "hf_training_identity",
    "hf_replay_identity",
    "hf_runtime_identity",
    "hf_dataset_identity",
    "hf_adapter_continuation_executor_launch_lines",
    "hf_adapter_continuation_executor_launch_status_lines",
    "hf_adapter_continuation_executor_launch_status_report",
    "hf_adapter_continuation_executor_resume_lines",
    "hf_adapter_continuation_executor_resume_report",
    "hf_adapter_continuation_executor_runtime_lines",
    "hf_adapter_continuation_executor_runtime_reconcile_lines",
    "hf_adapter_continuation_executor_runtime_report",
    "hf_adapter_continuation_executor_supervision_lines",
    "hf_adapter_continuation_executor_supervision_report",
    "hf_adapter_continuation_executor_supervisor_lines",
    "hf_adapter_continuation_executor_supervisor_launch_lines",
    "hf_adapter_continuation_executor_supervisor_launch_status_lines",
    "hf_adapter_continuation_executor_supervisor_launch_status_report",
    "hf_adapter_continuation_executor_supervisor_status_lines",
    "hf_adapter_continuation_executor_supervisor_status_report",
    "hf_adapter_continuation_executor_supervisor_stop_request_lines",
    "hf_adapter_continuation_executor_output_quarantine_report",
    "hf_adapter_continuation_executor_output_resolution_lines",
    "hf_adapter_continuation_executor_lines",
    "hf_adapter_continuation_executor_generation_plan_lines",
    "hf_adapter_continuation_executor_generation_plan_report",
    "hf_adapter_continuation_executor_stop_request_lines",
    "hf_adapter_continuation_executor_status_lines",
    "hf_adapter_continuation_executor_status_report",
    "hf_adapter_continuation_policy_lines",
    "hf_adapter_continuation_policy_report",
    "canonicalize_hf_adapter_configs",
    "hf_adapter_fingerprint",
    "hf_adapter_input_identity_lines",
    "hf_adapter_input_identity_report",
    "hf_finetune_input_identity_lines",
    "hf_finetune_input_identity_report",
    "hf_dataset_input_identity_lines",
    "hf_dataset_input_identity_report",
    "hf_dataset_materialization_identity_lines",
    "hf_dataset_materialization_identity_report",
    "hf_tokenized_dataset_identity_lines",
    "hf_tokenized_dataset_identity_report",
    "hf_finetune_training_recipe_identity_lines",
    "hf_finetune_training_recipe_identity_report",
    "hf_finetune_replay_identity_lines",
    "hf_finetune_replay_identity_report",
    "hf_adapter_lineage_lines",
    "hf_adapter_lineage_report",
    "hf_adapter_promotion_chain_lines",
    "hf_adapter_promotion_chain_report",
    "hf_adapter_promotion_lines",
    "hf_adapter_promotion_report",
    "HF_ADAPTER_CONFIG_CANONICALIZATION_SCHEMA",
    "load_hf_adapter_promotion_chain",
    "load_hf_adapter_continuation_policy",
    "load_hf_adapter_continuation_executor_stop_request",
    "load_hf_adapter_continuation_executor_launch",
    "load_hf_adapter_continuation_executor_supervisor",
    "load_hf_adapter_continuation_executor_supervisor_launch",
    "load_hf_adapter_continuation_executor_supervisor_stop_request",
    "request_hf_adapter_continuation_executor_stop",
    "reconcile_hf_adapter_continuation_executor_runtime",
    "quarantine_hf_adapter_continuation_executor_output",
    "resume_hf_adapter_continuation_executor",
    "request_hf_adapter_continuation_executor_supervisor_stop",
    "launch_hf_adapter_continuation_executor_supervisor",
    "supervise_hf_adapter_continuation_executor",
    "load_hf_adapter_continuation_executor",
    "hf_finetune_adapter_config",
    "hf_finetune_corpus_file_report",
    "hf_finetune_corpus_scan_report",
    "hf_finetune_checkpoint_resume_lines",
    "hf_finetune_checkpoint_resume_report",
    "hf_finetune_dataset_fit_report",
    "hf_finetune_disk_headroom_plan",
    "hf_finetune_eval_report",
    "hf_finetune_generation_curve_lines",
    "hf_finetune_generation_curve_report",
    "hf_finetune_generation_report",
    "hf_finetune_inference_distortion_handoff_report",
    "hf_finetune_inference_distortion_handoff_lines",
    "hf_finetune_inference_distortion_request_kwargs",
    "hf_finetune_inference_distortion_runtime_adapter",
    "hf_finetune_inference_distortion_runtime_plan",
    "hf_finetune_milestone_lines",
    "hf_finetune_milestone_report",
    "hf_finetune_model_profile_catalog",
    "hf_finetune_model_profile_catalog_lines",
    "hf_finetune_model_profile_cli_args",
    "hf_finetune_model_profile_launch_bundle_lines",
    "hf_finetune_model_profile_launch_bundle_report",
    "hf_finetune_model_profile_launch_bundle_report_lines",
    "hf_finetune_model_profile_launch_plan",
    "hf_finetune_model_profile_launch_plan_lines",
    "hf_finetune_model_profile_launch_script",
    "hf_finetune_model_profile_lines",
    "hf_finetune_model_profile_preflight_lines",
    "hf_finetune_model_profile_preflight_report",
    "hf_finetune_model_profile_runtime_contract_from_artifact",
    "hf_finetune_model_profile_runtime_contract",
    "hf_finetune_model_profile_runtime_contract_lines",
    "hf_finetune_model_profiles",
    "hf_finetune_lora_target_report",
    "hf_finetune_parameter_report",
    "hf_merged_causal_lm_export_lines",
    "load_hf_causal_lm_artifact",
    "load_hf_adapter_lineage",
    "load_hf_adapter_promotion",
    "summarize_hf_causal_lm_artifact",
    "hf_finetune_preflight_report",
    "hf_finetune_rust_dependency_report",
    "hf_finetune_monitor_lines",
    "hf_finetune_monitor_report",
    "hf_finetune_milestone_capture_lines",
    "hf_finetune_milestone_capture_report",
    "hf_finetune_milestone_handoff_execution_lines",
    "hf_finetune_milestone_handoff_execution_report",
    "hf_finetune_milestone_handoff_lines",
    "hf_finetune_milestone_handoff_report",
    "hf_finetune_milestone_runtime_artifact_paths",
    "hf_finetune_milestone_runtime_from_run_dir_archive",
    "hf_finetune_milestone_runtime_from_run_dir_report",
    "hf_finetune_milestone_runtime_lines",
    "hf_finetune_milestone_runtime_report",
    "hf_finetune_milestone_runtime_sources",
    "hf_finetune_run_artifact_manifest",
    "hf_finetune_run_artifact_manifest_lines",
    "hf_finetune_run_artifact_manifest_paths",
    "hf_finetune_run_ops_snapshot_lines",
    "hf_finetune_run_ops_snapshot_paths",
    "hf_finetune_run_ops_snapshot_report",
    "hf_finetune_status_history_lines",
    "hf_finetune_scale_up_command",
    "hf_finetune_scale_up_preflight_lines",
    "hf_finetune_scale_up_preflight_report",
    "hf_finetune_summary_lines",
    "hf_finetune_training_telemetry_frame",
    "hf_finetune_geometry_guard_horizon_report",
    "hf_finetune_geometry_guard_runtime_evidence_report",
    "hf_finetune_trainer_trace_callback",
    "hf_finetune_trainer_trace_event",
    "hf_finetune_trainer_trace_lineage_lines",
    "hf_finetune_trainer_trace_lineage_report",
    "hf_finetune_trainer_trace_segment_lines",
    "hf_finetune_trainer_trace_segment_plan",
    "hf_finetune_trainer_trace_segment_receipt",
    "hf_finetune_zspace_probe",
    "compare_hf_finetune_run_cards",
    "load_hf_finetune_model_configs",
    "load_hf_finetune_model_profile_launch_plan",
    "load_hf_finetune_run_card",
    "load_hf_finetune_sweep_report",
    "load_hf_finetune_status_history",
    "load_hf_finetune_trainer_trace",
    "load_hf_finetune_trainer_trace_lineage",
    "summarize_hf_finetune_run_card",
    "summarize_hf_finetune_sweep_report",
    "summarize_hf_finetune_sweep_report_lines",
    "summarize_hf_finetune_status_history",
    "summarize_hf_finetune_trainer_trace",
    "summarize_hf_finetune_trainer_trace_lineage",
    "resolve_hf_finetune_model_profile",
    "run_hf_adapter_continuation_executor",
    "launch_hf_adapter_continuation_executor",
    "prepare_hf_finetune_model",
    "write_hf_adapter_lineage",
    "write_hf_adapter_continuation_policy",
    "write_hf_adapter_promotion_chain",
    "write_hf_adapter_promotion",
    "write_hf_finetune_run_artifact_manifest",
    "write_hf_finetune_run_ops_snapshot",
    "write_hf_finetune_milestone_runtime_report",
    "write_hf_finetune_model_profile_launch_bundle",
    "write_hf_finetune_model_profile_launch_plan",
    "write_hf_finetune_model_profile_launch_script",
    "write_hf_finetune_run_card",
    "write_hf_finetune_trainer_trace_event",
    "HF_ZSPACE_MATCHED_ABLATION_SCHEMA",
    "HF_ZSPACE_POLARITY_ABLATION_SCHEMA",
    "HF_ZSPACE_FACTORIZED_ABLATION_SCHEMA",
    "HF_ZSPACE_FEEDBACK_ABLATION_SCHEMA",
    "HF_ZSPACE_OPTIMIZER_CONTROL_SCHEMA",
    "HF_ZSPACE_OPTIMIZER_FEEDBACK_MODES",
    "HF_ZSPACE_OPTIMIZER_MODES",
    "HF_ZSPACE_OPTIMIZER_RECEIPT_SCHEMA",
    "HF_ZSPACE_OPTIMIZER_STATE_FILENAME",
    "HF_ZSPACE_OPTIMIZER_STATE_SCHEMA",
    "HF_ZSPACE_OPTIMIZER_TRACE_FILENAME",
    "HF_ZSPACE_OPTIMIZER_TRACE_SCHEMA",
    "HF_ZSPACE_OPTIMIZER_TRAJECTORY_ARMS",
    "HF_ZSPACE_OPTIMIZER_TRAJECTORY_FILENAME",
    "HF_ZSPACE_OPTIMIZER_TRAJECTORY_POLICY_FILENAME",
    "compare_hf_zspace_optimizer_factorized_run_cards",
    "compare_hf_zspace_optimizer_feedback_run_cards",
    "compare_hf_zspace_optimizer_polarity_run_cards",
    "compare_hf_zspace_optimizer_run_cards",
    "hf_zspace_optimizer_control_callback",
    "hf_zspace_optimizer_recipe_contract",
    "write_hf_zspace_optimizer_factorized_ablation_report",
    "write_hf_zspace_optimizer_feedback_ablation_report",
    "write_hf_zspace_optimizer_polarity_ablation_report",
    "write_hf_zspace_optimizer_matched_ablation_report",
    "HF_ZSPACE_FACTORIZED_GAIN_RESPONSE_FILENAME",
    "HF_ZSPACE_FACTORIZED_GAIN_RESPONSE_SCHEMA",
    "HF_ZSPACE_FACTORIZED_STUDY_ARMS",
    "HF_ZSPACE_FACTORIZED_STUDY_EVENT_SCHEMA",
    "HF_ZSPACE_FACTORIZED_STUDY_REPORT_FILENAME",
    "HF_ZSPACE_FACTORIZED_STUDY_SCHEMA",
    "HF_ZSPACE_FACTORIZED_STUDY_SUMMARY_SCHEMA",
    "HF_ZSPACE_FEEDBACK_STUDY_ARMS",
    "HF_ZSPACE_FEEDBACK_STUDY_EVENT_SCHEMA",
    "HF_ZSPACE_FEEDBACK_STUDY_REPORT_FILENAME",
    "HF_ZSPACE_FEEDBACK_STUDY_SCHEMA",
    "HF_ZSPACE_FEEDBACK_STUDY_SUMMARY_SCHEMA",
    "HF_ZSPACE_POLARITY_STUDY_ARMS",
    "HF_ZSPACE_POLARITY_CORPUS_REPORT_FILENAME",
    "HF_ZSPACE_POLARITY_CORPUS_REPORT_SCHEMA",
    "HF_ZSPACE_POLARITY_CORPUS_STUDY_PLAN_FILENAME",
    "HF_ZSPACE_POLARITY_CORPUS_STUDY_SCHEMA",
    "HF_ZSPACE_POLARITY_CORPUS_STUDY_SUMMARY_FILENAME",
    "HF_ZSPACE_POLARITY_CORPUS_STUDY_SUMMARY_SCHEMA",
    "HF_ZSPACE_POLARITY_STUDY_EVENT_SCHEMA",
    "HF_ZSPACE_POLARITY_STUDY_REPORT_FILENAME",
    "HF_ZSPACE_POLARITY_STUDY_SCHEMA",
    "HF_ZSPACE_POLARITY_STUDY_SUMMARY_SCHEMA",
    "HFZSpaceFactorizedStudyError",
    "build_hf_zspace_optimizer_factorized_study_plan",
    "build_hf_zspace_optimizer_feedback_study_plan",
    "build_hf_zspace_optimizer_polarity_study_plan",
    "build_hf_zspace_optimizer_polarity_corpus_study_plan",
    "compare_hf_zspace_optimizer_factorized_gain_studies",
    "compare_hf_zspace_optimizer_polarity_studies",
    "run_hf_zspace_optimizer_factorized_study",
    "run_hf_zspace_optimizer_feedback_study",
    "run_hf_zspace_optimizer_polarity_study",
    "run_hf_zspace_optimizer_polarity_corpus_study",
    "write_hf_zspace_optimizer_factorized_gain_response_report",
    "write_hf_zspace_optimizer_polarity_corpus_report",
    "HF_GPT2_FT_DEFAULT_DEVICE_BACKENDS",
    "HF_GPT2_FT_RUN_CARD_FILENAME",
    "HF_GPT2_FT_TRAINER_TRACE_FILENAME",
    "HF_GPT2_FT_REQUIRED_PYTHON_PACKAGES",
    "HF_GPT2_FT_REQUIRED_RUST_SURFACES",
    "hf_gpt2_finetune_corpus_file_report",
    "hf_gpt2_finetune_corpus_scan_report",
    "hf_gpt2_finetune_checkpoint_resume_lines",
    "hf_gpt2_finetune_checkpoint_resume_report",
    "hf_gpt2_finetune_dataset_fit_report",
    "hf_gpt2_finetune_disk_headroom_plan",
    "hf_gpt2_finetune_eval_report",
    "hf_gpt2_finetune_generation_curve_lines",
    "hf_gpt2_finetune_generation_curve_report",
    "hf_gpt2_finetune_generation_report",
    "hf_gpt2_finetune_inference_distortion_handoff_report",
    "hf_gpt2_finetune_inference_distortion_handoff_lines",
    "hf_gpt2_finetune_inference_distortion_request_kwargs",
    "hf_gpt2_finetune_inference_distortion_runtime_adapter",
    "hf_gpt2_finetune_inference_distortion_runtime_plan",
    "hf_gpt2_finetune_milestone_lines",
    "hf_gpt2_finetune_milestone_report",
    "hf_gpt2_finetune_preflight_report",
    "hf_gpt2_finetune_rust_dependency_report",
    "hf_gpt2_finetune_monitor_lines",
    "hf_gpt2_finetune_monitor_report",
    "hf_gpt2_finetune_milestone_capture_lines",
    "hf_gpt2_finetune_milestone_capture_report",
    "hf_gpt2_finetune_milestone_handoff_execution_lines",
    "hf_gpt2_finetune_milestone_handoff_execution_report",
    "hf_gpt2_finetune_milestone_handoff_lines",
    "hf_gpt2_finetune_milestone_handoff_report",
    "hf_gpt2_finetune_milestone_runtime_artifact_paths",
    "hf_gpt2_finetune_milestone_runtime_from_run_dir_archive",
    "hf_gpt2_finetune_milestone_runtime_from_run_dir_report",
    "hf_gpt2_finetune_milestone_runtime_lines",
    "hf_gpt2_finetune_milestone_runtime_report",
    "hf_gpt2_finetune_milestone_runtime_sources",
    "hf_gpt2_finetune_run_artifact_manifest",
    "hf_gpt2_finetune_run_artifact_manifest_lines",
    "hf_gpt2_finetune_run_artifact_manifest_paths",
    "hf_gpt2_finetune_run_ops_snapshot_lines",
    "hf_gpt2_finetune_run_ops_snapshot_paths",
    "hf_gpt2_finetune_run_ops_snapshot_report",
    "hf_gpt2_finetune_status_history_lines",
    "hf_gpt2_finetune_scale_up_command",
    "hf_gpt2_finetune_scale_up_preflight_lines",
    "hf_gpt2_finetune_scale_up_preflight_report",
    "hf_gpt2_finetune_summary_lines",
    "hf_gpt2_finetune_training_telemetry_frame",
    "hf_gpt2_finetune_geometry_guard_horizon_report",
    "hf_gpt2_finetune_geometry_guard_runtime_evidence_report",
    "hf_gpt2_finetune_trainer_trace_callback",
    "hf_gpt2_finetune_trainer_trace_event",
    "hf_gpt2_finetune_trainer_trace_lineage_lines",
    "hf_gpt2_finetune_trainer_trace_lineage_report",
    "hf_gpt2_finetune_trainer_trace_segment_lines",
    "hf_gpt2_finetune_trainer_trace_segment_plan",
    "hf_gpt2_finetune_trainer_trace_segment_receipt",
    "hf_gpt2_finetune_zspace_probe",
    "compare_hf_gpt2_finetune_run_cards",
    "load_hf_gpt2_finetune_run_card",
    "load_hf_gpt2_finetune_sweep_report",
    "load_hf_gpt2_finetune_status_history",
    "load_hf_gpt2_finetune_trainer_trace",
    "load_hf_gpt2_finetune_trainer_trace_lineage",
    "summarize_hf_gpt2_finetune_run_card",
    "summarize_hf_gpt2_finetune_sweep_report",
    "summarize_hf_gpt2_finetune_sweep_report_lines",
    "summarize_hf_gpt2_finetune_status_history",
    "summarize_hf_gpt2_finetune_trainer_trace",
    "summarize_hf_gpt2_finetune_trainer_trace_lineage",
    "write_hf_gpt2_finetune_run_artifact_manifest",
    "write_hf_gpt2_finetune_run_ops_snapshot",
    "write_hf_gpt2_finetune_milestone_runtime_report",
    "write_hf_gpt2_finetune_run_card",
    "write_hf_gpt2_finetune_trainer_trace_event",
    "ZSpaceActivationProbeHook",
    "ZSpaceCheckpointPromptSpec",
    "ZSpaceCheckpointSweepJob",
    "ZSpaceRepressionLogitsProcessor",
    "build_zspace_activation_probe_hook",
    "build_zspace_repression_logits_processor",
    "build_zspace_softmax_logits_processor",
    "compare_zspace_inference_distortion_probes",
    "compare_zspace_generation_control_sweeps",
    "default_zspace_checkpoint_generation_prompts",
    "hf_causal_lm_artifact_probe_lines",
    "hf_causal_lm_artifact_probe_report",
    "hf_causal_lm_artifact_subprocess_probe_report",
    "hf_generation_batch_size_compat",
    "zspace_inference_distortion_sweep_report_from_probes",
    "zspace_inference_distortion_geometry_probe",
    "zspace_inference_distortion_probe_cli_args",
    "zspace_inference_distortion_probe_report",
    "zspace_inference_distortion_runtime_cli_args",
    "zspace_inference_distortion_runtime_plan",
    "zspace_inference_distortion_runtime_preflight",
    "zspace_inference_distortion_sweep_cli_args",
    "zspace_generation_control_bridge_cli_args",
    "zspace_generation_control_profile_config",
    "zspace_generation_control_processor_kwargs",
    "zspace_generation_control_sweep_cli_args",
    "zspace_checkpoint_generation_control_compare_command",
    "zspace_checkpoint_generation_control_compare_output_paths",
    "zspace_checkpoint_generation_control_curve_command",
    "zspace_checkpoint_generation_control_jobs",
    "zspace_checkpoint_generation_control_report",
    "zspace_checkpoint_generation_control_sweep_command",
    "load_zspace_inference_distortion_probe",
    "load_zspace_inference_distortion_sweep",
    "load_zspace_generation_control_sweep",
    "summarize_zspace_inference_distortion_probe",
    "summarize_zspace_inference_distortion_probe_comparison_lines",
    "summarize_zspace_inference_distortion_probe_lines",
    "summarize_zspace_inference_distortion_sweep",
    "summarize_zspace_inference_distortion_sweep_lines",
    "summarize_zspace_generation_control_run",
    "summarize_zspace_generation_control_sweep",
    "summarize_zspace_generation_control_sweep_comparison_lines",
    "summarize_zspace_generation_control_sweep_lines",
    "zspace_inference_distortion_processor_kwargs",
    "load_gnn_band_replay_trace","flatten_gnn_band_replay_rows",
    "summarize_gnn_band_replays","compare_gnn_band_replay_runs","write_gnn_band_replay_html",
    "load_kdsl_trace_events","write_kdsl_trace_jsonl","write_kdsl_trace_html",
    "zspace_trace_to_atlas_route","zspace_trace_event_to_atlas_frame","write_zspace_atlas_noncollapse_html",
    "load_zspace_artifact_manifest","build_zspace_planner_snapshot",
    "write_zspace_experiment_artifacts","summarize_zspace_experiment_manifest",
    "write_zspace_experiment_cockpit_html",
    "summarize_zspace_experiment_index","write_zspace_experiment_index_html",
    "compare_zspace_experiment_manifests","write_zspace_experiment_comparison_html",
    "build_zspace_downstream_hook",
    "build_desire_adapter_from_downstream_hook","desire_step_from_downstream_hook",
    "run_desire_geometry_bias_validation",
    "audit_wasm_report",
    "audit_wasm_report_context",
    "build_wasm_report_context",
    "build_wasm_report_context_artifact",
    "compare_wasm_reports","collect_wasm_report_paths",
    "load_wasm_report_context_artifact",
    "load_wasm_report","summarize_wasm_report",
    "wasm_report_to_zspace_partial","write_wasm_report_context_artifact",
    "fractal_field_partial","fractal_field_probe",
    "fractal_field_probe_to_zspace_partial",
    "log_z_series_partial","log_z_series_probe",
    "log_z_series_probe_to_zspace_partial",
    "build_geometry_probe_context","build_geometry_probe_context_artifact",
    "geometry_probe_consensus_partial",
    "geometry_probe_summary","geometry_probe_to_zspace_partial",
    "geometry_probes_to_zspace_partials",
    "load_geometry_probe_context_artifact",
    "write_geometry_probe_context_artifact",
    "geometry",
    "scale_stack_probe","scale_stack_probe_to_zspace_partial",
    "scalar_scale_stack_partial","scalar_scale_stack_probe",
    "semantic_scale_stack_partial","semantic_scale_stack_probe",
    "ApiLLMTrace","ApiLLMZSpaceRuntime",
    "ApiLLMChoiceOrbit", "ChoiceOrbitView", "choice_orbit_orders", "choice_orbit_prompts",
    "choice_orbit_views", "zspace_choice_orbit", "choice_orbit_penalty",
    "choice_patch", "choice_paths", "ChoiceLedger", "choice_ledger", "ChoiceTrace", "choice_trace",
    "choice_transport_loss", "choice_transport_penalty",
    "choice_probe_plan", "choice_target_plan", "choice_decision", "choice_event_bounds",
    "choice_event_question", "choice_weave", "choice_weave_plan",
    "api_llm_geometry_context_partials",
    "api_llm_zspace_inference_distortion_adapter",
    "api_llm_partial_from_response","api_llm_text_from_response",
    "api_llm_trace_from_response","api_llm_usage_from_response",
    "api_llm_wasm_context_partials",
    "api_llm_topos_route_policy_selection",
    "api_llm_topos_sweep_route_rewards",
    "compare_api_llm_matrix_reports","compare_api_llm_trace_runs",
    "compare_api_llm_topos_sweep_reports",
    "format_api_llm_context_prompt",
    "load_api_llm_trace_events",
    "make_anthropic_messages_invoke",
    "make_openai_chat_invoke","make_openai_responses_invoke",
    "run_api_llm_prompt_suite","run_api_llm_prompt_suite_matrix",
    "run_api_llm_topos_sweep",
    "summarize_api_llm_trace_events",
    "api_llm_topos_sweep_report",
    "train_stagent_topos_route_policy",
    "topos_api_llm_request_kwargs",
    "topos_api_llm_request_plan",
    "topos_runtime_adapter","topos_runtime_request",
    "write_api_llm_trace_jsonl",
    "trainer_events_to_atlas_route","trainer_step_event_to_atlas_frame",
    "serve_zspace_trace","ZSpaceTraceLiveServer",
]
for _n in _EXTRAS:
    _value = _safe_getattr(_rs, _n, None)
    if _value is not None:
        globals()[_n] = _value

_COMPAT_ALIAS = {
    "Tensor":   ("Tensor", "PyTensor"),
    "Device":   ("Device", "PyDevice"),
    "Dataset":  ("Dataset", "PyDataset"),
    "Plan":     ("Plan", "PyPlan"),
}
for _pub, _cands in _COMPAT_ALIAS.items():
    for _c in _cands:
        _value = _safe_getattr(_rs, _c, None)
        if _value is not None:
            globals()[_pub] = _value
            if _pub == "Tensor":
                globals()["PyTensor"] = _value
            break

_TENSOR_BASE = globals().get("Tensor")

if _TENSOR_BASE is not None:
    globals()["TensorBase"] = _TENSOR_BASE

    _TENSOR_NO_DATA = object()

    def _tensor_is_sequence(obj: _Any) -> bool:
        return isinstance(obj, _SequenceABC) and not isinstance(
            obj, (str, bytes, bytearray, memoryview)
        )


    def _tensor_is_iterable(obj: _Any) -> bool:
        return isinstance(obj, _IterableABC) and not isinstance(
            obj, (str, bytes, bytearray, memoryview)
        )


    def _tensor_coerce_index(value: _Any, label: str) -> int:
        try:
            index = int(value)
        except Exception as exc:  # noqa: BLE001 - surface Pythonic error message
            raise TypeError(f"Tensor {label} must be an integer, got {value!r}") from exc
        if index < 0:
            raise ValueError(f"Tensor {label} must be non-negative, got {index}")
        return index


    def _tensor_coerce_shape(value: _Any, label: str) -> tuple[int, int]:
        if not _tensor_is_sequence(value):
            raise TypeError(f"Tensor {label} must be a sequence of two integers")
        dims = list(value)
        if len(dims) != 2:
            raise ValueError(
                f"Tensor {label} must contain exactly two dimensions, got {len(dims)}"
            )
        rows = _tensor_coerce_index(dims[0], f"{label}[0]")
        cols = _tensor_coerce_index(dims[1], f"{label}[1]")
        return rows, cols


    def _tensor_maybe_shape(value: _Any) -> tuple[int, int] | None:
        if not _tensor_is_sequence(value):
            return None
        dims = list(value)
        if len(dims) != 2:
            return None
        try:
            return _tensor_coerce_shape(dims, "shape")
        except (TypeError, ValueError):
            return None


    def _tensor_normalize_row(row: _Any, *, allow_empty: bool) -> list[float]:
        if isinstance(row, _TENSOR_BASE):
            row = row.tolist()
        elif hasattr(row, "tolist") and not _tensor_is_sequence(row):
            row = row.tolist()
        if _tensor_is_sequence(row):
            seq = list(row)
        elif _tensor_is_iterable(row):
            seq = list(row)
        else:
            raise TypeError("Tensor rows must be sequences of numbers")
        if not allow_empty and not seq:
            raise ValueError("Tensor rows must not be empty")
        return [float(value) for value in seq]


    def _tensor_flatten_data(data: _Any) -> tuple[int, int, list[float]]:
        if isinstance(data, _TENSOR_BASE):
            rows, cols = (int(dim) for dim in data.shape())
            nested = data.tolist()
            flat: list[float] = [float(value) for row in nested for value in row]
            return rows, cols, flat

        if hasattr(data, "tolist") and not _tensor_is_sequence(data):
            return _tensor_flatten_data(data.tolist())

        if _tensor_is_sequence(data):
            items = list(data)
        elif _tensor_is_iterable(data):
            items = list(data)
        else:
            raise TypeError(
                "Tensor data must be an iterable of floats or nested iterables"
            )

        if not items:
            # Allow callers to explicitly describe zero-length tensors.
            return 0, 0, []

        head = items[0]
        if isinstance(head, _TENSOR_BASE):
            head = head.tolist()
        elif hasattr(head, "tolist") and not _tensor_is_sequence(head):
            head = head.tolist()

        if _tensor_is_sequence(head) or _tensor_is_iterable(head):
            rows = len(items)
            cols: int | None = None
            flat: list[float] = []
            for row in items:
                # Allow empty rows; downstream shape checks ensure that only
                # tensors with zero columns make it through.
                normalized = _tensor_normalize_row(row, allow_empty=True)
                if cols is None:
                    cols = len(normalized)
                elif len(normalized) != cols:
                    raise ValueError("Tensor rows must all share the same length")
                flat.extend(normalized)
            return rows, (0 if cols is None else cols), flat

        flat = [float(value) for value in items]
        return 1, len(flat), flat


    def _normalize_tensor_ctor_args(
        *args: _Any, **kwargs: _Any
    ) -> tuple[int, int, list[float] | object]:
        data_value = kwargs.pop("data", _TENSOR_NO_DATA)
        shape_value = kwargs.pop("shape", None)
        rows_value = kwargs.pop("rows", None)
        cols_value = kwargs.pop("cols", None)

        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"Tensor() got unexpected keyword arguments: {unexpected}")

        if data_value is None:
            data_value = _TENSOR_NO_DATA

        rows: int | None = None
        cols: int | None = None

        if shape_value is not None:
            rows, cols = _tensor_coerce_shape(shape_value, "shape")

        if rows_value is not None:
            rows = _tensor_coerce_index(rows_value, "rows")
        if cols_value is not None:
            cols = _tensor_coerce_index(cols_value, "cols")

        positional = list(args)
        if len(positional) == 1:
            candidate = positional[0]
            maybe_shape = None if rows is not None or cols is not None else _tensor_maybe_shape(candidate)
            if maybe_shape is not None:
                rows, cols = maybe_shape
            else:
                if data_value is not _TENSOR_NO_DATA:
                    raise TypeError("Tensor() got multiple values for data")
                data_value = _TENSOR_NO_DATA if candidate is None else candidate
        elif len(positional) == 2:
            first, second = positional
            maybe_shape = None if rows is not None or cols is not None else _tensor_maybe_shape(first)
            if maybe_shape is not None:
                rows, cols = maybe_shape
                if data_value is not _TENSOR_NO_DATA:
                    raise TypeError("Tensor() got multiple values for data")
                data_value = _TENSOR_NO_DATA if second is None else second
            else:
                inferred_rows = _tensor_coerce_index(first, "rows")
                inferred_cols = _tensor_coerce_index(second, "cols")
                if rows is not None and rows != inferred_rows:
                    raise ValueError(
                        f"Tensor rows argument conflicts with shape: {rows} != {inferred_rows}"
                    )
                if cols is not None and cols != inferred_cols:
                    raise ValueError(
                        f"Tensor cols argument conflicts with shape: {cols} != {inferred_cols}"
                    )
                rows = inferred_rows
                cols = inferred_cols
        elif len(positional) == 3:
            first, second, third = positional
            inferred_rows = _tensor_coerce_index(first, "rows")
            inferred_cols = _tensor_coerce_index(second, "cols")
            if rows is not None and rows != inferred_rows:
                raise ValueError(
                    f"Tensor rows argument conflicts with shape: {rows} != {inferred_rows}"
                )
            if cols is not None and cols != inferred_cols:
                raise ValueError(
                    f"Tensor cols argument conflicts with shape: {cols} != {inferred_cols}"
                )
            rows = inferred_rows
            cols = inferred_cols
            if data_value is not _TENSOR_NO_DATA:
                raise TypeError("Tensor() got multiple values for data")
            data_value = _TENSOR_NO_DATA if third is None else third
        elif len(positional) > 3:
            raise TypeError(
                "Tensor() takes at most 3 positional arguments"
                f" but {len(positional)} were given"
            )

        if data_value is _TENSOR_NO_DATA:
            if rows is None or cols is None:
                raise TypeError("Tensor() requires a shape when data is omitted")
            return rows, cols, _TENSOR_NO_DATA

        inferred_rows, inferred_cols, flat = _tensor_flatten_data(data_value)
        total = len(flat)

        def _infer_missing_dimension(
            total_elems: int, known: int, *, known_label: str
        ) -> int:
            """Derive the complementary dimension from a known axis length."""

            if known == 0:
                if total_elems != 0:
                    raise ValueError(
                        f"Tensor data of length {total_elems} cannot fill ({known}) {known_label}"
                    )
                return 0
            if total_elems % known != 0:
                raise ValueError(
                    f"Tensor data of length {total_elems} cannot fill ({known}) {known_label}"
                )
            return total_elems // known

        if rows is None and cols is None:
            rows, cols = inferred_rows, inferred_cols
        elif rows is None:
            if cols is None:
                raise TypeError("Tensor() could not determine rows from provided inputs")
            rows = _infer_missing_dimension(total, cols, known_label="columns")
        elif cols is None:
            cols = _infer_missing_dimension(total, rows, known_label="rows")
        else:
            if rows * cols != total:
                raise ValueError(
                    f"Tensor data of length {total} cannot be reshaped to ({rows}, {cols})"
                )

        if rows is None or cols is None:
            raise TypeError("Tensor() could not determine both rows and cols from the provided data")

        if (rows == 0 or cols == 0) and total != 0:
            raise ValueError(
                f"Tensor shape ({rows}, {cols}) is incompatible with {total} data elements"
            )

        return rows, cols, flat


    try:
        class TensorMeta(type(_TENSOR_BASE)):
            def __instancecheck__(cls, instance: _Any) -> bool:  # noqa: D401 - delegated check
                return isinstance(instance, _TENSOR_BASE)

            def __subclasscheck__(cls, subclass: _Any) -> bool:  # noqa: D401 - delegated check
                try:
                    return issubclass(subclass, _TENSOR_BASE)
                except TypeError:
                    return False


        class Tensor(_TENSOR_BASE, metaclass=TensorMeta):
            """Flexible front-end wrapper around the native SpiralTorch tensor."""

            __doc__ = getattr(_TENSOR_BASE, "__doc__", None)

            def __new__(cls, *args: _Any, **kwargs: _Any):
                rows, cols, payload = _normalize_tensor_ctor_args(*args, **kwargs)
                if payload is _TENSOR_NO_DATA:
                    return super().__new__(cls, rows, cols)
                return super().__new__(cls, rows, cols, payload)


        Tensor.__module__ = __name__
    except TypeError:
        Tensor = _TENSOR_BASE
    globals()["Tensor"] = Tensor
    _TensorFastType = Tensor

else:
    _TensorFastType = globals().get("Tensor")


if isinstance(_TensorFastType, type):
    _native_tensor_matmul = getattr(_TensorFastType, "matmul", None)
    _tensor_matmul_simd_prepacked = getattr(
        _TensorFastType, "matmul_simd_prepacked", None
    )
    _tensor_storage_token = getattr(_TensorFastType, "storage_token", None)
    _cpu_simd_prepack_rhs = globals().get("cpu_simd_prepack_rhs")

    if (
        callable(_native_tensor_matmul)
        and callable(_tensor_matmul_simd_prepacked)
        and callable(_tensor_storage_token)
        and callable(_cpu_simd_prepack_rhs)
    ):

        @_dataclass
        class _SimdPackEntry:
            pack: _Any
            shape: _Tuple[int, int]
            token: int


        class _SimdPackCache:
            __slots__ = ("_packs", "_lock")

            def __init__(self) -> None:
                self._packs: "_weakref.WeakKeyDictionary[_Any, _SimdPackEntry]" = (
                    _weakref.WeakKeyDictionary()
                )
                self._lock = _threading.RLock()

            def fetch(self, rhs: _Any) -> _SimdPackEntry | None:
                try:
                    shape = rhs.shape()
                    token = int(_tensor_storage_token(rhs))
                except Exception:
                    return None

                with self._lock:
                    cached = self._packs.get(rhs)
                    if (
                        cached is not None
                        and cached.shape == shape
                        and cached.token == token
                    ):
                        return cached

                try:
                    pack = _cpu_simd_prepack_rhs(rhs)
                except Exception:
                    return None

                entry = _SimdPackEntry(pack=pack, shape=shape, token=token)
                with self._lock:
                    existing = self._packs.get(rhs)
                    if (
                        existing is not None
                        and existing.shape == shape
                        and existing.token == token
                    ):
                        return existing
                    self._packs[rhs] = entry
                return entry

            def invalidate(self, rhs: _Any) -> None:
                with self._lock:
                    self._packs.pop(rhs, None)

            def clear(self) -> None:
                with self._lock:
                    self._packs.clear()


        _SIMD_PACK_CACHE = _SimdPackCache()
        _SIMD_FAST_LABELS = {"python-simd", "cpu-simd-prepack", "cpu-simd", "simd"}

        def _tensor_matmul_fastpath(
            self: _Any,
            other: _Any,
            *,
            backend: str | None = None,
            out: _Any = None,
        ) -> _Any:
            label = backend or "auto"
            fallback_backend = backend

            if label in {"python-simd", "cpu-simd-prepack"}:
                fallback_backend = "cpu-simd"

            if label in _SIMD_FAST_LABELS:
                entry = _SIMD_PACK_CACHE.fetch(other)
                if entry is not None:
                    try:
                        if out is None:
                            return _tensor_matmul_simd_prepacked(self, entry.pack)
                        return _tensor_matmul_simd_prepacked(self, entry.pack, out=out)
                    except Exception:
                        _SIMD_PACK_CACHE.invalidate(other)

            return _native_tensor_matmul(self, other, backend=fallback_backend, out=out)


        _TensorFastType.matmul = _tensor_matmul_fastpath  # type: ignore[assignment]

        def clear_simd_prepack_cache() -> None:
            """Evict cached SIMD RHS packs used by the Python fast-path."""

            _SIMD_PACK_CACHE.clear()


        globals()["clear_simd_prepack_cache"] = clear_simd_prepack_cache
        _EXTRAS.append("clear_simd_prepack_cache")

def _extract_shape_like(candidate: _Any, label: str) -> tuple[int, int] | None:
    if isinstance(candidate, globals().get("Tensor", ())):
        rows, cols = candidate.shape()
        return int(rows), int(cols)
    if hasattr(candidate, "shape"):
        shape_attr = candidate.shape
        if callable(shape_attr):
            dims = shape_attr()
        else:
            dims = shape_attr
        if _tensor_is_sequence(dims):
            try:
                return _tensor_coerce_shape(dims, label)
            except (TypeError, ValueError):
                return None
    maybe_shape = _tensor_maybe_shape(candidate)
    if maybe_shape is not None:
        return maybe_shape
    return None


def _normalize_tape_shape(
    name: str,
    *args: _Any,
    shape: _Any | None = None,
    rows: _Any | None = None,
    cols: _Any | None = None,
) -> tuple[int, int]:
    name = str(name).strip() or "tape"
    resolved_rows = _tensor_coerce_index(rows, "rows") if rows is not None else None
    resolved_cols = _tensor_coerce_index(cols, "cols") if cols is not None else None

    inferred_shape = None
    if shape is not None:
        inferred_shape = _extract_shape_like(shape, "shape")
        if inferred_shape is None:
            inferred_shape = _tensor_coerce_shape(shape, "shape")

    positional = list(args)
    if len(positional) == 1:
        candidate = positional[0]
        maybe_shape = _extract_shape_like(candidate, "shape")
        if maybe_shape is not None:
            inferred_shape = maybe_shape if inferred_shape is None else inferred_shape
            if inferred_shape != maybe_shape:
                raise ValueError(
                    f"{name} shape {maybe_shape} conflicts with declared shape {inferred_shape}"
                )
        else:
            value = _tensor_coerce_index(candidate, "rows")
            if resolved_rows is not None and resolved_rows != value:
                raise ValueError(
                    f"{name} rows {value} conflicts with declared rows {resolved_rows}"
                )
            resolved_rows = value
    elif len(positional) == 2:
        if inferred_shape is not None:
            raise TypeError(f"{name}() received multiple shape specifications")
        first, second = positional
        inferred_rows = _tensor_coerce_index(first, "rows")
        inferred_cols = _tensor_coerce_index(second, "cols")
        if resolved_rows is not None and resolved_rows != inferred_rows:
            raise ValueError(
                f"{name} rows {inferred_rows} conflicts with declared rows {resolved_rows}"
            )
        if resolved_cols is not None and resolved_cols != inferred_cols:
            raise ValueError(
                f"{name} cols {inferred_cols} conflicts with declared cols {resolved_cols}"
            )
        resolved_rows = inferred_rows
        resolved_cols = inferred_cols
    elif len(positional) > 2:
        raise TypeError(
            f"{name}() takes at most 2 positional arguments"
            f" but {len(positional)} were given"
        )

    if inferred_shape is not None:
        rows_candidate, cols_candidate = inferred_shape
        if resolved_rows is not None and resolved_rows != rows_candidate:
            raise ValueError(
                f"{name} rows {rows_candidate} conflicts with declared rows {resolved_rows}"
            )
        if resolved_cols is not None and resolved_cols != cols_candidate:
            raise ValueError(
                f"{name} cols {cols_candidate} conflicts with declared cols {resolved_cols}"
            )
        resolved_rows, resolved_cols = rows_candidate, cols_candidate

    if resolved_rows is None or resolved_cols is None:
        raise TypeError(f"{name}() requires a shape or explicit rows/cols")

    return resolved_rows, resolved_cols


def _normalize_hypergrad_shape(
    *args: _Any,
    shape: _Any | None = None,
    rows: _Any | None = None,
    cols: _Any | None = None,
) -> tuple[int, int]:
    return _normalize_tape_shape(
        "hypergrad", *args, shape=shape, rows=rows, cols=cols
    )


def _normalize_realgrad_shape(
    *args: _Any,
    shape: _Any | None = None,
    rows: _Any | None = None,
    cols: _Any | None = None,
) -> tuple[int, int]:
    return _normalize_tape_shape("realgrad", *args, shape=shape, rows=rows, cols=cols)


def _require_rs_class(name: str) -> _Any:
    existing = globals().get(name)
    if existing is not None:
        return existing
    resolved = _resolve_rs_attr(name)
    if resolved is None:
        raise AttributeError(f"SpiralTorch native attribute '{name}' is unavailable")
    globals()[name] = resolved
    return resolved


def _coerce_topos(topos: _Any | None, *, default_curvature: float) -> _Any | None:
    if topos is None:
        return None
    topos_cls = _require_rs_class("OpenCartesianTopos")
    if isinstance(topos, topos_cls):
        return topos
    if isinstance(topos, _Mapping):
        curvature = float(topos.get("curvature", default_curvature))
        tolerance = float(topos.get("tolerance", 1e-3))
        saturation = float(topos.get("saturation", 1.0))
        depth = int(topos.get("max_depth", topos.get("depth", 64)))
        volume = int(topos.get("max_volume", topos.get("volume", 512)))
        return topos_cls(curvature, tolerance, saturation, depth, volume)
    if _tensor_is_sequence(topos):
        items = list(topos)
        if len(items) != 5:
            raise ValueError(
                "topos sequences must provide (curvature, tolerance, saturation, depth, volume)"
            )
        curvature, tolerance, saturation, depth, volume = items
        return topos_cls(
            float(curvature),
            float(tolerance),
            float(saturation),
            int(depth),
            int(volume),
        )
    raise TypeError(
        "topos must be an OpenCartesianTopos, mapping, or sequence"
    )


def hypergrad(
    *shape_args: _Any,
    curvature: float | None = None,
    learning_rate: float = 0.05,
    shape: _Any | None = None,
    rows: _Any | None = None,
    cols: _Any | None = None,
    topos: _Any | None = None,
) -> _Any:
    """Create a tape, inheriting missing curvature from its guard (default -1)."""
    rows_value, cols_value = _normalize_hypergrad_shape(
        *shape_args, shape=shape, rows=rows, cols=cols
    )
    tape_cls = _require_rs_class("Hypergrad")
    effective = -1.0 if curvature is None else float(curvature)
    guard = _coerce_topos(topos, default_curvature=effective)
    if guard is not None:
        if curvature is None:
            effective = guard.curvature()
        return tape_cls(effective, learning_rate, rows_value, cols_value, guard)
    return tape_cls(effective, learning_rate, rows_value, cols_value)


def realgrad(
    *shape_args: _Any,
    learning_rate: float = 0.01,
    shape: _Any | None = None,
    rows: _Any | None = None,
    cols: _Any | None = None,
) -> _Any:
    rows_value, cols_value = _normalize_realgrad_shape(
        *shape_args, shape=shape, rows=rows, cols=cols
    )
    tape_cls = _require_rs_class("Realgrad")
    return tape_cls(float(learning_rate), rows_value, cols_value)


def hypergrad_topos(
    *,
    curvature: float = -1.0,
    tolerance: float = 1e-3,
    saturation: float = 1.0,
    max_depth: int = 64,
    max_volume: int = 512,
) -> _Any:
    topos_cls = _require_rs_class("OpenCartesianTopos")
    return topos_cls(curvature, tolerance, saturation, int(max_depth), int(max_volume))


def encode_zspace(
    text: str,
    *,
    curvature: float = -1.0,
    temperature: float = 0.5,
    encoder: _Any | None = None,
) -> _Any:
    encoder_cls = _require_rs_class("LanguageWaveEncoder")
    tensor_cls = _require_rs_class("Tensor")
    created = False
    if encoder is None:
        encoder = encoder_cls(curvature, temperature)
        created = True
    elif not isinstance(encoder, encoder_cls):
        raise TypeError("encoder must be a LanguageWaveEncoder instance")
    try:
        tensor = encoder.encode_z_space(text)
    finally:
        if created:
            try:
                encoder.close()
            except AttributeError:
                pass
    if not isinstance(tensor, tensor_cls):
        tensor = tensor_cls(tensor)
    return tensor


_Z_METRIC_ALIAS = PRIMARY_ZSPACE_METRIC_ALIASES


def _coerce_gradient_values(value: _Any) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, ZMetrics):
        value = value.gradient
    if value is None:
        return None
    if isinstance(value, _Mapping):
        value = value.values()
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError("gradient metrics must be provided as an iterable of floats")
    try:
        return [float(entry) for entry in value]
    except TypeError as exc:  # noqa: BLE001 - surface a user-friendly error message
        raise TypeError("gradient metrics must be provided as an iterable of floats") from exc


def _metrics_to_mapping(metrics: ZMetrics) -> dict[str, _Any]:
    payload: dict[str, _Any] = {
        "speed": float(metrics.speed),
        "memory": float(metrics.memory),
        "stability": float(metrics.stability),
        "drs": float(metrics.drs),
    }
    gradient = _coerce_gradient_values(metrics.gradient)
    if gradient is not None:
        payload["gradient"] = gradient
    return payload


def _canonicalise_partial_mapping(payload: _Mapping[str, _Any] | None) -> dict[str, _Any]:
    if payload is None:
        return {}
    return blend_zspace_partials([dict(payload)])


def _flatten_telemetry(payload: _Mapping[str, _Any]) -> dict[str, float]:
    return dict(zspace_telemetry_fusion(payload)["payload"])


def _normalise_telemetry_arg(payload: _Any) -> dict[str, float]:
    if payload is None:
        return {}
    if isinstance(payload, ZSpacePartialBundle):
        mapping = payload.telemetry_payload()
        return _flatten_telemetry(mapping) if mapping else {}
    if isinstance(payload, ZSpaceTelemetryFrame):
        return _flatten_telemetry(payload.payload)
    if isinstance(payload, _Mapping):
        return _flatten_telemetry(payload)
    raise TypeError("telemetry payloads must be mappings or telemetry frames")


def z_metrics(
    *,
    speed: float | None = None,
    memory: float | None = None,
    stability: float | None = None,
    drs: float | None = None,
    gradient: _Any | None = None,
    gradient_basis: str | None = None,
    telemetry: _Any | None = None,
    **aliases: _Any,
) -> ZMetrics:
    values: dict[str, _Any] = {
        "speed": speed,
        "memory": memory,
        "stability": stability,
        "drs": drs,
        "gradient": gradient,
    }
    for key, value in aliases.items():
        alias = _Z_METRIC_ALIAS.get(key.lower())
        if alias is None:
            raise KeyError(f"unknown Z-space metric alias '{key}'")
        values[alias] = value

    grad_value = values.get("gradient")
    grad_list = None
    if grad_value is not None:
        if isinstance(grad_value, ZMetrics):
            base_grad = grad_value.gradient
            if base_grad is not None:
                grad_list = [float(v) for v in base_grad]
        else:
            grad_list = [float(v) for v in grad_value]

    return ZMetrics(
        speed=float(values.get("speed", 0.0) or 0.0),
        memory=float(values.get("memory", 0.0) or 0.0),
        stability=float(values.get("stability", 0.0) or 0.0),
        gradient=grad_list,
        gradient_basis=gradient_basis,
        drs=float(values.get("drs", 0.0) or 0.0),
        telemetry=_normalise_telemetry_arg(telemetry) or None,
    )


class _HypergradPartial:
    """Callable proxy that bakes a shape into :func:`hypergrad`."""

    __slots__ = ("_args", "_kwargs")

    def __init__(self, args: _Tuple[_Any, ...], kwargs: _Dict[str, _Any]) -> None:
        self._args = args
        self._kwargs = kwargs

    def __call__(self, *args: _Any, **kwargs: _Any) -> _Any:
        if args:
            raise TypeError(
                "hypergrad notation binds the shape already; pass configuration as keyword arguments"
            )
        merged: _Dict[str, _Any] = dict(self._kwargs)
        for key in ("shape", "rows", "cols"):
            if key in merged and key in kwargs:
                raise TypeError(
                    f"hypergrad() shape component '{key}' was provided by the notation and cannot be overridden"
                )
        merged.update(kwargs)
        return hypergrad(*self._args, **merged)

    def with_topos(self, *, topos: _Any | None = None, **kwargs: _Any) -> _Any:
        """Return a tape while constructing (or reusing) a guard inline."""

        if topos is not None:
            if kwargs:
                raise TypeError("with_topos() cannot mix 'topos=' with additional guard kwargs")
            return self(topos=topos)
        if not kwargs:
            raise TypeError("with_topos() requires either 'topos=' or guard keyword arguments")
        return self(topos=hypergrad_topos(**kwargs))


class _HypergradNotation:
    """Lightweight DSL that shortens hypergrad tape construction."""

    __slots__ = ()

    def __call__(self, *shape_args: _Any, **kwargs: _Any) -> _Any:
        return hypergrad(*shape_args, **kwargs)

    def __getitem__(self, selector: _Any) -> _HypergradPartial:
        if isinstance(selector, slice):
            if selector.step is not None:
                raise TypeError("hypergrad slice notation does not support step")
            base_kwargs: _Dict[str, _Any] = {}
            if selector.start is not None:
                base_kwargs["rows"] = _tensor_coerce_index(selector.start, "rows")
            if selector.stop is not None:
                base_kwargs["cols"] = _tensor_coerce_index(selector.stop, "cols")
            if not base_kwargs:
                raise TypeError("hypergrad[:] requires at least rows or cols")
            return _HypergradPartial((), base_kwargs)
        if isinstance(selector, tuple):
            if not selector:
                raise TypeError("hypergrad[] requires a shape or tensor")
            if len(selector) == 1:
                return _HypergradPartial((selector[0],), {})
            if len(selector) == 2:
                return _HypergradPartial((), {"shape": tuple(selector)})
            raise TypeError("hypergrad[...] accepts at most two entries")
        return _HypergradPartial((selector,), {})

    def topos(self, **kwargs: _Any) -> _Any:
        return hypergrad_topos(**kwargs)

    guard = topos


class _RealgradPartial:
    """Callable proxy that bakes a shape into :func:`realgrad`."""

    __slots__ = ("_args", "_kwargs")

    def __init__(self, args: _Tuple[_Any, ...], kwargs: _Dict[str, _Any]) -> None:
        self._args = args
        self._kwargs = kwargs

    def __call__(self, *args: _Any, **kwargs: _Any) -> _Any:
        if args:
            raise TypeError(
                "realgrad notation binds the shape already; pass configuration as keyword arguments"
            )
        merged: _Dict[str, _Any] = dict(self._kwargs)
        for key in ("shape", "rows", "cols"):
            if key in merged and key in kwargs:
                raise TypeError(
                    f"realgrad() shape component '{key}' was provided by the notation and cannot be overridden"
                )
        merged.update(kwargs)
        return realgrad(*self._args, **merged)


class _RealgradNotation:
    """Lightweight DSL that shortens realgrad tape construction."""

    __slots__ = ()

    def __call__(self, *shape_args: _Any, **kwargs: _Any) -> _Any:
        return realgrad(*shape_args, **kwargs)

    def __getitem__(self, selector: _Any) -> _RealgradPartial:
        if isinstance(selector, slice):
            if selector.step is not None:
                raise TypeError("realgrad slice notation does not support step")
            base_kwargs: _Dict[str, _Any] = {}
            if selector.start is not None:
                base_kwargs["rows"] = _tensor_coerce_index(selector.start, "rows")
            if selector.stop is not None:
                base_kwargs["cols"] = _tensor_coerce_index(selector.stop, "cols")
            if not base_kwargs:
                raise TypeError("realgrad[:] requires at least rows or cols")
            return _RealgradPartial((), base_kwargs)
        if isinstance(selector, tuple):
            if not selector:
                raise TypeError("realgrad[] requires a shape or tensor")
            if len(selector) == 1:
                return _RealgradPartial((selector[0],), {})
            if len(selector) == 2:
                return _RealgradPartial((), {"shape": tuple(selector)})
            raise TypeError("realgrad[...] accepts at most two entries")
        return _RealgradPartial((selector,), {})


class _ZSpaceNotation:
    """Syntactic sugar for encoding text and metrics into Z-space."""

    __slots__ = ()

    encode_many = staticmethod(encode_zspace_batch)
    inspect_texts = staticmethod(inspect_zspace_texts)

    def __call__(self, text: str, **kwargs: _Any) -> _Any:
        return encode_zspace(text, **kwargs)

    def _module(self) -> _types.ModuleType:
        return _ensure_submodule("zspace")

    def __getitem__(self, selector: _Any) -> _Any:
        if isinstance(selector, str):
            return encode_zspace(selector)
        if isinstance(selector, tuple):
            if not selector:
                raise TypeError("z[] requires a text payload")
            text = selector[0]
            if not isinstance(text, str):
                raise TypeError("z[...] expects the first element to be text")
            options: _Dict[str, _Any] = {}
            for extra in selector[1:]:
                if isinstance(extra, _Mapping):
                    options.update(extra)
                elif isinstance(extra, (int, float)):
                    if "temperature" in options:
                        raise TypeError("temperature supplied multiple times in z[...] notation")
                    options["temperature"] = float(extra)
                elif isinstance(extra, tuple) and len(extra) == 2 and isinstance(extra[0], str):
                    key, value = extra
                    if key in options:
                        raise TypeError(f"argument '{key}' supplied multiple times in z[...] notation")
                    options[key] = value
                else:
                    raise TypeError("unsupported z[...] argument; use mappings, scalars, or (key, value) pairs")
            return encode_zspace(text, **options)
        raise TypeError("z[...] expects text or (text, …) tuples")

    def metrics(self, **kwargs: _Any) -> ZMetrics:
        return z_metrics(**kwargs)

    def describe(self, *, latest: bool = True, feedback: bool = False) -> _Any:
        module = self._module()
        describe = _safe_getattr(module, "describe") or _safe_getattr(module, "describe_zspace")
        if describe is None:
            raise RuntimeError("z.describe() is unavailable in this build")
        return describe(latest=latest, feedback=feedback)

    def feedback(self) -> _Any:
        module = self._module()
        feedback = _safe_getattr(module, "feedback") or _safe_getattr(module, "softlogic_feedback")
        if feedback is None:
            raise RuntimeError("z.feedback() is unavailable in this build")
        return feedback()

    def clear(self) -> bool:
        module = self._module()
        clear = _safe_getattr(module, "clear") or _safe_getattr(
            module, "clear_zspace_feedback"
        )
        if clear is None:
            raise RuntimeError("z.clear() is unavailable in this build")
        return bool(clear())

    def snapshot(self) -> _Any:
        module = self._module()
        snapshot = _safe_getattr(module, "snapshot") or _safe_getattr(module, "zspace_snapshot")
        if snapshot is None:
            raise RuntimeError("z.snapshot() is unavailable in this build")
        return snapshot()

    def signal(self) -> _Any:
        module = self._module()
        signal = _safe_getattr(module, "softlogic_signal")
        if signal is None:
            raise RuntimeError("z.signal() is unavailable in this build")
        return signal()

    def partial(
        self,
        *args: _Any,
        weight: float | None = None,
        origin: str | None = None,
        telemetry: _Any | None = None,
        gradient_basis: str | None = None,
        **metrics: _Any,
    ) -> ZSpacePartialBundle:
        base_metrics: dict[str, _Any] = {}
        base_weight: float = 1.0
        base_origin: str | None = None
        base_gradient_basis: str | None = None
        telemetry_payload: dict[str, float] | None = None

        if len(args) > 1:
            raise TypeError("z.partial() accepts at most one positional argument")

        if args:
            source = args[0]
            if isinstance(source, ZSpacePartialBundle):
                base_metrics = source.resolved()
                embedded_basis = base_metrics.pop("gradient_basis", None)
                base_weight = float(source.weight)
                base_origin = source.origin
                base_gradient_basis = source.gradient_basis or embedded_basis
                telemetry_payload = dict(source.telemetry_payload() or {}) or None
            elif isinstance(source, ZMetrics):
                base_metrics = _metrics_to_mapping(source)
                base_gradient_basis = source.gradient_basis
                telemetry_payload = dict(source.telemetry or {}) or None
            elif isinstance(source, _Mapping):
                source_mapping = dict(source)
                embedded_basis = source_mapping.pop("gradient_basis", None)
                if embedded_basis is not None and not isinstance(embedded_basis, str):
                    raise TypeError("gradient_basis must be a string")
                base_gradient_basis = embedded_basis
                base_metrics = _canonicalise_partial_mapping(source_mapping)
            elif source is None:
                base_metrics = {}
            else:
                raise TypeError(
                    "z.partial() positional argument must be a mapping, ZMetrics, or ZSpacePartialBundle"
                )

        extra_metrics = _canonicalise_partial_mapping(metrics) if metrics else {}
        merged_metrics = dict(base_metrics)
        if extra_metrics:
            merged_metrics.update(extra_metrics)

        if "gradient" in merged_metrics and merged_metrics["gradient"] is None:
            merged_metrics.pop("gradient")

        final_weight = float(weight) if weight is not None else base_weight
        final_origin = origin if origin is not None else base_origin
        if (
            gradient_basis is not None
            and base_gradient_basis is not None
            and gradient_basis != base_gradient_basis
        ):
            raise ValueError("embedded and explicit gradient_basis values disagree")
        final_gradient_basis = (
            gradient_basis if gradient_basis is not None else base_gradient_basis
        )

        if telemetry is not None:
            telemetry_payload = dict(telemetry_payload or {})
            telemetry_payload.update(_normalise_telemetry_arg(telemetry))
        elif telemetry_payload is not None:
            telemetry_payload = dict(telemetry_payload)

        return ZSpacePartialBundle(
            merged_metrics,
            weight=final_weight,
            origin=final_origin,
            telemetry=telemetry_payload,
            gradient_basis=final_gradient_basis,
        )

    def bundle(
        self,
        *partials: _Any,
        strategy: str = "mean",
        gradient_alignment: str = "strict",
        weights: _Sequence[float] | None = None,
    ) -> dict[str, _Any]:
        if len(partials) == 1 and isinstance(partials[0], _SequenceABC):
            sequence = list(partials[0])
        else:
            sequence = list(partials)

        normalised: list[ZSpacePartialBundle | dict[str, _Any] | None] = []
        for partial in sequence:
            if partial is None:
                normalised.append(None)
                continue
            if isinstance(partial, ZSpacePartialBundle):
                normalised.append(partial)
                continue
            if isinstance(partial, ZMetrics):
                normalised.append(
                    ZSpacePartialBundle(
                        _metrics_to_mapping(partial),
                        telemetry=dict(partial.telemetry or {}) or None,
                    )
                )
                continue
            if isinstance(partial, _Mapping):
                normalised.append(dict(partial))
                continue
            raise TypeError(
                "z.bundle() expects partial bundles, mappings, or ZMetrics entries"
            )

        return blend_zspace_partials(
            normalised,
            strategy=strategy,
            gradient_alignment=gradient_alignment,
            weights=weights,
        )

    blend = bundle


hg = _HypergradNotation()
rg = _RealgradNotation()
z = _ZSpaceNotation()

_FORWARDING_HINTS: dict[str, dict[str, tuple[str, ...]]] = {
    "nn": {
        "Identity": ("Identity",),
        "Scaler": ("Scaler",),
        "NonLiner": ("NonLiner",),
        "Dropout": ("Dropout",),
        "RoundtableConfig": ("RoundtableConfig",),
        "SoftLogicConfig": ("SoftLogicConfig",),
        "RoundtableSchedule": ("RoundtableSchedule",),
        "EpochStats": ("EpochStats",),
        "MeanSquaredError": ("MeanSquaredError",),
        "CrossEntropyWithLogits": ("CrossEntropyWithLogits",),
        "ChoiceOrbitCrossEntropy": ("ChoiceOrbitCrossEntropy",),
        "HyperbolicCrossEntropy": ("HyperbolicCrossEntropy",),
        "CrossEntropy": ("nn.HyperbolicCrossEntropy", "HyperbolicCrossEntropy"),
        "FocalLoss": ("FocalLoss",),
        "ContrastiveLoss": ("ContrastiveLoss",),
        "TripletLoss": ("TripletLoss",),
        "Dataset": ("_NnDataset",),
        "DataLoader": ("_NnDataLoader",),
        "DataLoaderIter": ("_NnDataLoaderIter",),
        "ZConv": ("PyZConv",),
        "ZConv6DA": ("PyZConv6DA",),
        "ZPooling": ("PyZPooling",),
        "from_samples": ("nn_from_samples", "dataset_from_samples"),
        "CurvatureScheduler": ("CurvatureScheduler",),
        "CurvatureDecision": ("CurvatureDecision",),
        "SpectralLearningRatePolicy": ("SpectralLearningRatePolicy",),
        "softlogic_signal": ("softlogic_signal",),
    },
    "dataset": {
        "Dataset": ("dataset.Dataset",),
        "DataLoader": ("dataset.DataLoader",),
        "DataLoaderIterator": ("dataset.DataLoaderIterator",),
    },
    "compat": {
        "capture": ("capture",),
        "share": ("share",),
    },
    "planner": {
        "RankPlan": ("PyRankPlan",),
        "RankAdaptationSelection": (),
        "RankAdaptationSession": (),
        "RANK_ADAPTATION_CONTRACT_VERSION": (),
        "RANK_ADAPTATION_SEMANTIC_OWNER": (),
        "plan": (),
        "plan_topk": (),
        "describe_device": (),
        "hip_probe": (),
        "mps_probe": (),
        "probe_gpu_path": (),
        "generate_plan_batch_ex": (),
    },
    "spiralk": {
        "SpiralKFftPlan": (),
        "MaxwellSpiralKBridge": (),
        "MaxwellSpiralKHint": (),
        "MaxwellFingerprint": (),
        "MeaningGate": (),
        "SequentialZ": (),
        "MaxwellPulse": (),
        "MaxwellProjector": (),
        "required_blocks": (),
        "expected_z_curve": (),
        "polarisation_slope": (),
    },
    "compat.torch": {
        "to_torch": ("compat_to_torch", "to_torch"),
        "from_torch": ("compat_from_torch", "from_torch"),
    },
    "compat.jax": {
        "to_jax": ("compat_to_jax", "to_jax"),
        "from_jax": ("compat_from_jax", "from_jax"),
    },
    "compat.tensorflow": {
        "to_tensorflow": ("compat_to_tensorflow", "to_tensorflow"),
        "from_tensorflow": ("compat_from_tensorflow", "from_tensorflow"),
    },
    "spiral_rl": {
        "stAgent": ("PyDqnAgent", "DqnAgent", "StAgent"),
        "PpoAgent": ("PyPpoAgent",),
        "SacAgent": ("PySacAgent",),
    },
    "rec": {
        "QueryPlan": ("PyQueryPlan",),
        "RecEpochReport": ("PyRecEpochReport",),
        "Recommender": ("PyRecommender",),
    },
    "telemetry": {
        "DashboardMetric": ("PyDashboardMetric",),
        "DashboardEvent": ("PyDashboardEvent",),
        "DashboardFrame": ("PyDashboardFrame",),
        "DashboardRing": ("PyDashboardRing",),
        "DashboardRingIter": ("PyDashboardRingIter",),
        "current": ("current",),
        "SoftlogicZFeedback": ("SoftlogicZFeedback",),
        "ZSpaceRegionDescriptor": ("ZSpaceRegionDescriptor",),
    },
    "zspace": {
        "ZSpaceSpinBand": ("ZSpaceSpinBand",),
        "ZSpaceRadiusBand": ("ZSpaceRadiusBand",),
        "ZSpaceRegionKey": ("ZSpaceRegionKey",),
        "ZSpaceRegionDescriptor": ("ZSpaceRegionDescriptor",),
        "SoftlogicEllipticSample": ("SoftlogicEllipticSample",),
        "SoftlogicZFeedback": ("SoftlogicZFeedback",),
        "snapshot": ("snapshot", "zspace_snapshot"),
        "feedback": ("feedback", "softlogic_feedback"),
        "clear": ("clear", "clear_zspace_feedback"),
        "describe": ("describe", "describe_zspace"),
        "softlogic_signal": ("softlogic_signal",),
    },
    "export": {
        "QatObserver": ("PyQatObserver",),
        "QuantizationReport": ("PyQuantizationReport",),
        "StructuredPruningReport": ("PyStructuredPruningReport",),
        "CompressionReport": ("PyCompressionReport",),
        "structured_prune": (),
        "compress_weights": (),
    },
    "hpo": {
        "SearchLoop": ("PySearchLoop",),
    },
    "selfsup": {
        "info_nce": ("selfsup.info_nce",),
        "masked_mse": ("selfsup.masked_mse",),
    },
}


@_dataclass(frozen=True)
class Axis:
    """Named axis descriptor used by :class:`LabeledTensor`."""

    name: str
    size: int | None = None

    def __post_init__(self) -> None:  # pragma: no cover - sanity guard
        label = str(self.name).strip()
        if not label:
            raise ValueError("axis name must be a non-empty string")
        object.__setattr__(self, "name", label)
        if self.size is not None:
            value = int(self.size)
            if value <= 0:
                # Axis declarations require a concrete positive size; zero is only
                # permitted when inferred from a tensor at runtime.
                raise ValueError("axis size must be positive")
            object.__setattr__(self, "size", value)

    def with_size(self, size: int) -> "Axis":
        """Return a copy with the provided concrete size."""

        size = int(size)
        if size < 0:
            raise ValueError("size must be non-negative")
        if size == 0:
            clone = Axis(self.name)
            object.__setattr__(clone, "size", 0)
            return clone
        return Axis(self.name, size)

    def __str__(self) -> str:  # pragma: no cover - representation helper
        suffix = self.size if self.size is not None else "?"
        return f"{self.name}[{suffix}]"


def _ensure_tensor_type() -> type:
    tensor_type = globals().get("Tensor")
    if tensor_type is None:
        raise RuntimeError("Tensor export is unavailable in this build")
    return tensor_type


def _prepare_rows(data: _Any) -> _List[_List[float]]:
    if hasattr(data, "tolist"):
        data = data.tolist()
    if not isinstance(data, _Sequence):
        raise TypeError("tensor data must be a sequence")
    if not data:
        return []
    rows: _List[_List[float]] = []
    if isinstance(data[0], _Sequence):  # type: ignore[index]
        width: int | None = None
        for row in data:  # type: ignore[assignment]
            if hasattr(row, "tolist"):
                row = row.tolist()
            if not isinstance(row, _Sequence):
                raise TypeError("tensor rows must be sequences of numbers")
            values = [float(value) for value in row]
            if width is None:
                width = len(values)
            elif len(values) != width:
                raise ValueError("all rows must share the same length")
            rows.append(values)
    else:
        values = [float(value) for value in data]  # type: ignore[assignment]
        rows.append(values)
    return rows


def _tensor_from_data(data: _Any):
    tensor_type = _ensure_tensor_type()
    if isinstance(data, tensor_type):
        return data
    rows = _prepare_rows(data)
    height = len(rows)
    width = len(rows[0]) if rows else 0
    flat: _List[float] = [value for row in rows for value in row]
    return tensor_type(height, width, flat)


def _coerce_axis(axis: "Axis | str") -> Axis:
    if isinstance(axis, Axis):
        return axis
    if isinstance(axis, str):
        return Axis(axis)
    raise TypeError("axes must be Axis instances or strings")


def _resolve_axis_size(axis: Axis, size: int) -> Axis:
    if size < 0:
        raise ValueError("tensor dimensions must be non-negative")
    if size == 0:
        if axis.size is None:
            return axis.with_size(0)
        if axis.size != 0:
            raise ValueError(
                f"axis '{axis.name}' expects size {axis.size}, received {size}"
            )
        return axis
    if axis.size is None:
        return axis.with_size(size)
    if axis.size != size:
        raise ValueError(
            f"axis '{axis.name}' expects size {axis.size}, received {size}"
        )
    return axis


def _normalise_axes(axes: _Sequence["Axis | str"]) -> tuple[Axis, Axis]:
    seq = list(axes)
    if len(seq) != 2:
        raise ValueError("exactly two axes are required for a 2D tensor")
    first = _coerce_axis(seq[0])
    second = _coerce_axis(seq[1])
    return (first, second)


class LabeledTensor:
    """Tensor wrapper that carries human-readable axis annotations."""

    def __init__(self, data: _Any, axes: _Sequence["Axis | str"]) -> None:
        base = _tensor_from_data(data)
        resolved = _normalise_axes(axes)
        self._tensor = base
        self._axes = (
            _resolve_axis_size(resolved[0], base.rows),
            _resolve_axis_size(resolved[1], base.cols),
        )

    @property
    def tensor(self):
        return self._tensor

    @property
    def axes(self) -> tuple[Axis, Axis]:
        return self._axes

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    @property
    def rows(self) -> int:
        return self._tensor.rows

    @property
    def cols(self) -> int:
        return self._tensor.cols

    def to_tensor(self):
        return self._tensor

    def tolist(self) -> _List[_List[float]]:
        return self._tensor.tolist()

    def rename(self, axes: _Sequence["Axis | str"]) -> "LabeledTensor":
        return LabeledTensor(self._tensor, axes)

    def with_axes(self, axes: _Sequence["Axis | str"]) -> "LabeledTensor":
        return self.rename(axes)

    def transpose(self) -> "LabeledTensor":
        return LabeledTensor(self._tensor.transpose(), (self._axes[1], self._axes[0]))

    def row_softmax(self, *, backend: str | None = None) -> "LabeledTensor":
        return LabeledTensor(
            self._tensor.row_softmax(backend=backend),
            self._axes,
        )

    def __matmul__(self, other: "LabeledTensor") -> "LabeledTensor":
        if not isinstance(other, LabeledTensor):
            return NotImplemented
        left_axis = self._axes[1]
        right_axis = other._axes[0]
        if left_axis.name != right_axis.name:
            raise ValueError(
                f"axis mismatch: cannot contract '{left_axis.name}' with '{right_axis.name}'"
            )
        if (
            left_axis.size is not None
            and right_axis.size is not None
            and left_axis.size != right_axis.size
        ):
            raise ValueError(
                f"axis '{left_axis.name}' expects size {left_axis.size}, received {right_axis.size}"
            )
        return LabeledTensor(
            self._tensor.matmul(other._tensor),
            (self._axes[0], other._axes[1]),
        )

    def describe(self) -> dict[str, _Any]:
        return {
            "axes": [axis.name for axis in self._axes],
            "axis_sizes": [axis.size for axis in self._axes],
            "shape": self.shape,
        }

    def axis_names(self) -> tuple[str, str]:
        return (self._axes[0].name, self._axes[1].name)

    def __iter__(self):  # pragma: no cover - simple iterator proxy
        return iter(self.tolist())

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        axis_repr = ", ".join(str(axis) for axis in self._axes)
        return f"LabeledTensor(shape={self.shape}, axes=({axis_repr}))"

def tensor(
    data: _Any,
    *,
    axes: _Optional[_Sequence["Axis | str"]] = None,
):
    """Construct a :class:`Tensor` (optionally annotated with axes)."""

    base = _tensor_from_data(data)
    if axes is None:
        return base
    return LabeledTensor(base, axes)


def label_tensor(tensor_obj: _Any, axes: _Sequence["Axis | str"]) -> LabeledTensor:
    """Attach axis annotations to an existing tensor-like object."""

    return LabeledTensor(tensor_obj, axes)


def _coerce_gradient_sequence(payload: _Any) -> list[float] | None:
    if payload is None or isinstance(payload, (str, bytes, bytearray, memoryview)):
        return None
    if isinstance(payload, _Mapping):
        return None
    if isinstance(payload, _IterableABC):
        try:
            return [float(value) for value in payload]
        except (TypeError, ValueError):
            return None
    return None


def _extract_zmetrics_components(
    *mappings: _Mapping[str, _Any]
) -> tuple[dict[str, float], list[float] | None]:
    scalars: dict[str, float] = {}
    gradient: list[float] | None = None
    for mapping in mappings:
        for key, value in mapping.items():
            canonical = _CANONICAL_METRIC_NAMES.get(str(key).lower())
            if canonical not in _RELEVANT_ZSPACE_METRICS:
                continue
            if canonical == "gradient":
                seq = _coerce_gradient_sequence(value)
                if seq is not None:
                    gradient = seq
                continue
            try:
                scalars[canonical] = float(value)
            except (TypeError, ValueError):
                continue
    return scalars, gradient


@_dataclass
class ZMetrics:
    """Typed metrics container fed into :class:`ZSpaceTrainer`."""

    speed: float
    memory: float
    stability: float
    gradient: _Optional[_Sequence[float]] = None
    drs: float = 0.0
    telemetry: _Optional[_Mapping[str, float]] = None
    gradient_basis: str | None = None

    @classmethod
    def from_mapping(
        cls,
        mapping: _Mapping[str, _Any],
        *,
        gradient: _Optional[_Sequence[float]] = None,
        gradient_basis: str | None = None,
        telemetry: _Any | None = None,
    ) -> "ZMetrics":
        scalars, gradient_override = _extract_zmetrics_components(mapping)
        grad_source = gradient_override
        if grad_source is None and gradient is not None:
            coerced = _coerce_gradient_sequence(gradient)
            if coerced is not None:
                grad_source = coerced
        gradient_payload = None
        if grad_source:
            gradient_payload = tuple(float(value) for value in grad_source)
        embedded_gradient_basis = mapping.get("gradient_basis")
        if embedded_gradient_basis is not None:
            if not isinstance(embedded_gradient_basis, str):
                raise TypeError("gradient_basis must be a string")
            gradient_basis = embedded_gradient_basis
        telemetry_payload: dict[str, float] = {}
        embedded_telemetry = mapping.get("telemetry")
        if embedded_telemetry is not None:
            telemetry_payload.update(_normalise_telemetry_arg(embedded_telemetry))
        if telemetry is not None:
            telemetry_payload.update(_normalise_telemetry_arg(telemetry))
        return cls(
            speed=float(scalars.get("speed", 0.0)),
            memory=float(scalars.get("memory", 0.0)),
            stability=float(scalars.get("stability", 0.0)),
            gradient=gradient_payload,
            gradient_basis=gradient_basis,
            drs=float(scalars.get("drs", 0.0)),
            telemetry=telemetry_payload or None,
        )

    @classmethod
    def from_payload(
        cls,
        payload: "ZSpaceInference | ZMetrics | _Mapping[str, _Any]",
        *,
        prefer_applied: bool = True,
    ) -> "ZMetrics":
        if isinstance(payload, cls):
            return payload
        if isinstance(payload, ZSpaceInference):
            return inference_to_zmetrics(
                payload,
                prefer_applied=prefer_applied,
                include_telemetry=True,
            )
        if all(hasattr(payload, name) for name in ("speed", "memory", "stability")):
            telemetry_payload = getattr(payload, "telemetry", None)
            return cls(
                speed=float(getattr(payload, "speed")),
                memory=float(getattr(payload, "memory")),
                stability=float(getattr(payload, "stability")),
                gradient=_coerce_gradient_sequence(getattr(payload, "gradient", None)),
                gradient_basis=getattr(payload, "gradient_basis", None),
                drs=float(getattr(payload, "drs", 0.0)),
                telemetry=(
                    _normalise_telemetry_arg(telemetry_payload)
                    if telemetry_payload
                    else None
                ),
            )
        if isinstance(payload, _Mapping):
            return cls.from_mapping(payload)
        raise TypeError("payload must be mapping, ZMetrics or ZSpaceInference")


def inference_to_zmetrics(
    inference: "ZSpaceInference",
    *,
    prefer_applied: bool = True,
    include_telemetry: bool = True,
) -> ZMetrics:
    """Convert a :class:`ZSpaceInference` result into :class:`ZMetrics`.

    Args:
        inference: Inference result produced by :class:`ZSpaceInferencePipeline`
            or :func:`infer_with_partials`.
        prefer_applied: When ``True`` (default), prefer values from
            :attr:`ZSpaceInference.applied` when a metric was explicitly
            rewritten by a partial observation. Falling back to
            :attr:`ZSpaceInference.metrics` preserves the decoded baseline.

    Returns:
        A :class:`ZMetrics` instance populated with canonical speed, memory,
        stability, DRS and gradient signals extracted from the inference.
    """

    if not isinstance(inference, ZSpaceInference):
        raise TypeError("inference must be a ZSpaceInference instance")

    metrics_mapping = dict(inference.metrics)
    applied_mapping = dict(inference.applied) if inference.applied else {}

    scalars, gradient_override = _extract_zmetrics_components(
        metrics_mapping, applied_mapping if prefer_applied else {}
    )

    gradient_seq = list(float(entry) for entry in inference.gradient)
    if not gradient_seq:
        gradient_seq = gradient_override or []
    elif gradient_override is not None:
        gradient_seq = gradient_override

    gradient_payload: _Optional[_Sequence[float]]
    gradient_payload = tuple(gradient_seq) if gradient_seq else None
    telemetry_payload: dict[str, float] | None = None
    if include_telemetry and inference.telemetry is not None:
        telemetry_payload = dict(inference.telemetry.payload)

    return ZMetrics(
        speed=float(scalars.get("speed", 0.0)),
        memory=float(scalars.get("memory", 0.0)),
        stability=float(scalars.get("stability", 0.0)),
        gradient=gradient_payload,
        drs=float(scalars.get("drs", 0.0)),
        telemetry=telemetry_payload,
        gradient_basis=inference.gradient_basis,
    )


def ensure_zmetrics(
    payload: "ZSpaceInference | ZMetrics | _Mapping[str, _Any]",
    *,
    prefer_applied: bool = True,
) -> ZMetrics:
    """Normalize any supported payload into a :class:`ZMetrics` instance."""

    return ZMetrics.from_payload(payload, prefer_applied=prefer_applied)


def _clone_volume(volume: _Sequence[_Sequence[_Sequence[float]]]) -> _List[_List[_List[float]]]:
    return [[list(row) for row in slice_] for slice_ in volume]


def _coerce_slice(
    data: _Sequence[_Sequence[float]] | _Any,
    height: _Optional[int] = None,
    width: _Optional[int] = None,
) -> _List[_List[float]]:
    if hasattr(data, "tolist"):
        data = data.tolist()
    if not isinstance(data, _Sequence):
        raise TypeError("slice must be a sequence of rows")
    rows_seq = list(data)
    rows: _List[_List[float]] = []
    if height is None:
        height = len(rows_seq)
    if len(rows_seq) != height:
        raise ValueError(f"expected {height} rows, received {len(rows_seq)}")
    for row in rows_seq:
        if hasattr(row, "tolist"):
            row = row.tolist()
        if not isinstance(row, _Sequence):
            raise TypeError("slice rows must be sequences")
        values = [float(v) for v in row]
        if width is None:
            width = len(values)
        if len(values) != width:
            raise ValueError(f"expected row width {width}, received {len(values)}")
        rows.append(values)
    return rows


def _coerce_volume(
    volume: _Sequence[_Sequence[_Sequence[float]]],
    depth: int,
    height: int,
    width: int,
) -> _List[_List[_List[float]]]:
    if hasattr(volume, "tolist"):
        volume = volume.tolist()  # type: ignore[assignment]
    if len(volume) != depth:
        raise ValueError(f"expected {depth} slices, received {len(volume)}")
    slices: _List[_List[_List[float]]] = []
    for slice_data in volume:
        slices.append(_coerce_slice(slice_data, height, width))
    return slices


def _stream_metadata_to_mapping(value: _Any) -> _Any:
    if value is None:
        return None
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return to_dict()
        except Exception:
            return value
    return value


def _extract_stream_slices_and_metadata(
    payload: _Any,
) -> _Tuple[_Any, _Optional[_Dict[str, _Any]]]:
    candidate = payload

    to_streamed = getattr(candidate, "to_streamed_volume", None)
    if callable(to_streamed):
        try:
            candidate = to_streamed()
        except Exception:
            candidate = payload

    slices_method = getattr(candidate, "slices", None)
    if callable(slices_method):
        try:
            slices = slices_method()
            atlas = _stream_metadata_to_mapping(
                getattr(candidate, "atlas_frame", None)
            )
            chrono = _stream_metadata_to_mapping(
                getattr(candidate, "chrono_snapshot", None)
            )
            metadata = {"atlas_frame": atlas, "chrono_snapshot": chrono}
            return slices, metadata
        except Exception:
            pass

    to_dict = getattr(candidate, "to_dict", None)
    if callable(to_dict):
        try:
            payload_dict = to_dict()
            if isinstance(payload_dict, _Mapping) and "slices" in payload_dict:
                metadata = {
                    "atlas_frame": payload_dict.get("atlas_frame"),
                    "chrono_snapshot": payload_dict.get("chrono_snapshot"),
                }
                return payload_dict["slices"], metadata
        except Exception:
            pass

    return payload, None


def _spectral_window(name: str | None, depth: int) -> _List[float]:
    if depth <= 0:
        return []
    if name is None:
        return [1.0] * depth
    key = name.lower()
    if key == "hann":
        return [0.5 - 0.5 * _math.cos(2.0 * _math.pi * n / max(1, depth - 1)) for n in range(depth)]
    if key == "hamming":
        return [0.54 - 0.46 * _math.cos(2.0 * _math.pi * n / max(1, depth - 1)) for n in range(depth)]
    if key == "blackman":
        return [
            0.42
            - 0.5 * _math.cos(2.0 * _math.pi * n / max(1, depth - 1))
            + 0.08 * _math.cos(4.0 * _math.pi * n / max(1, depth - 1))
            for n in range(depth)
        ]
    if key == "gaussian":
        centre = 0.5 * (depth - 1)
        sigma = max(depth * 0.17, 1.0)
        return [
            _math.exp(-0.5 * ((n - centre) / sigma) ** 2)
            for n in range(depth)
        ]
    raise ValueError(f"unknown spectral window '{name}'")


def _blend_volumes(
    current: _Sequence[_Sequence[_Sequence[float]]],
    update: _Sequence[_Sequence[_Sequence[float]]],
    alpha: float,
) -> _List[_List[_List[float]]]:
    blended: _List[_List[_List[float]]] = []
    for cur_slice, upd_slice in zip(current, update):
        upd_rows = _coerce_slice(upd_slice)
        width = len(upd_rows[0]) if upd_rows else None
        cur_rows = _coerce_slice(cur_slice, len(upd_rows), width)
        rows: _List[_List[float]] = []
        for cur_row, upd_row in zip(cur_rows, upd_rows):
            rows.append([
                (1.0 - alpha) * cur_val + alpha * upd_val
                for cur_val, upd_val in zip(cur_row, upd_row)
            ])
        blended.append(rows)
    return blended


class TemporalResonanceBuffer:
    """Maintains an exponential moving average over recent Z-space volumes."""

    def __init__(self, capacity: int = 4, alpha: float = 0.2) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._history: _deque[_List[_List[_List[float]]]] = _deque(maxlen=capacity)
        self._alpha = max(1e-6, min(1.0, float(alpha)))
        self._ema: _Optional[_List[_List[_List[float]]]] = None

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def capacity(self) -> int:
        maxlen = self._history.maxlen
        return maxlen if maxlen is not None else len(self._history)

    def update(self, volume: _Sequence[_Sequence[_Sequence[float]]]) -> _List[_List[_List[float]]]:
        snapshot = _clone_volume(volume)
        self._history.append(snapshot)
        if self._ema is None:
            self._ema = snapshot
        else:
            self._ema = _blend_volumes(self._ema, snapshot, self._alpha)
        return _clone_volume(self._ema)

    def state(self) -> _Optional[_List[_List[_List[float]]]]:
        if self._ema is not None:
            return _clone_volume(self._ema)
        if self._history:
            return _clone_volume(self._history[-1])
        return None

    def history(self) -> _List[_List[_List[_List[float]]]]:
        return [_clone_volume(volume) for volume in self._history]

    def state_dict(self) -> _Dict[str, _Any]:
        return {
            "capacity": self.capacity,
            "alpha": self._alpha,
            "history": self.history(),
            "ema": _clone_volume(self._ema) if self._ema is not None else None,
        }

    def load_state_dict(self, state: _Mapping[str, _Any]) -> None:
        if not isinstance(state, _Mapping):
            raise TypeError("state must be a mapping")
        capacity = int(state.get("capacity", self.capacity) or self.capacity)
        if capacity <= 0:
            raise ValueError("state capacity must be positive")
        self._alpha = max(1e-6, min(1.0, float(state.get("alpha", self._alpha))))
        self._history = _deque(maxlen=capacity)
        history = state.get("history", [])
        if history:
            if not isinstance(history, _Sequence):
                raise TypeError("history must be a sequence of volumes")
            for volume in history:
                self._history.append(_clone_volume(volume))
        ema = state.get("ema")
        self._ema = _clone_volume(ema) if ema is not None else None


@_dataclass
class SliceProfile:
    mean: float
    std: float
    energy: float


class SpiralTorchVision:
    """Minimal Python orchestrator for SpiralTorchVision pipelines."""

    def __init__(
        self,
        depth: int,
        height: int,
        width: int,
        *,
        alpha: float = 0.2,
        window: str | None = "hann",
        temporal: int = 4,
    ) -> None:
        if depth <= 0 or height <= 0 or width <= 0:
            raise ValueError("depth, height, and width must be positive")
        self.depth = depth
        self.height = height
        self.width = width
        self._alpha = max(1e-6, min(1.0, float(alpha)))
        self._window_name = window
        self._window = _spectral_window(window, depth)
        self._buffer_capacity = max(1, int(temporal))
        self._volume: _List[_List[_List[float]]] = [
            [[0.0 for _ in range(width)] for _ in range(height)]
            for _ in range(depth)
        ]
        self._buffer = TemporalResonanceBuffer(capacity=self._buffer_capacity, alpha=self._alpha)
        self._last_stream_metadata: _Optional[_Dict[str, _Any]] = None

    @property
    def volume(self) -> _List[_List[_List[float]]]:
        return _clone_volume(self._volume)

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def temporal_capacity(self) -> int:
        return self._buffer_capacity

    @property
    def temporal_state(self) -> _Optional[_List[_List[_List[float]]]]:
        return self._buffer.state()

    @property
    def window(self) -> _List[float]:
        return list(self._window)

    @property
    def last_stream_metadata(self) -> _Optional[_Dict[str, _Any]]:
        if self._last_stream_metadata is None:
            return None
        return dict(self._last_stream_metadata)

    def reset(self) -> None:
        for slice_ in self._volume:
            for row in slice_:
                for idx in range(len(row)):
                    row[idx] = 0.0
        self._buffer = TemporalResonanceBuffer(capacity=self._buffer_capacity, alpha=self._alpha)
        self._last_stream_metadata = None

    def update_window(self, window: str | _Sequence[float] | None) -> None:
        if window is None or isinstance(window, str):
            self._window_name = window
            self._window = _spectral_window(window, self.depth)
            if not self._window:
                self._window = [1.0] * self.depth
            return
        values = [float(v) for v in window]
        if values and len(values) != self.depth:
            raise ValueError(
                f"expected window with {self.depth} coefficients, received {len(values)}"
            )
        if not values:
            values = [1.0] * self.depth
        self._window_name = None
        self._window = values

    def accumulate(self, volume: _Any, weight: float = 1.0) -> None:
        volume, metadata = _extract_stream_slices_and_metadata(volume)
        if metadata is not None:
            self._last_stream_metadata = metadata
        if hasattr(volume, "tolist"):
            volume = volume.tolist()
        if len(volume) != self.depth:
            raise ValueError(f"expected {self.depth} slices, received {len(volume)}")
        weight = float(weight)
        if weight < 0.0:
            raise ValueError("weight must be non-negative")
        # A zero weight should skip the EMA update entirely instead of reusing self._alpha.
        alpha = 0.0 if weight <= 0.0 else self._alpha * weight
        for idx, slice_data in enumerate(volume):
            rows = _coerce_slice(slice_data, self.height, self.width)
            for r_idx, row in enumerate(rows):
                target_row = self._volume[idx][r_idx]
                for c_idx, value in enumerate(row):
                    target_row[c_idx] = (1.0 - alpha) * target_row[c_idx] + alpha * value
        self._buffer.update(self._volume)

    def accumulate_slices(self, slices: _Sequence[_Sequence[_Sequence[float]]]) -> None:
        self.accumulate(slices)

    def accumulate_sequence(
        self,
        frames: _Iterable[_Sequence[_Sequence[_Sequence[float]]]],
        weights: _Optional[_Sequence[float]] = None,
    ) -> None:
        if weights is None:
            for frame in frames:
                self.accumulate(frame)
            return
        for frame, weight in zip(frames, weights):
            self.accumulate(frame, weight)

    def project(self, *, normalise: bool = True) -> _List[_List[float]]:
        window = self._window or [1.0] * self.depth
        if not window:
            window = [1.0] * self.depth
        total: _List[_List[float]] = [[0.0 for _ in range(self.width)] for _ in range(self.height)]
        weight_sum = 0.0
        for coeff, slice_ in zip(window, self._volume):
            if coeff == 0.0:
                continue
            weight_sum += coeff
            for r_idx, row in enumerate(slice_):
                target = total[r_idx]
                for c_idx, value in enumerate(row):
                    target[c_idx] += coeff * value
        if normalise and weight_sum:
            inv = 1.0 / weight_sum
            for row in total:
                for idx in range(len(row)):
                    row[idx] *= inv
        return total

    def volume_energy(self) -> float:
        acc = 0.0
        for slice_ in self._volume:
            for row in slice_:
                for value in row:
                    acc += value * value
        return acc

    def slice_profile(self) -> _List[SliceProfile]:
        profiles: _List[SliceProfile] = []
        for slice_ in self._volume:
            flat = [value for row in slice_ for value in row]
            if not flat:
                profiles.append(SliceProfile(0.0, 0.0, 0.0))
                continue
            mean = sum(flat) / len(flat)
            var = sum((value - mean) ** 2 for value in flat) / len(flat)
            energy = sum(value * value for value in flat) / len(flat)
            profiles.append(SliceProfile(mean, _math.sqrt(var), energy))
        return profiles

    def snapshot(self) -> _Dict[str, _Any]:
        return {
            "volume": self.volume,
            "profiles": self.slice_profile(),
            "energy": self.volume_energy(),
            "temporal": self._buffer.state(),
            "stream_metadata": self.last_stream_metadata,
        }

    def state_dict(self) -> _Dict[str, _Any]:
        return {
            "depth": self.depth,
            "height": self.height,
            "width": self.width,
            "alpha": self._alpha,
            "window": list(self._window),
            "window_name": self._window_name,
            "buffer": self._buffer.state_dict(),
            "volume": self.volume,
            "stream_metadata": self.last_stream_metadata,
        }

    def load_state_dict(self, state: _Mapping[str, _Any], *, strict: bool = True) -> None:
        if not isinstance(state, _Mapping):
            raise TypeError("state must be a mapping")
        depth = int(state.get("depth", self.depth))
        height = int(state.get("height", self.height))
        width = int(state.get("width", self.width))
        if strict and (depth != self.depth or height != self.height or width != self.width):
            raise ValueError("state dimensions do not match the vision volume")
        alpha = float(state.get("alpha", self._alpha))
        self.depth = depth
        self.height = height
        self.width = width
        self._alpha = max(1e-6, min(1.0, alpha))
        buffer_state = state.get("buffer")
        capacity = self._buffer_capacity
        if isinstance(buffer_state, _Mapping):
            capacity = int(buffer_state.get("capacity", capacity) or capacity)
        if capacity <= 0:
            capacity = self._buffer_capacity
        if capacity != self._buffer_capacity:
            self._buffer_capacity = capacity
            self._buffer = TemporalResonanceBuffer(capacity=capacity, alpha=self._alpha)
        if isinstance(buffer_state, _Mapping):
            self._buffer.load_state_dict(buffer_state)
        else:
            self._buffer._alpha = self._alpha  # keep alpha in sync when no buffer state is supplied
        window_name = state.get("window_name")
        window_values = state.get("window")
        if window_name is not None:
            self.update_window(window_name)
        elif isinstance(window_values, _Sequence):
            self.update_window(list(window_values))
        volume_data = state.get("volume")
        if volume_data is not None:
            coerced = _coerce_volume(volume_data, self.depth, self.height, self.width)
            self._volume = coerced
        temporal_state = state.get("temporal")
        if temporal_state is not None:
            current = self._buffer.state_dict()
            current["ema"] = temporal_state
            self._buffer.load_state_dict(current)
        stream_metadata = state.get("stream_metadata")
        if isinstance(stream_metadata, _Mapping):
            self._last_stream_metadata = dict(stream_metadata)
        else:
            self._last_stream_metadata = None


class ZSpaceTrainer:
    """Rust-backed transactional Adam controller operating on a Z vector."""

    def __init__(
        self,
        z_dim: int = 4,
        *,
        alpha: float = 0.35,
        lam_speed: float = 0.5,
        lam_mem: float = 0.3,
        lam_stab: float = 0.2,
        lam_frac: float = 0.1,
        lam_drs: float = 0.0,
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        topos_control_gain: float = 0.0,
        gradient_projection: str = "tile_or_truncate",
    ) -> None:
        self._optimizer_lock = _threading.RLock()
        config = {
            "dimension": z_dim,
            "fractional_order": alpha,
            "weights": {
                "speed": lam_speed,
                "memory": lam_mem,
                "stability": lam_stab,
                "fractional": lam_frac,
                "drift_response": lam_drs,
            },
            "learning_rate": lr,
            "first_moment_decay": beta1,
            "second_moment_decay": beta2,
            "epsilon": eps,
            "topos_control_gain": topos_control_gain,
            "gradient_projection": gradient_projection,
        }
        checkpoint = zspace_meta_optimizer_init(config)
        self._last_inference: ZSpaceInference | None = None
        self._last_telemetry: dict[str, float] = {}
        self._last_topos_control: dict[str, float] = {}
        self._last_optimizer_report: dict[str, _Any] | None = None
        self._apply_native_checkpoint(checkpoint)

    def _apply_native_checkpoint(self, checkpoint: _Mapping[str, _Any]) -> None:
        with self._optimizer_lock:
            config = dict(checkpoint["config"])
            state = dict(checkpoint["state"])
            weights = dict(config["weights"])
            vectors = {
                attribute: [float(value) for value in state[field]]
                for attribute, field in (
                    ("_z", "z"),
                    ("_m", "first_moment"),
                    ("_v", "second_moment"),
                )
            }
            step = int(state["step"])
            fractional_order = float(config["fractional_order"])
            objective_weights = (
                float(weights["speed"]),
                float(weights["memory"]),
                float(weights["stability"]),
                float(weights["fractional"]),
                float(weights["drift_response"]),
            )
            learning_rate = float(config["learning_rate"])
            first_moment_decay = float(config["first_moment_decay"])
            second_moment_decay = float(config["second_moment_decay"])
            epsilon = float(config["epsilon"])
            topos_control_gain = float(config["topos_control_gain"])
            gradient_projection = str(config["gradient_projection"])

            self._optimizer_config = config
            for attribute, values in vectors.items():
                current = getattr(self, attribute, None)
                if isinstance(current, list):
                    current[:] = values
                else:
                    setattr(self, attribute, values)
            self._t = step
            self._alpha = fractional_order
            self._lam = objective_weights
            self._lr = learning_rate
            self._beta1 = first_moment_decay
            self._beta2 = second_moment_decay
            self._eps = epsilon
            self._topos_control_gain = topos_control_gain
            self._gradient_projection = gradient_projection

    def _native_state(self) -> dict[str, _Any]:
        with self._optimizer_lock:
            return {
                "z": list(self._z),
                "first_moment": list(self._m),
                "second_moment": list(self._v),
                "step": self._t,
            }

    @property
    def state(self) -> _List[float]:
        with self._optimizer_lock:
            return list(self._z)

    @property
    def last_inference(self) -> ZSpaceInference | None:
        with self._optimizer_lock:
            return self._last_inference

    @property
    def last_telemetry(self) -> _Mapping[str, float]:
        with self._optimizer_lock:
            return dict(self._last_telemetry)

    @property
    def last_topos_control(self) -> _Mapping[str, float]:
        with self._optimizer_lock:
            return dict(self._last_topos_control)

    @property
    def last_optimizer_report(self) -> _Mapping[str, _Any] | None:
        with self._optimizer_lock:
            if self._last_optimizer_report is None:
                return None
            return _json.loads(_json.dumps(self._last_optimizer_report))

    def reset(self) -> None:
        with self._optimizer_lock:
            checkpoint = zspace_meta_optimizer_init(self._optimizer_config)
            self._apply_native_checkpoint(checkpoint)
            self._last_inference = None
            self._last_telemetry = {}
            self._last_topos_control = {}
            self._last_optimizer_report = None

    def state_dict(self) -> _Dict[str, _Any]:
        with self._optimizer_lock:
            return {
                "contract_version": ZSPACE_META_OPTIMIZER_CONTRACT_VERSION,
                "z": list(self._z),
                "moment": list(self._m),
                "velocity": list(self._v),
                "step": self._t,
                "hyperparams": {
                    "alpha": self._alpha,
                    "lambda": self._lam,
                    "lr": self._lr,
                    "beta1": self._beta1,
                    "beta2": self._beta2,
                    "eps": self._eps,
                    "topos_control_gain": self._topos_control_gain,
                    "gradient_projection": self._gradient_projection,
                },
                "last_telemetry": dict(self._last_telemetry),
            }

    def load_state_dict(self, state: _Mapping[str, _Any], *, strict: bool = True) -> None:
        with self._optimizer_lock:
            self._load_optimizer_state_dict_unlocked(state, strict=strict)

    def _load_optimizer_state_dict_unlocked(
        self, state: _Mapping[str, _Any], *, strict: bool
    ) -> None:
        if not isinstance(state, _Mapping):
            raise TypeError("state must be a mapping")
        contract_version = state.get("contract_version")
        if (
            contract_version is not None
            and contract_version != ZSPACE_META_OPTIMIZER_CONTRACT_VERSION
        ):
            raise ValueError(
                "unsupported Z-space meta-optimizer checkpoint contract: "
                f"{contract_version!r}"
            )
        z = state.get("z")
        moment = state.get("moment", state.get("first_moment"))
        velocity = state.get("velocity", state.get("second_moment"))
        if z is None or moment is None or velocity is None:
            if strict:
                missing = [
                    key
                    for key, value in (("z", z), ("moment", moment), ("velocity", velocity))
                    if value is None
                ]
                raise KeyError(f"missing keys in state: {missing}")
            if z is None:
                z = self._z
            if moment is None:
                moment = self._m
            if velocity is None:
                velocity = self._v

        config = dict(self._optimizer_config)
        config["weights"] = dict(config["weights"])
        hyper = state.get("hyperparams")
        if isinstance(hyper, _Mapping):
            config["fractional_order"] = hyper.get("alpha", config["fractional_order"])
            lam = hyper.get("lambda")
            if isinstance(lam, _Sequence) and len(lam) == 5:
                config["weights"] = {
                    "speed": lam[0],
                    "memory": lam[1],
                    "stability": lam[2],
                    "fractional": lam[3],
                    "drift_response": lam[4],
                }
            config["learning_rate"] = hyper.get("lr", config["learning_rate"])
            config["first_moment_decay"] = hyper.get(
                "beta1", config["first_moment_decay"]
            )
            config["second_moment_decay"] = hyper.get(
                "beta2", config["second_moment_decay"]
            )
            config["epsilon"] = hyper.get("eps", config["epsilon"])
            config["topos_control_gain"] = hyper.get(
                "topos_control_gain", config["topos_control_gain"]
            )
            config["gradient_projection"] = hyper.get(
                "gradient_projection", config["gradient_projection"]
            )

        telemetry = state.get("last_telemetry")
        next_telemetry = dict(self._last_telemetry)
        if isinstance(telemetry, _Mapping):
            next_telemetry = _normalise_telemetry_arg(telemetry)
        checkpoint = zspace_meta_optimizer_restore(
            config=config,
            state={
                "z": z,
                "first_moment": moment,
                "second_moment": velocity,
                "step": state.get("step", self._t),
            },
            strict=strict,
        )
        self._apply_native_checkpoint(checkpoint)
        self._last_telemetry = next_telemetry
        self._last_topos_control = self._extract_topos_control(next_telemetry)
        self._last_optimizer_report = None

    def _extract_topos_control(self, telemetry: _Mapping[str, float]) -> dict[str, float]:
        prefix = "topos."
        return {
            key[len(prefix):]: float(value)
            for key, value in telemetry.items()
            if key.startswith(prefix)
        }

    def step_batch(
        self,
        metrics: _Iterable[_Mapping[str, _Any] | ZMetrics | ZSpaceInference],
    ) -> _List[float]:
        return [self.step(sample) for sample in metrics]

    def step(
        self,
        metrics: _Mapping[str, _Any] | ZMetrics | "ZSpaceInference",
        *,
        prefer_applied: bool = True,
    ) -> float:
        with self._optimizer_lock:
            return self._step_unlocked(metrics, prefer_applied=prefer_applied)

    def _step_unlocked(
        self,
        metrics: _Mapping[str, _Any] | ZMetrics | "ZSpaceInference",
        *,
        prefer_applied: bool,
    ) -> float:
        candidate_inference = metrics if isinstance(metrics, ZSpaceInference) else None
        normalized = ZMetrics.from_payload(metrics, prefer_applied=prefer_applied)
        telemetry = (
            _normalise_telemetry_arg(normalized.telemetry)
            if normalized.telemetry
            else {}
        )
        gradient = _coerce_gradient_sequence(normalized.gradient) or []
        if gradient and normalized.gradient_basis not in (
            None,
            ZSPACE_POSTERIOR_LATENT_GRADIENT_BASIS,
        ):
            raise ValueError(
                "ZSpaceTrainer only accepts latent-coordinate gradients; "
                f"received basis {normalized.gradient_basis!r}"
            )
        if not gradient and normalized.gradient_basis is not None:
            raise ValueError("gradient_basis requires a non-empty gradient")
        if (
            gradient
            and normalized.gradient_basis
            == ZSPACE_POSTERIOR_LATENT_GRADIENT_BASIS
            and len(gradient) != len(self._z)
        ):
            raise ValueError(
                "latent-coordinate gradient dimension must match Z state: "
                f"expected {len(self._z)}, received {len(gradient)}"
            )
        report = zspace_meta_optimizer_step(
            config=self._optimizer_config,
            state=self._native_state(),
            observation={
                "speed": normalized.speed,
                "memory": normalized.memory,
                "stability": normalized.stability,
                "drift_response": normalized.drs,
                "gradient": gradient,
                "telemetry": telemetry,
            },
        )
        self._apply_native_checkpoint(
            {"config": report["config"], "state": report["state_after"]}
        )
        self._last_optimizer_report = report
        self._last_telemetry = telemetry
        self._last_topos_control = self._extract_topos_control(telemetry)
        if candidate_inference is not None:
            self._last_inference = candidate_inference
        return float(report["objective"]["objective_before"])

    def infer_partial(
        self,
        partial: _Mapping[str, _Any] | ZSpacePartialBundle | None,
        *,
        alpha: float | None = None,
        smoothing: float = 0.35,
        gradient_basis: str | None = None,
        telemetry: _Mapping[str, _Any] | ZSpaceTelemetryFrame | None = None,
    ) -> ZSpaceInference:
        with self._optimizer_lock:
            return self._infer_partial_unlocked(
                partial,
                alpha=alpha,
                smoothing=smoothing,
                gradient_basis=gradient_basis,
                telemetry=telemetry,
            )

    def _infer_partial_unlocked(
        self,
        partial: _Mapping[str, _Any] | ZSpacePartialBundle | None,
        *,
        alpha: float | None,
        smoothing: float,
        gradient_basis: str | None,
        telemetry: _Mapping[str, _Any] | ZSpaceTelemetryFrame | None,
    ) -> ZSpaceInference:
        if alpha is None:
            alpha = self._alpha

        partial_mapping = partial
        if isinstance(partial, ZSpacePartialBundle):
            partial_mapping = partial.metrics
            if gradient_basis is None:
                gradient_basis = partial.gradient_basis
            if telemetry is None:
                telemetry = partial.telemetry_payload()

        inference = infer_from_partial(
            self.state,
            partial_mapping,
            alpha=float(alpha),
            smoothing=float(smoothing),
            gradient_basis=gradient_basis,
            telemetry=telemetry,
        )
        self._last_inference = inference
        return inference

    def step_partial(
        self,
        partial: _Mapping[str, _Any] | ZSpacePartialBundle | None,
        *,
        alpha: float | None = None,
        smoothing: float = 0.35,
        gradient_basis: str | None = None,
        telemetry: _Mapping[str, _Any] | ZSpaceTelemetryFrame | None = None,
        prefer_applied: bool = True,
    ) -> float:
        with self._optimizer_lock:
            previous_inference = self._last_inference
            inference = self._infer_partial_unlocked(
                partial,
                alpha=alpha,
                smoothing=smoothing,
                gradient_basis=gradient_basis,
                telemetry=telemetry,
            )
            try:
                return self._step_unlocked(
                    inference, prefer_applied=prefer_applied
                )
            except Exception:
                self._last_inference = previous_inference
                raise


def step_many(
    trainer: ZSpaceTrainer,
    samples: _Iterable[_Mapping[str, _Any] | ZMetrics | ZSpaceInference],
) -> _List[float]:
    for metrics in samples:
        trainer.step(metrics)
    return trainer.state


def stream_zspace_training(
    trainer: ZSpaceTrainer,
    samples: _Iterable[_Mapping[str, _Any] | ZMetrics | ZSpaceInference],
    *,
    on_step: _Optional[_Callable[[int, _List[float], float], None]] = None,
) -> _List[float]:
    losses: _List[float] = []
    for index, metrics in enumerate(samples):
        loss = trainer.step(metrics)
        losses.append(loss)
        if on_step is not None:
            on_step(index, trainer.state, loss)
    return losses


def _matrix_summary(matrix: _Sequence[_Sequence[float]]) -> _Dict[str, float]:
    flat = [float(value) for row in matrix for value in row]
    if not flat:
        return {"l1": 0.0, "l2": 0.0, "linf": 0.0, "mean": 0.0}
    l1 = sum(abs(value) for value in flat)
    l2 = _math.sqrt(sum(value * value for value in flat))
    linf = max(abs(value) for value in flat)
    mean = sum(flat) / len(flat)
    return {"l1": l1, "l2": l2, "linf": linf, "mean": mean}


def _coerce_matrix(matrix: _Any, height: int, width: int) -> _List[_List[float]]:
    rows = _coerce_slice(matrix, height, width)
    return rows


def _profile_field(profile: _Any, key: str, default: float = 0.0) -> float:
    if isinstance(profile, _Mapping):
        value = profile.get(key, default)
    else:
        value = getattr(profile, key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _default_vision_training_metrics(
    vision: SpiralTorchVision,
    snapshot: _Mapping[str, _Any],
) -> ZMetrics:
    profiles_obj = snapshot.get("profiles", [])
    profiles = list(profiles_obj) if isinstance(profiles_obj, _SequenceABC) else []
    if profiles:
        profile_energy = sum(_profile_field(profile, "energy") for profile in profiles) / len(profiles)
        profile_std = sum(_profile_field(profile, "std") for profile in profiles) / len(profiles)
    else:
        profile_energy = 0.0
        profile_std = 0.0

    projection = vision.project(normalise=True)
    projection_summary = _matrix_summary(projection)
    gradient = list(projection[0]) if projection else [0.0]
    if not gradient:
        gradient = [0.0]

    return ZMetrics(
        speed=float(snapshot.get("energy", 0.0)),
        memory=float(profile_energy),
        stability=float(profile_std),
        gradient=gradient,
        drs=float(projection_summary["linf"]),
    )


def _resolve_stream_aggregator(
    vision: SpiralTorchVision,
    aggregator: _Any = None,
) -> _Any:
    if aggregator is not None:
        return aggregator

    factory = globals().get("ZSpaceStreamFrameAggregator")
    if not isinstance(factory, type):
        return None

    max_depth = int(getattr(vision, "depth", 0) or 0)
    if max_depth > 0:
        try:
            return factory(max_depth=max_depth)
        except TypeError:
            pass
        except Exception:
            return None
    try:
        return factory()
    except Exception:
        return None


def _extract_stream_payload(aggregator: _Any) -> _Any:
    for method_name in ("to_streamed_volume", "as_frame"):
        method = getattr(aggregator, method_name, None)
        if not callable(method):
            continue
        try:
            payload = method()
        except Exception:
            continue
        if payload is not None:
            return payload
    return None


def vision_online_step(
    vision: SpiralTorchVision,
    payload: _Any,
    *,
    aggregator: _Any = None,
    trainer: ZSpaceTrainer | None = None,
    weight: float = 1.0,
    metrics_builder: _Optional[_Callable[[SpiralTorchVision, _Mapping[str, _Any]], _Mapping[str, _Any] | ZMetrics]] = None,
    step_index: int | None = None,
) -> _Dict[str, _Any]:
    if aggregator is not None:
        extend = getattr(aggregator, "extend", None)
        if not callable(extend):
            raise TypeError("aggregator must provide extend(...)")
        extend(payload)
        payload = _extract_stream_payload(aggregator)
        if payload is None:
            return {
                "applied": False,
                "frame_index": int(step_index) if step_index is not None else None,
                "loss": None,
                "z_state": list(trainer.state) if trainer is not None else None,
                "snapshot": None,
            }

    vision.accumulate(payload, weight=weight)
    snapshot = vision.snapshot()

    loss: float | None = None
    if trainer is not None:
        builder = metrics_builder or _default_vision_training_metrics
        metric_payload = builder(vision, snapshot)
        loss = float(trainer.step(metric_payload))

    return {
        "applied": True,
        "frame_index": int(step_index) if step_index is not None else None,
        "energy": float(snapshot.get("energy", 0.0)),
        "loss": loss,
        "z_state": list(trainer.state) if trainer is not None else None,
        "stream_metadata": snapshot.get("stream_metadata"),
        "snapshot": snapshot,
    }


def stream_vision_training(
    vision: SpiralTorchVision,
    frames: _Iterable[_Any],
    *,
    aggregator: _Any = None,
    trainer: ZSpaceTrainer | None = None,
    weight: float = 1.0,
    flush_every: int = 1,
    keep_depth: int | None = None,
    metrics_builder: _Optional[_Callable[[SpiralTorchVision, _Mapping[str, _Any]], _Mapping[str, _Any] | ZMetrics]] = None,
    on_step: _Optional[_Callable[[int, _Dict[str, _Any]], None]] = None,
    final_flush: bool = True,
) -> _List[_Dict[str, _Any]]:
    flush_every = int(flush_every)
    if flush_every <= 0:
        raise ValueError("flush_every must be positive")
    if keep_depth is not None and int(keep_depth) <= 0:
        raise ValueError("keep_depth must be positive when provided")

    active_aggregator = _resolve_stream_aggregator(vision, aggregator)
    prune = getattr(active_aggregator, "prune_oldest", None) if active_aggregator is not None else None
    can_extend = callable(getattr(active_aggregator, "extend", None))

    updates: _List[_Dict[str, _Any]] = []
    pending = 0
    last_frame_index = -1

    def _append_update(frame_index: int, aggregated_frames: int, payload: _Any) -> None:
        record = vision_online_step(
            vision,
            payload,
            trainer=trainer,
            weight=weight,
            metrics_builder=metrics_builder,
            step_index=frame_index,
        )
        if not bool(record.get("applied", False)):
            return
        record["update_index"] = len(updates)
        record["aggregated_frames"] = int(aggregated_frames)
        updates.append(record)
        if on_step is not None:
            on_step(int(record["update_index"]), record)

    for frame_index, frame in enumerate(frames):
        last_frame_index = frame_index
        if active_aggregator is None or not can_extend:
            _append_update(frame_index, 1, frame)
            continue

        try:
            active_aggregator.extend(frame)
        except Exception:
            _append_update(frame_index, 1, frame)
            continue
        pending += 1

        if keep_depth is not None and callable(prune):
            prune(int(keep_depth))

        if pending < flush_every:
            continue

        payload = _extract_stream_payload(active_aggregator)
        frame_count = pending
        pending = 0
        if payload is not None:
            _append_update(frame_index, frame_count, payload)

    if active_aggregator is not None and can_extend and final_flush and pending > 0:
        payload = _extract_stream_payload(active_aggregator)
        if payload is not None:
            flush_index = last_frame_index if last_frame_index >= 0 else 0
            _append_update(flush_index, pending, payload)

    return updates


class _ForwardingModule(_types.ModuleType):
    """Module stub that forwards attribute lookups to the Rust backend."""

    def __init__(self, name: str, doc: str, key: str) -> None:
        super().__init__(name, doc)
        self.__dict__["_forward_key"] = key

    @property
    def _forward_key(self) -> str:
        return self.__dict__["_forward_key"]

    def __getattr__(self, attr: str) -> _Any:
        if attr.startswith("_"):
            raise AttributeError(f"module '{self.__name__}' has no attribute '{attr}'")

        if self._forward_key == "nn" and attr == "ModuleTrainer":
            # The root trainer owns a linear model and is not a fallback
            # for a missing network trainer, even in a CPU-only build.
            trainer = _resolve_rs_attr("nn.ModuleTrainer")
            if trainer is None:
                raise AttributeError(
                    "spiraltorch.nn.ModuleTrainer requires the native nn feature; "
                    "use spiraltorch.LinearTrainer for the built-in linear model"
                )
            setattr(self, attr, trainer)
            _register_module_export(self, attr)
            return trainer

        # Prefer the backing Rust submodule when available; otherwise fall back
        # to already-exposed globals so top-level mirrors stay consistent.
        if attr in globals():
            scoped = _resolve_rs_attr(f"{self._forward_key}.{attr}")
            if scoped is not None:
                setattr(self, attr, scoped)
                _register_module_export(self, attr)
                return scoped
            value = globals()[attr]
            setattr(self, attr, value)
            _register_module_export(self, attr)
            return value

        hints = _FORWARDING_HINTS.get(self._forward_key, {})
        candidates: list[str] = []
        aliases = hints.get(attr)
        if aliases:
            candidates.extend(aliases)

        namespace_parts = self._forward_key.split(".")
        suffix = namespace_parts[-1]
        flat_suffix = "_".join(namespace_parts)
        candidates.extend(
            [
                f"{self._forward_key}.{attr}",
                attr,
                f"{suffix}_{attr}",
                f"{suffix}_{attr.lower()}",
                f"{flat_suffix}_{attr}",
                f"{flat_suffix}_{attr.lower()}",
            ]
        )

        for candidate in dict.fromkeys(candidates):
            value = _resolve_rs_attr(candidate)
            if value is not None:
                setattr(self, attr, value)
                _register_module_export(self, attr)
                return value

        raise AttributeError(f"module '{self.__name__}' has no attribute '{attr}'")

    def __dir__(self) -> list[str]:
        exported = set(getattr(self, "__all__", ()))
        exported.update(super().__dir__())
        hints = _FORWARDING_HINTS.get(self._forward_key, {})
        if hints:
            for public_name, aliases in hints.items():
                candidates: list[str] = [
                    f"{self._forward_key}.{public_name}",
                    public_name,
                ]
                candidates.extend(aliases)
                for candidate in dict.fromkeys(candidates):
                    if _resolve_rs_attr(candidate) is not None:
                        exported.add(public_name)
                        break

        backing = _resolve_rs_attr(self._forward_key)
        if backing is not None:
            for name in dir(backing):
                if name.startswith("_"):
                    continue
                exported.add(_RENAMED_EXPORTS.get(name, name))
        suffix = self._forward_key.split(".")[-1] + "_"
        flat_suffix = "_".join(self._forward_key.split(".")) + "_"
        if _rs is not None:
            for name in dir(_rs):
                trimmed = None
                if name.startswith(suffix):
                    trimmed = name[len(suffix):]
                elif name.startswith(flat_suffix):
                    trimmed = name[len(flat_suffix):]
                if not trimmed:
                    continue
                trimmed = _RENAMED_EXPORTS.get(trimmed, trimmed)
                exported.add(trimmed)
        return sorted(exported)


def _register_module_export(module: _types.ModuleType, name: str) -> None:
    exported = set(getattr(module, "__all__", ()))
    exported.add(name)
    module.__all__ = sorted(exported)


def _ensure_submodule(name: str, doc: str = "") -> _types.ModuleType:
    """Return or create a synthetic child module without touching the native core."""

    parts = name.split(".")
    fq = __name__
    parent: _types.ModuleType = sys.modules[__name__]
    for idx, part in enumerate(parts):
        fq = f"{fq}.{part}"
        module = sys.modules.get(fq)
        final = idx == len(parts) - 1
        doc_for_part = doc if final else ""
        if module is None:
            key = ".".join(parts[: idx + 1])
            module = _ForwardingModule(fq, doc_for_part, key)
            sys.modules[fq] = module
        elif doc_for_part and not getattr(module, "__doc__", None):
            module.__doc__ = doc_for_part

        setattr(parent, part, module)
        if idx == 0:
            globals()[part] = module
        parent = module
    return parent


def _expose_from_rs(name: str, *aliases: str) -> None:
    if name in globals():
        return
    for candidate in (name, *aliases):
        value = _resolve_rs_attr(candidate)
        if value is not None:
            globals()[name] = value
            return


def _mirror_into_module(
    name: str,
    members: _Iterable[str] | _Mapping[str, _Iterable[str]],
    *,
    reexport: bool = True,
) -> _types.ModuleType:
    module = _ensure_submodule(name)
    exported: set[str] = set(getattr(module, "__all__", ()))
    items: _Iterable[tuple[str, _Iterable[str]]] \
        = members.items() if isinstance(members, _Mapping) else ((m, ()) for m in members)
    for member, aliases in items:
        value = None
        if reexport:
            _expose_from_rs(member, *aliases)
            value = globals().get(member)
        else:
            if member in globals():
                value = globals()[member]
            if value is None:
                for candidate in (member, *aliases):
                    value = _safe_getattr(_rs, candidate, None)
                    if value is not None:
                        break
        if value is None:
            continue
        if reexport:
            globals()[member] = value
        setattr(module, member, value)
        exported.add(member)
    if exported:
        module.__all__ = sorted(exported)
    return module


def _sparse_ft_mapping(summary: _Any) -> _Mapping[str, _Any]:
    if isinstance(summary, _Mapping):
        return summary
    if hasattr(summary, "items"):
        return dict(summary.items())
    raise TypeError("sparse FT summary must be a mapping")


def _sparse_ft_numeric(
    summary: _Mapping[str, _Any],
    key: str,
    default: float = 0.0,
) -> float:
    value = summary.get(key, default)
    if value is None:
        return float(default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"sparse FT summary {key} is not numeric")
    return float(value)


def _sparse_ft_bool(
    summary: _Mapping[str, _Any],
    key: str,
    default: bool = False,
) -> bool:
    value = summary.get(key, default)
    if isinstance(value, bool):
        return value
    return bool(value)


def _sparse_ft_any_changed(
    current: _Mapping[str, _Any],
    baseline: _Mapping[str, _Any],
    keys: _Iterable[str],
) -> bool:
    for key in keys:
        current_has = key in current
        baseline_has = key in baseline
        if current_has != baseline_has:
            return True
        if current_has and current.get(key) != baseline.get(key):
            return True
    return False


def compare_sparse_finetune_summaries(
    current: _Mapping[str, _Any],
    baseline: _Mapping[str, _Any],
    *,
    max_target_loss_regression: float | None = None,
    max_retention_loss_regression: float | None = None,
    require_status_match: bool = False,
    require_accepted_match: bool = False,
    require_guard_match: bool = False,
    require_movement_tolerance_match: bool = False,
    require_resume_match: bool = False,
    **_extra: _Any,
) -> dict[str, _Any]:
    """Compare sparse FT summaries without requiring the compiled nn module."""

    current_summary = _sparse_ft_mapping(current)
    baseline_summary = _sparse_ft_mapping(baseline)
    current_target = _sparse_ft_numeric(
        current_summary,
        "target_loss_delta",
    )
    baseline_target = _sparse_ft_numeric(
        baseline_summary,
        "target_loss_delta",
    )
    current_retention = _sparse_ft_numeric(
        current_summary,
        "retention_loss_delta",
    )
    baseline_retention = _sparse_ft_numeric(
        baseline_summary,
        "retention_loss_delta",
    )
    target_loss_regression = max(0.0, baseline_target - current_target)
    retention_loss_regression = max(0.0, current_retention - baseline_retention)
    current_status = current_summary.get("status")
    baseline_status = baseline_summary.get("status")
    status_changed = current_status != baseline_status
    accepted_changed = _sparse_ft_bool(
        current_summary,
        "accepted",
    ) != _sparse_ft_bool(baseline_summary, "accepted")
    guard_changed = _sparse_ft_any_changed(
        current_summary,
        baseline_summary,
        (
            "target_min_loss_delta",
            "target_min_loss_delta_policy",
            "retention_max_loss_increase",
            "retention_max_accuracy_drop",
            "retention_max_perplexity_increase",
        ),
    )
    movement_tolerance_changed = _sparse_ft_any_changed(
        current_summary,
        baseline_summary,
        ("movement_tolerance",),
    )
    resume_changed = _sparse_ft_any_changed(
        current_summary,
        baseline_summary,
        (
            "resume_hash",
            "resume_trainer_hash",
            "resume_parameter_training_hash",
        ),
    )
    passed = True
    if max_target_loss_regression is not None:
        passed = passed and target_loss_regression <= max_target_loss_regression
    if max_retention_loss_regression is not None:
        passed = passed and retention_loss_regression <= max_retention_loss_regression
    if require_status_match:
        passed = passed and not status_changed
    if require_accepted_match:
        passed = passed and not accepted_changed
    if require_guard_match:
        passed = passed and not guard_changed
    if require_movement_tolerance_match:
        passed = passed and not movement_tolerance_changed
    if require_resume_match:
        passed = passed and not resume_changed
    return {
        "passed": bool(passed),
        "baseline_status": baseline_status,
        "current_status": current_status,
        "status_changed": status_changed,
        "accepted_changed": accepted_changed,
        "guard_changed": guard_changed,
        "movement_tolerance_changed": movement_tolerance_changed,
        "resume_changed": resume_changed,
        "baseline_target_loss_delta": baseline_target,
        "current_target_loss_delta": current_target,
        "target_loss_regression": target_loss_regression,
        "baseline_retention_loss_delta": baseline_retention,
        "current_retention_loss_delta": current_retention,
        "retention_loss_regression": retention_loss_regression,
    }


class _PluginRecorder:
    _subscribe = None
    _unsubscribe = None
    _subscribe_many = None
    _unsubscribe_many = None

    def __init__(
        self,
        path: _Any,
        event_types: str | _Iterable[str] = "*",
        *,
        mode: str = "a",
        flush: bool = True,
    ) -> None:
        if self._subscribe is None or self._unsubscribe is None:
            raise RuntimeError("plugin core is not available in this build")
        if "b" in mode:
            raise ValueError("mode must be text (no 'b')")

        if isinstance(event_types, str):
            types = [event_types]
        else:
            try:
                types = list(event_types)
            except TypeError as exc:
                raise TypeError("event_types must be a string or iterable of strings") from exc
        if not types:
            raise ValueError("event_types must contain at least one entry")

        self._event_types = types
        self._path = _os.fspath(path)
        self._file = open(self._path, mode, encoding="utf-8")
        self._flush = bool(flush)
        self._lock = _threading.Lock()
        self._closed = False
        self._subscriptions: list[tuple[str, int]] = []

        def _on_event(event: _Dict[str, _Any]) -> None:
            if self._closed:
                return
            line = _json.dumps(event, ensure_ascii=True)
            with self._lock:
                self._file.write(line + "\n")
                if self._flush:
                    self._file.flush()

        self._callback = _on_event
        if self._subscribe_many is not None and len(self._event_types) > 1:
            self._subscriptions = self._subscribe_many(self._event_types, _on_event)
        else:
            for event_type in self._event_types:
                sub_id = self._subscribe(event_type, _on_event)
                self._subscriptions.append((event_type, sub_id))

    @property
    def path(self) -> str:
        return self._path

    @property
    def event_types(self) -> list[str]:
        return list(self._event_types)

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> bool:
        if self._closed:
            return False
        self._closed = True
        if self._subscriptions:
            if self._unsubscribe_many is not None and len(self._subscriptions) > 1:
                self._unsubscribe_many(self._subscriptions)
            else:
                for event_type, sub_id in self._subscriptions:
                    self._unsubscribe(event_type, sub_id)
            self._subscriptions.clear()
        with self._lock:
            self._file.close()
        return True

    def __enter__(self) -> "_PluginRecorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        status = "closed" if self._closed else "open"
        return f"PluginRecorder(path={self._path!r}, events={self._event_types!r}, {status})"


def _install_ops_helpers() -> None:
    ops_module = _ensure_submodule("ops")
    native_register = _resolve_rs_attr("ops.register")
    native_execute = _resolve_rs_attr("ops.execute")
    native_metadata = _resolve_rs_attr("ops.metadata")
    if native_register is None:
        return
    if getattr(ops_module, "_register_native", None) is None:
        ops_module._register_native = native_register
    if native_execute is not None and getattr(ops_module, "_execute_native", None) is None:
        ops_module._execute_native = native_execute
    if native_metadata is not None and getattr(ops_module, "_metadata_native", None) is None:
        ops_module._metadata_native = native_metadata

    def signature(num_inputs: int, num_outputs: int):
        def decorator(fn: _Callable[..., _Any]):
            setattr(fn, "__spiral_num_inputs__", int(num_inputs))
            setattr(fn, "__spiral_num_outputs__", int(num_outputs))
            return fn

        return decorator

    def register(name: str, *args: _Any, **kwargs: _Any) -> _Any:
        if args and isinstance(args[0], int):
            if len(args) < 2:
                raise TypeError("register(name, num_inputs, num_outputs, forward, ...) expected")
            num_inputs = int(args[0])
            num_outputs = int(args[1])
            forward = None
            if len(args) >= 3:
                forward = args[2]
            else:
                forward = kwargs.pop("forward", None)
            if forward is None:
                raise TypeError("register() missing forward callback")
            if len(args) >= 4 and "backward" not in kwargs:
                kwargs["backward"] = args[3]
            if len(args) > 4:
                raise TypeError("register() received too many positional arguments")
            return native_register(name, num_inputs, num_outputs, forward, **kwargs)

        forward = None
        backward = None
        if args:
            forward = args[0]
            if len(args) > 1:
                backward = args[1]
            if len(args) > 2:
                raise TypeError("register(name, forward, backward=None, *, ...) expected")
        else:
            forward = kwargs.pop("forward", None)
            backward = kwargs.pop("backward", None)
        if forward is None:
            raise TypeError("register() missing forward callback")
        if backward is None:
            backward = kwargs.pop("backward", None)

        num_inputs = kwargs.pop("num_inputs", None)
        num_outputs = kwargs.pop("num_outputs", None)
        if num_inputs is None:
            num_inputs = getattr(forward, "__spiral_num_inputs__", None)
        if num_outputs is None:
            num_outputs = getattr(forward, "__spiral_num_outputs__", None)
        if num_inputs is None:
            num_inputs = 0
        if num_outputs is None:
            num_outputs = 0
        return native_register(
            name,
            int(num_inputs),
            int(num_outputs),
            forward,
            backward=backward,
            **kwargs,
        )

    register.__doc__ = (
        "Register a custom operator.\n\n"
        "Usage:\n"
        "  register(name, forward, backward=None, *, num_inputs=0, num_outputs=0, ...)\n"
        "  register(name, num_inputs, num_outputs, forward, *, ...)\n"
        "If num_inputs/num_outputs are 0, input/output counts are not enforced."
    )

    def execute(
        name: str,
        *inputs: _Any,
        return_single: bool = False,
        **kwargs: _Any,
    ) -> _Any:
        if native_execute is None:
            raise RuntimeError("ops.execute is not available in this build")
        inputs_kw = kwargs.pop("inputs", None)
        if kwargs:
            raise TypeError(f"execute() got unexpected keyword arguments: {', '.join(kwargs)}")
        if inputs and inputs_kw is not None:
            raise TypeError("execute() received both positional inputs and inputs=...")
        if inputs_kw is None:
            if len(inputs) == 1 and isinstance(inputs[0], (_IterableABC, _SequenceABC)):
                tensor_type = _session_tensor_type()
                if tensor_type is None or not isinstance(inputs[0], tensor_type):
                    inputs_kw = inputs[0]
                else:
                    inputs_kw = list(inputs)
            else:
                inputs_kw = list(inputs)
        return native_execute(name, inputs_kw, return_single=return_single)

    def describe(name: str) -> str:
        if native_metadata is None:
            raise RuntimeError("ops.metadata is not available in this build")
        meta = native_metadata(name)
        signature = f"{meta.get('name', name)}({meta.get('num_inputs', '?')} -> {meta.get('num_outputs', '?')})"
        description = meta.get("description", "")
        backends = meta.get("backends", [])
        attrs = meta.get("attributes", {})
        parts = [signature]
        if description:
            parts.append(description)
        if backends:
            parts.append(f"backends: {', '.join(backends)}")
        if attrs:
            parts.append(f"attrs: {attrs}")
        return " | ".join(parts)

    ops_module.signature = signature
    ops_module.register = register
    ops_module.execute = execute
    ops_module.describe = describe
    _register_module_export(ops_module, "signature")
    _register_module_export(ops_module, "register")
    _register_module_export(ops_module, "execute")
    _register_module_export(ops_module, "describe")


def _install_plugin_helpers() -> None:
    plugin_module = _ensure_submodule("plugin")
    subscribe = _resolve_rs_attr("plugin.subscribe")
    unsubscribe = _resolve_rs_attr("plugin.unsubscribe")
    listen = _resolve_rs_attr("plugin.listen")
    if subscribe is None or unsubscribe is None or listen is None:
        return
    _PluginRecorder._subscribe = subscribe
    _PluginRecorder._unsubscribe = unsubscribe
    _PluginRecorder._subscribe_many = _resolve_rs_attr("plugin.subscribe_many")
    _PluginRecorder._unsubscribe_many = _resolve_rs_attr("plugin.unsubscribe_many")

    def record(
        path: _Any,
        event_types: str | _Iterable[str] = "*",
        *,
        mode: str = "a",
        flush: bool = True,
    ) -> _PluginRecorder:
        return _PluginRecorder(path, event_types, mode=mode, flush=flush)

    _PluginRecorder.__module__ = plugin_module.__name__
    record.__module__ = plugin_module.__name__
    plugin_module.PluginRecorder = _PluginRecorder
    plugin_module.record = record
    _register_module_export(plugin_module, "PluginRecorder")
    _register_module_export(plugin_module, "record")

    def listen_stream(
        event_type: str = "*",
        *,
        maxlen: int = 1024,
        poll_interval: float = 0.05,
        max_batch: int = 256,
    ) -> _Iterator[_Dict[str, _Any]]:
        """Yield plugin events continuously by polling an internal queue.

        This is a notebook-friendly wrapper around `plugin.listen()` that keeps
        yielding as new events arrive.
        """

        queue = listen(event_type, maxlen=maxlen)
        try:
            while True:
                drained = queue.drain(max_batch)
                if drained:
                    for item in drained:
                        yield item
                    continue
                _time.sleep(max(0.0, float(poll_interval)))
        finally:
            try:
                queue.close()
            except Exception:
                pass

    listen_stream.__module__ = plugin_module.__name__
    plugin_module.listen_stream = listen_stream
    _register_module_export(plugin_module, "listen_stream")

    unregister_plugin = _resolve_rs_attr("plugin.unregister_plugin")
    list_plugins = _resolve_rs_attr("plugin.list_plugins")
    plugin_metadata = _resolve_rs_attr("plugin.plugin_metadata")
    if unregister_plugin is None or list_plugins is None or plugin_metadata is None:
        return

    def unload_path(
        path: _Any,
        *,
        recursive: bool = True,
        strict: bool = False,
    ) -> _List[str]:
        """Unload plugins that were loaded from `load_path(...)` under a filesystem path."""

        base = _pathlib.Path(_os.fspath(path))
        base_is_file = base.is_file() if base.exists() else base.suffix.lower() == ".py"
        try:
            base = base.resolve()
        except Exception:
            pass

        matches: _List[str] = []
        deps_by_id: dict[str, set[str]] = {}

        for plugin_id in list_plugins():
            meta = plugin_metadata(plugin_id)
            if not isinstance(meta, dict):
                continue
            extra = meta.get("metadata")
            if not isinstance(extra, dict):
                continue
            if extra.get("spiraltorch.source") != "path":
                continue
            source_path = extra.get("spiraltorch.source_path")
            if not isinstance(source_path, str) or not source_path:
                continue

            source = _pathlib.Path(source_path)
            try:
                source = source.resolve()
            except Exception:
                pass

            matched = False
            if base_is_file:
                matched = source == base
            else:
                if recursive:
                    try:
                        matched = source.is_relative_to(base)
                    except Exception:
                        matched = False
                else:
                    matched = source.parent == base

            if not matched:
                continue

            matches.append(plugin_id)
            deps = meta.get("dependencies", {})
            if isinstance(deps, dict):
                deps_by_id[plugin_id] = {str(k) for k in deps.keys()}
            else:
                deps_by_id[plugin_id] = set()

        if not matches:
            if strict:
                raise ValueError(f"no path plugins matched '{base}'")
            return []

        match_set = set(matches)
        internal_deps: dict[str, set[str]] = {
            plugin_id: {dep for dep in deps_by_id.get(plugin_id, set()) if dep in match_set}
            for plugin_id in matches
        }

        indegree: dict[str, int] = {plugin_id: len(deps) for plugin_id, deps in internal_deps.items()}
        dependents: dict[str, _List[str]] = {plugin_id: [] for plugin_id in matches}
        for plugin_id, deps in internal_deps.items():
            for dep in deps:
                dependents.setdefault(dep, []).append(plugin_id)

        queue = [plugin_id for plugin_id in matches if indegree.get(plugin_id, 0) == 0]
        order: _List[str] = []
        idx = 0
        while idx < len(queue):
            plugin_id = queue[idx]
            idx += 1
            order.append(plugin_id)
            for child in dependents.get(plugin_id, ()):
                indegree[child] = indegree.get(child, 0) - 1
                if indegree[child] == 0:
                    queue.append(child)

        if len(order) != len(matches):
            if strict:
                remaining = sorted(plugin_id for plugin_id in matches if indegree.get(plugin_id, 0) > 0)
                raise ValueError(f"cyclic dependencies among plugins: {', '.join(remaining)}")
            order = list(matches)

        unloaded: _List[str] = []
        for plugin_id in reversed(order):
            try:
                unregister_plugin(plugin_id)
            except Exception:
                if strict:
                    raise
                continue
            unloaded.append(plugin_id)
        return unloaded

    unload_path.__module__ = plugin_module.__name__
    plugin_module.unload_path = unload_path
    _register_module_export(plugin_module, "unload_path")

    def unload_entrypoints(
        group: str = "spiraltorch.plugins",
        *,
        strict: bool = False,
    ) -> _List[str]:
        """Unload plugins that were loaded from `load_entrypoints(...)` for an entry point group."""

        if not isinstance(group, str) or not group.strip():
            raise ValueError("group must be a non-empty string")
        group = group.strip()

        matches: _List[str] = []
        deps_by_id: dict[str, set[str]] = {}

        for plugin_id in list_plugins():
            meta = plugin_metadata(plugin_id)
            if not isinstance(meta, dict):
                continue
            extra = meta.get("metadata")
            if not isinstance(extra, dict):
                continue
            if extra.get("spiraltorch.source") != "entrypoint":
                continue
            if extra.get("spiraltorch.entrypoint_group") != group:
                continue

            matches.append(plugin_id)
            deps = meta.get("dependencies", {})
            if isinstance(deps, dict):
                deps_by_id[plugin_id] = {str(k) for k in deps.keys()}
            else:
                deps_by_id[plugin_id] = set()

        if not matches:
            if strict:
                raise ValueError(f"no entrypoint plugins matched group '{group}'")
            return []

        match_set = set(matches)
        internal_deps: dict[str, set[str]] = {
            plugin_id: {dep for dep in deps_by_id.get(plugin_id, set()) if dep in match_set}
            for plugin_id in matches
        }

        indegree: dict[str, int] = {
            plugin_id: len(deps) for plugin_id, deps in internal_deps.items()
        }
        dependents: dict[str, _List[str]] = {plugin_id: [] for plugin_id in matches}
        for plugin_id, deps in internal_deps.items():
            for dep in deps:
                dependents.setdefault(dep, []).append(plugin_id)

        queue = [plugin_id for plugin_id in matches if indegree.get(plugin_id, 0) == 0]
        order: _List[str] = []
        idx = 0
        while idx < len(queue):
            plugin_id = queue[idx]
            idx += 1
            order.append(plugin_id)
            for child in dependents.get(plugin_id, ()):
                indegree[child] = indegree.get(child, 0) - 1
                if indegree[child] == 0:
                    queue.append(child)

        if len(order) != len(matches):
            if strict:
                remaining = sorted(
                    plugin_id for plugin_id in matches if indegree.get(plugin_id, 0) > 0
                )
                raise ValueError(f"cyclic dependencies among plugins: {', '.join(remaining)}")
            order = list(matches)

        unloaded: _List[str] = []
        for plugin_id in reversed(order):
            try:
                unregister_plugin(plugin_id)
            except Exception:
                if strict:
                    raise
                continue
            unloaded.append(plugin_id)
        return unloaded

    unload_entrypoints.__module__ = plugin_module.__name__
    plugin_module.unload_entrypoints = unload_entrypoints
    _register_module_export(plugin_module, "unload_entrypoints")

    def unload_all(*, strict: bool = False) -> _List[str]:
        """Unload all registered plugins in reverse dependency order."""

        matches = sorted(list_plugins())
        if not matches:
            if strict:
                raise ValueError("no plugins are registered")
            return []

        deps_by_id: dict[str, set[str]] = {}
        for plugin_id in matches:
            meta = plugin_metadata(plugin_id)
            if not isinstance(meta, dict):
                deps_by_id[plugin_id] = set()
                continue
            deps = meta.get("dependencies", {})
            if isinstance(deps, dict):
                deps_by_id[plugin_id] = {str(k) for k in deps.keys()}
            else:
                deps_by_id[plugin_id] = set()

        match_set = set(matches)
        internal_deps: dict[str, set[str]] = {
            plugin_id: {dep for dep in deps_by_id.get(plugin_id, set()) if dep in match_set}
            for plugin_id in matches
        }

        indegree: dict[str, int] = {plugin_id: len(deps) for plugin_id, deps in internal_deps.items()}
        dependents: dict[str, _List[str]] = {plugin_id: [] for plugin_id in matches}
        for plugin_id in matches:
            for dep in sorted(internal_deps.get(plugin_id, set())):
                dependents.setdefault(dep, []).append(plugin_id)

        queue = [plugin_id for plugin_id in matches if indegree.get(plugin_id, 0) == 0]
        order: _List[str] = []
        idx = 0
        while idx < len(queue):
            plugin_id = queue[idx]
            idx += 1
            order.append(plugin_id)
            for child in dependents.get(plugin_id, ()):
                indegree[child] = indegree.get(child, 0) - 1
                if indegree[child] == 0:
                    queue.append(child)

        if len(order) != len(matches):
            if strict:
                remaining = sorted(plugin_id for plugin_id in matches if indegree.get(plugin_id, 0) > 0)
                raise ValueError(f"cyclic dependencies among plugins: {', '.join(remaining)}")
            order = list(matches)

        unloaded: _List[str] = []
        for plugin_id in reversed(order):
            try:
                unregister_plugin(plugin_id)
            except Exception:
                if strict:
                    raise
                continue
            unloaded.append(plugin_id)
        return unloaded

    unload_all.__module__ = plugin_module.__name__
    plugin_module.unload_all = unload_all
    _register_module_export(plugin_module, "unload_all")

    def unregister_safe(
        plugin_id: str,
        *,
        strict: bool = False,
    ) -> _List[str]:
        """Unregister a plugin and any currently registered plugins that depend on it.

        This prevents leaving dependents registered with missing dependencies.
        """

        if not isinstance(plugin_id, str) or not plugin_id.strip():
            raise ValueError("plugin_id must be a non-empty string")
        plugin_id = plugin_id.strip()

        all_plugins = sorted(list_plugins())
        if plugin_id not in all_plugins:
            if strict:
                raise ValueError(f"plugin '{plugin_id}' is not registered")
            return []

        deps_by_id: dict[str, set[str]] = {}
        for pid in all_plugins:
            meta = plugin_metadata(pid)
            if not isinstance(meta, dict):
                deps_by_id[pid] = set()
                continue
            deps = meta.get("dependencies", {})
            if isinstance(deps, dict):
                deps_by_id[pid] = {str(k) for k in deps.keys()}
            else:
                deps_by_id[pid] = set()

        dependents: dict[str, _List[str]] = {}
        for pid in all_plugins:
            for dep in sorted(deps_by_id.get(pid, set())):
                dependents.setdefault(dep, []).append(pid)

        match_set: set[str] = set()
        queue: _List[str] = [plugin_id]
        idx = 0
        while idx < len(queue):
            current = queue[idx]
            idx += 1
            if current in match_set:
                continue
            match_set.add(current)
            for child in dependents.get(current, ()):
                if child not in match_set:
                    queue.append(child)

        matches = sorted(match_set)
        internal_deps: dict[str, set[str]] = {
            pid: {dep for dep in deps_by_id.get(pid, set()) if dep in match_set}
            for pid in matches
        }

        indegree: dict[str, int] = {pid: len(deps) for pid, deps in internal_deps.items()}
        children_by_id: dict[str, _List[str]] = {pid: [] for pid in matches}
        for pid in matches:
            for dep in sorted(internal_deps.get(pid, set())):
                children_by_id.setdefault(dep, []).append(pid)

        topo: _List[str] = []
        topo_queue = [pid for pid in matches if indegree.get(pid, 0) == 0]
        topo_idx = 0
        while topo_idx < len(topo_queue):
            pid = topo_queue[topo_idx]
            topo_idx += 1
            topo.append(pid)
            for child in children_by_id.get(pid, ()):
                indegree[child] = indegree.get(child, 0) - 1
                if indegree[child] == 0:
                    topo_queue.append(child)

        if len(topo) != len(matches):
            if strict:
                remaining = sorted(pid for pid in matches if indegree.get(pid, 0) > 0)
                raise ValueError(f"cyclic dependencies among plugins: {', '.join(remaining)}")
            topo = list(matches)

        unloaded: _List[str] = []
        for pid in reversed(topo):
            try:
                unregister_plugin(pid)
            except Exception:
                if strict:
                    raise
                continue
            unloaded.append(pid)
        return unloaded

    unregister_safe.__module__ = plugin_module.__name__
    _rs_unregister_safe = _resolve_rs_attr("plugin.unregister_safe")
    if _rs_unregister_safe is not None:
        unregister_safe = _rs_unregister_safe
    plugin_module.unregister_safe = unregister_safe
    _register_module_export(plugin_module, "unregister_safe")

    def dependency_graph(*, internal_only: bool = False) -> _Dict[str, _List[str]]:
        """Return a dependency adjacency list for the currently registered plugins."""

        internal_only = bool(internal_only)
        plugins = sorted(list_plugins())
        plugin_set = set(plugins)

        graph: dict[str, _List[str]] = {}
        for pid in plugins:
            deps: _List[str] = []
            meta = plugin_metadata(pid)
            if isinstance(meta, dict):
                raw = meta.get("dependencies", {})
                if isinstance(raw, dict):
                    deps = [str(key) for key in raw.keys() if str(key)]
            if internal_only:
                deps = [dep for dep in deps if dep in plugin_set]
            graph[pid] = sorted(set(deps))
        return graph

    dependency_graph.__module__ = plugin_module.__name__
    _rs_dependency_graph = _resolve_rs_attr("plugin.dependency_graph")
    if _rs_dependency_graph is not None:
        dependency_graph = _rs_dependency_graph
    plugin_module.dependency_graph = dependency_graph
    _register_module_export(plugin_module, "dependency_graph")

    def explain(plugin_id: str) -> _Dict[str, _Any]:
        """Return a structured summary of a plugin's dependencies/dependents."""

        if not isinstance(plugin_id, str) or not plugin_id.strip():
            raise ValueError("plugin_id must be a non-empty string")
        plugin_id = plugin_id.strip()

        plugins = sorted(list_plugins())
        plugin_set = set(plugins)

        meta = plugin_metadata(plugin_id)
        meta_dict = meta if isinstance(meta, dict) else None

        deps: _List[str] = []
        extra: dict[str, _Any] | None = None
        if meta_dict is not None:
            raw_deps = meta_dict.get("dependencies", {})
            if isinstance(raw_deps, dict):
                deps = [str(key) for key in raw_deps.keys() if str(key)]
            raw_extra = meta_dict.get("metadata")
            if isinstance(raw_extra, dict):
                extra = raw_extra

        deps = sorted(set(deps))
        missing_deps = sorted(dep for dep in deps if dep not in plugin_set)

        dependents: dict[str, _List[str]] = {}
        for pid in plugins:
            child_meta = plugin_metadata(pid)
            if not isinstance(child_meta, dict):
                continue
            raw = child_meta.get("dependencies", {})
            if not isinstance(raw, dict):
                continue
            for dep in raw.keys():
                dep_id = str(dep)
                if not dep_id:
                    continue
                dependents.setdefault(dep_id, []).append(pid)

        direct_dependents = sorted(set(dependents.get(plugin_id, [])))

        transitive_dependents: _List[str] = []
        seen: set[str] = set()
        queue: _List[str] = list(direct_dependents)
        idx = 0
        while idx < len(queue):
            current = queue[idx]
            idx += 1
            if current in seen:
                continue
            seen.add(current)
            transitive_dependents.append(current)
            for child in sorted(set(dependents.get(current, []))):
                if child not in seen:
                    queue.append(child)

        source: str | None = None
        if extra is not None:
            raw_source = extra.get("spiraltorch.source")
            if isinstance(raw_source, str) and raw_source:
                source = raw_source

        return {
            "plugin_id": plugin_id,
            "registered": plugin_id in plugin_set,
            "source": source,
            "metadata": meta_dict,
            "dependencies": deps,
            "missing_dependencies": missing_deps,
            "direct_dependents": direct_dependents,
            "transitive_dependents": sorted(transitive_dependents),
        }

    explain.__module__ = plugin_module.__name__
    plugin_module.explain = explain
    _register_module_export(plugin_module, "explain")

    def dependency_dot(
        *,
        internal_only: bool = False,
        show_missing: bool = True,
        rankdir: str = "LR",
    ) -> str:
        """Render the current plugin dependency graph as Graphviz DOT."""

        internal_only = bool(internal_only)
        show_missing = bool(show_missing)
        if not isinstance(rankdir, str):
            raise TypeError("rankdir must be a string")
        rankdir = rankdir.strip() or "LR"
        if rankdir not in ("LR", "RL", "TB", "BT"):
            raise ValueError("rankdir must be one of LR, RL, TB, BT")

        graph = dependency_graph(internal_only=internal_only)
        plugins = sorted(graph.keys())
        plugin_set = set(plugins)

        missing_nodes: set[str] = set()
        if show_missing and not internal_only:
            for deps in graph.values():
                for dep in deps:
                    if dep not in plugin_set:
                        missing_nodes.add(dep)

        def _q(value: str) -> str:
            value = value.replace("\\", "\\\\").replace('"', '\\"')
            value = value.replace("\r", "").replace("\n", "\\n")
            return f'"{value}"'

        nodes = sorted(set(plugins) | missing_nodes)
        lines: _List[str] = [
            "digraph SpiralTorchPluginDeps {",
            f"  rankdir={_q(rankdir)};",
        ]
        for node in nodes:
            if node in missing_nodes:
                lines.append(f"  {_q(node)} [style=dashed,color={_q('gray50')}];")
            else:
                lines.append(f"  {_q(node)};")

        for pid in plugins:
            for dep in graph.get(pid, []):
                if not show_missing and dep not in plugin_set:
                    continue
                lines.append(f"  {_q(pid)} -> {_q(dep)};")

        lines.append("}")
        return "\n".join(lines) + "\n"

    dependency_dot.__module__ = plugin_module.__name__
    plugin_module.dependency_dot = dependency_dot
    _register_module_export(plugin_module, "dependency_dot")

    def validate_dependencies(*, internal_only: bool = False, strict: bool = False) -> _Dict[str, _Any]:
        """Validate plugin dependency metadata for missing dependencies and cycles."""

        internal_only = bool(internal_only)
        strict = bool(strict)

        graph = dependency_graph(internal_only=False)
        plugins = sorted(graph.keys())
        plugin_set = set(plugins)

        missing: dict[str, _List[str]] = {}
        internal_graph: dict[str, _List[str]] = {}
        for pid in plugins:
            deps = graph.get(pid, [])
            missing_deps = sorted(dep for dep in deps if dep not in plugin_set)
            if missing_deps and not internal_only:
                missing[pid] = missing_deps
            internal_graph[pid] = [dep for dep in deps if dep in plugin_set]

        state: dict[str, int] = {pid: 0 for pid in plugins}
        stack: _List[str] = []
        positions: dict[str, int] = {}
        cycle_set: set[tuple[str, ...]] = set()
        cycles: _List[_List[str]] = []

        def _canonical_cycle(nodes: _List[str]) -> tuple[str, ...]:
            if not nodes:
                return ()
            best: tuple[str, ...] | None = None
            length = len(nodes)
            for idx in range(length):
                rot = tuple(nodes[idx:] + nodes[:idx])
                if best is None or rot < best:
                    best = rot
            return best or tuple(nodes)

        def _dfs(node: str) -> None:
            state[node] = 1
            positions[node] = len(stack)
            stack.append(node)

            for dep in internal_graph.get(node, []):
                if dep not in state:
                    continue
                dep_state = state[dep]
                if dep_state == 0:
                    _dfs(dep)
                elif dep_state == 1:
                    start = positions.get(dep)
                    if start is None:
                        continue
                    cycle_nodes = stack[start:]
                    canon = _canonical_cycle(cycle_nodes)
                    if canon and canon not in cycle_set:
                        cycle_set.add(canon)
                        cycles.append(list(canon))

            stack.pop()
            positions.pop(node, None)
            state[node] = 2

        for pid in plugins:
            if state[pid] == 0:
                _dfs(pid)

        cycles.sort(key=lambda item: (len(item), item))

        ok = not missing and not cycles
        result: _Dict[str, _Any] = {"ok": ok, "missing": missing, "cycles": cycles}
        if strict and not ok:
            parts: _List[str] = []
            if missing:
                parts.append(f"missing dependencies for {len(missing)} plugin(s)")
            if cycles:
                parts.append(f"cycles detected ({len(cycles)})")
            raise ValueError("dependency validation failed: " + ", ".join(parts))
        return result

    validate_dependencies.__module__ = plugin_module.__name__
    _rs_validate_dependencies = _resolve_rs_attr("plugin.validate_dependencies")
    if _rs_validate_dependencies is not None:
        validate_dependencies = _rs_validate_dependencies
    plugin_module.validate_dependencies = validate_dependencies
    _register_module_export(plugin_module, "validate_dependencies")

    list_services = _resolve_rs_attr("plugin.list_services")
    unregister_service = _resolve_rs_attr("plugin.unregister_service")
    if list_services is not None and unregister_service is not None:

        def clear_services(
            prefix: str | None = None,
            *,
            strict: bool = False,
        ) -> _List[str]:
            """Unregister services from the plugin context.

            If `prefix` is provided, only services with that prefix are removed.
            """

            if prefix is not None and not isinstance(prefix, str):
                raise TypeError("prefix must be a string or None")
            prefix = prefix or None

            names = list_services()
            if not isinstance(names, list):
                names = list(names)
            matches = sorted(
                name
                for name in names
                if isinstance(name, str) and (prefix is None or name.startswith(prefix))
            )

            if not matches:
                if strict:
                    if prefix is None:
                        raise ValueError("no services are registered")
                    raise ValueError(f"no services matched prefix '{prefix}'")
                return []

            removed: _List[str] = []
            for name in matches:
                try:
                    ok = unregister_service(name)
                except Exception:
                    if strict:
                        raise
                    continue
                if not ok:
                    if strict:
                        raise RuntimeError(f"failed to unregister service '{name}'")
                    continue
                removed.append(name)
            return removed

        clear_services.__module__ = plugin_module.__name__
        plugin_module.clear_services = clear_services
        _register_module_export(plugin_module, "clear_services")

    shutdown = _resolve_rs_attr("plugin.shutdown")
    clear_config = _resolve_rs_attr("plugin.clear_config")
    list_config = _resolve_rs_attr("plugin.list_config")
    if shutdown is not None:

        def reset(*, strict: bool = False) -> _Dict[str, _List[str]]:
            """Reset the plugin system (shutdown + clear services + clear config)."""

            plugins_before = sorted(list_plugins())

            deps_by_id: dict[str, set[str]] = {}
            for pid in plugins_before:
                meta = plugin_metadata(pid)
                if not isinstance(meta, dict):
                    deps_by_id[pid] = set()
                    continue
                deps = meta.get("dependencies", {})
                if isinstance(deps, dict):
                    deps_by_id[pid] = {str(k) for k in deps.keys()}
                else:
                    deps_by_id[pid] = set()

            match_set = set(plugins_before)
            internal_deps: dict[str, set[str]] = {
                pid: {dep for dep in deps_by_id.get(pid, set()) if dep in match_set}
                for pid in plugins_before
            }

            indegree: dict[str, int] = {
                pid: len(deps) for pid, deps in internal_deps.items()
            }
            dependents: dict[str, _List[str]] = {pid: [] for pid in plugins_before}
            for pid in plugins_before:
                for dep in sorted(internal_deps.get(pid, set())):
                    dependents.setdefault(dep, []).append(pid)

            queue = [pid for pid in plugins_before if indegree.get(pid, 0) == 0]
            order: _List[str] = []
            idx = 0
            while idx < len(queue):
                pid = queue[idx]
                idx += 1
                order.append(pid)
                for child in dependents.get(pid, ()):
                    indegree[child] = indegree.get(child, 0) - 1
                    if indegree[child] == 0:
                        queue.append(child)

            if len(order) != len(plugins_before):
                order = list(plugins_before)

            planned_unload = list(reversed(order))

            try:
                shutdown()
            except Exception:
                if strict:
                    raise

            if list_plugins() and not strict:
                unload_all(strict=False)

            remaining = set(list_plugins())
            unloaded_plugins = [pid for pid in planned_unload if pid not in remaining]

            removed_services: _List[str] = []
            if hasattr(plugin_module, "clear_services"):
                try:
                    removed_services = plugin_module.clear_services(strict=bool(strict))
                except ValueError:
                    removed_services = []

            removed_config: _List[str] = []
            if clear_config is not None:
                try:
                    removed_config = clear_config(strict=bool(strict))
                except ValueError:
                    removed_config = []

            if strict:
                if list_plugins():
                    raise RuntimeError("reset failed to unload all plugins")
                if list_services is not None and list_services():
                    raise RuntimeError("reset failed to clear all services")
                if list_config is not None and list_config():
                    raise RuntimeError("reset failed to clear all config keys")

            return {
                "plugins": unloaded_plugins,
                "services": removed_services,
                "config": removed_config,
            }

        reset.__module__ = plugin_module.__name__
        plugin_module.reset = reset
        _register_module_export(plugin_module, "reset")

    load_entrypoints = _resolve_rs_attr("plugin.load_entrypoints")
    if load_entrypoints is not None:

        def reload_entrypoints(
            group: str = "spiraltorch.plugins",
            *,
            instantiate: bool = True,
            strict: bool = False,
        ) -> _List[str]:
            """Reload plugins from Python entry points for a group.

            This is a convenience wrapper that calls `unload_entrypoints(...)` and then
            `load_entrypoints(..., replace=True)`.
            """

            if not isinstance(group, str) or not group.strip():
                raise ValueError("group must be a non-empty string")
            group = group.strip()

            unload_entrypoints(group=group, strict=False)
            loaded = load_entrypoints(group=group, instantiate=instantiate, replace=True)
            if strict and not loaded:
                raise ValueError(f"no entrypoint plugins discovered for group '{group}'")
            return loaded

        reload_entrypoints.__module__ = plugin_module.__name__
        plugin_module.reload_entrypoints = reload_entrypoints
        _register_module_export(plugin_module, "reload_entrypoints")

    reload_path = _resolve_rs_attr("plugin.reload_path")
    if reload_path is None:
        return

    class PluginPathWatcher:
        def __init__(
            self,
            path: _Any,
            *,
            recursive: bool,
            instantiate: bool,
            strict: bool,
            poll_interval: float,
            debounce: float,
            missing_grace: float,
            unload_on_stop: bool,
            module_prefix: str,
            add_sys_path: bool,
            on_error: _Callable[[BaseException, str], None] | None,
        ) -> None:
            self._path = _os.fspath(path)
            self._recursive = bool(recursive)
            self._instantiate = bool(instantiate)
            self._strict = bool(strict)
            self._poll_interval = float(poll_interval)
            self._debounce = max(0.0, float(debounce))
            self._missing_grace = max(0.0, float(missing_grace))
            self._unload_on_stop = bool(unload_on_stop)
            self._module_prefix = str(module_prefix)
            self._add_sys_path = bool(add_sys_path)
            self._on_error = on_error
            self._stop = _threading.Event()
            self._thread = _threading.Thread(
                target=self._run,
                name=f"SpiralTorchPluginWatcher[{self._path}]",
                daemon=True,
            )
            self._thread.start()

        def stop(self, timeout: float | None = None) -> None:
            self._stop.set()
            self._thread.join(timeout=timeout)

        def is_running(self) -> bool:
            return self._thread.is_alive()

        def __enter__(self) -> "PluginPathWatcher":
            return self

        def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
            self.stop()

        @staticmethod
        def _iter_py_files(base: _pathlib.Path, recursive: bool) -> _Iterator[_pathlib.Path]:
            if base.is_file():
                if base.suffix.lower() == ".py" and base.name != "__init__.py":
                    yield base
                return

            if not base.is_dir():
                return

            if not recursive:
                for entry in base.iterdir():
                    name = entry.name
                    if name.startswith(".") or name == "__pycache__":
                        continue
                    if not entry.is_file():
                        continue
                    if entry.suffix.lower() != ".py":
                        continue
                    if name == "__init__.py":
                        continue
                    yield entry
                return

            for root, dirnames, filenames in _os.walk(base):
                dirnames[:] = [
                    d for d in dirnames if not d.startswith(".") and d != "__pycache__"
                ]
                for filename in filenames:
                    if filename.startswith("."):
                        continue
                    if not filename.lower().endswith(".py"):
                        continue
                    if filename == "__init__.py":
                        continue
                    yield _pathlib.Path(root) / filename

        @staticmethod
        def _stat_signature(path: _pathlib.Path) -> tuple[int, int] | None:
            try:
                st = path.stat()
            except OSError:
                return None
            return (int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))), int(st.st_size))

        def _run(self) -> None:
            base = _pathlib.Path(self._path)
            known: dict[str, tuple[int, int]] = {}
            file_plugins: dict[str, _List[str]] = {}
            pending_reload: dict[str, tuple[tuple[int, int], float]] = {}
            missing_since: dict[str, float] = {}
            debounce = max(0.0, self._debounce)
            missing_grace = max(0.0, self._missing_grace)

            def report_error(exc: BaseException, filename: str) -> None:
                cb = self._on_error
                if cb is None:
                    return
                try:
                    cb(exc, filename)
                except Exception:
                    pass

            def reload_file(filename: str) -> _List[str] | None:
                try:
                    ids = reload_path(
                        filename,
                        recursive=False,
                        instantiate=self._instantiate,
                        strict=self._strict,
                        module_prefix=self._module_prefix,
                        add_sys_path=self._add_sys_path,
                    )
                except Exception as exc:
                    report_error(exc, filename)
                    return None
                try:
                    return list(ids)
                except Exception:
                    return None

            # Initial load
            for path in sorted(self._iter_py_files(base, self._recursive)):
                sig = self._stat_signature(path)
                if sig is None:
                    continue
                filename = str(path)
                known[filename] = sig
                ids = reload_file(filename)
                if ids is not None:
                    file_plugins[filename] = ids

            # Poll loop
            try:
                while not self._stop.is_set():
                    now = _time.time()
                    current_files = list(self._iter_py_files(base, self._recursive))
                    current_known: dict[str, tuple[int, int]] = {}
                    for path in current_files:
                        sig = self._stat_signature(path)
                        if sig is None:
                            continue
                        current_known[str(path)] = sig

                    # Unregister plugins whose file disappeared.
                    for filename in list(file_plugins.keys()):
                        if filename in current_known:
                            missing_since.pop(filename, None)
                            continue
                        if missing_grace > 0.0:
                            since = missing_since.get(filename)
                            if since is None:
                                missing_since[filename] = now
                                continue
                            if now - since < missing_grace:
                                continue
                            missing_since.pop(filename, None)
                        for plugin_id in file_plugins.pop(filename, []):
                            try:
                                unregister_plugin(plugin_id)
                            except Exception:
                                pass
                        known.pop(filename, None)
                        pending_reload.pop(filename, None)

                    # Reload plugins when a file changes.
                    for filename, sig in current_known.items():
                        if known.get(filename) == sig:
                            pending_reload.pop(filename, None)
                            continue
                        if debounce > 0.0:
                            pending = pending_reload.get(filename)
                            if pending is None or pending[0] != sig:
                                pending_reload[filename] = (sig, now)
                                continue
                            if now - pending[1] < debounce:
                                continue
                            pending_reload.pop(filename, None)
                        ids = reload_file(filename)
                        if ids is None:
                            continue
                        previous_ids = set(file_plugins.get(filename, []))
                        next_ids = set(ids)
                        file_plugins[filename] = ids
                        known[filename] = sig
                        for removed_id in previous_ids - next_ids:
                            try:
                                unregister_plugin(removed_id)
                            except Exception:
                                pass

                    _time.sleep(max(0.01, self._poll_interval))
            finally:
                if self._unload_on_stop:
                    ids = set()
                    for values in file_plugins.values():
                        ids.update(values)

                    ids = list(ids)
                    id_set = set(ids)
                    deps_by_id: dict[str, set[str]] = {}
                    for plugin_id in ids:
                        meta = plugin_metadata(plugin_id)
                        if not isinstance(meta, dict):
                            deps_by_id[plugin_id] = set()
                            continue
                        deps = meta.get("dependencies", {})
                        if not isinstance(deps, dict):
                            deps_by_id[plugin_id] = set()
                            continue
                        deps_by_id[plugin_id] = {str(k) for k in deps.keys() if str(k) in id_set}

                    indegree = {plugin_id: len(deps) for plugin_id, deps in deps_by_id.items()}
                    dependents: dict[str, _List[str]] = {plugin_id: [] for plugin_id in ids}
                    for plugin_id, deps in deps_by_id.items():
                        for dep in deps:
                            dependents.setdefault(dep, []).append(plugin_id)

                    queue = [plugin_id for plugin_id in ids if indegree.get(plugin_id, 0) == 0]
                    order: _List[str] = []
                    i = 0
                    while i < len(queue):
                        plugin_id = queue[i]
                        i += 1
                        order.append(plugin_id)
                        for child in dependents.get(plugin_id, ()):
                            indegree[child] = indegree.get(child, 0) - 1
                            if indegree[child] == 0:
                                queue.append(child)

                    if len(order) != len(ids):
                        order = list(ids)

                    for plugin_id in reversed(order):
                        try:
                            unregister_plugin(plugin_id)
                        except Exception:
                            pass

    def watch_path(
        path: _Any,
        *,
        recursive: bool = True,
        instantiate: bool = True,
        strict: bool = False,
        poll_interval: float = 0.25,
        debounce: float = 0.0,
        missing_grace: float = 0.0,
        unload_on_stop: bool = False,
        module_prefix: str = "spiraltorch_path_plugin",
        add_sys_path: bool = True,
        on_error: _Callable[[BaseException, str], None] | None = None,
    ) -> "PluginPathWatcher":
        """Watch a plugin path for changes and auto-reload Python plugins."""

        return PluginPathWatcher(
            path,
            recursive=recursive,
            instantiate=instantiate,
            strict=strict,
            poll_interval=poll_interval,
            debounce=debounce,
            missing_grace=missing_grace,
            unload_on_stop=unload_on_stop,
            module_prefix=module_prefix,
            add_sys_path=add_sys_path,
            on_error=on_error,
        )

    PluginPathWatcher.__module__ = plugin_module.__name__
    watch_path.__module__ = plugin_module.__name__
    plugin_module.PluginPathWatcher = PluginPathWatcher
    plugin_module.watch_path = watch_path
    _register_module_export(plugin_module, "PluginPathWatcher")
    _register_module_export(plugin_module, "watch_path")


def _install_ecosystem_helpers() -> None:
    ecosystem_module = _ensure_submodule("ecosystem")
    helper_path = _pathlib.Path(__file__).with_name("ecosystem.py")
    spec = _importlib_util.spec_from_file_location(
        f"{__name__}._ecosystem_impl",
        helper_path,
    )
    if spec is None or spec.loader is None:
        return

    impl = _importlib_util.module_from_spec(spec)
    sys.modules[spec.name] = impl
    try:
        spec.loader.exec_module(impl)
    finally:
        sys.modules.pop(spec.name, None)

    for helper_name in getattr(impl, "__all__", ()):
        value = getattr(impl, helper_name, None)
        if value is None:
            continue
        try:
            if getattr(value, "__module__", None) == spec.name:
                value.__module__ = ecosystem_module.__name__
        except Exception:
            pass
        setattr(ecosystem_module, helper_name, value)
        _register_module_export(ecosystem_module, helper_name)


def _install_nn_helpers() -> None:
    nn_module = _ensure_submodule("nn")
    native_nn = _resolve_rs_attr("nn")
    if native_nn is not None:
        # A fresh forwarding module has no export list until an attribute is
        # accessed. Use the native declaration without forcing eager wrapping.
        exports = set(getattr(nn_module, "__all__", ()))
        exports.update(
            name for name in getattr(native_nn, "__all__", ())
            if isinstance(name, str)
            and not name.startswith("_")
            and _safe_getattr(native_nn, name, None) is not None
        )
        nn_module.__all__ = sorted(exports)

    @_contextlib.contextmanager
    def eval_mode(module: _Any):
        """Temporarily switch a module into eval mode and restore afterwards."""

        was_training: bool | None = None
        try:
            training_value = getattr(module, "training")
            if isinstance(training_value, bool):
                was_training = training_value
        except Exception:
            was_training = None

        set_training = getattr(module, "set_training", None)
        eval_fn = getattr(module, "eval", None)
        train_fn = getattr(module, "train", None)

        switched = False
        try:
            if callable(eval_fn):
                eval_fn()
                switched = True
            elif callable(set_training):
                set_training(False)
                switched = True
        except Exception:
            switched = False

        try:
            yield
        finally:
            if switched:
                try:
                    if was_training is None:
                        if callable(train_fn):
                            train_fn()
                        elif callable(set_training):
                            set_training(True)
                    elif was_training:
                        if callable(train_fn):
                            train_fn()
                        elif callable(set_training):
                            set_training(True)
                    else:
                        if callable(eval_fn):
                            eval_fn()
                        elif callable(set_training):
                            set_training(False)
                except Exception:
                    pass

    nn_module.eval_mode = eval_mode
    _register_module_export(nn_module, "eval_mode")

    native_compare_sparse_ft = (
        _resolve_rs_attr("nn.compare_sparse_finetune_summaries")
        or _resolve_rs_attr("compare_sparse_finetune_summaries")
    )
    compare_sparse_ft = native_compare_sparse_ft or compare_sparse_finetune_summaries
    globals()["compare_sparse_finetune_summaries"] = compare_sparse_ft
    nn_module.compare_sparse_finetune_summaries = compare_sparse_ft
    _register_module_export(nn_module, "compare_sparse_finetune_summaries")

    softmax_cross_entropy = (
        _resolve_rs_attr("nn.SoftmaxCrossEntropy")
        or _resolve_rs_attr("SoftmaxCrossEntropy")
        or _resolve_rs_attr("nn.CategoricalCrossEntropy")
        or _resolve_rs_attr("CategoricalCrossEntropy")
        or getattr(nn_module, "CategoricalCrossEntropy", None)
    )
    if softmax_cross_entropy is None:

        class SoftmaxCrossEntropy:  # pragma: no cover - exercised in no-native wheels
            """Import-safe placeholder for the native softmax cross-entropy loss."""

            def __init__(self, *args: _Any, **kwargs: _Any) -> None:
                raise RuntimeError(
                    "spiraltorch.nn.SoftmaxCrossEntropy requires the compiled nn extension "
                    "with CategoricalCrossEntropy support."
                )

        SoftmaxCrossEntropy.__module__ = nn_module.__name__
        SoftmaxCrossEntropy.__qualname__ = "SoftmaxCrossEntropy"
        softmax_cross_entropy = SoftmaxCrossEntropy

    globals()["SoftmaxCrossEntropy"] = softmax_cross_entropy
    nn_module.SoftmaxCrossEntropy = softmax_cross_entropy
    _register_module_export(nn_module, "SoftmaxCrossEntropy")
    if getattr(nn_module, "CategoricalCrossEntropy", None) is None:
        globals()["CategoricalCrossEntropy"] = softmax_cross_entropy
        nn_module.CategoricalCrossEntropy = softmax_cross_entropy
        _register_module_export(nn_module, "CategoricalCrossEntropy")

    lora_linear = _resolve_rs_attr("nn.LoraLinear") or _resolve_rs_attr("LoraLinear")
    if lora_linear is None:

        class LoraLinear:  # pragma: no cover - constructor is intentionally failing
            """Import-safe placeholder for a future native LoRA linear layer."""

            def __init__(self, *args: _Any, **kwargs: _Any) -> None:
                raise RuntimeError(
                    "spiraltorch.nn.LoraLinear is not available in this build yet. "
                    "Use a SpiralTorch wheel/native extension that exposes the Rust LoRA layer, "
                    "or keep this import for CLI/help surfaces until the backend is enabled."
                )

        LoraLinear.__module__ = nn_module.__name__
        LoraLinear.__qualname__ = "LoraLinear"
        lora_linear = LoraLinear

    globals()["LoraLinear"] = lora_linear
    nn_module.LoraLinear = lora_linear
    _register_module_export(nn_module, "LoraLinear")

    zspace_projector = _resolve_rs_attr("nn.ZSpaceProjector") or _resolve_rs_attr(
        "ZSpaceProjector"
    )
    if zspace_projector is None:

        class ZSpaceProjector:  # pragma: no cover - constructor is intentionally failing
            """Import-safe placeholder for the native Z-space projector layer."""

            def __init__(self, *args: _Any, **kwargs: _Any) -> None:
                raise RuntimeError(
                    "spiraltorch.nn.ZSpaceProjector is not available in this build yet. "
                    "Use a SpiralTorch wheel/native extension that exposes the Rust ZSpaceProjector."
                )

        ZSpaceProjector.__module__ = nn_module.__name__
        ZSpaceProjector.__qualname__ = "ZSpaceProjector"
        zspace_projector = ZSpaceProjector

    globals()["ZSpaceProjector"] = zspace_projector
    nn_module.ZSpaceProjector = zspace_projector
    _register_module_export(nn_module, "ZSpaceProjector")

    def _metric_value(
        payload: _Any,
        names: _Iterable[str],
        default: float | None = None,
    ) -> float | None:
        for metric_name in names:
            value = None
            if isinstance(payload, _Mapping):
                value = payload.get(metric_name)
            else:
                try:
                    value = getattr(payload, metric_name)
                except Exception:
                    value = None
            if callable(value):
                try:
                    value = value()
                except Exception:
                    value = None
            if value is None:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if _math.isfinite(numeric):
                return numeric
        return default

    def _perplexity_value(payload: _Any, loss: float | None) -> float | None:
        value = _metric_value(
            payload,
            (
                "perplexity",
                "perplexity_mean",
                "mean_perplexity",
                "average_perplexity",
            ),
        )
        if value is not None:
            return value
        if loss is None:
            return None
        return float(_math.exp(min(max(loss, -80.0), 80.0)))

    def sparse_classification_delta(before: _Any, after: _Any) -> dict[str, float | None]:
        """Return improvement-oriented deltas for sparse classification metrics."""

        loss_names = ("average_loss", "loss", "loss_mean", "mean_loss")
        before_loss = _metric_value(before, loss_names)
        after_loss = _metric_value(after, loss_names)
        before_accuracy = _metric_value(
            before,
            ("accuracy", "accuracy_mean", "mean_accuracy", "average_accuracy"),
        )
        after_accuracy = _metric_value(
            after,
            ("accuracy", "accuracy_mean", "mean_accuracy", "average_accuracy"),
        )
        before_perplexity = _perplexity_value(before, before_loss)
        after_perplexity = _perplexity_value(after, after_loss)

        loss_delta = (
            before_loss - after_loss
            if before_loss is not None and after_loss is not None
            else 0.0
        )
        accuracy_delta = (
            after_accuracy - before_accuracy
            if before_accuracy is not None and after_accuracy is not None
            else 0.0
        )
        perplexity_delta = (
            before_perplexity - after_perplexity
            if before_perplexity is not None and after_perplexity is not None
            else 0.0
        )
        return {
            "loss_before": before_loss,
            "loss_after": after_loss,
            "loss_delta": float(loss_delta),
            "accuracy_before": before_accuracy,
            "accuracy_after": after_accuracy,
            "accuracy_delta": float(accuracy_delta),
            "perplexity_before": before_perplexity,
            "perplexity_after": after_perplexity,
            "perplexity_delta": float(perplexity_delta),
        }

    sparse_classification_delta.__module__ = nn_module.__name__
    globals()["sparse_classification_delta"] = sparse_classification_delta
    nn_module.sparse_classification_delta = sparse_classification_delta
    _register_module_export(nn_module, "sparse_classification_delta")

    save_json = _resolve_rs_attr("nn.save_json")
    load_json = _resolve_rs_attr("nn.load_json")
    save_bincode = _resolve_rs_attr("nn.save_bincode")
    load_bincode = _resolve_rs_attr("nn.load_bincode")
    if save_json is None or load_json is None or save_bincode is None or load_bincode is None:
        return

    def _weights_format(path: _Any) -> str:
        path_str = _os.fspath(path)
        lower = path_str.lower()
        if lower.endswith(".manifest.json"):
            return "manifest"
        suffix = _pathlib.Path(path_str).suffix.lower()
        if suffix == ".json":
            return "json"
        if suffix in {".bin", ".bincode", ".bc"}:
            return "bincode"
        raise ValueError(
            "unsupported weights extension (expected .json, .bin, .bincode, .bc, or .manifest.json)"
        )

    def _manifest_path(path: _pathlib.Path) -> _pathlib.Path:
        if path.name.lower().endswith(".manifest.json"):
            return path
        return path.with_suffix(".manifest.json")

    def _state_dict_entries(state: _Any) -> list[tuple[str, _Any]]:
        if isinstance(state, _Mapping):
            items = list(state.items())
        else:
            items = list(state)
        return [(str(name), tensor) for name, tensor in items]

    def _state_dict_summary(state: _Any) -> list[dict[str, _Any]]:
        summary: list[dict[str, _Any]] = []
        for name, tensor in _state_dict_entries(state):
            shape = None
            try:
                shape = list(tensor.shape())
            except Exception:
                rows = getattr(tensor, "rows", None)
                cols = getattr(tensor, "cols", None)
                if rows is not None and cols is not None:
                    shape = [int(rows), int(cols)]
            summary.append({"name": name, "shape": shape})
        return summary

    def save(path: _Any, target: _Any) -> None:
        path = _pathlib.Path(_os.fspath(path))
        fmt = _weights_format(path)
        if fmt == "manifest":
            raise ValueError("save() expects a weights path, not a manifest path")
        path.parent.mkdir(parents=True, exist_ok=True)

        state = None
        if hasattr(target, "state_dict"):
            state = target.state_dict()

        if fmt == "json":
            if state is not None:
                save_json(state, str(path))
            else:
                save_json(target, str(path))
        else:
            if state is not None:
                save_bincode(state, str(path))
            else:
                save_bincode(target, str(path))

        if state is None:
            return

        manifest = {
            "format_version": 1,
            "spiraltorch_version": __version__,
            "module_type": type(target).__name__,
            "weights": {
                "path": _os.path.relpath(str(path), str(_manifest_path(path).parent)),
                "format": fmt,
            },
            "state_dict": _state_dict_summary(state),
        }
        manifest_path = _manifest_path(path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as handle:
            _json.dump(manifest, handle, ensure_ascii=True, indent=2)

    def load(path: _Any, target: _Any | None = None, *, legacy_layouts: _Any = None) -> _Any:
        """Load weights. Supply verified per-name legacy_layouts only for untagged files."""
        path = _pathlib.Path(_os.fspath(path))
        fmt = _weights_format(path)
        if fmt == "manifest":
            with open(path, "r", encoding="utf-8") as handle:
                manifest = _json.load(handle)
            weights = manifest.get("weights", {})
            weights_path = weights.get("path")
            if not weights_path:
                raise ValueError("manifest is missing weights.path")
            weights_path = path.parent / weights_path
            fmt = weights.get("format") or _weights_format(weights_path)
            path = weights_path

        if fmt in ("json", "bincode"):
            restore = load_json if fmt == "json" else load_bincode
            options = {} if legacy_layouts is None else {"legacy_layouts": legacy_layouts}
            if target is None:
                return restore(None, str(path), **options)
            if hasattr(target, "load_state_dict"):
                state = restore(None, str(path), **options)
                target.load_state_dict(state)
                return None
            restore(target, str(path), **options)
            return None

        raise ValueError("unsupported weights format")

    nn_module.save = save
    nn_module.load = load
    _register_module_export(nn_module, "save")
    _register_module_export(nn_module, "load")


for _name, _doc in _PREDECLARED_SUBMODULES:
    _module = _ensure_submodule(_name, _doc)
    if _name in {"rl", "spiral_rl"} and _is_valid_rl_module(_module):
        _fq = f"{__name__}.{_name}"
        sys.modules[_fq] = _module
        setattr(sys.modules[__name__], _name, _module)
        globals()[_name] = _module
        continue
    if not isinstance(_module, _ForwardingModule):
        _fq = f"{__name__}.{_name}"
        _forward = _ForwardingModule(_fq, getattr(_module, "__doc__", _doc), _name)
        for _key, _value in vars(_module).items():
            if _key in {"__dict__", "__weakref__"}:
                continue
            if _key == "__name__":
                continue
            setattr(_forward, _key, _value)
        sys.modules[_fq] = _forward
        setattr(sys.modules[__name__], _name, _forward)
        globals()[_name] = _forward


_install_ops_helpers()
_install_plugin_helpers()
_install_ecosystem_helpers()
_install_nn_helpers()


_compat_children = {
    "torch": "PyTorch interoperability helpers",
    "jax": "JAX interoperability helpers",
    "tensorflow": "TensorFlow interoperability helpers",
}
for _child, _doc in _compat_children.items():
    _ensure_submodule(f"compat.{_child}", _doc)
_compat_module = globals().get("compat")
if isinstance(_compat_module, _types.ModuleType):
    _compat_exports = set(getattr(_compat_module, "__all__", ()))
    _compat_exports.update(_compat_children.keys())
    _compat_module.__all__ = sorted(_compat_exports)


_mirror_into_module(
    "inference",
    [
        "SafetyViolation","SafetyVerdict","AuditEvent","AuditLog",
        "InferenceResult","InferenceRuntime",
    ],
)


_mirror_into_module(
    "hpo",
    {
        "SearchLoop": ("PySearchLoop",),
    },
)


_mirror_into_module(
    "export",
    {
        "QatObserver": ("PyQatObserver",),
        "QuantizationReport": ("PyQuantizationReport",),
        "StructuredPruningReport": ("PyStructuredPruningReport",),
        "CompressionReport": ("PyCompressionReport",),
        "structured_prune": (),
        "compress_weights": (),
    },
)

_mirror_into_module(
    "optim",
    [
        "Amegagrad",
        "amegagrad",
        "Hypergrad",
        "Realgrad",
        "GradientSummary",
    ],
)


_mirror_into_module(
    "nn",
    {
        "Dataset": ("_NnDataset",),
        "DataLoader": ("_NnDataLoader",),
        "DataLoaderIter": ("_NnDataLoaderIter",),
        "ZConv": ("PyZConv",),
        "ZPooling": ("PyZPooling",),
        "from_samples": ("nn_from_samples", "dataset_from_samples"),
    },
)
_mirror_into_module(
    "frac",
    {
        "MellinLogGrid": ("frac.MellinLogGrid",),
        "MellinEvalPlan": ("frac.MellinEvalPlan",),
        "FractalFieldGenerator": ("frac.FractalFieldGenerator",),
        "LogZSeries": ("frac.LogZSeries",),
        "gl_coeffs_adaptive": ("frac.gl_coeffs_adaptive",),
        "fracdiff_gl_1d": ("frac.fracdiff_gl_1d",),
        "fft_radix2": ("frac.fft_radix2",),
        "fft_radix4": ("frac.fft_radix4",),
        "fft_complex32": ("frac.fft_complex32",),
        "fft_real": ("frac.fft_real",),
        "fractal_field_partial": (),
        "fractal_field_probe": (),
        "fractal_field_probe_to_zspace_partial": (),
        "log_z_series_partial": (),
        "log_z_series_probe": (),
        "log_z_series_probe_to_zspace_partial": (),
    },
)
_mirror_into_module(
    "geometry",
    [
        "build_geometry_probe_context",
        "build_geometry_probe_context_artifact",
        "geometry_probe_consensus_partial",
        "geometry_probe_summary",
        "geometry_probe_to_zspace_partial",
        "geometry_probes_to_zspace_partials",
        "load_geometry_probe_context_artifact",
        "write_geometry_probe_context_artifact",
    ],
    reexport=False,
)
_mirror_into_module(
    "scale_stack",
    [
        "scale_stack_probe",
        "scale_stack_probe_to_zspace_partial",
        "scalar_scale_stack_partial",
        "scalar_scale_stack_probe",
        "semantic_scale_stack_partial",
        "semantic_scale_stack_probe",
    ],
    reexport=False,
)
_mirror_into_module(
    "text",
    {
        "ContextualLagrangianGate": ("text.ContextualLagrangianGate",),
        "ContextualPulseFrame": ("text.ContextualPulseFrame",),
        "token_scale_stack": ("text.token_scale_stack",),
        "token_coherence_levels": ("text.token_coherence_levels",),
    },
)
_mirror_into_module(
    "safety",
    {
        "drl_default_thresholds": ("safety.drl_default_thresholds",),
        "drl_analyse_word": ("safety.drl_analyse_word",),
        "drl_analyze_word": ("safety.drl_analyze_word",),
        "drl_existence_load": ("safety.drl_existence_load",),
        "drl_safe_radii": ("safety.drl_safe_radii",),
        "drl_frame_hazard": ("safety.drl_frame_hazard",),
        "drl_trainer_penalty": ("safety.drl_trainer_penalty",),
        "drl_aggregate_penalty": ("safety.drl_aggregate_penalty",),
        "drl_frame_summary": ("safety.drl_frame_summary",),
    },
)
_mirror_into_module(
    "kv",
    {
        "kv_redis_available": ("kv.kv_redis_available",),
        "kv_choice_schema_fields": ("kv.kv_choice_schema_fields",),
        "kv_rank_choice_key": ("kv.kv_rank_choice_key",),
        "kv_choice_key_from_rank_plan": ("kv.kv_choice_key_from_rank_plan",),
        "kv_choice_from_rank_plan": ("kv.kv_choice_from_rank_plan",),
        "kv_json_set_options": ("kv.kv_json_set_options",),
        "kv_redis_set_json": ("kv.kv_redis_set_json",),
        "kv_redis_get_json": ("kv.kv_redis_get_json",),
        "kv_redis_set_choice": ("kv.kv_redis_set_choice",),
        "kv_redis_get_choice": ("kv.kv_redis_get_choice",),
        "kv_redis_push_choice": ("kv.kv_redis_push_choice",),
        "kv_redis_lrange_choice": ("kv.kv_redis_lrange_choice",),
    },
)
_mirror_into_module(
    "wgpu",
    {
        "WgpuMatmul": ("wgpu.WgpuMatmul",),
        "WgpuTensorDevice": ("wgpu.WgpuTensorDevice",),
        "WgpuTensor": ("wgpu.WgpuTensor",),
        "WgpuTensorSnapshot": ("wgpu.WgpuTensorSnapshot",),
        "WgpuAttentionGradients": ("wgpu.WgpuAttentionGradients",),
        "WgpuPointwiseInputs": ("wgpu.WgpuPointwiseInputs",),
        "WgpuPointwisePlan": ("wgpu.WgpuPointwisePlan",),
        "WgpuRank": ("wgpu.WgpuRank",),
        "wgpu_kernel_reports_available": ("wgpu.wgpu_kernel_reports_available",),
        "wgpu_kernel_catalog": ("wgpu.wgpu_kernel_catalog",),
        "wgpu_kernel_descriptor": ("wgpu.wgpu_kernel_descriptor",),
        "wgpu_rank_kernel_report": ("wgpu.wgpu_rank_kernel_report",),
        "wgpu_kernel_report_from_rank_plan": ("wgpu.wgpu_kernel_report_from_rank_plan",),
        "wgpu_softmax_kernel_report": ("wgpu.wgpu_softmax_kernel_report",),
    },
)
_mirror_into_module(
    "spiral_rl",
    {
        "stAgent": ("PyDqnAgent", "DqnAgent", "StAgent"),
        "PpoAgent": ("PyPpoAgent",),
        "SacAgent": ("PySacAgent",),
    },
)
_mirror_into_module(
    "rec",
    {
        "QueryPlan": ("PyQueryPlan",),
        "RecEpochReport": ("PyRecEpochReport",),
        "Recommender": ("PyRecommender",),
    },
)
_mirror_into_module(
    "telemetry",
    {
        "DashboardMetric": ("PyDashboardMetric",),
        "DashboardEvent": ("PyDashboardEvent",),
        "DashboardFrame": ("PyDashboardFrame",),
        "DashboardRing": ("PyDashboardRing",),
    },
)


_mirror_into_module(
    "compat",
    [
        "capture",
        "share",
    ],
    reexport=False,
)
_mirror_into_module(
    "compat.torch",
    {
        "to_torch": ("compat_to_torch", "to_torch"),
        "from_torch": ("compat_from_torch", "from_torch"),
    },
    reexport=False,
)
_mirror_into_module(
    "compat.jax",
    {
        "to_jax": ("compat_to_jax", "to_jax"),
        "from_jax": ("compat_from_jax", "from_jax"),
    },
    reexport=False,
)
_mirror_into_module(
    "compat.tensorflow",
    {
        "to_tensorflow": ("compat_to_tensorflow", "to_tensorflow"),
        "from_tensorflow": ("compat_from_tensorflow", "from_tensorflow"),
    },
    reexport=False,
)


_mirror_into_module(
    "zspace",
    [
        "ZMetrics",
        "ZSpaceTrainer",
        "z_metrics",
        "step_many",
        "stream_zspace_training",
        "inference_to_zmetrics",
        "ensure_zmetrics",
    ],
    reexport=False,
)
_mirror_into_module(
    "vision",
    [
        "ImageTensor",
        "TransformPipeline",
        "VisionSample",
        "TensorVisionDataset",
        "VisionBatch",
        "ResidentVisionBatch",
        "ResidentConvNeXtClassifier",
        "ConvNeXtForward",
        "ConvNeXtGradients",
        "ConvNeXtUpdate",
        "ConvNeXtCheckpointSnapshot",
        "ResidentVisionTrainer",
        "ResidentVisionSubmission",
        "ResidentVisionStepOutcome",
        "VisionTrainingCheckpointSnapshot",
        "VisionDataLoader",
        "VisionModel",
        "ChronoSnapshot",
        "ZSpaceStreamFrame",
        "StreamedVolume",
        "ZSpaceStreamFrameAggregator",
        "SpiralTorchVision",
        "TemporalResonanceBuffer",
        "SliceProfile",
        "vision_dataset_catalog",
        "vision_dataset_descriptor",
        "vision_model_catalog",
        "vision_model_descriptor",
        "vision_transform_audit_catalog",
        "vision_standard_classification_pipeline",
        "vision_create_classification_model",
        "vision_online_step",
        "stream_vision_training",
    ],
    reexport=False,
)
_mirror_into_module(
    "canvas",
    [
        "CanvasTransformer",
        "CanvasSnapshot",
        "apply_vision_update",
    ],
    reexport=False,
)


_mirror_into_module(
    "selfsup",
    {
        "info_nce": ("selfsup.info_nce",),
        "masked_mse": ("selfsup.masked_mse",),
    },
)


_mirror_into_module(
    "spiralk",
    {
        "SpiralKFftPlan": (),
        "MaxwellSpiralKBridge": (),
        "MaxwellSpiralKHint": (),
        "SpiralKContext": (),
        "SpiralKWilsonMetrics": (),
        "SpiralKHeuristicHint": (),
        "SpiralKAiRewriteConfig": (),
        "SpiralKAiRewritePrompt": (),
        "wilson_lower_bound": (),
        "should_rewrite": (),
        "synthesize_program": (),
        "rewrite_with_wilson": (),
        "rewrite_with_ai": (),
    },
    reexport=False,
)


_mirror_into_module(
    "planner",
    {
        "RankPlan": (),
        "RankAdaptationSelection": (),
        "RankAdaptationSession": (),
        "RANK_ADAPTATION_CONTRACT_VERSION": (),
        "RANK_ADAPTATION_SEMANTIC_OWNER": (),
        "plan": (),
        "plan_topk": (),
        "describe_device": (),
        "hip_probe": (),
        "mps_probe": (),
        "probe_gpu_path": (),
        "generate_plan_batch_ex": (),
    },
    reexport=False,
)


def _install_dataset_helpers() -> None:
    dataset_module = _ensure_submodule("dataset")
    dataset_module.BYTE_LM_VOCAB = 256
    _register_module_export(dataset_module, "BYTE_LM_VOCAB")

    def _byte_tensor(values: _Sequence[int]) -> _Any:
        rows = len(values)
        cols = int(dataset_module.BYTE_LM_VOCAB)
        data = [0.0] * (rows * cols)
        for row, value in enumerate(values):
            data[row * cols + int(value)] = 1.0
        return Tensor(rows, cols, data)

    def byte_lm_windows(text: str | bytes, context: int) -> list[tuple[_Any, _Any]]:
        context = int(context)
        if context <= 0:
            raise ValueError("context must be positive")
        raw = text if isinstance(text, bytes) else str(text).encode("utf-8")
        if len(raw) <= context:
            return []
        samples: list[tuple[_Any, _Any]] = []
        for start in range(len(raw) - context):
            window = raw[start : start + context + 1]
            samples.append((_byte_tensor(window[:-1]), _byte_tensor(window[1:])))
        return samples

    def byte_lm_corpus_windows(
        docs: _Iterable[str | bytes],
        context: int,
    ) -> list[tuple[_Any, _Any]]:
        samples: list[tuple[_Any, _Any]] = []
        for doc in docs:
            samples.extend(byte_lm_windows(doc, context))
        return samples

    def byte_lm_sample_stats(samples: _Iterable[tuple[_Any, _Any]]) -> dict[str, int]:
        sample_count = 0
        active_rows = 0
        target_rows = 0
        for input_tensor, target_tensor in samples:
            sample_count += 1
            active_rows += int(getattr(input_tensor, "rows", 0))
            target_rows += int(getattr(target_tensor, "rows", 0))
        return {
            "samples": sample_count,
            "active_rows": active_rows,
            "target_rows": target_rows,
        }

    def interleave_replay_samples(
        target_samples: _Iterable[tuple[_Any, _Any]],
        replay_samples: _Iterable[tuple[_Any, _Any]],
        *,
        target_per_replay: int = 1,
    ) -> list[tuple[_Any, _Any]]:
        target_per_replay = int(target_per_replay)
        if target_per_replay <= 0:
            raise ValueError("target_per_replay must be positive")
        replay = list(replay_samples)
        if not replay:
            return list(target_samples)
        mixed: list[tuple[_Any, _Any]] = []
        replay_index = 0
        for index, sample in enumerate(target_samples, start=1):
            mixed.append(sample)
            if index % target_per_replay == 0:
                mixed.append(replay[replay_index % len(replay)])
                replay_index += 1
        return mixed

    def from_vec(samples: _Iterable[tuple[_Any, _Any]]) -> _Any:
        if not _DATASET_NATIVE_AVAILABLE or _dataset is None:
            _require_dataset_native("spiraltorch.dataset.from_vec()")
        return _dataset.DataLoader.from_samples(list(samples))

    for helper_name, helper in {
        "byte_lm_windows": byte_lm_windows,
        "byte_lm_corpus_windows": byte_lm_corpus_windows,
        "byte_lm_sample_stats": byte_lm_sample_stats,
        "interleave_replay_samples": interleave_replay_samples,
        "from_vec": from_vec,
    }.items():
        helper.__module__ = dataset_module.__name__
        setattr(dataset_module, helper_name, helper)
        _register_module_export(dataset_module, helper_name)


_install_dataset_helpers()

_dataset = globals().get("dataset")
if isinstance(_dataset, _types.ModuleType):
    _DATASET_NATIVE_AVAILABLE = hasattr(_dataset, "Dataset") and hasattr(
        _dataset, "DataLoader"
    )
else:  # pragma: no cover - defensive
    _dataset = None
    _DATASET_NATIVE_AVAILABLE = False


class _RuntimeBackendUnavailableError(RuntimeError):
    """Internal control flow for an explicit native backend-readiness miss."""


class SpiralSession:
    """Python orchestration bound to one Rust-owned execution plan."""

    backend: str
    requested_backend: str
    effective_backend: str
    seed: int | None
    device: str
    device_preflight: _Dict[str, _Any]
    runtime_execution_plan_output_sha256: str

    def __init__(
        self,
        backend: str = "auto",
        seed: int | None = None,
        *,
        runtime_execution_plan: _Mapping[str, _Any] | None = None,
        accelerator_fallback: str | None = None,
        tensor_util_wgpu_min_values: int | None = None,
    ) -> None:
        self.backend = str(backend)
        self.seed = seed
        backend_label = str(backend).strip().lower()
        normalized_backend = (
            "cpu"
            if backend_label in {"faer", "simd", "cpu-simd", "naive"}
            else backend_label
        )

        if runtime_execution_plan is not None:
            if accelerator_fallback is not None or tensor_util_wgpu_min_values is not None:
                raise ValueError(
                    "runtime_execution_plan cannot be combined with execution-config overrides"
                )
            executable = require_executable_runtime_execution_plan(
                runtime_execution_plan
            )
            requested = str(executable["requested_backend"]).strip().lower()
            if normalized_backend not in {"", "auto", requested}:
                raise ValueError(
                    "backend does not match runtime_execution_plan.requested_backend: "
                    f"{normalized_backend!r} != {requested!r}"
                )
            init_backend(requested)
            request = executable.get("request")
            if not isinstance(request, _Mapping):
                raise RuntimeError("Rust execution plan omitted its canonical request")
            runtime_probe = request.get("runtime_probe")
            if not isinstance(runtime_probe, _Mapping):
                raise RuntimeError("Rust execution plan omitted its runtime probe")
            report = project_runtime_device_probe_contract(runtime_probe)
            self._install_runtime_execution_plan(executable, report)
            return

        execution_config = resolve_runtime_execution_config(
            accelerator_fallback=accelerator_fallback,
            tensor_util_wgpu_min_values=tensor_util_wgpu_min_values,
        )
        fallback = str(execution_config["accelerator_fallback"])
        min_values = int(execution_config["tensor_util_wgpu_min_values"])
        if backend_label in {"", "auto"}:
            try:
                executable, report = self._build_runtime_execution_plan(
                    "wgpu",
                    accelerator_fallback=fallback,
                    tensor_util_wgpu_min_values=min_values,
                )
            except _RuntimeBackendUnavailableError:
                if fallback == "forbid":
                    raise
                executable, report = self._build_runtime_execution_plan(
                    "cpu",
                    accelerator_fallback=fallback,
                    tensor_util_wgpu_min_values=min_values,
                )
        else:
            executable, report = self._build_runtime_execution_plan(
                normalized_backend,
                accelerator_fallback=fallback,
                tensor_util_wgpu_min_values=min_values,
            )
        self._install_runtime_execution_plan(executable, report)

    @staticmethod
    def _build_runtime_execution_plan(
        backend: str,
        *,
        accelerator_fallback: str,
        tensor_util_wgpu_min_values: int,
    ) -> tuple[_Dict[str, _Any], _Dict[str, _Any]]:
        initialized = init_backend(backend)
        if backend == "wgpu" and not initialized:
            raise _RuntimeBackendUnavailableError(
                "the Rust runtime reports that WGPU is unavailable"
            )
        _effective_backend, _device, report = _resolve_runtime_entry(backend)
        candidate = evaluate_runtime_execution_plan(
            report,
            accelerator_fallback=accelerator_fallback,
            tensor_util_wgpu_min_values=tensor_util_wgpu_min_values,
            component_resolution="deferred",
        )
        executable = require_executable_runtime_execution_plan(candidate)
        return executable, report

    def _install_runtime_execution_plan(
        self,
        plan_payload: _Mapping[str, _Any],
        report: _Mapping[str, _Any],
    ) -> None:
        plan = _copy.deepcopy(dict(plan_payload))
        preflight = _copy.deepcopy(dict(report))
        self._runtime_execution_plan = plan
        self.runtime_execution_plan_output_sha256 = str(plan["output_sha256"])
        self.requested_backend = str(plan["requested_backend"])
        self.effective_backend = str(plan["effective_backend"])
        self.device_preflight = preflight
        self.device = str(
            preflight.get("planner_route")
            or preflight.get("effective_backend")
            or self.effective_backend
        )

    @property
    def runtime_execution_plan(self) -> _Dict[str, _Any]:
        """Return an isolated copy of the committed Rust execution plan."""

        return _copy.deepcopy(self._runtime_execution_plan)

    @classmethod
    def from_runtime_execution_plan(
        cls,
        runtime_execution_plan: _Mapping[str, _Any],
        *,
        seed: int | None = None,
    ) -> "SpiralSession":
        return cls(
            backend="auto",
            seed=seed,
            runtime_execution_plan=runtime_execution_plan,
        )

    def dataset(self, samples: _Optional[_Iterable[_Tuple[_Any, _Any]]] = None):
        """Build a :mod:`spiraltorch.dataset` payload from in-memory samples.

        Each sample must provide an ``(input, target)`` tuple. SpiralTorch
        tensors are accepted directly; other objects are coerced eagerly via the
        native :class:`Tensor` constructor and, when available, the DLPack
        ``__dlpack__`` protocol. Streaming iterables such as generators are
        consumed exactly once while building the dataset. Non-sequence samples
        may yield two values lazily and will be unpacked without materialising
        the iterable.
        """

        if not _DATASET_NATIVE_AVAILABLE:
            _require_dataset_native("SpiralSession.dataset()")
        if samples is None:
            return _dataset.Dataset()
        if isinstance(samples, _dataset.Dataset):
            return samples
        if not isinstance(samples, _IterableABC):
            raise TypeError("samples must be an iterable of (input, target) pairs")

        dataset = _dataset.Dataset()
        push_sample = dataset.push

        for index, pair in enumerate(samples):
            if isinstance(pair, _SequenceABC):
                if len(pair) != 2:
                    raise TypeError(
                        "dataset samples must be (input, target) tuples; "
                        f"sample {index} has length {len(pair)}"
                    )
                input_obj, target_obj = pair[0], pair[1]
            else:
                if not isinstance(pair, _IterableABC):
                    raise TypeError(
                        "dataset samples must yield two values; "
                        f"sample {index} is {type(pair)!r}"
                    )

                pair_iter = iter(pair)
                try:
                    input_obj = next(pair_iter)
                except StopIteration:
                    raise TypeError(
                        "dataset samples must yield an input tensor; "
                        f"sample {index} ended before providing one"
                    ) from None

                try:
                    target_obj = next(pair_iter)
                except StopIteration:
                    raise TypeError(
                        "dataset samples must yield an (input, target) pair; "
                        f"sample {index} is missing the target tensor"
                    ) from None

                try:
                    extra = next(pair_iter)
                except StopIteration:
                    extra = None

                if extra is not None:
                    raise TypeError(
                        "dataset samples must yield exactly two values; "
                        f"sample {index} produced additional data"
                    )

            input_tensor = _session_require_tensor(
                input_obj, label=f"samples[{index}][0]"
            )
            target_tensor = _session_require_tensor(
                target_obj, label=f"samples[{index}][1]"
            )
            push_sample(input_tensor, target_tensor)

        return dataset

    def dataloader(
        self,
        samples: _Any,
        *,
        batch_size: int | None = None,
        shuffle: bool | int = False,
        seed: int | None = None,
        prefetch: int | None = None,
        max_rows: int | None = None,
    ):
        """Create a :class:`spiraltorch.dataset.DataLoader` wired to this session."""

        if not _DATASET_NATIVE_AVAILABLE:
            _require_dataset_native("SpiralSession.dataloader()")
        if isinstance(samples, _dataset.DataLoader):
            loader = samples
        else:
            dataset = self.dataset(samples)
            loader = dataset.loader()

        if shuffle:
            if isinstance(shuffle, bool):
                base_seed = seed if seed is not None else self.seed
            else:
                base_seed = int(shuffle)
            if base_seed is None:
                base_seed = 0
            loader = loader.shuffle(int(base_seed))

        if max_rows is not None:
            loader = loader.dynamic_batch_by_rows(int(max_rows))

        if batch_size is not None:
            loader = loader.batched(int(batch_size))

        if prefetch is not None:
            loader = loader.prefetch(int(prefetch))

        return loader

    def plan(self, kind: str, rows: int, cols: int, k: int):
        return plan(
            kind,
            rows,
            cols,
            k,
            runtime_execution_plan=self._runtime_execution_plan,
        )

    def plan_topk(self, rows: int, cols: int, k: int):
        return plan_topk(
            rows,
            cols,
            k,
            runtime_execution_plan=self._runtime_execution_plan,
        )

    def trainer(
        self,
        *,
        curvature: float = -1.0,
        hyper_learning_rate: float = 1e-2,
        fallback_learning_rate: float = 1e-2,
    ):
        """Create a native trainer bound to this session's exact plan."""

        nn_module = globals().get("nn")
        trainer_type = getattr(nn_module, "ModuleTrainer", None)
        if not callable(trainer_type):
            raise RuntimeError("SpiralSession.trainer() requires the native nn extension")
        trainer = trainer_type(
            backend=self.effective_backend,
            curvature=float(curvature),
            hyper_learning_rate=float(hyper_learning_rate),
            fallback_learning_rate=float(fallback_learning_rate),
        )
        trainer.bind_runtime_execution_plan(self._runtime_execution_plan)
        return trainer

    module_trainer = trainer

    def close(self) -> None:
        """Release any session-scoped resources (currently a no-op)."""


class HypergradSession(SpiralSession):
    """High-level wrapper around a Hypergrad tape plus a weights tensor."""

    hyper: _Any
    weights: _Any
    route: _Any | None

    def __init__(
        self,
        *shape_args: _Any,
        curvature: float | None = None,
        learning_rate: float = 0.05,
        backend: str = "auto",
        seed: int | None = None,
        shape: _Any | None = None,
        rows: _Any | None = None,
        cols: _Any | None = None,
        topos: _Any | None = None,
        weights: _Any | None = None,
        telemetry: bool = True,
        telemetry_bound: int = 128,
    ) -> None:
        super().__init__(backend=backend, seed=seed)
        if _rs is None or not callable(globals().get("hypergrad")):
            raise RuntimeError(
                "HypergradSession requires the compiled SpiralTorch extension. "
                "Install a wheel or build via `maturin develop -m bindings/st-py/Cargo.toml`."
            )

        self.learning_rate = float(learning_rate)
        self.telemetry_bound = int(telemetry_bound)

        effective = None if curvature is None else float(curvature)
        self.hyper = hypergrad(
            *shape_args,
            curvature=effective,
            learning_rate=self.learning_rate,
            shape=shape,
            rows=rows,
            cols=cols,
            topos=topos,
        )
        self.curvature = self.hyper.curvature() if effective is None else effective
        rows_out, cols_out = self.hyper.shape()

        tensor_type = _session_tensor_type()
        if tensor_type is None:
            raise RuntimeError("HypergradSession requires Tensor support in this build.")

        if weights is None:
            self.weights = tensor_type(rows_out, cols_out, [0.0] * (rows_out * cols_out))
        else:
            self.weights = _session_require_tensor(weights, label="weights")

        route_type = _safe_getattr(globals().get("telemetry"), "AtlasRoute")
        self.route = route_type() if telemetry and callable(route_type) else None

    def shape(self) -> tuple[int, int]:
        return self.hyper.shape()

    def zero_grad(self) -> None:
        self.hyper.reset()

    reset = zero_grad

    def accumulate_wave(self, wave: _Any) -> None:
        wave = _session_require_tensor(wave, label="wave")
        self.hyper.accumulate_wave(wave)

    def accumulate_pair(self, prediction: _Any, target: _Any) -> None:
        prediction = _session_require_tensor(prediction, label="prediction")
        target = _session_require_tensor(target, label="target")
        self.hyper.accumulate_pair(prediction, target)

    def summary(self) -> _Any:
        return self.hyper.summary()

    def _push_telemetry(self, metrics: _Mapping[str, float], note: str | None = None) -> None:
        if self.route is None:
            return
        frag_type = _safe_getattr(globals().get("telemetry"), "AtlasFragment")
        if not callable(frag_type):
            return

        frag = frag_type(timestamp=float(_time.time()))
        for name, value in metrics.items():
            frag.push_metric(str(name), float(value))
        if note:
            frag.push_note(str(note))
        frame = frag.to_frame()
        if frame is not None:
            self.route.push_bounded(frame, self.telemetry_bound)

    def step(self, weights: _Any | None = None, *, note: str | None = None) -> _Any:
        """Apply the current hypergrad gradient to weights and record telemetry."""

        if weights is None:
            weights = self.weights
        else:
            weights = _session_require_tensor(weights, label="weights")

        self.hyper.apply(weights)

        metrics: dict[str, float] = {}
        summary = self.hyper.summary()
        for name, getter in (
            ("hypergrad.l2", "l2"),
            ("hypergrad.mean_abs", "mean_abs"),
            ("hypergrad.count", "count"),
        ):
            fn = getattr(summary, getter, None)
            if callable(fn):
                try:
                    metrics[name] = float(fn())
                except Exception:
                    pass
        lr_fn = getattr(self.hyper, "learning_rate", None)
        if callable(lr_fn):
            try:
                metrics["hypergrad.learning_rate"] = float(lr_fn())
            except Exception:
                pass

        self._push_telemetry(metrics, note=note)
        return weights


class AmegagradSession(SpiralSession):
    """High-level wrapper around `optim.Amegagrad` + optional Z-space trainer."""

    opt: Amegagrad
    hyper: _Any
    real: _Any
    weights: _Any
    ztrainer: _Any | None
    route: _Any | None

    def __init__(
        self,
        *shape_args: _Any,
        curvature: float = -1.0,
        hyper_learning_rate: float = 0.05,
        real_learning_rate: float = 0.01,
        backend: str = "auto",
        seed: int | None = None,
        shape: _Any | None = None,
        rows: _Any | None = None,
        cols: _Any | None = None,
        topos: _Any | None = None,
        gain: float = 1.0,
        topos_control_gain: float | None = None,
        topos_observed_depth: int | None = None,
        topos_visited_volume: int | None = None,
        weights: _Any | None = None,
        z_dim: int = 4,
        z_lr: float = 0.05,
        z_lam_frac: float = 0.05,
        telemetry: bool = True,
        telemetry_bound: int = 128,
    ) -> None:
        super().__init__(backend=backend, seed=seed)

        self.opt = Amegagrad(
            *shape_args,
            curvature=float(curvature),
            hyper_learning_rate=float(hyper_learning_rate),
            real_learning_rate=float(real_learning_rate),
            shape=shape,
            rows=rows,
            cols=cols,
            topos=topos,
            gain=float(gain),
            topos_control_gain=topos_control_gain,
            topos_observed_depth=topos_observed_depth,
            topos_visited_volume=topos_visited_volume,
        )
        self.hyper = self.opt.hyper
        self.real = self.opt.real

        tensor_type = _session_tensor_type()
        if tensor_type is None:
            raise RuntimeError("AmegagradSession requires Tensor support in this build.")
        rows_out, cols_out = self.opt.shape()
        if weights is None:
            self.weights = tensor_type(rows_out, cols_out, [0.0] * (rows_out * cols_out))
        else:
            self.weights = _session_require_tensor(weights, label="weights")

        ztrainer_type = globals().get("ZSpaceTrainer")
        self.ztrainer = (
            ztrainer_type(z_dim=int(z_dim), lr=float(z_lr), lam_frac=float(z_lam_frac))
            if isinstance(ztrainer_type, type)
            else None
        )

        route_type = _safe_getattr(globals().get("telemetry"), "AtlasRoute")
        self.route = route_type() if telemetry and callable(route_type) else None
        self.telemetry_bound = int(telemetry_bound)
        self._step_index = 0
        self._last_step_metrics: dict[str, float] = {}

    def shape(self) -> tuple[int, int]:
        return self.opt.shape()

    @property
    def last_step_metrics(self) -> _Mapping[str, float]:
        """Numeric metrics emitted by the most recent AmegagradSession step."""

        return dict(self._last_step_metrics)

    def zero_grad(self) -> None:
        self.opt.zero_grad()

    reset = zero_grad

    def _realgrad_metrics(self, *, include_mean_abs: bool = False) -> dict[str, float]:
        metrics: dict[str, float] = {}
        summary = self.real.summary()
        getters = [("realgrad.l2", "l2")]
        if include_mean_abs:
            getters.extend(
                [
                    ("realgrad.mean_abs", "mean_abs"),
                    ("realgrad.count", "count"),
                ]
            )
        for name, getter in getters:
            fn = getattr(summary, getter, None)
            if callable(fn):
                try:
                    metrics[name] = float(fn())
                except Exception:
                    pass
        return metrics

    def _optimizer_learning_rate_metrics(self) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for prefix, tape in (("hypergrad", self.hyper), ("realgrad", self.real)):
            lr_fn = getattr(tape, "learning_rate", None)
            if callable(lr_fn):
                try:
                    metrics[f"{prefix}.learning_rate"] = float(lr_fn())
                except Exception:
                    pass
        return metrics

    def _topos_metrics(self) -> dict[str, float]:
        telemetry_fn = getattr(self.opt, "topos_telemetry_payload", None)
        if not callable(telemetry_fn):
            return {}
        try:
            telemetry = telemetry_fn()
        except Exception:
            return {}
        metrics: dict[str, float] = {}
        if isinstance(telemetry, _Mapping):
            for key, value in telemetry.items():
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                if _math.isfinite(numeric):
                    metrics[str(key)] = numeric
        return metrics

    def _finish_step_metrics(
        self,
        metrics: dict[str, float],
        *,
        z_loss: float | None,
        note: str | None,
    ) -> dict[str, float]:
        if z_loss is not None:
            metrics["zspace.loss"] = float(z_loss)
        metrics.update(self._optimizer_learning_rate_metrics())
        metrics.update(self._topos_metrics())
        self._step_index += 1
        self._last_step_metrics = dict(metrics)
        self._push_telemetry(metrics, note=note)
        return dict(metrics)

    def trainer_trace_payload(
        self,
        *,
        step: int | None = None,
        metrics: _Mapping[str, float] | None = None,
    ) -> dict[str, _Any]:
        """Return a `TrainerStep` payload compatible with trainer trace summaries."""

        used_metrics = dict(self._last_step_metrics if metrics is None else metrics)
        used_step = self._step_index if step is None else int(step)
        return {
            "step": used_step,
            "metrics": {"extra": used_metrics},
        }

    def trainer_trace_event(
        self,
        *,
        step: int | None = None,
        event_type: str = "TrainerStep",
        metrics: _Mapping[str, float] | None = None,
    ) -> dict[str, _Any]:
        """Return a JSONL-ready trainer trace event for the latest step."""

        return {
            "type": str(event_type),
            "ts": float(_time.time()),
            "payload": self.trainer_trace_payload(step=step, metrics=metrics),
        }

    def write_trainer_trace_event(
        self,
        path: str | _os.PathLike[str],
        *,
        step: int | None = None,
        event_type: str = "TrainerStep",
        mode: str = "a",
        metrics: _Mapping[str, float] | None = None,
    ) -> str:
        """Append the latest step as a trainer trace JSONL event."""

        out_path = _pathlib.Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        record = self.trainer_trace_event(
            step=step,
            event_type=event_type,
            metrics=metrics,
        )
        open_mode = "w" if mode == "w" else "a"
        with out_path.open(open_mode, encoding="utf-8") as handle:
            handle.write(_json.dumps(record, ensure_ascii=False) + "\n")
        return str(out_path)

    def _push_telemetry(self, metrics: _Mapping[str, float], note: str | None = None) -> None:
        if self.route is None:
            return
        frag_type = _safe_getattr(globals().get("telemetry"), "AtlasFragment")
        if not callable(frag_type):
            return

        frag = frag_type(timestamp=float(_time.time()))
        for name, value in metrics.items():
            frag.push_metric(str(name), float(value))
        if note:
            frag.push_note(str(note))
        frame = frag.to_frame()
        if frame is not None:
            self.route.push_bounded(frame, self.telemetry_bound)

    def _zspace_step(self) -> float | None:
        if self.ztrainer is None:
            return None
        summary = self.real.summary()
        metrics: dict[str, _Any] = {"gradient": self.real.gradient()}
        for name, getter in (
            ("speed", "mean_abs"),
            ("memory", "l2"),
        ):
            fn = getattr(summary, getter, None)
            if callable(fn):
                try:
                    metrics[name] = float(fn())
                except Exception:
                    pass
        if "memory" in metrics:
            metrics["stability"] = 1.0 / (1.0 + float(metrics["memory"]))
        try:
            return float(self.ztrainer.step(metrics))
        except Exception:
            return None

    def step_wave(
        self,
        wave: _Any,
        *,
        tune: bool = True,
        gain: float | None = None,
        control: _Any | None = None,
        use_topos: bool | None = None,
        topos_hints: _Mapping[str, _Any] | None = None,
        observed_depth: int | None = None,
        visited_volume: int | None = None,
        note: str | None = None,
    ) -> _Any:
        self.opt.zero_grad()
        self.opt.accumulate_wave(wave)
        z_loss = self._zspace_step()
        control_obj = self.opt.desire_control(gain=gain) if control is None else control
        step_metrics = self._realgrad_metrics(include_mean_abs=True)
        self.opt.step(
            self.weights,
            tune=tune,
            gain=gain,
            control=control_obj,
            use_topos=use_topos,
            topos_hints=topos_hints,
            observed_depth=observed_depth,
            visited_volume=visited_volume,
        )

        self._finish_step_metrics(
            step_metrics,
            z_loss=z_loss,
            note=note,
        )
        return self.weights

    def step_pair(
        self,
        prediction: _Any,
        target: _Any,
        *,
        tune: bool = True,
        gain: float | None = None,
        control: _Any | None = None,
        use_topos: bool | None = None,
        topos_hints: _Mapping[str, _Any] | None = None,
        observed_depth: int | None = None,
        visited_volume: int | None = None,
        note: str | None = None,
    ) -> _Any:
        self.opt.zero_grad()
        self.opt.accumulate_pair(prediction, target)
        z_loss = self._zspace_step()
        control_obj = self.opt.desire_control(gain=gain) if control is None else control
        step_metrics = self._realgrad_metrics()
        self.opt.step(
            self.weights,
            tune=tune,
            gain=gain,
            control=control_obj,
            use_topos=use_topos,
            topos_hints=topos_hints,
            observed_depth=observed_depth,
            visited_volume=visited_volume,
        )

        self._finish_step_metrics(
            step_metrics,
            z_loss=z_loss,
            note=note,
        )
        return self.weights

    def step_text(
        self,
        encoder: _Any,
        text: str,
        *,
        tune: bool = True,
        gain: float | None = None,
        control: _Any | None = None,
        use_topos: bool | None = None,
        topos_hints: _Mapping[str, _Any] | None = None,
        observed_depth: int | None = None,
        visited_volume: int | None = None,
        note: str | None = None,
    ) -> _Any:
        self.opt.zero_grad()
        self.opt.absorb_text(encoder, str(text))
        z_loss = self._zspace_step()
        control_obj = self.opt.desire_control(gain=gain) if control is None else control
        step_metrics = self._realgrad_metrics()
        self.opt.step(
            self.weights,
            tune=tune,
            gain=gain,
            control=control_obj,
            use_topos=use_topos,
            topos_hints=topos_hints,
            observed_depth=observed_depth,
            visited_volume=visited_volume,
        )

        self._finish_step_metrics(
            step_metrics,
            z_loss=z_loss,
            note=note,
        )
        return self.weights


def hypergrad_session(*shape_args: _Any, **kwargs: _Any) -> HypergradSession:
    """Create a HypergradSession (Hypergrad + weights) for quick loops."""

    return HypergradSession(*shape_args, **kwargs)


def amegagrad_session(*shape_args: _Any, **kwargs: _Any) -> AmegagradSession:
    """Create an AmegagradSession (Hypergrad + Realgrad + weights) for quick loops."""

    return AmegagradSession(*shape_args, **kwargs)


@_dataclass(frozen=True)
class CanvasZSpacePatch:
    relation: "Tensor"
    coherence: float
    tension: float
    depth: int
    weight: float

    def to_dict(self) -> _Dict[str, _Any]:
        return {
            "relation": self.relation,
            "coherence": self.coherence,
            "tension": self.tension,
            "depth": self.depth,
            "weight": self.weight,
        }


@_dataclass(frozen=True)
class CanvasWasmTrail:
    curvature: float
    width: int
    height: int
    samples: "Tensor"

    def to_dict(self) -> _Dict[str, _Any]:
        return {
            "curvature": self.curvature,
            "width": self.width,
            "height": self.height,
            "samples": self.samples,
        }


def _coerce_canvas_patch(payload: _Mapping[str, _Any]) -> CanvasZSpacePatch:
    return CanvasZSpacePatch(
        relation=payload["relation"],
        coherence=float(payload["coherence"]),
        tension=float(payload["tension"]),
        depth=int(payload["depth"]),
        weight=float(payload["weight"]),
    )


def emit_zspace_patch_dict(
    projector: _Any,
    *,
    coherence: float = 1.0,
    tension: float = 1.0,
    depth: int = 0,
) -> _Dict[str, _Any]:
    """Emit a canvas loopback patch as a plain dict."""

    if not hasattr(projector, "emit_zspace_patch"):
        raise TypeError("projector must provide emit_zspace_patch()")
    payload = projector.emit_zspace_patch(
        coherence=float(coherence),
        tension=float(tension),
        depth=int(depth),
    )
    if not isinstance(payload, _Mapping):
        raise TypeError("emit_zspace_patch() must return a mapping")
    return dict(payload)


def emit_zspace_patch_packet(
    projector: _Any,
    *,
    coherence: float = 1.0,
    tension: float = 1.0,
    depth: int = 0,
) -> CanvasZSpacePatch:
    """Emit a canvas loopback patch as a typed packet."""

    return _coerce_canvas_patch(
        emit_zspace_patch_dict(
            projector,
            coherence=coherence,
            tension=tension,
            depth=depth,
        )
    )


def emit_wasm_trail_dict(projector: _Any, curvature: float = 1.0) -> _Dict[str, _Any]:
    """Emit a canvas AR/WebGPU trail payload as a plain dict."""

    if not hasattr(projector, "emit_wasm_trail"):
        raise TypeError("projector must provide emit_wasm_trail()")
    payload = projector.emit_wasm_trail(float(curvature))
    if not isinstance(payload, _Mapping):
        raise TypeError("emit_wasm_trail() must return a mapping")
    return dict(payload)


def emit_wasm_trail_packet(projector: _Any, curvature: float = 1.0) -> CanvasWasmTrail:
    """Emit a canvas AR/WebGPU trail payload as a typed packet."""

    payload = emit_wasm_trail_dict(projector, curvature)
    return CanvasWasmTrail(
        curvature=float(payload["curvature"]),
        width=int(payload["width"]),
        height=int(payload["height"]),
        samples=payload["samples"],
    )


@_dataclass(frozen=True)
class AtlasMetric:
    name: str
    value: float
    district: str | None = None


class AtlasFrame:
    def __init__(
        self,
        metrics: _Sequence[AtlasMetric],
        *,
        notes: _Sequence[str] | None = None,
        timestamp: float | None = None,
    ) -> None:
        self._metrics = list(metrics)
        self._notes = [str(note) for note in (notes or ())]
        self._timestamp = float(_time.time()) if timestamp is None else float(timestamp)

    @staticmethod
    def from_metrics(
        metrics: _Mapping[str, float],
        *,
        timestamp: float | None = None,
    ) -> "AtlasFrame":
        items = [
            AtlasMetric(name=str(name), value=float(value), district=None)
            for name, value in metrics.items()
        ]
        return AtlasFrame(items, timestamp=timestamp)

    @property
    def timestamp(self) -> float:
        return self._timestamp

    def metric_value(self, name: str) -> float | None:
        needle = str(name)
        for metric in reversed(self._metrics):
            if metric.name == needle:
                return metric.value
        return None

    def metrics_with_prefix(self, prefix: str) -> _List[AtlasMetric]:
        prefix = str(prefix)
        return [metric for metric in self._metrics if metric.name.startswith(prefix)]

    def metrics(self) -> _List[AtlasMetric]:
        return list(self._metrics)

    def notes(self) -> _List[str]:
        return list(self._notes)

    def districts(self) -> _List[_Dict[str, object]]:
        counts: _Dict[str, int] = {}
        for metric in self._metrics:
            district = metric.district or ""
            counts[district] = counts.get(district, 0) + 1
        return [
            {"district": district, "metric_count": count}
            for district, count in sorted(counts.items())
        ]


class AtlasFragment:
    def __init__(self, timestamp: float | None = None) -> None:
        self._timestamp = None if timestamp is None else float(timestamp)
        self._metrics: _List[AtlasMetric] = []
        self._notes: _List[str] = []

    @property
    def timestamp(self) -> float | None:
        return self._timestamp

    def set_timestamp(self, timestamp: float) -> None:
        self._timestamp = float(timestamp)

    def is_empty(self) -> bool:
        return not self._metrics and not self._notes

    def push_metric(self, name: str, value: float, district: str | None = None) -> None:
        self._metrics.append(
            AtlasMetric(name=str(name), value=float(value), district=None if district is None else str(district))
        )

    def push_note(self, note: str) -> None:
        self._notes.append(str(note))

    def metrics(self) -> _List[AtlasMetric]:
        return list(self._metrics)

    def notes(self) -> _List[str]:
        return list(self._notes)

    def to_frame(self) -> AtlasFrame | None:
        if self.is_empty():
            return None
        return AtlasFrame(
            self._metrics,
            notes=self._notes,
            timestamp=self._timestamp,
        )


class AtlasRoute:
    def __init__(self) -> None:
        self._frames: _List[AtlasFrame] = []

    def is_empty(self) -> bool:
        return not self._frames

    def len(self) -> int:
        return len(self._frames)

    def __len__(self) -> int:
        return len(self._frames)

    def latest_timestamp(self) -> float | None:
        if not self._frames:
            return None
        return self._frames[-1].timestamp

    def push_bounded(self, frame: AtlasFrame, bound: int) -> None:
        self._frames.append(frame)
        limit = max(1, int(bound))
        if len(self._frames) > limit:
            del self._frames[:-limit]

    def summary(self) -> _Dict[str, object]:
        latest_notes: _List[str] = []
        for frame in reversed(self._frames):
            for note in reversed(frame.notes()):
                latest_notes.append(note)
                if len(latest_notes) >= 8:
                    break
            if len(latest_notes) >= 8:
                break
        latest_notes.reverse()
        return {
            "frames": len(self._frames),
            "total_notes": sum(len(frame.notes()) for frame in self._frames),
            "latest_notes": latest_notes,
        }

    def perspective_for(
        self,
        district: str,
        focus_prefixes: _Optional[_Sequence[str]] = None,
    ) -> _Optional[_Dict[str, object]]:
        def _atlas_mean(values: _Sequence[float]) -> float:
            if not values:
                return 0.0
            return float(sum(values)) / float(len(values))

        target_district = str(district)
        prefixes = [
            str(prefix)
            for prefix in (focus_prefixes or ())
            if isinstance(prefix, str) and prefix
        ]
        series: _Dict[str, _List[float]] = {}
        coverage = 0

        for frame in self._frames:
            matched = False
            for metric in frame.metrics():
                metric_district = metric.district or target_district
                if metric_district != target_district:
                    continue
                if prefixes and not any(metric.name.startswith(prefix) for prefix in prefixes):
                    continue
                series.setdefault(metric.name, []).append(float(metric.value))
                matched = True
            if matched:
                coverage += 1

        if not series:
            return None

        focus: _List[_Dict[str, object]] = []
        for name, values in series.items():
            mean_value = _atlas_mean(values)
            latest = values[-1]
            previous = values[-2] if len(values) > 1 else values[-1]
            delta = latest - previous if len(values) > 1 else 0.0
            diffs = [curr - prev for prev, curr in zip(values, values[1:])]
            momentum = _atlas_mean(diffs) if diffs else 0.0
            variance = _atlas_mean([(value - mean_value) ** 2 for value in values])
            std_dev = _math.sqrt(max(0.0, variance))
            focus.append(
                {
                    "name": name,
                    "coverage": len(values),
                    "mean": mean_value,
                    "latest": latest,
                    "delta": delta,
                    "momentum": momentum,
                    "std_dev": std_dev,
                }
            )

        focus.sort(
            key=lambda item: (
                -int(item["coverage"]),
                -abs(float(item["latest"])),
                str(item["name"]),
            )
        )
        mean_value = _atlas_mean([float(item["mean"]) for item in focus])
        latest_value = _atlas_mean([float(item["latest"]) for item in focus])
        delta_value = _atlas_mean([float(item["delta"]) for item in focus])
        momentum_value = _atlas_mean([float(item["momentum"]) for item in focus])
        volatility = _atlas_mean([float(item["std_dev"]) for item in focus])
        stability = 1.0 / (1.0 + max(0.0, volatility))
        guidance = ""
        if focus:
            guidance = f"watch {focus[0]['name']}"

        return {
            "district": target_district,
            "coverage": coverage,
            "mean": mean_value,
            "latest": latest_value,
            "delta": delta_value,
            "momentum": momentum_value,
            "volatility": volatility,
            "stability": stability,
            "guidance": guidance,
            "focus": focus,
        }

    def beacons(self, limit: int = 8) -> _List[_Dict[str, object]]:
        count = max(0, int(limit))
        selected = self._frames[-count:] if count else []
        return [
            {
                "timestamp": frame.timestamp,
                "metrics": [
                    {"name": metric.name, "value": metric.value, "district": metric.district}
                    for metric in frame.metrics()
                ],
                "notes": frame.notes(),
            }
            for frame in selected
        ]


@_dataclass(frozen=True)
class AtlasMetricFocus:
    name: str
    coverage: int
    mean: float
    latest: float
    delta: float
    momentum: float
    std_dev: float


@_dataclass(frozen=True)
class AtlasPerspective:
    district: str
    coverage: int
    mean: float
    latest: float
    delta: float
    momentum: float
    volatility: float
    stability: float
    guidance: str
    focus: _List[AtlasMetricFocus]

    def to_dict(self) -> _Dict[str, _Any]:
        return {
            "district": self.district,
            "coverage": self.coverage,
            "mean": self.mean,
            "latest": self.latest,
            "delta": self.delta,
            "momentum": self.momentum,
            "volatility": self.volatility,
            "stability": self.stability,
            "guidance": self.guidance,
            "focus": [metric.__dict__.copy() for metric in self.focus],
        }


def _coerce_atlas_focus(payload: _Mapping[str, _Any]) -> AtlasMetricFocus:
    return AtlasMetricFocus(
        name=str(payload["name"]),
        coverage=int(payload["coverage"]),
        mean=float(payload["mean"]),
        latest=float(payload["latest"]),
        delta=float(payload["delta"]),
        momentum=float(payload["momentum"]),
        std_dev=float(payload["std_dev"]),
    )


def _coerce_atlas_perspective(payload: _Mapping[str, _Any]) -> AtlasPerspective:
    focus = payload.get("focus", [])
    focus_items: _List[AtlasMetricFocus] = []
    if isinstance(focus, _SequenceABC):
        for entry in focus:
            if isinstance(entry, _Mapping):
                focus_items.append(_coerce_atlas_focus(entry))
    return AtlasPerspective(
        district=str(payload.get("district", "")),
        coverage=int(payload.get("coverage", 0)),
        mean=float(payload.get("mean", 0.0)),
        latest=float(payload.get("latest", 0.0)),
        delta=float(payload.get("delta", 0.0)),
        momentum=float(payload.get("momentum", 0.0)),
        volatility=float(payload.get("volatility", 0.0)),
        stability=float(payload.get("stability", 0.0)),
        guidance=str(payload.get("guidance", "")),
        focus=focus_items,
    )


def perspective_for_dict(
    route: _Any,
    district: str,
    focus_prefixes: _Optional[_Sequence[str]] = None,
) -> _Optional[_Dict[str, _Any]]:
    """Fetch an atlas district perspective as a plain dict."""

    if not hasattr(route, "perspective_for"):
        raise TypeError("route must provide perspective_for()")
    prefixes = list(focus_prefixes) if focus_prefixes else None
    payload = route.perspective_for(str(district), prefixes)
    if payload is None:
        return None
    if not isinstance(payload, _Mapping):
        raise TypeError("perspective_for() must return a mapping or None")
    return dict(payload)


def perspective_for_packet(
    route: _Any,
    district: str,
    focus_prefixes: _Optional[_Sequence[str]] = None,
) -> _Optional[AtlasPerspective]:
    """Fetch an atlas district perspective as a typed packet."""

    payload = perspective_for_dict(route, district, focus_prefixes)
    if payload is None:
        return None
    return _coerce_atlas_perspective(payload)


try:
    _canvas_module = globals().get("canvas")
    if isinstance(_canvas_module, _types.ModuleType):
        _canvas_module.CanvasZSpacePatch = CanvasZSpacePatch
        _register_module_export(_canvas_module, "CanvasZSpacePatch")
        _canvas_module.CanvasWasmTrail = CanvasWasmTrail
        _register_module_export(_canvas_module, "CanvasWasmTrail")
        _canvas_module.emit_zspace_patch_dict = emit_zspace_patch_dict
        _register_module_export(_canvas_module, "emit_zspace_patch_dict")
        _canvas_module.emit_zspace_patch_packet = emit_zspace_patch_packet
        _register_module_export(_canvas_module, "emit_zspace_patch_packet")
        _canvas_module.emit_wasm_trail_dict = emit_wasm_trail_dict
        _register_module_export(_canvas_module, "emit_wasm_trail_dict")
        _canvas_module.emit_wasm_trail_packet = emit_wasm_trail_packet
        _register_module_export(_canvas_module, "emit_wasm_trail_packet")

    _telemetry_module = globals().get("telemetry")
    if isinstance(_telemetry_module, _types.ModuleType):
        if not hasattr(_telemetry_module, "AtlasMetric"):
            _telemetry_module.AtlasMetric = AtlasMetric
            _register_module_export(_telemetry_module, "AtlasMetric")
        if not hasattr(_telemetry_module, "AtlasFrame"):
            _telemetry_module.AtlasFrame = AtlasFrame
            _register_module_export(_telemetry_module, "AtlasFrame")
        if not hasattr(_telemetry_module, "AtlasFragment"):
            _telemetry_module.AtlasFragment = AtlasFragment
            _register_module_export(_telemetry_module, "AtlasFragment")
        if not hasattr(_telemetry_module, "AtlasRoute"):
            _telemetry_module.AtlasRoute = AtlasRoute
            _register_module_export(_telemetry_module, "AtlasRoute")
        _telemetry_module.AtlasMetricFocus = AtlasMetricFocus
        _register_module_export(_telemetry_module, "AtlasMetricFocus")
        _telemetry_module.AtlasPerspective = AtlasPerspective
        _register_module_export(_telemetry_module, "AtlasPerspective")
        _telemetry_module.perspective_for_dict = perspective_for_dict
        _register_module_export(_telemetry_module, "perspective_for_dict")
        _telemetry_module.perspective_for_packet = perspective_for_packet
        _register_module_export(_telemetry_module, "perspective_for_packet")
except Exception:
    pass


_EXTRAS.append("SpiralSession")
_EXTRAS.extend(
    [
        "HypergradSession",
        "AmegagradSession",
        "hypergrad_session",
        "amegagrad_session",
    ]
)
_EXTRAS.extend(
    [
        "ZSpaceControlGradient",
        "ZSpaceDecoded",
        "ZSpaceInference",
        "ZSpacePosterior",
        "ZSpacePartialBundle",
        "ZSpaceTelemetryFrame",
        "ZSpaceInferenceRuntime",
        "ZSpaceInferencePipeline",
        "ZSPACE_CANONICAL_METRIC_GRADIENT_BASIS",
        "ZSPACE_POSTERIOR_LATENT_GRADIENT_BASIS",
        "zspace_posterior_decode",
        "zspace_posterior_project",
        "zspace_coherence_distribution_witness",
        "validate_zspace_coherence_distribution_witness",
        "zspace_coherence_project",
        "decode_zspace_embedding",
        "infer_from_partial",
        "infer_with_partials",
        "compile_inference",
        "blend_zspace_partials",
        "zspace_partial_fusion",
        "zspace_metric_gradient_projection",
        "zspace_telemetry_fusion",
        "training_telemetry_projection",
        "zspace_concept_diffusion",
        "zspace_free_energy",
        "ZSPACE_META_OBJECTIVE_FORMULA",
        "ZSPACE_META_OPTIMIZER_CONTRACT_VERSION",
        "ZSPACE_META_OPTIMIZER_KIND",
        "ZSPACE_META_OPTIMIZER_SEMANTIC_BACKEND",
        "ZSPACE_META_OPTIMIZER_SEMANTIC_OWNER",
        "ZSPACE_OPTIMIZER_FEEDBACK_CONTRACT_VERSION",
        "ZSPACE_OPTIMIZER_FEEDBACK_CONTROL_RULE",
        "ZSPACE_OPTIMIZER_FEEDBACK_KIND",
        "ZSPACE_OPTIMIZER_FEEDBACK_SEMANTIC_BACKEND",
        "ZSPACE_OPTIMIZER_FEEDBACK_SEMANTIC_OWNER",
        "ZSPACE_PARAMETER_CONTROL_CONTRACT_VERSION",
        "ZSPACE_PARAMETER_CONTROL_KIND",
        "ZSPACE_PARAMETER_CONTROL_MAX_LEARNING_RATE_SCALE",
        "ZSPACE_PARAMETER_CONTROL_MIN_LEARNING_RATE_SCALE",
        "ZSPACE_PARAMETER_CONTROL_SEMANTIC_BACKEND",
        "ZSPACE_PARAMETER_CONTROL_SEMANTIC_OWNER",
        "ZSPACE_PARAMETER_TRAJECTORY_CONTRACT_VERSION",
        "ZSPACE_PARAMETER_TRAJECTORY_DOSE_PRESERVING_COMPLEMENT_RULE",
        "ZSPACE_PARAMETER_TRAJECTORY_KIND",
        "ZSPACE_PARAMETER_TRAJECTORY_POLICIES",
        "ZSPACE_PARAMETER_TRAJECTORY_POLICY_CONTRACT_VERSION",
        "ZSPACE_PARAMETER_TRAJECTORY_POLICY_KIND",
        "ZSPACE_PARAMETER_TRAJECTORY_POLICY_SEMANTIC_BACKEND",
        "ZSPACE_PARAMETER_TRAJECTORY_POLICY_SEMANTIC_OWNER",
        "ZSPACE_PARAMETER_TRAJECTORY_SEMANTIC_BACKEND",
        "ZSPACE_PARAMETER_TRAJECTORY_SEMANTIC_OWNER",
        "ZSPACE_POLARITY_EVIDENCE_AGGREGATION_RULE",
        "ZSPACE_POLARITY_EVIDENCE_CONTRACT_VERSION",
        "ZSPACE_POLARITY_EVIDENCE_CONTRAST_RULE",
        "ZSPACE_POLARITY_EVIDENCE_KIND",
        "ZSPACE_POLARITY_EVIDENCE_MAX_SAFE_SEED",
        "ZSPACE_POLARITY_EVIDENCE_SEMANTIC_BACKEND",
        "ZSPACE_POLARITY_EVIDENCE_SEMANTIC_OWNER",
        "validate_zspace_parameter_trajectory",
        "validate_zspace_parameter_trajectory_policy",
        "validate_zspace_polarity_evidence",
        "zspace_meta_optimizer_init",
        "zspace_meta_optimizer_restore",
        "zspace_meta_optimizer_step",
        "zspace_optimizer_feedback_control",
        "zspace_optimizer_feedback_init",
        "zspace_optimizer_feedback_observe",
        "zspace_optimizer_feedback_restore",
        "zspace_parameter_control",
        "zspace_parameter_trajectory",
        "zspace_parameter_trajectory_policy",
        "zspace_polarity_evidence",
        "zspace_generation_control",
        "ZSPACE_GENERATION_EVIDENCE_CONTRACT_VERSION",
        "ZSPACE_GENERATION_EVIDENCE_KIND",
        "ZSPACE_GENERATION_EVIDENCE_LOOP_SCORE_RULE",
        "ZSPACE_GENERATION_EVIDENCE_MAX_SAFE_INTEGER",
        "ZSPACE_GENERATION_EVIDENCE_MAX_SAMPLES",
        "ZSPACE_GENERATION_EVIDENCE_MAX_TOKENS_PER_SAMPLE",
        "ZSPACE_GENERATION_EVIDENCE_MAX_TOTAL_TOKENS",
        "ZSPACE_GENERATION_EVIDENCE_METRIC_RULE",
        "ZSPACE_GENERATION_EVIDENCE_NGRAM_ORDERS",
        "ZSPACE_GENERATION_EVIDENCE_PERIODIC_SUFFIX_MAX_PERIOD",
        "ZSPACE_GENERATION_EVIDENCE_PERIODIC_SUFFIX_MIN_REPETITIONS",
        "ZSPACE_GENERATION_EVIDENCE_SEMANTIC_BACKEND",
        "ZSPACE_GENERATION_EVIDENCE_SEMANTIC_OWNER",
        "validate_zspace_generation_evidence",
        "zspace_generation_evidence",
        "ZSPACE_RUNTIME_PROTOCOL_CATALOG_CONTRACT_VERSION",
        "ZSPACE_RUNTIME_PROTOCOL_CATALOG_ID_RULE",
        "ZSPACE_RUNTIME_PROTOCOL_CATALOG_KIND",
        "ZSPACE_RUNTIME_PROTOCOL_CATALOG_SEMANTIC_BACKEND",
        "ZSPACE_RUNTIME_PROTOCOL_CATALOG_SEMANTIC_OWNER",
        "ZSPACE_RUNTIME_PROTOCOL_CATALOG_STATUS",
        "validate_zspace_runtime_protocol_catalog",
        "zspace_runtime_protocol_catalog",
        "ZSPACE_PERIODICITY_ANALYSIS_ID_RULE",
        "ZSPACE_PERIODICITY_CONTRACT_VERSION",
        "ZSPACE_PERIODICITY_EVIDENCE_BOUNDARY",
        "ZSPACE_PERIODICITY_KIND",
        "ZSPACE_PERIODICITY_MAX_COMPARISON_WORK",
        "ZSPACE_PERIODICITY_MAX_MINIMUM_REPETITIONS",
        "ZSPACE_PERIODICITY_MAX_PERIOD",
        "ZSPACE_PERIODICITY_MAX_SAFE_INTEGER",
        "ZSPACE_PERIODICITY_MAX_TOKENS",
        "ZSPACE_PERIODICITY_RULE",
        "ZSPACE_PERIODICITY_SEMANTIC_BACKEND",
        "ZSPACE_PERIODICITY_SEMANTIC_OWNER",
        "ZSPACE_PERIODIC_SUFFIX_MAX_PERIOD",
        "ZSPACE_PERIODIC_SUFFIX_MIN_REPETITIONS",
        "validate_zspace_periodicity",
        "zspace_periodicity",
        "ZSPACE_STOCHASTIC_SCHRODINGER_EVIDENCE_BOUNDARY",
        "ZSPACE_STOCHASTIC_SCHRODINGER_FORWARD_CONTRACT_VERSION",
        "ZSPACE_STOCHASTIC_SCHRODINGER_FORWARD_KIND",
        "ZSPACE_STOCHASTIC_SCHRODINGER_ID_RULE",
        "ZSPACE_STOCHASTIC_SCHRODINGER_MAX_FEATURES",
        "ZSPACE_STOCHASTIC_SCHRODINGER_MAX_ROWS",
        "ZSPACE_STOCHASTIC_SCHRODINGER_MAX_VALUES",
        "ZSPACE_STOCHASTIC_SCHRODINGER_PROTOCOL_OWNER",
        "ZSPACE_STOCHASTIC_SCHRODINGER_SEMANTIC_BACKEND",
        "ZSPACE_STOCHASTIC_SCHRODINGER_SEMANTIC_OWNER",
        "ZSPACE_STOCHASTIC_SCHRODINGER_VJP_CONTRACT_VERSION",
        "ZSPACE_STOCHASTIC_SCHRODINGER_VJP_KIND",
        "ZSPACE_STOCHASTIC_SCHRODINGER_VJP_SEMANTICS",
        "validate_zspace_stochastic_schrodinger_forward",
        "validate_zspace_stochastic_schrodinger_vjp",
        "zspace_stochastic_schrodinger_forward",
        "zspace_stochastic_schrodinger_vjp",
        "zspace_stochastic_schrodinger_complex_step",
        "validate_zspace_stochastic_schrodinger_complex",
        "ZSPACE_SEMANTIC_REVIEW_CANDIDATE_LABELS",
        "ZSPACE_SEMANTIC_REVIEW_DRAFT_CONTRACT_VERSION",
        "ZSPACE_SEMANTIC_REVIEW_DRAFT_KIND",
        "ZSPACE_SEMANTIC_REVIEW_DRAFT_SCHEMA",
        "ZSPACE_SEMANTIC_REVIEW_EVIDENCE_BOUNDARY",
        "ZSPACE_SEMANTIC_REVIEW_MAP_COMMITMENT_VERSION",
        "ZSPACE_SEMANTIC_REVIEW_MAP_ID_RULE",
        "ZSPACE_SEMANTIC_REVIEW_MAP_SCHEMA",
        "ZSPACE_SEMANTIC_REVIEW_MAP_STATUS",
        "ZSPACE_SEMANTIC_REVIEW_MAX_ARM_NAME_BYTES",
        "ZSPACE_SEMANTIC_REVIEW_MAX_CONTINUATION_BYTES",
        "ZSPACE_SEMANTIC_REVIEW_MAX_GROUPS",
        "ZSPACE_SEMANTIC_REVIEW_MAX_INSTRUCTIONS_BYTES",
        "ZSPACE_SEMANTIC_REVIEW_MAX_MAP_ENTRIES",
        "ZSPACE_SEMANTIC_REVIEW_MAX_PACKET_TEXT_BYTES",
        "ZSPACE_SEMANTIC_REVIEW_MAX_PROMPT_BYTES",
        "ZSPACE_SEMANTIC_REVIEW_MAX_SAFE_INTEGER",
        "ZSPACE_SEMANTIC_REVIEW_PACKET_CONTRACT_VERSION",
        "ZSPACE_SEMANTIC_REVIEW_PACKET_ID_RULE",
        "ZSPACE_SEMANTIC_REVIEW_PACKET_KIND",
        "ZSPACE_SEMANTIC_REVIEW_PACKET_SCHEMA",
        "ZSPACE_SEMANTIC_REVIEW_PACKET_STATUS",
        "ZSPACE_SEMANTIC_REVIEW_PACKET_TEXT_BYTE_RULE",
        "ZSPACE_SEMANTIC_REVIEW_PREFERENCE_VALUES",
        "ZSPACE_SEMANTIC_REVIEW_RESPONSE_CONTRACT_VERSION",
        "ZSPACE_SEMANTIC_REVIEW_SCORE_DIMENSIONS",
        "ZSPACE_SEMANTIC_REVIEW_SCORE_MAXIMUM",
        "ZSPACE_SEMANTIC_REVIEW_SCORE_MINIMUM",
        "ZSPACE_SEMANTIC_REVIEW_SEMANTIC_BACKEND",
        "ZSPACE_SEMANTIC_REVIEW_SEMANTIC_OWNER",
        "ZSPACE_SEMANTIC_REVIEW_UNBLIND_CONTRACT_VERSION",
        "ZSPACE_SEMANTIC_REVIEW_UNBLIND_KIND",
        "new_zspace_semantic_review_draft",
        "seal_zspace_semantic_review_packet",
        "summarize_zspace_semantic_review_draft",
        "unblind_zspace_semantic_review",
        "validate_zspace_semantic_review_draft_receipt",
        "validate_zspace_semantic_review_draft_receipt_trusted_legacy_replay",
        "validate_zspace_semantic_review_packet",
        "validate_zspace_semantic_review_packet_trusted_legacy_replay",
        "validate_zspace_semantic_review_packet_receipt",
        "validate_zspace_semantic_review_packet_receipt_trusted_legacy_replay",
        "validate_zspace_semantic_review_unblind",
        "validate_zspace_semantic_review_unblind_trusted_legacy_replay",
        "zspace_semantic_review_map_id",
        "zspace_semantic_review_map_id_trusted_legacy_replay",
        "HF_REPETITION_UNLIKELIHOOD_BATCH_PLAN_KEY",
        "HF_REPETITION_UNLIKELIHOOD_RECEIPT_SCHEMA",
        "HfRepetitionUnlikelihoodBatchPlan",
        "HfRepetitionUnlikelihoodCollator",
        "HfCausalLabelAlignmentCollator",
        "hf_repetition_unlikelihood_recipe_contract",
        "hf_repetition_unlikelihood_trainer_class",
        "zspace_repetition_objective_control",
        "ZSPACE_REPETITION_UNLIKELIHOOD_CANDIDATE_RULE",
        "ZSPACE_REPETITION_UNLIKELIHOOD_CONTRACT_VERSION",
        "ZSPACE_REPETITION_UNLIKELIHOOD_DIFFERENTIATION_OWNER",
        "ZSPACE_REPETITION_UNLIKELIHOOD_KIND",
        "ZSPACE_REPETITION_UNLIKELIHOOD_MATERIALIZED_PLAN_BYTE_RULE",
        "ZSPACE_REPETITION_UNLIKELIHOOD_MAX_CANDIDATES_PER_POSITION",
        "ZSPACE_REPETITION_UNLIKELIHOOD_MAX_CONTEXT_WINDOW",
        "ZSPACE_REPETITION_UNLIKELIHOOD_MAX_MATERIALIZED_PLAN_BYTES",
        "ZSPACE_REPETITION_UNLIKELIHOOD_MAX_NGRAM_ORDER",
        "ZSPACE_REPETITION_UNLIKELIHOOD_MAX_PROPOSAL_TOP_K",
        "ZSPACE_REPETITION_UNLIKELIHOOD_MAX_SAFE_INTEGER",
        "ZSPACE_REPETITION_UNLIKELIHOOD_MAX_SEQUENCES",
        "ZSPACE_REPETITION_UNLIKELIHOOD_MAX_STRENGTH",
        "ZSPACE_REPETITION_UNLIKELIHOOD_MAX_TOKENS_PER_SEQUENCE",
        "ZSPACE_REPETITION_UNLIKELIHOOD_MAX_TOTAL_TOKENS",
        "ZSPACE_REPETITION_UNLIKELIHOOD_MAX_WORK_UNITS",
        "ZSPACE_REPETITION_UNLIKELIHOOD_MIN_NGRAM_ORDER",
        "ZSPACE_REPETITION_UNLIKELIHOOD_OBJECTIVE_RULE",
        "ZSPACE_REPETITION_UNLIKELIHOOD_PERIODIC_SUFFIX_MAX_PERIOD",
        "ZSPACE_REPETITION_UNLIKELIHOOD_PERIODIC_SUFFIX_MIN_REPETITIONS",
        "ZSPACE_REPETITION_UNLIKELIHOOD_PROBABILITY_EPSILON",
        "ZSPACE_REPETITION_UNLIKELIHOOD_PROPOSAL_OWNER",
        "ZSPACE_REPETITION_UNLIKELIHOOD_PROPOSAL_RULE",
        "ZSPACE_REPETITION_UNLIKELIHOOD_SEMANTIC_BACKEND",
        "ZSPACE_REPETITION_UNLIKELIHOOD_SEMANTIC_OWNER",
        "ZSPACE_REPETITION_UNLIKELIHOOD_WORK_UNIT_RULE",
        "validate_zspace_repetition_unlikelihood_plan",
        "validate_zspace_repetition_unlikelihood_plan_trusted_legacy_replay",
        "zspace_repetition_scope",
        "zspace_repetition_unlikelihood_plan",
        "zspace_imaginary_time_schrodinger",
        "zspace_temperature_control",
        "inference_to_mapping",
        "inference_to_zmetrics",
        "prepare_trainer_step_payload",
        "ensure_zmetrics",
        "vision_online_step",
        "stream_vision_training",
    ]
)


for _key, _hint in _FORWARDING_HINTS.items():
    _module = _ensure_submodule(_key)
    if not _hint:
        continue
    _exports = set(getattr(_module, "__all__", ()))
    for public_name, aliases in _hint.items():
        candidates: list[str] = [
            f"{_key}.{public_name}",
            public_name,
        ]
        candidates.extend(aliases)
        for candidate in dict.fromkeys(candidates):
            if _resolve_rs_attr(candidate) is not None:
                _exports.add(public_name)
                break
    if _exports:
        _module.__all__ = sorted(_exports)


_CORE_EXPORTS = [
    "Tensor","AutogradTensor","AutogradPackedRhs","AutogradSgd","AUTOGRAD_CONTRACT_VERSION","AUTOGRAD_SEMANTIC_OWNER",
    "ComplexTensor","OpenCartesianTopos","LanguageWaveEncoder",
    "GradientSummary","NonCollapseSnapshot","Hypergrad","Realgrad","TensorBiome",
    "Amegagrad","amegagrad",
    "LinearModel",
    "BarycenterIntermediate","ZSpaceBarycenter",
    "QueryPlan","RecEpochReport","Recommender",
    "stAgent","PpoAgent","SacAgent",
    "DashboardMetric","DashboardEvent","DashboardFrame","DashboardRing",
    "AuditEvent","AuditLog","InferenceResult","InferenceRuntime",
    "SafetyVerdict","SafetyViolation",
    "SearchLoop",
    "QatObserver","QuantizationReport","StructuredPruningReport","CompressionReport",
    "structured_prune","compress_weights",
    "ModuleTrainer","Identity","Scaler","NonLiner","ZConv","ZPooling","ZSpaceTrainer","ZSpaceCoherenceSequencer","ZSpaceTraceRecorder","PreDiscardTelemetry","PreDiscardPolicy",
    "LinearTrainer", "NetworkTrainer",
    "CurvatureScheduler","CurvatureDecision","SpectralLearningRatePolicy",
    "CoherenceObservation","CoherenceSignature","CoherenceChannelReport","CoherenceDiagnostics","LinguisticContour","is_swap_invariant",
    "TemporalResonanceBuffer","SpiralTorchVision",
    "ImageTensor","TransformPipeline",
    "VisionSample","TensorVisionDataset","VisionBatch","ResidentVisionBatch","VisionDataLoader","VisionModel",
    "ResidentConvNeXtClassifier","ConvNeXtForward","ConvNeXtGradients","ConvNeXtUpdate","ConvNeXtCheckpointSnapshot",
    "ResidentVisionTrainer","ResidentVisionSubmission","ResidentVisionStepOutcome","VisionTrainingCheckpointSnapshot",
    "ChronoSnapshot","ZSpaceStreamFrame","StreamedVolume","ZSpaceStreamFrameAggregator",
    "vision_dataset_catalog","vision_dataset_descriptor","vision_model_catalog",
    "vision_model_descriptor","vision_transform_audit_catalog",
    "vision_standard_classification_pipeline","vision_create_classification_model",
    "CanvasTransformer","CanvasSnapshot","apply_vision_update",
    "ZMetrics","SliceProfile","step_many","stream_zspace_training",
    "info_nce","masked_mse","mean_squared_error",
    "fft_radix2","fft_radix4","fft_complex32","fft_real",
    "drl_default_thresholds","drl_analyse_word","drl_analyze_word",
    "drl_existence_load","drl_safe_radii","drl_frame_hazard",
    "drl_trainer_penalty","drl_aggregate_penalty","drl_frame_summary",
    "kv_redis_available","kv_choice_schema_fields","kv_rank_choice_key",
    "kv_choice_key_from_rank_plan","kv_choice_from_rank_plan",
    "kv_json_set_options","kv_redis_set_json","kv_redis_get_json",
    "kv_redis_set_choice","kv_redis_get_choice","kv_redis_push_choice",
    "kv_redis_lrange_choice",
    "WgpuMatmul","WgpuRank","WgpuTensorDevice","WgpuTensor","WgpuTensorSnapshot","WgpuAttentionGradients","WgpuPointwiseInputs","WgpuPointwisePlan","wgpu_kernel_reports_available","wgpu_kernel_catalog","wgpu_kernel_descriptor",
    "wgpu_rank_kernel_report","wgpu_kernel_report_from_rank_plan",
    "wgpu_softmax_kernel_report",
    "token_scale_stack","token_coherence_levels",
    "RankAdaptationSelection","RankAdaptationSession",
    "RANK_ADAPTATION_CONTRACT_VERSION","RANK_ADAPTATION_SEMANTIC_OWNER",
    "init_backend","mps_probe","probe_gpu_path",
]
for _name in _CORE_EXPORTS:
    _expose_from_rs(_name)

if "OpenTopos" not in globals() and "OpenCartesianTopos" in globals():
    OpenTopos = globals()["OpenCartesianTopos"]

_native_init_backend = globals().get("init_backend")
_native_plan = globals().get("plan")
_native_plan_topk = globals().get("plan_topk")
_native_describe_device = globals().get("describe_device")
_native_mps_probe = globals().get("mps_probe")


def _is_unknown_mps_backend_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "mps" in message and "unknown backend" in message


def _coerce_report_dict(report: _Any) -> _Dict[str, _Any]:
    if isinstance(report, dict):
        return dict(report)
    if isinstance(report, _Mapping):
        return dict(report)
    return dict(report)


def _resolve_mps_routing_report() -> _Dict[str, _Any]:
    if callable(_native_mps_probe):
        return _coerce_report_dict(_native_mps_probe())
    raise _matching_native_mps_error("MPS runtime routing")


def mps_probe() -> _Dict[str, _Any]:
    if not callable(_native_mps_probe):
        raise _matching_native_mps_error("spiraltorch.mps_probe()")
    return _coerce_report_dict(_native_mps_probe())


if callable(_native_init_backend):
    def init_backend(backend: str) -> bool:
        raw = str(backend).strip().lower()
        if raw == "mps":
            initialized = False
            surrogate_initialized = False
            try:
                initialized = bool(_native_init_backend("mps"))
            except Exception as exc:
                if not _is_unknown_mps_backend_error(exc):
                    raise
            effective_backend, _device, _report = _resolve_runtime_entry("mps")
            if effective_backend and effective_backend != "mps":
                with _contextlib.suppress(Exception):
                    surrogate_initialized = bool(_native_init_backend(effective_backend))
            return initialized or surrogate_initialized
        return bool(_native_init_backend(backend))


def _planner_backend_argument(backend: _Any) -> _Any:
    if backend is None:
        return None
    raw = str(backend).strip().lower()
    if raw in {"", "auto"}:
        return None
    return backend


def _planner_effective_backend_label(backend: _Any) -> str:
    if backend is None:
        return "wgpu"
    raw = str(backend).strip().lower()
    if raw in {"", "auto"}:
        return "wgpu"
    return raw


def _requested_planner_backend_label(backend: _Any, effective_backend: _Any) -> str:
    if backend is None:
        return "wgpu"
    raw = str(backend).strip().lower()
    if raw == "auto":
        return "wgpu"
    if raw:
        return raw
    return str(effective_backend).strip().lower() or "wgpu"


class _RankPlanMetadataProxy:
    __slots__ = ("_inner", "requested_backend", "effective_backend")

    def __init__(self, inner: _Any, requested_backend: str, effective_backend: str) -> None:
        self._inner = inner
        self.requested_backend = requested_backend
        self.effective_backend = effective_backend

    def __getattr__(self, name: str) -> _Any:
        return getattr(self._inner, name)

    def __repr__(self) -> str:
        return repr(self._inner)


def _annotate_rank_plan_backends(
    plan_obj: _Any,
    requested_backend: str,
    effective_backend: _Any,
) -> _Any:
    effective_label = str(effective_backend).strip().lower() or "wgpu"
    requested_matches = False
    effective_matches = False
    with _contextlib.suppress(Exception):
        setattr(plan_obj, "requested_backend", requested_backend)
        requested_matches = getattr(plan_obj, "requested_backend") == requested_backend
    with _contextlib.suppress(Exception):
        setattr(plan_obj, "effective_backend", effective_label)
        effective_matches = getattr(plan_obj, "effective_backend") == effective_label
    if requested_matches and effective_matches:
        return plan_obj
    with _contextlib.suppress(Exception):
        requested_matches = getattr(plan_obj, "requested_backend") == requested_backend
        effective_matches = getattr(plan_obj, "effective_backend") == effective_label
    if requested_matches and effective_matches:
        return plan_obj
    return _RankPlanMetadataProxy(plan_obj, requested_backend, effective_label)


def _call_planner_native(
    func: _Callable[..., _Any],
    *,
    backend: _Any,
    args: tuple[_Any, ...],
    kwargs: _Dict[str, _Any],
) -> tuple[_Any, _Any]:
    effective_backend = _planner_effective_backend_label(backend)
    if effective_backend == "mps":
        probe = _resolve_mps_routing_report()
        effective_backend = (
            str(probe.get("planner_surrogate_backend", "cpu")).strip().lower() or "cpu"
        )
        try:
            return func(*args, backend="mps", **kwargs), effective_backend
        except Exception as exc:
            if not _is_unknown_mps_backend_error(exc):
                raise
        return func(*args, backend=effective_backend, **kwargs), effective_backend
    return (
        func(*args, backend=_planner_backend_argument(backend), **kwargs),
        effective_backend,
    )


if callable(_native_plan):
    def plan(
        kind: str,
        rows: int,
        cols: int,
        k: int,
        *,
        backend: str | None = None,
        **kwargs: _Any,
    ):
        if kwargs.get("runtime_execution_plan") is not None:
            return _native_plan(
                kind,
                rows,
                cols,
                k,
                backend=_planner_backend_argument(backend),
                **dict(kwargs),
            )
        plan_obj, effective_backend = _call_planner_native(
            _native_plan,
            backend=backend,
            args=(kind, rows, cols, k),
            kwargs=dict(kwargs),
        )
        return _annotate_rank_plan_backends(
            plan_obj,
            _requested_planner_backend_label(backend, effective_backend),
            effective_backend,
        )


if callable(_native_plan_topk):
    def plan_topk(
        rows: int,
        cols: int,
        k: int,
        *,
        backend: str | None = None,
        **kwargs: _Any,
    ):
        if kwargs.get("runtime_execution_plan") is not None:
            return _native_plan_topk(
                rows,
                cols,
                k,
                backend=_planner_backend_argument(backend),
                **dict(kwargs),
            )
        plan_obj, effective_backend = _call_planner_native(
            _native_plan_topk,
            backend=backend,
            args=(rows, cols, k),
            kwargs=dict(kwargs),
        )
        return _annotate_rank_plan_backends(
            plan_obj,
            _requested_planner_backend_label(backend, effective_backend),
            effective_backend,
        )


if callable(_native_describe_device):
    def describe_device(backend: str = "wgpu", **kwargs: _Any):
        raw = "" if backend is None else str(backend).strip().lower()
        if raw == "mps":
            try:
                return _native_describe_device("mps", **dict(kwargs))
            except Exception as exc:
                if _is_unknown_mps_backend_error(exc):
                    raise _matching_native_mps_error(
                        "spiraltorch.describe_device('mps')"
                    ) from exc
                raise
        report, _effective_backend = _call_planner_native(
            _native_describe_device,
            backend=_planner_effective_backend_label(backend),
            args=(),
            kwargs=dict(kwargs),
        )
        return report


_RUNTIME_DEVICE_REPORT_BACKENDS: tuple[str, ...] = ("wgpu", "cpu", "mps")


def _runtime_device_backend_values(backends: _Any) -> list[_Any]:
    if backends is None:
        return list(_RUNTIME_DEVICE_REPORT_BACKENDS)
    if isinstance(backends, str):
        return [backends]
    if isinstance(backends, (bytes, bytearray, _Mapping)):
        raise TypeError("backends must be a string or iterable of strings")
    try:
        return list(backends)
    except TypeError as exc:
        raise TypeError("backends must be a string or iterable of strings") from exc


def describe_runtime_devices(
    backends: _Any = _RUNTIME_DEVICE_REPORT_BACKENDS,
    *,
    continue_on_error: bool = True,
    required_available_backends: _Any = None,
    required_ready_backends: _Any = None,
    **kwargs: _Any,
) -> _Dict[str, _Any]:
    """Collect device evidence and evaluate it through the Rust route contract."""

    describe = globals().get("describe_device")
    if not callable(describe):
        raise RuntimeError("spiraltorch.describe_device is unavailable in this build")

    canonical_request = evaluate_runtime_device_route(
        [],
        requested_backends=_runtime_device_backend_values(backends),
        required_available_backends=required_available_backends,
        required_ready_backends=required_ready_backends,
    )
    backend_labels = list(canonical_request["requested_backends"])
    required_available_labels = list(canonical_request["required_available_backends"])
    required_ready_labels = list(canonical_request["required_ready_backends"])
    reports: list[_Dict[str, _Any]] = []
    for backend in backend_labels:
        try:
            report = dict(describe(backend, **dict(kwargs)))
        except Exception as exc:
            if not continue_on_error:
                raise
            report = {
                "backend": backend,
                "requested_backend": backend,
                "runtime_ready": False,
                "runtime_status": "error",
                "error": str(exc),
            }
        else:
            report.setdefault("requested_backend", backend)
            report.setdefault("backend", str(report.get("effective_backend", backend)))

        reports.append(report)
    contract = evaluate_runtime_device_route(
        reports,
        requested_backends=backend_labels,
        required_available_backends=required_available_labels,
        required_ready_backends=required_ready_labels,
    )
    contract["reports"] = reports
    return contract


def _resolve_runtime_entry(backend: str) -> tuple[str, str, _Dict[str, _Any]]:
    raw = str(backend).strip().lower()
    if raw == "mps":
        report: _Dict[str, _Any] | None = None
        if callable(_native_describe_device):
            try:
                candidate = _coerce_report_dict(_native_describe_device("mps"))
            except Exception as exc:
                if not _is_unknown_mps_backend_error(exc):
                    raise
            else:
                if "planner_surrogate_backend" in candidate and "planner_route" in candidate:
                    report = candidate
        if report is None:
            report = _resolve_mps_routing_report()
        effective_backend = str(report.get("planner_surrogate_backend", "cpu"))
        device = str(report.get("planner_route", "cpu-fallback"))
        return effective_backend, device, report
    if raw in {"cpu", "hip", "wgpu"}:
        report = dict(describe_device(raw))
        effective = str(report.get("effective_backend", raw)).strip().lower() or raw
        return effective, effective, report
    raise ValueError(f"unknown SpiralSession backend label {backend!r}")


def trace_wgpu_first_runtime(
    backend: str = "auto",
    *,
    rows: int = 2,
    cols: int = 8,
    k: int = 2,
) -> _Dict[str, _Any]:
    """Run a tiny WGPU-first probe and return planner plus tensor metadata.

    The report intentionally requests tensor execution with the session's
    effective backend instead of relying on tensor-level ``auto`` heuristics.
    That keeps the trace honest about the WGPU-first session policy while still
    surfacing any runtime fallback or accelerator failure.
    """

    rows = int(rows)
    cols = int(cols)
    k = int(k)
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be positive")
    if k < 1:
        raise ValueError("k must be positive")
    k = min(k, cols)

    build_features: _Dict[str, _Any] = {}
    build_info_fn = globals().get("build_info") or _resolve_rs_attr("build_info")
    if callable(build_info_fn):
        with _contextlib.suppress(Exception):
            info = build_info_fn()
            if isinstance(info, _Mapping):
                features = info.get("features", {})
                if isinstance(features, _Mapping):
                    build_features = dict(features)

    events: list[_Dict[str, _Any]] = []
    plugin_module = globals().get("plugin")
    subscribe = getattr(plugin_module, "subscribe", None)
    unsubscribe = getattr(plugin_module, "unsubscribe", None)
    subscription_id: _Any = None

    def _capture_event(event: _Any) -> None:
        if isinstance(event, _Mapping):
            events.append(dict(event))
        else:
            events.append({"event": repr(event)})

    if callable(subscribe):
        with _contextlib.suppress(Exception):
            subscription_id = subscribe("TensorOpMeta", _capture_event)

    try:
        session = SpiralSession(backend=backend)
        effective_backend = str(session.effective_backend or "cpu")
        report: _Dict[str, _Any] = {
            "requested_backend": str(backend),
            "effective_backend": effective_backend,
            "device": str(session.device),
            "build_features": build_features,
            "device_preflight": dict(session.device_preflight),
            "planner": None,
            "tensor_operation": None,
            "tensor_meta_events": events,
        }

        try:
            plan_obj = session.plan_topk(rows=rows, cols=cols, k=k)
            report["planner"] = {
                "kind": getattr(plan_obj, "kind", "topk"),
                "requested_backend": getattr(
                    plan_obj,
                    "requested_backend",
                    effective_backend,
                ),
                "effective_backend": getattr(
                    plan_obj,
                    "effective_backend",
                    effective_backend,
                ),
                "rows": int(getattr(plan_obj, "rows", rows)),
                "cols": int(getattr(plan_obj, "cols", cols)),
                "k": int(getattr(plan_obj, "k", k)),
                "workgroup": int(getattr(plan_obj, "workgroup", 0)),
                "lanes": int(getattr(plan_obj, "lanes", 0)),
                "runtime_execution_plan_output_sha256": getattr(
                    plan_obj,
                    "runtime_execution_plan_output_sha256",
                    None,
                ),
            }
        except Exception as exc:
            report["planner"] = {"error": str(exc)}

        try:
            values = [
                (float(idx % cols) - (cols / 2.0)) / max(float(cols), 1.0)
                for idx in range(rows * cols)
            ]
            tensor = Tensor(rows, cols, values)
            softmax = tensor.row_softmax(backend=effective_backend)
            row_sums = [sum(float(value) for value in row) for row in softmax.tolist()]
            report["tensor_operation"] = {
                "op": "row_softmax",
                "requested_backend": effective_backend,
                "shape": tuple(softmax.shape()),
                "row_sums": row_sums,
                "ok": True,
            }
        except Exception as exc:
            report["tensor_operation"] = {
                "op": "row_softmax",
                "requested_backend": effective_backend,
                "ok": False,
                "error": str(exc),
            }

        return report
    finally:
        if callable(unsubscribe) and subscription_id is not None:
            with _contextlib.suppress(Exception):
                unsubscribe("TensorOpMeta", subscription_id)


_WGPU_FIRST_TRACE_BACKENDS: tuple[str, ...] = ("auto", "wgpu", "mps", "cpu")


def _normalize_wgpu_first_trace_backends(backends: _Any) -> list[str]:
    if backends is None:
        return list(_WGPU_FIRST_TRACE_BACKENDS)
    if isinstance(backends, str):
        out = [backends]
    else:
        try:
            out = [str(value) for value in backends]
        except TypeError as exc:
            raise TypeError("backends must be a string or iterable of strings") from exc
    normalized = [backend.strip().lower() for backend in out if backend.strip()]
    if not normalized:
        raise ValueError("backends must contain at least one backend label")
    return normalized


def trace_wgpu_first_runtime_matrix(
    backends: _Any = _WGPU_FIRST_TRACE_BACKENDS,
    *,
    rows: int = 2,
    cols: int = 8,
    k: int = 2,
    continue_on_error: bool = True,
) -> _Dict[str, _Any]:
    """Run ``trace_wgpu_first_runtime`` across several backend requests."""

    rows = int(rows)
    cols = int(cols)
    k = int(k)
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be positive")
    if k < 1:
        raise ValueError("k must be positive")
    clipped_k = min(k, cols)

    backend_labels = _normalize_wgpu_first_trace_backends(backends)
    runs: list[_Dict[str, _Any]] = []

    for backend in backend_labels:
        try:
            report = trace_wgpu_first_runtime(backend, rows=rows, cols=cols, k=k)
        except Exception as exc:
            if not continue_on_error:
                raise
            report = {
                "requested_backend": backend,
                "effective_backend": None,
                "device": None,
                "device_preflight": None,
                "planner": None,
                "tensor_operation": None,
                "tensor_meta_events": [],
                "matrix_status": "error",
                "error": str(exc),
            }
        else:
            tensor_operation = report.get("tensor_operation")
            tensor_ok = (
                isinstance(tensor_operation, _Mapping)
                and bool(tensor_operation.get("ok", False))
            )
            planner = report.get("planner")
            planner_ok = not (isinstance(planner, _Mapping) and "error" in planner)
            report["matrix_status"] = "ok" if tensor_ok and planner_ok else "partial"
        runs.append(report)

    effective_counts: _Dict[str, int] = {}
    tensor_ok_count = 0
    errors: list[_Dict[str, _Any]] = []
    for report in runs:
        effective = report.get("effective_backend")
        if effective:
            key = str(effective)
            effective_counts[key] = effective_counts.get(key, 0) + 1
        tensor_operation = report.get("tensor_operation")
        if isinstance(tensor_operation, _Mapping) and tensor_operation.get("ok") is True:
            tensor_ok_count += 1
        if report.get("matrix_status") == "error":
            errors.append(
                {
                    "requested_backend": report.get("requested_backend"),
                    "error": report.get("error"),
                }
            )

    return {
        "kind": "wgpu_first_runtime_matrix",
        "created_at_unix": _time.time(),
        "rows": rows,
        "cols": cols,
        "k": clipped_k,
        "requested_backends": backend_labels,
        "summary": {
            "runs": len(runs),
            "ok": sum(1 for report in runs if report.get("matrix_status") == "ok"),
            "partial": sum(
                1 for report in runs if report.get("matrix_status") == "partial"
            ),
            "errors": len(errors),
            "tensor_ok": tensor_ok_count,
            "effective_backends": effective_counts,
        },
        "errors": errors,
        "runs": runs,
    }


def write_wgpu_first_runtime_matrix(
    path: _Any,
    backends: _Any = _WGPU_FIRST_TRACE_BACKENDS,
    *,
    rows: int = 2,
    cols: int = 8,
    k: int = 2,
    continue_on_error: bool = True,
    indent: int = 2,
) -> _Dict[str, _Any]:
    """Write a WGPU-first runtime matrix report as JSON and return it."""

    matrix = trace_wgpu_first_runtime_matrix(
        backends,
        rows=rows,
        cols=cols,
        k=k,
        continue_on_error=continue_on_error,
    )
    output_path = _pathlib.Path(_os.fspath(path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix["artifact_path"] = str(output_path)
    output_path.write_text(
        _json.dumps(matrix, ensure_ascii=True, indent=int(indent), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return matrix


_EXTRAS.extend(
    [
        "describe_runtime_devices",
        "trace_wgpu_first_runtime",
        "trace_wgpu_first_runtime_matrix",
        "write_wgpu_first_runtime_matrix",
    ]
)


try:
    _planner_module = globals().get("planner")
    if isinstance(_planner_module, _types.ModuleType):
        for _planner_name in (
            "plan",
            "plan_topk",
            "describe_device",
            "describe_runtime_devices",
            "mps_probe",
        ):
            _planner_value = globals().get(_planner_name)
            if _planner_value is None:
                continue
            setattr(_planner_module, _planner_name, _planner_value)
            _register_module_export(_planner_module, _planner_name)
except Exception:
    pass


def __getattr__(name: str) -> _Any:
    """Defer missing attributes to the Rust extension module.

    This keeps the Python façade lightweight while still exposing the rich
    surface area implemented in Rust.
    """

    if name.startswith("_"):
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
    if name == "decode_paired_role_gradient":
        from .paired_gap import decode_paired_role_gradient

        globals()[name] = decode_paired_role_gradient
        return decode_paired_role_gradient
    if name in {"EllipticWarpFunction", "elliptic_warp_autograd",
                "elliptic_warp_features", "elliptic_warp_partial"}:
        # Optional PyTorch autograd must not load on the native learning path.
        value = getattr(import_module("spiraltorch.elliptic"), name)
        globals()[name] = value
        return value
    if name == "HfGeometryDataset":
        value = getattr(import_module("spiraltorch.hf_geometry_dataset"), name)
        globals()[name] = value
        return value
    if (name in {"save_native_geometry", "restore_native_geometry"}
            and _resolve_rs_attr("NativeCausalLm") is not None
            and _resolve_rs_attr("GeometryAdapterArtifact") is not None):
        value = getattr(import_module("spiraltorch.native_session_io"), name)
        globals()[name] = value
        return value
    if ((name == "encode_supervised_document" and _resolve_rs_attr("CausalTargetAlignment") is not None) or
            (name == "encode_supervised_completion" and _resolve_rs_attr("CausalCompletion") is not None)):
        value = getattr(import_module("spiraltorch.native_supervision"), name)
        globals()[name] = value
        return value
    if name in {"ChannelAffineAdapter", "channel_affine_autograd"}:
        value = getattr(import_module("spiraltorch.channel_affine"), name)
        globals()[name] = value
        return value
    if name == "hf_geometry_trainer_class":
        module = import_module("spiraltorch.hf_geometry_trainer")
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in {"GeometryAdapterStack", "GeometryObservation"}:
        module = import_module("spiraltorch.geometry_adapters")
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in {"FractionalMemoryAdapter", "fractional_gl_autograd",
                "FractionalHistoryAdapter", "fractional_gl_history_autograd",
                "FractionalL2HistoryAdapter", "fractional_gl_history_l2_autograd",
                "FractionalGainHistoryAdapter", "fractional_gl_history_log_gain_autograd",
                "FractionalAngleGainHistoryAdapter", "fractional_gl_angle_autograd"}:
        module = import_module("spiraltorch.fractional_autograd")
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in {"ToposResonatorAdapter", "topos_resonator_autograd", "EllipticResidualAdapter",
                "EllipticCausalResidualAdapter", "elliptic_causal_autograd",
                "EllipticGatedCausalResidualAdapter", "elliptic_gated_causal_autograd",
                "EllipticAnchoredResidualAdapter", "elliptic_anchored_autograd",
                "WaveGateAdapter", "wave_gate_autograd"}:
        module = import_module("spiraltorch.geometry_autograd")
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name == "model_zoo":
        module = import_module("spiraltorch.model_zoo")
        globals()["model_zoo"] = module
        return module
    redirect = _RENAMED_EXPORTS.get(name)
    if redirect is not None:
        _expose_from_rs(redirect)
        if redirect in globals():
            return globals()[redirect]
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
    _expose_from_rs(name)
    if name in globals():
        return globals()[name]
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> list[str]:
    _public = set(__all__)
    if _rs is not None:
        for _name in dir(_rs):
            if _name.startswith("_"):
                continue
            _public.add(_RENAMED_EXPORTS.get(_name, _name))
    return sorted(_public)


_EXPORTED: set[str] = set()
_EXPORTED.update(("decode_paired_role_gradient", "tensor", "label_tensor"))
_EXPORTED.update(n for n in _EXTRAS if n in globals())
_EXPORTED.update(n for n in _CORE_EXPORTS if n in globals())
_EXPORTED.update(n for n in _COMPAT_ALIAS if n in globals())
if "OpenTopos" in globals():
    _EXPORTED.add("OpenTopos")

for _name in [
    "nn",
    "frac",
    "dataset",
    "linalg",
    "optim",
    "ops",
    "spiral_rl",
    "rec",
    "telemetry",
    "plugin",
    "ecosystem",
    "hf_ft",
    "hf_peft",
    "hf_ft_status",
    "hf_generation",
    "selfsup",
    "export",
    "compat",
    "hpo",
    "inference",
    "zspace",
    "vision",
    "canvas",
    "planner",
    "model_zoo",
    "spiralk",
    "psi",
    "qr",
    "julia",
    "scale_stack",
    "robotics",
    "MellinLogGrid",
    "MellinEvalPlan",
    "FractalFieldGenerator",
    "LogZSeries",
]:
    if _name in globals() or _resolve_rs_attr(_name) is not None:
        _EXPORTED.add(_name)

_EXPORTED.update(
    ["hg", "rg", "z", "__version__", "model_zoo", "GeometryAdapterStack", "GeometryObservation", "hf_geometry_trainer_class", "HfGeometryDataset",
     "FractionalMemoryAdapter", "fractional_gl_autograd",
     "FractionalHistoryAdapter", "fractional_gl_history_autograd",
     "FractionalL2HistoryAdapter", "fractional_gl_history_l2_autograd",
     "FractionalGainHistoryAdapter", "fractional_gl_history_log_gain_autograd",
     "FractionalAngleGainHistoryAdapter", "fractional_gl_angle_autograd",
     "ToposResonatorAdapter", "topos_resonator_autograd", "EllipticResidualAdapter",
     "EllipticCausalResidualAdapter", "elliptic_causal_autograd",
     "EllipticGatedCausalResidualAdapter", "elliptic_gated_causal_autograd",
     "EllipticAnchoredResidualAdapter", "elliptic_anchored_autograd",
     "WaveGateAdapter", "wave_gate_autograd", "ChannelAffineAdapter", "channel_affine_autograd"]
)
if _resolve_rs_attr("CausalTargetAlignment") is not None:
    _EXPORTED.update(("CausalTargetAlignment", "encode_supervised_document"))
if _resolve_rs_attr("CausalCompletion") is not None:
    _EXPORTED.update(("CausalCompletion", "encode_supervised_completion"))
if _resolve_rs_attr("NativeCausalLm") is not None and _resolve_rs_attr("GeometryAdapterArtifact") is not None:
    _EXPORTED.update(("save_native_geometry", "restore_native_geometry"))
for _name in ("ToposResonatorKernel", "ToposResonatorLearningBatch", "GeometryAdapterArtifact",
              "NativeGeometryRuntime", "NativeGeometryBatch", "NativeGeometryAdamW", "SafeTensorArchive",
              "greedy_token_id_f32le", "greedy_token_decision_f32le",
              "sample_token_id_f32le", "sample_token_decision_f32le",
              "NdTensor", "score_token_logits_f32le", "NativeCausalLm", "NativeCausalLmEvaluation", "NativeCausalLmQkvEvaluation", "NativeCausalLmQkvComparison", "NativeCausalLmQkvAnswerComparison", "NativeCausalLmEvaluationComparison", "NativeCausalLmAnswerComparison", "NativeCausalLmGradients",
              "CausalLmGpt2ImportProgress",
              "NativeCausalLmLoraGradients", "NativeCausalLmAccumulator", "NativeCausalLmAdaptationGradients", "NativeCausalLmScalarOutput", "NativeCausalLmQkvAdamW", "CausalLmWaveAtlas", "NativeCausalLmWaveAttention", "NativeCausalLmWaveContext", "NativeCausalLmQkvTrainer", "NativeCausalLmProjectionPrefix",
              "NativeCausalLmOutputContrastBank", "NativeCausalLmOutputMarginDirection", "NativePrefixResidualMetric",
              "NativeCausalLmRankOneProjection", "NativeCausalLmConditionalPrefixBank", "NativeCausalLmConditionalRetention",
              "NativeCausalLmConditionalAnswerSession",
              "NativeCausalLmConditionalServingSnapshot",
              "NativeCausalLmConditionalAnswerComparison",
              "NativeCausalLmTrainingPrefixCache", "NativeCausalLmTrainingSession", "NativeCausalLmLineTrainingSession", "NativeCausalLmTrainingSessionStep", "NativeCausalLmTrainer",
              "NativeCausalLmTrainingStep", "NativeCausalLmObservedTrainingStep", "NativeCausalLmGenerator",
              "NativeCausalLmGenerationStep", "NativeCausalLmContext", "NativeCausalLmKeyedReadout",
              "propose_paired_role_bank_step", "propose_paired_role_common_step",
              "NativeCausalLmBoundRoleReadout", "NativeCausalLmBoundRolePrefix",
              "NativeCausalLmPositionedRoleProbe", "NativeCausalLmSuffixPositionPair", "NativeCausalLmSuffixKeySwapPair", "NativeCausalLmSuffixCeTrack",
              "NativeCausalLmBoundRoleArtifact", "NativeCausalLmBoundRoleGenerator",
              "NativeCausalLmSpanQueryGenerator", "NativeCausalLmSpanCommandGate",
              "NativeCausalLmSpanCommandFit", "NativeCausalLmSpanCommandRiskFit",
              "NativeCausalLmSpanDelegateFit", "NativeCausalLmSpanDelegateResponse",
              "NativeCausalLmSpanFieldReader",
              "NativeCausalLmInstructionPairFit", "NativeCausalLmInstructionCandidateScan",
              "NativeCausalLmSpanResponseRouteFit", "NativeCausalLmSpanResponseRoute",
              "NativeCausalLmPreparedPolarityQuery",
              "NativeCausalLmSpanTapDeployment",
              "NativeCausalLmSpanInventory",
              "NativeCausalLmSpanKeySelector",
              "NativeCausalLmPreparedBoundRoleReleaseBank",
              "NativeCausalLmPreparedBoundRoleMatch",
              "NativeCausalLmPreparedBoundRoleContinuation", "NativeCausalLmSpanBypassReference",
              "propose_paired_bound_role_common_step",
              "NativeCausalLmBoundRoleOrigin", "prepare_paired_bound_role_origin",
              "NativeCausalLmBoundRoleRecovery",
              "propose_paired_bound_role_backtracked_step",
              "propose_paired_bound_role_controlled_step",
              "propose_paired_bound_role_refined_step"):
    if _resolve_rs_attr(_name) is not None:
        _EXPORTED.add(_name)
_EXPORTED.update(
    _RENAMED_EXPORTS.get(n, n)
    for n in _safe_getattr(_rs, "__all__", ())
    if isinstance(n, str)
    and not n.startswith("_")
    and _resolve_rs_attr(n) is not None
)
__all__ = sorted(_EXPORTED)
