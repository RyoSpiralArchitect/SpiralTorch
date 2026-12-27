from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

__all__ = [
    "RUNTIME_IMPORT_INSTALL_HINTS",
    "TRANSFORMERS_TRACE_RUNTIME_IMPORT_PRESETS",
    "csv_label",
    "csv_values",
    "unique_csv_values",
    "runtime_import_preset_modules",
    "runtime_import_preset_module_map",
    "runtime_import_preset_module_rows",
    "runtime_import_preset_modules_label",
    "runtime_import_preset_missing_modules_label",
    "runtime_import_preset_status_rows",
    "required_runtime_import_presets_from_source",
    "required_runtime_import_presets_from_args",
    "required_runtime_imports_from_source",
    "required_runtime_imports_from_args",
    "module_file",
    "module_name",
    "module_version",
    "runtime_import_coimport_status",
    "runtime_import_install_hint",
    "runtime_import_install_hints_label",
    "runtime_import_kv_label",
    "runtime_import_names_from_source",
    "runtime_import_names_from_args",
    "runtime_import_probe",
    "runtime_import_probe_fields",
    "runtime_import_probe_rows",
    "runtime_import_preflight_report",
    "runtime_import_preflight_summary_lines",
    "runtime_import_presets_from_source",
    "runtime_import_presets_from_args",
    "runtime_imports_from_args",
    "runtime_imports_from_source",
    "runtime_import_required_gate_fields",
    "runtime_import_requirement_failures",
    "evaluate_runtime_execution_plan",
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
    "runtime_device_backends_from_source",
    "runtime_device_report_fields",
    "runtime_device_requirement_failures",
    "write_runtime_import_preflight_report",
]

TRANSFORMERS_TRACE_RUNTIME_IMPORT_PRESETS: dict[str, list[str]] = {
    "transformers": ["transformers"],
    "torch": ["torch"],
    "tokenizers": ["tokenizers"],
    "torch-transformers": ["transformers", "torch"],
    "hf-runtime": ["transformers", "torch", "tokenizers"],
    "hf-datasets": ["transformers", "torch", "tokenizers", "datasets"],
    "hf-finetune": [
        "transformers",
        "torch",
        "tokenizers",
        "datasets",
        "accelerate",
        "safetensors",
    ],
    "hf-gpt2-ft": [
        "transformers",
        "torch",
        "tokenizers",
        "datasets",
        "accelerate",
        "safetensors",
        "pyarrow",
        "tqdm",
        "evaluate",
        "peft",
    ],
    "hf-full-finetune": [
        "transformers",
        "torch",
        "tokenizers",
        "datasets",
        "accelerate",
        "safetensors",
        "pyarrow",
        "tqdm",
        "evaluate",
        "peft",
    ],
    "hf-peft": [
        "transformers",
        "torch",
        "tokenizers",
        "accelerate",
        "peft",
        "safetensors",
    ],
    "hf-peft-finetune": [
        "transformers",
        "torch",
        "tokenizers",
        "datasets",
        "accelerate",
        "safetensors",
        "pyarrow",
        "tqdm",
        "peft",
    ],
    "hf-trl-sft": [
        "transformers",
        "torch",
        "tokenizers",
        "datasets",
        "accelerate",
        "safetensors",
        "pyarrow",
        "tqdm",
        "peft",
        "trl",
        "trackio",
    ],
}

RUNTIME_IMPORT_INSTALL_HINTS: dict[str, str] = {
    "accelerate": "pip install accelerate",
    "datasets": "pip install datasets",
    "evaluate": "pip install evaluate",
    "peft": "pip install peft",
    "pyarrow": "pip install pyarrow",
    "safetensors": "pip install safetensors",
    "tokenizers": "pip install tokenizers",
    "torch": "pip install torch",
    "tqdm": "pip install tqdm",
    "trackio": "pip install trackio",
    "transformers": "pip install transformers",
    "trl": "pip install trl",
}


def csv_values(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part for part in value.split(",") if part and part != "none"]
    if isinstance(value, Iterable):
        return [str(item) for item in value if str(item) and str(item) != "none"]
    return [str(value)] if str(value) else []


def unique_csv_values(value: object) -> list[str]:
    return list(dict.fromkeys(csv_values(value)))


def unique_stripped_values(value: object) -> list[str]:
    return list(
        dict.fromkeys(
            item.strip()
            for item in csv_values(value)
            if item.strip()
        )
    )


def _runtime_device_route_values(value: object, *, field: str) -> list[object]:
    """Shape route inputs without normalizing Rust-owned semantic labels."""

    if value is None:
        return []
    if isinstance(value, str):
        return value.split(",")
    if isinstance(value, (bytes, bytearray, Mapping)):
        raise TypeError(f"{field} must be a string or iterable of strings")
    try:
        return list(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(f"{field} must be a string or iterable of strings") from exc


def _runtime_import_source_values(
    source: object,
    key: str | None,
) -> list[str]:
    if key is None:
        return []
    if isinstance(source, Mapping):
        return csv_values(source.get(key))
    return csv_values(getattr(source, key, None))


def csv_label(values: object) -> str:
    items = csv_values(values)
    return ",".join(items) if items else "none"


def module_version(module: object) -> str | None:
    version = getattr(module, "__version__", None)
    return None if version is None else str(version)


def module_name(module: object) -> str | None:
    name = getattr(module, "__name__", None)
    return None if name is None else str(name)


def module_file(module: object) -> str | None:
    file = getattr(module, "__file__", None)
    return None if file is None else str(file)


def runtime_import_probe(name: object) -> dict[str, object]:
    """Try importing a module by name, not a class or a dotted attribute.

    An import runs module initialization. Use trusted module names. A
    successful import alone does not check the trainer's constructor:

        import spiraltorch as st
        if st.runtime_import_probe("spiraltorch.nn")["imported"]:
            trainer = getattr(st.nn, "ModuleTrainer", None)
            if callable(trainer):
                help(trainer)  # supplied network, in NN builds
        linear = getattr(st, "ModuleTrainer", None)
        if callable(linear):
            help(linear)  # built-in linear model

    For a shareable diagnostic, report just the imported flag. The full
    record can include a local filename or the original exception text.
    """
    module_name_value = str(name).strip()
    try:
        module = importlib.import_module(module_name_value)
    except Exception as exc:  # pragma: no cover - import failures vary by environment.
        return {
            "module": module_name_value,
            "imported": False,
            "version": None,
            "module_name": None,
            "module_file": None,
            "error": f"{exc.__class__.__name__}: {exc}",
        }
    return {
        "module": module_name_value,
        "imported": True,
        "version": module_version(module),
        "module_name": module_name(module),
        "module_file": module_file(module),
        "error": None,
    }


def runtime_import_probe_rows(names: object) -> list[dict[str, object]]:
    return [runtime_import_probe(name) for name in unique_stripped_values(names)]


def runtime_import_coimport_status(
    probes: Iterable[Mapping[str, object]],
) -> str:
    rows = [probe for probe in probes if isinstance(probe, Mapping)]
    if not rows:
        return "not_requested"
    if any(probe.get("imported") is not True for probe in rows):
        return "missing"
    return "ok"


def runtime_import_kv_label(
    probes: Iterable[Mapping[str, object]],
    key: str,
) -> str:
    return csv_label(
        [
            f"{probe['module']}={probe[key] if probe.get(key) is not None else 'none'}"
            for probe in probes
            if isinstance(probe, Mapping) and probe.get("module")
        ]
    )


def runtime_import_install_hint(
    name: object,
    *,
    install_hints: Mapping[str, str] | None = None,
) -> str | None:
    module_name_value = str(name).strip()
    if not module_name_value:
        return None
    hints = install_hints or RUNTIME_IMPORT_INSTALL_HINTS
    hint = hints.get(module_name_value)
    return str(hint) if hint else None


def runtime_import_install_hints_label(
    names: object,
    *,
    install_hints: Mapping[str, str] | None = None,
) -> str:
    rows = []
    for name in unique_stripped_values(names):
        hint = runtime_import_install_hint(name, install_hints=install_hints)
        if hint:
            rows.append(f"{name}={hint}")
    return csv_label(rows)


def runtime_import_preset_modules(
    presets: object,
    *,
    preset_modules: Mapping[str, Iterable[str]] | None = None,
) -> list[str]:
    module_map = preset_modules or TRANSFORMERS_TRACE_RUNTIME_IMPORT_PRESETS
    rows = []
    for preset in unique_csv_values(presets):
        modules = [str(module) for module in module_map.get(preset, [])]
        rows.append(f"{preset}={'|'.join(modules) or 'none'}")
    return rows


def runtime_import_preset_module_map(value: object) -> dict[str, str]:
    modules = {}
    for item in csv_values(value):
        preset, sep, _module_list = item.partition("=")
        if preset and sep:
            modules[preset] = item
    return modules


def runtime_import_preset_module_rows(value: object, presets: object) -> list[str]:
    module_map = runtime_import_preset_module_map(value)
    return [
        module_map[preset]
        for preset in csv_values(presets)
        if preset in module_map
    ]


def runtime_import_preset_status_rows(
    presets: object,
    probes: Iterable[Mapping[str, object]],
    *,
    preset_modules: Mapping[str, Iterable[str]] | None = None,
) -> list[dict[str, object]]:
    module_map = preset_modules or TRANSFORMERS_TRACE_RUNTIME_IMPORT_PRESETS
    probes_by_module = {
        str(probe["module"]): probe
        for probe in probes
        if isinstance(probe, Mapping) and probe.get("module")
    }
    rows = []
    for preset in unique_csv_values(presets):
        modules = [str(module) for module in module_map.get(preset, [])]
        imported = [
            module
            for module in modules
            if probes_by_module.get(module, {}).get("imported") is True
        ]
        missing = [module for module in modules if module not in imported]
        rows.append(
            {
                "preset": preset,
                "modules": modules,
                "imported": imported,
                "missing": missing,
                "passed": not missing,
            }
        )
    return rows


def runtime_import_preset_modules_label(rows: Iterable[Mapping[str, object]]) -> str:
    return csv_label(
        [
            f"{row['preset']}={'|'.join(row['modules']) or 'none'}"
            for row in rows
        ]
    )


def runtime_import_preset_missing_modules_label(
    rows: Iterable[Mapping[str, object]],
) -> str:
    return csv_label(
        [
            f"{row['preset']}={'|'.join(row['missing']) or 'none'}"
            for row in rows
            if row["missing"]
        ]
    )


def runtime_import_presets_from_source(
    source: object,
    *,
    runtime_import_presets_key: str = "runtime_import_presets",
    required_runtime_import_presets_key: str = "required_runtime_import_presets",
) -> list[str]:
    return unique_stripped_values(
        [
            *_runtime_import_source_values(source, runtime_import_presets_key),
            *_runtime_import_source_values(source, required_runtime_import_presets_key),
        ]
    )


def runtime_import_presets_from_args(args: object) -> list[str]:
    return runtime_import_presets_from_source(args)


def runtime_imports_from_source(
    source: object,
    *,
    runtime_imports_key: str = "runtime_imports",
) -> list[str]:
    return unique_stripped_values(
        _runtime_import_source_values(source, runtime_imports_key)
    )


def runtime_imports_from_args(args: object) -> list[str]:
    return runtime_imports_from_source(args)


def required_runtime_imports_from_source(
    source: object,
    *,
    required_runtime_imports_key: str = "required_runtime_imports",
) -> list[str]:
    return unique_stripped_values(
        _runtime_import_source_values(source, required_runtime_imports_key)
    )


def required_runtime_imports_from_args(args: object) -> list[str]:
    return required_runtime_imports_from_source(args)


def required_runtime_import_presets_from_source(
    source: object,
    *,
    required_runtime_import_presets_key: str = "required_runtime_import_presets",
) -> list[str]:
    return unique_stripped_values(
        _runtime_import_source_values(source, required_runtime_import_presets_key)
    )


def required_runtime_import_presets_from_args(args: object) -> list[str]:
    return required_runtime_import_presets_from_source(args)


def runtime_import_names_from_source(
    source: object,
    *,
    preset_modules: Mapping[str, Iterable[str]] | None = None,
    runtime_imports_key: str = "runtime_imports",
    runtime_import_presets_key: str = "runtime_import_presets",
    required_runtime_imports_key: str = "required_runtime_imports",
    required_runtime_import_presets_key: str = "required_runtime_import_presets",
) -> list[str]:
    module_map = preset_modules or TRANSFORMERS_TRACE_RUNTIME_IMPORT_PRESETS
    names = []
    for preset in runtime_import_presets_from_source(
        source,
        runtime_import_presets_key=runtime_import_presets_key,
        required_runtime_import_presets_key=required_runtime_import_presets_key,
    ):
        names.extend(str(module) for module in module_map.get(preset, []))
    names.extend(_runtime_import_source_values(source, runtime_imports_key))
    names.extend(_runtime_import_source_values(source, required_runtime_imports_key))
    return unique_stripped_values(names)


def runtime_import_names_from_args(
    args: object,
    *,
    preset_modules: Mapping[str, Iterable[str]] | None = None,
) -> list[str]:
    return runtime_import_names_from_source(args, preset_modules=preset_modules)


def runtime_import_probe_fields(
    source: object,
    *,
    preset_modules: Mapping[str, Iterable[str]] | None = None,
    field_prefix: str = "",
    runtime_imports_key: str = "runtime_imports",
    runtime_import_presets_key: str = "runtime_import_presets",
    required_runtime_imports_key: str = "required_runtime_imports",
    required_runtime_import_presets_key: str = "required_runtime_import_presets",
) -> dict[str, object]:
    presets = runtime_import_presets_from_source(
        source,
        runtime_import_presets_key=runtime_import_presets_key,
        required_runtime_import_presets_key=required_runtime_import_presets_key,
    )
    probes = runtime_import_probe_rows(
        runtime_import_names_from_source(
            source,
            preset_modules=preset_modules,
            runtime_imports_key=runtime_imports_key,
            runtime_import_presets_key=runtime_import_presets_key,
            required_runtime_imports_key=required_runtime_imports_key,
            required_runtime_import_presets_key=required_runtime_import_presets_key,
        )
    )
    preset_status = runtime_import_preset_status_rows(
        presets,
        probes,
        preset_modules=preset_modules,
    )
    imported = [probe["module"] for probe in probes if probe["imported"]]
    failed = [probe["module"] for probe in probes if not probe["imported"]]
    satisfied_presets = [row["preset"] for row in preset_status if row["passed"]]
    failed_presets = [row["preset"] for row in preset_status if not row["passed"]]
    coimport_status = runtime_import_coimport_status(probes)
    fields: dict[str, object] = {
        f"{field_prefix}runtime_import_presets": csv_label(presets),
        f"{field_prefix}runtime_import_preset_modules": (
            runtime_import_preset_modules_label(preset_status)
        ),
        f"{field_prefix}runtime_import_presets_satisfied": (
            csv_label(satisfied_presets)
        ),
        f"{field_prefix}runtime_import_presets_failed": csv_label(failed_presets),
        f"{field_prefix}runtime_import_preset_missing_modules": (
            runtime_import_preset_missing_modules_label(preset_status)
        ),
        f"{field_prefix}runtime_imports_requested": (
            csv_label([probe["module"] for probe in probes])
        ),
        f"{field_prefix}runtime_import_probe_count": len(probes),
        f"{field_prefix}runtime_imports_imported": csv_label(imported),
        f"{field_prefix}runtime_imports_failed": csv_label(failed),
        f"{field_prefix}runtime_imports_all_ok": not failed,
        f"{field_prefix}runtime_import_coimport_status": coimport_status,
        f"{field_prefix}runtime_imports_coimported": coimport_status == "ok",
        f"{field_prefix}runtime_import_coimport_modules": csv_label(imported),
        f"{field_prefix}runtime_import_coimport_missing_modules": csv_label(failed),
        f"{field_prefix}runtime_import_versions": (
            runtime_import_kv_label(probes, "version")
        ),
        f"{field_prefix}runtime_import_install_hints": (
            runtime_import_install_hints_label([probe["module"] for probe in probes])
        ),
        f"{field_prefix}runtime_import_failed_install_hints": (
            runtime_import_install_hints_label(failed)
        ),
        f"{field_prefix}runtime_import_module_names": (
            runtime_import_kv_label(probes, "module_name")
        ),
        f"{field_prefix}runtime_imports_json": json.dumps(
            probes,
            ensure_ascii=False,
            sort_keys=True,
        ),
        f"{field_prefix}runtime_import_preset_status_json": json.dumps(
            preset_status,
            ensure_ascii=False,
            sort_keys=True,
        ),
    }
    fields.update(
        runtime_import_required_gate_fields(
            required_runtime_imports_from_source(
                source,
                required_runtime_imports_key=required_runtime_imports_key,
            ),
            required_runtime_import_presets_from_source(
                source,
                required_runtime_import_presets_key=(
                    required_runtime_import_presets_key
                ),
            ),
            probes=probes,
            preset_status=preset_status,
            field_prefix=field_prefix,
        )
    )
    return fields


def runtime_import_required_gate_fields(
    required_imports: object,
    required_presets: object,
    *,
    imported_modules: object | None = None,
    observed_presets: object | None = None,
    satisfied_presets: object | None = None,
    failed_presets: object | None = None,
    probes: Iterable[Mapping[str, object]] | None = None,
    preset_status: Iterable[Mapping[str, object]] | None = None,
    field_prefix: str = "",
    include_failed_presets: bool = False,
) -> dict[str, object]:
    required = unique_csv_values(required_imports)
    required_preset_rows = unique_csv_values(required_presets)
    if probes is not None:
        imported = [
            str(probe["module"])
            for probe in probes
            if isinstance(probe, Mapping)
            and probe.get("module")
            and probe.get("imported") is True
        ]
    else:
        imported = unique_csv_values(imported_modules)

    if preset_status is not None:
        status_rows = [row for row in preset_status if isinstance(row, Mapping)]
        observed = [
            str(row["preset"])
            for row in status_rows
            if row.get("preset")
        ]
        satisfied = [
            str(row["preset"])
            for row in status_rows
            if row.get("preset") and row.get("passed") is True
        ]
        failed = [
            str(row["preset"])
            for row in status_rows
            if row.get("preset") and row.get("passed") is not True
        ]
    else:
        observed = unique_csv_values(observed_presets)
        satisfied = unique_csv_values(satisfied_presets)
        failed = unique_csv_values(failed_presets)

    missing = [module for module in required if module not in imported]
    missing_presets = [
        preset for preset in required_preset_rows if preset not in observed
    ]
    unsatisfied_presets = [
        preset
        for preset in required_preset_rows
        if preset in observed and preset not in satisfied
    ]
    gate_requested = bool(required)
    preset_gate_requested = bool(required_preset_rows)
    fields: dict[str, object] = {
        f"{field_prefix}required_runtime_imports": csv_label(required),
        f"{field_prefix}required_runtime_imports_imported": (
            csv_label(imported) if gate_requested else "none"
        ),
        f"{field_prefix}required_runtime_imports_missing": (
            csv_label(missing) if gate_requested else "none"
        ),
        f"{field_prefix}required_runtime_imports_passed": (
            None if not gate_requested else not missing
        ),
        f"{field_prefix}required_runtime_import_presets": (
            csv_label(required_preset_rows)
        ),
        f"{field_prefix}required_runtime_import_presets_observed": (
            csv_label(observed) if preset_gate_requested else "none"
        ),
        f"{field_prefix}required_runtime_import_presets_satisfied": (
            csv_label(satisfied) if preset_gate_requested else "none"
        ),
        f"{field_prefix}required_runtime_import_presets_missing": (
            csv_label(missing_presets) if preset_gate_requested else "none"
        ),
        f"{field_prefix}required_runtime_import_presets_unsatisfied": (
            csv_label(unsatisfied_presets) if preset_gate_requested else "none"
        ),
        f"{field_prefix}required_runtime_import_presets_passed": (
            None
            if not preset_gate_requested
            else not missing_presets and not unsatisfied_presets
        ),
    }
    if include_failed_presets:
        fields[f"{field_prefix}required_runtime_import_presets_failed"] = (
            csv_label(failed) if preset_gate_requested else "none"
        )
    return fields


def runtime_import_requirement_failures(
    row: Mapping[str, object],
    *,
    field_prefix: str = "",
    failure_prefix: str = "runtime_import",
) -> list[str]:
    failures = []
    if row.get(f"{field_prefix}required_runtime_imports_passed") is False:
        for module_name in sorted(
            csv_values(row.get(f"{field_prefix}required_runtime_imports_missing"))
        ):
            failures.append(f"{failure_prefix}_missing:{module_name}")
    if row.get(f"{field_prefix}required_runtime_import_presets_passed") is False:
        for preset in sorted(
            csv_values(
                row.get(f"{field_prefix}required_runtime_import_presets_missing")
            )
        ):
            failures.append(f"{failure_prefix}_preset_missing:{preset}")
        for preset in sorted(
            csv_values(
                row.get(
                    f"{field_prefix}required_runtime_import_presets_unsatisfied"
                )
            )
        ):
            failures.append(f"{failure_prefix}_preset_unsatisfied:{preset}")
    return failures


def runtime_device_backends_from_source(
    source: object,
    *,
    runtime_device_backends_key: str = "runtime_device_backends",
    required_runtime_device_backends_key: str = "required_runtime_device_backends",
    required_runtime_device_ready_backends_key: str = (
        "required_runtime_device_ready_backends"
    ),
) -> list[str]:
    return unique_stripped_values(
        [
            *_runtime_import_source_values(source, runtime_device_backends_key),
            *_runtime_import_source_values(source, required_runtime_device_backends_key),
            *_runtime_import_source_values(
                source,
                required_runtime_device_ready_backends_key,
            ),
        ]
    )


def _default_describe_runtime_devices():
    try:
        import spiraltorch as st  # type: ignore
    except Exception as exc:  # pragma: no cover - import failures vary by env.
        error = f"import spiraltorch failed: {exc}"

        def _missing(_backends, **_kwargs):
            raise RuntimeError(error)

        return _missing

    describe = getattr(st, "describe_runtime_devices", None)
    if callable(describe):
        return describe

    describe_device = getattr(st, "describe_device", None)
    if not callable(describe_device):
        def _missing(_backends, **_kwargs):
            raise RuntimeError("spiraltorch.describe_device is unavailable")

        return _missing

    def _describe(
        backends,
        *,
        continue_on_error=True,
        required_available_backends=None,
        required_ready_backends=None,
        **kwargs,
    ):
        rows = []
        canonical_request = evaluate_runtime_device_route(
            [],
            requested_backends=_runtime_device_route_values(
                backends,
                field="backends",
            ),
            required_available_backends=required_available_backends,
            required_ready_backends=required_ready_backends,
        )
        backend_labels = list(canonical_request["requested_backends"])
        required_available_labels = list(
            canonical_request["required_available_backends"]
        )
        required_ready_labels = list(canonical_request["required_ready_backends"])
        for backend in backend_labels:
            try:
                row = dict(describe_device(backend, **dict(kwargs)))
            except Exception as exc:
                if not continue_on_error:
                    raise
                row = {
                    "backend": backend,
                    "requested_backend": backend,
                    "runtime_ready": False,
                    "runtime_status": "error",
                    "error": str(exc),
                }
            rows.append(row)
        contract = evaluate_runtime_device_route(
            rows,
            requested_backends=backend_labels,
            required_available_backends=required_available_labels,
            required_ready_backends=required_ready_labels,
        )
        contract["reports"] = rows
        return contract

    return _describe


def _runtime_device_row_backend(row: Mapping[str, object], default: object = None) -> str:
    for key in ("requested_backend", "backend", "effective_backend"):
        value = row.get(key)
        if value is not None:
            return str(value)
    return str(default or "unknown")


def _runtime_device_route_evidence(
    row: Mapping[str, object],
    *,
    default_backend: object = None,
) -> dict[str, object]:
    # Compatibility path for external and pre-contract reports. The
    # `route_evidence` key is reserved for full probes and never copied here.
    evidence: dict[str, object] = {
        "requested_backend": _runtime_device_row_backend(row, default=default_backend),
    }
    for key in (
        "effective_backend",
        "runtime_ready",
        "requested_backend_runtime_ready",
        "effective_backend_runtime_ready",
        "available",
        "runtime_status",
        "requested_backend_runtime_status",
        "effective_backend_runtime_status",
        "status",
        "error",
    ):
        value = row.get(key)
        if value is not None:
            evidence[key] = str(value) if key == "error" else value
    return evidence


def _native_runtime_device_route_function(name: str):
    try:
        import spiraltorch as st  # type: ignore
    except Exception as exc:  # pragma: no cover - import failures vary by env.
        raise RuntimeError(
            "runtime-device route semantics require the compiled Rust core"
        ) from exc
    native = getattr(st, "_rs", None)
    function = getattr(native, name, None)
    if not callable(function):
        raise RuntimeError(
            "runtime-device route semantics require the compiled Rust core; "
            f"rebuild or reinstall SpiralTorch with {name}"
        )
    return function


def _native_runtime_device_probe_function(name: str):
    try:
        import spiraltorch as st  # type: ignore
    except Exception as exc:  # pragma: no cover - import failures vary by env.
        raise RuntimeError(
            "runtime-device probe semantics require the compiled Rust core"
        ) from exc
    native = getattr(st, "_rs", None)
    function = getattr(native, name, None)
    if not callable(function):
        raise RuntimeError(
            "runtime-device probe semantics require the compiled Rust core; "
            f"rebuild or reinstall SpiralTorch with {name}"
        )
    return function


def _native_runtime_execution_plan_function(name: str):
    try:
        import spiraltorch as st  # type: ignore
    except Exception as exc:  # pragma: no cover - import failures vary by env.
        raise RuntimeError(
            "runtime execution-plan semantics require the compiled Rust core"
        ) from exc
    native = getattr(st, "_rs", None)
    function = getattr(native, name, None)
    if not callable(function):
        raise RuntimeError(
            "runtime execution-plan semantics require the compiled Rust core; "
            f"rebuild or reinstall SpiralTorch with {name}"
        )
    return function


def _native_tensor_execution_receipt_function(name: str):
    try:
        import spiraltorch as st  # type: ignore
    except Exception as exc:  # pragma: no cover - import failures vary by env.
        raise RuntimeError(
            "tensor execution receipt semantics require the compiled Rust core"
        ) from exc
    native = getattr(st, "_rs", None)
    function = getattr(native, name, None)
    if not callable(function):
        raise RuntimeError(
            "tensor execution receipt semantics require the compiled Rust core; "
            f"rebuild or reinstall SpiralTorch with {name}"
        )
    return function


def _runtime_probe_contract_payload(payload: Mapping[str, object]) -> dict[str, object]:
    contract = payload.get("contract")
    if contract is None:
        return dict(payload)
    if not isinstance(contract, Mapping):
        raise TypeError("runtime probe contract must be a mapping")
    return dict(contract)


def _is_runtime_device_probe_envelope(payload: Mapping[str, object]) -> bool:
    if "contract" in payload:
        return True
    if payload.get("kind") == "spiraltorch.runtime_device_probe":
        return True
    if payload.get("contract_version") == "spiraltorch.runtime_device_probe.v1":
        return True
    if payload.get("semantic_owner") == "st-core::backend::runtime_probe":
        return True
    return "route_evidence" in payload


def resolve_runtime_execution_config(
    *,
    accelerator_fallback: str | None = None,
    tensor_util_wgpu_min_values: int | None = None,
) -> dict[str, object]:
    """Capture process defaults and explicit overrides through the Rust owner."""

    resolve = _native_runtime_execution_plan_function(
        "_runtime_execution_config_resolve"
    )
    payload = resolve(
        accelerator_fallback=accelerator_fallback,
        tensor_util_wgpu_min_values=tensor_util_wgpu_min_values,
    )
    if not isinstance(payload, Mapping):
        raise RuntimeError(
            "runtime execution-config resolver returned a non-mapping payload"
        )
    return dict(payload)


def evaluate_runtime_execution_plan(
    runtime_probe: Mapping[str, object],
    *,
    accelerator_fallback: str | None = None,
    tensor_util_wgpu_min_values: int | None = None,
    component_resolution: str = "concrete",
    tensor_util_values: int | None = None,
    component_workloads: object = None,
    required_native_components: object = None,
) -> dict[str, object]:
    """Build a committed execution plan through the Rust semantic owner."""

    if not isinstance(runtime_probe, Mapping):
        raise TypeError("runtime_probe must be a mapping")
    if component_workloads is None:
        workloads: list[object] = []
    elif isinstance(component_workloads, Mapping):
        workloads = [dict(component_workloads)]
    else:
        try:
            workloads = list(component_workloads)  # type: ignore[arg-type]
        except TypeError as exc:
            raise TypeError("component_workloads must be an iterable") from exc
    if required_native_components is None:
        components: list[object] = []
    elif isinstance(required_native_components, str):
        components = [required_native_components]
    else:
        try:
            components = list(required_native_components)  # type: ignore[arg-type]
        except TypeError as exc:
            raise TypeError(
                "required_native_components must be an iterable"
            ) from exc
    execution_config = resolve_runtime_execution_config(
        accelerator_fallback=accelerator_fallback,
        tensor_util_wgpu_min_values=tensor_util_wgpu_min_values,
    )
    request: dict[str, object] = {
        "runtime_probe": _runtime_probe_contract_payload(runtime_probe),
        "execution_config": execution_config,
        "component_resolution": component_resolution,
        "component_workloads": workloads,
        "component_capability_observation": None,
        "tensor_util_values": tensor_util_values,
        "required_native_components": components,
    }
    if workloads:
        request = observe_runtime_execution_plan_capabilities(request)
    evaluate = _native_runtime_execution_plan_function(
        "_runtime_execution_plan_evaluate"
    )
    payload = evaluate(request)
    if not isinstance(payload, Mapping):
        raise RuntimeError("runtime execution-plan evaluator returned a non-mapping payload")
    return dict(payload)


def observe_runtime_execution_plan_capabilities(
    request: Mapping[str, object],
) -> dict[str, object]:
    """Embed a committed Rust capability-observation contract in a plan request."""

    if not isinstance(request, Mapping):
        raise TypeError("request must be a mapping")
    observe = _native_runtime_execution_plan_function(
        "_runtime_execution_plan_observe_capabilities"
    )
    observed = observe(dict(request))
    if not isinstance(observed, Mapping):
        raise RuntimeError("runtime capability observer returned a non-mapping request")
    return dict(observed)


def validate_runtime_execution_plan_contract(
    payload: Mapping[str, object],
    *,
    request: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Validate or replay a committed execution plan in Rust."""

    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping")
    function_name = (
        "_runtime_execution_plan_validate"
        if request is None
        else "_runtime_execution_plan_validate_against"
    )
    validate = _native_runtime_execution_plan_function(function_name)
    if request is None:
        validated = validate(dict(payload))
    else:
        if not isinstance(request, Mapping):
            raise TypeError("request must be a mapping when provided")
        validated = validate(dict(payload), dict(request))
    if not isinstance(validated, Mapping):
        raise RuntimeError("runtime execution-plan validator returned a non-mapping payload")
    return dict(validated)


def validate_tensor_execution_receipt(
    receipt: Mapping[str, object],
) -> dict[str, object]:
    """Validate a completed tensor dispatch receipt through its Rust owner."""

    if not isinstance(receipt, Mapping):
        raise TypeError("receipt must be a mapping")
    validate = _native_tensor_execution_receipt_function(
        "_tensor_execution_receipt_validate"
    )
    validated = validate(dict(receipt))
    if not isinstance(validated, Mapping):
        raise RuntimeError("tensor execution receipt validator returned a non-mapping payload")
    return dict(validated)


def validate_tensor_execution_receipt_against_runtime_plan(
    receipt: Mapping[str, object],
    runtime_execution_plan: Mapping[str, object],
) -> dict[str, object]:
    """Prove in Rust that a committed runtime plan authorized a receipt."""

    if not isinstance(receipt, Mapping):
        raise TypeError("receipt must be a mapping")
    if not isinstance(runtime_execution_plan, Mapping):
        raise TypeError("runtime_execution_plan must be a mapping")
    validate = _native_tensor_execution_receipt_function(
        "_tensor_execution_receipt_validate_against_runtime_plan"
    )
    validated = validate(dict(receipt), dict(runtime_execution_plan))
    if not isinstance(validated, Mapping):
        raise RuntimeError(
            "tensor execution receipt authorizer returned a non-mapping payload"
        )
    return dict(validated)


def require_executable_runtime_execution_plan(
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Validate and materialize a committed plan through the Rust backend policy."""

    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping")
    require = _native_runtime_execution_plan_function(
        "_runtime_execution_plan_require_executable"
    )
    executable = require(dict(payload))
    if not isinstance(executable, Mapping):
        raise RuntimeError(
            "runtime execution-plan materializer returned a non-mapping payload"
        )
    return dict(executable)


def observe_runtime_device_probe(
    requested_backend: str = "wgpu",
    *,
    lane_width: int | None = None,
    subgroup: bool | None = None,
    max_workgroup: int | None = None,
    shared_mem_per_workgroup: int | None = None,
    requested_workgroup: int | None = None,
    cols: int | None = None,
    tile_hint: int | None = None,
    compaction_hint: int | None = None,
) -> dict[str, object]:
    """Observe and resolve one device through the Rust semantic owner."""

    caps_overrides = {
        key: value
        for key, value in {
            "lane_width": lane_width,
            "subgroup": subgroup,
            "max_workgroup": max_workgroup,
            "shared_mem_per_workgroup": shared_mem_per_workgroup,
        }.items()
        if value is not None
    }
    request: dict[str, object] = {
        "requested_backend": requested_backend,
        "caps_overrides": caps_overrides,
    }
    for key, value in {
        "requested_workgroup": requested_workgroup,
        "cols": cols,
        "tile_hint": tile_hint,
        "compaction_hint": compaction_hint,
    }.items():
        if value is not None:
            request[key] = value

    observe = _native_runtime_device_probe_function("_runtime_device_probe_observe")
    payload = observe(request)
    if not isinstance(payload, Mapping):
        raise RuntimeError("runtime-device observer returned a non-mapping payload")
    return dict(payload)


def validate_runtime_device_probe_contract(
    payload: Mapping[str, object],
    *,
    request: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Validate a committed device probe through its Rust semantic owner."""

    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping")
    function_name = (
        "_runtime_device_probe_validate"
        if request is None
        else "_runtime_device_probe_validate_against"
    )
    validate = _native_runtime_device_probe_function(function_name)
    if request is None:
        validated = validate(dict(payload))
    else:
        if not isinstance(request, Mapping):
            raise TypeError("request must be a mapping when provided")
        validated = validate(dict(payload), dict(request))
    if not isinstance(validated, Mapping):
        raise RuntimeError("runtime-device probe validator returned a non-mapping payload")
    return dict(validated)


def project_runtime_device_probe_contract(
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Project a canonical Rust probe into its compatibility-rich client view."""

    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping")
    project = _native_runtime_device_probe_function("_runtime_device_probe_transport")
    projected = project(dict(payload))
    if not isinstance(projected, Mapping):
        raise RuntimeError("runtime-device probe projector returned a non-mapping payload")
    return dict(projected)


def _native_runtime_device_route_contract(
    request: Mapping[str, object],
) -> dict[str, object]:
    evaluate = _native_runtime_device_route_function(
        "_runtime_device_route_evaluate"
    )
    payload = evaluate(dict(request))
    return _require_trusted_runtime_device_route_contract(payload)


def _require_trusted_runtime_device_route_contract(
    payload: object,
) -> dict[str, object]:
    """Delegate route-contract validation to the Rust semantic owner."""

    if not isinstance(payload, Mapping):
        raise RuntimeError("runtime-device route source returned a non-mapping payload")
    contract_payload = dict(payload)
    transport_reports = contract_payload.pop("reports", None)
    validate = _native_runtime_device_route_function(
        "_runtime_device_route_validate"
    )
    contract = validate(contract_payload)
    if not isinstance(contract, Mapping):
        raise RuntimeError("runtime-device route validator returned a non-mapping payload")
    trusted = dict(contract)
    if "reports" in payload:
        trusted["reports"] = transport_reports
    return trusted


def validate_runtime_device_route_contract(
    payload: Mapping[str, object],
    *,
    request: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Validate a route artifact, optionally replaying its canonical request in Rust.

    ``describe_runtime_devices`` may append full source ``reports`` for display.
    Those transport rows are preserved but are not part of the Rust commitment;
    use the validated ``evidence`` field for semantic decisions.
    """

    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping")
    if request is None:
        return _require_trusted_runtime_device_route_contract(payload)
    if not isinstance(request, Mapping):
        raise TypeError("request must be a mapping when provided")
    validate = _native_runtime_device_route_function(
        "_runtime_device_route_validate_against"
    )
    contract_payload = dict(payload)
    transport_reports = contract_payload.pop("reports", None)
    contract = validate(contract_payload, dict(request))
    if not isinstance(contract, Mapping):
        raise RuntimeError("runtime-device route validator returned a non-mapping payload")
    trusted = dict(contract)
    if "reports" in payload:
        trusted["reports"] = transport_reports
    return trusted


def evaluate_runtime_device_route(
    reports: object,
    *,
    requested_backends: object = None,
    required_available_backends: object = None,
    required_ready_backends: object = None,
) -> dict[str, object]:
    """Evaluate device observations through the Rust-owned route contract."""

    if reports is None:
        report_values: list[object] = []
    elif isinstance(reports, Mapping) or isinstance(reports, (str, bytes, bytearray)):
        raise TypeError("reports must be an iterable of mappings")
    else:
        try:
            report_values = list(reports)  # type: ignore[arg-type]
        except TypeError as exc:
            raise TypeError("reports must be an iterable of mappings") from exc
    requested = _runtime_device_route_values(
        requested_backends,
        field="requested_backends",
    )
    required_available = _runtime_device_route_values(
        required_available_backends,
        field="required_available_backends",
    )
    required_ready = _runtime_device_route_values(
        required_ready_backends,
        field="required_ready_backends",
    )
    canonical_reports = []
    committed_probes = []
    diagnostic_rows = []
    for index, row in enumerate(report_values):
        if not isinstance(row, Mapping):
            raise TypeError(f"reports[{index}] must be a mapping")
        canonical_reports.append(row)
        if _is_runtime_device_probe_envelope(row):
            committed_probes.append(row)
        else:
            diagnostic_rows.append((index, row))
    if committed_probes:
        diagnostic_reports = [
            _runtime_device_route_evidence(
                row,
                default_backend=requested[index] if index < len(requested) else None,
            )
            for index, row in diagnostic_rows
        ]
        return evaluate_runtime_device_route_from_probes(
            committed_probes,
            diagnostic_reports=diagnostic_reports,
            requested_backends=requested,
            required_available_backends=required_available,
            required_ready_backends=required_ready,
        )

    evidence = []
    for index, row in enumerate(canonical_reports):
        default_backend = requested[index] if index < len(requested) else None
        evidence.append(
            _runtime_device_route_evidence(row, default_backend=default_backend)
        )
    return _native_runtime_device_route_contract(
        {
            "reports": evidence,
            "requested_backends": requested,
            "required_available_backends": required_available,
            "required_ready_backends": required_ready,
        }
    )


def evaluate_runtime_device_route_from_probes(
    probes: object,
    *,
    diagnostic_reports: object = None,
    requested_backends: object = None,
    required_available_backends: object = None,
    required_ready_backends: object = None,
) -> dict[str, object]:
    """Route full committed probes without rebuilding their evidence in Python."""

    if probes is None:
        probe_values: list[object] = []
    elif isinstance(probes, Mapping) or isinstance(probes, (str, bytes, bytearray)):
        raise TypeError("probes must be an iterable of mappings")
    else:
        try:
            probe_values = list(probes)  # type: ignore[arg-type]
        except TypeError as exc:
            raise TypeError("probes must be an iterable of mappings") from exc

    canonical_probes = []
    for index, probe in enumerate(probe_values):
        if not isinstance(probe, Mapping):
            raise TypeError(f"probes[{index}] must be a mapping")
        canonical_probes.append(_runtime_probe_contract_payload(probe))

    if diagnostic_reports is None:
        diagnostic_values: list[object] = []
    elif isinstance(diagnostic_reports, Mapping) or isinstance(
        diagnostic_reports, (str, bytes, bytearray)
    ):
        raise TypeError("diagnostic_reports must be an iterable of mappings")
    else:
        try:
            diagnostic_values = list(diagnostic_reports)  # type: ignore[arg-type]
        except TypeError as exc:
            raise TypeError(
                "diagnostic_reports must be an iterable of mappings"
            ) from exc
    canonical_diagnostics = []
    for index, report in enumerate(diagnostic_values):
        if not isinstance(report, Mapping):
            raise TypeError(f"diagnostic_reports[{index}] must be a mapping")
        canonical_diagnostics.append(dict(report))

    evaluate = _native_runtime_device_route_function(
        "_runtime_device_route_evaluate_probes"
    )
    payload = evaluate(
        {
            "probes": canonical_probes,
            "diagnostic_reports": canonical_diagnostics,
            "requested_backends": _runtime_device_route_values(
                requested_backends,
                field="requested_backends",
            ),
            "required_available_backends": _runtime_device_route_values(
                required_available_backends,
                field="required_available_backends",
            ),
            "required_ready_backends": _runtime_device_route_values(
                required_ready_backends,
                field="required_ready_backends",
            ),
        }
    )
    return _require_trusted_runtime_device_route_contract(payload)


def runtime_device_report_fields(
    source: object,
    *,
    describe_runtime_devices=None,
    field_prefix: str = "",
    runtime_device_backends_key: str = "runtime_device_backends",
    required_runtime_device_backends_key: str = "required_runtime_device_backends",
    required_runtime_device_ready_backends_key: str = (
        "required_runtime_device_ready_backends"
    ),
) -> dict[str, object]:
    backends = runtime_device_backends_from_source(
        source,
        runtime_device_backends_key=runtime_device_backends_key,
        required_runtime_device_backends_key=required_runtime_device_backends_key,
        required_runtime_device_ready_backends_key=(
            required_runtime_device_ready_backends_key
        ),
    )
    required = unique_stripped_values(
        _runtime_import_source_values(source, required_runtime_device_backends_key)
    )
    ready_required = unique_stripped_values(
        _runtime_import_source_values(
            source,
            required_runtime_device_ready_backends_key,
        )
    )
    if not backends:
        return {
            f"{field_prefix}runtime_device_report_requested": False,
            f"{field_prefix}runtime_device_report_backends": "none",
            f"{field_prefix}runtime_device_report_successful_probe_backends": "none",
            f"{field_prefix}runtime_device_report_available_backends": "none",
            f"{field_prefix}runtime_device_report_ready_backends": "none",
            f"{field_prefix}runtime_device_report_not_ready_backends": "none",
            f"{field_prefix}runtime_device_report_error_backends": "none",
            f"{field_prefix}runtime_device_report_statuses": "none",
            f"{field_prefix}runtime_device_reports_json": "[]",
            f"{field_prefix}required_runtime_device_backends": csv_label(required),
            f"{field_prefix}required_runtime_device_backends_missing": "none",
            f"{field_prefix}required_runtime_device_backends_unknown": "none",
            f"{field_prefix}required_runtime_device_backends_passed": (
                None if not required else False
            ),
            f"{field_prefix}required_runtime_device_ready_backends": (
                csv_label(ready_required)
            ),
            f"{field_prefix}required_runtime_device_ready_backends_missing": "none",
            f"{field_prefix}required_runtime_device_ready_backends_unknown": "none",
            f"{field_prefix}required_runtime_device_ready_backends_passed": (
                None if not ready_required else False
            ),
        }

    describe = describe_runtime_devices or _default_describe_runtime_devices()
    describe_kwargs: dict[str, object] = {"continue_on_error": True}
    if describe_runtime_devices is None:
        describe_kwargs.update(
            {
                "required_available_backends": required,
                "required_ready_backends": ready_required,
            }
        )
    try:
        summary = describe(backends, **describe_kwargs)
    except Exception as exc:
        reports = [
            {
                "backend": backend,
                "requested_backend": backend,
                "runtime_ready": False,
                "runtime_status": "error",
                "error": str(exc),
            }
            for backend in backends
        ]
    else:
        if isinstance(summary, Mapping):
            reports = [
                row for row in summary.get("reports", [])
                if isinstance(row, Mapping)
            ]
        else:
            reports = []
    contract = evaluate_runtime_device_route(
        reports,
        requested_backends=backends,
        required_available_backends=required,
        required_ready_backends=ready_required,
    )
    available = list(contract.get("available_backends", []))
    successful_probes = list(contract.get("successful_probe_backends", []))
    ready = list(contract.get("ready_backends", []))
    not_ready = list(contract.get("not_ready_backends", []))
    error_backends = list(contract.get("error_backends", []))
    status_by_backend = contract.get("status_by_backend", {})
    if not isinstance(status_by_backend, Mapping):
        raise RuntimeError("native runtime-device route core returned invalid statuses")
    statuses = [
        f"{backend}={status_by_backend.get(backend, 'missing')}" for backend in backends
    ]
    missing_required = list(contract.get("required_available_backends_missing", []))
    unknown_required = list(contract.get("required_available_backends_unknown", []))
    missing_ready_required = list(contract.get("required_ready_backends_missing", []))
    failures = list(contract.get("failures", []))
    persisted_contract = dict(contract)
    persisted_contract.pop("reports", None)
    return {
        f"{field_prefix}runtime_device_report_requested": True,
        f"{field_prefix}runtime_device_report_backends": csv_label(backends),
        f"{field_prefix}runtime_device_report_successful_probe_backends": csv_label(
            successful_probes
        ),
        f"{field_prefix}runtime_device_report_available_backends": csv_label(available),
        f"{field_prefix}runtime_device_report_ready_backends": csv_label(ready),
        f"{field_prefix}runtime_device_report_not_ready_backends": csv_label(not_ready),
        f"{field_prefix}runtime_device_report_error_backends": csv_label(
            error_backends
        ),
        f"{field_prefix}runtime_device_report_statuses": csv_label(statuses),
        f"{field_prefix}runtime_device_reports_json": json.dumps(
            reports,
            ensure_ascii=False,
            sort_keys=True,
        ),
        f"{field_prefix}runtime_device_route_contract_json": json.dumps(
            persisted_contract,
            ensure_ascii=False,
            sort_keys=True,
        ),
        f"{field_prefix}runtime_device_route_contract_version": contract.get(
            "contract_version"
        ),
        f"{field_prefix}runtime_device_route_semantic_owner": contract.get(
            "semantic_owner"
        ),
        f"{field_prefix}runtime_device_route_semantic_backend": contract.get(
            "semantic_backend"
        ),
        f"{field_prefix}runtime_device_route_fallback_backends": csv_label(
            contract.get("fallback_backends")
        ),
        f"{field_prefix}runtime_device_native_ready_backends": csv_label(
            contract.get("native_ready_backends")
        ),
        f"{field_prefix}runtime_device_native_not_ready_backends": csv_label(
            contract.get("native_not_ready_backends")
        ),
        f"{field_prefix}runtime_device_native_readiness_unknown_backends": csv_label(
            contract.get("native_readiness_unknown_backends")
        ),
        f"{field_prefix}runtime_device_route_not_ready_backends": csv_label(
            contract.get("route_not_ready_backends")
        ),
        f"{field_prefix}runtime_device_route_readiness_unknown_backends": csv_label(
            contract.get("route_readiness_unknown_backends")
        ),
        f"{field_prefix}runtime_device_route_failures": csv_label(failures),
        f"{field_prefix}required_runtime_device_backends": csv_label(required),
        f"{field_prefix}required_runtime_device_backends_missing": (
            csv_label(missing_required) if required else "none"
        ),
        f"{field_prefix}required_runtime_device_backends_unknown": (
            csv_label(unknown_required) if required else "none"
        ),
        f"{field_prefix}required_runtime_device_backends_passed": (
            contract.get("required_available_backends_passed")
        ),
        f"{field_prefix}required_runtime_device_ready_backends": (
            csv_label(ready_required)
        ),
        f"{field_prefix}required_runtime_device_ready_backends_missing": (
            csv_label(missing_ready_required) if ready_required else "none"
        ),
        f"{field_prefix}required_runtime_device_ready_backends_unknown": (
            csv_label(contract.get("required_ready_backends_unknown"))
            if ready_required
            else "none"
        ),
        f"{field_prefix}required_runtime_device_ready_backends_passed": (
            contract.get("required_ready_backends_passed")
        ),
    }


def runtime_device_requirement_failures(
    row: Mapping[str, object],
    *,
    field_prefix: str = "",
    failure_prefix: str = "runtime_device",
) -> list[str]:
    contract_failures_key = f"{field_prefix}runtime_device_route_failures"
    if contract_failures_key in row:
        return csv_values(row.get(contract_failures_key))
    failures = []
    if row.get(f"{field_prefix}required_runtime_device_backends_passed") is False:
        unknown = set(
            csv_values(row.get(f"{field_prefix}required_runtime_device_backends_unknown"))
        )
        for backend in sorted(
            csv_values(row.get(f"{field_prefix}required_runtime_device_backends_missing"))
        ):
            status = "availability_unknown" if backend in unknown else "unavailable"
            failures.append(f"{failure_prefix}_{status}:{backend}")
    if row.get(f"{field_prefix}required_runtime_device_ready_backends_passed") is False:
        for backend in sorted(
            csv_values(
                row.get(
                    f"{field_prefix}required_runtime_device_ready_backends_missing"
                )
            )
        ):
            failures.append(f"{failure_prefix}_not_ready:{backend}")
    return failures


def runtime_import_preflight_report(
    *,
    runtime_imports: object = None,
    runtime_import_presets: object = None,
    required_runtime_imports: object = None,
    required_runtime_import_presets: object = None,
    runtime_device_backends: object = None,
    required_runtime_device_backends: object = None,
    required_runtime_device_ready_backends: object = None,
    require_all: bool = False,
    preset_modules: Mapping[str, Iterable[str]] | None = None,
    describe_runtime_devices=None,
) -> dict[str, object]:
    requested_imports = unique_stripped_values(runtime_imports)
    requested_presets = unique_stripped_values(runtime_import_presets)
    required_imports = unique_stripped_values(required_runtime_imports)
    required_presets = unique_stripped_values(required_runtime_import_presets)
    requested_devices = unique_stripped_values(runtime_device_backends)
    required_devices = unique_stripped_values(required_runtime_device_backends)
    required_ready_devices = unique_stripped_values(
        required_runtime_device_ready_backends
    )
    if require_all:
        required_imports = unique_stripped_values(
            [*requested_imports, *required_imports]
        )
        required_presets = unique_stripped_values(
            [*requested_presets, *required_presets]
        )
        required_devices = unique_stripped_values(
            [*requested_devices, *required_devices]
        )

    report = runtime_import_probe_fields(
        {
            "runtime_imports": requested_imports,
            "runtime_import_presets": requested_presets,
            "required_runtime_imports": required_imports,
            "required_runtime_import_presets": required_presets,
        },
        preset_modules=preset_modules,
    )
    report.update(
        runtime_device_report_fields(
            {
                "runtime_device_backends": requested_devices,
                "required_runtime_device_backends": required_devices,
                "required_runtime_device_ready_backends": required_ready_devices,
            },
            describe_runtime_devices=describe_runtime_devices,
        )
    )
    import_failures = runtime_import_requirement_failures(report)
    device_failures = runtime_device_requirement_failures(report)
    failures = [*import_failures, *device_failures]
    report.update(
        {
            "runtime_import_preflight_required": bool(
                required_imports
                or required_presets
                or required_devices
                or required_ready_devices
            ),
            "runtime_import_preflight_require_all": bool(require_all),
            "runtime_import_preflight_failures": csv_label(failures),
            "runtime_import_preflight_passed": not failures,
        }
    )
    return report


def runtime_import_preflight_summary_lines(
    report: Mapping[str, object],
) -> list[str]:
    lines = [
        (
            "runtime_import_preflight "
            f"passed={report.get('runtime_import_preflight_passed')} "
            f"required={report.get('runtime_import_preflight_required')} "
            f"require_all={report.get('runtime_import_preflight_require_all')}"
        ),
        (
            "runtime_imports "
            f"requested={report.get('runtime_imports_requested', 'none')} "
            f"imported={report.get('runtime_imports_imported', 'none')} "
            f"failed={report.get('runtime_imports_failed', 'none')} "
            f"all_ok={report.get('runtime_imports_all_ok')}"
        ),
        (
            "runtime_import_presets "
            f"requested={report.get('runtime_import_presets', 'none')} "
            f"satisfied={report.get('runtime_import_presets_satisfied', 'none')} "
            f"failed={report.get('runtime_import_presets_failed', 'none')} "
            "missing_modules="
            f"{report.get('runtime_import_preset_missing_modules', 'none')}"
        ),
    ]
    if report.get("runtime_device_report_requested"):
        lines.append(
            "runtime_device_reports "
            f"backends={report.get('runtime_device_report_backends', 'none')} "
            "probe_success="
            f"{report.get('runtime_device_report_successful_probe_backends', 'none')} "
            "native_available="
            f"{report.get('runtime_device_report_available_backends', 'none')} "
            f"ready={report.get('runtime_device_report_ready_backends', 'none')} "
            f"errors={report.get('runtime_device_report_error_backends', 'none')} "
            f"statuses={report.get('runtime_device_report_statuses', 'none')}"
        )
    install_hints = str(report.get("runtime_import_failed_install_hints", "none"))
    if install_hints and install_hints != "none":
        lines.append(f"runtime_import_failed_install_hints {install_hints}")
    failures = str(report.get("runtime_import_preflight_failures", "none"))
    if failures and failures != "none":
        lines.append(f"runtime_import_preflight_failures {failures}")
    return lines


def write_runtime_import_preflight_report(
    report: Mapping[str, object],
    path: str | Path,
) -> str:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(dict(report), ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return str(output_path)


def _runtime_import_arg_parser() -> argparse.ArgumentParser:
    preset_choices = sorted(TRANSFORMERS_TRACE_RUNTIME_IMPORT_PRESETS)
    parser = argparse.ArgumentParser(
        description=(
            "Probe optional Python runtime imports for SpiralTorch interop and "
            "fine-tuning handoffs."
        ),
    )
    parser.add_argument(
        "--runtime-import",
        "--import",
        dest="runtime_imports",
        action="append",
        default=[],
        help="Python module to import. May be repeated.",
    )
    parser.add_argument(
        "--runtime-import-preset",
        "--preset",
        dest="runtime_import_presets",
        action="append",
        choices=preset_choices,
        default=[],
        help=(
            "Named import bundle to probe. Use hf-runtime for Transformers, "
            "hf-finetune for datasets/accelerate/safetensors, hf-full-finetune "
            "for local AutoModelForCausalLM Trainer runs, hf-gpt2-ft as the "
            "legacy alias, hf-peft for adapter-only workflows, "
            "hf-peft-finetune for adapter Trainer runs, or hf-trl-sft for "
            "TRL SFT handoffs."
        ),
    )
    parser.add_argument(
        "--require",
        dest="require_all",
        action="store_true",
        help="Fail unless every requested import and preset is satisfied.",
    )
    parser.add_argument(
        "--require-runtime-import",
        "--require-import",
        dest="required_runtime_imports",
        action="append",
        default=[],
        help="Module that must import successfully. May be repeated.",
    )
    parser.add_argument(
        "--require-runtime-import-preset",
        "--require-preset",
        dest="required_runtime_import_presets",
        action="append",
        choices=preset_choices,
        default=[],
        help="Preset that must be satisfied. May be repeated.",
    )
    parser.add_argument(
        "--runtime-device-backend",
        "--device-backend",
        dest="runtime_device_backends",
        action="append",
        default=[],
        help=(
            "Backend to inspect with spiraltorch.describe_runtime_devices(). "
            "May be repeated; does not fail unless paired with a require flag."
        ),
    )
    parser.add_argument(
        "--require-runtime-device-backend",
        "--require-device-backend",
        dest="required_runtime_device_backends",
        action="append",
        default=[],
        help=(
            "Fail unless this native backend is known ready without a surrogate. "
            "May be repeated."
        ),
    )
    parser.add_argument(
        "--require-runtime-device-ready-backend",
        "--require-device-ready-backend",
        dest="required_runtime_device_ready_backends",
        action="append",
        default=[],
        help=(
            "Fail unless this backend has a runtime-ready direct or surrogate route. "
            "May be repeated."
        ),
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="Print available preset expansions and exit.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON instead of summary lines.",
    )
    parser.add_argument(
        "--json-out",
        help="Optional path for a machine-readable preflight JSON artifact.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress human-readable output; exit code still reflects gates.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _runtime_import_arg_parser()
    args = parser.parse_args(argv)
    if args.list_presets:
        if args.json:
            print(
                json.dumps(
                    TRANSFORMERS_TRACE_RUNTIME_IMPORT_PRESETS,
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        elif not args.quiet:
            for row in runtime_import_preset_modules(
                sorted(TRANSFORMERS_TRACE_RUNTIME_IMPORT_PRESETS)
            ):
                print(row)
        return 0

    report = runtime_import_preflight_report(
        runtime_imports=args.runtime_imports,
        runtime_import_presets=args.runtime_import_presets,
        required_runtime_imports=args.required_runtime_imports,
        required_runtime_import_presets=args.required_runtime_import_presets,
        runtime_device_backends=args.runtime_device_backends,
        required_runtime_device_backends=args.required_runtime_device_backends,
        required_runtime_device_ready_backends=(
            args.required_runtime_device_ready_backends
        ),
        require_all=args.require_all,
    )
    if args.json_out:
        write_runtime_import_preflight_report(report, args.json_out)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    elif not args.quiet:
        for line in runtime_import_preflight_summary_lines(report):
            print(line)
    return 0 if report["runtime_import_preflight_passed"] else 1


if __name__ == "__main__":  # pragma: no cover - exercised by CLI smoke.
    raise SystemExit(main(sys.argv[1:]))
