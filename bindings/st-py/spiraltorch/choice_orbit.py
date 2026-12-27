"""Rotate the presentation of finite choices, then compare them in one frame.

The model reports relative weights, not hidden logits or calibrated confidences.
Only the Rust core defines the action, the readout and its logit pullback.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
import json
from string import ascii_uppercase
import time
from typing import TYPE_CHECKING, Any, List, Literal, Tuple, TypeVar, Union
from uuid import uuid4

from ._choice_evidence import evidence, event_trace, receipt
from .zspace_inference import ZSpacePartialBundle

if TYPE_CHECKING:
    from . import AutogradTensor
    from .api_llm_runtime import ApiLLMTrace, ApiLLMZSpaceRuntime


def _supports_patch_write_mask(extension: Any) -> bool:
    version = getattr(extension, "CHOICE_PATCH_WRITE_MASK_VERSION", None)
    return type(version) is int and version == 1


def _native(name: str) -> Callable[..., Any]:
    from . import _rs

    op = getattr(_rs, name, None)
    if not callable(op):
        raise RuntimeError(f"choice orbits need a matching SpiralTorch Rust extension with {name}")
    return op


def choice_orbit_orders(size: int, *, mirrored: bool = False) -> list[list[int]]:
    """Return left rotations and optionally those of the reversed ring.

    Each entry maps display slot to canonical index. The ordinary plan has
    2..64 choices; mirrored plans have 3..32 choices with two cycles.
    """
    if type(size) is not int:
        raise TypeError("size must be an integer")
    if type(mirrored) is not bool:
        raise TypeError("mirrored must be a bool")
    return _native("_choice_orbit_orders")(size, mirrored=mirrored)


def zspace_choice_orbit(
    rows: Sequence[Sequence[float]],
    *,
    orders: Sequence[Sequence[int]] | None = None,
    input_kind: str = "weights",
) -> dict[str, Any]:
    """Align score rows and compute the squared-Hellinger barycenter in Rust.

    Provide lists or tuples, one per view. Without orders, supply one view per
    choice in choice_orbit_orders order. With explicit permutations repeated
    views count repeatedly. For the same three options displayed three times
    WITHOUT rotation pass orders=[[0, 1, 2]] * 3. For two views of the same
    three options use orders=[[0, 1, 2]] * 2. Read result["selected"] in the
    original option order: 0 is the first option; only None means a tie.
    Compare result["arithmetic_selected"] for the arithmetic mean.
    Only "logits" yields d(dispersion)/d(rows), not a hosted-model gradient.
    """
    return _native("_zspace_choice_orbit")(
        {"rows": rows, "orders": orders, "input": input_kind}
    )


def choice_orbit_penalty(
    logits: Sequence[Sequence[float]],
    target: int,
    *,
    consistency: float,
    alignment: float,
    orders: Sequence[Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Local additive penalty and its derivative, not cross-entropy.

    Supply one example with a logit row per presentation in display order.
    The target here is the original canonical index, unlike the per-display
    slot targets of nn.ChoiceOrbitCrossEntropy. No provider is called.
    """
    return _native("_choice_orbit_penalty")({
        "logits": logits, "target": target, "orders": orders,
        "consistency": consistency, "alignment": alignment,
    })


# The bounded JSON bridge deliberately does not iterate arbitrary sequences.
# Lists are invariant, so allow both homogeneous and mixed edit containers.
_Edit = Union[List[int], Tuple[int, ...]]
_Axis = Union[List[str], Tuple[str, ...]]
_WriteMask = Union[List[bool], Tuple[bool, ...]]
_Orders = Union[List[List[int]], List[Tuple[int, ...]], List[_Edit], Tuple[_Edit, ...]]
_History = TypeVar("_History", bound=_Orders)


def choice_paths(paths: list[_History] | tuple[_History, ...]) -> dict[str, Any]:
    """Keep alternative histories separate through a chain of local edits.

    Pass lists or tuples at all three levels. paths[h][t][i] maps old ID i
    to its destination in edit t of history h.
    No cross-products or probabilities are inferred. Each returned frame
    (including time zero) gives candidate maps from INITIAL IDs to current
    IDs and the destination shared by all histories, or None per disagreement.
    Apply a frame's candidates to the initial state, not the previous blend.
    """
    return _native("_choice_paths")({"paths": paths})


@dataclass(frozen=True)
class ChoiceTrace:
    """A reusable, immutable Rust cursor. Construct with :func:`choice_trace`."""

    _cursor: Any

    def frame(self) -> dict[str, Any]:
        """Snapshot in path order. Columns of positions and first_hits follow starts."""
        return self._cursor.frame()

    def advance(
        self, *, shared: _Edit | None = None,
        maps: _Orders | None = None, holders: _Edit | None = None,
    ) -> ChoiceTrace:
        """Return the next cursor without mutating this one.

        Supply one shared permutation or one map per path. By default
        map[old_slot] is the new slot. With holders=[a,b,c], the map is
        on roles: object holders[i] moves to the pre-edit location of
        holders[map[i]] in its own path. Other objects stay put.
        """
        return ChoiceTrace(self._cursor.advance({
            "shared": shared, "maps": maps, "holders": holders,
        }))

    def gather_orders(self) -> list[list[int]]:
        """Initial object ID by current slot, only for fully tracked cursors."""
        return self._cursor.gather_orders()

    def outcomes(self, ids: _Edit, *, include_hits: bool = False) -> dict[str, Any]:
        """Distinct joint outcomes and the column index for each path.

        If requested, first-hit times distinguish otherwise identical outcomes.
        A path with zero learned weight still belongs to the declared menu.
        """
        return self._cursor.outcomes({"ids": ids, "include_hits": include_hits})

    def weighted(
        self, laws: AutogradTensor, ids: _Edit, *, include_hits: bool = False,
    ) -> list[dict[str, Any]]:
        """One outcome, its path IDs and its probability under each of 1..64 laws.

        For inspection only. Use readout() for gradients. Zero mass does
        not remove an outcome from the declared menu.
        """
        return self._cursor.weighted(laws, {"ids": ids, "include_hits": include_hits})

    def readout(
        self, laws: AutogradTensor, ids: _Edit, *, include_hits: bool = False,
    ) -> AutogradTensor:
        """Mix each row of path probabilities into the columns of outcomes().

        Only laws is differentiable. Supply probabilities, not logits.
        """
        return self._cursor.readout(laws, {"ids": ids, "include_hits": include_hits})


def choice_trace(
    starts: _Edit, *, width: int, paths: int = 1, watch: int | None = None,
) -> ChoiceTrace:
    """Track selected initial IDs through 1..64 histories on 2..64 slots.

    Pass lists or tuples for IDs and permutations, including nested rows.
    Set watch to a fixed slot to remember first arrivals, including step 0.
    No path, signal or probabilities are inferred from the observations.
    """
    return ChoiceTrace(_native("_ChoiceTrace")({
        "width": width, "paths": paths, "starts": starts, "watch": watch,
    }))


def _probe_values(values: Sequence[Any], hint: str) -> list[Any]:
    # Copy at most one element beyond the Rust limit for shape validation.
    if isinstance(values, (str, bytes, bytearray, memoryview)) or not isinstance(values, Sequence):
        raise TypeError(hint)
    return list(islice(values, 65))


def _probe_matrix(rows: Sequence[Sequence[float]], name: str = "likelihoods") -> list[list[float]]:
    hint = f"use a sequence of rows for {name}; for a single row pass {name}=[event_row]"
    return [_probe_values(r, hint) for r in _probe_values(rows, hint)]


def choice_probe_plan(
    likelihoods: Sequence[Sequence[float]], budget: int, *,
    geometry: Literal["root", "probability"] = "root", ridge: float = .05,
) -> dict[str, Any]:
    """Choose distinct binary questions before observing any answers.

    Entry [i][j] is P(yes to question i | hypothesis j), not a vote
    or a posterior. Pass lists or tuples. A row need not sum to one.
    Returns row IDs, regularized log-determinant gains and inert IDs.
    near_best lists competitive IDs and gains (relative gap <= 1e-12)
    along the selected prefix; it does not change the original choices.
    """
    return _native("_choice_probe_plan")({
        "likelihoods": _probe_matrix(likelihoods), "budget": budget, "geometry": geometry, "ridge": ridge,
    })


def choice_target_plan(
    likelihoods: Sequence[Sequence[float]], targets: Sequence[Sequence[float]], budget: int, *,
    geometry: Literal["probability", "root"] = "probability", ridge: float = .05,
) -> dict[str, Any]:
    """Choose questions for specific downstream events, before observing answers.

    Both matrices have one column per hypothesis, in identical order. Each
    target row contains hypothetical event probabilities, not observed labels.
    Pass lists or tuples. Geometry transforms the probe rows only. The reported
    risk is a linear design score, not a measured error or probability. A
    shorter plan means there was no further resolvable linear gain.
    near_best lists competitive IDs and risk decreases at each step
    (relative gap <= 1e-12). The selected row is always included.
    """
    return _native("_choice_target_plan")({
        "likelihoods": _probe_matrix(likelihoods), "targets": _probe_matrix(targets, "targets"), "budget": budget,
        "geometry": geometry, "ridge": ridge,
    })


def choice_decision(
    checks: Sequence[Sequence[int]], outcome: Sequence[int], selected: Sequence[int],
    answers: Sequence[int | None], *, mistake_cost: int | None = None,
    hold_cost: int | None = None,
) -> dict[str, Any]:
    """Resolve deterministic binary checks, or return decision=None to hold.

    Check rows and the single outcome vector use the same hypothesis order.
    Supply integer 0/1 values and one answer per selected row, using None
    for missing observations. Default: require unanimous remaining outcomes.
    Optional positive integer costs count each surviving column equally.
    No check, a missing answer, contradiction or tie always holds.
    """
    return _native("_choice_decision")({
        "checks": _probe_matrix(checks, "checks"),
        "outcome": _probe_values(outcome, "use one outcome vector"),
        "selected": _probe_values(selected, "use the list of selected row IDs"),
        "answers": _probe_values(answers, "use a list of answers; None means missing"),
        "mistake_cost": mistake_cost, "hold_cost": hold_cost,
    })


def choice_event_bounds(
    left: list[int] | tuple[int, ...], right: list[int] | tuple[int, ...],
    event: list[list[bool]] | tuple[tuple[bool, ...], ...],
    *, limits: list[dict[str, int]] | tuple[dict[str, int], ...] | None = None,
) -> dict[str, Any]:
    """Find extreme event counts given two equal-size inventories.

    left and right are counts per label (rows and columns, zero-based).
    event[i][j] counts a pair of labels i and j. A False entry is a
    non-event, not a forbidden pairing. Without limits the maximum's
    cover bounds hits; the minimum's cover bounds misses.

    For extra observations, supply a nonempty list of cell limits such
    as [{"row": 1, "column": 2, "upper": 0}]. Give lower, upper or both
    once per cell. In this mode check feasible before reading minimum
    or maximum. Witnesses carry potentials instead of covers; infeasible
    inventories report an obstruction, not a zero count. For a single
    decisive follow-up, see choice_event_question. Never use just the
    two witness tables as the full catalogue in choice_decision.
    """
    if limits is not None:
        return _native("_choice_limited_event_bounds")({
            "left": left, "right": right, "event": event, "limits": limits,
        })
    return _native("_choice_event_bounds")({"left": left, "right": right, "event": event})


def choice_event_question(
    left: list[int] | tuple[int, ...], right: list[int] | tuple[int, ...],
    event: list[list[bool]] | tuple[tuple[bool, ...], ...], *,
    threshold: int, questions: list[dict[str, int]] | tuple[dict[str, int], ...],
    limits: list[dict[str, int]] | tuple[dict[str, int], ...] | None = None,
) -> dict[str, Any]:
    """Can one observed cell settle whether event hits reach threshold?

    Use the row counts, column counts, boolean mask and optional limits
    from choice_event_bounds. Each of 1..64 questions is a dict such as
    {"row": 0, "column": 1, "at_least": 2}: are there >=2 such pairs?
    Indices start at zero. Both cuts and the overall threshold are inclusive.

    before and each hypothetical no/yes branch give the minimum and maximum
    over ALL feasible integer tables and a boolean decision (None: hold).
    A branch of None means contradictory evidence; a feasible branch with
    branch["decision"] is None means the evidence is insufficient.
    selected is the first question index with two feasible, definite and
    opposite decisions, or None. Index 0 is valid. Do not act on a branch
    until you observe its answer.
    """
    return _native("_choice_event_question")({
        "left": left, "right": right, "event": event, "threshold": threshold,
        "questions": questions, "limits": [] if limits is None else limits,
    })


def choice_weave_plan(
    left: _Edit, right: _Edit, *, orders: _Orders | None = None,
) -> dict[str, Any]:
    """Joint alternatives that preserve two count histograms.

    Counts are nonnegative 32-bit integers. Each order lists canonical
    right-hand IDs along a common interval, by default all rotations.
    basis[k][i * len(right) + j] is the joint mass under order k.
    This is a family of couplings, not an observed correlation.
    """
    return _native("_choice_weave_plan")({"left": left, "right": right, "orders": orders})


def choice_weave(
    weights: AutogradTensor, left: _Edit, right: _Edit, *,
    orders: _Orders | None = None,
) -> AutogradTensor:
    """Mix joint alternatives with local probability rows, not logits.

    Use row_softmax or row_entmax15 first. Each resulting row is a
    flattened joint distribution in left-major order. Only the mixture
    is trainable; both histograms are fixed. See choice_weave_plan.
    """
    return _native("_choice_weave")(weights, {"left": left, "right": right, "orders": orders})


@dataclass(frozen=True)
class ChoiceLedger:
    """Persistent categorical memory. Construct with :func:`choice_ledger`."""

    _ledger: Any

    def state(self) -> AutogradTensor:
        """Current differentiable logits. Editing them separately leaves this chain."""
        return self._ledger.state()

    def write_mask(self) -> tuple[bool, ...]:
        """Return current branch permissions, not temporary event selectors."""
        return tuple(self._ledger.write_mask())

    def route_history(self) -> tuple[bool, ...]:
        """Which rows admitted a tracked routes tensor since creation or a cut?

        For a True row, at least one permitted event used a routes tensor
        requiring gradients and two distinct permutations. Tracking is
        tensor-wide: even a constant row of that tensor can qualify. This
        does not establish a dependency on any parameter. Probe a specific
        edge with state().vector_jacobian_product(input, seed). Detach and
        snapshot reload clear all bits, but sealing does not. For a live
        comparison, print(spiraltorch.example_source("choice-sensitivity")).
        """
        return tuple(self._ledger.route_history())

    def advance(
        self, routes: AutogradTensor, candidates: _Orders, *,
        geometry: Literal["root", "probability"] = "root",
        event_mask: _WriteMask | None = None,
    ) -> ChoiceLedger:
        """Apply one patch without changing the branch's permissions.

        Each candidate maps old IDs to new IDs: [1, 2, 0] sends 0 to 1.
        route_history records tracked participation, not the size or sign
        of the current derivative. See example_source("choice-sensitivity").

        With event_mask, only permitted rows marked True participate on
        this step. None means all permitted rows. Use restrict for a seal.
        No participants: validate inputs and reuse the previous graph.
        """
        spec: dict[str, Any] = {"candidates": candidates, "geometry": geometry}
        if event_mask is not None:
            spec["event_mask"] = event_mask
        return ChoiceLedger(self._ledger.advance(routes, spec))

    def detach(self) -> ChoiceLedger:
        """Cut backward history at the current values without dropping locks."""
        return ChoiceLedger(self._ledger.detach())

    def restrict(self, *, write_mask: _WriteMask) -> ChoiceLedger:
        """Seal additional rows on a new branch, retaining backward history."""
        return ChoiceLedger(self._ledger.restrict({"write_mask": write_mask}))

    def snapshot(self, *, row_ids: _Axis, column_ids: _Axis) -> dict[str, Any]:
        """Export f32 bits, supplied ordered IDs and write policy, not the graph.

        For 1..64 rows. Supply unique, nonblank IDs of at most 64 UTF-8 bytes
        per axis. The result is a plain JSON-compatible dict, not authenticated.
        """
        return self._ledger.snapshot({"row_ids": row_ids, "column_ids": column_ids})

    @classmethod
    def from_snapshot(
        cls, data: dict[str, Any], *, row_ids: _Axis, column_ids: _Axis,
        write_mask: _WriteMask,
    ) -> ChoiceLedger:
        """Restore trusted data as a constant after checking order and permissions."""
        axes = {"row_ids": row_ids, "column_ids": column_ids}
        return cls(_native("_ChoiceLedger").from_snapshot(data, axes, {"write_mask": write_mask}))


def choice_ledger(
    state: AutogradTensor, *, write_mask: _WriteMask,
) -> ChoiceLedger:
    """Bind row permissions across edits. For example:

    >>> import spiraltorch as st
    >>> x = st.AutogradTensor.constant(st.tensor([[4., 0.], [4., 0.]]))
    >>> s = st.AutogradTensor.variable(st.tensor([[0., 0.]]))
    >>> book = st.choice_ledger(x, write_mask=[False, True])
    >>> book.advance(s, [[0, 1], [1, 0]]).route_history()
    (False, True)
    """
    return ChoiceLedger(_native("_ChoiceLedger")(state, {"write_mask": write_mask}))


def choice_patch(
    state: AutogradTensor,
    routes: AutogradTensor,
    candidates: _Orders,
    *,
    geometry: Literal["root", "probability"] = "root",
    write_mask: list[bool] | tuple[bool, ...] | None = None,
) -> AutogradTensor:
    """Write a mixture of candidate permutations into a categorical memory.

    Both inputs are logit graphs. Supply state (rows, IDs) and route scores
    (rows, candidates), or one shared route row. Candidate k maps old to new
    IDs. These are simultaneous alternatives, not a time series or labels.

    Rust mixes square roots or probabilities, preserving mass separately
    within each connected group. Common fixed slots keep their exact logits.
    Include an identity candidate if the model should learn not to write.
    To forbid writes, pass one boolean per state row in write_mask. False
    copies all logits and the incoming gradient, with no route contribution.
    The mask must come from the application, not hidden target labels.
    """
    plan: dict[str, Any] = {"candidates": candidates, "geometry": geometry}
    if write_mask is not None:
        from . import _rs

        if not _supports_patch_write_mask(_rs):
            raise RuntimeError("write_mask requires a matching SpiralTorch Rust extension (version 1)")
        plan["write_mask"] = write_mask
    return _native("_choice_patch")(state, routes, plan)


def choice_transport_penalty(
    logits: Sequence[Sequence[float]],
    transitions: Sequence[Sequence[int]],
    *,
    move_weight: float = 1.0,
    keep_weight: float = 1.0,
) -> dict[str, Any]:
    """Supervise a trajectory using known old-ID to new-ID bijections.

    Pass lists or tuples: 2..64 consecutive rows of 2..64 logits and exactly
    one permutation per adjacent pair. transitions[t][i] names the destination
    of ID i from frame t to t+1. Use an explicit identity for no change.
    The penalty is a mean over transitions. logit_gradient is in the input
    slots, not the aligned time-zero frame described by orders.

    Use as an addend to a local supervised loss: a uniform trajectory costs
    zero too. Do not feed answer-derived transitions to an inference model.
    """
    return _native("_choice_transport_penalty")({
        "logits": logits, "transitions": transitions,
        "move_weight": move_weight, "keep_weight": keep_weight,
    })


def choice_transport_loss(
    logits: AutogradTensor,
    transitions: Sequence[Sequence[int]],
    *,
    move_weight: float = 1.0,
    keep_weight: float = 1.0,
) -> AutogradTensor:
    """Scalar training addend for one chain of predicted logit rows.

    Same forward maps and edge mean as choice_transport_penalty. Rust
    captures a first-order derivative at the current logits on the host.
    Add this to a supervised objective before backward(). Do not concatenate
    independent sequences: the last frame would affect the next example.
    """
    return _native("_choice_transport_loss")(logits, {
        "transitions": transitions, "move_weight": move_weight, "keep_weight": keep_weight,
    })


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate choice key")
    return result


def _scores(trace: ApiLLMTrace, labels: str) -> tuple[int, ...]:
    from .api_llm_runtime import _finish_reason_completed

    if not isinstance(trace.finish_reason, str) or not _finish_reason_completed(trace.finish_reason.lower()):
        raise ValueError("choice response requires a completed finish reason")
    if len(trace.text) > 4096:
        raise ValueError("choice response too long")
    try:
        values = json.loads(trace.text, object_pairs_hook=_unique_pairs)
    except (ValueError, RecursionError):
        raise ValueError("expected one JSON object with unique choice keys") from None
    if not isinstance(values, dict) or set(values) != set(labels):
        raise ValueError("choice response must include exactly the displayed labels")
    row = tuple(values[label] for label in labels)
    if any(type(x) is not int or not 0 <= x <= 100 for x in row) or not any(row):
        raise ValueError("expected integer weights in [0, 100] with positive total")
    return row


@dataclass(frozen=True)
class ChoiceOrbitView:
    """One local presentation, without having to parse the model-facing text."""

    order: tuple[int, ...]
    displayed: tuple[str, ...]
    prompt: str


@dataclass(frozen=True)
class ApiLLMChoiceOrbit:
    """One completed experiment. All indices in the decision refer to choices."""

    choices: tuple[str, ...]
    scores: tuple[tuple[int, ...], ...]
    traces: tuple[ApiLLMTrace, ...]
    readout: dict[str, Any]

    @classmethod
    def from_traces(
        cls,
        question: str,
        choices: Sequence[str],
        traces: Sequence[ApiLLMTrace],
        *,
        mirrored: bool = False,
        runtime_adapter: Any = None,
        context_prompt: bool = False,
    ) -> ApiLLMChoiceOrbit:
        """Replay traces from call_choice_orbit without invoking the provider.

        Supply the original adapter for context-prefixed prompts. Checks
        consistency, not authenticity. Use zspace_choice_orbit for bare scores.
        """
        from .api_llm_runtime import _runtime_call_inputs

        options = _options(question, choices)
        views = choice_orbit_views(question, options, mirrored=mirrored)
        captured = tuple(islice(traces, len(views) + 1))
        if len(captured) != len(views):
            raise ValueError("one trace is required for each choice presentation")
        bundles, _ = _runtime_call_inputs(None, runtime_adapter, {})
        prompts = _effective_prompts(views, bundles, context_prompt)
        scores = tuple(
            _checked_scores(trace, index, prompts[index], len(options), captured[0], mirrored)
            for index, trace in enumerate(captured)
        )
        readout = zspace_choice_orbit(scores, orders=[v.order for v in views])
        return cls(options, scores, captured, readout)

    @classmethod
    def from_events(
        cls, question: str, choices: Sequence[str], events: Sequence[Mapping[str, Any]],
        *, mirrored: bool = False, runtime_adapter: Any = None, context_prompt: bool = False,
    ) -> ApiLLMChoiceOrbit:
        """Read a contiguous orbit from load_api_llm_trace_events, not a posterior."""
        records = tuple(islice(events, 2 * len(ascii_uppercase) + 1))
        captured = tuple(event_trace(event) for event in records)
        if any(event["step"] != records[0]["step"] + i for i, event in enumerate(records)):
            raise ValueError("non-contiguous choice trace events")
        return cls.from_traces(
            question, choices, captured, mirrored=mirrored,
            runtime_adapter=runtime_adapter, context_prompt=context_prompt,
        )

    @property
    def choice(self) -> str | None:
        index = self.readout["selected"]
        return None if index is None else self.choices[index]

    @property
    def orientation_choice(self) -> str | None:
        """Only return a winner supported by both orientations, if measured."""
        contrast = self.readout["orientation"]
        index = contrast["stable_selected"] if contrast is not None else None
        return None if index is None else self.choices[index]

    def partial(self) -> ZSpacePartialBundle:
        """Explicitly carry coherence into another inference, never the answer key."""
        return ZSpacePartialBundle(
            metrics={k: v for k, v in self.readout["coherence"]["partial"].items()
                     if k != "coherence_dominant"},
            origin="api_llm:choice_orbit",
            telemetry={
                "choice_orbit.dispersion": self.readout["dispersion"],
                "choice_orbit.margin": self.readout["margin"],
            },
        )


def _options(question: str, choices: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a nonempty string")
    if isinstance(choices, (str, bytes)) or not isinstance(choices, Sequence):
        raise TypeError("choices must be a sequence of strings")
    options = tuple(islice(choices, len(ascii_uppercase) + 1))
    if not 2 <= len(options) <= len(ascii_uppercase):
        raise ValueError("provide 2..26 choices")
    if any(not isinstance(c, str) or not c.strip() for c in options):
        raise ValueError("each choice must be a nonempty string")
    if len({c.strip() for c in options}) != len(options):
        raise ValueError("choices must be distinct")
    return options


def choice_orbit_views(
    question: str, choices: Sequence[str], *, mirrored: bool = False,
) -> tuple[ChoiceOrbitView, ...]:
    """Prepare 2..26 labeled options for a local scorer or hosted prompts."""
    options = _options(question, choices)
    orders = choice_orbit_orders(len(options), mirrored=mirrored)
    labels = ascii_uppercase[:len(options)]
    views = []
    for order in orders:
        displayed = tuple(options[i] for i in order)
        display = dict(zip(labels, displayed))
        prompt = (
            question + "\nChoices: " + json.dumps(display, ensure_ascii=False)
            + "\nReturn only a JSON object with exactly those letter keys. "
            "Give each choice an integer plausibility weight from 0 to 100. "
            "At least one weight must be positive. Higher means more plausible."
        )
        views.append(ChoiceOrbitView(tuple(order), displayed, prompt))
    return tuple(views)


def choice_orbit_prompts(
    question: str, choices: Sequence[str], *, mirrored: bool = False,
) -> tuple[str, ...]:
    """Preview the unconditioned prompts without invoking a provider."""
    return tuple(v.prompt for v in choice_orbit_views(question, choices, mirrored=mirrored))


def _effective_prompts(
    views: Sequence[ChoiceOrbitView], bundles: Sequence[ZSpacePartialBundle], context_prompt: bool,
) -> tuple[str, ...]:
    from .api_llm_runtime import format_api_llm_context_prompt

    if type(context_prompt) is not bool:
        raise TypeError("context_prompt must be a bool")
    return tuple(
        format_api_llm_context_prompt(view.prompt, bundles) if context_prompt else view.prompt
        for view in views
    )


def _checked_scores(
    trace: ApiLLMTrace,
    index: int,
    prompt: str,
    size: int,
    first: ApiLLMTrace,
    mirrored: bool,
) -> tuple[int, ...]:
    try:
        planned = size * (2 if mirrored else 1)
        identity = evidence(trace, index, planned, mirrored)
        if trace.prompt != prompt:
            raise ValueError("choice prompt mismatch")
        if identity != evidence(first, 0, planned, mirrored):
            raise ValueError("choice run, endpoint, provider or model changed")
        return _scores(trace, ascii_uppercase[:size])
    except ValueError as exc:
        raise ValueError(f"invalid choice response at view {index}: {exc}") from exc


def _run_choice_orbit(
    runtime: ApiLLMZSpaceRuntime,
    invoke: Callable[..., Any],
    question: str,
    choices: Sequence[str],
    *,
    max_calls: int,
    mirrored: bool,
    runtime_adapter: Any,
    context_prompt: bool,
) -> ApiLLMChoiceOrbit:
    from .api_llm_runtime import (
        _HostedInvoke, _call_model, _runtime_call_inputs,
    )

    options = _options(question, choices)
    views = choice_orbit_views(question, options, mirrored=mirrored)
    if type(max_calls) is not int or max_calls < len(views):
        raise ValueError("max_calls must cover the entire orbit")
    bundles, request = _runtime_call_inputs(None, runtime_adapter, {})
    if {"prompt", "input", "messages", "extra_body"} & request.keys():
        raise ValueError("choice adapter must not override the presentation")
    _native("_zspace_choice_orbit")
    runtime._preflight_request(bundles)
    prompts = _effective_prompts(views, bundles, context_prompt)
    for prompt in prompts:
        prompt.encode("utf-8")  # Receipts hash exactly these bytes after the call.
    runtime_model = runtime.model
    if isinstance(invoke, _HostedInvoke):
        endpoint = invoke.family
        send, model = invoke.prepare_orbit(request, runtime_model)
        requested = model
    else:
        endpoint = "callback"
        model = _call_model(invoke, request, runtime_model)
        requested = request.get("model")

        def send(prompt: str) -> Any:
            return invoke(prompt, **request)

    run = uuid4().hex
    traces = []
    rows = []
    for index, prompt in enumerate(prompts):
        start = time.perf_counter()
        response = send(prompt)
        latency_ms = (time.perf_counter() - start) * 1000.0
        trace = runtime.record_response(
            response, prompt=prompt, model=model, context_partials=bundles, latency_ms=latency_ms,
            _choice_receipt=receipt(
                response, prompt, run=run, endpoint=endpoint, model=requested,
                runtime_model=runtime_model,
                view=index, planned=len(prompts), mirrored=mirrored,
            ),
        )
        traces.append(trace)
        rows.append(_checked_scores(trace, index, prompt, len(options), traces[0], mirrored))
    readout = zspace_choice_orbit(rows, orders=[v.order for v in views])
    return ApiLLMChoiceOrbit(options, tuple(rows), tuple(traces), readout)
