"""A product's Production Sequence (schema 2.0, aas-model ``submodel_templates.product.production_sequence``) as a precedence
over its steps, and as ordering constraints of a Unified Planning problem (D40, 4.13 step 4c: the bill of process is the
source of the ordering, compiled into the goal's constraints with the domain).

The nodes of ``Steps`` run in ``Order``; a ``parallel`` node's branches run side by side and all join before the next node; a
``call`` node runs another sequence (found by its SequenceReference among the AASs given). A ``conditional`` node runs only
when its condition holds (every n products): the tree decides that at run time, so it is not planned here and is refused.

    order = precedence(product)                 # Precedence: the steps (NodeId -> Step) and which come before which
    done = apply(problem, order, actions, unit)  # each action of a step: done once per unit, after its predecessors
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Optional


class Unsupported(ValueError):
    """A Production Sequence the planner cannot order (a conditional node, a call to a sequence not given)."""


@dataclass(frozen=True)
class Step:
    """A step of the sequence: its NodeId (unique in the product's sequence, a called sequence's prefixed by the call's), the
    process it runs, the meanings of the capabilities it requires and the references to them (each the keys of the product's
    Capability element, ``(type, value)`` pairs)."""
    node: str
    name: str
    process: tuple[tuple[str, str], ...] = ()
    required: tuple[str, ...] = ()
    requirements: tuple[tuple[tuple[str, str], ...], ...] = ()


@dataclass
class Precedence:
    steps: dict[str, Step] = field(default_factory=dict)
    before: set[tuple[str, str]] = field(default_factory=set)       # (a, b): a ends before b starts

    def predecessors(self, node: str) -> list[str]:
        """The steps right before ``node`` (not those before them)."""
        direct = {a for a, b in self.before if b == node}
        return sorted(a for a in direct if not any((a, c) in self.before for c in direct if c != a))

    def last(self) -> list[str]:
        """The steps nothing comes after: done, the sequence is."""
        return sorted(n for n in self.steps if not any(a == n for a, _ in self.before))


# AAS JSON ----------------------------------------------------------------------------------------

def _children(element: Optional[dict]) -> list[dict]:
    held = (element or {}).get("submodelElements") or (element or {}).get("value")
    return [c for c in held if isinstance(c, dict)] if isinstance(held, list) else []


def _at(element: Optional[dict], *path: str) -> Optional[dict]:
    for name in path:
        element = next((c for c in _children(element) if c.get("idShort") == name), None)
    return element


def _value(element: Optional[dict], name: str, default=None):
    found = _at(element, name)
    return default if found is None else found.get("value", default)


def _keys(element: Optional[dict]) -> tuple[tuple[str, str], ...]:
    return tuple((k["type"], k["value"]) for k in ((element or {}).get("value") or {}).get("keys", []))


def _sequence(env: dict) -> Optional[dict]:
    return next((s for s in env.get("submodels", []) if s.get("idShort") == "ProductionSequence"), None)


def _resolve(envs: Iterable[dict], keys: tuple[tuple[str, str], ...]) -> Optional[dict]:
    if not keys or keys[0][0] != "Submodel":
        return None
    node = next((s for env in envs for s in env.get("submodels", []) if s.get("id") == keys[0][1]), None)
    for _, name in keys[1:]:
        node = _at(node, name) if node else None
    return node


def _meaning(element: Optional[dict]) -> Optional[str]:
    """What a required capability means: its supplemental semantic id (else its semantic id)."""
    for ref in [*(element or {}).get("supplementalSemanticIds", []), (element or {}).get("semanticId")]:
        if ref and ref.get("keys"):
            return ref["keys"][0]["value"]
    return None


def precedence(product: dict, others: Iterable[dict] = ()) -> Precedence:
    """The precedence of the steps of ``product``'s Production Sequence; ``others``: the AASs a ``call`` node's sequence may be
    in (a subassembly's)."""
    envs = [product, *others]
    sequence = _sequence(product)
    if sequence is None:
        raise Unsupported("the product has no Production Sequence")
    found = Precedence()

    def node(element: dict, prefix: str, seen: tuple[str, ...]) -> tuple[list[str], list[str]]:
        """The steps a node starts with and ends with (its first and last), added to ``found``."""
        kind = _value(element, "Kind", "step")
        name = f"{prefix}{_value(element, 'NodeId') or element.get('idShort')}"
        if kind == "step":
            # Each RequiredCapability points at the product's Capability element; its meaning is the Capability's.
            references = tuple(_keys(c) for c in _children(_at(element, "RequiredCapabilities")))
            required = tuple(m for keys in references if (m := _meaning(_resolve(envs, keys))))
            found.steps[name] = Step(name, _value(element, "Name") or name, _keys(_at(element, "ProcessReference")), required,
                                     references)
            return [name], [name]
        if kind == "parallel":
            firsts, lasts = [], []
            for branch in sorted(_children(_at(element, "Branches")), key=lambda b: float(_value(b, "Order", 0) or 0)):
                f, l_ = chain(_at(branch, "Steps"), f"{name}.{_value(branch, 'BranchId') or branch.get('idShort')}.", seen)
                firsts += f
                lasts += l_
            return firsts, lasts
        if kind == "call":
            called = _resolve(envs, _keys(_at(element, "SequenceReference")))
            if called is None:
                raise Unsupported(f"{name}: the sequence it calls is not among the AASs given")
            if called.get("id") in seen:
                raise Unsupported(f"{name}: calls a sequence that calls it again")
            return chain(_at(called, "Steps"), f"{name}.", (*seen, called.get("id")))
        if kind == "conditional":
            raise Unsupported(f"{name}: a conditional node runs on its condition at run time; it is not planned yet")
        raise Unsupported(f"{name}: a node of kind {kind!r}")

    def chain(steps: Optional[dict], prefix: str, seen: tuple[str, ...]) -> tuple[list[str], list[str]]:
        """The nodes of ``steps`` one after another, in Order."""
        first, last = [], []
        for element in sorted(_children(steps), key=lambda e: float(_value(e, "Order", 0) or 0)):
            f, l_ = node(element, prefix, seen)
            found.before.update((a, b) for a in last for b in f)
            first, last = first or f, l_
        return first, last

    chain(_at(sequence, "Steps"), "", (sequence.get("id"),))
    # Transitively closed, so a step knows every one before it.
    changed = True
    while changed:
        extra = {(a, c) for a, b in found.before for b2, c in found.before if b == b2} - found.before
        found.before |= extra
        changed = bool(extra)
    return found


# Unified Planning --------------------------------------------------------------------------------

def done_fluent_name(step: str) -> str:
    return "done_" + "".join(c if c.isalnum() else "_" for c in step)


def apply(problem, order: Precedence, actions: Mapping[str, Iterable[tuple[object, str]]], unit_type,
          units: Iterable[object] = (), goal: bool = True) -> dict[str, object]:
    """Order ``problem``'s actions by the sequence: for each step a fluent ``done_<step>(unit)`` (false at first); each action
    that carries out the step (``actions``: step NodeId -> (UP action, the name of its parameter that is the unit)) needs the
    step not done and every step right before it done, for that unit, and makes it done. With ``goal``, every last step is
    done for each of ``units``. The fluents, by step."""
    from unified_planning.shortcuts import BoolType, Fluent, Not
    fluents = {}
    for step in order.steps:
        fluent = Fluent(done_fluent_name(step), BoolType(), unit=unit_type)
        problem.add_fluent(fluent, default_initial_value=False)
        fluents[step] = fluent
    for step, carried_out_by in actions.items():
        if step not in fluents:
            raise Unsupported(f"{step}: no such step in the sequence")
        for action, unit in carried_out_by:
            u = action.parameter(unit)
            action.add_precondition(Not(fluents[step](u)))
            for before in order.predecessors(step):
                action.add_precondition(fluents[before](u))
            action.add_effect(fluents[step](u), True)
    if goal:
        for unit in units:
            for step in order.last():
                problem.add_goal(fluents[step](unit))
    return fluents


def by_capability(order: Precedence, meaning_of: Callable[[object], Optional[str]], actions: Iterable[tuple[object, str]],
                  same: Callable[[str, str], bool] = lambda required, offered: required == offered) -> dict[str, list]:
    """Which actions carry out which step: those whose capability's meaning (``meaning_of(action)``) is one the step requires
    (``same``: the matcher, by default the same IRI)."""
    actions = list(actions)
    return {step: [(a, u) for a, u in actions if (m := meaning_of(a)) and any(same(r, m) for r in s.required)]
            for step, s in order.steps.items()}
