"""A unit planned without claiming what it uses (D93).

Who has a resource when is not for the plan of one unit to say: a unit alone would hold a module through its other steps
wherever that costs less than coming back, and every other unit waits for it. Its plan says what is done to it, in which order;
bt-controller derives from that when each resource is in use, the scheduler places the uses of all the units, and the
controller occupies the resources for the run.

So for a unit, Occupying and Releasing are no actions, and nothing asks that the task occupies a resource. Nor is Dismissing,
what a resource offers for when the task needs it no longer (D94): that is where its use ends, which the same graph says. What
else a resource asks of whoever occupies it (it is in production, its PackML state) is asked by every step it is used in, unless such a step
changes it (a carrier that is empty): that the controller checks when the use begins."""
from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from typing import Iterable, Optional

LAB = "https://smartproductionlab.aau.dk/semantics/"
OCCUPYING, RELEASING, OCCUPIED_BY = f"{LAB}Occupying", f"{LAB}Releasing", f"{LAB}OccupiedBy"
DISMISSING = f"{LAB}Dismissing"


def without_claims(capabilities: Iterable) -> list:
    """The capabilities as a unit is planned with them: those that only say who has a resource, or that it is needed no longer, left
    out, and what the first ask asked by the others of the same resource."""
    from .problem import Refused, fluents
    capabilities = list(capabilities)
    claiming = [c for c in capabilities if c.meaning in (OCCUPYING, RELEASING)]
    dismissing = [c for c in capabilities if c.meaning == DISMISSING]
    others = [c for c in capabilities if c.meaning not in (OCCUPYING, RELEASING, DISMISSING)]
    changes = lambda c: {f.property for f in fluents((c.start, c.during, c.end), True)}               # noqa: E731
    used = [c for c in others if _serves(c)]
    for c in claiming:
        if more := changes(c) - {OCCUPIED_BY}:
            raise Refused(f"{c.path} of {c.aas} changes more than who has the resource ({', '.join(sorted(more))}): a unit is "
                          "planned without it (D93), so another capability has to")
    needed = {f.property for c in others for f in fluents((c.pre, c.invariant, c.post), False)}
    for c in dismissing:
        if more := changes(c) & needed:
            raise Refused(f"{c.path} of {c.aas} changes what another step asks for ({', '.join(sorted(more))}): a unit is planned "
                          "without it (D94), so another capability has to")
    changing = {OCCUPIED_BY}.union(*(changes(c) for c in used))
    asked: dict[str, list] = {}                         # a resource -> what each way of occupying it asks of the resource itself
    for c in claiming:
        if c.meaning == OCCUPYING:
            asked.setdefault(c.aas, []).append((_itself(c), [t for t in c.pre if _own(c, t, changing)]))
    return [replace(c, pre=(*_unoccupied(c, c.pre), *_ready(c, asked.get(c.aas, ()) if _serves(c) else ())),
                    invariant=_unoccupied(c, c.invariant), post=_unoccupied(c, c.post)) for c in others]


def _serves(capability) -> bool:
    """Whether its resource does it for the task it is occupied by. The others are what somebody commands a resource that need not
    be occupied (clearing it, a change of its mode): that may be what makes it ready."""
    from modplan.execution import model as m

    from .problem import _every
    itself = m.SubjectRef(_itself(capability))
    return any(c.property == OCCUPIED_BY and c.subject == itself and c.op == "eq"
               for c in _every((capability.pre, capability.invariant), m.Condition))


def _itself(capability) -> Optional[int]:
    """The subject that is the capability's own resource."""
    from modplan.execution import model as m
    return next((i for i, s in enumerate(capability.subjects) if isinstance(s, m.FixedSubject) and s.target == capability.aas), None)


def _own(capability, term, changing: set) -> bool:
    """Whether ``term`` asks something of the resource itself only, and nothing that a step changes."""
    from modplan.execution import model as m

    from .problem import _every, fluents
    itself = m.SubjectRef(_itself(capability))
    asked = list(_every(term, m.Condition))
    return bool(asked) and not list(_every(term, (m.Exists, m.ForAll))) and all(
        c.subject == itself and isinstance(c.operand, (m.Literal, m.Element)) for c in asked) and all(
        f.property not in changing for f in fluents(term, False))


def _ready(capability, ways) -> tuple:
    """What ``capability`` asks of its resource because the resource is in use: that one of the ``ways`` of occupying it could be
    taken."""
    from modplan.execution import model as m
    at = _itself(capability)
    if at is None or not ways or not all(terms for _, terms in ways):
        return ()                                       # one of them asks nothing
    found = [tuple(_about(t, of, at) for t in terms) for of, terms in ways]
    return found[0] if len(found) == 1 else (m.Or(tuple(m.And(terms) for terms in found), f"{capability.path}/Pre"),)


def _about(node, old: int, new: int):
    """``node`` with its subject ``old`` as the subject ``new``: a term of one capability in another."""
    from modplan.execution import model as m
    if isinstance(node, tuple):
        return tuple(_about(n, old, new) for n in node)
    if isinstance(node, m.SubjectRef):
        return m.SubjectRef(new) if node.index == old else node
    if is_dataclass(node):
        return replace(node, **{f.name: _about(getattr(node, f.name), old, new) for f in fields(node)})
    return node


def _unoccupied(capability, terms) -> tuple:
    """``terms`` where every resource is taken to be occupied for the task."""
    return tuple(t for t in (_holding(capability, t) for t in terms) if t is not None)


def _holding(capability, term):
    """``term`` where every resource is occupied for the task; None where it then holds."""
    from modplan.execution import model as m

    from .problem import TASK_KIND, Refused, _every
    task = lambda c: (c.property == OCCUPIED_BY and c.op == "eq" and isinstance(c.operand, m.SubjectRef)         # noqa: E731
                      and getattr(capability.subjects[c.operand.index], "stands_for", None) == TASK_KIND)
    if isinstance(term, m.Condition):
        return None if task(term) else term
    if isinstance(term, m.And):
        kept = _unoccupied(capability, term.terms)
        return replace(term, terms=kept) if kept else None
    if isinstance(term, m.Or):
        found = [_holding(capability, t) for t in term.terms]
        return None if None in found else replace(term, terms=tuple(found))
    if any(task(c) for c in _every(term, m.Condition)):
        raise Refused(f"{getattr(term, 'path', '') or capability.path}: a unit is planned with every resource it uses its own (D93); "
                      "what holds only where one is not cannot be asked")
    return term
