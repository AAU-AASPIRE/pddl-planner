"""The goal a product's steps give (plan D49, execution model 8.4): what each step of its Production Sequence leaves the unit
with, the Post of the capability the step requires, in the sequence's order, or else the unit rejected.

aas-model generates each required capability's Post from the vocabulary (``ContentVolume = FillVolume``, ``FillResult =
InTolerance``, ``Stoppered``, ...); the reader reads it as a capability's (``reading.capabilities``, the product's set
``RequiredCapabilities``, which no plan uses as an action). A later step's Post on the same property of the same subject replaces an
earlier one (partial, then full stoppering): the goal is the state the Posts reach, not their conjunction.

    goal = product_goal(reading, product)                       # the whole Bill of Process
    goal = product_goal(reading, product, steps={"Filling"})    # only these steps (the filling slice)
    compiled = compile_problem(reading, line, product, initial, goal=goal)
"""
from __future__ import annotations

from typing import Iterable, Optional

from .sequence import Precedence, Unsupported, precedence

LAB = "https://smartproductionlab.aau.dk/semantics/"
REJECTED = LAB + "Rejected"


def _post_of(reading, product: dict, keys: tuple[tuple[str, str], ...], node: str):
    """The reader's capability a RequiredCapability reference names (keys: the submodel, its collections, the Capability).
    One in another AAS (a step of a called sequence) is refused: its Post's elements are read relative to that AAS, the goal's
    relative to the product's."""
    if not keys or keys[0][0] != "Submodel":
        return None
    submodel = next((s for s in product.get("submodels", []) if s.get("id") == keys[0][1]), None)
    if submodel is None:
        raise Unsupported(f"{node}: requires a capability of another AAS (a called sequence's); its Post is not composed yet")
    path = "/".join([submodel.get("idShort", ""), *(v for t, v in keys[1:] if t != "Capability")])
    aas = product["assetAdministrationShells"][0]["id"]
    return next((c for c in reading.capabilities if c.aas == aas and c.path == path), None)


def _in_order(order: Precedence) -> list[str]:
    """The steps, each after every step before it (the sequence's own order among those with no order between them)."""
    return sorted(order.steps, key=lambda n: sum(1 for _, b in order.before if b == n))


def _key(term) -> tuple:
    """What a later Post replaces: a relation on the same property of the same subject; any other term only itself."""
    fluent = getattr(term, "fluent", None)
    if fluent is not None and fluent.property and fluent.subject is not None:
        return ("fluent", fluent.property, fluent.subject.to_canonical().get("subject"))
    return ("term", id(term))


def product_goal(reading, product: dict, others: Iterable[dict] = (), steps: Optional[Iterable[str]] = None):
    """The goal of a unit of ``product`` (its AAS environment; ``others``: the AASs a ``call`` node's sequence may be in): every
    step's Post in the sequence's order, or the unit rejected. ``steps``: only the steps with these NodeIds. Refused: a step
    whose required capability has no Post, a Post that is about another subject than the unit."""
    from modplan.execution import model as m

    order = precedence(product, others)
    chosen = None if steps is None else set(steps)
    if chosen is not None and (unknown := chosen - set(order.steps)):
        raise Unsupported(f"{', '.join(sorted(unknown))}: no such step in the sequence")
    reached: dict[tuple, object] = {}
    subjects = None
    for node in _in_order(order):
        if chosen is not None and node not in chosen:
            continue
        step = order.steps[node]
        found = [_post_of(reading, product, keys, node) for keys in step.requirements]
        posts = [t for c in found if c is not None for t in c.post]
        if not posts:
            raise Unsupported(f"{node}: its required capability states no Post, so the step's result is unknown")
        for capability in found:
            if capability is None:
                continue
            for term in capability.post:
                if not isinstance(term, m.Condition):
                    raise Unsupported(f"{node}: a Post term ({getattr(term, 'path', '')}) is not a relation on the unit's state")
                if not (term.subject is not None and term.subject.to_canonical().get("subject") == 0):
                    raise Unsupported(f"{node}: a Post term ({term.path}) is not about the unit")
            subjects = subjects or capability.subjects
        for term in posts:
            reached.pop(_key(term), None)
            reached[_key(term)] = term
    aas = product["assetAdministrationShells"][0]["id"]
    path = "ProductionSequence/Goal"
    rejected = m.Condition(f"{path}/Rejected", m.Fluent(f"{path}/Rejected/Fluent", REJECTED, m.SubjectRef(0)), "eq",
                           m.Literal("boolean", True, "xs:boolean"))
    good = m.And(tuple(reached.values()), f"{path}/Good")
    return m.Goal(aas=aas, path=path, subjects=tuple(subjects or ()), condition=(m.Or((good, rejected), path),))


__all__ = ["product_goal"]
