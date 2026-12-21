"""The goal a product's steps give (plan D49, execution model 8.4): what each step of its Production Sequence leaves the unit
with, the Post of the capability the step requires, in the sequence's order, or else the unit rejected.

aas-model generates each required capability's Post from the vocabulary (``ContentVolume = FillVolume``, ``FillResult =
InTolerance``, ``Stoppered``, ...); the reader reads it as a capability's (``reading.capabilities``, the product's set
``RequiredCapabilities``, which no plan uses as an action). A later step's Post on the same property of the same subject replaces an
earlier one (partial, then full stoppering): the goal is the state the Posts reach, not their conjunction.

With ``delivered`` (plan D57) "finished" also says the unit left the line: (the Posts and delivered, which only the
unloading station's Unloading into one of its delivery nests makes true) or rejected (which only Rejecting, into a rejection
nest, does). No order names a nest: the stations own theirs, and a unit starts in the supply nest that holds the material
the product's bill of material names (``supply_nest(reading, product)``).

    goal = product_goal(reading, product)                       # the whole Bill of Process
    goal = product_goal(reading, product, steps={"Filling"})    # only these steps (the filling slice)
    goal = product_goal(reading, product, delivered=True)
    initial = {(UNIT_KEY, LAB + "HeldBy"): supply_nest(reading, product)}
    compiled = compile_problem(reading, line, product, initial, goal=goal)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

from .sequence import Precedence, Unsupported, precedence

LAB = "https://smartproductionlab.aau.dk/semantics/"
REJECTED = LAB + "Rejected"
DELIVERED = LAB + "Delivered"
NEST_PURPOSE = LAB + "NestPurpose"
MATERIAL = LAB + "Material"
SUPPLY = LAB + "Supply"


def materials(product: dict) -> set[str]:
    """The materials the product's bill of material names: the asset ids of its parts (self-managed entities, plan D57)."""
    found: set[str] = set()

    def walk(entity: dict, top: bool):
        if not top and entity.get("globalAssetId"):
            found.add(entity["globalAssetId"])
        for child in entity.get("statements") or ():
            if child.get("modelType") == "Entity":
                walk(child, False)
    for submodel in product.get("submodels", []):
        for element in submodel.get("submodelElements") or ():
            if element.get("modelType") == "Entity":
                walk(element, True)
    return found


def supply_nests(reading) -> dict[str, Optional[str]]:
    """The line's supply nests (NestPurpose Supply, asserted), each with the material it holds (its Material, or None)."""
    initial = {(k.aas, k.property): k.initial.value for k in reading.knowledge if k.initial is not None}
    return {aas: initial.get((aas, MATERIAL)) for (aas, prop), value in initial.items()
            if prop == NEST_PURPOSE and value == SUPPLY}


def supply_nest(reading, product: dict) -> str:
    """The supply nest a unit of ``product`` starts in: the one that holds a material the product's bill of material names
    (plan D57: the station owns its nests, the order names none). Refused where no supply nest holds one, or more than
    one does (which one is then the scheduler's, not yet chosen)."""
    named = materials(product)
    fitting = sorted(n for n, m in supply_nests(reading).items() if m in named)
    if len(fitting) != 1:
        held = ", ".join(f"{n.rsplit('/', 1)[-1]}: {m or 'nothing'}" for n, m in sorted(supply_nests(reading).items()))
        raise Unsupported(f"{'no' if not fitting else 'more than one'} supply nest holds a material of the product's bill of "
                          f"material ({', '.join(sorted(named)) or 'none named'}); the supply nests hold {held or 'nothing'}")
    return fitting[0]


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


@dataclass(frozen=True)
class StepPlan:
    """A step of the product's sequence as the planner needs it (plan D49 (2)): its NodeId, the meanings of the capabilities it
    requires, the reader's RequiredCapability (whose PropertySet the step's requirement subjects are bound to; ``path`` from its
    submodel's idShort), its Post, and ``before``: the Posts of the steps right before it, which its actions need."""
    node: str
    required: tuple[str, ...]
    requirement: object
    post: tuple
    before: tuple


@dataclass(frozen=True)
class ProductSteps:
    """The product's steps in the sequence's order and the goal they give."""
    steps: tuple[StepPlan, ...]
    goal: object

    def serving(self, meaning: Optional[str]) -> list[StepPlan]:
        """The steps a capability of ``meaning`` carries out: those requiring it or one it specializes."""
        from aas_model.required_posts import SPECIALIZES
        lineage, at = [], meaning
        while at:
            lineage.append(at)
            at = SPECIALIZES.get(at)
        return [s for s in self.steps if set(lineage) & set(s.required)]


def _compose(terms_in_order) -> dict:
    reached: dict[tuple, object] = {}
    for term in terms_in_order:
        reached.pop(_key(term), None)
        reached[_key(term)] = term
    return reached


def product_steps(reading, product: dict, others: Iterable[dict] = (), steps: Optional[Iterable[str]] = None,
                  delivered: bool = False) -> ProductSteps:
    """The steps of a unit of ``product`` (its AAS environment; ``others``: the AASs a ``call`` node's sequence may be in) and
    its goal: every step's Post in the sequence's order, or the unit rejected. ``steps``: only the steps with these NodeIds
    (the others are left out, and so is what they would leave). ``delivered``: a finished unit has also left the line into a
    delivery nest (D57); a rejected one is in a rejection nest anyway, as only Rejecting rejects. Refused: a step whose required capability has no Post, or
    whose Post is no different from the state the steps before it leave; a Post term that is no relation on the unit."""
    from modplan.execution import model as m

    order = precedence(product, others)
    chosen = set(order.steps) if steps is None else set(steps)
    if unknown := chosen - set(order.steps):
        raise Unsupported(f"{', '.join(sorted(unknown))}: no such step in the sequence")
    nodes = [n for n in _in_order(order) if n in chosen]
    posts: dict[str, tuple] = {}
    requirements: dict[str, object] = {}
    subjects = None
    for node in nodes:
        step = order.steps[node]
        found = [c for c in (_post_of(reading, product, keys, node) for keys in step.requirements) if c is not None]
        terms = tuple(t for c in found for t in c.post)
        if not terms:
            raise Unsupported(f"{node}: its required capability states no Post, so the step's result is unknown")
        for term in terms:
            if not isinstance(term, m.Condition):
                raise Unsupported(f"{node}: a Post term ({getattr(term, 'path', '')}) is not a relation on the unit's state")
            if not (term.subject is not None and term.subject.to_canonical().get("subject") == 0):
                raise Unsupported(f"{node}: a Post term ({term.path}) is not about the unit")
        posts[node], requirements[node] = terms, found[0]
        subjects = subjects or found[0].subjects
    plans = []
    for node in nodes:
        earlier = [a for a in nodes if (a, node) in order.before]
        state = _compose(t for a in earlier for t in posts[a])
        if all(_key(t) in state and state[_key(t)].to_canonical() == t.to_canonical() for t in posts[node]):
            raise Unsupported(f"{node}: its Post is no different from the state the steps before it leave")
        right_before = [a for a in earlier if not any((a, c) in order.before for c in earlier)]
        plans.append(StepPlan(node, order.steps[node].required, requirements[node], posts[node],
                              tuple(_compose(t for a in right_before for t in posts[a]).values())))
    aas = product["assetAdministrationShells"][0]["id"]
    path = "ProductionSequence/Goal"
    subjects = tuple(subjects or ())
    rejected = m.Condition(f"{path}/Rejected", m.Fluent(f"{path}/Rejected/Fluent", REJECTED, m.SubjectRef(0)), "eq",
                           m.Literal("boolean", True, "xs:boolean"))
    good_terms = tuple(_compose(t for n in nodes for t in posts[n]).values())
    if delivered:
        good_terms += (m.Condition(f"{path}/Delivered", m.Fluent(f"{path}/Delivered/Fluent", DELIVERED, m.SubjectRef(0)),
                                   "eq", m.Literal("boolean", True, "xs:boolean")),)
    good = m.And(good_terms, f"{path}/Good")
    goal = m.Goal(aas=aas, path=path, subjects=subjects, condition=(m.Or((good, rejected), path),))
    return ProductSteps(tuple(plans), goal)


def product_goal(reading, product: dict, others: Iterable[dict] = (), steps: Optional[Iterable[str]] = None,
                 delivered: bool = False):
    """The goal of a unit of ``product``: ``product_steps(...).goal``."""
    return product_steps(reading, product, others, steps, delivered).goal


__all__ = ["ProductSteps", "StepPlan", "materials", "product_goal", "product_steps", "supply_nest", "supply_nests"]
