"""The line's planning problem on the execution model (phase 6, plan 4.7): the reading of every AAS taking part
(aaspire-tools' `modplan.execution`) compiled into a unified-planning `Problem`, with what it relaxed (the LossReport).

The formalism is PDDL 2.1 numeric, sequential (`PDDL21-Numeric`): every capability is one instantaneous action.

- **Objects.** The unit (`unit`, its IRI is the tree's blackboard key `{unit}`), every AAS a capability names as a fixed
  subject, every place (a coordinate whose supplemental semanticId is a place kind, as `lab:ProcessingPoint`), and the
  vocabulary individuals effects assign (`lab:InTolerance`). Types follow the Type AASs (`aas_model.types`:
  PlanarShuttle under Shuttle under Resource), places their kind under `Place`, all under `Thing`.
- **Fluents.** Only those a term reads or writes (D26). A number is a numeric fluent, a boolean a boolean one; an object
  value (`HeldBy`, `Location`, `OccupiedBy`, `FillResult`) a predicate over the subject and its value, with `nothing`
  for no value, so an assignment deletes the old value through a hidden parameter (`?old`).
- **Actions.** One per capability a line plans with: offered and module-control capabilities and transport. Its
  run-time subjects are its parameters; fixed subjects and the product's requirements are constants.
- **Relaxed and monitored** (never dropped): invariants become preconditions, durations and During effects go, a
  `OneOf` is determinised to its nominal outcome (the one the capability says is the expected one, D77 (3), or the one
  `assume` names: all-outcome determinisation, replanned on the outcome that occurred, D58), a value only the call gives (an output, a
  `measured` effect) is not planned with. Each is a `Loss` the tree covers at run time.
- **Quantifiers** are written out over the problem's objects of the kind they range over: every instance of it on the line.
- **What the call answers** is planned with where a Post of the capability bounds it (at least what was asked for): as that bound.
- **Reservoirs** are assumed sufficient (D84): what the line's actions only use up and only ask a minimum of (the stoppers
  in a module) belongs to one resource and all its orders, and no plan of one unit could bring more of it.

    compiled = compile_problem(reading, envs, product)
    plan = solve(compiled)                       # [Step(action, capability, {subject index: object IRI}, outcome)]

The cheapest plan (D58): `cheapest(compiled)` adds the metric, the sum of the actions' nominal durations, which an optimal
engine (`enhsp-opt`) minimises; a plan without a needless step (a move there and back) is then the one found.

    plan = solve(cheapest(compiled), engine="enhsp-opt")
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Iterable, Mapping, Optional

from aas_model.constants import LAB, TYPE_AAS
from modplan.execution import element_identity, split_identity

PDDL21_NUMERIC = "PDDL21-Numeric"
UNIT = "unit"                       # the unit's object; the tree binds it from its blackboard
UNIT_KEY = "{unit}"
TASK = "task"                       # the occupant's object: the task the unit is made by (D50); the tree binds it too
TASK_KEY = "{task}"
TASK_KIND = f"{LAB}Task"
NOTHING = "nothing"                 # the value of an object fluent that has none (`clear`)
THING, PLACE, INDIVIDUAL = "Thing", "Place", "Individual"
# The capability sets a line plans with; an auxiliary one where it is done for a task (``planned_with``).
PLANNED_SETS = ("OfferedCapabilities", "ModuleControl")
CHANGEOVER_SET = "ChangeoverCapabilities"           # what sets the line up between orders (D85): never for a unit
RECOVERY_SET = "RecoveryCapabilities"               # what brings the line back after a fault (D88): for a recovery only
ON_REQUEST_SET = "OnRequestCapabilities"            # and that only where somebody asks for it
REJECTING = f"{LAB}Rejecting"
OCCUPIED_BY = f"{LAB}OccupiedBy"


class Refused(ValueError):
    """A construct the formalism cannot express, named (4.7: refused, never dropped)."""


@dataclass(frozen=True)
class Loss:
    """What the compilation relaxed (4.7) and how the tree covers it: `construct` (invariant, duration, during, oneOf,
    output, measured, post, reservoir), the term's `path` in the capability's AAS, `treatment` (relaxed, determinised)."""
    aas: str
    path: str
    construct: str
    treatment: str
    covered: str


@dataclass(frozen=True)
class ActionInfo:
    """What a UP action is: the capability, its run-time subjects as the action's parameters (subject index, parameter
    name), and the outcome it was determinised to."""
    capability: object
    parameters: tuple[tuple[int, str], ...]
    outcome: Optional[object] = None
    step: Optional[str] = None                          # the product's step it carries out (its NodeId), plan D49 (2)
    within: Optional[str] = None                        # that step's RequiredCapability (its idShort path in the product)
    at_end: tuple = ()                                  # its Posts another action brings about: needed by its end only (5.6)
    end_conditions: tuple = ()                          # their preconditions in the problem, where an action is one instant
    begins: tuple = ()                                  # its Start effects on object values: (the fluent false from then on, the one true)


@dataclass
class Compiled:
    problem: object                                     # unified_planning.model.Problem
    actions: dict[str, ActionInfo]
    objects: dict[str, str]                             # object name -> IRI (the unit's: {unit})
    losses: list[Loss] = field(default_factory=list)
    formalism: str = PDDL21_NUMERIC
    unit: dict = field(default_factory=dict)            # the unit's initial values: property -> value (admission)
    product: str = ""                                   # the id of the product's AAS (what the unit's constants are read from)
    named: frozenset = frozenset()                      # the AASs the goal names (its fixed subjects): not interchangeable
    owners: dict = field(default_factory=dict)          # an element among the objects -> the AAS that holds it
    releases: frozenset = frozenset()                   # of the problem's goals those that nothing is occupied any more


@dataclass(frozen=True)
class Step:
    """One action of a plan: the capability, its subjects bound (index -> IRI, fixed ones included) and its outcome."""
    action: str
    capability: object
    bound: dict
    outcome: Optional[object] = None
    within: Optional[str] = None                        # the step's RequiredCapability its requirement subjects are bound to
    at_end: tuple = ()                                  # the Posts another step has to have brought about by its end (5.6)


def compile_problem(reading, envs: list[dict], product: dict, initial: Mapping[tuple[str, str], object] | None = None,
                    capabilities: Iterable | None = None, batch: Optional[str] = None,
                    formalism: str = PDDL21_NUMERIC, goal=None, steps=None,
                    assume: Mapping[str, str] | None = None, fits=None, claims: Optional[bool] = None) -> Compiled:
    """The problem of making one unit of `product` (its type AAS environment) reach the goal of `reading` with the
    capabilities of `reading` (or those given). `envs`: the AAS environments of the line (one AAS each); `initial`:
    the state store's snapshot, (subject IRI, property IRI) -> value (an IRI for an object value, None for none), the
    unit's subject being `{unit}`; the unit's other variables start at their Knowledge's initial values. `batch`: the
    id of the AAS whose goal it is, where the reading has several. `formalism`: PDDL21_NUMERIC (the only one). `goal`: the goal to
    plan to instead of the reading's (`goal.product_goal`: the one the product's steps give, plan D49). `steps`: the
    product's steps (`goal.product_steps`, plan D49 (2)): a capability that carries out a step becomes one action per step it
    carries out, its requirement subjects bound to that step's requirement and needing the Posts of the steps right before it;
    the goal, unless `goal` is given, is theirs. `assume`: PDDL21_NUMERIC, the outcome a OneOf (its path, or ``assumed_at`` for one step) is determinised to
    instead of its nominal one, OneOf path -> outcome id (D58: the problem a continuation is planned in). `fits`: whether a
    capability may carry out a step (its NodeId): it may meet one step of a kind and not another (D91). `claims`: whether the plan
    says when each resource is occupied and released; without, that follows from what its steps do (``claims.without_claims``,
    D93). Not given: a plan of a product's steps does not, any other (a recovery, a changeover) does."""
    if formalism != PDDL21_NUMERIC:
        raise Refused(f"{formalism}: no such formalism")
    if goal is None and steps is not None:
        goal = steps.goal
    goals = [goal] if goal is not None else [g for g in reading.goals if batch in (None, g.aas)]
    if len(goals) != 1:
        raise Refused(f"{len(goals)} goals{'' if batch else ' and no batch named'}: the problem needs one")
    capabilities = list(capabilities) if capabilities is not None else [c for c in reading.capabilities if planned_with(c)]
    if not (steps is None if claims is None else claims):
        from .claims import without_claims
        capabilities = without_claims(capabilities)
    return _Compiler(reading, envs, product, dict(initial or {}), formalism, steps, dict(assume or {}), fits).compile(capabilities, goals[0])


def assumed_at(one_of, node: Optional[str]) -> str:
    """What ``assume`` names an outcome's OneOf by where a step of the product is carried out: the same module may do two of them
    (two fillings), and the plan after the one failed is not the plan after the other (D91)."""
    return f"{one_of.path}@{node}" if node else one_of.path


def planned_with(capability) -> bool:
    """Whether the line plans with `capability`: an offered or module-control one, or an auxiliary one its resource does for
    the task it serves (it needs OccupiedBy to be a subject: a shuttle's moves, its landing). The others are a module's own
    steps, the executor's (stopping what failed), or what a changeover or a recovery alone uses."""
    from modplan.execution import model as m
    of = _set_of(capability)
    if of in (CHANGEOVER_SET, RECOVERY_SET, ON_REQUEST_SET):
        return False
    return of in PLANNED_SETS or any(
        isinstance(t, m.Condition) and t.property == OCCUPIED_BY and t.op == "eq" and isinstance(t.operand, m.SubjectRef)
        for t in capability.pre)


def _set_of(capability) -> str:
    return (capability.path.split("/") + [""])[1]


def recovers(capabilities: Iterable, on_request: bool = False) -> list:
    """Of ``capabilities`` those a recovery is planned with (D88): what the line plans with, what brings it back after a fault, and
    ``on_request`` what is done only where somebody asks for it: that then takes the place of what the same resource does to the
    same end."""
    capabilities = list(capabilities)
    end = lambda c: (c.aas, c.meaning, str([t.to_canonical() for t in c.end]))                       # noqa: E731
    asked = {end(c) for c in capabilities if on_request and _set_of(c) == ON_REQUEST_SET}
    return [c for c in capabilities if (planned_with(c) or _set_of(c) == RECOVERY_SET) and end(c) not in asked
            or on_request and _set_of(c) == ON_REQUEST_SET]


def sets_up(capabilities: Iterable) -> list:
    """Of ``capabilities`` those a changeover is planned with (D85): what sets the line up between orders, and that whoever does it
    accepts and leaves the task (their module control)."""
    capabilities = list(capabilities)
    who = {c.aas for c in capabilities if _set_of(c) == CHANGEOVER_SET}
    return [c for c in capabilities if _set_of(c) == CHANGEOVER_SET or (c.aas in who and _set_of(c) == "ModuleControl")]


def element_at(envs: list[dict], identity: str) -> Optional[dict]:
    """The element `<submodel id>#<idShortPath>` (section 13: `a.b[0].c`) in the environments, None if there is none."""
    held, parts = split_identity(identity)
    for env in envs:
        for sm in env.get("submodels", []):
            if sm["id"] == held:
                found = {"value": sm.get("submodelElements", [])}
                for part in parts:
                    children = _children(found)
                    if part.isdigit():
                        found = children[int(part)] if int(part) < len(children) else None
                    else:
                        found = next((c for c in children if c.get("idShort") == part), None)
                    if found is None:
                        return None
                return found
    return None


def stated(element: dict):
    """What a Property or a Range states: a number, (min, max), a boolean, or the text of any other type (an ``xs:anyURI``: what it names)."""
    if element.get("modelType") == "Range":
        return (float(element["min"]), float(element["max"]))
    kind, value = (element.get("valueType") or "xs:string").removeprefix("xs:"), element["value"]
    if kind == "boolean":
        return str(value).lower() in ("true", "1")
    return str(value) if kind in ("anyURI", "string") else float(value)


def requirement(product: dict, meaning: str, capability_meaning: Optional[str] = None, within: Optional[str] = None) -> tuple:
    """The product's requirement with `meaning` (``stated``: a number, (min, max) for a range, a boolean, a text) and the idShort path of its
    element (from the submodel's idShort); the one in the required capability at `within` (its idShort path, a step's) first,
    then the required capability with the capability's meaning."""
    found = []
    for sm in product.get("submodels", []):
        for container in sm.get("submodelElements", []):
            for capability in _children(container):
                sets = {c.get("idShort"): c for c in _children(capability)}
                marker = next((c for c in _children(capability) if c.get("modelType") == "Capability"), {})
                for prop in _children(sets.get("PropertySet", {})):
                    for value in _children(prop):
                        if meaning in _supplemental(value) or meaning in _supplemental(prop):
                            path = "/".join((sm["idShort"], container["idShort"], capability["idShort"], "PropertySet",
                                             prop["idShort"], value["idShort"]))
                            mine = within is not None and path.startswith(within + "/")
                            found.append((0 if mine else 1 if capability_meaning in _supplemental(marker) else 2, value, path))
    if not found:
        raise Refused(f"the product states no {meaning}")
    _, value, path = sorted(found, key=lambda f: f[0])[0]
    return stated(value), path


def nominal_cost(capability) -> float:
    """A capability's cost in the cheapest plan: its nominal Duration (s) where that is a positive number, else 1 (a
    duration that depends on the state, or none)."""
    from modplan.execution import model as m
    d = capability.duration
    if isinstance(d, m.Literal) and d.type == "number" and float(d.value) > 0:
        return float(d.value)
    return 1.0


def cheapest(compiled: Compiled) -> Compiled:
    """``compiled`` with the plan metric (D58): the sum of its actions' nominal costs (``nominal_cost``) to minimise."""
    from fractions import Fraction
    from unified_planning.shortcuts import MinimizeActionCosts, Real
    problem = compiled.problem.clone()
    problem.clear_quality_metrics()
    costs = {}
    for action in problem.actions:
        info = compiled.actions.get(action.name)
        costs[action] = Real(Fraction(str(nominal_cost(info.capability))) if info is not None else Fraction(0))
    problem.add_quality_metric(MinimizeActionCosts(costs))
    return replace(compiled, problem=problem)


def solve(compiled: Compiled, engine: str = "enhsp") -> list[Step]:
    """The plan of an engine for `compiled`'s problem, as steps; ValueError when it finds none."""
    from unified_planning.shortcuts import OneshotPlanner, get_environment
    from unified_planning.engines import PlanGenerationResultStatus as Status
    get_environment().credits_stream = None
    with OneshotPlanner(name=engine) as planner:
        result = planner.solve(compiled.problem)
    if result.status not in (Status.SOLVED_SATISFICING, Status.SOLVED_OPTIMALLY):
        raise ValueError(f"{engine}: no plan ({result.status.name})")
    return [step_of(compiled, a) for a in result.plan.actions]


def step_of(compiled: Compiled, action_instance) -> Step:
    """A UP ActionInstance as a Step: the capability with its subjects bound to IRIs."""
    from modplan.execution.model import FixedSubject
    info = compiled.actions[action_instance.action.name]
    capability = info.capability
    bound = {i: s.target for i, s in enumerate(capability.subjects) if isinstance(s, FixedSubject)}
    names = [p.name for p in action_instance.action.parameters]
    values = dict(zip(names, (str(v.object()) if hasattr(v, "object") else str(v) for v in action_instance.actual_parameters)))
    for index, name in info.parameters:
        bound[index] = compiled.objects[values[name]]
    return Step(action_instance.action.name, capability, bound, info.outcome, info.within, info.at_end)


# ── The compiler ─────────────────────────────────────────────────────────────

def _name(text: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_]", "_", text).strip("_")
    return name if name and name[0].isalpha() else f"x_{name}"


def _local(iri: str) -> str:
    return re.split(r"[/#]", iri.rstrip("/"))[-1]


def _sid(element: dict) -> Optional[str]:
    keys = (element.get("semanticId") or {}).get("keys") or []
    return keys[0]["value"] if keys else None


def _supplemental(element: dict) -> list[str]:
    return [k["value"] for r in element.get("supplementalSemanticIds") or [] for k in r.get("keys", [])]


def _children(element: dict) -> list[dict]:
    value = element.get("value")
    return value if isinstance(value, list) and all(isinstance(v, dict) for v in value) else []


def _elements(node: dict, path: tuple = ()):
    """Every named element under ``node``, with its idShort path."""
    for child in _children(node):
        if child.get("idShort"):
            at = (*path, child["idShort"])
            yield at, child
            yield from _elements(child, at)


class _Compiler:
    def __init__(self, reading, envs: list[dict], product: dict, initial: dict, formalism: str = PDDL21_NUMERIC, steps=None,
                 assume: Optional[dict] = None, fits=None):
        from unified_planning import shortcuts as up
        self.up = up
        self.assume = assume or {}                       # OneOf (``assumed_at``) -> the outcome id it is determinised to
        self.formalism = formalism
        self.fits = fits or (lambda capability, node: True)
        self.reading, self.envs, self.product, self.initial = reading, envs, product, initial
        self.product_steps = steps                      # goal.ProductSteps, or None: no action is a step's
        self._within: Optional[str] = None              # the requirement the action being compiled is bound to
        self._node: Optional[str] = None                # and the product's step it carries out
        self._assumed: frozenset = frozenset()          # the properties assumed sufficient (`_reservoirs`)
        self.problem = up.Problem("line")
        self.types: dict[str, object] = {}
        self.objects: dict[str, object] = {}            # IRI -> UP object
        self.iris: dict[str, str] = {}                  # object name -> IRI
        self.fluents: dict[str, tuple[object, str]] = {}  # property -> (UP fluent, kind: number|boolean|object)
        self.losses: list[Loss] = []
        self._at_variable: dict[str, object] = {}       # a quantifier's variable -> the object its body is written out for
        self.places_occupied = False                    # whether a condition asks whom a place is occupied by (17.4)
        self.knowledge = {}
        for k in reading.knowledge:
            if k.property and k.property not in self.knowledge:
                self.knowledge[k.property] = k
        self.unit_type = self._type_of_aas(self._shell(product))
        self.thing = self._type(THING)
        self.nothing = self._object(NOTHING, NOTHING, self.thing)
        self.unit = self._object(UNIT_KEY, UNIT, self.unit_type)
        self.task = self._object(TASK_KEY, TASK, self._type("Task"))

    # Types and objects
    def _type(self, name: str, parent: Optional[str] = None):
        if name not in self.types:
            father = self._type(parent) if parent else (None if name == THING else self._type(THING))
            from aas_model.types import TYPES
            # a kind of a Type AAS is named as that AAS is (FillingModuleType), apart from its instances (FillingModule)
            self.types[name] = self.up.UserType(f"{name}Type" if name in TYPES else name, father)
        return self.types[name]

    def _aas_type(self, name: str):
        from aas_model.types import TYPES
        spec = TYPES.get(name)
        return self._type(name, spec.parent if spec and spec.parent else None) if spec else self._type(name)

    def _stands_for(self, iri: str):
        if iri == TASK_KIND:                            # the occupant (D50): one task, the plan's own
            return self._type("Task")
        if iri.startswith(TYPE_AAS):
            name = iri[len(TYPE_AAS):]
            from aas_model.types import TYPES
            chain, at = [], name
            while at:                                   # make the parents first
                chain.append(at)
                at = TYPES[at].parent if at in TYPES else None
            for n in reversed(chain):
                self._aas_type(n)
            return self.types[name]
        return self._type(_name(_local(iri)), PLACE)    # a place kind (lab:ProcessingPoint)

    def _shell(self, env: dict) -> dict:
        return env["assetAdministrationShells"][0]

    def _type_of_aas(self, shell: dict):
        derived = ((shell.get("derivedFrom") or {}).get("keys") or [{}])[0].get("value")
        if derived and not derived.startswith(TYPE_AAS):    # one of a kind that is no type of the catalog (a lot of a part)
            return self.thing
        return self._stands_for(derived) if derived else self._type("Resource")

    def _object(self, iri: str, name: str, kind):
        if iri not in self.objects:
            unique, n = _name(name), 1
            while unique in self.iris:
                n += 1
                unique = f"{_name(name)}_{n}"
            self.objects[iri] = self.problem.add_object(unique, kind) or self.problem.object(unique)
            self.iris[unique] = iri
        return self.objects[iri]

    def _env(self, aas: str) -> Optional[dict]:
        return next((e for e in self.envs if self._shell(e)["id"] == aas), None)

    def _element(self, identity: str) -> Optional[dict]:
        """The element `<submodel id>#<idShortPath>`."""
        return element_at(self.envs, identity)

    def _fixed(self, target: str):
        if "#" in target:                               # an element: a place
            element = self._element(target) or {}
            kinds = [k for k in _supplemental(element) if k.startswith(LAB)]
            held, parts = split_identity(target)
            return self._object(target, _local(held.split("/submodels")[0]) + "_" + parts[-1],
                                self._stands_for(kinds[0]) if kinds else self._type(PLACE))
        env = self._env(target)
        if env is None:
            raise Refused(f"{target}: the line has no AAS of it")
        shell = self._shell(env)
        return self._object(target, shell.get("idShort", _local(target)), self._type_of_aas(shell))

    def _individual(self, iri: str):
        return self._object(iri, _local(iri), self._type(INDIVIDUAL))

    # Fluents
    def _fluent(self, prop: str, sample=None):
        if prop in self.fluents:
            return self.fluents[prop]
        k = self.knowledge.get(prop)
        value_type = k.value_type if k else None
        if value_type is None:
            value_type = {"boolean": "boolean", "number": "number"}.get(getattr(sample, "type", None), "reference")
        up = self.up
        name = _name(_local(prop))
        if value_type == "number":
            made = (up.Fluent(name, up.RealType(), subject=self.thing), "number")
            self.problem.add_fluent(made[0], default_initial_value=0)
        elif value_type == "boolean":
            made = (up.Fluent(name, up.BoolType(), subject=self.thing), "boolean")
            self.problem.add_fluent(made[0], default_initial_value=False)
        else:
            made = (up.Fluent(name, up.BoolType(), subject=self.thing, value=self.thing), "object")
            self.problem.add_fluent(made[0], default_initial_value=False)
        self.fluents[prop] = made
        return made

    # Operands
    def _requirement(self, meaning: str, capability_meaning: Optional[str]):
        return requirement(self.product, meaning, capability_meaning, self._within)[0]

    def _value(self, operand, capability, subjects: dict, *, numeric: bool):
        """A UP expression for `operand` in an action of `capability` (`subjects`: index -> UP object or parameter)."""
        from modplan.execution import model as m
        if isinstance(operand, m.Literal):
            if operand.type == "iri":
                return self._individual(operand.value)
            return operand.value if operand.type in ("boolean", "number") else self._individual(str(operand.value))
        if isinstance(operand, m.SubjectRef):
            subject = capability.subjects[operand.index]
            if isinstance(subject, m.RequirementSubject):
                value = self._requirement(subject.meaning, getattr(capability, "meaning", None))
                return self._named(value) if isinstance(value, str) else value
            return subjects[operand.index]
        if isinstance(operand, m.Element):
            identity = self._identity(operand.path, capability.aas)
            if not numeric:
                element = self._element(identity) or {}
                if element.get("modelType") == "Property":      # its value: a boolean, or what it names (D91)
                    value = stated(element)
                    return self._named(value) if isinstance(value, str) else value
                return self._fixed(identity)
            element = self._element(identity)
            if element is None or element.get("value") in (None, ""):
                raise Refused(f"{identity}: no value")
            return float(element["value"])
        if isinstance(operand, m.Fluent):
            fluent, kind = self._fluent(operand.property)
            if kind == "object":
                raise Refused(f"{capability.path}: an object fluent as an operand")
            return fluent(self._of(operand.subject, subjects))
        if isinstance(operand, m.VariableRef):
            return self._at_variable[operand.id]
        if isinstance(operand, m.Parameter):
            call = capability.call
            source = next((i for i in (call.inputs if call else ()) if i.target == f"{operand.operation}/{operand.variable}"), None)
            if operand.output or source is None:
                raise _RunTime(f"{operand.variable}: what the call answers")
            return self._value(source.operand, capability, subjects, numeric=numeric)
        if isinstance(operand, m.FormulaOperand):
            for argument in operand.arguments:          # one the call answers: the whole is known only then
                if isinstance(argument, m.Parameter) and argument.output:
                    raise _RunTime(f"{argument.variable}: what the call answers")
        raise Refused(f"{capability.path}: {type(operand).__name__} operand")

    def _named(self, iri: str):
        """The object a reference value names: an AAS of the line, an individual, or an element (an entry of the product's bill of
        material, ``lab:Component``): what is no place of the line is an individual to the planner."""
        if iri in self.objects:
            return self.objects[iri]
        if "#" not in iri:
            return self._fixed(iri) if self._env(iri) is not None else self._individual(iri)
        held, parts = split_identity(iri)
        return self._object(iri, _local(held.split("/submodels")[0]) + "_" + parts[-1], self._type(INDIVIDUAL))

    def _is_set(self, prop: str) -> bool:
        """Whether a property is a set of values (what is in a unit): its Knowledge says so, or the vocabulary."""
        from aas_model.state_vocabulary import STATE_PROPERTIES
        k = self.knowledge.get(prop)
        return (k.cardinality if k is not None and k.cardinality else STATE_PROPERTIES.get(prop, ("", ""))[1]) == "set"

    def _identity(self, path: str, aas: str) -> str:
        if "#" in path:
            return path
        env = self._env(aas)
        first, *rest = path.split("/")
        sm = next((s for s in (env or {}).get("submodels", []) if s.get("idShort") == first), None)
        if sm is None:
            raise Refused(f"{aas} has no submodel {first}")
        return element_identity(sm["id"], rest)

    # Terms
    def _condition(self, term, capability, subjects, action=None):
        """The UP condition of a relation (an object relation through a predicate), None for one the planner does not
        decide (`unchanged`)."""
        from modplan.execution import model as m
        up = self.up
        if isinstance(term, m.And):
            return up.And(*[c for c in (self._condition(t, capability, subjects, action) for t in term.terms) if c is not None])
        if isinstance(term, m.Not):
            inner = self._condition(term.term, capability, subjects, action)
            return None if inner is None else up.Not(inner)
        if isinstance(term, m.Or):
            return up.Or(*[c for c in (self._condition(t, capability, subjects, action) for t in term.terms) if c is not None])
        if isinstance(term, m.Fluent):
            fluent, kind = self._fluent(term.property)
            return fluent(self._of(term.subject, subjects))
        if isinstance(term, (m.Exists, m.ForAll)):
            return self._quantified(term, capability, subjects, action)
        if not isinstance(term, m.Condition):
            raise Refused(f"{capability.path}: {type(term).__name__} in a condition")
        if term.op == "unchanged":
            return None
        if term.property in self._assumed:
            self._loss(capability, term.path, "reservoir", "relaxed", "assumed sufficient; the tree checks it before the call")
            return up.TRUE()
        fluent, kind = self._fluent(term.property, term.operand)
        subject = self._of(term.subject, subjects)
        if term.property == OCCUPIED_BY and isinstance(term.subject, m.SubjectRef) and _is_element(
                capability.subjects[term.subject.index]):
            self.places_occupied = True
        if kind == "object":
            value = self._value(term.operand, capability, subjects, numeric=False)
            if term.op == ("in" if self._is_set(term.property) else "eq"):
                return fluent(subject, value)
            if term.op == ("notin" if self._is_set(term.property) else "neq"):
                return up.Not(fluent(subject, value))
            raise Refused(f"{term.path}: {term.op} on an object value")
        value = self._value(term.operand, capability, subjects, numeric=kind == "number")
        if term.op in ("in", "notin") and isinstance(value, tuple):
            inside = up.And(up.GE(fluent(subject), value[0]), up.LE(fluent(subject), value[1]))
            return inside if term.op == "in" else up.Not(inside)
        f = fluent(subject)
        ops = {"eq": up.Equals, "neq": lambda a, b: up.Not(up.Equals(a, b)), "lt": up.LT, "leq": up.LE, "gt": up.GT,
               "geq": up.GE}
        if term.op not in ops:
            raise Refused(f"{term.path}: {term.op}")
        if kind == "boolean":
            return f if (term.op == "eq") == bool(value) else up.Not(f)
        if term.op == "eq" and action is not None:
            # As both bounds: ENHSP's heuristics take a precondition `(= x 2)` that only increases reach for a dead end
            # (a goal's they do not; blind search finds the plan). The same states.
            return up.And(up.GE(f, value), up.LE(f, value))
        return ops[term.op](f, value)

    def _of(self, ref, subjects):
        """What a term is about: one of the capability's subjects, or what a quantifier around it stands at."""
        from modplan.execution import model as m
        return self._at_variable[ref.id] if isinstance(ref, m.VariableRef) else subjects[ref.index]

    def _quantified(self, term, capability, subjects, action):
        """An Exists or a ForAll, written out: its body for every object of the kind, in an Or or an And. For any task: a
        plan knows only its own, and a resource occupied by another holds that one, whichever it is, so ``the value is some
        task`` is ``it has a value``."""
        from modplan.execution import model as m
        up = self.up
        kind = term.variable.stands_for
        if kind == TASK_KIND:
            (body,) = term.body if len(term.body) == 1 else (None,)
            if not (isinstance(body, m.Condition) and body.op == "eq" and body.operand == m.VariableRef(term.variable.id)
                    and isinstance(term, m.Exists)):
                raise Refused(f"{term.path}: of any task a plan can only ask whether a value is one")
            fluent, _ = self._fluent(body.property)
            return up.Not(fluent(self._of(body.subject, subjects), self.nothing))
        wanted = self._stands_for(kind)
        parts = []
        for obj in list(self.objects.values()):
            at = obj.type
            while at is not None and at != wanted:
                at = at.father
            if at is None:
                continue
            self._at_variable[term.variable.id] = obj
            parts += [up.And(*[c for c in (self._condition(t, capability, subjects, action) for t in term.body) if c is not None])]
        self._at_variable.pop(term.variable.id, None)
        return (up.Or if isinstance(term, m.Exists) else up.And)(*parts) if parts else (
            up.FALSE() if isinstance(term, m.Exists) else up.TRUE())

    def _instances(self, capabilities: list, goal):
        """An object for every instance on the line of a kind a condition ranges over, before a condition is written out."""
        from modplan.execution import model as m
        from aas_model.types import TYPES
        kinds = {q.variable.stands_for for q in _every(([(*c.pre, *c.invariant, *c.post) for c in capabilities], goal.condition),
                                                       (m.Exists, m.ForAll))} - {TASK_KIND}
        for env in self.envs if kinds else ():
            shell = self._shell(env)
            at = ((shell.get("derivedFrom") or {}).get("keys") or [{}])[0].get("value", "")
            while at and at not in kinds:
                spec = TYPES.get(at.removeprefix(TYPE_AAS))
                at = TYPE_AAS + spec.parent if spec and spec.parent else None
            if at and (shell.get("assetInformation") or {}).get("assetKind") != "Type":
                self._fixed(shell["id"])

    def _at_least(self, term, capability, subjects):
        """What a value only the call answers is planned with: the bound a Post of the capability puts on what ``term`` assigns
        it to (Replenish: at least the amount wanted). None where none does; the call is held to it when it ends."""
        from modplan.execution import model as m
        for post in capability.post if term.op == "assign" else ():
            if (isinstance(post, m.Condition) and post.op in ("eq", "geq", "leq")
                    and (post.property, post.subject) == (term.property, term.subject)):
                try:
                    return self._value(post.operand, capability, subjects, numeric=self._fluent(term.property)[1] == "number")
                except _RunTime:
                    continue
        return None

    def _effect(self, term, capability, subjects, action, olds):
        """Add `term`'s effects to `action`."""
        from modplan.execution import model as m
        up = self.up
        if isinstance(term, m.And):
            for t in term.terms:
                self._effect(t, capability, subjects, action, olds)
            return
        if not isinstance(term, m.Effect):
            raise Refused(f"{capability.path}: {type(term).__name__} as an effect")
        if term.op == "measured":
            self._loss(capability, term.path, "measured", "relaxed", "the tree writes the value the call measured")
            return
        if term.property in self._assumed:
            self._loss(capability, term.path, "reservoir", "relaxed", "not counted here; the tree counts what is used")
            return
        fluent, kind = self._fluent(term.property, term.operand)
        subject = subjects[term.subject.index]
        try:
            if kind == "object":
                value = self.nothing if term.op == "clear" else self._value(term.operand, capability, subjects, numeric=False)
                if term.op in ("add", "remove") and self._is_set(term.property):      # one value of the set; the others stay
                    action.add_effect(fluent(subject, value), term.op == "add")
                    return
                if term.op not in ("assign", "clear") or self._is_set(term.property):
                    raise Refused(f"{term.path}: {term.op} on an object value")
                old = olds[(term.property, term.subject.index)]   # the old value, a hidden parameter
                # the old value goes only when it is another: deleting and adding one atom would drop the add
                action.add_effect(fluent(subject, old), False, condition=up.Not(up.Equals(old, value)))
                action.add_effect(fluent(subject, value), True)
                return
            value = self._value(term.operand, capability, subjects, numeric=kind == "number") if term.op != "clear" else None
        except _RunTime as known_later:
            value = self._at_least(term, capability, subjects) if kind == "number" else None
            self._loss(capability, term.path, "output", "relaxed" if value is None else "bounded",
                       f"{known_later}: the tree writes it after the call")
            if value is None:
                return
        if kind == "boolean":
            action.add_effect(fluent(subject), bool(value) if term.op == "assign" else False)
        elif term.op == "assign":
            action.add_effect(fluent(subject), value)
        elif term.op == "increase":
            action.add_increase_effect(fluent(subject), value)
        elif term.op == "decrease":
            action.add_decrease_effect(fluent(subject), value)
        else:
            raise Refused(f"{term.path}: {term.op} on a number")

    def _loss(self, capability, path, construct, treatment, covered):
        self.losses.append(Loss(capability.aas, path, construct, treatment, covered))

    # Actions
    def _action(self, capability, step=None, several: bool = False, disposed=None, suffix: str = "") -> tuple[str, ActionInfo]:
        """The action of `capability`; given the product's `step` it carries out, the action for that step (named after it
        where the capability carries out `several`); given the classification term `disposed` (Rejecting, plan D49 (4)), the
        action that rejects a unit so classified (named after its value by `suffix` where there are several)."""
        from modplan.execution import model as m
        up = self.up
        name = _name(f"{_local(capability.aas)}_{capability.path.split('/')[-1]}" + (f"_for_{step.node}" if several else "")
                     + suffix)
        self._within, self._node = (step.requirement.path, step.node) if step else (None, None)
        params, subjects = [], {}
        for i, s in enumerate(capability.subjects):
            if isinstance(s, m.RuntimeSubject):
                params.append((i, _name(s.name).lower()))
        oneofs = tuple(t for t in [*capability.start, *capability.end] if isinstance(t, m.OneOf))
        outcome = self._nominal(oneofs[0]) if oneofs else None
        considered = [self._nominal(t) for t in oneofs]
        effects = [t for t in [*capability.start, *capability.end] if not isinstance(t, m.OneOf)] + \
            [e for o in considered for e in o.effects]
        hidden = {}                                     # (property, subject index) -> the parameter of its old value
        for term in _flat(effects):
            if isinstance(term.operand, m.Parameter) and term.operand.output:
                continue                                # not planned with: no old value of it to take away
            if term.op in ("assign", "clear") and self._fluent(term.property, term.operand)[1] == "object":
                hidden.setdefault((term.property, term.subject.index), f"old_{_name(_local(term.property)).lower()}_{term.subject.index}")
        kinds = {p: self._stands_for(capability.subjects[i].stands_for) for i, p in params}
        kinds.update({p: self.thing for p in hidden.values()})
        action = up.InstantaneousAction(name, **kinds)
        for i, p in params:
            subjects[i] = action.parameter(p)
        olds = {key: action.parameter(p) for key, p in hidden.items()}
        for i, s in enumerate(capability.subjects):
            if isinstance(s, m.FixedSubject):
                subjects[i] = self._fixed(s.target)
        for (prop, index), old in olds.items():
            action.add_precondition(self._fluent(prop)[0](subjects[index], old))
        for term in capability.pre:
            condition = self._condition(term, capability, subjects, action)
            if condition is not None:
                action.add_precondition(condition)
        for term in capability.invariant:
            condition = self._condition(term, capability, subjects, action)
            if condition is not None:
                action.add_precondition(condition)
            self._loss(capability, term.path, "invariant", "relaxed",
                       "a precondition here; the tree monitors it while the call runs")
        if capability.duration is not None:
            self._loss(capability, capability.path, "duration", "relaxed", "one instant; the call takes its time")
        for term in capability.during:
            self._loss(capability, term.path, "during", "relaxed", "the module's own timing")
        begins, passing = self._begins(capability, considered, subjects, olds)
        for term in [t for t in [*capability.start, *capability.end] if not isinstance(t, m.OneOf) and t not in passing]:
            self._effect(term, capability, subjects, action, olds)
        for term in oneofs:
            nominal = self._nominal(term)
            for other in (o for o in term.outcomes if o is not nominal):
                self._loss(capability, f"{capability.path}#{other.id}", "oneOf", "determinised",
                           f"{other.id}: the tree switches on the outcome and replans")
            for effect in nominal.effects:                      # each OneOf its own nominal outcome
                self._effect(effect, capability, subjects, action, olds)
        at_end, end_conditions = [], []
        for term in capability.post:
            condition = None if _brings_about(capability, term) else self._at_end(term, capability, subjects, action)
            if condition is None:
                self._loss(capability, term.path, "post", "relaxed", "the tree checks it after the call")
                continue
            action.add_precondition(condition)
            at_end.append(term)
            end_conditions.append(condition)
            self._loss(capability, term.path, "post", "relaxed",
                       "another action's to bring about: a precondition here; the graph orders the ends of the two (17.1)")
        if step is not None or disposed is not None:
            # The product's conditions on the unit (its steps', its disposition's), not the resource's (D49 (2), (4)).
            unit = self._unit_parameter(capability, subjects)
            # Each read in the goal it came from: a step's Posts in the product's, the disposition in the goal planned to.
            for term, scope in (*((t, self.product_steps.goal) for t in (step.before if step is not None else ())),
                                *(((disposed, self._goal),) if disposed is not None else ())):
                condition = self._condition(term, _GoalScope(scope), {0: unit}, action)
                if condition is not None:
                    action.add_precondition(condition)
        self._within = self._node = None
        self.problem.add_action(action)
        return name, ActionInfo(capability, tuple(params), outcome,
                                step.node if step else None, step.requirement.path if step else None,
                                tuple(at_end), tuple(end_conditions), begins)

    def _begins(self, capability, considered: list, subjects: dict, olds: dict) -> tuple[tuple, list]:
        """What the Start effects change of an object value (a carrier leaves its place), for what may run beside the action
        (``ActionInfo.begins``), and those of them an End effect overwrites: an action of one instant ends with that one's value."""
        from modplan.execution import model as m
        ends = {(t.property, t.subject.index) for t in _flat([*(t for t in capability.end if not isinstance(t, m.OneOf)),
                                                              *(e for o in considered for e in o.effects)])}
        begins, passing = [], []
        for term in _flat(t for t in capability.start if not isinstance(t, m.OneOf)):
            key = (term.property, term.subject.index)
            if key not in olds:
                continue
            fluent, _ = self._fluent(term.property, term.operand)
            value = self.nothing if term.op == "clear" else self._value(term.operand, capability, subjects, numeric=False)
            begins.append((fluent(subjects[key[1]], olds[key]), fluent(subjects[key[1]], value)))
            if key in ends:
                passing.append(term)
        return tuple(begins), passing

    def _nominal(self, one_of):
        """The outcome a sequential plan assumes: the one the capability says is the expected one (its ExpectedOutcome, D77
        (3)). Where it says none, the first (the outcomes are in idShort order) that leaves no value the product's goal
        rejects (D49 (4): a Failed inspection is not planned for, though it sorts first)."""
        from modplan.execution import model as m
        assumed = self.assume.get(assumed_at(one_of, self._node), self.assume.get(one_of.path))
        if assumed is not None:
            return next(o for o in one_of.outcomes if o.id == assumed)
        if one_of.expected is not None:
            return one_of.expected
        rejected = {(t.property, t.operand.value) for t in self._rejected}
        return next((o for o in one_of.outcomes if not any(
            isinstance(e, m.Effect) and e.op == "assign" and isinstance(e.operand, m.Literal)
            and (e.property, e.operand.value) in rejected for e in o.effects)), one_of.outcomes[0])

    def _passive(self, capabilities: list):
        """An object for each instance of the line that offers nothing but a run-time subject may stand for (a nest a
        Loading takes the unit from, D51 (2)): one with capabilities has its object from its own (its This)."""
        from modplan.execution import model as m
        from aas_model.types import TYPES
        wanted = {s.stands_for[len(TYPE_AAS):] for c in capabilities for s in c.subjects
                  if isinstance(s, m.RuntimeSubject) and s.stands_for.startswith(TYPE_AAS)}
        for env in self.envs:
            shell = self._shell(env)
            if shell["id"] in self.objects or (shell.get("assetInformation") or {}).get("assetKind") == "Type":
                continue
            at = ((shell.get("derivedFrom") or {}).get("keys") or [{}])[0].get("value", "")
            at = at[len(TYPE_AAS):] if at.startswith(TYPE_AAS) else None
            chain = []
            while at and at not in chain:
                chain.append(at)
                at = TYPES[at].parent if at in TYPES else None
            if wanted & set(chain) and not {"Product"} & set(chain):
                self._fixed(shell["id"])
        # And each place of a kind a run-time subject stands for that no capability names a place of as its own (the line's
        # service point): the coordinates of that kind on the line.
        places = {s.stands_for for c in capabilities for s in c.subjects if isinstance(s, m.RuntimeSubject)
                  and not s.stands_for.startswith(TYPE_AAS) and s.stands_for != TASK_KIND}
        named = {k for iri in self.objects if "#" in iri for k in _supplemental(self._element(iri) or {})}
        for env in self.envs if places - named else ():
            if (self._shell(env).get("assetInformation") or {}).get("assetKind") == "Type":
                continue
            for sm in env.get("submodels", []):
                for path, element in _elements({"value": sm.get("submodelElements") or []}):
                    if (places - named) & set(_supplemental(element)):
                        self._fixed(element_identity(sm["id"], path))

    def _unit_parameter(self, capability, subjects: dict):
        """The action's parameter that is the unit the step is done to: its one run-time subject of a product type."""
        found = [i for i, s in enumerate(capability.subjects) if _is_unit(s)]
        if len(found) != 1:
            raise Refused(f"{capability.path}: carries out a step of the product, but has {len(found)} units among its subjects")
        return subjects[found[0]]

    def _reservoirs(self, capabilities: list, goal) -> frozenset:
        """The properties the plan takes to be sufficient (D84): numbers of a resource that `capabilities` only decrease and
        only ask a minimum of, or only increase and only ask a maximum of (the places taken of a nest, D92). None of them could
        bring more, or make room, so there is nothing to plan; whether it lasts is a question about every unit of every order on
        that resource. With a capability that does the opposite among them (a refill, the nest emptied), or where
        the goal, an operand or another relation reads it, it is planned with like any other."""
        from modplan.execution import model as m
        steps = self.product_steps
        barred = {f.property for f in fluents((goal.condition, *((steps.goal.condition, *(s.before for s in steps.steps))
                                                                 if steps else ())), False)}
        used, asked = {"decrease": set(), "increase": set()}, {"decrease": set(), "increase": set()}
        for c in capabilities:
            bounds = [t for t in _relations((*c.pre, *c.invariant)) if t.op in ("geq", "gt", "leq", "lt")]
            for t in bounds:
                asked["decrease" if t.op in ("geq", "gt") else "increase"].add(t.property)
            others = Counter(f.property for f in fluents(c, False))
            others.subtract(t.property for t in bounds)
            barred |= {p for p, n in others.items() if n > 0}
            effects = list(_every((c.start, c.during, c.end), m.Effect))
            for e in effects:
                used.get(e.op, barred).add(e.property)
            barred |= {t.property for t in (*bounds, *effects)
                       if not isinstance(t.subject, m.SubjectRef) or _is_unit(c.subjects[t.subject.index])}
        down, up = ((used[one] - used[other]) - asked[other] for one, other in (("decrease", "increase"), ("increase", "decrease")))
        return frozenset((down | up) - barred)

    def _at_end(self, term, capability, subjects, action):
        """The condition of a Post another action brings about (5.6); None where the planner does not decide it."""
        try:
            return self._condition(term, capability, subjects, action)
        except _RunTime:
            return None

    def _owners(self) -> dict:
        """Each element among the objects -> the AAS that holds it."""
        holds = {sm["id"]: self._shell(env)["id"] for env in self.envs for sm in env.get("submodels", [])}
        return {iri: holds[split_identity(iri)[0]] for iri in self.objects if "#" in iri and split_identity(iri)[0] in holds}

    def _occupy_places(self, owners: dict):
        """Whoever occupies a resource has its places (17.4): what an action does to a resource's OccupiedBy it does to its
        places' too, where a condition asks for a place's."""
        fluent, _ = self.fluents[OCCUPIED_BY]
        for action in self.problem.actions:
            for effect in list(action.effects):
                if effect.fluent.fluent() != fluent:
                    continue
                of = effect.fluent.args[0]
                if not of.is_object_exp():
                    raise Refused(f"{action.name}: occupies a resource chosen at run time; whose places it has is not planned")
                for iri, aas in owners.items():
                    if self.iris.get(str(of.object())) == aas:
                        action.add_effect(fluent(self.objects[iri], effect.fluent.args[1]), effect.value, effect.condition)

    def compile(self, capabilities: list, goal) -> Compiled:
        self._goal = goal
        disposition = self._rejected = _disposition(capabilities, goal)
        self._assumed = self._reservoirs(capabilities, goal)
        self._instances(capabilities, goal)
        actions = {}
        for c in capabilities:
            if c.meaning == REJECTING:
                # Rejecting states only physics; the product says which unit it takes: one classified at a value other
                # than the conforming one its goal asks for (D49 (4); rework, when a product allows it, narrows this).
                # None classified, no unit is to be rejected, and there is no action.
                for term in disposition:
                    name, info = self._action(c, disposed=term, suffix=(
                        f"_if_{_local(term.operand.value)}" if len(disposition) > 1 else ""))
                    actions[name] = info
                continue
            serving = self.product_steps.serving(c.meaning) if self.product_steps else []
            for step in [s for s in serving if self.fits(c, s.node)] if serving else [None]:
                name, info = self._action(c, step, len(serving) > 1)
                actions[name] = info
        self._passive(capabilities)
        from modplan.execution import model as m
        bound = {0: self.unit, **{i: self._fixed(g.target) for i, g in enumerate(goal.subjects)
                                  if isinstance(g, m.FixedSubject)}}      # a goal's fixed subjects
        for term in goal.condition:
            condition = self._condition(term, _GoalScope(goal), bound)
            self.problem.add_goal(condition)
        releases = self._released()
        owners = self._owners()
        if self.places_occupied:
            self._occupy_places(owners)
        unit = self._initial(owners if self.places_occupied else {})
        folded = self._fold_static()
        actions = {name: replace(info, end_conditions=tuple(folded.get((name, c), c) for c in info.end_conditions))
                   for name, info in actions.items()}
        return Compiled(self.problem, actions, dict(self.iris), self.losses, self.formalism, unit=unit, owners=owners,
                        product=self.product["assetAdministrationShells"][0]["id"], releases=releases,
                        named=frozenset(g.target for g in self._goal.subjects if isinstance(g, m.FixedSubject)))

    def _fold_static(self):
        """Each ground precondition atom on a fluent no action changes, replaced by its initial value (static facts: what
        the plan assumes of a resource, its PackML state and mode, D64). It means the same; ENHSP (0.1.1) needs it: an
        action whose precondition has such an atom outside a disjunction it takes for never applicable, the atom true in
        the initial state or not, and proves the problem unsolvable. (action, precondition) -> what it became, where it changed."""
        problem = self.problem
        changed = {e.fluent.fluent() for a in problem.actions for e in a.effects}
        changed |= {e.fluent.fluent() for a in problem.actions for e in getattr(a, "conditional_effects", [])}
        env, became = problem.environment, {}
        for action in problem.actions:
            kept = []
            for pre in action.preconditions:
                found = {f: problem.initial_value(f) for f in env.free_vars_extractor.get(pre)
                         if f.fluent() not in changed and all(a.is_object_exp() for a in f.args)}
                folded = env.simplifier.simplify(pre.substitute(found)) if found else pre
                became[action.name, pre] = folded
                if not folded.is_true():
                    kept.append(folded)
            if len(kept) != len(action.preconditions):
                action.clear_preconditions()
                for pre in kept:
                    action.add_precondition(pre)
        return became

    def _released(self):
        """A unit's plan ends with every resource its task occupied released (D35: its claim lasts from Occupy to Release),
        whatever the product's goal says: no resource of the line is still `OccupiedBy` the task (D50). The goals that say so."""
        if OCCUPIED_BY not in self.fluents:
            return frozenset()
        fluent, _ = self.fluents[OCCUPIED_BY]
        before = len(self.problem.goals)
        for iri, obj in self.objects.items():
            if iri not in (NOTHING, UNIT_KEY, TASK_KEY) and self._env(iri) is not None:
                self.problem.add_goal(self.up.Not(fluent(obj, self.task)))
        return frozenset(self.problem.goals[before:])

    def _initial(self, owners: dict):
        """Set the problem's initial state; ``owners``: the places occupied as their resource is. The unit's values."""
        up = self.up
        set_ = self.problem.set_initial_value
        values = {}
        for prop, k in self.knowledge.items():          # the unit's initial values, from its type's Knowledge
            if k.subject is None and k.initial is not None and prop in self.fluents:
                values[(UNIT_KEY, prop)] = k.initial.value
        for k in self.reading.knowledge:                # a resource's asserted values (a nest's MountedAt, D51 (2)), and the
            # nominal values of what it reports (its PackML state and unit mode, D64): a plan of types assumes a resource as
            # its Knowledge says it starts; the executor checks the store before each step
            if k.subject == k.aas and k.initial is not None and k.kind in ("asserted", "observed") and k.property in self.fluents:
                values[(k.aas, k.property)] = k.initial.value
        values.update(self.initial)
        values.update({(iri, OCCUPIED_BY): values[aas, OCCUPIED_BY] for iri, aas in owners.items() if (aas, OCCUPIED_BY) in values})
        for prop, (fluent, kind) in self.fluents.items():
            if kind != "object" or self._is_set(prop):      # a set with nothing in it has no value to say so
                continue
            given = {s for (s, p) in values if p == prop}
            for iri, obj in self.objects.items():
                if iri not in given and iri != NOTHING:
                    set_(fluent(obj, self.nothing), True)
        for (subject, prop), value in values.items():
            if prop not in self.fluents or subject not in self.objects:
                continue
            fluent, kind = self.fluents[prop]
            obj = self.objects[subject]
            if kind == "object" and self._is_set(prop):
                for one in value if isinstance(value, (list, tuple, set, frozenset)) else [value] if value is not None else []:
                    set_(fluent(obj, self._named(one)), True)
            elif kind == "object":
                target = self.nothing if value is None else (self.objects.get(value) or self._individual(value))
                set_(fluent(obj, target), True)
            elif value is not None:
                set_(fluent(obj), bool(value) if kind == "boolean" else float(value))
        unit = {p: v for (s, p), v in values.items() if s == UNIT_KEY and p in self.fluents}
        for prop, k in self.knowledge.items():          # and what it has from the start that no action plans on: a
            if k.subject is None and k.initial is not None:   # SkillInvocation reads it from the store (the vial's RimHeight)
                unit.setdefault(prop, k.initial.value)
        return unit


def _flat(terms):
    from modplan.execution import model as m
    for term in terms:
        if isinstance(term, m.And):
            yield from _flat(term.terms)
        elif isinstance(term, m.Effect):
            yield term


def _relations(terms):
    """The relations that hold wherever ``terms`` do or may (through And and Or, never under a Not)."""
    from modplan.execution import model as m
    for term in terms:
        if isinstance(term, (m.And, m.Or)):
            yield from _relations(term.terms)
        elif isinstance(term, m.Condition):
            yield term


def _every(node, kind):
    """Every ``kind`` in ``node`` (a term of the execution model, or several), at any depth."""
    if isinstance(node, (tuple, list)):
        for part in node:
            yield from _every(part, kind)
    elif isinstance(node, kind):
        yield node
    elif is_dataclass(node):
        for f in fields(node):
            yield from _every(getattr(node, f.name), kind)


def _is_unit(subject) -> bool:
    """Whether a subject is the unit: a run-time subject of a product type."""
    from modplan.execution import model as m
    from aas_model.types import TYPES
    if not isinstance(subject, m.RuntimeSubject) or not subject.stands_for.startswith(TYPE_AAS):
        return False
    at = subject.stands_for[len(TYPE_AAS):]
    while at and at != "Product":
        at = TYPES[at].parent if at in TYPES else None
    return at == "Product"


def _is_element(subject) -> bool:
    """Whether a subject is an element of an AAS (a place), not an AAS, the unit or the task."""
    from modplan.execution import model as m
    if isinstance(subject, m.FixedSubject):
        return "#" in subject.target
    return isinstance(subject, m.RuntimeSubject) and not subject.stands_for.startswith(TYPE_AAS) and subject.stands_for != TASK_KIND


def fluents(node, effects: bool):
    """The fluents ``node`` (a term of the execution model, or several) names: those its effects change (``effects``), or those
    it reads, in its conditions and its operands."""
    from modplan.execution import model as m
    if isinstance(node, (tuple, list)):
        for part in node:
            yield from fluents(part, effects)
    elif isinstance(node, m.Fluent):
        if not effects:
            yield node
    elif is_dataclass(node):
        for f in fields(node):
            value = getattr(node, f.name)
            if isinstance(node, m.Effect) and f.name == "fluent":
                if effects and value is not None:
                    yield value
            else:
                yield from fluents(value, effects)


def _brings_about(capability, post) -> bool:
    """Whether the capability's own effects change something ``post`` is about: then it says what they have to have brought
    about; else another action does, by this one's end (5.6)."""
    changed = {(f.property, f.subject) for f in fluents((capability.start, capability.during, capability.end), True)}
    return any((f.property, f.subject) in changed for f in fluents(post, False))


class _RunTime(Exception):
    """An operand known only once the call has answered."""


def _disposition(capabilities, goal) -> list:
    """The conditions under which a unit is to be rejected (plan D49 (4)): for each classification the goal asks to be at its
    conforming value (``FillResult = InTolerance``), the unit at each other value a capability can leave it with
    (``FillResult = OutOfTolerance``), as conditions on the goal's unit."""
    from modplan.execution import model as m
    from aas_model.required_posts import CLASSIFICATIONS

    def terms(term):
        if isinstance(term, (m.And, m.Or)):
            for t in term.terms:
                yield from terms(t)
        elif isinstance(term, m.OneOf):
            for o in term.outcomes:
                for t in o.effects:
                    yield from terms(t)
        elif isinstance(term, m.When):
            for t in term.then:
                yield from terms(t)
        else:
            yield term

    asked = {}
    for term in (t for c in goal.condition for t in terms(c)):
        if (isinstance(term, m.Condition) and term.op == "eq" and term.property in CLASSIFICATIONS
                and isinstance(term.operand, m.Literal) and term.operand.value == CLASSIFICATIONS[term.property][2]):
            asked.setdefault(term.property, term)
    found = []
    for prop, term in asked.items():
        values = sorted({e.operand.value for c in capabilities for t in [*c.start, *c.end] for e in terms(t)
                         if isinstance(e, m.Effect) and e.op == "assign" and e.property == prop
                         and isinstance(e.operand, m.Literal) and e.operand.value != term.operand.value})
        for value in values:
            found.append(m.Condition(f"{term.path}#not", term.fluent, "eq", m.Literal(term.operand.type, value, term.operand.xsd)))
    return found


class _GoalScope:
    """A goal read as a capability is: its AAS, subjects, no call (its Elements are of other AASs)."""
    def __init__(self, goal):
        self.aas, self.subjects, self.path, self.call, self.meaning = goal.aas, goal.subjects, goal.path, None, None


__all__ = ["ActionInfo", "Compiled", "Loss", "PDDL21_NUMERIC", "Refused", "Step", "TASK", "TASK_KEY", "UNIT", "UNIT_KEY",
           "assumed_at", "compile_problem", "element_at", "planned_with", "requirement", "sets_up", "solve", "stated", "step_of"]
