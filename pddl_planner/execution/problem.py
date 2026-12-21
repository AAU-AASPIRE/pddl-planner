"""The line's planning problem on the execution model (phase 6, plan 4.7): the reading of every AAS taking part
(aaspire-tools' `modplan.execution`) compiled into a unified-planning `Problem`, with what it relaxed (the LossReport).

The first formalism is PDDL 2.1 numeric, sequential (`PDDL21-Numeric`): every capability is one instantaneous action.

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
  `OneOf` is determinised to its nominal outcome (the first that leaves no value the product's goal rejects), a value only the call gives (an output, a `measured` effect) is not
  planned with. Each is a `Loss` the tree covers at run time.

The second is FOND (`formalism=FOND`, D47, plan 4.14 step 6d), for PR2, which is propositional: each `OneOf` is a
nondeterministic effect, its outcomes labelled by their ids; a number is a finite domain, `fluent(subject, value)` over
the values the problem compares it with, assigns and starts from, closed under its increases (or decreases), rounded to
`DECIMALS`. A fluent that only increases is capped by an absorbing `above` value past the largest of them (only
decreases: `below`), exact for every comparison with those values. Refused: a number that both increases and decreases
(its values never close), one compared with another fluent, two changes to one number in one outcome (they would not add
up), more than `DOMAIN_LIMIT` values. A number nothing compares or sets (a measured FillWeight) is not planned with. A
goal that holds an `Or` (the unit good, or rejected) is a fresh `goal_reached` fact with one action per disjunct
(`reach_goal_<k>_<i>`, no capability: an exporter skips them) that every action changing what a disjunct reads clears, since PR2's translator
does not take disjunctive goals.

    compiled = compile_problem(reading, envs, product)
    plan = solve(compiled)                       # [Step(action, capability, {subject index: object IRI}, outcome)]

The cheapest plan (D58): `cheapest(compiled)` adds the metric, the sum of the actions' nominal durations, which an optimal
engine (`enhsp-opt`) minimises; a plan without a needless step (a move there and back) is then the one found.

    plan = solve(cheapest(compiled), engine="enhsp-opt")
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

from aas_model.constants import LAB, TYPE_AAS
from modplan.execution import element_identity, split_identity

PDDL21_NUMERIC = "PDDL21-Numeric"
FOND = "FOND"
DOMAIN_LIMIT = 256                   # FOND: the most values a number may take
GOAL_ACTION = "reach_goal_"           # FOND: the actions a disjunctive goal is compiled into (no capability)
DECIMALS = 9                         # FOND: a number's values rounded to this, so 20 steps of 0.1 reach 2.0
ABOVE, BELOW = float("inf"), float("-inf")
UNIT = "unit"                       # the unit's object; the tree binds it from its blackboard
UNIT_KEY = "{unit}"
TASK = "task"                       # the occupant's object: the task the unit is made by (D50); the tree binds it too
TASK_KEY = "{task}"
TASK_KIND = f"{LAB}Task"
NOTHING = "nothing"                 # the value of an object fluent that has none (`clear`)
THING, PLACE, INDIVIDUAL = "Thing", "Place", "Individual"
# The capability sets a line plans with; the auxiliary ones are a module's own steps, transport excepted.
PLANNED_SETS = ("OfferedCapabilities", "ModuleControl")
TRANSPORTING = f"{LAB}Transporting"
REJECTING = f"{LAB}Rejecting"
OCCUPIED_BY = f"{LAB}OccupiedBy"


class Refused(ValueError):
    """A construct the formalism cannot express, named (4.7: refused, never dropped)."""


@dataclass(frozen=True)
class Loss:
    """What the compilation relaxed (4.7) and how the tree covers it: `construct` (invariant, duration, during, oneOf,
    output, measured, post), the term's `path` in the capability's AAS, `treatment` (relaxed, determinised)."""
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
    oneofs: tuple = ()                                  # FOND: the OneOfs, in the order of the action's oneof effects
    step: Optional[str] = None                          # the product's step it carries out (its NodeId), plan D49 (2)
    within: Optional[str] = None                        # that step's RequiredCapability (its idShort path in the product)


@dataclass
class Compiled:
    problem: object                                     # unified_planning.model.Problem
    actions: dict[str, ActionInfo]
    objects: dict[str, str]                             # object name -> IRI (the unit's: {unit})
    losses: list[Loss] = field(default_factory=list)
    formalism: str = PDDL21_NUMERIC
    unit: dict = field(default_factory=dict)            # the unit's initial values: property -> value (admission)
    product: str = ""                                   # the id of the product's AAS (what the unit's constants are read from)


@dataclass(frozen=True)
class Step:
    """One action of a plan: the capability, its subjects bound (index -> IRI, fixed ones included) and its outcome."""
    action: str
    capability: object
    bound: dict
    outcome: Optional[object] = None
    within: Optional[str] = None                        # the step's RequiredCapability its requirement subjects are bound to


def compile_problem(reading, envs: list[dict], product: dict, initial: Mapping[tuple[str, str], object] | None = None,
                    capabilities: Iterable | None = None, batch: Optional[str] = None,
                    formalism: str = PDDL21_NUMERIC, goal=None, steps=None,
                    assume: Mapping[str, str] | None = None) -> Compiled:
    """The problem of making one unit of `product` (its type AAS environment) reach the goal of `reading` with the
    capabilities of `reading` (or those given). `envs`: the AAS environments of the line (one AAS each); `initial`:
    the state store's snapshot, (subject IRI, property IRI) -> value (an IRI for an object value, None for none), the
    unit's subject being `{unit}`; the unit's other variables start at their Knowledge's initial values. `batch`: the
    id of the AAS whose goal it is, where the reading has several. `formalism`: PDDL21_NUMERIC or FOND. `goal`: the goal to
    plan to instead of the reading's (`goal.product_goal`: the one the product's steps give, plan D49). `steps`: the
    product's steps (`goal.product_steps`, plan D49 (2)): a capability that carries out a step becomes one action per step it
    carries out, its requirement subjects bound to that step's requirement and needing the Posts of the steps right before it;
    the goal, unless `goal` is given, is theirs. `assume`: PDDL21_NUMERIC, the outcome a OneOf is determinised to
    instead of its nominal one, OneOf path -> outcome id (D58: the problem a continuation is planned in)."""
    if formalism not in (PDDL21_NUMERIC, FOND):
        raise Refused(f"{formalism}: no such formalism")
    if goal is None and steps is not None:
        goal = steps.goal
    goals = [goal] if goal is not None else [g for g in reading.goals if batch in (None, g.aas)]
    if len(goals) != 1:
        raise Refused(f"{len(goals)} goals{'' if batch else ' and no batch named'}: the problem needs one")
    return _Compiler(reading, envs, product, dict(initial or {}), formalism, steps, dict(assume or {})).compile(
        list(capabilities) if capabilities is not None else [c for c in reading.capabilities if planned_with(c)], goals[0])


def planned_with(capability) -> bool:
    """Whether the line plans with `capability`: an offered or module-control one, or a transport."""
    sets = capability.path.split("/")
    return (len(sets) > 1 and sets[1] in PLANNED_SETS) or capability.meaning == TRANSPORTING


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


def requirement(product: dict, meaning: str, capability_meaning: Optional[str] = None, within: Optional[str] = None) -> tuple:
    """The product's requirement with `meaning` (a number, or (min, max) for a range) and the idShort path of its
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
    if value.get("modelType") == "Range":
        return (float(value["min"]), float(value["max"])), path
    return float(value["value"]), path


def nominal_cost(capability) -> float:
    """A capability's cost in the cheapest plan: its nominal Duration (s) where that is a positive number, else 1 (a
    duration that depends on the state, or none)."""
    from modplan.execution import model as m
    d = capability.duration
    if isinstance(d, m.Literal) and d.type == "number" and float(d.value) > 0:
        return float(d.value)
    return 1.0


def cheapest(compiled: Compiled) -> Compiled:
    """``compiled`` with the plan metric (D58): the sum of its actions' nominal costs (``nominal_cost``) to minimise. An
    action without a capability (FOND's goal actions) costs nothing."""
    import dataclasses
    from fractions import Fraction
    from unified_planning.shortcuts import MinimizeActionCosts, Real
    problem = compiled.problem.clone()
    problem.clear_quality_metrics()
    costs = {}
    for action in problem.actions:
        info = compiled.actions.get(action.name)
        costs[action] = Real(Fraction(str(nominal_cost(info.capability))) if info is not None else Fraction(0))
    problem.add_quality_metric(MinimizeActionCosts(costs))
    return dataclasses.replace(compiled, problem=problem)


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


def solve_policy(compiled: Compiled, engine: str = "pr2", timeout: float = 120):
    """The FOND engine's policy for `compiled` (a unified planning PolicyPlan, strong cyclic); ValueError when it
    finds none, a best-effort policy included."""
    from unified_planning.shortcuts import OneshotPlanner, get_environment
    from unified_planning.engines import PlanGenerationResultStatus as Status
    if compiled.formalism != FOND:
        raise Refused(f"{compiled.formalism}: a policy needs the FOND formalism")
    get_environment().credits_stream = None
    with OneshotPlanner(name=engine) as planner:
        result = planner.solve(compiled.problem, timeout=timeout)
    if result.status not in (Status.SOLVED_SATISFICING, Status.SOLVED_OPTIMALLY) or not result.plan.is_strong_cyclic:
        raise ValueError(f"{engine}: no strong cyclic policy ({result.status.name})")
    return result.plan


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
    return Step(action_instance.action.name, capability, bound, info.outcome, info.within)


# ── The compiler ─────────────────────────────────────────────────────────────

def _q(value) -> float:
    """A number as FOND plans with it: rounded, so sums land on the constants they should."""
    v = float(value)
    return v if v in (ABOVE, BELOW) else round(v, DECIMALS) + 0.0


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


class _Compiler:
    def __init__(self, reading, envs: list[dict], product: dict, initial: dict, formalism: str = PDDL21_NUMERIC, steps=None,
                 assume: Optional[dict] = None):
        from unified_planning import shortcuts as up
        self.up = up
        self.assume = assume or {}                       # OneOf path -> the outcome id it is determinised to
        self.fond = formalism == FOND
        self.formalism = formalism
        self.domains: dict[str, list[float]] = {}       # FOND: a number's values, ABOVE/BELOW included where capped
        self.steps: dict[str, dict[tuple[float, float], float]] = {}   # FOND: (value, delta) -> the value after
        self._touched: set = set()                      # FOND: the numbers an outcome (or the action) changed so far
        self.reading, self.envs, self.product, self.initial = reading, envs, product, initial
        self.product_steps = steps                      # goal.ProductSteps, or None: no action is a step's
        self._within: Optional[str] = None              # the requirement the action being compiled is bound to
        self.problem = up.Problem("line")
        self.types: dict[str, object] = {}
        self.objects: dict[str, object] = {}            # IRI -> UP object
        self.iris: dict[str, str] = {}                  # object name -> IRI
        self.fluents: dict[str, tuple[object, str]] = {}  # property -> (UP fluent, kind: number|boolean|object)
        self.losses: list[Loss] = []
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
        if value_type == "number" and self.fond:
            made = (up.Fluent(name, up.BoolType(), subject=self.thing, value=self.thing), "number")
            self.problem.add_fluent(made[0], default_initial_value=False)
        elif value_type == "number":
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
                return self._requirement(subject.meaning, getattr(capability, "meaning", None))
            return subjects[operand.index]
        if isinstance(operand, m.Element):
            identity = self._identity(operand.path, capability.aas)
            if not numeric:
                return self._fixed(identity)
            element = self._element(identity)
            if element is None or element.get("value") in (None, ""):
                raise Refused(f"{identity}: no value")
            return float(element["value"])
        if isinstance(operand, m.Fluent):
            fluent, kind = self._fluent(operand.property)
            if kind == "object":
                raise Refused(f"{capability.path}: an object fluent as an operand")
            if kind == "number" and self.fond:
                raise Refused(f"{capability.path}: a number compared with something not constant (a fluent)")
            return fluent(subjects[operand.subject.index])
        if isinstance(operand, m.Parameter):
            call = capability.call
            source = next((i for i in (call.inputs if call else ()) if i.target == f"{operand.operation}/{operand.variable}"), None)
            if operand.output or source is None:
                raise _RunTime(f"{operand.variable}: what the call answers")
            return self._value(source.operand, capability, subjects, numeric=numeric)
        raise Refused(f"{capability.path}: {type(operand).__name__} operand")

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
            return fluent(subjects[term.subject.index])
        if not isinstance(term, m.Condition):
            raise Refused(f"{capability.path}: {type(term).__name__} in a condition")
        if term.op == "unchanged":
            return None
        fluent, kind = self._fluent(term.property, term.operand)
        subject = subjects[term.subject.index]
        if kind == "object":
            value = self._value(term.operand, capability, subjects, numeric=False)
            if term.op == "eq":
                return fluent(subject, value)
            if term.op == "neq":
                return up.Not(fluent(subject, value))
            raise Refused(f"{term.path}: {term.op} on an object value")
        value = self._value(term.operand, capability, subjects, numeric=kind == "number")
        if kind == "number" and self.fond:
            return self._among(term, fluent, subject, value)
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

    def _effect(self, term, capability, subjects, action, olds, out=None):
        """Add `term`'s effects to `action`, or, where `out` is given (a FOND outcome), append them to it as
        (fluent, value[, condition])."""
        from modplan.execution import model as m
        up = self.up

        def put(f, value, condition=None):
            if out is None:
                action.add_effect(f, value, condition=condition if condition is not None else True)
            else:
                out.append((f, value) if condition is None else (f, value, condition))
        if isinstance(term, m.And):
            for t in term.terms:
                self._effect(t, capability, subjects, action, olds, out)
            return
        if not isinstance(term, m.Effect):
            raise Refused(f"{capability.path}: {type(term).__name__} as an effect")
        if term.op == "measured":
            self._loss(capability, term.path, "measured", "relaxed", "the tree writes the value the call measured")
            return
        fluent, kind = self._fluent(term.property, term.operand)
        subject = subjects[term.subject.index]
        try:
            if kind == "object":
                value = self.nothing if term.op == "clear" else self._value(term.operand, capability, subjects, numeric=False)
                if term.op not in ("assign", "clear"):
                    raise Refused(f"{term.path}: {term.op} on an object value")
                old = olds[(term.property, term.subject.index)]   # the old value, a hidden parameter
                # the old value goes only when it is another: deleting and adding one atom would drop the add
                put(fluent(subject, old), False, up.Not(up.Equals(old, value)))
                put(fluent(subject, value), True)
                return
            value = self._value(term.operand, capability, subjects, numeric=kind == "number") if term.op != "clear" else None
        except _RunTime as known_later:
            self._loss(capability, term.path, "output", "relaxed", f"{known_later}: the tree writes it after the call")
            return
        if kind == "boolean":
            put(fluent(subject), bool(value) if term.op == "assign" else False)
        elif self.fond:
            self._numeric_effect(term, fluent, subject, value, put)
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

    # FOND: numbers as finite domains
    def _number(self, value: float):
        name = "above" if value == ABOVE else "below" if value == BELOW else _name("n_" + f"{value:g}".replace("-", "minus_").replace(".", "_"))
        return self._object(f"number:{value!r}", name, self._type("Number"))

    def _domain(self, term) -> list[float]:
        if term.property not in self.domains:
            raise Refused(f"{term.path}: {_local(term.property)} has no values to plan with")
        return self.domains[term.property]

    def _among(self, term, fluent, subject, value):
        """A comparison of a number with a constant: one of the values that satisfy it."""
        up = self.up
        if isinstance(value, tuple):
            low, high = _q(value[0]), _q(value[1])
            test = (lambda v: low <= v <= high) if term.op == "in" else (lambda v: not low <= v <= high) if term.op == "notin" else None
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            c = _q(value)
            test = {"eq": lambda v: v == c, "neq": lambda v: v != c, "lt": lambda v: v < c, "leq": lambda v: v <= c,
                    "gt": lambda v: v > c, "geq": lambda v: v >= c}.get(term.op)
        else:
            raise Refused(f"{term.path}: a number compared with something not constant ({type(value).__name__})")
        if test is None:
            raise Refused(f"{term.path}: {term.op}")
        held = [fluent(subject, self._number(v)) for v in self._domain(term) if test(v)]
        return up.Or(*held) if len(held) > 1 else held[0] if held else up.FALSE()

    def _numeric_effect(self, term, fluent, subject, value, put):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise Refused(f"{term.path}: {term.op} by something not constant")
        key = (term.property, term.subject.index)
        if key in self._touched:
            raise Refused(f"{term.path}: a second change to {_local(term.property)} in one outcome (they would not add up)")
        self._touched.add(key)
        domain, value = self._domain(term), _q(value)
        if term.op == "assign":
            for v in domain:
                if v != value:
                    put(fluent(subject, self._number(v)), False)
            put(fluent(subject, self._number(value)), True)
            return
        if term.op not in ("increase", "decrease"):
            raise Refused(f"{term.path}: {term.op} on a number")
        delta = value if term.op == "increase" else -value
        for v in domain:
            after = self.steps[term.property][(v, delta)]
            if after != v:
                was = fluent(subject, self._number(v))
                put(was, False, was)
                put(fluent(subject, self._number(after)), True, was)

    def _find_domains(self, capabilities: list, goal):
        """Each number's values: the constants it is compared with, assigned and starts from (0 by default), closed under
        its increases and decreases."""
        from modplan.execution import model as m
        constants: dict[str, set[float]] = {}
        deltas: dict[str, set[float]] = {}

        def number(operand, capability):
            try:
                v = self._value(operand, capability, {}, numeric=True)
            except Exception:                               # a run-time subject or output: refused where it is used
                return None
            if isinstance(v, tuple):
                return tuple(_q(x) for x in v)
            return _q(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

        def walk(term, capability):
            if isinstance(term, (m.And, m.Or)):
                for t in term.terms:
                    walk(t, capability)
            elif isinstance(term, m.Not):
                walk(term.term, capability)
            elif isinstance(term, m.OneOf):
                for o in term.outcomes:
                    for t in o.effects:
                        walk(t, capability)
            elif isinstance(term, (m.Condition, m.Effect)) and term.property and term.operand is not None:
                k = self.knowledge.get(term.property)
                if k is not None and k.value_type not in (None, "number"):
                    return
                v = number(term.operand, capability)
                if v is None:
                    return
                if isinstance(term, m.Effect) and term.op in ("increase", "decrease"):
                    if not isinstance(v, tuple):
                        deltas.setdefault(term.property, set()).add(v if term.op == "increase" else -v)
                else:
                    constants.setdefault(term.property, set()).update(v if isinstance(v, tuple) else (v,))

        for c in capabilities:
            # A capability that carries out several steps is read with each step's requirement (its values differ).
            for step in (self.product_steps.serving(c.meaning) if self.product_steps else []) or [None]:
                self._within = step.requirement.path if step else None
                for term in [*c.pre, *c.invariant, *c.start, *c.end]:
                    walk(term, c)
        self._within = None
        for term in goal.condition:
            walk(term, _GoalScope(goal))
        for plan in (self.product_steps.steps if self.product_steps else ()):
            for term in plan.before:
                walk(term, _GoalScope(self.product_steps.goal))
        starts = [(p, v) for (s, p), v in self.initial.items()]
        starts += [(p, k.initial.value) for p, k in self.knowledge.items() if k.initial is not None]
        for prop, v in starts:
            if prop in constants or prop in deltas:
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    constants.setdefault(prop, set()).add(_q(v))
        for prop in set(constants) | set(deltas):
            values = constants.setdefault(prop, set()) | {0.0}
            steps = sorted(d for d in deltas.get(prop, ()) if d != 0)
            if steps and steps[0] < 0 < steps[-1]:
                raise Refused(f"{_local(prop)}: it increases and decreases, so its values never close")
            up_only, down_only = bool(steps) and steps[0] > 0, bool(steps) and steps[-1] < 0
            high, low = max(values), min(values)
            domain, todo, step = set(values), list(values), {}
            while todo:
                v = todo.pop()
                for d in steps:
                    after = v if v in (ABOVE, BELOW) else _q(v + d)
                    if up_only and (v == ABOVE or after > high):
                        after = ABOVE
                    elif down_only and (v == BELOW or after < low):
                        after = BELOW
                    step[(v, d)] = after
                    if after not in domain:
                        domain.add(after)
                        todo.append(after)
                        if len(domain) > DOMAIN_LIMIT:
                            raise Refused(f"{_local(prop)}: more than {DOMAIN_LIMIT} values")
            self.domains[prop] = sorted(domain)
            self.steps[prop] = step

    # Actions
    def _action(self, capability, step=None, several: bool = False, disposed=None, suffix: str = "") -> tuple[str, ActionInfo]:
        """The action of `capability`; given the product's `step` it carries out, the action for that step (named after it
        where the capability carries out `several`); given the classification term `disposed` (Rejecting, plan D49 (4)), the
        action that rejects a unit so classified (named after its value by `suffix` where there are several)."""
        from modplan.execution import model as m
        up = self.up
        name = _name(f"{_local(capability.aas)}_{capability.path.split('/')[-1]}" + (f"_for_{step.node}" if several else "")
                     + suffix)
        self._within = step.requirement.path if step else None
        params, subjects = [], {}
        for i, s in enumerate(capability.subjects):
            if isinstance(s, m.RuntimeSubject):
                params.append((i, _name(s.name).lower()))
        oneofs = tuple(t for t in [*capability.start, *capability.end] if isinstance(t, m.OneOf))
        outcome = self._nominal(oneofs[0]) if oneofs else None
        considered = [o for t in oneofs for o in (t.outcomes if self.fond else (self._nominal(t),))]
        effects = [t for t in [*capability.start, *capability.end] if not isinstance(t, m.OneOf)] + \
            [e for o in considered for e in o.effects]
        hidden = {}                                     # (property, subject index) -> the parameter of its old value
        for term in _flat(effects):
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
        plain = [t for t in [*capability.start, *capability.end] if not isinstance(t, m.OneOf)]
        groups = [t for t in [*capability.start, *capability.end] if isinstance(t, m.OneOf)]
        self._touched = set()                           # the numbers changed outside the OneOfs
        for term in plain:
            self._effect(term, capability, subjects, action, olds)
        common, changed_in_groups = set(self._touched), set()
        for term in groups:
            if self.fond:
                outcomes, in_group = [], set()
                for o in term.outcomes:
                    out: list = []
                    self._touched = set(common)
                    for effect in o.effects:
                        self._effect(effect, capability, subjects, action, olds, out)
                    in_group |= self._touched - common
                    outcomes.append(out)
                if in_group & changed_in_groups:        # the outcomes of several OneOfs combine
                    raise Refused(f"{capability.path}: two OneOfs change {', '.join(sorted(_local(p) for p, _ in in_group & changed_in_groups))}")
                changed_in_groups |= in_group
                action.add_oneof_effect(outcomes, labels=tuple(o.id for o in term.outcomes))
            else:
                nominal = self._nominal(term)
                for other in (o for o in term.outcomes if o is not nominal):
                    self._loss(capability, f"{capability.path}#{other.id}", "oneOf", "determinised",
                               f"{other.id}: the tree switches on the outcome and replans")
                for effect in nominal.effects:                      # each OneOf its own nominal outcome
                    self._effect(effect, capability, subjects, action, olds)
        for term in capability.post:
            self._loss(capability, term.path, "post", "relaxed", "the tree checks it after the call")
        if step is not None or disposed is not None:
            # The product's conditions on the unit (its steps', its disposition's), not the resource's (D49 (2), (4)).
            unit = self._unit_parameter(capability, subjects)
            # Each read in the goal it came from: a step's Posts in the product's, the disposition in the goal planned to.
            for term, scope in (*((t, self.product_steps.goal) for t in (step.before if step is not None else ())),
                                *(((disposed, self._goal),) if disposed is not None else ())):
                condition = self._condition(term, _GoalScope(scope), {0: unit}, action)
                if condition is not None:
                    action.add_precondition(condition)
        self._within = None
        self.problem.add_action(action)
        return name, ActionInfo(capability, tuple(params), None if self.fond else outcome, oneofs if self.fond else (),
                                step.node if step else None, step.requirement.path if step else None)

    def _nominal(self, one_of):
        """The outcome a sequential plan assumes: the first (the outcomes are in idShort order) that leaves no value the
        product's goal rejects (D49 (4): a Failed inspection is not planned for, though it sorts first)."""
        from modplan.execution import model as m
        if one_of.path in self.assume:
            return next(o for o in one_of.outcomes if o.id == self.assume[one_of.path])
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

    def _unit_parameter(self, capability, subjects: dict):
        """The action's parameter that is the unit the step is done to: its one run-time subject of a product type."""
        from modplan.execution import model as m
        from aas_model.types import TYPES
        found = []
        for i, s in enumerate(capability.subjects):
            if isinstance(s, m.RuntimeSubject) and s.stands_for.startswith(TYPE_AAS):
                at = s.stands_for[len(TYPE_AAS):]
                while at and at != "Product":
                    at = TYPES[at].parent if at in TYPES else None
                if at == "Product":
                    found.append(i)
        if len(found) != 1:
            raise Refused(f"{capability.path}: carries out a step of the product, but has {len(found)} units among its subjects")
        return subjects[found[0]]

    def compile(self, capabilities: list, goal) -> Compiled:
        self._goal = goal
        disposition = self._rejected = _disposition(capabilities, goal)
        if self.fond:
            self._find_domains(capabilities, goal)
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
            for step in serving or [None]:
                name, info = self._action(c, step, len(serving) > 1)
                actions[name] = info
        self._passive(capabilities)
        from modplan.execution import model as m
        bound = {0: self.unit, **{i: self._fixed(g.target) for i, g in enumerate(goal.subjects)
                                  if isinstance(g, m.FixedSubject)}}      # a goal's fixed subjects
        for term in goal.condition:
            condition = self._condition(term, _GoalScope(goal), bound)
            if self.fond and _disjunctive(condition):
                self._goal_by_actions(condition)
            else:
                self.problem.add_goal(condition)
        self._released()
        unit = self._initial()
        if not self.fond:
            self._fold_static()
        return Compiled(self.problem, actions, dict(self.iris), self.losses, self.formalism, unit=unit,
                        product=self.product["assetAdministrationShells"][0]["id"])

    def _fold_static(self):
        """Each ground precondition atom on a fluent no action changes, replaced by its initial value (static facts: what
        the plan assumes of a resource, its PackML state and mode, D64). It means the same; ENHSP (0.1.1) needs it: an
        action whose precondition has such an atom outside a disjunction it takes for never applicable, the atom true in
        the initial state or not, and proves the problem unsolvable."""
        problem = self.problem
        changed = {e.fluent.fluent() for a in problem.actions for e in a.effects}
        changed |= {e.fluent.fluent() for a in problem.actions for e in getattr(a, "conditional_effects", [])}
        env = problem.environment
        for action in problem.actions:
            kept = []
            for pre in action.preconditions:
                found = {f: problem.initial_value(f) for f in env.free_vars_extractor.get(pre)
                         if f.fluent() not in changed and all(a.is_object_exp() for a in f.args)}
                folded = env.simplifier.simplify(pre.substitute(found)) if found else pre
                if not folded.is_true():
                    kept.append(folded)
            if len(kept) != len(action.preconditions):
                action.clear_preconditions()
                for pre in kept:
                    action.add_precondition(pre)

    def _goal_by_actions(self, condition):
        """A disjunctive goal as a fact one action per disjunct makes true, and every action that changes a fluent a
        disjunct reads makes false again: it holds at the end only where a disjunct held after the last such step. (Only
        those: a step that writes the fact is ordered against every other that does when a plan is deordered.)"""
        up, k = self.up, sum(1 for f in self.problem.fluents if f.name.startswith("goal_reached_"))
        reached = up.Fluent(f"goal_reached_{k}", up.BoolType())
        self.problem.add_fluent(reached, default_initial_value=False)
        read = {f.fluent() for f in self.problem.environment.free_vars_extractor.get(condition)}
        for action in self.problem.actions:
            effects = [*action.effects, *(e for g in getattr(action, "oneof_effects", []) for o in g.outcomes for e in o)]
            if not action.name.startswith(GOAL_ACTION) and any(e.fluent.fluent() in read for e in effects):
                action.add_effect(reached(), False)
        for i, disjunct in enumerate(condition.args if condition.is_or() else (condition,)):
            action = up.InstantaneousAction(f"{GOAL_ACTION}{k}_{i}")
            action.add_precondition(disjunct)
            action.add_effect(reached(), True)
            self.problem.add_action(action)
        self.problem.add_goal(reached())

    def _released(self):
        """A unit's plan ends with every resource its task occupied released (D35: its claim lasts from Occupy to Release),
        whatever the product's goal says: no resource of the line is still `OccupiedBy` the task (D50)."""
        if OCCUPIED_BY not in self.fluents:
            return
        fluent, _ = self.fluents[OCCUPIED_BY]
        for iri, obj in self.objects.items():
            if iri not in (NOTHING, UNIT_KEY, TASK_KEY) and self._env(iri) is not None:
                self.problem.add_goal(self.up.Not(fluent(obj, self.task)))

    def _initial(self):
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
        for prop, (fluent, kind) in self.fluents.items():
            if kind == "number" and self.fond:              # a number starts at 0 unless given
                if prop not in self.domains:                # nothing compares or sets it: not planned with
                    continue
                given = {s for (s, p), v in values.items() if p == prop and v is not None}
                for iri, obj in list(self.objects.items()):
                    if iri not in given and iri != NOTHING and not iri.startswith("number:"):
                        set_(fluent(obj, self._number(0.0)), True)
                continue
            if kind != "object":
                continue
            given = {s for (s, p) in values if p == prop}
            for iri, obj in self.objects.items():
                if iri not in given and iri != NOTHING and not iri.startswith("number:"):
                    set_(fluent(obj, self.nothing), True)
        for (subject, prop), value in values.items():
            if prop not in self.fluents or subject not in self.objects:
                continue
            fluent, kind = self.fluents[prop]
            obj = self.objects[subject]
            if kind == "object":
                target = self.nothing if value is None else (self.objects.get(value) or self._individual(value))
                set_(fluent(obj, target), True)
            elif kind == "number" and self.fond and value is not None:
                if prop not in self.domains:
                    continue
                v = _q(value)
                domain = self.domains.get(prop, [])
                if v not in domain:
                    v = ABOVE if ABOVE in domain and v > max(d for d in domain if d != ABOVE) else \
                        BELOW if BELOW in domain and v < min(d for d in domain if d != BELOW) else None
                    if v is None:
                        raise Refused(f"{_local(prop)} of {subject} starts at {value}, not a value it plans with")
                set_(fluent(obj, self._number(v)), True)
            elif value is not None:
                set_(fluent(obj), bool(value) if kind == "boolean" else float(value))
        unit = {p: v for (s, p), v in values.items() if s == UNIT_KEY and p in self.fluents}
        for prop, k in self.knowledge.items():          # and what it has from the start that no action plans on: a
            if k.subject is None and k.initial is not None:   # Call reads it from the store (the vial's RimHeight)
                unit.setdefault(prop, k.initial.value)
        return unit


def _disjunctive(node) -> bool:
    return node.is_or() or any(_disjunctive(a) for a in node.args)


def _flat(terms):
    from modplan.execution import model as m
    for term in terms:
        if isinstance(term, m.And):
            yield from _flat(term.terms)
        elif isinstance(term, m.Effect):
            yield term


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


__all__ = ["ActionInfo", "Compiled", "FOND", "GOAL_ACTION", "Loss", "PDDL21_NUMERIC", "Refused", "Step", "TASK", "TASK_KEY", "UNIT", "UNIT_KEY",
           "compile_problem", "element_at", "planned_with", "requirement", "solve", "solve_policy", "step_of"]
