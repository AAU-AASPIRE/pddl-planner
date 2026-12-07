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
  `OneOf` is determinised to its first outcome, a value only the call gives (an output, a `measured` effect) is not
  planned with. Each is a `Loss` the tree covers at run time.

    compiled = compile_problem(reading, envs, product)
    plan = solve(compiled)                       # [Step(action, capability, {subject index: object IRI}, outcome)]
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

from aas_model.constants import LAB, TYPE_AAS
from modplan.execution import element_identity, split_identity

PDDL21_NUMERIC = "PDDL21-Numeric"
UNIT = "unit"                       # the unit's object; the tree binds it from its blackboard
UNIT_KEY = "{unit}"
NOTHING = "nothing"                 # the value of an object fluent that has none (`clear`)
THING, PLACE, INDIVIDUAL = "Thing", "Place", "Individual"
# The capability sets a line plans with; the auxiliary ones are a module's own steps, transport excepted.
PLANNED_SETS = ("OfferedCapabilities", "ModuleControl")
TRANSPORTING = f"{LAB}Transporting"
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


@dataclass
class Compiled:
    problem: object                                     # unified_planning.model.Problem
    actions: dict[str, ActionInfo]
    objects: dict[str, str]                             # object name -> IRI (the unit's: {unit})
    losses: list[Loss] = field(default_factory=list)
    formalism: str = PDDL21_NUMERIC
    unit: dict = field(default_factory=dict)            # the unit's initial values: property -> value (admission)


@dataclass(frozen=True)
class Step:
    """One action of a plan: the capability, its subjects bound (index -> IRI, fixed ones included) and its outcome."""
    action: str
    capability: object
    bound: dict
    outcome: Optional[object] = None


def compile_problem(reading, envs: list[dict], product: dict, initial: Mapping[tuple[str, str], object] | None = None,
                    capabilities: Iterable | None = None, batch: Optional[str] = None) -> Compiled:
    """The problem of making one unit of `product` (its type AAS environment) reach the goal of `reading` with the
    capabilities of `reading` (or those given). `envs`: the AAS environments of the line (one AAS each); `initial`:
    the state store's snapshot, (subject IRI, property IRI) -> value (an IRI for an object value, None for none), the
    unit's subject being `{unit}`; the unit's other variables start at their Knowledge's initial values. `batch`: the
    id of the AAS whose goal it is, where the reading has several."""
    goals = [g for g in reading.goals if batch in (None, g.aas)]
    if len(goals) != 1:
        raise Refused(f"{len(goals)} goals{'' if batch else ' and no batch named'}: the problem needs one")
    return _Compiler(reading, envs, product, dict(initial or {})).compile(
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


def requirement(product: dict, meaning: str, capability_meaning: Optional[str] = None) -> tuple:
    """The product's requirement with `meaning` (a number, or (min, max) for a range) and the idShort path of its
    element (from the submodel's idShort); the required capability with the capability's meaning first."""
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
                            found.append((0 if capability_meaning in _supplemental(marker) else 1, value, path))
    if not found:
        raise Refused(f"the product states no {meaning}")
    _, value, path = sorted(found, key=lambda f: f[0])[0]
    if value.get("modelType") == "Range":
        return (float(value["min"]), float(value["max"])), path
    return float(value["value"]), path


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
    return Step(action_instance.action.name, capability, bound, info.outcome)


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


class _Compiler:
    def __init__(self, reading, envs: list[dict], product: dict, initial: dict):
        from unified_planning import shortcuts as up
        self.up = up
        self.reading, self.envs, self.product, self.initial = reading, envs, product, initial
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

    # Types and objects
    def _type(self, name: str, parent: Optional[str] = None):
        if name not in self.types:
            father = self._type(parent) if parent else (None if name == THING else self._type(THING))
            self.types[name] = self.up.UserType(name, father)
        return self.types[name]

    def _aas_type(self, name: str):
        from aas_model.types import TYPES
        spec = TYPES.get(name)
        return self._type(name, spec.parent if spec and spec.parent else None) if spec else self._type(name)

    def _stands_for(self, iri: str):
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
        return requirement(self.product, meaning, capability_meaning)[0]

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
        return ops[term.op](f, value)

    def _effect(self, term, capability, subjects, action, olds):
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
        fluent, kind = self._fluent(term.property, term.operand)
        subject = subjects[term.subject.index]
        try:
            if kind == "object":
                value = self.nothing if term.op == "clear" else self._value(term.operand, capability, subjects, numeric=False)
                if term.op not in ("assign", "clear"):
                    raise Refused(f"{term.path}: {term.op} on an object value")
                old = olds[(term.property, term.subject.index)]   # the old value, a hidden parameter
                # the old value goes only when it is another: deleting and adding one atom would drop the add
                action.add_effect(fluent(subject, old), False, condition=up.Not(up.Equals(old, value)))
                action.add_effect(fluent(subject, value), True)
                return
            value = self._value(term.operand, capability, subjects, numeric=kind == "number") if term.op != "clear" else None
        except _RunTime as known_later:
            self._loss(capability, term.path, "output", "relaxed", f"{known_later}: the tree writes it after the call")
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
    def _action(self, capability) -> tuple[str, ActionInfo]:
        from modplan.execution import model as m
        up = self.up
        name = _name(f"{_local(capability.aas)}_{capability.path.split('/')[-1]}")
        params, subjects = [], {}
        for i, s in enumerate(capability.subjects):
            if isinstance(s, m.RuntimeSubject):
                params.append((i, _name(s.name).lower()))
        outcome = next((t.outcomes[0] for t in [*capability.start, *capability.end] if isinstance(t, m.OneOf)), None)
        effects = [t for t in [*capability.start, *capability.end] if not isinstance(t, m.OneOf)] + \
            list(outcome.effects if outcome else ())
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
        for term in [*capability.start, *capability.end]:
            if isinstance(term, m.OneOf):
                for other in term.outcomes[1:]:
                    self._loss(capability, f"{capability.path}#{other.id}", "oneOf", "determinised",
                               f"{other.id}: the tree switches on the outcome and replans")
                for effect in outcome.effects:
                    self._effect(effect, capability, subjects, action, olds)
            else:
                self._effect(term, capability, subjects, action, olds)
        for term in capability.post:
            self._loss(capability, term.path, "post", "relaxed", "the tree checks it after the call")
        self.problem.add_action(action)
        return name, ActionInfo(capability, tuple(params), outcome)

    def compile(self, capabilities: list, goal) -> Compiled:
        actions = dict(self._action(c) for c in capabilities)
        for term in goal.condition:
            self.problem.add_goal(self._condition(term, _GoalScope(goal), {0: self.unit}))
        self._released()
        unit = self._initial()
        return Compiled(self.problem, actions, dict(self.iris), self.losses, unit=unit)

    def _released(self):
        """A unit's plan ends with every resource it occupied released (D35: its claim lasts from Occupy to Release),
        whatever the product's goal says: no resource of the line is still `OccupiedBy` the unit."""
        if OCCUPIED_BY not in self.fluents:
            return
        fluent, _ = self.fluents[OCCUPIED_BY]
        for iri, obj in self.objects.items():
            if iri not in (NOTHING, UNIT_KEY) and self._env(iri) is not None:
                self.problem.add_goal(self.up.Not(fluent(obj, self.unit)))

    def _initial(self):
        up = self.up
        set_ = self.problem.set_initial_value
        values = {}
        for prop, k in self.knowledge.items():          # the unit's initial values, from its type's Knowledge
            if k.subject is None and k.initial is not None and prop in self.fluents:
                values[(UNIT_KEY, prop)] = k.initial.value
        values.update(self.initial)
        for prop, (fluent, kind) in self.fluents.items():
            if kind != "object":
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
            if kind == "object":
                target = self.nothing if value is None else (self.objects.get(value) or self._individual(value))
                set_(fluent(obj, target), True)
            elif value is not None:
                set_(fluent(obj), bool(value) if kind == "boolean" else float(value))
        unit = {p: v for (s, p), v in values.items() if s == UNIT_KEY and p in self.fluents}
        for prop, k in self.knowledge.items():          # and what it has from the start that no action plans on: a
            if k.subject is None and k.initial is not None:   # Call reads it from the store (the vial's RimHeight)
                unit.setdefault(prop, k.initial.value)
        return unit


def _flat(terms):
    from modplan.execution import model as m
    for term in terms:
        if isinstance(term, m.And):
            yield from _flat(term.terms)
        elif isinstance(term, m.Effect):
            yield term


class _RunTime(Exception):
    """An operand known only once the call has answered."""


class _GoalScope:
    """A goal read as a capability is: its AAS, subjects, no call (its Elements are of other AASs)."""
    def __init__(self, goal):
        self.aas, self.subjects, self.path, self.call, self.meaning = goal.aas, goal.subjects, goal.path, None, None


__all__ = ["ActionInfo", "Compiled", "Loss", "PDDL21_NUMERIC", "Refused", "Step", "UNIT", "UNIT_KEY",
           "compile_problem", "element_at", "planned_with", "requirement", "solve", "step_of"]
