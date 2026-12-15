"""The plan as bt-controller's behaviour tree (phase 6, plan 4.7 "Call compilation", 4.8): one tree for one unit, whose
IRI is the blackboard's `unit`. Every condition and effect is compiled to SPARQL over the state store
(`https://smartproductionlab.aau.dk/state`), naming its subjects `$name`, bound by the node's `bindings`.

The unit is admitted first: an `Update` writes the values the plan started the unit from (its type's Knowledge initial
values and what the snapshot gave of it, such as the shuttle holding it). Then per action of the plan:

    Predicate   Pre, one ASK
    Update      Start effects (asserted variables); AwaitQuery for observed or derived ones
    Skill       the capability, its subjects, the Call's hash, what the planner resolved, and the End effects of each
                outcome with their awaits (`outcomes`), which the call writes itself, so that a halt after the call is
                sent cannot lose what the device did (plan 4.14 step 7 (c)); under a ReactiveSequence with the
                Invariant's ASK, which the tree polls while the call runs
    Switch      on the outcome (a OneOf): the plan's outcome goes on; another, its effects written by the call, fails
                the unit (replanning is later)
    Predicate   Post

An effect on an observed or derived variable is not written (4.1): the tree waits until the store shows it (a derived
Location: the carrier's projected position within the place kind's `lab:placeTolerance` of the place's, D36). A value
only the call gives (an output: Filling's `FillWeight := Weight`) is written by the call from its answer, bound as the
Skill's results (`results="aNN_"`: `{aNN_Weight}`, `{aNN_invocation}`). Before the call there is none:
such an effect, or a `measured` one, is in `Tree.unwritten`.

Every asserted value is written with its provenance record (aas-model's execution model, section 13): in
`…/state/provenance`, `urn:dmp:state:<sha-256(subject, newline, property)>` with the subject, the property, the
writer and time the Update node binds (`$writer`, `$time`) and, after a call, the call as its source.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional, Sequence

from aas_model.constants import LAB

from modplan.execution import element_identity

from .problem import TASK_KEY, UNIT_KEY, Compiled, Refused, Step, element_at, requirement
from .skill import capability_reference, parameters, skill, subject as skill_subject

STATE = "https://smartproductionlab.aau.dk/state"
VOCABULARY = f"{STATE}/vocabulary"
PROVENANCE = f"{STATE}/provenance"
RECORD = "https://smartproductionlab.aau.dk/dmp/state#"
XSD = "http://www.w3.org/2001/XMLSchema#"
LOCATION, ABSOLUTE_X, ABSOLUTE_Y, PLACE_TOLERANCE = (f"{LAB}{n}" for n in ("Location", "AbsoluteX", "AbsoluteY", "placeTolerance"))
COMPARISONS = {"eq": "=", "neq": "!=", "lt": "<", "leq": "<=", "gt": ">", "geq": ">="}
OCCUPIED_BY = f"{LAB}OccupiedBy"
SERVES = f"{LAB}Serves"                          # task -> the unit it makes (D50)
REFUSED = "NotPermitted"       # the error a resource answers a claim with while another unit holds it (open question 24)
CLAIM_WAIT_MS = 900_000        # how long a unit waits for a resource another unit holds: a skill's longest run (PT15M)
CLAIM_RETRY_MS = 200           # the pause before a refused claim is made again


@dataclass
class Tree:
    xml: ET.Element                                     # <root BTCPP_format="4">
    unwritten: list[str] = field(default_factory=list)  # effects the tree cannot write yet (their paths)

    def text(self) -> str:
        ET.indent(self.xml)
        return ET.tostring(self.xml, encoding="unicode")


def iri(value: str) -> str:
    return f"<{value}>"


def literal(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return f'"{float(value)!r}"^^<{XSD}double>'
    if isinstance(value, str) and re.match(r"^[a-z][a-z0-9+.-]*:", value):
        return iri(value)
    return json.dumps(value)


def name_of(subject) -> str:
    """The SPARQL variable of a subject: its name, as the UP action's parameter."""
    return re.sub(r"[^A-Za-z0-9_]", "_", subject.name).strip("_").lower()


class _Scope:
    """One action's subjects: their variables, what they are bound to, and the state variables' kinds."""

    def __init__(self, compiler: "_TreeCompiler", step: Step, results: Optional[str] = None):
        self.c, self.step, self.capability = compiler, step, step.capability
        self.results = results                          # the Skill's blackboard prefix, once the call has answered
        self.used: dict[str, str] = {}                  # variable -> IRI or {key}
        self.n = 0

    def fresh(self, stem: str = "v") -> str:
        self.n += 1
        return f"?{stem}{self.n}"

    def var(self, index: int) -> str:
        from modplan.execution import model as m
        subject = self.capability.subjects[index]
        if isinstance(subject, m.RequirementSubject):
            raise Refused(f"{self.capability.path}: a requirement as a state subject")
        name = name_of(subject)
        self.used[name] = self.step.bound[index]
        return f"${name}"

    def bound(self, index: int) -> str:
        return self.step.bound[index]

    def bindings(self) -> str:
        return ";".join(f"{k}={v}" for k, v in sorted(self.used.items()))

    def value(self, operand, *, numeric: bool) -> str:
        """The SPARQL term of an operand."""
        from modplan.execution import model as m
        if isinstance(operand, m.Literal):
            return literal(operand.value)
        if isinstance(operand, m.SubjectRef):
            subject = self.capability.subjects[operand.index]
            if isinstance(subject, m.RequirementSubject):
                found = requirement(self.c.product, subject.meaning, self.capability.meaning, self.step.within)[0]
                if isinstance(found, tuple):
                    raise Refused(f"{self.capability.path}: a range as a value")
                return literal(found)
            return self.var(operand.index)
        if isinstance(operand, m.Element):
            identity = self.c.identity(operand.path, self.capability.aas)
            return iri(identity) if not numeric else literal(self.c.number(identity))
        if isinstance(operand, m.Parameter):
            call = self.capability.call
            source = next((i for i in (call.inputs if call else ()) if i.target == f"{operand.operation}/{operand.variable}"), None)
            if operand.output or source is None:
                if self.results is None:
                    raise _Output(operand.variable)
                name = "out_" + re.sub(r"[^A-Za-z0-9_]", "_", operand.variable).lower()
                self.used[name] = "{" + self.results + operand.variable + "}"
                return f"${name}"
            return self.value(source.operand, numeric=numeric)
        raise Refused(f"{self.capability.path}: {type(operand).__name__} in a query")

    def source(self) -> Optional[str]:
        """The provenance's source: the call, once it has answered."""
        if self.results is None:
            return None
        self.used["invocation"] = "{" + self.results + "invocation}"
        return "$invocation"

    def kind(self, index: int, prop: str) -> str:
        return self.c.kind(self.bound(index), prop)


class _Output(Exception):
    """A value the call answers."""


class _TreeCompiler:
    def __init__(self, compiled: Compiled, envs: Sequence[dict], product: dict, reading):
        self.compiled, self.envs, self.product, self.reading = compiled, list(envs), product, reading
        self.unwritten: list[str] = []

    # The model
    def env(self, aas: str) -> dict:
        return next(e for e in self.envs if e["assetAdministrationShells"][0]["id"] == aas)

    def identity(self, path: str, aas: str) -> str:
        if "#" in path:
            return path
        first, *rest = path.split("/")
        sm = next(s for s in self.env(aas)["submodels"] if s.get("idShort") == first)
        return element_identity(sm["id"], rest)

    def element(self, identity: str) -> dict:
        found = element_at(self.envs, identity)
        if found is None:
            raise Refused(f"no element {identity}")
        return found

    def number(self, identity: str) -> float:
        return float(self.element(identity)["value"])

    def place_kind(self, place: str) -> str:
        """A place's kind: the supplemental semanticId of its coordinate in the vocabulary."""
        element = self.element(place)
        kinds = [k["value"] for r in element.get("supplementalSemanticIds") or [] for k in r.get("keys", [])
                 if k["value"].startswith(LAB)]
        if not kinds:
            raise Refused(f"{place}: no place kind")
        return kinds[0]

    def kind(self, subject: str, prop: str) -> str:
        """observed, asserted or derived: the Knowledge of the subject's AAS, or of the unit's type."""
        for k in self.reading.knowledge:
            if k.property == prop and k.subject == subject:
                return k.kind
        if subject == UNIT_KEY:
            for k in self.reading.knowledge:
                if k.property == prop and k.subject is None:
                    return k.kind
        return "asserted"

    # Conditions
    def pattern(self, term, scope: _Scope) -> str:
        """The SPARQL group pattern of a condition term."""
        from modplan.execution import model as m
        if isinstance(term, m.And):
            return " ".join(self.pattern(t, scope) for t in term.terms)
        if isinstance(term, m.Or):
            return " UNION ".join("{ " + self.pattern(t, scope) + " }" for t in term.terms)
        if isinstance(term, m.Not):
            return "FILTER NOT EXISTS { " + self.pattern(term.term, scope) + " }"
        if isinstance(term, m.Fluent):
            return f"GRAPH <{STATE}> {{ {scope.var(term.subject.index)} <{term.property}> true }}"
        if not isinstance(term, m.Condition):
            raise Refused(f"{scope.capability.path}: {type(term).__name__} in a condition")
        if term.op == "unchanged":
            return ""
        s = scope.var(term.subject.index)
        if term.property == LOCATION and scope.kind(term.subject.index, LOCATION) == "derived":
            if term.op != "eq":
                raise Refused(f"{term.path}: {term.op} on a derived Location")
            return self.location(s, term.operand, scope)
        numeric = isinstance(term.operand, (m.Literal,)) and term.operand.type == "number" or \
            self.value_type(term.property) == "number"
        value = scope.value(term.operand, numeric=numeric)
        if numeric:
            v = scope.fresh()
            return f"GRAPH <{STATE}> {{ {s} <{term.property}> {v} }} FILTER({v} {COMPARISONS[term.op]} {value})"
        if term.op == "eq":
            return f"GRAPH <{STATE}> {{ {s} <{term.property}> {value} }}"
        if term.op == "neq":
            return f"FILTER NOT EXISTS {{ GRAPH <{STATE}> {{ {s} <{term.property}> {value} }} }}"
        raise Refused(f"{term.path}: {term.op} in a query")

    def value_type(self, prop: str) -> Optional[str]:
        return next((k.value_type for k in self.reading.knowledge if k.property == prop), None)

    def location(self, s: str, operand, scope: _Scope) -> str:
        """`s` is at the place: their projected positions within the place kind's tolerance (squared distances)."""
        from modplan.execution import model as m
        if isinstance(operand, m.SubjectRef):
            place_iri = scope.bound(operand.index)
            place = scope.var(operand.index)
        else:
            place_iri = self.identity(operand.path, scope.capability.aas)
            place = iri(place_iri)
        kind = self.place_kind(place_iri)
        x1, y1, x2, y2, t = (scope.fresh(n) for n in ("x", "y", "px", "py", "t"))
        return (f"GRAPH <{STATE}> {{ {s} <{ABSOLUTE_X}> {x1} ; <{ABSOLUTE_Y}> {y1} . "
                f"{place} <{ABSOLUTE_X}> {x2} ; <{ABSOLUTE_Y}> {y2} }} "
                f"GRAPH <{VOCABULARY}> {{ <{kind}> <{PLACE_TOLERANCE}> {t} }} "
                f"FILTER(({x1} - {x2}) * ({x1} - {x2}) + ({y1} - {y2}) * ({y1} - {y2}) <= {t} * {t})")

    def ask(self, terms, scope: _Scope) -> Optional[str]:
        body = " ".join(p for p in (self.pattern(t, scope) for t in terms) if p)
        return f"ASK {{ {body} }}" if body else None

    # Effects
    def effects(self, terms, scope: _Scope) -> tuple[Optional[str], list[str]]:
        """One update request for the asserted effects (an operation each, one transaction), and the ASK of each
        effect on an observed or derived variable, to await."""
        from modplan.execution import model as m
        operations, awaits = [], []
        flat = []

        def walk(ts):
            for t in ts:
                if isinstance(t, m.And):
                    walk(t.terms)
                elif isinstance(t, m.Effect):
                    flat.append(t)
                else:
                    raise Refused(f"{scope.capability.path}: {type(t).__name__} as an effect")
        walk(terms)
        for e in flat:
            if e.op == "measured":
                self.skip(e.path)
                continue
            s = scope.var(e.subject.index)
            p = f"<{e.property}>"
            kind = scope.kind(e.subject.index, e.property)
            try:
                if kind == "observed" and e.op == "clear":
                    awaits.append(self.cleared(e, scope))
                    continue
                if kind in ("observed", "derived"):
                    if e.op != "assign":
                        raise Refused(f"{e.path}: {e.op} on an {kind} variable")
                    condition = m.Condition(e.path, e.fluent, "eq", e.operand)
                    awaits.append(self.ask([condition], scope))
                    continue
                numeric = self.value_type(e.property) == "number"
                if e.op == "clear":
                    operations.append(write(s, p, None, scope))
                elif e.op == "assign":
                    operations.append(write(s, p, scope.value(e.operand, numeric=numeric), scope))
                elif e.op in ("increase", "decrease"):
                    operations.append(write(s, p, (("+" if e.op == "increase" else "-"), scope.value(e.operand, numeric=True)), scope))
                else:
                    raise Refused(f"{e.path}: {e.op}")
            except _Output:
                self.skip(e.path)
        return (" ;\n".join(operations) if operations else None), awaits

    def cleared(self, effect, scope: _Scope) -> str:
        """The ASK a clear of an observed variable is awaited with: the store no longer shows the value Pre required of
        it (Releasing: the module no longer serves this unit, though another may already have taken it), or, without
        one, shows none."""
        from modplan.execution import model as m
        s, p = scope.var(effect.subject.index), f"<{effect.property}>"
        required = next((t for t in _flat_conditions(scope.capability.pre) if isinstance(t, m.Condition)
                         and t.op == "eq" and t.property == effect.property
                         and t.subject.index == effect.subject.index), None)
        value = scope.value(required.operand, numeric=False) if required is not None else scope.fresh()
        return f"ASK {{ FILTER NOT EXISTS {{ GRAPH <{STATE}> {{ {s} {p} {value} }} }} }}"

    def skip(self, path: str) -> None:
        if path not in self.unwritten:
            self.unwritten.append(path)

    # Nodes
    def node(self, tag: str, scope: Optional[_Scope] = None, **attrib) -> ET.Element:
        if scope is not None and scope.used:
            attrib["bindings"] = scope.bindings()
        return ET.Element(tag, {k: v for k, v in attrib.items() if v is not None})

    def apply(self, parent: ET.Element, terms, step: Step, label: str, results: Optional[str] = None) -> None:
        scope = _Scope(self, step, results)
        update, awaits = self.effects(terms, scope)
        if update:
            parent.append(self.node("Update", scope, name=label, update=update))
        for query in awaits:
            parent.append(self.node("AwaitQuery", scope, name=f"{label} shown", query=query))

    def ending(self, terms, step: Step, results: str) -> dict:
        """An outcome's End effects for the call to write (bt-controller's Skill `outcomes`): its update, the ASKs it
        awaits, and their bindings, the answer's outputs among them (`{aNN_Weight}`). Written by the call, so that a
        halt after the call is sent cannot lose what the device did."""
        scope = _Scope(self, step, results)
        update, awaits = self.effects(terms, scope)
        found: dict = {}
        if update:
            found["update"] = update
        if awaits:
            found["awaits"] = awaits
        if scope.used:
            found["bindings"] = scope.bindings()
        return found

    def skill(self, step: Step, name: str, results: str) -> ET.Element:
        from modplan.execution import model as m
        capability = step.capability
        subjects = []
        for i, s in enumerate(capability.subjects):
            if isinstance(s, m.RequirementSubject):
                _, path = requirement(self.product, s.meaning, capability.meaning, step.within)
                subjects.append(skill_subject(id=s.meaning, element=capability_reference(self.product, path)))
            elif step.bound.get(i) == UNIT_KEY:
                subjects.append(skill_subject(key="unit"))
            elif step.bound.get(i) == TASK_KEY:                 # the occupant: the instance's task (D50)
                subjects.append(skill_subject(key="task"))
            else:
                subjects.append(skill_subject(id=step.bound[i]))
        # Bound for what the planner resolves: the resources the action runs on, and the unit as its product states it (a
        # constant of the product, as the vial's rim in Filling's InsertPosition, 12-15).
        product = self.product["assetAdministrationShells"][0]["id"]
        resolved = parameters(capability, self.envs, {i: product if v == UNIT_KEY else v for i, v in step.bound.items()
                                                      if v != TASK_KEY})
        node = skill(self.env(capability.aas), capability.path, subjects, resolved, name=name)
        node.set("results", results)
        return node

    def action(self, step: Step, index: int) -> ET.Element:
        from modplan.execution import model as m
        capability = step.capability
        label = f"{index:02d} {step.action}"
        seq = ET.Element("Sequence", {"name": label})
        scope = _Scope(self, step)
        pre = self.ask(capability.pre, scope)
        if pre:
            seq.append(self.node("Predicate", scope, name="Pre", query=pre, check="Pre"))
        if capability.start:
            self.apply(seq, capability.start, step, "Start")
        results = f"a{index:02d}_"
        node = self.skill(step, f"{step.action} call", results)
        end = [t for t in capability.end if not isinstance(t, m.OneOf)]
        oneof = next((t for t in capability.end if isinstance(t, m.OneOf)), None)
        endings = ({"": self.ending(end, step, results)} if oneof is None else
                   {o.id: self.ending([*end, *o.effects], step, results) for o in oneof.outcomes})
        node.set("outcomes", json.dumps(endings, separators=(",", ":")))
        claimed = self.claimed(step)
        if claimed is not None:
            node = self.claim(node, step, claimed)
        if capability.invariant:
            scope = _Scope(self, step)
            invariant = self.ask(capability.invariant, scope)
            if invariant:
                watch = ET.SubElement(seq, "ReactiveSequence", {"name": "While the call runs"})
                watch.append(self.node("Predicate", scope, name="Invariant", query=invariant, check="Invariant"))
                watch.append(node)
                node = None
        if node is not None:
            seq.append(node)
        if oneof is not None:
            # the call has written its outcome's End effects; the tree only follows the plan's outcome
            cases = {f"case_{i + 1}": o.id for i, o in enumerate(oneof.outcomes)}
            switch = ET.SubElement(seq, f"Switch{len(oneof.outcomes)}", {"variable": "{outcome}", **cases})
            for o in oneof.outcomes:
                if step.outcome is None or o.id != step.outcome.id:
                    ET.SubElement(switch, "AlwaysFailure", {"name": f"{o.id}: not planned, replan"})
                else:
                    ET.SubElement(switch, "AlwaysSuccess", {"name": f"{o.id}: planned"})
            ET.SubElement(switch, "AlwaysFailure", {"name": "an outcome the capability does not declare"})
        if capability.post:
            scope = _Scope(self, step)
            post = self.ask(capability.post, scope)
            if post:
                seq.append(self.node("Predicate", scope, name="Post", query=post, check="Post"))
        for node in seq.iter():                         # BT.CPP keys a node by its tree and name, not its parents: the
            if node is not seq and node.get("name"):    # step's number keeps the Pre, End shown, ... of each step apart
                node.set("name", f"{index:02d} {node.get('name')}")
        # the step as one span of the unit's trace (bt-controller's Step, plan D48): its node, capability and resource
        traced = ET.Element("Step", {"name": f"{label} step", "node": label,
                                     "capability": capability.path.rstrip("/").split("/")[-1],
                                     "resource": capability.aas})
        traced.append(seq)
        return traced

    def claimed(self, step: Step) -> Optional[int]:
        """The subject a capability claims for the unit's task: its End makes the subject `OccupiedBy` the task (D50),
        observed (the resource reports whom it serves). Several units of a batch run at once, each planned as if alone, so the
        resource may be another's when the step comes."""
        from modplan.execution import model as m
        for term in _flat_effects(step.capability.end):
            if (term.property == OCCUPIED_BY and term.op == "assign" and isinstance(term.operand, m.SubjectRef)
                    and step.bound.get(term.operand.index) == TASK_KEY
                    and self.kind(step.bound.get(term.subject.index), OCCUPIED_BY) == "observed"):
                return term.subject.index
        return None

    def claim(self, call: ET.Element, step: Step, subject: int) -> ET.Element:
        """The call of a claiming step, made once no other unit holds the resource; called again when the resource
        refuses it (`NotPermitted`: another unit took it first), any other failure fails the unit (open question 24)."""
        scope = _Scope(self, step)
        r, u = scope.var(subject), scope.var(self.task_subject(step))
        free = (f"ASK {{ FILTER NOT EXISTS {{ GRAPH <{STATE}> {{ {r} <{OCCUPIED_BY}> ?other }} "
                f"FILTER(?other != {u}) }} }}")
        seq = ET.Element("Sequence", {"name": "Claim"})
        ET.SubElement(seq, "Script", {"name": "Claim begins", "code": "claim_failed:=false"})
        retry = ET.SubElement(seq, "RetryUntilSuccessful", {"name": "Until the resource takes the unit",
                                                             "num_attempts": "-1"})
        attempt = ET.SubElement(retry, "Fallback", {"name": "Claim attempt"})
        call_seq = ET.SubElement(attempt, "Sequence", {"name": "Claim when free"})
        ET.SubElement(call_seq, "Script", {"name": "Claim clears the error", "code": "error:=''"})
        call_seq.append(self.node("AwaitQuery", scope, name="Free of other units", query=free,
                                  timeout_ms=str(CLAIM_WAIT_MS), phase="cond-wait", check="Pre"))
        call_seq.append(call)
        failed = ET.SubElement(attempt, "Sequence", {"name": "Claim failed otherwise"})
        ET.SubElement(failed, "ScriptCondition", {"name": "Not a refusal", "code": f"error != '{REFUSED}'"})
        ET.SubElement(failed, "Script", {"name": "Claim gives up", "code": "claim_failed:=true"})
        # Refused: the store does not show the other unit's claim yet (the DMP projects it a moment later); again soon
        pause = ET.SubElement(attempt, "Sequence", {"name": "Claim refused"})
        ET.SubElement(pause, "Sleep", {"name": "Claim pauses", "msec": str(CLAIM_RETRY_MS)})
        ET.SubElement(pause, "AlwaysFailure", {"name": "Claim again"})
        ET.SubElement(seq, "ScriptCondition", {"name": "Claimed", "code": "claim_failed == false"})
        return seq

    @staticmethod
    def task_subject(step: Step) -> int:
        return next(i for i, v in step.bound.items() if v == TASK_KEY)

    def admit(self) -> ET.Element:
        """The unit's initial values, and the task that makes it (D50): `Serves(task) = unit`, so that whoever reads the
        task from a resource's `OccupiedBy` finds its unit."""
        scope = _Scope(self, Step("admit", None, {}))
        update = " ;\n".join([write("$task", f"<{SERVES}>", "$unit", scope)] +
                              [write("$unit", f"<{p}>", literal(v), scope)
                               for p, v in sorted(self.compiled.unit.items()) if v is not None])
        return ET.Element("Update", {"name": "Admit the unit", "update": update,
                                     "bindings": f"unit={UNIT_KEY};task={TASK_KEY}"})


def _flat_conditions(terms):
    from modplan.execution import model as m
    for t in terms:
        if isinstance(t, m.And):
            yield from _flat_conditions(t.terms)
        else:
            yield t


def _flat_effects(terms):
    from modplan.execution import model as m
    for t in terms:
        if isinstance(t, m.And):
            yield from _flat_effects(t.terms)
        elif isinstance(t, m.OneOf):
            for o in t.outcomes:
                yield from _flat_effects(o.effects)
        elif isinstance(t, m.Effect):
            yield t


def write(s: str, p: str, value, scope: _Scope) -> str:
    """One update operation that sets the variable (subject `s`, property `p`, SPARQL terms) and replaces its
    provenance record: `value` a term, None to clear it, or (sign, term) to add to the value it has (none: unchanged,
    as unknown plus anything is unknown)."""
    old, new, record, rp, ro = (scope.fresh(n) for n in ("old", "new", "record", "rp", "ro"))
    g, pg = f"<{STATE}>", f"<{PROVENANCE}>"
    source = scope.source()
    fields = f"{record} <{RECORD}subject> {s} ; <{RECORD}property> {p} ; <{RECORD}writer> $writer ; <{RECORD}time> $time" + \
        (f" ; <{RECORD}source> {source}" if source else "")
    where_old = f"GRAPH {g} {{ {s} {p} {old} }}"
    if isinstance(value, tuple):
        sign, term = value
        inserted, where = new, f"{where_old} BIND({old} {sign} {term} AS {new})"
    else:
        inserted, where = value, f"OPTIONAL {{ {where_old} }}"
    insert = (f"GRAPH {g} {{ {s} {p} {inserted} }} " if inserted is not None else "") + f"GRAPH {pg} {{ {fields} }}"
    return (f"DELETE {{ GRAPH {g} {{ {s} {p} {old} }} GRAPH {pg} {{ {record} {rp} {ro} }} }} INSERT {{ {insert} }} "
            f"WHERE {{ {where} BIND(IRI(CONCAT(\"urn:dmp:state:\", SHA256(CONCAT(STR({s}), \"\\n\", STR({p}))))) AS {record}) "
            f"OPTIONAL {{ GRAPH {pg} {{ {record} {rp} {ro} }} }} }}")


def tree(compiled: Compiled, plan: Sequence[Step], envs: Sequence[dict], product: dict, reading,
         name: str = "Unit") -> Tree:
    """The behaviour tree of `plan` for one unit of `product` (its type AAS environment); `reading` is the one
    `compiled` was made from (its Knowledge says which variables are observed or derived)."""
    compiler = _TreeCompiler(compiled, envs, product, reading)
    root = ET.Element("root", {"BTCPP_format": "4", "main_tree_to_execute": name})
    seq = ET.SubElement(ET.SubElement(root, "BehaviorTree", {"ID": name}), "Sequence", {"name": "One unit"})
    seq.append(compiler.admit())
    for i, step in enumerate(plan):
        seq.append(compiler.action(step, i))
    return Tree(root, compiler.unwritten)


__all__ = ["PROVENANCE", "STATE", "Tree", "VOCABULARY", "literal", "tree", "write"]
