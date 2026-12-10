"""The plan as a process graph (execution plan 4.14 step 6; D41): what the controller and the agents read from the Process
AAS in place of the Policy's tree. A sequential plan is deordered into the partial order its causal links need (unified
planning's conversion), the steps that occupy and release a resource are left out (the claim pass places their scopes,
D45), each other step becomes a leaf bound to the resource the plan chose, with the subjects it chose and the inputs the
planner resolved (17.5), and an outcome the plan assumed guards the edges after its step. Then the claim pass places the
scopes and the writer puts the graph into the Process AAS.

    exported = export(compiled, plan, envs, reading, process, holder=shuttle)
    exported.environment          # the Process AAS with its ProcessStructure and Bindings
    exported.graph, exported.findings

Not yet: FOND policies (their outcomes as guarded edges, loops as Repeat/Until), leaves grouped under the Bill of
Process step they refine, and open bindings (the scheduler's, step 8). ``tree.py`` stays for comparison until the
controller runs the graph (step 7).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

from aas_model.constants import LAB

from .problem import UNIT_KEY, Compiled, Refused, Step, step_of
from .skill import parameters

OCCUPYING, RELEASING = f"{LAB}Occupying", f"{LAB}Releasing"
STRUCTURE = "ProcessStructure"


@dataclass
class Exported:
    graph: object                                       # modplan.execution.graph.Graph, its scopes placed
    environment: dict                                   # the Process AAS with the graph written
    findings: tuple = ()                                # the warnings of the claim pass and the bound checks
    steps: dict = field(default_factory=dict)           # leaf path -> the plan's Step


def solve_plan(compiled: Compiled, engine: str = "enhsp"):
    """The engine's plan for ``compiled`` as unified planning gives it (a SequentialPlan)."""
    from unified_planning.shortcuts import OneshotPlanner, get_environment
    from unified_planning.engines import PlanGenerationResultStatus as Status
    get_environment().credits_stream = None
    with OneshotPlanner(name=engine) as planner:
        result = planner.solve(compiled.problem)
    if result.status not in (Status.SOLVED_SATISFICING, Status.SOLVED_OPTIMALLY):
        raise ValueError(f"{engine}: no plan ({result.status.name})")
    return result.plan


def deorder(compiled: Compiled, plan) -> tuple[list[Step], set[tuple[int, int]]]:
    """The plan's steps and the order their causal links and threats need: (i, j), step i before step j (transitive)."""
    from unified_planning.plans import PlanKind
    actions = list(plan.actions)
    partial = plan.convert_to(PlanKind.PARTIAL_ORDER_PLAN, compiled.problem)
    index = {id(a): i for i, a in enumerate(actions)}
    after = {i: {index[id(b)] for b in partial.get_adjacency_list.get(a, [])} for i, a in enumerate(actions)}
    before: set[tuple[int, int]] = set()
    for i in range(len(actions)):
        stack, seen = list(after[i]), set()
        while stack:
            j = stack.pop()
            if j not in seen:
                seen.add(j)
                stack.extend(after[j])
        before |= {(i, j) for j in seen}
    return [step_of(compiled, a) for a in actions], before


def export(compiled: Compiled, plan, envs: Sequence[dict], reading, process: dict, holder: Optional[str] = None) -> Exported:
    """The plan (unified planning's SequentialPlan, ``solve_plan``) as the Process AAS ``process``'s graph. ``envs``: the line's
    AAS environments; ``reading``: their reading; ``holder``: the AAS holding the unit when it starts (the shuttle it was
    admitted on), else the unit's initial HeldBy. Refused where the graph breaks an error rule of section 17 (a claim that
    crosses another, a guard no outcome of the bound capability has)."""
    from modplan.execution import check_bound, place_claims
    from modplan.execution.write import write_graph
    steps, before = deorder(compiled, plan)
    graph, leaves = _graph(steps, before, list(envs), process)
    if holder is None:
        holder = compiled.unit.get(f"{LAB}HeldBy")
    claimed = place_claims(graph, reading, holder=holder)
    origin = {path: (graph.root if path == graph.root and _has_structure(process, graph.submodel) else None)
              for path in claimed.graph.nodes}
    written = write_graph(claimed.graph, process, origin)
    paths = {claimed.origin.get(p): p for p in claimed.graph.nodes}
    findings = tuple(sorted({*claimed.findings, *check_bound(claimed.graph, reading)}, key=lambda f: (f.path, f.code)))
    errors = [f"{f.code} {f.path}" for f in findings if f.severity == "error"]
    if errors:
        raise Refused(f"the plan's graph breaks the rules of section 17: {', '.join(errors)}")
    return Exported(claimed.graph, written, findings, {paths[p]: s for p, s in leaves.items() if p in paths})


def _has_structure(process: dict, submodel: str) -> bool:
    return any(s.get("id") == submodel for s in process.get("submodels", []))


def _graph(steps: list[Step], before: set, envs: list[dict], process: dict):
    from modplan.execution.graph import Binding, Edge, Graph, Node
    shell = process["assetAdministrationShells"][0]
    existing = next((s for s in process.get("submodels", []) if s.get("idShort") == STRUCTURE), None)
    submodel = existing["id"] if existing else f"{shell['id']}/submodels/{STRUCTURE}"
    root = f"{STRUCTURE}/EntryNode"
    kept = [i for i, s in enumerate(steps) if s.capability.meaning not in (OCCUPYING, RELEASING)]
    names, leaves = {}, {}
    for i in kept:
        base = re.sub(r"[^A-Za-z0-9_]", "_", steps[i].capability.path.rsplit("/", 1)[-1])
        name, n = base, 2
        while name in names.values():
            name, n = f"{base}_{n}", n + 1
        names[i] = name
    nodes = {}
    for i in kept:
        path = f"{root}/{names[i]}"
        step = steps[i]
        leaves[path] = step
        nodes[path] = Node(path, capability=step.capability.meaning,
                           binding=Binding(resource=step.capability.aas, subjects=_subjects(step, envs),
                                           inputs=_inputs(step, envs)))
    # The order among the kept steps: what was before through a left-out step stays before.
    order = {(i, j) for i, j in before if i in names and j in names}
    # A step whose outcome the plan assumed guards the edges after it. A node runs when one edge into it holds (17.2), so
    # a step beside it could lead past the guard: each is ordered as the plan ran it, before or after the guarded step.
    guards = {i: steps[i].outcome.meaning for i in kept if steps[i].outcome is not None}
    for g in sorted(guards):
        for p in kept:
            if p != g and (p, g) not in order and (g, p) not in order:
                order.add((p, g) if p < g else (g, p))
        order = _closed(order)
    direct = sorted((i, j) for i, j in order if not any((i, k) in order and (k, j) in order for k in names))
    taken = set(names.values())
    edges = []
    for i, j in direct:
        name, n = f"{names[i]}_{names[j]}", 2
        while name in taken:
            name, n = f"{names[i]}_{names[j]}_{n}", n + 1
        taken.add(name)
        guard = guards.get(i)
        edges.append(Edge(f"{root}/{name}", f"{root}/{names[i]}", f"{root}/{names[j]}",
                          outcome=guard, leaf=f"{root}/{names[i]}" if guard else None))
    nodes[root] = Node(root, tuple(sorted(nodes)), tuple(edges))
    return Graph(shell["id"], submodel, root, nodes), leaves


def _closed(order: set) -> set:
    """The transitive closure of an order given as pairs."""
    closed = set(order)
    while True:
        more = {(a, d) for a, b in closed for c, d in closed if b == c} - closed
        if not more:
            return closed
        closed |= more


def _subjects(step: Step, envs: list[dict]) -> tuple:
    """What the step's run-time subjects are bound to, but the unit: (index, reference keys)."""
    from modplan.execution.model import RuntimeSubject
    found = []
    for i, subject in enumerate(step.capability.subjects):
        value = step.bound.get(i)
        if not isinstance(subject, RuntimeSubject) or value is None or value == UNIT_KEY:
            continue
        found.append((i, _keys(value, envs)))
    return tuple(found)


def _inputs(step: Step, envs: list[dict]) -> tuple:
    """The inputs the planner resolved of the step's Call (D40), each with a reference to the Operation's variable."""
    from modplan.execution.graph import Input
    resolved = parameters(step.capability, envs, step.bound)
    if not resolved:
        return ()
    env = _env(envs, step.capability.aas)
    found = []
    for item in step.capability.call.inputs:
        if item.variable not in resolved:
            continue
        if not item.target:
            raise Refused(f"{step.capability.path}: the planner resolved {item.variable}, which names no input")
        first, *rest = item.target.split("/")
        submodel = next((s for s in env.get("submodels", []) if s.get("idShort") == first), None)
        if submodel is None:
            raise Refused(f"{step.capability.path}: no submodel {first} for the input {item.variable}")
        found.append(Input(item.variable, _walk(submodel, rest), _text(resolved[item.variable], _element(submodel, rest))))
    return tuple(found)


INTEGERS = {"xs:int", "xs:integer", "xs:long", "xs:short", "xs:byte", "xs:unsignedInt", "xs:unsignedLong",
            "xs:unsignedShort", "xs:unsignedByte", "xs:nonNegativeInteger", "xs:positiveInteger"}


def _text(value: float, variable: dict) -> str:
    """A resolved value as the input's type writes it."""
    if variable.get("valueType") in INTEGERS:
        if float(value) != int(value):
            raise Refused(f"{variable.get('idShort')}: {value} for an integer input")
        return str(int(value))
    return repr(float(value))


def _element(submodel: dict, parts: Sequence[str]) -> dict:
    node = submodel
    for part in parts:
        children = _children(node)
        node = children[int(part)] if part.isdigit() else next(c for c in children if c.get("idShort") == part)
    return node


def _env(envs: list[dict], aas: str) -> dict:
    found = next((e for e in envs if e["assetAdministrationShells"][0]["id"] == aas), None)
    if found is None:
        raise Refused(f"no AAS {aas} among the line's")
    return found


def _keys(value: str, envs: list[dict]) -> tuple:
    """A reference to what a subject is bound to: an AAS by its id, an element by its identity (``<submodel>#<path>``)."""
    if "#" not in value:
        return (("AssetAdministrationShell", value),)
    from modplan.execution import split_identity
    held, parts = split_identity(value)
    for env in envs:
        submodel = next((s for s in env.get("submodels", []) if s.get("id") == held), None)
        if submodel is not None:
            return _walk(submodel, parts)
    raise Refused(f"no element {value} among the line's")


def _children(node: dict) -> list[dict]:
    """An element's children, an Operation's variables included."""
    if node.get("modelType") == "Operation":
        return [v["value"] for k in ("inputVariables", "outputVariables", "inoutputVariables") for v in node.get(k) or []]
    held = node.get("submodelElements") or node.get("statements") or node.get("value")
    return [c for c in held if isinstance(c, dict)] if isinstance(held, list) else []


def _walk(submodel: dict, parts: Sequence[str]) -> tuple:
    """The keys of a model reference to the element at ``parts`` (idShorts, or an index into a list) of ``submodel``."""
    keys, node = [("Submodel", submodel["id"])], submodel
    for part in parts:
        children = _children(node)
        node = (children[int(part)] if part.isdigit() and int(part) < len(children)
                else next((c for c in children if c.get("idShort") == part), None))
        if node is None:
            raise Refused(f"no element {part} in {submodel['id']} at {'/'.join(parts)}")
        keys.append((node["modelType"], part))
    return tuple(keys)


__all__ = ["Exported", "deorder", "export", "solve_plan"]
