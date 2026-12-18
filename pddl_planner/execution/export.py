"""The plan as a process graph (execution plan 4.14 step 6; D41): what the controller and the agents read from the Process
AAS in place of the Policy's tree. A sequential plan is deordered into the partial order its causal links need (unified
planning's conversion); each step becomes a leaf bound to the resource the plan chose, occupying and releasing included
(17.4), with the subjects it chose and the inputs the planner resolved (17.5), and an outcome the plan assumed guards the
edges after its step. The writer puts the graph into the Process AAS.

    exported = export(compiled, plan, envs, reading, process)
    exported.environment          # the Process AAS with its ProcessStructure and Bindings
    exported.graph, exported.findings

A FOND policy (``export_policy``, step 6d) is followed from the initial state as PR2's own validator runs it (the first
rule whose condition holds and no forbidden state-action pair excludes), every outcome of a step branching into its own
successor state: each outcome a guarded edge, a state reached on two paths a join (a node runs when one edge into it
holds, 17.2). Between branching steps the chain of steps is deordered as a sequential plan is (its causal links and
threats; unified planning's conversion reads no outcome, so a chain that branches or leads on has its steps before its
last, and only the guarded edges lead past a branching step). The goal actions
of a disjunctive goal (``GOAL_ACTION``) are passed through.

The graph is flat (D54): every step a process of Processes, beside the others. Where the Process AAS has a process per step
of the product (aas-model's ``process_from_product``, plan D52), the step's process is carried over by the process that
carries the step out (its Refines and display name kept), and the others are the line's (moves, loads, Occupying and
Releasing); a step no action carries out is refused. Every graph is replayed on the problem before it is written
(``replay``, D52 (4)): every order it leaves open, every outcome, to the goal.

Not yet: loops (a policy that returns to a state is refused; groups, D54), and open bindings (the scheduler's, step 8).
``tree.py`` stays for comparison until the controller runs the graph (step 7).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Sequence

from aas_model.constants import LAB

from .problem import GOAL_ACTION, TASK_KEY, UNIT_KEY, Compiled, Refused, Step, step_of
from .skill import parameters

OCCUPYING, RELEASING, TRANSPORTING = f"{LAB}Occupying", f"{LAB}Releasing", f"{LAB}Transporting"     # named after their resource too: one per resource
STRUCTURE = "ProcessStructure"


@dataclass
class Exported:
    graph: object                                       # modplan.execution.graph.Graph
    environment: dict                                   # the Process AAS with the graph written
    findings: tuple = ()                                # the warnings of the reader and the bound checks
    steps: dict = field(default_factory=dict)           # process path -> the plan's Step
    replayed: int = 0                                   # the configurations the replay went through (D52 (4))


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


def held_briefly(compiled: Compiled, plan):
    """The plan with every resource held as briefly as the plan allows (D58): each Releasing moved back to right after
    the last step that needs the resource, each Occupying forward to right before the first. A cheapest plan leaves them
    anywhere (a release costs as much at the end), but the graph orders every step before or after a guarded one as the
    plan ran it, so a late release would hold a station past the unit's later steps, and the scheduler with it. A step
    is moved by swapping it with its neighbour while the plan stays valid (a release never passes a step whose
    precondition is the occupancy), each move kept only if the whole plan still reaches the goal. A station's place is
    its own while it is held (17 Dec, three shuttles on the table): an Occupying stays before the move into one of the
    resource's places, a Releasing after the move out of it, so no two shuttles head for one point."""
    from unified_planning.plans import SequentialPlan
    from unified_planning.shortcuts import SequentialSimulator
    problem = compiled.problem
    actions = list(plan.actions)
    meaning = lambda a: getattr(compiled.actions.get(a.action.name) and compiled.actions[a.action.name].capability, "meaning", None)

    def resource(a) -> Optional[str]:
        """The resource an Occupying or Releasing is of: its fixed subject that is an AAS (no element)."""
        from modplan.execution import model as m
        info = compiled.actions.get(a.action.name)
        return next((s.target for s in getattr(info.capability, "subjects", ()) if isinstance(s, m.FixedSubject)
                     and "#" not in s.target), None) if info is not None else None

    def touches(a, aas: Optional[str]) -> bool:
        """Whether ``a`` is a move from or to a place of ``aas`` (a parameter that is one of its elements)."""
        if aas is None or meaning(a) not in (TRANSPORTING,):
            return False
        return any(compiled.objects.get(str(p.object()) if p.is_object_exp() else "", "").startswith(aas + "/")
                   for p in a.actual_parameters)

    def valid(sequence) -> bool:
        with SequentialSimulator(problem) as simulator:
            state = simulator.get_initial_state()
            for a in sequence:
                if not simulator.is_applicable(state, a):
                    return False
                state = simulator.apply(state, a)
            return simulator.is_goal(state)

    def bubble(i: int, step: int) -> None:
        held = resource(actions[i])
        while 0 <= i + step < len(actions) and not touches(actions[i + step], held):
            trial = list(actions)
            trial[i], trial[i + step] = trial[i + step], trial[i]
            if not valid(trial):
                return
            actions[:] = trial
            i += step

    for a in [a for a in actions if meaning(a) == RELEASING]:
        bubble(actions.index(a), -1)
    for a in reversed([a for a in actions if meaning(a) == OCCUPYING]):
        bubble(actions.index(a), +1)
    # An Occupying the plan ran after the move into its resource's place: moved to right before that move, where the
    # plan stays valid (an Occupying that hands the unit over needs the shuttle there, and stays).
    for a in [a for a in actions if meaning(a) == OCCUPYING]:
        i, held = actions.index(a), resource(a)
        into = next((j for j in range(i - 1, -1, -1) if touches(actions[j], held)), None)
        if into is not None:
            trial = actions[:into] + [a] + [x for x in actions[into:] if x is not a]
            if valid(trial):
                actions[:] = trial
    return SequentialPlan(actions, problem.environment)


@dataclass
class Segment:
    """A plan of the unit (D58): the cheapest from the start, or a continuation of another segment after one of its
    guarded steps ended with an outcome the plan did not assume. ``prefix``: the action instances from the unit's start
    to where this segment starts (the parents' up to and including their guarded steps); ``assume``: the outcomes the
    problem it is planned in is determinised to (OneOf path -> outcome id)."""
    compiled: Compiled
    plan: object
    parent: Optional[int] = None
    guard: Optional[int] = None                         # the guarded step's index in the parent's plan
    outcome: Optional[object] = None                    # the Outcome it continues after
    assume: dict = field(default_factory=dict)
    prefix: list = field(default_factory=list)


def plan_branches(compile_with, engine: str = "enhsp-opt", depth: int = 3) -> list[Segment]:
    """The unit's cheapest plan and, for each step of it whose capability has a OneOf, the cheapest continuation after
    each outcome the plan did not assume, to the same goal (a fill out of tolerance: the unit rejected), recursively to
    ``depth``; every plan held briefly (``held_briefly``). ``compile_with(assume)``: the line's problem compiled with
    those outcomes assumed (``compile_problem(..., assume=assume)``). What a sequential planner gives a FOND one's
    branches with: the expected path first, each other outcome planned where it may happen (D58)."""
    from modplan.execution import model as m
    from unified_planning.plans import ActionInstance
    from unified_planning.engines.sequential_simulator import UPSequentialSimulator
    from .problem import cheapest

    def solved(compiled):
        return held_briefly(compiled, solve_plan(cheapest(compiled), engine))

    root = compile_with({})
    segments, queue = [Segment(root, solved(root))], [(0, depth)]
    while queue:
        k, left = queue.pop(0)
        segment = segments[k]
        if left == 0:
            continue
        actions = list(segment.plan.actions)
        for i, a in enumerate(actions):
            info = segment.compiled.actions[a.action.name]
            oneofs = [t for t in [*info.capability.start, *info.capability.end] if isinstance(t, m.OneOf)]
            if info.outcome is None or not oneofs:
                continue
            if len(oneofs) > 1:
                raise Refused(f"{info.capability.path}: several OneOfs; their continuations are not yet planned")
            for outcome in (o for o in oneofs[0].outcomes if o.id != info.outcome.id):
                assume = {**segment.assume, oneofs[0].path: outcome.id}
                compiled = compile_with(assume)
                problem, prefix = compiled.problem, [*segment.prefix, *actions[:i + 1]]
                simulator = UPSequentialSimulator(problem)
                state = simulator.get_initial_state()
                for done in prefix:
                    again = ActionInstance(problem.action(done.action.name),
                                           [problem.object(str(p.object())) if p.is_object_exp() else p for p in done.actual_parameters])
                    if not simulator.is_applicable(state, again):
                        raise Refused(f"{again}: the plan before {outcome.id} does not replay where it is assumed")
                    state = simulator.apply(state, again)
                if simulator.is_goal(state):
                    continue                            # nothing left to do after it
                for fluent in list(problem.initial_values):
                    problem.set_initial_value(fluent, state.get_value(fluent))
                segments.append(Segment(compiled, solved(compiled), k, i, outcome, assume, prefix))
                queue.append((len(segments) - 1, left - 1))
    return segments


def export_branches(segments: list[Segment], envs: Sequence[dict], reading, process: dict) -> Exported:
    """The segments (``plan_branches``) as the Process AAS ``process``'s one graph: each deordered as ``export`` does,
    a continuation's first steps after its guarded step, the edges guarded by the outcome it continues after. The graph
    is replayed on the first segment's problem, which follows the assumed outcomes (the continuations are skipped)."""
    steps, instances, pairs, offset = [], [], [], {}
    for k, segment in enumerate(segments):
        found, before = deorder(segment.compiled, segment.plan)
        # An Occupying between the steps the plan ran around it (before the move in), a Releasing after the step before
        # it (the move out): a claim made when the unit is about to come, not as soon as the order allows, and the
        # place held until the shuttle has left it (D58: a resource held as briefly as the plan allows, in the graph too).
        kinds = [getattr(step.capability, "meaning", None) for step in found]
        before = _closed(before | {(i - 1, i) for i, kind in enumerate(kinds) if i > 0 and kind in (OCCUPYING, RELEASING)}
                         | {(i, i + 1) for i, kind in enumerate(kinds) if i + 1 < len(found) and kind == OCCUPYING})
        base = offset[k] = len(steps)
        steps += found
        instances += list(segment.plan.actions)
        pairs += [(base + i, base + j, g) for i, j, g in _pairs(found, before)]
        if segment.parent is not None:
            first = [i for i in range(len(found)) if not any((h, i) in before for h in range(len(found)))]
            pairs += [(offset[segment.parent] + segment.guard, base + i, segment.outcome.meaning) for i in first]
    pairs.sort(key=lambda p: (p[0], p[1], p[2] or ""))
    return _flat(segments[0].compiled, steps, pairs, list(envs), process, reading, instances)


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


def export(compiled: Compiled, plan, envs: Sequence[dict], reading, process: dict) -> Exported:
    """The plan (unified planning's SequentialPlan, ``solve_plan``) as the Process AAS ``process``'s graph. ``envs``: the line's
    AAS environments; ``reading``: their reading. Refused where the graph breaks an error rule of section 17.8 (a guard no
    outcome of the bound capability has)."""
    steps, before = deorder(compiled, plan)
    return _flat(compiled, steps, _pairs(steps, before), list(envs), process, reading, list(plan.actions))


def _publish(graph, leaves: dict, process: dict, reading, origin: dict, ran: Optional[tuple] = None,
             envs: Optional[list] = None) -> Exported:
    """Replay the graph on the problem (``ran``: the compiled problem, the plan's steps and their action instances; D52
    (4)), write it into the Process AAS, read it back and check it with the bound capabilities. ``origin``: each process's
    path to the one of the Process AAS it carries over (a step's), None for a new one."""
    from modplan.execution import check_bound, read_graph
    from modplan.execution.write import write_graph
    from .problem import FOND
    from .replay import replay
    replayed = 0
    if ran is not None:
        compiled, steps, instances = ran
        by_step = {id(step): a for step, a in zip(steps, instances)}
        replayed = replay(compiled, graph, {path: by_step[id(step)] for path, step in leaves.items()},
                          propositional=compiled.formalism == FOND)
    written = write_graph(graph, process, origin)
    again = next(g for g in read_graph(written).graphs if g.submodel == graph.submodel)
    findings = tuple(sorted({*again.findings, *check_bound(graph, reading, envs)}, key=lambda f: (f.path, f.code)))
    errors = [f"{f.code} {f.path}" for f in findings if f.severity == "error"]
    if errors:
        raise Refused(f"the plan's graph breaks the rules of section 17: {', '.join(errors)}")
    return Exported(graph, written, findings, leaves, replayed)


def _flat(compiled: Compiled, steps: list[Step], pairs: list, envs: list[dict], process: dict, reading,
          instances: list) -> Exported:
    """The steps as processes of one flat graph (D54), ordered by ``pairs``, the product's steps carried over."""
    from dataclasses import replace
    graph, leaves, names = _built(steps, pairs, envs, process, compiled.product)
    processes, origin = dict(graph.processes), {path: None for path in graph.processes}
    product_steps = _product_steps(compiled, process)
    carried = set()
    for i, name in names.items():
        served = compiled.actions[steps[i].action].step
        if served in product_steps:
            path = _process(name)
            processes[path] = replace(processes[path], refines=product_steps[served].refines)
            origin[path] = product_steps[served].path
            carried.add(served)
    missing = sorted(set(product_steps) - carried)
    if missing:
        raise Refused(f"no action of the plan carries out the product's step(s) {', '.join(missing)}")
    return _publish(replace(graph, processes=processes), leaves, process, reading, origin, (compiled, steps, instances), envs)


def _graph(steps: list[Step], before: set, envs: list[dict], process: dict, product: str = ""):
    """The flat graph of a deordered plan (``before``: its order), and each process's Step; nothing carried over."""
    graph, leaves, _ = _built(steps, _pairs(steps, before), envs, process, product)
    return graph, leaves


def _built(steps: list[Step], pairs: list, envs: list[dict], process: dict, product: str = ""):
    from modplan.execution.graph import Graph
    shell, submodel = _structure(process)
    names = _names(steps)
    roles = _Roles(envs)
    processes, leaves = _leaves(steps, names, envs, roles=roles, product=product)
    return Graph(shell, submodel, STRUCTURE, processes, tuple(_edges(pairs, names)), roles=roles.all()), leaves, names


def _process(name: str) -> str:
    return f"{STRUCTURE}/Processes/{name}"


def _pairs(steps: list[Step], before: set) -> list[tuple]:
    """The plan's direct order, (i, j, the outcome of i that guards it or None)."""
    kept = list(range(len(steps)))
    order = set(before)
    # A step whose outcome the plan assumed guards the edges after it. A node runs when one edge into it holds (17.2), so
    # a step beside it could lead past the guard: each is ordered as the plan ran it, before or after the guarded step.
    guards = {i: steps[i].outcome.meaning for i in kept if steps[i].outcome is not None}
    for g in sorted(guards):
        for p in kept:
            if p != g and (p, g) not in order and (g, p) not in order:
                order.add((p, g) if p < g else (g, p))
        order = _closed(order)
    direct = sorted((i, j) for i, j in order if not any((i, k) in order and (k, j) in order for k in kept))
    return [(i, j, guards.get(i)) for i, j in direct]


def _structure(process: dict) -> tuple[str, str]:
    shell = process["assetAdministrationShells"][0]
    existing = next((s for s in process.get("submodels", []) if s.get("idShort") == STRUCTURE), None)
    return shell["id"], existing["id"] if existing else f"{shell['id']}/submodels/{STRUCTURE}"


def _names(steps: list[Step], reserved: frozenset = frozenset(), only=None) -> dict[int, str]:
    """Each step's leaf name: its capability's idShort, Occupying and Releasing with their resource's, numbered apart (and
    apart from ``reserved``); ``only`` the steps to name (all by default)."""
    names: dict[int, str] = {}
    for i, step in enumerate(steps):
        if only is not None and i not in only:
            continue
        base = re.sub(r"[^A-Za-z0-9_]", "_", step.capability.path.rsplit("/", 1)[-1])
        if step.capability.meaning in (OCCUPYING, RELEASING):
            base += "_" + re.sub(r"[^A-Za-z0-9_]", "_", step.capability.aas.rstrip("/").rsplit("/", 1)[-1].removesuffix("AAS"))
        name, n = base, 2
        while name in names.values() or name in reserved:
            name, n = f"{base}_{n}", n + 1
        names[i] = name
    return names


def _leaves(steps: list[Step], names: dict, envs: list[dict], roles: Optional["_Roles"] = None,
            product: str = "") -> tuple[dict, dict]:
    """A process per named step, bound to the role of the instance the plan chose (``roles`` collects them, D53)."""
    from modplan.execution.graph import Binding, Process
    roles = roles if roles is not None else _Roles(envs)
    processes, leaves = {}, {}
    for i in names:
        step = steps[i]
        path = _process(names[i])
        leaves[path] = step
        processes[path] = Process(path, step.capability.meaning,
                                  Binding(roles.of(step.capability.aas), _subjects(step, envs, roles),
                                          _inputs(step, envs, product)))
    return processes, leaves


class _Roles:
    """The roles of the plan's instances (D53 (4)): one per instance, by the type it is derived from (or restricted to it
    where it names none), named after the instance without its number; roles of one type distinct from each other, as
    the plan chose other instances for them."""

    def __init__(self, envs: list[dict]):
        self.envs, self.named, self.of_aas = envs, {}, {}

    def of(self, aas: str) -> str:
        if aas in self.of_aas:
            return self.of_aas[aas]
        from modplan.execution.graph import Role
        shell = next((s for e in self.envs for s in e.get("assetAdministrationShells", []) if s.get("id") == aas), {})
        derived = ((shell.get("derivedFrom") or {}).get("keys") or [{}])[0].get("value")
        short = shell.get("idShort") or aas.rstrip("/").rsplit("/", 1)[-1]
        base = re.sub(r"[^A-Za-z0-9_]", "_", re.sub(r"\d+$", "", short.removesuffix("AAS")) or "Resource")
        base = base[:1].upper() + base[1:]
        name, n = base, 2
        while name in self.named:
            name, n = f"{base}_{n}", n + 1
        self.named[name] = Role(name, derived or None, () if derived else (aas,))
        self.of_aas[aas] = name
        return name

    def element(self, identity: str) -> tuple[str, str]:
        """The role of the AAS holding the element ``<submodel id>#<path>``, and its path there (``<submodel idShort>#<path>``)."""
        held, _, path = identity.partition("#")
        for env in self.envs:
            submodel = next((s for s in env.get("submodels", []) if s.get("id") == held), None)
            if submodel is None:
                continue
            owner = next((sh["id"] for sh in env.get("assetAdministrationShells", [])
                          if any((r.get("keys") or [{}])[0].get("value") == held for r in sh.get("submodels") or [])), None)
            if owner is not None:
                return self.of(owner), f"{submodel.get('idShort')}#{path}"
        raise Refused(f"no AAS holds the element {identity} among the line's")

    def all(self) -> dict:
        from dataclasses import replace
        by_type: dict = {}
        for name, role in self.named.items():
            if role.type:
                by_type.setdefault(role.type, []).append(name)
        return {name: replace(role, distinct_from=tuple(sorted(n for n in by_type.get(role.type, ()) if n != name)))
                for name, role in self.named.items()}


def _edges(pairs, names: dict) -> list:
    """Precedes edges for (i, j, outcome or None), named apart from each other, sorted by name."""
    from modplan.execution.graph import Edge
    taken, edges = set(), []
    for i, j, guard in pairs:
        name, n = f"{names[i]}_{names[j]}", 2
        while name in taken:
            name, n = f"{names[i]}_{names[j]}_{n}", n + 1
        taken.add(name)
        edges.append(Edge(f"{STRUCTURE}/Precedes/{name}", _process(names[i]), _process(names[j]), outcome=guard))
    return sorted(edges, key=lambda e: e.path)


# ── A FOND policy ────────────────────────────────────────────────────────────

def export_policy(compiled: Compiled, policy, envs: Sequence[dict], reading, process: dict) -> Exported:
    """A strong (cyclic) FOND policy (``problem.solve_policy``) as the Process AAS ``process``'s graph. Refused where
    the policy loops (groups are not yet written, D54), leaves a reachable state without a rule, or the graph breaks an
    error rule of section 17.8."""
    chains, after = _chains(compiled, policy)
    instances, order, first, last = _ordered(compiled, chains, after)
    steps, pairs = [step_of(compiled, a) for a in instances], []
    for i, j in sorted(order):
        if not any((i, k) in order and (k, j) in order for k in range(len(steps))):
            pairs.append((i, j, None))
    for c, successors in after.items():
        outcomes = {o.id: o.meaning for t in compiled.actions[steps[last[c]].action].oneofs for o in t.outcomes}
        for label, d in successors:
            for j in first[d]:
                pairs.append((last[c], j, outcomes.get(label) if label is not None else None))
    pairs.sort(key=lambda p: (p[0], p[1], p[2] or ""))
    return _flat(compiled, steps, pairs, list(envs), process, reading, instances)


def _product_steps(compiled: Compiled, process: dict) -> dict:
    """The product's steps the Process AAS has as processes (``process_from_product``: each refining its step), once one
    is named after a step some action carries out (else none: the Process AAS is not the product's); name -> Process."""
    from modplan.execution import read_graph
    _, submodel = _structure(process)
    graph = next((g for g in read_graph(process).graphs if g.submodel == submodel), None)
    if graph is None:
        return {}
    served = {info.step for info in compiled.actions.values() if info.step is not None}
    found = {p.rsplit("/", 1)[-1]: n for p, n in graph.processes.items() if n.refines is not None}
    return found if served & set(found) else {}


def _ordered(compiled: Compiled, chains: list, after: dict) -> tuple[list, set, dict, dict]:
    """The chains' instances in one list, the order within each chain (pairs of indices), and per chain its steps
    without a predecessor in it and its last step."""
    instances, order, first, last = [], set(), {}, {}
    for c, (_, chain) in enumerate(chains):
        base = len(instances)
        instances.extend(chain)
        inside = {(base + i, base + j) for i, j in _chain_order(compiled, chain)}
        end = base + len(chain) - 1
        # A chain that others follow, or whose last step branches: its steps before its last, which alone leads on
        # (nothing may lead past a guard), and which no step may follow unseen (the conversion reads no outcome).
        if after[c] or getattr(chain[-1].action, "oneof_effects", None):
            inside = _closed(inside | {(i, end) for i in range(base, end)})
        order |= inside
        first[c] = [i for i in range(base, end + 1) if not any((k, i) in inside for k in range(base, end + 1))]
        last[c] = end
    return instances, order, first, last


def _chains(compiled: Compiled, policy) -> tuple[list, dict]:
    """The policy followed from the initial state, as chains of action instances between branching steps and joins:
    [(the state it starts in, [instances])], and per chain the chains after it ([(outcome label or None, chain)])."""
    problem = compiled.problem
    em = problem.environment.expression_manager
    goal = em.And(*problem.goals)
    initial = frozenset(f for f, v in problem.initial_values.items() if v.is_true())

    def rule(state):
        from unified_planning.plans import ActionInstance
        for r in policy.policy:
            a = r.action_instance
            if _matches(r.condition, state) and not any(
                    _matches(f.condition, state) and f.action_instance.action == a.action
                    and f.action_instance.actual_parameters == a.actual_parameters for f in policy.fsaps):
                return ActionInstance(a.action, a.actual_parameters)    # its own: a rule may fire twice in a chain
        return None

    def settle(state):
        """Past the goal actions: the state the next step of the unit starts in (None once the goal holds)."""
        while not _value(goal, state):
            a = rule(state)
            if a is None:
                raise Refused("the policy has no rule for a state it reaches")
            if not a.action.name.startswith(GOAL_ACTION):
                return state, a
            ((_, state),) = _successors(problem, a, state)
        return state, None

    # the state graph: state -> (instance, [(label, next state)]); a state on the current path again is a loop
    graph, path = {}, []

    def walk(state):
        state, a = settle(state)
        if state in path:                               # before the join test: a state on the path is expanded too
            raise Refused("the policy loops: Repeat/Until is not yet exported")
        if a is None or state in graph:
            return state
        path.append(state)
        graph[state] = (a, [])
        for label, nxt in _successors(problem, a, state):
            graph[state][1].append((label, walk(nxt)))
        path.pop()
        return state

    start = walk(initial)
    if start not in graph:
        raise Refused("the goal holds already: the policy has nothing for the unit to do")
    entering: dict = {}
    for s, (a, succ) in graph.items():
        for label, t in succ:
            entering[t] = entering.get(t, 0) + 1
    heads = [start] + [t for s, (a, succ) in graph.items() for label, t in succ
                       if t in graph and (label is not None or entering[t] > 1)]
    chains, index, after = [], {}, {}
    for head in dict.fromkeys(heads):                   # each once, in the order found
        state, instances = head, []
        while True:
            a, succ = graph[state]
            instances.append(a)
            if len(succ) != 1 or succ[0][0] is not None:
                break
            t = succ[0][1]
            if t not in graph or entering[t] > 1:
                break
            state = t
        index[head] = len(chains)
        chains.append((head, instances, succ))
    for c, (head, instances, succ) in enumerate(chains):
        after[c] = [(label, index[t]) for label, t in succ if t in graph]
    return [(head, instances) for head, instances, _ in chains], after


def _matches(condition: dict, state: frozenset) -> bool:
    return all((f in state) == v.bool_constant_value() for f, v in condition.items())


def _value(expr, state: frozenset) -> bool:
    """A ground condition of the FOND problem in a state (the true atoms)."""
    if expr.is_bool_constant():
        return expr.bool_constant_value()
    if expr.is_and():
        return all(_value(a, state) for a in expr.args)
    if expr.is_or():
        return any(_value(a, state) for a in expr.args)
    if expr.is_not():
        return not _value(expr.arg(0), state)
    if expr.is_equals():
        return expr.arg(0) == expr.arg(1)
    if expr.is_fluent_exp():
        return expr in state
    raise Refused(f"{expr}: not a condition the policy's states decide")


def _successors(problem, instance, state: frozenset) -> list:
    """Each outcome of the instance in the state: (its label, or None for a deterministic one; the next state)."""
    action = instance.action
    em, substituter = problem.environment.expression_manager, problem.environment.substituter
    given = dict(zip((em.ParameterExp(p) for p in action.parameters), instance.actual_parameters))
    ground = lambda e: substituter.substitute(e, given).simplify()
    if not all(_value(ground(c), state) for c in action.preconditions):
        raise Refused(f"the policy's {instance} does not apply in a state it reaches")

    def apply(effects):
        adds, deletes = set(), set()
        for e in effects:
            if e.is_conditional() and not _value(ground(e.condition), state):
                continue
            (adds if ground(e.value).bool_constant_value() else deletes).add(ground(e.fluent))
        return frozenset((state - deletes) | adds)
    groups = getattr(action, "oneof_effects", [])
    if not groups:
        return [(None, apply(action.effects))]
    if len(groups) > 1:
        raise Refused(f"{action.name}: more than one OneOf (their outcomes combine)")
    return [(label, apply([*action.effects, *outcome])) for label, outcome in zip(groups[0].labels, groups[0].outcomes)]


def _chain_order(compiled: Compiled, instances: list) -> set:
    """The order a chain's causal links and threats need (as ``deorder``: the conversion compares what each step reads
    with what the others write, not the state the chain starts in, and reads no outcome)."""
    if len(instances) < 2:
        return set()
    from unified_planning.plans import PlanKind, SequentialPlan
    plan = SequentialPlan(list(instances), compiled.problem.environment)
    partial = plan.convert_to(PlanKind.PARTIAL_ORDER_PLAN, compiled.problem)
    index = {id(a): i for i, a in enumerate(plan.actions)}
    after = {i: {index[id(b)] for b in partial.get_adjacency_list.get(a, [])} for i, a in enumerate(plan.actions)}
    return _closed({(i, j) for i, js in after.items() for j in js})


def _closed(order: set) -> set:
    """The transitive closure of an order given as pairs."""
    closed = set(order)
    while True:
        more = {(a, d) for a, b in closed for c, d in closed if b == c} - closed
        if not more:
            return closed
        closed |= more


def _subjects(step: Step, envs: list[dict], roles: "_Roles") -> tuple:
    """What the step's run-time subjects are bound to, but the unit and its task: (index, BoundSubject), an AAS as its
    role, an element as its AAS's role and its path there (D53)."""
    from modplan.execution.graph import BoundSubject
    from modplan.execution.model import RuntimeSubject
    found = []
    for i, subject in enumerate(step.capability.subjects):
        value = step.bound.get(i)
        if not isinstance(subject, RuntimeSubject) or value is None or value in (UNIT_KEY, TASK_KEY):
            continue
        found.append((i, BoundSubject(*roles.element(value)) if "#" in value else BoundSubject(roles.of(value))))
    return tuple(found)


def _inputs(step: Step, envs: list[dict], product: str = "") -> tuple:
    """The inputs the planner resolved of the step's Call (D40), each with a reference to the Operation's variable; the unit
    read as its product (``product``, its AAS's id) states it (a constant of the product, as the vial's rim)."""
    from modplan.execution.graph import Input
    resolved = parameters(step.capability, envs, {i: product if v == UNIT_KEY else v for i, v in step.bound.items()
                                                  if v != TASK_KEY and (v != UNIT_KEY or product)})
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
        _walk(submodel, rest)                                   # it is there
        from modplan.execution import id_short_path
        found.append(Input(item.variable, f"{first}#{id_short_path(rest)}", _text(resolved[item.variable], _element(submodel, rest))))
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


__all__ = ["Exported", "Segment", "deorder", "export", "export_branches", "export_policy", "held_briefly", "plan_branches",
           "solve_plan"]
