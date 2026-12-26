"""The plan as a process graph (execution plan 4.14 step 6; D41): what the controller and the agents read from the Process
AAS. A sequential plan is deordered into the partial order its causal links need (unified
planning's conversion); each step becomes a leaf bound to the resource the plan chose, occupying and releasing included
(17.4), with the subjects it chose and the inputs the planner resolved (17.5), and an outcome the plan assumed guards the
edges after its step. The writer puts the graph into the Process AAS.

    exported = export(compiled, plan, envs, reading, process)
    exported.environment          # the Process AAS with its ProcessStructure and Bindings
    exported.graph, exported.findings

The plan's other outcomes (D58): ``plan_branches`` plans the unit's cheapest plan and, after each guarded step, the cheapest
continuation for each outcome the plan did not assume; ``export_branches`` writes them as one graph, each continuation's
first steps after its guarded step on an edge guarded by the outcome.

The graph is flat (D54): every step a process of Processes, beside the others. Where the Process AAS has a process per step
of the product (aas-model's ``process_from_product``, plan D52), the step's process is carried over by the process that
carries the step out (its Refines and display name kept), and the others are the line's (moves, loads, Occupying and
Releasing); a step no action carries out is refused. Every graph is replayed on the problem before it is written
(``replay``, D52 (4)): every order it leaves open, every outcome, to the goal.

Not yet: loops (groups, D54), and open bindings (the scheduler's, step 8).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Optional, Sequence

from aas_model.constants import LAB

from .problem import OCCUPIED_BY, TASK_KEY, UNIT_KEY, Compiled, Refused, Step, fluents, step_of
from .skill import parameters

OCCUPYING, RELEASING = f"{LAB}Occupying", f"{LAB}Releasing"     # named after their resource too: one per resource
START, END = 0, 1                                      # a step's two events: the order is kept between these (17.1)
STRUCTURES = "ProcessStructures"                       # the Process AAS's submodel of graphs (D77)
STRUCTURE = f"{STRUCTURES}/Main"                       # the one the planner writes: the paths in it start with this


@dataclass
class Exported:
    graph: object                                       # modplan.execution.graph.Graph
    environment: dict                                   # the Process AAS with the graph written
    findings: tuple = ()                                # the warnings of the reader and the bound checks
    steps: dict = field(default_factory=dict)           # process path -> the plan's Step
    replayed: int = 0                                   # the configurations the replay went through (D52 (4))
    planned: dict = field(default_factory=dict)         # role -> the instance (AAS id) it was planned on: its name does not tell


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


def solve_goal_by_goal(compiled: Compiled, engine: str = "enhsp"):
    """A plan that reaches the goals one after another, each from where the plan so far leads, and keeps those reached before
    it: for a goal of many resources that do not depend on each other, where a search over all of them at once tries their
    steps in every order (seven resources to clear, reset and start: no plan in ten minutes). It may cost more than the
    cheapest plan. ValueError where a goal is not reached from there; a plan for all at once may still exist."""
    from unified_planning.model.walkers import StateEvaluator
    from unified_planning.plans import ActionInstance, SequentialPlan
    from unified_planning.shortcuts import SequentialSimulator
    problem = compiled.problem
    values, evaluator = list(problem.initial_values), StateEvaluator(problem)
    goals = [part for goal in problem.goals for part in (goal.args if goal.is_and() else (goal,))]
    actions = []
    with SequentialSimulator(problem) as simulator:
        state = simulator.get_initial_state()

        def holds(goal) -> bool:
            return evaluator.evaluate(goal, state).bool_constant_value()

        kept = [goal for goal in goals if holds(goal)]
        for goal in goals:
            if goal in kept:
                continue
            if not holds(goal):
                stage = problem.clone()
                stage.clear_goals()
                for each in (*kept, goal):
                    stage.add_goal(each)
                for fluent in values:
                    stage.set_initial_value(fluent, state.get_value(fluent))
                for a in solve_plan(replace(compiled, problem=stage), engine).actions:
                    a = ActionInstance(problem.action(a.action.name), a.actual_parameters)
                    state = simulator.apply(state, a)
                    if state is None:
                        raise ValueError(f"{engine}: {a} is not applicable in the plan so far")
                    actions.append(a)
            kept.append(goal)
    return SequentialPlan(actions)


def held_briefly(compiled: Compiled, plan):
    """The plan with every resource held as briefly as the plan allows (D58): each Releasing moved back to right after
    the last step that needs the resource, each Occupying forward to right before the first. A cheapest plan leaves them
    anywhere (a release costs as much at the end), but the graph orders every step before or after a guarded one as the
    plan ran it, so a late release would hold a module past the unit's later steps, and the scheduler with it. A step
    is moved by swapping it with its neighbour while the plan stays valid (a release never passes a step whose
    precondition is the occupancy), each move kept only if the whole plan still reaches the goal. A module's place is
    its own while it is held (17 Dec, three shuttles on the table): an Occupying stays before the move into one of the
    resource's places, a Releasing after the move out of it, so no two shuttles head for one point."""
    from unified_planning.engines.sequential_simulator import UPSequentialSimulator
    from unified_planning.plans import SequentialPlan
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
        if aas is None or a.action.name not in compiled.actions or not _moves(step_of(compiled, a), compiled.owners):
            return False
        return any(compiled.objects.get(str(p.object()) if p.is_object_exp() else "", "").startswith(aas + "/")
                   for p in a.actual_parameters)

    simulator = UPSequentialSimulator(problem)
    passed = [(None, simulator.get_initial_state())]    # the sequence tried last: each step and the state after it

    def valid(sequence) -> bool:
        """Whether the sequence runs from the start to the goal. What it begins with in common with the one tried last is
        not run again: a trial moves one step by one place, and building a simulator takes longer than running a plan."""
        same = 0
        while same < min(len(sequence), len(passed) - 1) and passed[same + 1][0] is sequence[same]:
            same += 1
        del passed[same + 1:]
        for a in sequence[same:]:
            state = simulator.apply(passed[-1][1], a)
            if state is None:
                return False
            passed.append((a, state))
        return simulator.is_goal(passed[-1][1])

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
    # Of claims made one after the other, those the step after them needs by its end only (a Post of its, D82 (1)) last: that
    # step waits for the others before it starts.
    steps = [step_of(compiled, a) for a in actions]
    for i in range(len(actions)):
        if meaning(actions[i]) != OCCUPYING or (i and meaning(actions[i - 1]) == OCCUPYING):
            continue
        end = next((j for j in range(i, len(actions)) if meaning(actions[j]) != OCCUPYING), len(actions))
        if end < len(actions):
            late = [_by_its_end(steps[k], steps[end], compiled.owners) for k in range(i, end)]
            trial = actions[:i] + [actions[k] for wanted in (False, True) for k in range(i, end) if late[k - i] is wanted] + actions[end:]
            if trial != actions and valid(trial):
                actions[:] = trial
                steps = [step_of(compiled, a) for a in actions]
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
    those outcomes assumed (``compile_problem(..., assume=assume)``). The expected path first, each other outcome
    planned where it may happen (D58)."""
    from modplan.execution import model as m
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
                    again = _again(problem, done)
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


def _again(problem, instance):
    """The action instance in another problem of the same line (one that assumes other outcomes)."""
    from unified_planning.plans import ActionInstance
    return ActionInstance(problem.action(instance.action.name),
                          [problem.object(str(p.object())) if p.is_object_exp() else p for p in instance.actual_parameters])


def export_branches(segments: list[Segment], envs: Sequence[dict], reading, process: dict) -> Exported:
    """The segments (``plan_branches``) as the Process AAS ``process``'s one graph: each deordered as ``export`` does,
    a continuation's first steps after its guarded step, the edges guarded by the outcome it continues after. A step two
    branches have in common is one process (``share``). The graph is replayed from the unit's start with every outcome a
    segment continues after."""
    from .replay import Way
    steps, instances, pairs, offset = [], [], [], {}
    for k, segment in enumerate(segments):
        found, before = deorder(segment.compiled, segment.plan)
        # An Occupying between the steps the plan ran around it (before the move in), a Releasing beside the move out:
        # a claim made when the unit is about to come, not as soon as the order allows, and the place held until the
        # unit goes (D58: a resource held as briefly as the plan allows, in the graph too).
        owners = segment.compiled.owners
        order = _guarded(found, _claims(found, _events(found, before, owners), owners))
        base = offset[k] = len(steps)
        steps += found
        instances += [[Way(segment.compiled, a)] for a in segment.plan.actions]
        pairs += [(base + i, base + j, g, r) for i, j, g, r in _pairs(found, order)]
        if segment.parent is not None:
            later = {i for _, (i, event) in order if event == START}
            guarded = offset[segment.parent] + segment.guard
            pairs += [(guarded, base + i, segment.outcome.meaning, None) for i in range(len(found)) if i not in later]
            instances[guarded].append(Way(segment.compiled, _again(segment.compiled.problem, instances[guarded][0].instance)))
    pairs.sort(key=_by_name)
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
    return _flat(compiled, steps, _pairs(steps, _events(steps, before, compiled.owners)), list(envs), process, reading, list(plan.actions))


def _publish(graph, leaves: dict, process: dict, reading, origin: dict, ran: Optional[tuple] = None,
             envs: Optional[list] = None, planned: Optional[dict] = None) -> Exported:
    """Replay the graph on the problem (``ran``: the compiled problem, the plan's steps and their action instances; D52
    (4)), write it into the Process AAS, read it back and check it with the bound capabilities. ``origin``: each process's
    path to the one of the Process AAS it carries over (a step's), None for a new one; ``planned``: each role's instance."""
    from modplan.execution import check_bound, read_graph
    from modplan.execution.write import write_graph
    from .replay import replay
    replayed = 0
    if ran is not None:
        compiled, steps, instances = ran
        by_step = {id(step): a for step, a in zip(steps, instances)}
        replayed = replay(compiled, graph, {path: by_step[id(step)] for path, step in leaves.items()})
    written = write_graph(graph, process, origin)
    again = next(g for g in read_graph(written).graphs if (g.submodel, g.name) == (graph.submodel, graph.name))
    findings = tuple(sorted({*again.findings, *check_bound(graph, reading, envs)}, key=lambda f: (f.path, f.code)))
    errors = [f"{f.code} {f.path}" for f in findings if f.severity == "error"]
    if errors:
        raise Refused(f"the plan's graph breaks the rules of section 17: {', '.join(errors)}")
    return Exported(graph, written, findings, leaves, replayed, planned or {})


def _flat(compiled: Compiled, steps: list[Step], pairs: list, envs: list[dict], process: dict, reading,
          instances: list) -> Exported:
    """The steps as processes of one flat graph (D54), ordered by ``pairs``, the product's steps carried over; a step two
    branches have in common once (``share``), joined on Any."""
    from dataclasses import replace
    from modplan.execution.graph import ANY
    from .share import share
    instead = share([(s.capability, s.bound, s.within, compiled.actions[s.action].step) for s in steps], pairs)
    if instead:
        for b, a in instead.items():
            instances[a] = [*instances[a], *instances[b]]
        kept = {i: k for k, i in enumerate(i for i in range(len(steps)) if i not in instead)}
        steps, instances = [steps[i] for i in kept], [instances[i] for i in kept]
        pairs = sorted({(kept[instead.get(i, i)], kept[instead.get(j, j)], g, r) for i, j, g, r in pairs}, key=_by_name)
    joined = {kept[a] for a in instead.values()} if instead else set()
    graph, leaves, names, planned = _built(steps, pairs, envs, process, compiled.product, compiled.named)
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
        if i in joined:
            processes[_process(name)] = replace(processes[_process(name)], join=ANY)
    missing = sorted(set(product_steps) - carried)
    if missing:
        raise Refused(f"no action of the plan carries out the product's step(s) {', '.join(missing)}")
    return _publish(replace(graph, processes=processes), leaves, process, reading, origin, (compiled, steps, instances), envs,
                    planned)


def _graph(steps: list[Step], before: set, envs: list[dict], process: dict, product: str = ""):
    """The flat graph of a deordered plan (``before``: its order), and each process's Step; nothing carried over."""
    graph, leaves, *_ = _built(steps, _pairs(steps, _events(steps, before)), envs, process, product)
    return graph, leaves


def _built(steps: list[Step], pairs: list, envs: list[dict], process: dict, product: str = "",
           named: frozenset = frozenset()):
    from modplan.execution.graph import Graph
    shell, submodel = _structure(process)
    names = _names(steps)
    roles = _Roles(envs, named)
    processes, leaves = _leaves(steps, names, envs, roles=roles, product=product)
    return Graph(shell, submodel, STRUCTURE, processes, tuple(_edges(pairs, names)), roles=roles.all()), leaves, names, {
        name: aas for aas, name in roles.of_aas.items()}


def _process(name: str) -> str:
    return f"{STRUCTURE}/Processes/{name}"


def _claims(steps: list[Step], order: set, owners: Optional[dict] = None) -> set:
    """The deordered plan's order (``_events``) with the holds the graph keeps (D58 (5), D59 (3), amended 21 Dec): an Occupying
    before the step the plan ran after it (the move into the resource's place, or its first use), and no earlier than the
    step the plan ran before it may start (after that step's predecessors), so a claim is made while the unit's current
    operation runs and a wait for the resource overlaps that operation instead of following it; a Releasing after the
    step before it, but where that is the move out of the resource's place, as soon as that move may start (D68): the
    next unit's claim and its way there overlap the leaving. Not earlier: until the unit's turn has come where it goes next
    it stands in the place. That no two carriers meet in it is the transport's (it lets one in once the other has left).
    Several released one after the other each follow the step before them all: the plan's order among them is chance (23
    Dec), and it would keep apart what two branches end with (``share``). A move that needs the resource only when it has
    arrived (its Post, D82 (1)) starts once the Occupying has, and ends after it."""
    kinds = [getattr(step.capability, "meaning", None) for step in steps]
    given, order, owners = order, set(order), owners or {}
    for i, kind in enumerate(kinds):
        if kind == OCCUPYING:
            if i + 1 < len(steps):
                order |= _overlapping(i, i + 1) if _by_its_end(steps[i], steps[i + 1], owners) else {_after(i, i + 1)}
            order |= {(e, (i, START)) for e, f in given if f == (i - 1, START)}
    order = _closed(order)
    for i, kind in enumerate(kinds):
        last = next((k for k in range(i - 1, -1, -1) if kinds[k] != RELEASING), None)
        if kind == RELEASING and last is not None:
            order |= ({(e, (i, START)) for e, f in order if f == (last, START)} if _moves(steps[last], owners)
                      else {_after(last, i)})
    return _closed(order)


def _guarded(steps: list[Step], order: set) -> set:
    """The order with each guarded step's place fixed (closed). A step whose outcome the plan assumed guards the edges
    after it, and a node runs when one edge into it holds (17.2), so a step beside it with a step after it could lead
    past the guard: a step the plan ran after the guarded step is ordered after it; one the plan ran before it is ordered
    before it, unless nothing is ordered after it (amended 21 Dec): then it runs beside the guarded step and leads
    nowhere (a module released while the next one fills). The replay checks that it interferes with no order."""
    order = set(order)
    for g in (i for i, step in enumerate(steps) if step.outcome is not None):
        for p in range(len(steps)):
            if p == g or _after(p, g) in order or _after(g, p) in order:
                continue
            if p > g:
                order.add(_after(g, p))
            elif any(a[0] == p and b[0] != p for a, b in order):
                order.add(_after(p, g))
        order = _closed(order)
    return order


def _pairs(steps: list[Step], order: set) -> list[tuple]:
    """The plan's direct order, (i, j, the outcome of i that guards it or None, its relation or None: j starts once i has
    ended), with each guarded step's place fixed (``_guarded``)."""
    from modplan.execution.graph import END_TO_END, START_TO_START
    order = _guarded(steps, order)
    after: dict = {}
    for a, b in order:
        after.setdefault(a, set()).add(b)
    relations = {(END, START): None, (START, START): START_TO_START, (END, END): END_TO_END}
    found = []
    for a, b in order:
        if a[0] == b[0] or any(b in after.get(c, ()) for c in after[a]):
            continue                                    # a step's own two events, or what others between them say already
        relation = relations[a[1], b[1]]
        outcome = steps[a[0]].outcome if relation is None else None
        found.append((a[0], b[0], getattr(outcome, "meaning", None), relation))
    return sorted(found, key=_by_name)


def _structure(process: dict) -> tuple[str, str]:
    shell = process["assetAdministrationShells"][0]
    existing = next((s for s in process.get("submodels", []) if s.get("idShort") == STRUCTURES), None)
    return shell["id"], existing["id"] if existing else f"{shell['id']}/submodels/{STRUCTURES}"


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
    where it names none, or where the goal names it: ``fixed``, as a task's goal names the resources it is about, D64
    (4)), named after the instance without its number; roles of one type distinct from each other, as the plan chose
    other instances for them."""

    def __init__(self, envs: list[dict], fixed: frozenset = frozenset()):
        self.envs, self.named, self.of_aas, self.fixed = envs, {}, {}, fixed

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
        self.named[name] = Role(name, derived or None, () if derived and aas not in self.fixed else (aas,))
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
    """Precedes edges for (i, j, outcome or None, relation or None), named apart from each other, sorted by name."""
    from modplan.execution.graph import Edge
    taken, edges = set(), []
    for i, j, guard, relation in pairs:
        base = f"{names[i]}_{names[j]}" + (f"_{relation}" if relation else "")
        name, n = base, 2
        while name in taken:
            name, n = f"{base}_{n}", n + 1
        taken.add(name)
        edges.append(Edge(f"{STRUCTURE}/Precedes/{name}", _process(names[i]), _process(names[j]), outcome=guard, relation=relation))
    return sorted(edges, key=lambda e: e.path)


def _product_steps(compiled: Compiled, process: dict) -> dict:
    """The product's steps the Process AAS has as processes (``process_from_product``: each refining its step), once one
    is named after a step some action carries out (else none: the Process AAS is not the product's); name -> Process."""
    from modplan.execution import read_graph
    _, submodel = _structure(process)
    read = read_graph(process)
    if any(f.code == "graph.version" for f in read.findings):
        raise Refused("the Process AAS holds a graph of an older form: plan it anew from the product")
    graph = next((g for g in read.graphs if (g.submodel, g.name) == (submodel, STRUCTURE)), None)
    if graph is None:
        return {}
    served = {info.step for info in compiled.actions.values() if info.step is not None}
    found = {p.rsplit("/", 1)[-1]: n for p, n in graph.processes.items() if n.refines is not None}
    return found if served & set(found) else {}


def _by_name(pair: tuple) -> tuple:
    return pair[0], pair[1], pair[2] or "", pair[3] or ""


def _after(i: int, j: int) -> tuple:
    """Step j starts once step i has ended."""
    return (i, END), (j, START)


def _overlapping(i: int, j: int) -> set:
    """Step j starts once step i has started, and ends once i has ended."""
    return {((i, START), (j, START)), ((i, END), (j, END))}


def _closed(order: set) -> set:
    """The transitive closure of an order between the steps' events, given as pairs; a step starts before it ends."""
    after: dict = {}
    for a, b in order:
        after.setdefault(a, set()).add(b)
        for i, _ in (a, b):
            after.setdefault((i, START), set()).add((i, END))
    closed = set()
    for a in after:
        stack, seen = list(after[a]), set()
        while stack:
            b = stack.pop()
            if b not in seen:
                seen.add(b)
                stack.extend(after.get(b, ()))
        closed |= {(a, b) for b in seen}
    return closed


def _moves(step: Step, owners: Optional[dict] = None) -> bool:
    """Whether the step takes its resource from one place to another: after it a variable of the resource itself refers to
    an element of another (a shuttle's Location, a module's processing point), whichever variable that is. ``owners``: an
    element -> the AAS that holds it (the tool a changer has in is its own, and no place)."""
    from modplan.execution import model as m
    subjects = getattr(step.capability, "subjects", ())
    own = {i: s.target for i, s in enumerate(subjects) if isinstance(s, m.FixedSubject) and "#" not in s.target}

    def of_another(e) -> bool:
        place = str(step.bound.get(e.operand.index, ""))
        return "#" in place and (owners or {}).get(place) != own[e.fluent.subject.index]
    return any(isinstance(e.operand, m.SubjectRef) and isinstance(e.fluent.subject, m.SubjectRef)
               and e.fluent.subject.index in own and of_another(e)
               for e in _effects((step.capability.start, step.capability.end)))


def _effects(node):
    """The effects in a term of the execution model, or in several, however they are combined."""
    from modplan.execution import model as m
    if isinstance(node, m.Effect):
        yield node
    elif isinstance(node, (tuple, list)):
        for part in node:
            yield from _effects(part)
    elif is_dataclass(node):
        for f in fields(node):
            yield from _effects(getattr(node, f.name))


def _touched(step: Step, terms, effects: bool, owners: dict) -> set:
    """What ``terms`` of the step change (``effects``) or read: (property, whose), a place's occupant its resource's (17.4)."""
    found = set()
    for fluent in fluents(terms, effects):
        whose = step.bound.get(getattr(fluent.subject, "index", None))
        found.add((fluent.property, owners.get(whose, whose) if fluent.property == OCCUPIED_BY else whose))
    return found


def _meet(some: set, others: set) -> bool:
    """Whether two sets of (property, whose) have one in common; None: anyone's."""
    return any(p == q and (a == b or None in (a, b)) for p, a in some for q, b in others)


def _by_its_end(first: Step, second: Step, owners: dict) -> bool:
    """Whether ``second`` needs ``first`` by its end only (5.6): what first changes is in a Post another step brings about
    of second's, and in nothing second needs earlier or changes itself."""
    at_end = getattr(second, "at_end", ())
    if not at_end:
        return False
    a, b = first.capability, second.capability
    changes = _touched(first, (a.start, a.during, a.end), True, owners)
    if not _meet(changes, _touched(second, at_end, False, owners)):
        return False
    reads = _touched(first, (a.pre, a.invariant, a.post, a.start, a.during, a.end, a.duration), False, owners)
    needs = _touched(second, (b.pre, b.invariant, b.start, b.during, b.end, b.duration), False, owners)
    own = _touched(second, (b.start, b.during, b.end), True, owners)
    unit = second.within is not None and any(whose in (UNIT_KEY, None) for _, whose in changes)     # a product step's Pre is the product's
    return not unit and not _meet(changes, needs | own) and not _meet(reads, own)


def _related(first: Step, second: Step, owners: dict) -> bool:
    """Whether one of two steps changes what the other reads or changes: their order matters."""
    def all_of(step, effects):
        c = step.capability
        return _touched(step, (c.pre, c.invariant, c.post, c.start, c.during, c.end, c.duration), effects, owners)
    a, b = all_of(first, True), all_of(second, True)
    return _meet(a, b | all_of(second, False)) or _meet(b, all_of(first, False))


def _events(steps: list[Step], before: set, owners: Optional[dict] = None) -> set:
    """The deordered plan's order (``before``: (i, j), step i before step j, transitive) as one between the steps' events
    (closed): j starts once i has ended, but where j needs i by its end only (``_by_its_end``) it starts once i has started
    and ends once i has ended. ``owners``: a place -> the AAS that holds it."""
    owners = owners or {}
    overlap = {(i, j) for i, j in before if _by_its_end(steps[i], steps[j], owners)}
    if not overlap:
        return _closed({_after(i, j) for i, j in before})
    order = set()
    for i, j in before:
        if (i, j) in overlap:
            order |= _overlapping(i, j)
        elif _related(steps[i], steps[j], owners) or not any((i, k) in before and (k, j) in before for k in range(len(steps))):
            order.add(_after(i, j))                     # else only a step between the two orders them
    return _closed(order)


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
    """The inputs the planner resolved of the step's SkillInvocation (D40), each with a reference to the Operation's variable; the unit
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


__all__ = ["Exported", "Segment", "deorder", "export", "export_branches", "held_briefly", "plan_branches",
           "solve_plan"]
