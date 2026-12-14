"""The order on CP-SAT (execution plan 4.14 step 8; D44, D47): every unit's leaves on the path assumed, which instance each
of its roles gets, and the order of the spans on each instance.

    schedule = solve(problem)
    schedule.assignments[task][role], schedule.order[instance], schedule.planned, schedule.n

The model: per unit and role a choice of one eligible instance; per leaf a start and an end, its duration the chosen
instance's; per span an optional interval on each eligible instance, present where the role got it, and no overlap per
instance (two roles of one type held at once get different instances by that alone, D47). Precedes with their delays;
release, due and deadline per unit; at most ``wip`` units in progress at once where given. A rescheduling fixes what has
run (``Unit.progress``) and starts the rest at ``now``. Minimised, in this order of weight: the units' tardiness, the
makespan, the sum of the starts (so every leaf starts as early as the order allows and its reason is a tight
constraint), in two solves (``_compact``).

The constraints that can be given up are each guarded by a literal (a deadline, a timing limit, an instance's
availability); when no schedule exists, the model is solved again with those literals assumed true, and CP-SAT's
sufficient assumptions name the ones that together cannot hold (plan 4.14, the infeasible model reported with its
reason).

Not yet: setup and changeover times between product types on an instance (D51: changeovers as tasks of their own),
travel between instances where it is not a leaf, and the counting of stock (D51 (5)).
"""
from __future__ import annotations

from collections import Counter
from typing import Optional

from .model import Held, Planned, Problem, Process, Schedule, Unit


def solve(problem: Problem) -> Schedule:
    """The schedule of ``problem``'s units, or why there is none."""
    static = _check(problem)
    if static:
        return Schedule("infeasible", conflicts=tuple(static))
    schedule = _Model(problem).solve()
    if schedule.status == "infeasible":
        return _Model(problem, explain=True).solve()
    return schedule


def _check(problem: Problem) -> list[str]:
    """What makes the problem unsolvable before a model is built: a reference to nothing, a role with no instance."""
    found: list[str] = []
    instances = {i.id: i for i in problem.instances}
    processes = {p.name: p for p in problem.processes}
    for process in problem.processes:
        leaves = {leaf.path for leaf in process.leaves}
        roles = {role.name for role in process.roles}
        for leaf in process.leaves:
            if leaf.role is not None and leaf.role not in roles:
                found.append(f"{process.name}: leaf {leaf.path} on an undeclared role {leaf.role}")
        for p in process.precedes:
            for path in (p.first, p.second):
                if path not in leaves:
                    found.append(f"{process.name}: Precedes names no leaf {path}")
        for span in process.spans:
            if span.role not in roles:
                found.append(f"{process.name}: span of an undeclared role {span.role}")
            for path in (span.first, span.last):
                if path not in leaves:
                    found.append(f"{process.name}: span of {span.role} names no leaf {path}")
        for role in process.roles:
            if not _eligible(role, instances):
                found.append(f"{process.name}: no instance for role {role.name} ({role.type})")
    for unit in problem.units:
        if unit.process not in processes:
            found.append(f"{unit.task}: no process {unit.process}")
            continue
        process = processes[unit.process]
        roles = {role.name: role for role in process.roles}
        for role, instance in unit.assigned:
            if role not in roles:
                found.append(f"{unit.task}: assigned an undeclared role {role}")
            elif instance not in _eligible(roles[role], instances):
                found.append(f"{unit.task}: {instance} is not eligible for role {role}")
    return found


def _eligible(role, instances: dict) -> list[str]:
    if role.eligible:
        return [i for i in role.eligible if i in instances and instances[i].type == role.type]
    return [i for i, instance in instances.items() if instance.type == role.type]


class _Model:
    def __init__(self, problem: Problem, explain: bool = False):
        self.explain = explain
        from ortools.sat.python import cp_model
        self.cp = cp_model
        self.problem = problem
        self.model = cp_model.CpModel()
        self.instances = {i.id: i for i in problem.instances}
        self.processes = {p.name: p for p in problem.processes}
        self.horizon = self._horizon()
        self.assumptions: dict[str, object] = {}                   # name -> literal
        self.choice: dict[tuple[str, str], dict[str, object]] = {}  # (task, role) -> instance -> literal
        self.start: dict[tuple[str, str], object] = {}              # (task, leaf) -> var
        self.end: dict[tuple[str, str], object] = {}
        self.duration: dict[tuple[str, str], object] = {}
        self.on: dict[str, list[tuple]] = {}                       # instance -> (interval, task, role, start, end, presence)
        self.unit_start: dict[str, object] = {}
        self.unit_end: dict[str, object] = {}
        self.tardiness: list[object] = []

    def _horizon(self) -> int:
        p = self.problem
        work = sum(max([leaf.duration, *(d for _, d in leaf.durations)])
                   for unit in p.units for leaf in self.processes[unit.process].leaves)
        delays = sum(x.min_delay for unit in p.units for x in self.processes[unit.process].precedes)
        late = max([p.now, *(u.release for u in p.units), *(i.available for i in p.instances),
                    *(t for u in p.units for r in u.progress for t in (r.start, r.end or 0))], default=0)
        return late + work + delays + 1

    def _assume(self, name: str):
        """A literal that guards a constraint that may be given up: true outright, or (``explain``) assumed true, so
        that an infeasible model names the ones that cannot hold together. Assumptions slow the proof of optimality,
        so they are used only to explain a model the first solve found infeasible."""
        literal = self.model.NewBoolVar(name)
        self.assumptions[name] = literal
        if not self.explain:
            self.model.Add(literal == 1)
        return literal

    # ── Building ──

    def build(self) -> None:
        for unit in self.problem.units:
            self._unit(unit, self.processes[unit.process])
        for instance, spans in self.on.items():
            self.model.AddNoOverlap([s[0] for s in spans])
        if self.problem.wip is not None and self.problem.units:
            intervals = []
            for u in self.problem.units:
                s, e = self.unit_start[u.task], self.unit_end[u.task]
                size = self.model.NewIntVar(0, self.horizon, f"unit {u.task} size")
                self.model.Add(size == e - s)
                intervals.append(self.model.NewIntervalVar(s, size, e, f"unit {u.task}"))
            self.model.AddCumulative(intervals, [1] * len(intervals), self.problem.wip)
        makespan = self.model.NewIntVar(0, self.horizon, "makespan")
        self.model.AddMaxEquality(makespan, list(self.unit_end.values()))
        self.makespan = makespan
        self.model.Minimize(sum(self.tardiness) * (self.horizon + 1) + makespan)
        if self.explain:
            self.model.AddAssumptions(list(self.assumptions.values()))

    def _unit(self, unit: Unit, process: Process) -> None:
        m, task, now = self.model, unit.task, self.problem.now
        assigned = dict(unit.assigned)
        progress = {r.leaf: r for r in unit.progress}
        for role in process.roles:
            options = [assigned[role.name]] if role.name in assigned else _eligible(role, self.instances)
            literals = {i: m.NewBoolVar(f"{task} {role.name} {i}") for i in options}
            m.AddExactlyOne(literals.values())
            self.choice[(task, role.name)] = literals
        for leaf in process.leaves:
            key = (task, leaf.path)
            s, e = m.NewIntVar(0, self.horizon, f"start {key}"), m.NewIntVar(0, self.horizon, f"end {key}")
            if leaf.role is None:
                d = leaf.duration
            else:
                differs = dict(leaf.durations)
                literals = self.choice[(task, leaf.role)]
                d = sum(differs.get(i, leaf.duration) * x for i, x in literals.items())
            ran = progress.get(leaf.path)
            if ran is None:
                m.Add(s >= max(now, unit.release))
                m.Add(e == s + d)
            elif ran.end is not None:
                m.Add(s == ran.start)
                m.Add(e == ran.end)
            else:
                m.Add(s == ran.start)
                m.AddMaxEquality(e, [s + d, now])
            self.start[key], self.end[key], self.duration[key] = s, e, d
        for p in process.precedes:
            first, second = self.end[(task, p.first)], self.start[(task, p.second)]
            m.Add(second >= first + p.min_delay)
            if p.max_delay is not None:
                m.Add(second <= first + p.max_delay).OnlyEnforceIf(
                    self._assume(f"timing limit {p.first} -> {p.second} of {task}"))
        for span in process.spans:
            s, e = self.start[(task, span.first)], self.end[(task, span.last)]
            started = span.first in progress
            size = m.NewIntVar(0, self.horizon, f"{task} {span.role} held")
            m.Add(size == e - s)
            for instance, present in self.choice[(task, span.role)].items():
                interval = m.NewOptionalIntervalVar(s, size, e, present, f"{task} {span.role} on {instance}")
                self.on.setdefault(instance, []).append((interval, task, span.role, s, e, present))
                available = self.instances[instance].available
                if available > now and not started:
                    m.Add(s >= available).OnlyEnforceIf([present, self._assume_once(f"{instance} available at {available}")])
        starts = [self.start[(task, leaf.path)] for leaf in process.leaves]
        ends = [self.end[(task, leaf.path)] for leaf in process.leaves]
        self.unit_start[task], self.unit_end[task] = m.NewIntVar(0, self.horizon, f"start {task}"), m.NewIntVar(0, self.horizon, f"end {task}")
        m.AddMinEquality(self.unit_start[task], starts)
        m.AddMaxEquality(self.unit_end[task], ends)
        if unit.due is not None:
            late = m.NewIntVar(0, self.horizon, f"tardiness {task}")
            m.Add(late >= self.unit_end[task] - unit.due)
            self.tardiness.append(late)
        if unit.deadline is not None:
            m.Add(self.unit_end[task] <= unit.deadline).OnlyEnforceIf(self._assume(f"deadline {unit.deadline} of {task}"))

    def _assume_once(self, name: str):
        return self.assumptions.get(name) or self._assume(name)

    # ── Solving ──

    def solve(self) -> Schedule:
        """Two solves, lexicographic: the tardiness, then the makespan; then, with those held, the sum of the starts
        from the first's solution (one objective of all three proves optimality far later). The status is the first's:
        the second only moves leaves earlier where the order leaves room."""
        self.build()
        budget = self.problem.time_limit
        solver = self.cp.CpSolver()
        solver.parameters.max_time_in_seconds = budget if self.explain else budget * 0.6
        status = solver.Solve(self.model)
        names = {self.cp.OPTIMAL: "optimal", self.cp.FEASIBLE: "feasible", self.cp.INFEASIBLE: "infeasible",
                 self.cp.MODEL_INVALID: "invalid"}
        name = names.get(status, "timeout")
        assumed = {p.name: p.assumed for p in self.problem.processes}
        if name == "infeasible":
            return Schedule(name, solver.WallTime(), assumed=assumed,
                            conflicts=self._conflicts(solver) if self.explain else ())
        if name != "optimal" and name != "feasible":
            return Schedule(name, solver.WallTime(), assumed=assumed)
        objective = int(solver.ObjectiveValue())
        final = self._compact(solver, min(budget - solver.WallTime(), budget * 0.4)) or solver
        wall = solver.WallTime() + (final.WallTime() if final is not solver else 0)
        return self._answer(final, name, assumed, objective, wall)

    def _compact(self, first, budget: float):
        """The second solve: the first's tardiness and makespan held, every leaf as early as they allow. The solver
        that found it; None where it found nothing in ``budget``."""
        m, value = self.model, first.Value
        if self.tardiness:
            m.Add(sum(self.tardiness) <= value(sum(self.tardiness)))
        m.Add(self.makespan <= value(self.makespan))
        for var in [*self.start.values(), *self.end.values(), *self.unit_start.values(), *self.unit_end.values(),
                    *self.tardiness, self.makespan]:
            m.AddHint(var, value(var))
        for literals in self.choice.values():
            for x in literals.values():
                m.AddHint(x, first.BooleanValue(x))
        m.Minimize(sum(self.start.values()))
        solver = self.cp.CpSolver()
        solver.parameters.max_time_in_seconds = max(budget, 0.5)
        status = solver.Solve(m)
        if status not in (self.cp.OPTIMAL, self.cp.FEASIBLE):
            return None
        return solver

    def _conflicts(self, solver) -> tuple[str, ...]:
        by_index = {lit.Index(): name for name, lit in self.assumptions.items()}
        core = [by_index[i] for i in solver.SufficientAssumptionsForInfeasibility() if i in by_index]
        if core:
            return tuple(sorted(core))
        return tuple(self._short() or ["the units' spans cannot share the line's instances"])

    def _short(self) -> list[str]:
        """Roles of one unit held at once that outnumber their type's instances (by the spans' order alone)."""
        found = []
        for process in self.problem.processes:
            for type_, count in Counter(r.type for r in process.roles).items():
                have = sum(1 for i in self.instances.values() if i.type == type_)
                if count > have:
                    found.append(f"{process.name}: {count} roles of {type_}, the line has {have} (if held at once)")
        return found

    def _answer(self, solver, status: str, assumed: dict, objective: int, wall: float) -> Schedule:
        value = solver.Value
        assignments = {}
        for (task, role), literals in self.choice.items():
            assignments.setdefault(task, {})[role] = next(i for i, x in literals.items() if solver.BooleanValue(x))
        order = {}
        for instance, spans in self.on.items():
            held = [Held(task, role, value(s), value(e)) for _, task, role, s, e, present in spans
                    if solver.BooleanValue(present)]
            if held:
                order[instance] = tuple(sorted(held, key=lambda h: (h.start, h.end, h.task)))
        planned = []
        for unit in self.problem.units:
            process = self.processes[unit.process]
            progress = {r.leaf: r for r in unit.progress}
            for leaf in process.leaves:
                key = (unit.task, leaf.path)
                instance = assignments[unit.task].get(leaf.role) if leaf.role else None
                start, end = value(self.start[key]), value(self.end[key])
                reason = ("ran" if progress[leaf.path].end is not None else "running") if leaf.path in progress else \
                    self._reason(unit, process, leaf.path, start, value, assignments, order)
                planned.append(Planned(unit.task, leaf.path, start, end, instance, end - start, reason))
        return Schedule(status, wall, objective, value(self.makespan),
                        _most_at_once([(value(self.unit_start[u.task]), value(self.unit_end[u.task]))
                                       for u in self.problem.units]),
                        assignments, tuple(planned), order, assumed)

    def _reason(self, unit: Unit, process: Process, path: str, start: int, value, assignments: dict, order: dict) -> str:
        """The constraint that holds the leaf at ``start``: a predecessor, the instance's previous holder, its
        availability, the release or the clock; or a timing limit to a successor that cannot start earlier; "slack" where
        none is tight (a schedule found but not proven optimal)."""
        task = unit.task
        for p in process.precedes:
            if p.second == path and value(self.end[(task, p.first)]) + p.min_delay == start:
                return f"after {p.first}" + (f" +{p.min_delay}" if p.min_delay else "")
        for span in process.spans:
            if span.first != path:
                continue
            instance = assignments[task][span.role]
            for held in order.get(instance, ()):
                if held.task != task and held.end == start:
                    return f"after {held.task} on {instance}"
                if held.task == task and held.role != span.role and held.end == start:
                    return f"after {held.role} on {instance}"
            if start == self.instances[instance].available and start > 0:
                return f"{instance} available"
        if start == max(self.problem.now, unit.release):
            return "release" if unit.release > self.problem.now else "now"
        for p in process.precedes:
            if p.first == path and p.max_delay is not None \
                    and value(self.start[(task, p.second)]) == value(self.end[(task, path)]) + p.max_delay:
                return f"timing limit before {p.second}"
        return "slack"                                          # not tight: the solve ended before the optimum


def _most_at_once(intervals: list[tuple[int, int]]) -> int:
    events = sorted([(s, 1) for s, e in intervals if e > s] + [(e, -1) for s, e in intervals if e > s])
    most = at = 0
    for _, step in events:
        at += step
        most = max(most, at)
    return most
