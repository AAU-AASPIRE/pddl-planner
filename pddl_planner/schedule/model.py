"""What the scheduler is given and what it answers (execution plan 4.14 step 8; D44, D47, D51).

A process is one product type's graph on the path the scheduler assumes (at each guarded edge the outcome that reaches
the goal without repair, open question 32): its leaves, the Precedes between them (with the timing limits D47 passes
through), and per role the spans it is occupied (an Occupying's start to its Releasing's end, D46). A role is one
assignment, whatever its spans (D47's experiment: the module's Occupying names the delivering shuttle, so a role is not
one span). The order's units each run that process as a task (D50), from a release time, by a due date.

Times are integer milliseconds from the line's clock; ``now`` is where a rescheduling stands.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Instance:
    """A resource of the line: its AAS id and its type (the role types it may fill); ``available``: when it is free of
    anything the order does not see (a changeover, another order)."""
    id: str
    type: str
    available: int = 0


@dataclass(frozen=True)
class Role:
    """A planning object of the process, standing for one instance of ``type`` (D47). ``eligible``: the instances it may
    get, where narrower than every instance of the type (a module with the product's liquid loaded)."""
    name: str
    type: str
    eligible: tuple[str, ...] = ()


@dataclass(frozen=True)
class Leaf:
    """A leaf of the graph: the role it runs on (None for a leaf that occupies nothing the scheduler counts), its nominal
    duration, and the durations of the instances that differ from it."""
    path: str
    role: Optional[str] = None
    duration: int = 0
    durations: tuple[tuple[str, int], ...] = ()
    capability: str = ""


@dataclass(frozen=True)
class Precedes:
    """``first`` ends before ``second`` starts, by at least ``min_delay`` and, where given, at most ``max_delay`` (a
    timing limit: stoppered within 5 min of filling)."""
    first: str
    second: str
    min_delay: int = 0
    max_delay: Optional[int] = None


@dataclass(frozen=True)
class Span:
    """``role`` is occupied from ``first``'s start to ``last``'s end (an Occupying to its Releasing)."""
    role: str
    first: str
    last: str


@dataclass(frozen=True)
class Process:
    """One product type's graph as the scheduler assumes it runs. ``assumed``: the outcome it took at each guarded edge,
    (leaf, outcome), kept with the schedule so a different one triggers a new solve."""
    name: str
    roles: tuple[Role, ...]
    leaves: tuple[Leaf, ...]
    precedes: tuple[Precedes, ...] = ()
    spans: tuple[Span, ...] = ()
    assumed: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Progress:
    """What has run of a leaf: its start, and its end once it has ended."""
    leaf: str
    start: int
    end: Optional[int] = None


@dataclass(frozen=True)
class Unit:
    """A task of the order (D50: its IRI) running ``process``. ``release``: not before; ``due``: wanted by (tardiness is
    minimised); ``deadline``: required by. ``assigned``: roles already given an instance (a unit holding a shuttle keeps
    it); ``progress``: the leaves that have started."""
    task: str
    process: str
    release: int = 0
    due: Optional[int] = None
    deadline: Optional[int] = None
    assigned: tuple[tuple[str, str], ...] = ()
    progress: tuple[Progress, ...] = ()


@dataclass(frozen=True)
class Problem:
    instances: tuple[Instance, ...]
    processes: tuple[Process, ...]
    units: tuple[Unit, ...]
    now: int = 0
    wip: Optional[int] = None                       # at most this many units started and not ended at once
    time_limit: float = 10.0                        # seconds per solve


# ── The answer ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Planned:
    """A leaf of a unit as scheduled: its start and end, the instance it runs on, the duration assumed, and why it starts
    then (``reason``: the tight constraint; 4.15's ``exec_planned``)."""
    task: str
    leaf: str
    start: int
    end: int
    instance: Optional[str]
    duration: int
    reason: str


@dataclass(frozen=True)
class Held:
    """A span on an instance: which unit's role holds it, from when to when."""
    task: str
    role: str
    start: int
    end: int


@dataclass(frozen=True)
class Schedule:
    """``status``: optimal, feasible, infeasible or timeout (no solution in the time limit). ``n``: the most units in
    progress at once (the WIP the schedule needs); ``order``: per instance its spans in order, which the controller keeps
    as precedence, not as times (D44). ``conflicts``: when infeasible, the constraints that together cannot hold."""
    status: str
    solve_time: float = 0.0
    objective: Optional[int] = None
    makespan: Optional[int] = None
    n: Optional[int] = None
    assignments: dict = field(default_factory=dict)         # task -> {role: instance}
    planned: tuple[Planned, ...] = ()
    order: dict = field(default_factory=dict)               # instance -> (Held, ...)
    assumed: dict = field(default_factory=dict)             # process -> ((leaf, outcome), ...)
    conflicts: tuple[str, ...] = ()

    @property
    def solved(self) -> bool:
        return self.status in ("optimal", "feasible")
