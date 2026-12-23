# pddl-planner

The production planner of AASPIRE: from the AASs of a product and the line's resources it plans how one unit is made and
writes the plan as the process graph of a Process AAS (`ProcessStructures/Main`), which bt-controller schedules and runs.

- **`pddl_planner/execution` is the planner in use**, on the execution model (aas-model's `docs/execution-model.md`). The order
  manager (aaspire-tools' `modorder`) calls it for each order: `python aas.py up --orders` in deploy.
- `step0_validation` to `step7_process_aas_publishing` are the older pipeline from AP2030-UNS (`Planner/`, moved here with its
  history on 26 Nov 2026): FOND planning to a behaviour tree. Nothing in the stack uses it. It still needs `packml_runtime`
  ([station-simulator](https://github.com/AAU-AASPIRE/station-simulator)).

Both plan through Unified Planning (`third_party/unified-planning`, a fork with non-deterministic planning).

| Where | What |
| --- | --- |
| `pddl_planner/step0_validation` … `step7_process_aas_publishing` | The pipeline, one package per step (`Planner.` in AP2030-UNS) |
| `pddl_planner/execution` | The planner in use; reads the AASs with aaspire-tools' `modplan.execution`. `problem.py`: the line's problem (PDDL 2.1, numeric) with its LossReport, solved by ENHSP, and the plans from each other outcome on; `goal.py`, `sequence.py`: the goal and the order of the steps, from the Bill of Process; `share.py`: steps two branches have in common; `export.py`: the process graph; `replay.py`: every graph run through every outcome before it is written |
| `pddl_planner/production_planner_service.py` | The service: planning requests over MQTT |
| `pddl_planner/templates/`, `pddl_planner/bt_simulation/` | BT templates, simulating a tree |
| `examples/`, `experiments/`, `output/` | Examples, the evaluation's experiments, their output |
| `tests/` | The tests (`python -m pytest tests`) |
| `deployment/` | Its image and compose file |

```bash
git clone --recurse-submodules https://github.com/AAU-AASPIRE/pddl-planner.git
CMAKE_POLICY_VERSION_MINIMUM=3.5 python third_party/unified-planning/unified_planning/engines/up_pr2/pr2/build.py release64   # PR2, the FOND solver (the variable for CMake 4)
python -m pytest tests                     # station-simulator beside this repository, for packml_runtime
```

Without PR2 built, the three tests of `test_solve_facade.py` that solve with it fail.

Part of [AASPIRE](https://github.com/AAU-AASPIRE/aaspire).
