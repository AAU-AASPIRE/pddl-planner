"""The scheduler as a service of its own process, which bt-controller calls (execution plan 4.14 step 8; D47): a problem in
JSON in, a schedule in JSON out.

    python -m pddl_planner.schedule.service --port 8095
    POST /schedule  {"instances": [...], "processes": [...], "units": [...], "now": 0, "wip": null, "time_limit": 10}

The JSON is the dataclasses of ``model`` field by field, tuples as arrays (pairs as two-element arrays). The answer's
``planned`` and ``order`` hold the reason for each start (4.15's ``exec_planned``); the controller keeps the answer in
its journal and the order on each instance as precedence (D44).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .model import Instance, Leaf, Precedes, Problem, Process, Progress, Role, Schedule, Span, Unit
from .solve import solve


def problem_from_json(data: dict) -> Problem:
    def pairs(items) -> tuple:
        return tuple(tuple(x) for x in items or ())

    processes = tuple(Process(
        p["name"],
        roles=tuple(Role(r["name"], r["type"], tuple(r.get("eligible", ()))) for r in p.get("roles", ())),
        leaves=tuple(Leaf(x["path"], x.get("role"), int(x.get("duration", 0)), pairs(x.get("durations")),
                          x.get("capability", "")) for x in p.get("leaves", ())),
        precedes=tuple(Precedes(x["first"], x["second"], int(x.get("min_delay", 0)), x.get("max_delay"))
                       for x in p.get("precedes", ())),
        spans=tuple(Span(x["role"], x["first"], x["last"]) for x in p.get("spans", ())),
        assumed=pairs(p.get("assumed"))) for p in data.get("processes", ()))
    units = tuple(Unit(
        u["task"], u["process"], int(u.get("release", 0)), u.get("due"), u.get("deadline"), pairs(u.get("assigned")),
        tuple(Progress(r["leaf"], int(r["start"]), r.get("end")) for r in u.get("progress", ())))
        for u in data.get("units", ()))
    instances = tuple(Instance(i["id"], i["type"], int(i.get("available", 0))) for i in data.get("instances", ()))
    return Problem(instances, processes, units, int(data.get("now", 0)), data.get("wip"),
                   float(data.get("time_limit", 10.0)))


def schedule_to_json(schedule: Schedule) -> dict:
    found = dataclasses.asdict(schedule)
    found["order"] = {i: [dataclasses.asdict(h) for h in held] for i, held in schedule.order.items()}
    found["assumed"] = {p: [list(x) for x in a] for p, a in schedule.assumed.items()}
    return found


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:                                      # noqa: N802 (http.server's name)
        if self.path.rstrip("/") != "/schedule":
            return self._send(404, {"error": f"no {self.path}"})
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            problem = problem_from_json(data)
        except (ValueError, KeyError, TypeError) as error:
            return self._send(400, {"error": f"not a problem: {error!r}"})
        self._send(200, schedule_to_json(solve(problem)))

    def do_GET(self) -> None:                                       # noqa: N802
        if self.path.rstrip("/") == "/health":
            return self._send(200, {"status": "ok"})
        self._send(404, {"error": f"no {self.path}"})

    def _send(self, code: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args) -> None:              # noqa: A002
        pass


def serve(host: str = "0.0.0.0", port: int = 8095) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), _Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="The scheduler (CP-SAT) as a service for bt-controller.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8095)
    args = parser.parse_args()
    server = serve(args.host, args.port)
    print(f"scheduler on {args.host}:{server.server_port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
