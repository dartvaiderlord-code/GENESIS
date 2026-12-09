"""GENESIS 0.1: local, symbolic developmental cognition experiment."""
import argparse
import json
import os
import platform
import random
import sys
import time
import uuid
from pathlib import Path

FIELDS = {
    "compute": ("iterations", "cpu_ns", "wall_ns"),
    "memory": ("requested_bytes", "buffer_bytes", "cpu_ns"),
}
RELATIONS = ("increases", "decreases", "unchanged")


def fresh():
    return {"version": 1, "identity": str(uuid.uuid4()),
            "born": time.time(), "age": 0, "observations": [],
            "rules": {}, "lessons": [], "body": {}}


def body():
    return {"platform": platform.system(), "architecture": platform.machine(),
            "logical_cpus": os.cpu_count(), "process_cpu_ns": time.process_time_ns(),
            "python": platform.python_version()}


def load(path):
    if not path.exists():
        return fresh()
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("version") != 1:
        raise ValueError("Unsupported state version")
    return state


def save(path, state):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def observe(kind, amount):
    start = time.process_time_ns()
    wall = time.perf_counter_ns()
    if kind == "compute":
        value = 0
        for i in range(amount):
            value = (value * 31 + i) & 0xFFFFFFFF
        result = {"iterations": amount, "checksum": value}
    elif kind == "memory":
        buffer = bytearray(amount)
        result = {"requested_bytes": amount, "buffer_bytes": sys.getsizeof(buffer)}
    else:
        raise ValueError("Unknown experiment")
    result["cpu_ns"] = time.process_time_ns() - start
    result["wall_ns"] = time.perf_counter_ns() - wall
    return result


def compare(a, b):
    return "increases" if b > a else "decreases" if b < a else "unchanged"


def add_rule(state, kind, cause, effect, relation, origin):
    if kind not in FIELDS or cause != FIELDS[kind][0] or effect not in FIELDS[kind][1:]:
        raise ValueError("Unsupported experimental variables")
    if relation not in RELATIONS:
        raise ValueError("Unsupported relation")
    key = ":".join((kind, cause, effect, relation))
    if key not in state["rules"]:
        state["rules"][key] = {
            "experiment": kind, "cause": cause, "effect": effect,
            "relation": relation, "origin": origin, "created_at": state["age"],
            "supports": 0, "contradictions": 0, "last_test": None,
        }
    return key


def teach(state, lesson):
    key = add_rule(state, lesson["experiment"], lesson["cause"],
                   lesson["effect"], lesson["relation"], "teacher")
    state["lessons"].append({"at": state["age"], "hypothesis": key})
    return key


def record(state, kind, low, high):
    cause = FIELDS[kind][0]
    if low[cause] >= high[cause]:
        raise ValueError("Intervention must increase independent variable")
    state["age"] += 1
    tick = state["age"]
    event = {"id": tick, "time": time.time(), "experiment": kind,
             "low": low, "high": high}
    state["observations"].append(event)
    # Test pre-existing hypotheses on fresh data before inducing new ones.
    for rule in state["rules"].values():
        if rule["experiment"] == kind:
            actual = compare(low[rule["effect"]], high[rule["effect"]])
            field = "supports" if actual == rule["relation"] else "contradictions"
            rule[field] += 1
            rule["last_test"] = tick
    # Discover explicit candidate rules from observed comparisons.
    for effect in FIELDS[kind][1:]:
        add_rule(state, kind, cause, effect,
                 compare(low[effect], high[effect]), "observation")
    return event


def experiment(state, kind=None):
    if kind is None:
        kind = ("compute", "memory")[state["age"] % 2]
    if kind not in FIELDS:
        raise ValueError("Unknown experiment")
    rng = random.Random(state["identity"] + ":" + str(state["age"]))
    if kind == "compute":
        small = rng.randint(8_000, 18_000)
        large = small * 4
    else:
        small = rng.randint(4096, 16384)
        large = small * 4
    amounts = [small, large]
    rng.shuffle(amounts)
    samples = {n: observe(kind, n) for n in amounts}
    state["body"] = body()
    return record(state, kind, samples[small], samples[large])


def status(state):
    print("GENESIS", state["identity"], "| cycle", state["age"])
    print("Host:", json.dumps(state["body"], ensure_ascii=False))
    for key, rule in sorted(state["rules"].items()):
        yes, no = rule["supports"], rule["contradictions"]
        print(f"{key}: evidence +{yes}/-{no} [{rule['origin']}]")
    print("Observations:", len(state["observations"]), "| teacher lessons:", len(state["lessons"]))


def self_test():
    import tempfile
    s = fresh()
    a = {"iterations": 1, "cpu_ns": 10, "wall_ns": 10}
    b = {"iterations": 2, "cpu_ns": 20, "wall_ns": 30}
    record(s, "compute", a, b)
    key = "compute:iterations:cpu_ns:increases"
    assert s["rules"][key]["supports"] == 0
    record(s, "compute", a, b)
    assert s["rules"][key]["supports"] == 1
    record(s, "compute", a, dict(b, cpu_ns=5))
    assert s["rules"][key]["contradictions"] == 1
    assert s["rules"][key]["last_test"] == 3
    k = teach(s, {"experiment": "memory", "cause": "requested_bytes",
                  "effect": "buffer_bytes", "relation": "increases"})
    assert s["rules"][k]["supports"] == 0
    try:
        teach(s, {"experiment": "invalid", "cause": "x", "effect": "y", "relation": "increases"})
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid lesson accepted")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "state.json"
        save(path, s)
        assert load(path) == s
    actual = fresh()
    for _ in range(4):
        experiment(actual)
    assert actual["age"] == 4 and len(actual["observations"]) == 4
    assert actual["rules"]["memory:requested_bytes:buffer_bytes:increases"]["supports"] == 1
    print("PASS: induction, refutation, teaching, persistence, real experiments")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--state", type=Path, default=Path("genesis-state.json"))
    parser.add_argument("--lesson", type=Path)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not 0 <= args.steps <= 1000:
        parser.error("--steps must be in 0..1000")
    state = load(args.state)
    if args.lesson:
        print("Teacher hypothesis:", teach(state, json.loads(args.lesson.read_text(encoding="utf-8"))))
        save(args.state, state)
    for _ in range(args.steps):
        event = experiment(state)
        print(f"Cycle {event['id']}: {event['experiment']}")
        save(args.state, state)
    status(state)


if __name__ == "__main__":
    main()
