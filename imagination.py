"""GENESIS 0.5: counterfactual planning over bounded local experiments.

Imagination uses frozen numerical programs; it never invokes a sensor or
actuator. Only a selected, explicitly bounded local experiment is measured.
No OS commands, networking, device control, or arbitrary code execution.
"""
import argparse
import copy
import json
from pathlib import Path
import random
import tempfile
import time
from unittest.mock import patch

import abstraction
import gene
import genesis

MIN_EVIDENCE = 4
MAX_ITERATIONS = 72000
MAX_BYTES = 65536


def init(state):
    return state.setdefault("imagination", {"introduced_at": state["age"],
                                            "episodes": []})


def available_models(state):
    result = {}
    for kind in ("compute", "memory"):
        cause = genesis.FIELDS[kind][0]
        model = state.get("models", {}).get(f"{kind}:{cause}:cpu_ns")
        if not model:
            return None
        p = model["prospective"]
        if p["events"] < MIN_EVIDENCE or p["loss_sum"] >= p["baseline_loss_sum"]:
            return None
        result[kind] = {"program": copy.deepcopy(model["program"]),
                        "created_at": model["created_at"],
                        "future_pairs": p["events"],
                        "mean_relative_error": p["loss_sum"] / p["events"]}
    return result


def validate_actions(actions):
    if not 1 <= len(actions) <= 4:
        raise ValueError("Invalid local plan length")
    totals = {"compute": 0, "memory": 0}
    for action in actions:
        kind, amount = action["kind"], action["amount"]
        if kind not in totals or type(amount) is not int or amount <= 0:
            raise ValueError("Invalid local action")
        totals[kind] += amount
    if totals["compute"] > MAX_ITERATIONS or totals["memory"] > MAX_BYTES:
        raise ValueError("Local experiment budget exceeded")
    return totals


def alternatives(iterations, requested_bytes):
    if (type(iterations) is not int or type(requested_bytes) is not int
            or not 2 <= iterations <= MAX_ITERATIONS
            or not 2 <= requested_bytes <= MAX_BYTES):
        raise ValueError("Invalid workload")
    def action(kind, amount):
        return {"kind": kind, "amount": amount}
    c, m = iterations // 2, requested_bytes // 2
    return {
        "single": [action("compute", iterations), action("memory", requested_bytes)],
        "split_compute": [action("compute", c), action("compute", iterations-c),
                          action("memory", requested_bytes)],
        "split_memory": [action("compute", iterations), action("memory", m),
                         action("memory", requested_bytes-m)],
    }


def imagine(models, iterations, requested_bytes):
    """Pure: returns hypothetical outcomes without changing state or observing."""
    scenarios = []
    for name, actions in alternatives(iterations, requested_bytes).items():
        totals = validate_actions(actions)
        parts = [gene.evaluate(models[a["kind"]]["program"], a["amount"]) for a in actions]
        # A negative CPU duration is physically invalid, not a cheap action.
        valid = all(p >= 0 for p in parts)
        scenarios.append({"name": name, "actions": actions, "totals": totals,
                          "predicted_parts_ns": parts,
                          "predicted_cpu_ns": sum(parts) if valid else None,
                          "valid": valid, "status": "hypothetical"})
    feasible = [s for s in scenarios if s["valid"]]
    if not feasible:
        return None
    selected = min(feasible, key=lambda s: (s["predicted_cpu_ns"],
                                              len(s["actions"]), s["name"]))
    return {"objective": "minimize_predicted_component_cpu_ns",
            "models": copy.deepcopy(models), "scenarios": scenarios,
            "selected": selected["name"],
            "workload": {"iterations": iterations, "requested_bytes": requested_bytes}}


def measure(actions):
    validate_actions(actions)
    start = time.process_time_ns()
    rows = [genesis.observe(a["kind"], a["amount"]) for a in actions]
    outer = time.process_time_ns() - start
    return {"components": rows, "component_cpu_ns": sum(r["cpu_ns"] for r in rows),
            "outer_cpu_ns": outer}


def run(state):
    models = available_models(state)
    if models is None:
        return None
    inner = init(state)
    number = len(inner["episodes"]) + 1
    rng = random.Random(state["identity"] + ":imagination:" + str(number))
    plan = imagine(models, rng.randint(36002, 65000), rng.randint(32770, 60000))
    if plan is None:
        return None
    scenarios = {s["name"]: s for s in plan["scenarios"]}
    selected = scenarios[plan["selected"]]
    # The reference is measured as a separate benchmark, never called imagination.
    names = [selected["name"]]
    if selected["name"] != "single":
        names.append("single")
    rng.shuffle(names)
    measured = {name: measure(scenarios[name]["actions"]) for name in names}
    actual = measured[selected["name"]]["component_cpu_ns"]
    baseline = measured["single"]["component_cpu_ns"]
    for s in plan["scenarios"]:
        s["status"] = "measured" if s["name"] in measured else "hypothetical"
    episode = {"id": number, "after_cycle": state["age"], "plan": plan,
               "measurements": measured, "execution_order": names,
               "selected_relative_error": abstraction.relative_error(
                   selected["predicted_cpu_ns"], actual),
               "selected_minus_reference_ns": actual-baseline,
               "compared_distinct": selected["name"] != "single"}
    inner["episodes"].append(episode)
    # None of these hypothetical or benchmark records trains elementary programs.
    return episode


def step(state):
    event = abstraction.step(state)
    if state["age"] % 4 == 0:
        run(state)
    return event


def summary(state):
    result = abstraction.summary(state)
    inner = init(state)
    episodes = inner["episodes"]
    comparisons = [e for e in episodes if e["compared_distinct"]]
    result["imagination"] = {
        "introduced_at": inner["introduced_at"],
        "planning_episodes": len(episodes),
        "scenarios_considered": sum(len(e["plan"]["scenarios"]) for e in episodes),
        "unexecuted_scenarios": sum(s["status"] == "hypothetical" for e in episodes
                                    for s in e["plan"]["scenarios"]),
        "distinct_reference_comparisons": len(comparisons),
        "selected_faster_than_reference": sum(e["selected_minus_reference_ns"] < 0
                                               for e in comparisons),
        "mean_selected_error": (sum(e["selected_relative_error"] for e in episodes) /
                                len(episodes)) if episodes else None,
    }
    return result


def self_test():
    models = {
        "compute": {"program": ["mul", ["x"], ["x"]], "created_at": 0},
        "memory": {"program": ["add", ["x"], ["c", 100]], "created_at": 0},
    }
    before = copy.deepcopy(models)
    with patch.object(genesis, "observe", side_effect=AssertionError("imagination touched reality")):
        plan = imagine(models, 100, 200)
    assert models == before
    assert plan["selected"] == "split_compute"
    assert all(s["totals"] == {"compute": 100, "memory": 200} for s in plan["scenarios"])
    assert all(s["status"] == "hypothetical" for s in plan["scenarios"])
    assert plan["scenarios"][0]["predicted_cpu_ns"] == 10300
    assert plan["scenarios"][1]["predicted_cpu_ns"] == 5300
    invalid = copy.deepcopy(models)
    invalid["memory"]["program"] = ["c", -1]
    assert imagine(invalid, 100, 200) is None
    try:
        imagine(models, MAX_ITERATIONS+1, 200)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid budget accepted")
    state = genesis.fresh()
    for kind, m in models.items():
        cause = genesis.FIELDS[kind][0]
        state.setdefault("models", {})[f"{kind}:{cause}:cpu_ns"] = dict(
            m, experiment=kind, cause=cause, effect="cpu_ns", baseline=["c", 1],
            prospective={"events": 4, "loss_sum": 0., "baseline_loss_sum": 4., "last_event": 0})
    # Deterministic measurement fixture for comparing alternatives.
    def fixture(kind, n):
        value = n*n if kind == "compute" else n+100
        return {"cpu_ns": value}
    with patch.object(genesis, "observe", side_effect=fixture) as mock:
        episode = run(state)
        assert mock.call_count == 5
    assert episode["selected_relative_error"] == 0
    assert episode["selected_minus_reference_ns"] < 0
    assert not state["observations"] and state["age"] == 0
    assert summary(state)["imagination"]["unexecuted_scenarios"] == 1
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "state.json"
        genesis.save(path, state)
        assert summary(genesis.load(path)) == summary(state)
    real = genesis.fresh()
    for _ in range(4):
        abstraction.step(real)
    init(real)
    for _ in range(36):
        step(real)
    assert real["age"] == 40
    assert init(real)["introduced_at"] == 4
    assert len(real["models"]) == 4
    print("PASS: pure imagination, comparable workload, budget validation, real/imagined separation, persistence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--state", type=Path, default=Path("genesis-state.json"))
    parser.add_argument("--lesson", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not 0 <= args.steps <= 200:
        parser.error("--steps must be in 0..200")
    state = genesis.load(args.state)
    init(state)
    if args.lesson:
        genesis.teach(state, json.loads(args.lesson.read_text(encoding="utf-8")))
        genesis.save(args.state, state)
    for _ in range(args.steps):
        step(state)
        genesis.save(args.state, state)
    print(json.dumps(summary(state), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
