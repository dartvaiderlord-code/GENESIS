"""GENESIS 0.4: typed composition and transfer to new local experiments.

A composite hypothesis reuses frozen elementary programs without fitting
to the composite outcomes. Only predefined local measurements are available.
"""
import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
import random
import tempfile
import time

import gene
import genesis
import research
import selfmodel

MIN_EVIDENCE = 4


def init(state):
    return state.setdefault("abstraction", {"introduced_at": state["age"],
                                           "concepts": {}, "episodes": []})


def discover(state):
    """Group models by compatible output meaning, not just numerical units."""
    eligible = {}
    for key, model in sorted(state.get("models", {}).items()):
        # CPU duration of an elementary action is additive for sequential actions.
        # Wall time and memory sizes are intentionally not treated as equivalent.
        if model["effect"] != "cpu_ns" or model["experiment"] not in genesis.FIELDS:
            continue
        p = model["prospective"]
        if p["events"] < MIN_EVIDENCE or p["loss_sum"] >= p["baseline_loss_sum"]:
            continue
        eligible[model["experiment"]] = (key, model)
    inner = init(state)
    for left, right in itertools.combinations_with_replacement(sorted(eligible), 2):
        members = []
        for kind in (left, right):
            key, m = eligible[kind]
            members.append({"key": key, "experiment": kind, "cause": m["cause"],
                            "created_at": m["created_at"],
                            "program": copy.deepcopy(m["program"]),
                            "baseline": copy.deepcopy(m["baseline"])})
        signature = json.dumps(members, sort_keys=True, separators=(",", ":"))
        ident = hashlib.sha256(signature.encode()).hexdigest()
        if ident not in inner["concepts"]:
            inner["concepts"][ident] = {
                "id": ident, "operation": "sequential_cpu_duration_sum",
                "unit": "ns", "members": members, "introduced_at": state["age"],
                "checks": 0, "error_sum": 0.0, "baseline_error_sum": 0.0,
                "envelope_error_sum": 0.0,
            }
    # Keep historical concepts, but schedule only current eligible versions.
    return [c for c in inner["concepts"].values()
            if all(m["experiment"] in eligible and
                   eligible[m["experiment"]][1]["created_at"] == m["created_at"] and
                   json.dumps(eligible[m["experiment"]][1]["program"]) == json.dumps(m["program"]) and
                   json.dumps(eligible[m["experiment"]][1]["baseline"]) == json.dumps(m["baseline"])
                   for m in c["members"])]


def predict(concept, amounts):
    if len(amounts) != len(concept["members"]):
        raise ValueError("Action count must match concept arity")
    parts = [gene.evaluate(m["program"], n) for m, n in zip(concept["members"], amounts)]
    baseline = [gene.evaluate(m["baseline"], n) for m, n in zip(concept["members"], amounts)]
    return {"parts": parts, "total": sum(parts), "baseline": sum(baseline)}


def relative_error(prediction, actual):
    return abs(prediction - actual) / max(1, abs(actual))


def run_composite(state):
    inner = init(state)
    candidates = discover(state)
    if not candidates:
        return None
    # Prefer unexplored concepts, then mixed-domain transfer.
    concept = min(candidates, key=lambda c: (c["checks"],
                  len({m["experiment"] for m in c["members"]}) == 1, c["id"]))
    number = len(inner["episodes"]) + 1
    rng = random.Random(state["identity"] + ":composition:" + str(number))
    amounts = [rng.randint(18001, 36000) if m["experiment"] == "compute"
               else rng.randint(16385, 32768) for m in concept["members"]]
    forecast = predict(concept, amounts)
    start = time.process_time_ns()
    measurements = [genesis.observe(m["experiment"], n)
                    for m, n in zip(concept["members"], amounts)]
    envelope = time.process_time_ns() - start
    actual = sum(m["cpu_ns"] for m in measurements)
    error = relative_error(forecast["total"], actual)
    base_error = relative_error(forecast["baseline"], actual)
    envelope_error = relative_error(forecast["total"], envelope)
    episode = {"id": number, "after_cycle": state["age"], "concept": concept["id"],
               "amounts": amounts, "forecast": forecast, "measurements": measurements,
               "actual_component_sum_ns": actual, "actual_outer_cpu_ns": envelope,
               "relative_error": error, "baseline_error": base_error,
               "outer_relative_error": envelope_error}
    inner["episodes"].append(episode)
    concept["checks"] += 1
    concept["error_sum"] += error
    concept["baseline_error_sum"] += base_error
    concept["envelope_error_sum"] += envelope_error
    # Composite observations do not enter the elementary training set.
    return episode


def step(state):
    event = selfmodel.step(state)
    if state["age"] % 4 == 0:
        research.update_models(state)
        selfmodel.start_challenges(state)
        run_composite(state)
    return event


def summary(state):
    inner = init(state)
    result = selfmodel.summary(state)
    result["abstraction"] = {
        "introduced_at": inner["introduced_at"],
        "composite_episodes": len(inner["episodes"]),
        "concepts": [{
            "id": c["id"], "operation": c["operation"],
            "members": [m["key"] for m in c["members"]],
            "source_versions": [m["created_at"] for m in c["members"]],
            "checks": c["checks"],
            "mean_error": c["error_sum"] / c["checks"] if c["checks"] else None,
            "baseline_error": c["baseline_error_sum"] / c["checks"] if c["checks"] else None,
            "outer_mean_error": c["envelope_error_sum"] / c["checks"] if c["checks"] else None,
        } for c in sorted(inner["concepts"].values(), key=lambda c: c["id"])]
    }
    return result


def self_test():
    state = genesis.fresh()
    init(state)
    # Controlled evidence and frozen programs, independent of host timing.
    for kind, factor in (("compute", 2), ("memory", 3)):
        cause = genesis.FIELDS[kind][0]
        state.setdefault("models", {})[f"{kind}:{cause}:cpu_ns"] = {
            "experiment": kind, "cause": cause, "effect": "cpu_ns", "created_at": 0,
            "program": ["mul", ["x"], ["c", factor]], "baseline": ["c", 1],
            "prospective": {"events": 4, "loss_sum": 0., "baseline_loss_sum": 4., "last_event": 0}}
    concepts = discover(state)
    assert len(concepts) == 3
    mixed = next(c for c in concepts if len({m["experiment"] for m in c["members"]}) == 2)
    assert predict(mixed, [10, 20]) == {"parts": [20, 60], "total": 80, "baseline": 2}
    assert relative_error(80, 80) == 0
    key = "compute:iterations:cpu_ns"
    state["models"][key]["program"][2][1] = 4
    state["models"][key]["created_at"] = 1
    assert predict(mixed, [10, 20])["total"] == 80
    assert len(discover(state)) == 3
    assert len(init(state)["concepts"]) == 5
    old_age = state["age"]
    event = run_composite(state)
    assert event and event["actual_component_sum_ns"] == sum(m["cpu_ns"] for m in event["measurements"])
    assert state["age"] == old_age and not state["observations"]
    assert summary(state)["abstraction"]["composite_episodes"] == 1
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "state.json"
        genesis.save(path, state)
        assert summary(genesis.load(path)) == summary(state)
    # End-to-end compatibility from an earlier state; no assumption about noisy CPU timing.
    real = genesis.fresh()
    for _ in range(4):
        selfmodel.step(real)
    init(real)
    for _ in range(32):
        step(real)
    assert real["age"] == 36 and len(real["self_model"]["episodes"]) == 36
    assert init(real)["introduced_at"] == 4
    assert len(real["models"]) == 4
    print("PASS: typed composition, frozen source versions, transfer, persistence and compatibility")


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
