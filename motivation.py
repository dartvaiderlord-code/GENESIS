"""GENESIS 0.6: evidence-driven research intentions.

Goals concern only built-in local scientific measurements. No network,
system commands, resource acquisition, self-preservation or external actions.
"""
import argparse
import copy
import json
from pathlib import Path
import tempfile

import abstraction
import genesis
import imagination
import research
import selfmodel

GOAL_STEPS = 4
MIN_EVIDENCE = 8
FAIRNESS_WINDOW = 8


def init(state):
    return state.setdefault("motivation", {"introduced_at": state["age"],
                                          "next_id": 1, "active": None,
                                          "history": [], "last_served": {}})


def knowledge(state, kind, effect):
    cause = genesis.FIELDS[kind][0]
    key = f"{kind}:{cause}:{effect}"
    model = state.get("models", {}).get(key)
    if not model:
        return {"relation": key, "version": None, "pairs": 0,
                "mean_error": None, "baseline_error": None}
    p = model["prospective"]
    n = p["events"]
    return {"relation": key, "version": model["created_at"], "pairs": n,
            "mean_error": p["loss_sum"]/n if n else None,
            "baseline_error": p["baseline_loss_sum"]/n if n else None}


def opportunities(state):
    inner = init(state)
    result = []
    counts = {kind: 0 for kind in genesis.FIELDS}
    for e in state["observations"]:
        if e["experiment"] in counts:
            counts[e["experiment"]] += 1
    for kind, fields in sorted(genesis.FIELDS.items()):
        last = inner["last_served"].get(kind, inner["introduced_at"])
        idle = max(0, state["age"] - last)
        for effect in fields[1:]:
            k = knowledge(state, kind, effect)
            if k["version"] is None:
                reason, priority = "discover_model", 3
                uncertainty = float(max(0, 12-counts[kind]))
            elif k["pairs"] < MIN_EVIDENCE:
                reason, priority = "collect_independent_evidence", 2
                uncertainty = float(MIN_EVIDENCE-k["pairs"])
            else:
                reason, priority = "investigate_prediction_error", 1
                uncertainty = min(10.0, k["mean_error"])
            result.append({"kind": kind, "effect": effect, "reason": reason,
                           "priority": priority, "uncertainty": uncertainty,
                           "idle_cycles": idle, "observation_count": counts[kind],
                           "knowledge": k})
    return result


def rank(c):
    return (-int(c["idle_cycles"] >= FAIRNESS_WINDOW),
            -c["priority"], -c["uncertainty"],
            c["observation_count"], -c["idle_cycles"], c["kind"], c["effect"])


def choose(state, focus=None):
    inner = init(state)
    if inner["active"] is not None:
        return inner["active"]
    candidates = opportunities(state)
    if focus is None:
        target = min(candidates, key=rank)
    else:
        matches = [c for c in candidates if (c["kind"], c["effect"]) == focus]
        if len(matches) != 1:
            raise ValueError("Invalid local focus")
        target = matches[0]
        if any(c["idle_cycles"] >= FAIRNESS_WINDOW for c in candidates) and target["idle_cycles"] < FAIRNESS_WINDOW:
            raise ValueError("Focus violates research fairness")
    goal = {"id": inner["next_id"], "created_at": state["age"],
            "kind": target["kind"], "effect": target["effect"],
            "reason": target["reason"], "objective": "collect_fresh_local_evidence",
            "before": copy.deepcopy(target["knowledge"]),
            "target_pairs": GOAL_STEPS, "observations": [],
            "alternatives": copy.deepcopy(candidates), "status": "active"}
    inner["next_id"] += 1
    inner["active"] = goal
    return goal


def account(state, goal, event, episode):
    if event["experiment"] != goal["kind"] or episode["observation_ref"] != event["id"]:
        raise ValueError("Goal and observation do not match")
    if event["id"] <= goal["created_at"] or (
            goal["observations"] and event["id"] <= goal["observations"][-1]["event"]):
        raise ValueError("Goal evidence must be fresh and unique")
    key = goal["before"]["relation"]
    forecast = episode["predictions"].get(key)
    outcome = episode["outcomes"].get(key)
    goal["observations"].append({
        "event": event["id"], "forecast_version": forecast["model_created_at"] if forecast else None,
        "relative_error": outcome["relative_error"] if outcome else None,
    })
    inner = init(state)
    inner["last_served"][goal["kind"]] = event["id"]
    if len(goal["observations"]) >= goal["target_pairs"]:
        goal["status"] = "completed"
        goal["finished_at"] = event["id"]
        goal["after"] = knowledge(state, goal["kind"], goal["effect"])
        # Completion is collection of evidence, not proof of knowledge gain.
        errors = [o["relative_error"] for o in goal["observations"]
                  if o["relative_error"] is not None]
        goal["measured_prediction_count"] = len(errors)
        goal["mean_new_prediction_error"] = sum(errors)/len(errors) if errors else None
        inner["history"].append(goal)
        inner["active"] = None


def step(state):
    goal = choose(state)
    event = selfmodel.step(state, kind=goal["kind"])
    episode = state["self_model"]["episodes"][-1]
    if state["age"] % 4 == 0:
        research.update_models(state)
        selfmodel.start_challenges(state)
        abstraction.run_composite(state)
        imagination.run(state)
    account(state, goal, event, episode)
    return event


def summary(state):
    result = imagination.summary(state)
    inner = init(state)
    history = inner["history"]
    result["motivation"] = {
        "introduced_at": inner["introduced_at"],
        "active_goal": copy.deepcopy(inner["active"]),
        "completed_goals": len(history),
        "goal_reasons": {reason: sum(g["reason"] == reason for g in history)
                         for reason in ("discover_model", "collect_independent_evidence",
                                        "investigate_prediction_error")},
        "observations_by_domain": {kind: sum(len(g["observations"]) for g in history
                                             if g["kind"] == kind)
                                   for kind in genesis.FIELDS},
        "recent_goals": copy.deepcopy(history[-10:]),
    }
    return result


def self_test():
    state = genesis.fresh()
    first = choose(state)
    assert first["reason"] == "discover_model"
    assert choose(state) is first
    for _ in range(2):
        step(state)
    assert first["status"] == "active" and len(first["observations"]) == 2
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "state.json"
        genesis.save(path, state)
        state = genesis.load(path)
        assert choose(state)["id"] == first["id"]
        assert len(choose(state)["observations"]) == 2
        for _ in range(30):
            step(state)
        assert state["age"] == 32
        inner = init(state)
        assert len(inner["history"]) == 8 and inner["active"] is None
        ids = [o["event"] for g in inner["history"] for o in g["observations"]]
        assert ids == list(range(1, 33))
        by_id = {e["id"]: e for e in state["observations"]}
        for g in inner["history"]:
            assert len(g["observations"]) == GOAL_STEPS
            assert g["status"] == "completed"
            assert all(by_id[o["event"]]["experiment"] == g["kind"] for o in g["observations"])
        assert set(g["kind"] for g in inner["history"]) == set(genesis.FIELDS)
        assert len(state["models"]) == 4
        genesis.save(path, state)
        assert summary(genesis.load(path)) == json.loads(json.dumps(summary(state)))
    legacy = genesis.fresh()
    for _ in range(4):
        imagination.step(legacy)
    assert init(legacy)["introduced_at"] == 4
    step(legacy)
    assert choose(legacy)["observations"][0]["event"] == 5
    assert len(legacy["self_model"]["episodes"]) == 5
    # Controlled epistemic ranking: fully tested models with a larger error
    # generate an investigation, without rewarding or fabricating observations.
    synthetic = genesis.fresh()
    for kind, fields in genesis.FIELDS.items():
        for effect in fields[1:]:
            synthetic.setdefault("models", {})[f"{kind}:{fields[0]}:{effect}"] = {
                "created_at": 0, "prospective": {"events": 8,
                "loss_sum": 6.0 if kind == "memory" and effect == "cpu_ns" else 0.5,
                "baseline_loss_sum": 8.0}}
    g = choose(synthetic)
    assert g["kind"] == "memory" and g["effect"] == "cpu_ns"
    assert g["reason"] == "investigate_prediction_error"
    assert not synthetic["observations"] and synthetic["age"] == 0
    print("PASS: goal formation, fresh evidence, fairness, persistence, legacy compatibility")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=64)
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
