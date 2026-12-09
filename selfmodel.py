"""GENESIS 0.3: autobiographical experience and testable self-model.

Local experiments only. Predictions are created before interventions and
never treated as observations. No device-control or networking primitives.
"""
import argparse
import copy
import json
from pathlib import Path
import random
import tempfile
import time

import gene
import genesis
import research


def init(state):
    return state.setdefault("self_model", {
        "introduced_at": state["age"], "episodes": [],
        "model_history": {}, "challengers": {}, "last_trial": {},
    })


def plan(state, kind):
    rng = random.Random(state["identity"] + ":self:" + str(state["age"]))
    low = rng.randint(8000, 18000) if kind == "compute" else rng.randint(4096, 16384)
    high = low * rng.choice((2, 3, 4))
    return {"experiment": kind, "low": low, "high": high}


def predictions(state, action):
    result = {}
    kind = action["experiment"]
    for key, model in state.get("models", {}).items():
        if model["experiment"] != kind:
            continue
        tree = model["program"]
        result[key] = {"model_created_at": model["created_at"],
                       "effect": model["effect"],
                       "low": gene.evaluate(tree, action["low"]),
                       "high": gene.evaluate(tree, action["high"])}
    return result


def compare_predictions(predicted, event):
    return {key: {"observed_low": event["low"][p["effect"]],
                  "observed_high": event["high"][p["effect"]],
                  "relative_error": sum(
                      abs(p[side]-event[side][p["effect"]]) /
                      max(1, abs(event[side][p["effect"]]))
                      for side in ("low", "high")) / 2}
            for key, p in predicted.items()}


def model_error(model, event):
    rows = gene.pairs([event], model["experiment"], model["cause"], model["effect"])
    return gene.loss(model["program"], rows)


def challenge_observe(state, event):
    inner = init(state)
    for key, trial in list(inner["challengers"].items()):
        if trial["model"]["experiment"] != event["experiment"]:
            continue
        if event["id"] <= trial["last_event"]:
            continue
        incumbent = state["models"][key]
        challenger = trial["model"]
        old_error = model_error(incumbent, event)
        new_error = model_error(challenger, event)
        baseline_error = model_error(dict(challenger, program=challenger["baseline"]), event)
        trial["checks"].append({"event": event["id"], "incumbent": old_error,
                                "candidate": new_error, "baseline": baseline_error})
        trial["last_event"] = event["id"]
        p = challenger["prospective"]
        p["events"] += 1
        p["loss_sum"] += new_error
        p["baseline_loss_sum"] += baseline_error
        p["last_event"] = event["id"]
        if len(trial["checks"]) < 8:
            continue
        old = sum(c["incumbent"] for c in trial["checks"])
        new = sum(c["candidate"] for c in trial["checks"])
        baseline = sum(c["baseline"] for c in trial["checks"])
        # Fresh paired observations, never used to fit either program.
        promote = old > 0 and new <= .9 * old and new < baseline
        trial["accepted"] = promote
        trial["finished_at"] = event["id"]
        if promote:
            trial["previous_model"] = copy.deepcopy(incumbent)
            state["models"][key] = challenger
        inner["model_history"].setdefault(key, []).append(copy.deepcopy(trial))
        inner["last_trial"][key] = event["id"]
        del inner["challengers"][key]


def start_challenges(state):
    inner = init(state)
    for key, incumbent in sorted(state.get("models", {}).items()):
        if key in inner["challengers"]:
            continue
        after = max(incumbent["created_at"], inner["last_trial"].get(key, 0))
        data = [e for e in state["observations"] if e["experiment"] == incumbent["experiment"]]
        if sum(e["id"] > after for e in data) < 12:
            continue
        candidate = gene.evolve(data[-48:], incumbent["experiment"],
                                incumbent["cause"], incumbent["effect"],
                                seed=state["identity"] + key + str(state["age"]))
        inner["last_trial"][key] = state["age"]
        if candidate is None:
            continue
        if json.dumps(candidate["program"]) == json.dumps(incumbent["program"]):
            continue
        candidate.update(experiment=incumbent["experiment"], cause=incumbent["cause"],
                         effect=incumbent["effect"], created_at=state["age"],
                         prospective={"events": 0, "loss_sum": 0.0,
                                      "baseline_loss_sum": 0.0, "last_event": state["age"]})
        inner["challengers"][key] = {"model": candidate, "started_at": state["age"],
                                     "last_event": state["age"], "checks": []}


def step(state, kind=None):
    inner = init(state)
    if kind is None:
        kind = research.select_task(state)
    if kind not in genesis.FIELDS:
        raise ValueError("Unknown local experiment")
    action = plan(state, kind)
    before = genesis.body()
    forecast = predictions(state, action)
    # A passive snapshot is not a prediction and is not an intervention.
    now = time.time()
    rng = random.Random(state["identity"] + ":order:" + str(state["age"]))
    amounts = [action["low"], action["high"]]
    rng.shuffle(amounts)
    samples = {n: genesis.observe(kind, n) for n in amounts}
    event = genesis.record(state, kind, samples[action["low"]], samples[action["high"]])
    after = genesis.body()
    state["body"] = after
    research.prospective(state, event)
    challenge_observe(state, event)
    inner["episodes"].append({
        "event": event["id"], "planned_at": now, "completed_at": time.time(),
        "identity": state["identity"],
        "action": action, "execution_order": amounts,
        "passive_before": before, "passive_after": after,
        "predictions": forecast, "outcomes": compare_predictions(forecast, event),
        "observation_ref": event["id"],
    })
    return event


def summary(state):
    inner = init(state)
    episodes = inner["episodes"]
    models = state.get("models", {})
    evidence = []
    for key, model in sorted(models.items()):
        p = model["prospective"]
        n = p["events"]
        evidence.append({"relation": key, "program": model["program"],
                         "future_pairs": n,
                         "mean_error": p["loss_sum"]/n if n else None,
                         "baseline_error": p["baseline_loss_sum"]/n if n else None})
    return {"identity": state["identity"], "age": state["age"],
            "history_from_cycle": inner["introduced_at"],
            "autobiographical_episodes": len(episodes),
            "past_cycles_without_episodes": inner["introduced_at"],
            "predicted_episodes": sum(bool(e["predictions"]) for e in episodes),
            "body": state["body"], "models": evidence,
            "active_challenges": len(inner["challengers"]),
            "finished_challenges": sum(map(len, inner["model_history"].values())),
            "accepted_challenges": sum(t["accepted"] for trials in inner["model_history"].values()
                                       for t in trials)}


def self_test():
    state = genesis.fresh()
    for _ in range(4):
        research.research_step(state)
    assert init(state)["introduced_at"] == 4
    for _ in range(20):
        step(state)
    assert len(state["self_model"]["episodes"]) == 20
    assert len(research.update_models(state)) == 4
    event = step(state)
    episode = state["self_model"]["episodes"][-1]
    assert episode["observation_ref"] == event["id"] == 25
    assert episode["identity"] == state["identity"]
    assert episode["predictions"] and episode["outcomes"]
    assert all(v["model_created_at"] < event["id"] for v in episode["predictions"].values())
    assert summary(state)["past_cycles_without_episodes"] == 4
    # Controlled promotion test: old model constant 10, candidate predicts x.
    s = genesis.fresh()
    i = init(s)
    key = "memory:requested_bytes:buffer_bytes"
    model = {"experiment": "memory", "cause": "requested_bytes", "effect": "buffer_bytes",
             "program": ["c", 10], "baseline": ["c", 10], "created_at": 0,
             "prospective": {"events": 0, "loss_sum": 0., "baseline_loss_sum": 0., "last_event": 0}}
    s["models"] = {key: model}
    challenger = copy.deepcopy(model)
    challenger["program"] = ["x"]
    i["challengers"][key] = {"model": challenger, "started_at": 0, "last_event": 0, "checks": []}
    for n in range(1, 9):
        e = {"id": n, "experiment": "memory",
             "low": {"requested_bytes": 100, "buffer_bytes": 100},
             "high": {"requested_bytes": 200, "buffer_bytes": 200}}
        challenge_observe(s, e)
        challenge_observe(s, e)  # duplicates must not count twice
    assert s["models"][key]["program"] == ["x"]
    assert i["model_history"][key][0]["previous_model"]["program"] == ["c", 10]
    assert i["model_history"][key][0]["accepted"]
    # A worse candidate must not replace the incumbent.
    bad = copy.deepcopy(model)
    bad["created_at"] = 8
    bad["program"] = ["c", 1]
    bad["prospective"]["last_event"] = 8
    i["challengers"][key] = {"model": bad, "started_at": 8, "last_event": 8, "checks": []}
    for n in range(9, 17):
        e["id"] = n
        challenge_observe(s, e)
    assert s["models"][key]["program"] == ["x"]
    assert not i["model_history"][key][-1]["accepted"]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "state.json"
        genesis.save(path, state)
        restored = genesis.load(path)
        assert summary(restored) == json.loads(json.dumps(summary(state)))
        step(restored)
        assert restored["age"] == 26
    print("PASS: self-model, legacy memory, prediction provenance, promotion and rejection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=24)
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
        if state["age"] % 4 == 0:
            research.update_models(state)
            start_challenges(state)
        genesis.save(args.state, state)
    if args.steps:
        research.update_models(state)
        start_challenges(state)
        genesis.save(args.state, state)
    print(json.dumps(summary(state), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
