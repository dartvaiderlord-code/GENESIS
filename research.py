"""GENESIS 0.2: bounded research planner and prospective model validation."""
import argparse
import json
from pathlib import Path
import tempfile

import genesis
import gene


def select_task(state):
    counts = {kind: 0 for kind in genesis.FIELDS}
    for event in state["observations"]:
        if event["experiment"] in counts:
            counts[event["experiment"]] += 1
    # Prefer underexplored domains; unresolved hypotheses break ties.
    uncertainty = {kind: 0 for kind in counts}
    for rule in state["rules"].values():
        if rule["supports"] <= rule["contradictions"]:
            uncertainty[rule["experiment"]] += 1
    return min(counts, key=lambda k: (counts[k], -uncertainty[k], k))


def prospective(state, event):
    for model in state.get("models", {}).values():
        if model["experiment"] != event["experiment"]:
            continue
        if event["id"] <= model["created_at"]:
            continue
        check = model["prospective"]
        if event["id"] <= check["last_event"]:
            continue
        rows = gene.pairs([event], model["experiment"], model["cause"], model["effect"])
        err = gene.loss(model["program"], rows)
        base = gene.loss(model["baseline"], rows)
        check["events"] += 1
        check["loss_sum"] += err
        check["baseline_loss_sum"] += base
        check["last_event"] = event["id"]


def research_step(state):
    event = genesis.experiment(state, select_task(state))
    prospective(state, event)
    return event


def update_models(state):
    models = state.setdefault("models", {})
    results = {}
    for kind, fields in genesis.FIELDS.items():
        cause = fields[0]
        for effect in fields[1:]:
            key = ":".join((kind, cause, effect))
            old = models.get(key)
            # Do not silently overwrite an existing program or its future evidence.
            if old:
                continue
            result = gene.evolve(state["observations"], kind, cause, effect,
                                 seed=state["identity"] + key)
            if result is None:
                continue
            result.update(experiment=kind, cause=cause, effect=effect,
                          created_at=state["age"],
                          prospective={"events": 0, "loss_sum": 0.0,
                                       "baseline_loss_sum": 0.0, "last_event": state["age"]})
            models[key] = result
            results[key] = result
    return results


def report(state):
    genesis.status(state)
    for key, model in sorted(state.get("models", {}).items()):
        p = model["prospective"]
        count = p["events"]
        print("GENE", key, json.dumps(model["program"]))
        print(f"  held-out error: {model['test_loss']:.6f}; baseline: {model['baseline_test_loss']:.6f}")
        if count:
            print(f"  future error ({count} pairs): {p['loss_sum']/count:.6f}; baseline: {p['baseline_loss_sum']/count:.6f}")
        else:
            print("  no prospective observations yet")


def self_test():
    state = genesis.fresh()
    for _ in range(24):
        research_step(state)
    models = update_models(state)
    assert len(models) == 4
    for model in models.values():
        assert model["prospective"]["events"] == 0
    for _ in range(4):
        research_step(state)
    for model in models.values():
        assert model["prospective"]["events"] == 2
    assert update_models(state) == {}
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "state.json"
        genesis.save(path, state)
        restored = genesis.load(path)
        assert restored["identity"] == state["identity"]
        assert restored["age"] == state["age"]
        assert restored["models"] == json.loads(json.dumps(state["models"]))
        research_step(restored)
        assert restored["age"] == 29
    print("PASS: research selection, prospective validation, persistence and compatibility")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--state", type=Path, default=Path("genesis-state.json"))
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--lesson", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not 0 <= args.steps <= 200:
        parser.error("--steps must be in 0..200")
    state = genesis.load(args.state)
    if args.lesson:
        genesis.teach(state, json.loads(args.lesson.read_text(encoding="utf-8")))
        genesis.save(args.state, state)
    for _ in range(args.steps):
        research_step(state)
        genesis.save(args.state, state)
    if args.steps:
        update_models(state)
        genesis.save(args.state, state)
    report(state)


if __name__ == "__main__":
    main()
