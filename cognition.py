"""GENESIS 1.0: grounded relational memory and controlled causal probes.

Only fixed, local allocation experiments. The graph records evidence about
these interventions, not unrestricted causal facts about the world.
"""
import argparse
import copy
import itertools
import json
from pathlib import Path
import random
import sys
import tempfile
import time

import genesis

FACTORS = ("amount", "repetitions")
OUTCOMES = ("total_object_bytes", "peak_object_bytes", "cpu_ns")
RELATIONS = ("increases", "decreases", "unchanged", "mixed")
WINDOW = 8


def init(state):
    return state.setdefault("cognition", {"introduced_at": state["age"],
                                          "trials": [], "edges": {}})


def measure(amount, repetitions):
    if (type(amount) is not int or type(repetitions) is not int
            or not 1 <= amount <= 65536 or not 1 <= repetitions <= 4):
        raise ValueError("Invalid local allocation experiment")
    start = time.process_time_ns()
    total = peak = 0
    for _ in range(repetitions):
        buffer = bytearray(amount)
        size = sys.getsizeof(buffer)
        total += size
        peak = max(peak, size)
        del buffer
    return {"total_object_bytes": total, "peak_object_bytes": peak,
            "cpu_ns": time.process_time_ns()-start}


def contrasts(rows):
    # Each factor is varied at both fixed levels of the other factor.
    cells = {(r["a"], r["r"]): r["outcomes"] for r in rows}
    if set(cells) != {(0, 0), (0, 1), (1, 0), (1, 1)} or len(rows) != 4:
        raise ValueError("Incomplete factorial trial")
    result = {}
    for factor, outcome in itertools.product(FACTORS, OUTCOMES):
        values = []
        for fixed in (0, 1):
            low, high = ((0, fixed), (1, fixed)) if factor == "amount" else ((fixed, 0), (fixed, 1))
            values.append(genesis.compare(cells[low][outcome], cells[high][outcome]))
        result[f"{factor}:{outcome}"] = values[0] if values[0] == values[1] else "mixed"
    return result


def verdict(n, yes):
    if n < 8:
        return "pending"
    if 8*yes >= 7*n:
        return "supported"
    if 8*yes <= n:
        return "contradicted"
    return "uncertain"


def observe(state, trial):
    inner = init(state)
    ident = trial["id"]
    if ident != len(inner["trials"])+1:
        raise ValueError("Trial must be fresh and sequential")
    relations = contrasts(trial["rows"])
    saved = copy.deepcopy(trial)
    saved["relations"] = relations
    inner["trials"].append(saved)
    # Update old hypotheses before inducing any new hypothesis from this trial.
    for edge in inner["edges"].values():
        actual = relations[edge["factor"]+":"+edge["outcome"]]
        match = actual == edge["relation"]
        edge["checks"] += 1
        edge["supports"] += int(match)
        edge["recent"].append({"trial": ident, "match": match})
        edge["recent"] = edge["recent"][-WINDOW:]
        edge["last_trial"] = ident
        edge["status"] = verdict(edge["checks"], edge["supports"])
        n = len(edge["recent"])
        yes = sum(x["match"] for x in edge["recent"])
        prior_n, prior_yes = edge["checks"]-n, edge["supports"]-yes
        edge["recent_status"] = verdict(n, yes)
        edge["changed"] = (verdict(prior_n, prior_yes) == "supported"
                           and edge["recent_status"] == "contradicted")
    for key, relation in relations.items():
        factor, outcome = key.split(":")
        edge_id = key+":"+relation
        if edge_id not in inner["edges"]:
            inner["edges"][edge_id] = {"id": edge_id, "factor": factor, "outcome": outcome,
                                       "relation": relation, "discovered_trial": ident,
                                       "last_trial": ident, "checks": 0, "supports": 0,
                                       "recent": [], "status": "pending",
                                       "recent_status": "pending", "changed": False}
    return saved


def run_trial(state, forecast=None):
    inner = init(state)
    ident = len(inner["trials"])+1
    rng = random.Random(state["identity"]+":factorial:"+str(ident))
    # Alternate size ranges; randomize the order of the four conditions.
    base = rng.randint(2048, 8192) if ident % 2 else rng.randint(16384, 30000)
    amounts = [base, base*2]
    repeats = [1, rng.choice((2, 3, 4))]
    order = list(itertools.product((0, 1), repeat=2))
    rng.shuffle(order)
    prediction = forecast(amounts, repeats) if forecast else {}
    rows = [{"a": a, "r": r, "outcomes": measure(amounts[a], repeats[r])}
            for a, r in order]
    return observe(state, {"id": ident, "after_cycle": state["age"],
                           "amounts": amounts, "repetitions": repeats,
                           "rows": rows, "forecast": prediction, "source": "local_factorial_measurement"})


def graph(state):
    inner = init(state)
    # Namespaces prevent ambiguous numeric variables from being merged.
    nodes = [{"id": "action:"+f, "kind": "intervention_parameter"} for f in FACTORS]
    nodes += [{"id": "measurement:"+o, "kind": "observed_outcome"} for o in OUTCOMES]
    edges = [dict(copy.deepcopy(e), source="action:"+e["factor"],
                  target="measurement:"+e["outcome"])
             for _, e in sorted(inner["edges"].items())]
    return {"nodes": nodes, "edges": edges}


def summary(state):
    inner = init(state)
    return {"introduced_at": inner["introduced_at"], "trials": len(inner["trials"]),
            "graph": graph(state),
            "supported": sum(e["status"] == "supported" for e in inner["edges"].values()),
            "contradicted": sum(e["status"] == "contradicted" for e in inner["edges"].values()),
            "possible_changes": sum(e["changed"] for e in inner["edges"].values()),
            "recent_trials": copy.deepcopy(inner["trials"][-4:])}


def fixture(ident, reverse=False):
    # Synthetic test only: never included in a live individual.
    rows = []
    for a, r in itertools.product((0, 1), repeat=2):
        peak = 20-a if reverse else 10+a
        rows.append({"a": a, "r": r, "outcomes": {
            "peak_object_bytes": peak, "total_object_bytes": peak*(r+1),
            "cpu_ns": 10+a+r}})
    return {"id": ident, "rows": rows, "source": "test_fixture"}


def self_test():
    s = genesis.fresh()
    first = observe(s, fixture(1))
    key = "amount:peak_object_bytes:increases"
    edge = init(s)["edges"][key]
    assert first["relations"]["repetitions:peak_object_bytes"] == "unchanged"
    assert edge["checks"] == 0
    for i in range(2, 10):
        observe(s, fixture(i))
    assert edge["status"] == "supported" and edge["supports"] == 8
    for i in range(10, 18):
        observe(s, fixture(i, reverse=True))
    assert edge["changed"] and edge["recent_status"] == "contradicted"
    assert edge["status"] == "uncertain"
    assert init(s)["edges"]["amount:peak_object_bytes:decreases"]["checks"] == 7
    try:
        observe(s, fixture(17))
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate accepted")
    real = genesis.fresh()
    for _ in range(9):
        run_trial(real)
    assert real["age"] == 0 and not real["observations"]
    info = summary(real)
    assert info["supported"] >= 4
    assert info["graph"]["nodes"]
    assert init(real)["edges"]["repetitions:peak_object_bytes:unchanged"]["supports"] == 8
    assert init(real)["edges"]["repetitions:total_object_bytes:increases"]["supports"] == 8
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/"state.json"
        genesis.save(path, real)
        assert summary(genesis.load(path)) == info
    print("PASS: factorial interventions, graph provenance, fresh evidence, change detection, persistence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
