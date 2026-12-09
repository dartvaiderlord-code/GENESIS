"""GENE v1: bounded symbolic programs, evolved from measured experience.

Programs are immutable trees of integer operations, not executable Python.
No network, filesystem, reflection or arbitrary calls are available to GENE.
"""
import json
import random
from statistics import median_low

LIMIT = 10**18
OPS = ("add", "sub", "mul", "div")
DEPTH = 4


def evaluate(tree, x, depth=0):
    if depth > DEPTH or not isinstance(tree, (list, tuple)) or not tree:
        raise ValueError("Invalid GENE tree")
    op = tree[0]
    if op == "x" and len(tree) == 1:
        return max(-LIMIT, min(LIMIT, x))
    if op == "c" and len(tree) == 2 and type(tree[1]) is int:
        return max(-LIMIT, min(LIMIT, tree[1]))
    if op not in OPS or len(tree) != 3:
        raise ValueError("Invalid GENE operation")
    a = evaluate(tree[1], x, depth + 1)
    b = evaluate(tree[2], x, depth + 1)
    if op == "add":
        value = a + b
    elif op == "sub":
        value = a - b
    elif op == "mul":
        value = a * b
    else:
        value = a // b if b else 0
    return max(-LIMIT, min(LIMIT, value))


def size(t):
    return 1 if t[0] in ("x", "c") else 1 + size(t[1]) + size(t[2])


def paths(t, prefix=()):
    yield prefix
    if t[0] in OPS:
        for i in (1, 2):
            yield from paths(t[i], prefix + (i,))


def subtree(t, p):
    for i in p:
        t = t[i]
    return t


def replace(t, p, new):
    if not p:
        return new
    i = p[0]
    return tuple(replace(v, p[1:], new) if j == i else v for j, v in enumerate(t))


def loss(tree, data):
    return sum(abs(evaluate(tree, x) - y) / max(1, abs(y)) for x, y in data) / len(data)


def pairs(events, kind, cause, effect):
    return [(e[side][cause], e[side][effect]) for e in events
            if e["experiment"] == kind for side in ("low", "high")]


def evolve(events, kind, cause, effect, seed=0, generations=16):
    selected = [e for e in events if e["experiment"] == kind]
    if len(selected) < 12:
        return None
    if not 1 <= generations <= 64:
        raise ValueError("Generation budget out of range")
    # Keep both observations of a paired intervention in the same partition.
    n = len(selected)
    a, b = n * 6 // 10, n * 8 // 10
    train, validation, test = [
        pairs(part, kind, cause, effect)
        for part in (selected[:a], selected[a:b], selected[b:])
    ]
    baseline = ("c", median_low([y for _, y in train]))
    constants = sorted(set([0, 1, 2, -1, 4, baseline[1],
                            median_low([y-x for x,y in train]),
                            median_low([y//max(1,x) for x,y in train])]))
    rng = random.Random(seed)

    def random_tree(depth):
        if depth <= 0 or rng.random() < .45:
            return ("x",) if rng.random() < .5 else ("c", rng.choice(constants))
        return (rng.choice(OPS), random_tree(depth-1), random_tree(depth-1))

    def rank(t):
        return loss(t, train), size(t), repr(t)

    def valid(t):
        try:
            evaluate(t, 1)
            return True
        except ValueError:
            return False

    population = {("x",), baseline}
    for c in constants:
        population.update({("c", c), ("add", ("x",), ("c", c)),
                           ("mul", ("x",), ("c", c))})
    archive = set()
    attempted = 0
    for _ in range(generations):
        elite = sorted(population, key=rank)[:12]
        archive.update(elite)
        population = set(elite)
        for _ in range(48):
            parent = rng.choice(elite)
            p = rng.choice(list(paths(parent)))
            if rng.random() < .35:
                donor = rng.choice(elite)
                child = replace(parent, p, subtree(donor, rng.choice(list(paths(donor)))))
            else:
                child = replace(parent, p, random_tree(DEPTH-len(p)))
            attempted += 1
            if valid(child):
                population.add(child)
    archive.update(sorted(population, key=rank)[:12])
    # Validation chooses a candidate. The test partition is reporting only.
    candidate = min(archive, key=lambda t: (loss(t, validation), size(t), repr(t)))
    baseline_val = loss(baseline, validation)
    candidate_val = loss(candidate, validation)
    chosen = candidate if candidate_val < baseline_val else baseline
    return {
        "program": chosen, "candidate": candidate, "baseline": baseline,
        "selected_nonbaseline": chosen != baseline,
        "train_loss": loss(chosen, train),
        "validation_loss": loss(chosen, validation),
        "test_loss": loss(chosen, test),
        "baseline_test_loss": loss(baseline, test),
        "partition_event_ids": [[e["id"] for e in part] for part in
                                (selected[:a], selected[a:b], selected[b:])],
        "generations": generations, "mutation_attempts": attempted,
        "archive_size": len(archive),
    }


def self_test():
    events = [{"id": i, "experiment": "synthetic",
               "low": {"x": i+1, "y": i+18},
               "high": {"x": 4*(i+1), "y": 4*(i+1)+17}}
              for i in range(20)]
    result = evolve(events, "synthetic", "x", "y")
    assert result["test_loss"] == 0
    assert result["selected_nonbaseline"]
    assert evaluate(json.loads(json.dumps(result["program"])), 100) == 117
    changed = json.loads(json.dumps(events))
    for e in changed[16:]:
        e["low"]["y"] += 500
        e["high"]["y"] += 500
    other = evolve(changed, "synthetic", "x", "y")
    assert other["program"] == result["program"]
    assert other["test_loss"] > result["test_loss"]
    assert evolve(events[:11], "synthetic", "x", "y") is None
    assert evaluate(("div", ("x",), ("c", 0)), 4) == 0
    try:
        evaluate(("shell", "anything"), 1)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid operation accepted")
    print("PASS: GENE evolution, unseen test partition, serialization, invalid operations")


if __name__ == "__main__":
    self_test()
