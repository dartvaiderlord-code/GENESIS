"""GENESIS 2.1: bounded induction of compositional predicates in toy worlds.

Predicates are inert Boolean expression trees over fixed observation fields.
No eval, external actions, filesystem, network or runtime modification.
"""
import copy
import itertools
import json
import random

import concepts
import genesis

FIELDS = ("state", "ab", "ba", "abab")
MAX_NODES = 7
MAX_DEPTH = 2
HISTORY_LIMIT = 32


def evaluate(tree, row, depth=0):
    if depth>MAX_DEPTH or not isinstance(tree,(tuple,list)) or not tree:
        raise ValueError("Invalid predicate")
    op=tree[0]
    if op=="eq" and len(tree)==3 and tree[1] in FIELDS and tree[2] in FIELDS:
        return row[tree[1]]==row[tree[2]]
    if op=="not" and len(tree)==2:
        return not evaluate(tree[1],row,depth+1)
    if op in ("and","or") and len(tree)==3:
        a=evaluate(tree[1],row,depth+1)
        b=evaluate(tree[2],row,depth+1)
        return a and b if op=="and" else a or b
    raise ValueError("Unknown predicate")


def size(t):
    return 1 if t[0]=="eq" else 1+sum(size(x) for x in t[1:])


def candidates():
    atoms=[("eq",a,b) for a,b in itertools.combinations(FIELDS,2)]
    literals=atoms+[("not",a) for a in atoms]
    for t in literals:
        yield t
    for a,b in itertools.combinations(literals,2):
        for op in ("and","or"):
            t=(op,a,b)
            if size(t)<=MAX_NODES:
                yield t


def signature(t,rows):
    return tuple(evaluate(t,r) for r in rows)


def balanced_accuracy(pred,truth):
    positive=sum(truth)
    negative=len(truth)-positive
    if not positive or not negative:
        return None
    return (sum(p and y for p,y in zip(pred,truth))/positive+
            sum(not p and not y for p,y in zip(pred,truth))/negative)/2


def label(row):
    # Fixed supervised task: classify a pair that returns to the start
    # AND is insensitive to the ordering of its two actions.
    # Kept separate from candidate generation and selection.
    return row["ab"]==row["state"] and row["ab"]==row["ba"]


def select(train,validation):
    train_y=[label(r) for r in train]
    validation_y=[label(r) for r in validation]
    if balanced_accuracy(train_y,train_y) is None or balanced_accuracy(validation_y,validation_y) is None:
        raise ValueError("Both classes required")
    # Keep one representative per observed training truth vector.
    # Validation is used for model selection, never target-world observations.
    representatives={}
    for t in candidates():
        s=signature(t,train)
        if s not in representatives or (size(t),repr(t))<(size(representatives[s]),repr(representatives[s])):
            representatives[s]=t
    ranked=sorted(representatives.values(),key=lambda t:(
        -balanced_accuracy(signature(t,train),train_y),size(t),repr(t)))[:32]
    best=min(ranked,key=lambda t:(-balanced_accuracy(signature(t,validation),validation_y),
                                  size(t),repr(t)))
    simple=min((t for t in candidates() if t[0] in ("eq","not")),
               key=lambda t:(-balanced_accuracy(signature(t,train),train_y),size(t),repr(t)))
    return {"predicate":best,"simple_baseline":simple,
            "train_accuracy":balanced_accuracy(signature(best,train),train_y),
            "validation_accuracy":balanced_accuracy(signature(best,validation),validation_y),
            "candidate_signatures":len(representatives)}


def init(state):
    return state.setdefault("induced_concepts",{"introduced_at":state["age"],
        "model":None,"episodes":[],"total":0})


def trial(state):
    inner=init(state)
    if inner["model"] is None:
        train=concepts.dataset("register",[0,1,3,6,9,13])
        validation=concepts.dataset("register",[2,4,7,11,15])
        inner["model"]=select(train,validation)
    number=inner["total"]+1
    world=("grid","color")[(number-1)%2]
    rng=random.Random(state["identity"]+":predicate:"+str(number))
    states=rng.sample(range(16),8)
    rows=concepts.dataset(world,states)
    model=inner["model"]
    # Predictions precede access to the labels for this held-out batch.
    predicted=signature(model["predicate"],rows)
    simple=signature(model["simple_baseline"],rows)
    truth=[label(r) for r in rows]
    entry={"id":number,"cycle":state["age"],"world":world,"source":"abstract_simulation",
           "states":states,"rows":len(rows),"positives":sum(truth),
           "balanced_accuracy":balanced_accuracy(predicted,truth),
           "simple_accuracy":balanced_accuracy(simple,truth),
           "false_positive":sum(p and not y for p,y in zip(predicted,truth)),
           "false_negative":sum(not p and y for p,y in zip(predicted,truth))}
    inner["episodes"].append(entry)
    del inner["episodes"][:-HISTORY_LIMIT]
    inner["total"]=number
    return entry


def summary(state):
    inner=init(state)
    rows=inner["episodes"]
    return {"introduced_at":inner["introduced_at"],"trials":inner["total"],
            "model":copy.deepcopy(inner["model"]),
            "recent":copy.deepcopy(rows[-6:])}


def self_test():
    from unittest.mock import patch
    import sys
    s=genesis.fresh()
    for _ in range(8):
        result=trial(s)
        assert result["rows"]==128
        assert result["balanced_accuracy"]==1.0
        assert result["simple_accuracy"]<=result["balanced_accuracy"]
    model=init(s)["model"]
    assert model["predicate"][0]=="and"
    assert size(model["predicate"])<=MAX_NODES
    assert any(e["simple_accuracy"]<1 for e in init(s)["episodes"])
    for bad in (("exec","state"),("eq","secret","state"),("not",("not",("not",("eq","state","ab"))))):
        try:
            evaluate(bad,{"state":0,"ab":0})
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid predicate accepted")
    assert s["age"]==0 and not s["observations"]
    assert json.loads(json.dumps(summary(s)))==summary(json.loads(json.dumps(s)))
    print("PASS: induced composite predicates, held-out worlds, bounded grammar, persistence")
    print(json.dumps(summary(s)))


if __name__=="__main__":
    self_test()
