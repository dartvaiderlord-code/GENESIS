"""GENESIS 2.0: relational schemas across finite abstract worlds.

Fixed mathematical simulations only. Learned concepts are evidence records,
not executable code or permissions. No host actions, network or self-modification.
"""
import copy
import itertools
import json
import random

import genesis

# Source and target have different state encodings and action labels.
WORLDS = {
    "register": {"size":16,"actions":("increment","decrement","negate","zero")},
    "grid": {"size":16,"actions":("east","west","transpose","origin")},
    "color": {"size":16,"actions":("next","previous","invert","clear")},
}
SCHEMAS = ("undo", "commute", "idempotent_pair")
HISTORY_LIMIT = 64


def transition(world, state, action):
    spec = WORLDS[world]
    if type(state) is not int or not 0 <= state < spec["size"] or action not in spec["actions"]:
        raise ValueError("Invalid abstract transition")
    if world == "register":
        if action == "increment": return (state+1)%16
        if action == "decrement": return (state-1)%16
        if action == "negate": return (-state)%16
        return 0
    if world == "grid":
        x,y = divmod(state,4)
        if action == "east": return ((x+1)%4)*4+y
        if action == "west": return ((x-1)%4)*4+y
        if action == "transpose": return y*4+x
        return 0
    if action == "next": return (state+3)%16
    if action == "previous": return (state-3)%16
    if action == "invert": return state^15
    return 0


def observe(world, state, a, b):
    # Capture actual simulated transitions; the relation engine reads these
    # observations, rather than looking at world-specific action definitions.
    first=transition(world,state,a)
    second=transition(world,state,b)
    ab=transition(world,first,b)
    ba=transition(world,second,a)
    abab=transition(world,transition(world,ab,a),b)
    return {"state":state,"a":a,"b":b,"ab":ab,"ba":ba,"abab":abab}


def relation(row, schema):
    if schema == "undo": return row["ab"]==row["state"]
    if schema == "commute": return row["ab"]==row["ba"]
    if schema == "idempotent_pair": return row["abab"]==row["ab"]
    raise ValueError("Unknown schema")


def dataset(world, states):
    return [observe(world,s,a,b) for s in states for a,b in
            itertools.product(WORLDS[world]["actions"],repeat=2)]


def group(rows):
    out={}
    for row in rows:
        out.setdefault((row["a"],row["b"]),[]).append(row)
    return out


def discover(rows):
    """Induce reusable schema records from source-only evidence."""
    concepts={}
    for schema in SCHEMAS:
        pairs=[]
        for (a,b),samples in sorted(group(rows).items()):
            yes=sum(relation(r,schema) for r in samples)
            pairs.append({"actions":[a,b],"checks":len(samples),"supports":yes})
        # A schema must distinguish at least one always-true pair from
        # at least one pair with a counterexample in the source sample.
        positives=sum(p["supports"]==p["checks"] for p in pairs)
        if 0 < positives < len(pairs):
            concepts[schema]={"schema":schema,"source":"register",
                              "source_pairs":pairs,
                              "source_universal_candidates":positives,
                              "source_pair_count":len(pairs)}
    return concepts


def calibrate(concepts, rows):
    """Bind abstract schemas to new labels using calibration observations."""
    predictions=[]
    for schema,c in sorted(concepts.items()):
        prior=c["source_universal_candidates"]*2>=c["source_pair_count"]
        for (a,b),samples in sorted(group(rows).items()):
            yes=sum(relation(r,schema) for r in samples)
            predictions.append({"schema":schema,"actions":[a,b],
                                "checks":len(samples),"supports":yes,
                                "predict_universal":yes==len(samples),
                                "source_majority_baseline":prior})
    return predictions


def evaluate(predictions, rows):
    groups=group(rows)
    results=[]
    for p in predictions:
        examples=groups[tuple(p["actions"])]
        truth=all(relation(r,p["schema"]) for r in examples)
        results.append(dict(p,heldout_checks=len(examples),heldout_universal=truth,
                            correct=p["predict_universal"]==truth,
                            baseline_correct=p["source_majority_baseline"]==truth))
    return results


def init(state):
    return state.setdefault("concepts2",{"introduced_at":state["age"],
                                          "source":None,"episodes":[],"total":0,
                                          "checks":0,"correct":0,"baseline_correct":0,
                                          "false_universal":0})


def trial(state):
    inner=init(state)
    if inner["source"] is None:
        source_states=[0,1,3,6,9,13]
        source_rows=dataset("register",source_states)
        inner["source"]={"world":"register","states":source_states,
                         "concepts":discover(source_rows)}
    number=inner["total"]+1
    world=("grid","color")[(number-1)%2]
    rng=random.Random(state["identity"]+":schema:"+str(number))
    states=list(range(WORLDS[world]["size"]))
    rng.shuffle(states)
    calibration,heldout=states[:3],states[3:]
    # Freeze all bindings and predictions before observing held-out states.
    predicted=calibrate(inner["source"]["concepts"],dataset(world,calibration))
    results=evaluate(predicted,dataset(world,heldout))
    entry={"id":number,"cycle":state["age"],"source":"abstract_simulation",
           "world":world,"calibration_states":calibration,"heldout_states":heldout,
           "results":results}
    inner["episodes"].append(entry)
    del inner["episodes"][:-HISTORY_LIMIT]
    inner["total"]=number
    inner["checks"]+=len(results)
    inner["correct"]+=sum(r["correct"] for r in results)
    inner["baseline_correct"]+=sum(r["baseline_correct"] for r in results)
    inner["false_universal"]+=sum(r["predict_universal"] and not r["heldout_universal"] for r in results)
    return entry


def summary(state):
    inner=init(state)
    return {"introduced_at":inner["introduced_at"],"trials":inner["total"],
            "schemas":copy.deepcopy(inner["source"]["concepts"]) if inner["source"] else {},
            "checks":inner["checks"],"correct":inner["correct"],
            "baseline_correct":inner["baseline_correct"],
            "false_universal":inner["false_universal"],
            "recent":copy.deepcopy(inner["episodes"][-2:])}


def self_test():
    from unittest.mock import patch
    import sys
    concepts=discover(dataset("register",[0,1,3,6,9,13]))
    assert set(concepts)==set(SCHEMAS)
    calibration=dataset("grid",[0,5,10])
    with patch.object(sys.modules[__name__],"transition",side_effect=AssertionError("Calibration observed hidden states")):
        predictions=calibrate(concepts,calibration)
    assert len(predictions)==48
    result=evaluate(predictions,dataset("grid",[1,2,3,4,6,7,8,9,11,12,13,14,15]))
    undo=next(r for r in result if r["schema"]=="undo" and r["actions"]==["east","west"])
    assert undo["predict_universal"] and undo["heldout_universal"]
    # A single accidental equality is not a universal proof.
    ambiguous=calibrate(concepts,dataset("grid",[0]))
    bad=evaluate(ambiguous,dataset("grid",[1,2,3]))
    assert any(r["predict_universal"] and not r["heldout_universal"] for r in bad)
    state=genesis.fresh()
    state["identity"]="concept-test-v2"
    for _ in range(12):
        e=trial(state)
        assert not set(e["calibration_states"])&set(e["heldout_states"])
        assert len(e["results"])==48
    q=summary(state)
    assert q["trials"]==12 and q["checks"]==576
    assert q["correct"]>q["baseline_correct"]
    assert state["age"]==0 and not state["observations"]
    assert summary(json.loads(json.dumps(state)))==q
    print("PASS: cross-world relational schemas, prospective binding, negative control, persistence")
    print(json.dumps({k:v for k,v in q.items() if k not in ("schemas","recent")}))


if __name__=="__main__":
    self_test()
