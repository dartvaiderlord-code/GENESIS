"""GENESIS 2.5: persistent simulated objects and relational learning.

Only a small mathematical toy world. No physical devices, filesystem
inspection, external actions, networking or self-modification.
"""
import copy
import itertools
import json
import random

import genesis

ACTIONS = ("press", "warm", "turn")
FEATURES = ("shape", "surface", "color")
OBJECTS = 16
TRAIN = 12
BUDGET = 18
HISTORY_LIMIT = 12


def init(state):
    return state.setdefault("object_world", {"introduced_at":state["age"],
        "worlds":0,"steps":0,"active":None,"history":[],"totals":{}})


def make_world(seed):
    rng = random.Random(seed)
    # Visible properties are not names or preassigned semantic categories.
    # A hidden rule can depend on one or two of them.
    objects = [{"id":i,"shape":i&1,"surface":(i>>1)&1,
                "color":(i>>2)&1,"mark":(i>>3)&1} for i in range(OBJECTS)]
    rng.shuffle(objects)
    rules = {}
    for a in ACTIONS:
        left,right = rng.sample(FEATURES,2)
        rules[a] = [rng.choice(("single","xor","and")),left,right,rng.randrange(2)]
    return objects,rules


def effect(rule,obj):
    op,left,right,invert = rule
    x,y = obj[left],obj[right]
    result = x if op=="single" else x^y if op=="xor" else x&y
    return result^invert


def hypotheses():
    out = []
    for left in FEATURES:
        for inv in (0,1):
            out.append(["single",left,left,inv])
    for left,right in itertools.combinations(FEATURES,2):
        for op,inv in itertools.product(("xor","and"),(0,1)):
            out.append([op,left,right,inv])
    return out


HYPOTHESES = hypotheses()


def fit(observations):
    return {a:[r for r in HYPOTHESES if all(effect(r,e["properties"])==e["result"]
                        for e in observations if e["action"]==a)] for a in ACTIONS}


def predict(rules,obj,action):
    answers = {effect(r,obj) for r in rules[action]}
    return next(iter(answers)) if len(answers)==1 else None


def choose(objects, observations, policy, seed):
    used = {(e["properties"]["id"],e["action"]) for e in observations}
    choices = [(o,a) for o in objects for a in ACTIONS if (o["id"],a) not in used]
    fitted = fit(observations)
    if policy == "random":
        obj,action = random.Random(seed).choice(choices)
    else:
        def score(item):
            o,a=item
            candidates=fitted[a]
            n=len(candidates)
            yes=sum(effect(r,o) for r in candidates)
            # Prefer splitting surviving hypotheses, not repeatedly testing
            # a known answer; use deterministic tie breaking.
            disagreement=(yes*(n-yes)/(n*n)) if n else 0
            return (-disagreement,-n,o["id"],a)
        obj,action=min(choices,key=score)
    return obj,action,predict(fitted,obj,action),len(fitted[action])


def new_experiment(state):
    inner=init(state)
    number=inner["worlds"]+1
    seed=state["identity"]+":objects:"+str(number)
    objects,_=make_world(seed)
    return {"id":number,"seed":seed,"train":objects[:TRAIN],"test":objects[TRAIN:],
            "agents":{"active":[],"random":[]},"trace":[]}


def evaluate(observations,objects,rules):
    fitted=fit(observations)
    rows=[]
    for obj,action in itertools.product(objects,ACTIONS):
        p=predict(fitted,obj,action)
        y=effect(rules[action],obj)
        rows.append({"object":obj["id"],"action":action,"prediction":p,"actual":y})
    return {"correct":sum(r["prediction"]==r["actual"] for r in rows),
            "incorrect":sum(r["prediction"] is not None and r["prediction"]!=r["actual"] for r in rows),
            "unknown":sum(r["prediction"] is None for r in rows),"rows":rows}


def step(state):
    inner=init(state)
    if inner["active"] is None:
        inner["active"]=new_experiment(state)
    w=inner["active"]
    _,rules=make_world(w["seed"])
    index=len(w["trace"])+1
    event={"step":index,"cycle":state["age"],"source":"abstract_simulation","probes":{}}
    for policy,observations in w["agents"].items():
        obj,action,forecast,count=choose(w["train"],observations,policy,w["seed"]+":"+str(index))
        y=effect(rules[action],obj)
        record={"properties":copy.deepcopy(obj),"action":action,"forecast":forecast,
                "result":y,"hypotheses_before":count}
        observations.append(record)
        event["probes"][policy]=copy.deepcopy(record)
    w["trace"].append(event)
    inner["steps"]+=1
    if index==BUDGET:
        completed=copy.deepcopy(w)
        completed["results"]={p:evaluate(obs,w["test"],rules) for p,obs in w["agents"].items()}
        inner["history"].append(completed)
        del inner["history"][:-HISTORY_LIMIT]
        inner["worlds"]+=1
        for p,r in completed["results"].items():
            total=inner["totals"].setdefault(p,{"correct":0,"incorrect":0,"unknown":0})
            for k in total:
                total[k]+=r[k]
        inner["active"]=None
    return event


def summary(state):
    inner=init(state)
    active=inner["active"]
    return {"introduced_at":inner["introduced_at"],"steps":inner["steps"],
            "worlds":inner["worlds"],"totals":copy.deepcopy(inner["totals"]),
            "active":None if active is None else {
                "id":active["id"],"step":len(active["trace"]),
                "objects":copy.deepcopy(active["train"]),
                "last_probe":copy.deepcopy(active["trace"][-1]) if active["trace"] else None,
                "remaining_hypotheses":{a:len(r) for a,r in fit(active["agents"]["active"]).items()}},
            "recent":copy.deepcopy(inner["history"][-1:])}


def self_test():
    from unittest.mock import patch
    import sys
    s=genesis.fresh()
    s["identity"]="objects-test-v25"
    objects,_=make_world("fixture")
    with patch.object(sys.modules[__name__],"make_world",side_effect=AssertionError("Learner inspected hidden world")):
        o,a,p,n=choose(objects[:TRAIN],[],"active","fixture")
        assert p is None and n>0
    for _ in range(5):
        step(s)
    restored=json.loads(json.dumps(s))
    assert step(s)==step(restored) and s==restored
    for _ in range(BUDGET*8-6):
        step(s)
    q=summary(s)
    assert q["worlds"]==8 and q["steps"]==144
    for e in init(s)["history"]:
        test={o["id"] for o in e["test"]}
        for policy,obs in e["agents"].items():
            assert len(obs)==BUDGET
            assert len({(x["properties"]["id"],x["action"]) for x in obs})==BUDGET
            assert not {x["properties"]["id"] for x in obs}&test
            r=e["results"][policy]
            assert sum(r[k] for k in ("correct","incorrect","unknown"))==12
            assert r["incorrect"]==0
    assert q["totals"]["active"]["correct"]>0
    assert s["age"]==0 and not s["observations"]
    assert summary(json.loads(json.dumps(s)))==q
    print("PASS: object-property learning, active experiments, unseen objects, resume, isolation")
    print(json.dumps({k:v for k,v in q.items() if k not in ("active","recent")},indent=2))


if __name__=="__main__":
    self_test()
