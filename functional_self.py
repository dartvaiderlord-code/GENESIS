"""GENESIS 3.8: functional self-model in a bounded simulated world.

Learn the correspondence between local command labels and toy effects.
Infer whether an observed change could be self-caused or externally caused.
Neither commands nor inferred capabilities refer to real permissions.
"""
from collections import deque
import copy
import itertools
import json
import random

import genesis
import dynamic_world as dw

COMMANDS=("c0","c1","c2")
EFFECTS=("move_a","touch_a","wait")
OTHER=("move_b","touch_b","wait")
MAPPINGS=tuple(itertools.permutations(EFFECTS))
METHODS=("self_model","fixed","unrestricted")
CALIBRATION=8
TRAIN=6
TEST=48
TASKS=24
BUDGET=6
HISTORY_LIMIT=12


def init(state):
    return state.setdefault("functional_self",{"introduced_at":state["age"],
        "worlds":0,"steps":0,"active":None,"history":[],"totals":{}})


def outputs(fitted,s,a):
    return {s} if a=="wait" else dw.possible(fitted,s,a)


def infer(fitted,observations):
    # Each candidate is a permutation of the three known toy effects.
    return [i for i,m in enumerate(MAPPINGS) if all(
        y in outputs(fitted,s,m[COMMANDS.index(c)]) for s,c,y in observations)]


def predict(fitted,possible,s,c):
    return {y for i in possible for y in outputs(fitted,s,MAPPINGS[i][COMMANDS.index(c)])}


def attribute(fitted,possible,s,c,y):
    own=y in predict(fitted,possible,s,c)
    other=any(y in outputs(fitted,s,a) for a in OTHER)
    return "self" if own and not other else "other" if other and not own else None


def plan(fitted,mappings,start,target,unrestricted=False):
    if start==target:
        return []
    choices=dw.ACTIONS+("wait",) if unrestricted else COMMANDS
    queue=deque([(start,[])])
    seen={start}
    while queue:
        s,path=queue.popleft()
        if len(path)==BUDGET:
            continue
        for c in choices:
            outcomes=outputs(fitted,s,c) if unrestricted else predict(fitted,mappings,s,c)
            if len(outcomes)!=1:
                continue
            y=next(iter(outcomes))
            if y==target:
                return path+[c]
            if y not in seen:
                seen.add(y)
                queue.append((y,path+[c]))
    return None


def apply(rules,s,a):
    return s if a=="wait" else rules[a][s]


def new_world(state):
    n=init(state)["worlds"]+1
    seed=state["identity"]+":functional-self:"+str(n)
    rng=random.Random(seed)
    rules=dw.make_world(seed)
    states=list(dw.STATES)
    rng.shuffle(states)
    calibration=[[s,a,rules[a][s]] for a in dw.ACTIONS for s in states[:CALIBRATION]]
    train=[[states[i//3],c] for i,c in enumerate(COMMANDS*2)]
    test=[[rng.choice(states[CALIBRATION:]),rng.choice(COMMANDS),rng.choice(("self","other")),
           rng.choice(OTHER)] for _ in range(TEST)]
    # Include equally many targets requiring only own effects and targets
    # selected from the full state space. Feasibility is scored by oracle.
    tasks=[]
    for i in range(TASKS):
        start=rng.choice(states[CALIBRATION:])
        target=start
        if i%2==0:
            for _ in range(3):
                target=apply(rules,target,rng.choice(EFFECTS))
        else:
            target=rng.choice(dw.STATES)
        tasks.append([start,target])
    return {"id":n,"seed":seed,"calibration":calibration,"train":train,"test":test,
        "tasks":tasks,"hidden_mapping":rng.randrange(len(MAPPINGS)),
        "observations":[],"trace":[]}


def evaluate(w):
    rules=dw.make_world(w["seed"])
    fitted=dw.fit(w["calibration"],True)
    possible=infer(fitted,w["observations"])
    mapping=w["hidden_mapping"]
    truth=MAPPINGS[mapping]
    assert mapping in possible
    results={}
    examples=[]
    for name in METHODS:
        hypotheses=possible if name=="self_model" else [0]
        scores={"source_correct":0,"source_wrong":0,"source_unknown":0,
                "effect_correct":0,"effect_wrong":0,"effect_unknown":0,
                "reachable_correct":0,"reachable_wrong":0,"plans":0,
                "achieved":0,"failed":0,"abstained":0,"feasible":0,
                "false_capability":0}
        for s,c,source,external in w["test"]:
            own=apply(rules,s,truth[COMMANDS.index(c)])
            y=own if source=="self" else apply(rules,s,external)
            options=predict(fitted,hypotheses,s,c)
            pred=next(iter(options)) if len(options)==1 else None
            scores["effect_unknown" if pred is None else "effect_correct" if pred==own else "effect_wrong"]+=1
            guess=attribute(fitted,hypotheses,s,c,y)
            scores["source_unknown" if guess is None else "source_correct" if guess==source else "source_wrong"]+=1
            if name=="self_model" and len(examples)<4:
                examples.append({"state":s,"command":c,"predicted_own":pred,"observed":y,
                                 "inferred_source":guess,"actual_source":source})
        # Oracle has all transition observations and the true mapping.
        oracle=dw.fit([[s,a,rules[a][s]] for a in dw.ACTIONS for s in dw.STATES],True)
        for start,target in w["tasks"]:
            feasible=plan(oracle,[mapping],start,target) is not None
            chosen=plan(fitted,hypotheses,start,target,unrestricted=name=="unrestricted")
            predicted=chosen is not None
            scores["feasible"]+=int(feasible)
            scores["reachable_correct" if predicted==feasible else "reachable_wrong"]+=1
            scores["false_capability"]+=int(predicted and not feasible)
            if chosen is None:
                scores["abstained"]+=1
                continue
            scores["plans"]+=1
            # The unrestricted baseline may name an effect it cannot
            # command; unavailable effects consume the request but do nothing.
            current=start
            for c in chosen:
                if name=="unrestricted":
                    effect=c if c in EFFECTS else "wait"
                else:
                    effect=truth[COMMANDS.index(c)]
                current=apply(rules,current,effect)
            scores["achieved" if current==target else "failed"]+=1
        results[name]=scores
    return {"mapping_candidates":len(possible),"mapping_identified":possible==[mapping],
            "own_model":{"commands":{c:[MAPPINGS[i][j] for i in possible]
                                     for j,c in enumerate(COMMANDS)},
                         "evidence_count":len(w["observations"]),
                         "source":"abstract_simulation"},
            "results":results,"examples":examples}


def step(state):
    inner=init(state)
    if inner["active"] is None:
        inner["active"]=new_world(state)
    w=inner["active"]
    rules=dw.make_world(w["seed"])
    s,c=w["train"][len(w["observations"])]
    fitted=dw.fit(w["calibration"],True)
    possible=infer(fitted,w["observations"])
    before=predict(fitted,possible,s,c)
    y=apply(rules,s,MAPPINGS[w["hidden_mapping"]][COMMANDS.index(c)])
    w["observations"].append([s,c,y])
    w["trace"].append({"state":s,"command":c,"possible_before":sorted(before),
        "observed":y,"mapping_candidates":len(infer(fitted,w["observations"]))})
    inner["steps"]+=1
    if len(w["observations"])==TRAIN:
        result=evaluate(w)
        w["result"]=result
        for p,r in result["results"].items():
            total=inner["totals"].setdefault(p,{k:0 for k in r})
            for k,v in r.items():
                total[k]+=v
        inner["history"].append(copy.deepcopy(w))
        del inner["history"][:-HISTORY_LIMIT]
        inner["worlds"]+=1
        inner["active"]=None
    return inner["steps"]


def summary(state):
    inner=init(state)
    w=inner["active"]
    return {"introduced_at":inner["introduced_at"],"steps":inner["steps"],
        "worlds":inner["worlds"],"totals":copy.deepcopy(inner["totals"]),
        "identified_in_retained_worlds":sum(h["result"]["mapping_identified"] for h in inner["history"]),
        "active":None if w is None else {"id":w["id"],"observations":len(w["observations"]),
              "recent":copy.deepcopy(w["trace"][-3:])},
        "recent":[{"id":h["id"],"result":copy.deepcopy(h["result"])} for h in inner["history"][-2:]]}


def self_test():
    from unittest.mock import patch
    s=genesis.fresh()
    s["identity"]="functional-self-v38"
    step(s)
    restored=json.loads(json.dumps(s))
    assert step(s)==step(restored) and s==restored
    w=init(s)["active"]
    with patch.object(dw,"make_world",side_effect=AssertionError("Learner inspected hidden rules")):
        fitted=dw.fit(w["calibration"],True)
        candidates=infer(fitted,w["observations"])
        assert candidates and predict(fitted,candidates,0,"c0")
        plan(fitted,candidates,0,35)
    while init(s)["worlds"]<12:
        step(s)
    q=summary(s)
    assert q["steps"]==12*TRAIN and q["identified_in_retained_worlds"]==12
    for p,r in q["totals"].items():
        assert sum(r["source_"+k] for k in ("correct","wrong","unknown"))==12*TEST
        assert sum(r["effect_"+k] for k in ("correct","wrong","unknown"))==12*TEST
        assert r["plans"]+r["abstained"]==12*TASKS
        assert r["achieved"]+r["failed"]==r["plans"]
    assert q["totals"]["self_model"]["source_wrong"]==0
    assert q["totals"]["self_model"]["effect_wrong"]==0
    assert q["totals"]["self_model"]["false_capability"]==0
    assert q["totals"]["self_model"]["achieved"]==q["totals"]["self_model"]["feasible"]
    assert not s["observations"] and s["age"]==0
    assert summary(json.loads(json.dumps(s)))==q
    print("PASS: learned command mapping, attribution ambiguity, own reachability, persistence")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
