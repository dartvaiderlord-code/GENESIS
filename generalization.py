"""GENESIS 3.3: learn compact feature projections from simulated transitions.

No generated executable code. Every representation is a bounded tuple of
observable feature indices and an empirical table of output-component deltas.
"""
from collections import deque
import itertools
import json
import random

import dynamic_world as dw
import society

FEATURES=("position_a","position_b","property_a","property_b","relative_position")
MODULI=(3,3,2,2)
MIN_ROWS=4
MIN_BUCKET=2
PROJECTIONS=[p for n in range(3) for p in itertools.combinations(range(len(FEATURES)),n)]
POLICY="goal_abstract"


def features(s):
    v=dw.decode(s)
    return v+[(v[1]-v[0])%3]


def key(s,projection):
    v=features(s)
    return tuple(v[i] for i in projection)


def delta(s,y,component):
    return (dw.decode(y)[component]-dw.decode(s)[component])%MODULI[component]


def component_model(rows,component,projections=PROJECTIONS):
    if len(rows)<MIN_ROWS:
        return None
    ranked=[]
    for p in projections:
        buckets={}
        for s,_,y in rows:
            buckets.setdefault(key(s,p),[]).append(delta(s,y,component))
        if any(len(set(vals))!=1 for vals in buckets.values()):
            continue
        supported={k:vals[0] for k,vals in buckets.items() if len(vals)>=MIN_BUCKET}
        coverage=sum(len(buckets[k]) for k in supported)
        if coverage*2<len(rows):
            continue
        # A bucket must have another example when one example is removed.
        # Rank by this coverage, then number of retained features.
        ranked.append((-coverage,len(p),p,supported))
    if not ranked:
        return None
    _,_,p,table=min(ranked,key=lambda r:r[:3])
    return {"projection":p,"table":table}


def fit(observations,projections=PROJECTIONS):
    seen={a:{} for a in dw.ACTIONS}
    for s,a,y in observations:
        if s in seen[a] and seen[a][s]!=y:
            raise ValueError("Inconsistent observations in deterministic world")
        seen[a][s]=y
    models={}
    for a in dw.ACTIONS:
        rows=[(s,a,y) for s,y in sorted(seen[a].items())]
        models[a]=[component_model(rows,c,projections) for c in range(4)]
    return seen,models


def predict(fitted,s,a,allow_exact=True):
    seen,models=fitted
    if allow_exact and s in seen[a]:
        return seen[a][s]
    values=dw.decode(s)
    for c,m in enumerate(models[a]):
        if m is None:
            return None
        k=key(s,m["projection"])
        if k not in m["table"]:
            return None
        values[c]=(values[c]+m["table"][k])%MODULI[c]
    return dw.encode(values)


def describe(fitted):
    return {a:[None if m is None else {"features":[FEATURES[i] for i in m["projection"]],
                       "categories":len(m["table"])} for m in models]
            for a,models in fitted[1].items()}


def choose(agent,start,target):
    fitted=fit(society.memory(agent))
    actor=agent["id"]
    queue=deque([(start,actor,[])])
    visited={(start,actor)}
    probes=[]
    while queue:
        s,turn,path=queue.popleft()
        if s==target and path:
            return path[0],"predicted_plan"
        other=society.ACTORS[1-society.ACTORS.index(turn)]
        for a in society.ACTIONS[turn]+("wait",):
            nxt=s if a=="wait" else predict(fitted,s,a)
            if nxt is None:
                if turn==actor:
                    probes.append((len(path),path+[a]))
            elif (nxt,other) not in visited:
                visited.add((nxt,other))
                queue.append((nxt,other,path+[a]))
    return (min(probes)[1][0],"probe") if probes else ("wait","no_known_plan")


def score(fitted,rules,heldout):
    counts={"correct":0,"incorrect":0,"unknown":0}
    for s,a in heldout:
        p=predict(fitted,s,a,allow_exact=False)
        counts["unknown" if p is None else "correct" if p==rules[a][s] else "incorrect"]+=1
    return counts


def benchmark():
    totals={k:{"correct":0,"incorrect":0,"unknown":0}
            for k in ("projection","constant","old_after_change","refit_after_change")}
    example=None
    for i in range(12):
        rules=dw.make_world("abstraction:"+str(i))
        changed=next(r for j in range(64) if
                     (r:=dw.make_world("shift:"+str(i)+":"+str(j)))!=rules)
        rng=random.Random(i+330)
        calibration=[]
        heldout=[]
        for a in dw.ACTIONS:
            states=list(dw.STATES)
            rng.shuffle(states)
            calibration.extend((s,a) for s in states[:12])
            heldout.extend((s,a) for s in states[12:])
        rows=[[s,a,rules[a][s]] for s,a in calibration]
        fitted=fit(rows)
        refitted=fit([[s,a,changed[a][s]] for s,a in calibration])
        for name,model,truth in (("projection",fitted,rules),
                  ("constant",fit(rows,[()]),rules),
                  ("old_after_change",fitted,changed),
                  ("refit_after_change",refitted,changed)):
            result=score(model,truth,heldout)
            for k,v in result.items():
                totals[name][k]+=v
        if example is None:
            example=describe(fitted)
    return {"worlds":12,"training_per_world":48,"heldout_per_world":96,
            "totals":totals,"example":example}


def self_test():
    from unittest.mock import patch
    rules=dw.make_world("fixture")
    rows=[[s,"move_a",rules["move_a"][s]] for s in dw.STATES[:12]]
    with patch.object(dw,"make_world",side_effect=AssertionError("Learner inspected hidden world")):
        fitted=fit(rows)
        assert fitted[1]["move_a"][0] is not None
        assert predict(fitted,0,"touch_b") is None
        agent={"id":"A","own":[],"received":[]}
        assert choose(agent,0,35)[0] in society.ACTIONS["A"]+("wait",)
    q=benchmark()
    assert all(sum(x.values())==1152 for x in q["totals"].values())
    assert q["totals"]["projection"]["correct"]>q["totals"]["constant"]["correct"]
    assert q["totals"]["old_after_change"]["incorrect"]>0
    print("PASS: feature selection, unseen states, changed-rule negative control")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
