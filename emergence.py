"""GENESIS 4.8: compositional transfer to unfamiliar toy commands.

Source transition models are learned from observations, then composed to
hypothesize the effects of opaque target commands. All sequences are inert
labels for finite simulated transitions, never executable host commands.
"""
import copy
from collections import deque
from itertools import product
import json
import random

import dynamic_world as dw
import generalization as gen
import metacognition as meta
import society
import exam

COMMANDS=("u","v","w","z")
SEQUENCES=tuple(p for n in (2,3) for p in product(dw.ACTIONS,repeat=n))
METHODS=("transfer","direct","table")
CALIBRATION=6
SOURCE_ROWS=16
TASKS=16
MAX_DEPTH=4
LIMIT=8


def init(state):
    return state.setdefault("emergence",{"introduced_at":state["age"],
        "worlds":0,"steps":0,"history":[],"totals":{}})


def source_model(rows):
    agent={"id":"A","own":[],"received":[]}
    for s,a,y in rows:
        sender=a[-1].upper()
        agent["own" if sender=="A" else "received"].append(society.report(sender,[s,a,y]))
    fitted=meta.fit(agent)
    return {a:[meta.predict(agent,fitted,s,a)[0] for s in dw.STATES] for a in dw.ACTIONS}


def compose(model,s,sequence):
    for a in sequence:
        s=model[a][s]
        if s is None:
            return None
    return s


def fit(source,rows,method):
    # Source model is frozen before target examples. Unknown predictions
    # cannot disprove a candidate or supply affirmative evidence.
    fitted={}
    for c in COMMANDS:
        examples=[(s,y) for s,a,y in rows if a==c]
        direct=gen.fit([[s,"move_a",y] for s,y in examples])
        candidates=[]
        if method=="transfer":
            for seq in SEQUENCES:
                values=[compose(source,s,seq) for s,y in examples]
                if sum(v is not None for v in values)>=3 and all(
                    v is None or v==y for v,(_,y) in zip(values,examples)):
                    candidates.append(seq)
        fitted[c]={"seen":dict(examples),"direct":direct,"candidates":candidates}
    return fitted


def predict(source,fitted,s,c,method):
    row=fitted[c]
    if s in row["seen"]:
        return row["seen"][s],"observed"
    if method=="transfer" and row["candidates"]:
        values={compose(source,s,p) for p in row["candidates"]}
        if len(values)==1 and None not in values:
            return next(iter(values)),"composition"
    if method!="table":
        return gen.predict(row["direct"],s,"move_a",allow_exact=False),"direct"
    return None,"unknown"


def plan(table,start,target):
    if start==target:
        return []
    queue=deque([(start,[])])
    seen={start}
    while queue:
        s,path=queue.popleft()
        if len(path)>=MAX_DEPTH:
            continue
        for c in COMMANDS:
            y=table[c][s]
            if y is None:
                continue
            if y==target:
                return path+[c]
            if y not in seen:
                seen.add(y)
                queue.append((y,path+[c]))
    return None


def trial(state):
    inner=init(state)
    i=inner["worlds"]
    seed=state["identity"]+":emergence:"+str(i)
    rng=random.Random(seed)
    source_rules=dw.make_world(seed)
    target_rules=source_rules if i%2==0 else exam.shifted(seed)
    kind="preserved" if i%2==0 else "shifted"
    source_rows=[[s,a,source_rules[a][s]] for a in dw.ACTIONS
        for s in rng.sample(list(dw.STATES),SOURCE_ROWS)]
    source=source_model(source_rows)
    hidden=dict(zip(COMMANDS,rng.sample(SEQUENCES,len(COMMANDS))))
    truth={c:[compose(target_rules,s,seq) for s in dw.STATES] for c,seq in hidden.items()}
    rows=[]
    heldout=[]
    for c in COMMANDS:
        states=list(dw.STATES)
        rng.shuffle(states)
        rows.extend([s,c,truth[c][s]] for s in states[:CALIBRATION])
        heldout.extend((s,c) for s in states[CALIBRATION:])
    tasks=rng.sample([(s,t) for s in dw.STATES for t in dw.STATES if s!=t],TASKS)
    results={}
    example=None
    for method in METHODS:
        fitted=fit(source,rows,method)
        table={c:[predict(source,fitted,s,c,method)[0] for s in dw.STATES] for c in COMMANDS}
        counts={"correct":0,"incorrect":0,"unknown":0,"composition_correct":0,
                "composition_wrong":0,"plans_achieved":0,"plans_failed":0,
                "plans_unknown":0,"feasible":0,"identified_sequences":0}
        for c in COMMANDS:
            counts["identified_sequences"]+=int(fitted[c]["candidates"]==[hidden[c]])
        for s,c in heldout:
            p,origin=predict(source,fitted,s,c,method)
            y=truth[c][s]
            counts["unknown" if p is None else "correct" if p==y else "incorrect"]+=1
            if origin=="composition":
                counts["composition_correct" if p==y else "composition_wrong"]+=1
                if example is None and p==y:
                    example={"command":c,"start":s,"forecast":p,"observed":y,
                        "candidate_sequences":[list(x) for x in fitted[c]["candidates"]]}
        for start,target in tasks:
            counts["feasible"]+=int(plan(truth,start,target) is not None)
            path=plan(table,start,target)
            if path is None:
                counts["plans_unknown"]+=1
                continue
            y=start
            for c in path:
                y=truth[c][y]
            counts["plans_achieved" if y==target else "plans_failed"]+=1
        results[method]=counts
        total=inner["totals"].setdefault(kind,{}).setdefault(method,dict.fromkeys(counts,0))
        for k,v in counts.items():
            total[k]+=v
    entry={"id":i+1,"kind":kind,"source_observations":len(source_rows),
           "target_observations":len(rows),"results":results,"example":example}
    inner["history"].append(entry)
    del inner["history"][:-LIMIT]
    inner["worlds"]+=1
    inner["steps"]+=1
    return entry


def summary(state):
    return copy.deepcopy(init(state))


def self_test():
    from unittest.mock import patch
    import genesis
    model={a:list(range(36)) for a in dw.ACTIONS}
    model["touch_a"]=[s^2 for s in dw.STATES]
    with patch.object(dw,"make_world",side_effect=AssertionError("Learner inspected hidden rules")):
        assert compose(model,0,("touch_a","touch_a"))==0
        data=[[s,"u",s] for s in range(CALIBRATION)]
        f=fit(model,data,"transfer")
        assert predict(model,f,12,"u","transfer")[0]==12
        assert predict(model,fit(model,data,"table"),12,"u","table")[0] is None
    s=genesis.fresh()
    s["identity"]="emergence-test-v48"
    for _ in range(16):
        trial(s)
    q=summary(s)
    assert q["worlds"]==16 and len(q["history"])==LIMIT
    for kind,totals in q["totals"].items():
        for p,r in totals.items():
            assert r["correct"]+r["incorrect"]+r["unknown"]==8*4*(36-CALIBRATION)
            assert r["plans_achieved"]+r["plans_failed"]+r["plans_unknown"]==8*TASKS
    assert q["totals"]["preserved"]["transfer"]["composition_correct"]>0
    restored=json.loads(json.dumps(s))
    assert trial(s)==trial(restored) and summary(s)==summary(restored)
    print("PASS: novel opaque commands, composed source models, heldout evaluation, bounded planning")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
