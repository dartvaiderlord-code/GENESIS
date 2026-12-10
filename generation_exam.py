"""GENESIS 4.9: prospective strategy arbitration in bounded toy experiments.

Validate transfer, direct induction and conservative agreement on the same
examples. Choose per command before the heldout test. No executable
generated code, external objectives or changes to the learner's source.
"""
import copy
import json
import random

import genesis
import dynamic_world as dw
import emergence as em
import exam

BASE=("transfer","direct","agreement")
METHODS=BASE+("selected",)
TRAIN=6
VALIDATION=6
WORLDS=24
LIMIT=8


def init(state):
    return state.setdefault("generation_exam",{"introduced_at":state["age"],
        "worlds":0,"steps":0,"history":[],"totals":{}})


def options(source,rows):
    return {p:em.fit(source,rows,p) for p in ("transfer","direct")}


def predict(source,models,s,c,method):
    t=em.predict(source,models["transfer"],s,c,"transfer")[0]
    d=em.predict(source,models["direct"],s,c,"direct")[0]
    if method=="agreement":
        return t if t==d else None
    return t if method=="transfer" else d


def loss(p,y):
    return 1 if p is None else 0 if p==y else 3


def select(source,models,validation):
    scores={c:{p:0 for p in BASE} for c in em.COMMANDS}
    for s,c,y in validation:
        for p in BASE:
            scores[c][p]+=loss(predict(source,models,s,c,p),y)
    # Prefer transfer only when validation is at least as good as the
    # direct alternative; the conservative arm must earn its abstention.
    selected={c:min(BASE,key=lambda p:(scores[c][p],BASE.index(p))) for c in scores}
    return selected,scores


def trial(state):
    q=init(state)
    i=q["worlds"]
    seed=state["identity"]+":generation-exam:"+str(i)
    rng=random.Random(seed)
    kind=("preserved","shifted","mixed")[i%3]
    original=dw.make_world(seed)
    altered=exam.shifted(seed)
    if kind=="preserved":
        target=original
    elif kind=="shifted":
        target=altered
    else:
        target=dict(original)
        a=rng.choice(("move_b","touch_a"))
        target[a]=altered[a]
    source=em.source_model([[s,a,original[a][s]] for a in dw.ACTIONS
        for s in rng.sample(list(dw.STATES),em.SOURCE_ROWS)])
    hidden=dict(zip(em.COMMANDS,rng.sample(em.SEQUENCES,len(em.COMMANDS))))
    truth={c:[em.compose(target,s,seq) for s in dw.STATES] for c,seq in hidden.items()}
    train=[]
    validation=[]
    heldout=[]
    for c in em.COMMANDS:
        order=list(dw.STATES)
        rng.shuffle(order)
        train.extend([s,c,truth[c][s]] for s in order[:TRAIN])
        validation.extend([s,c,truth[c][s]] for s in order[TRAIN:TRAIN+VALIDATION])
        heldout.extend((s,c) for s in order[TRAIN+VALIDATION:])
    selected,scores=select(source,options(source,train),validation)
    # All arms get the same 12 examples, including validation. The
    # strategy choices are frozen before fitting and scoring these models.
    models=options(source,train+validation)
    tasks=rng.sample([(s,t) for s in dw.STATES for t in dw.STATES if s!=t],em.TASKS)
    result={}
    for p in METHODS:
        table={c:[predict(source,models,s,c,selected[c] if p=="selected" else p)
                  for s in dw.STATES] for c in em.COMMANDS}
        counts=dict(correct=0,incorrect=0,unknown=0,loss=0,achieved=0,failed=0,
                    abstained=0,feasible=0)
        for s,c in heldout:
            y=truth[c][s]
            v=table[c][s]
            counts["unknown" if v is None else "correct" if v==y else "incorrect"]+=1
            counts["loss"]+=loss(v,y)
        for start,goal in tasks:
            counts["feasible"]+=int(em.plan(truth,start,goal) is not None)
            path=em.plan(table,start,goal)
            if path is None:
                counts["abstained"]+=1
                continue
            current=start
            for c in path:
                current=truth[c][current]
            counts["achieved" if current==goal else "failed"]+=1
        result[p]=counts
        totals=q["totals"].setdefault(kind,{}).setdefault(p,dict.fromkeys(counts,0))
        for k,v in counts.items():
            totals[k]+=v
    entry={"id":i+1,"kind":kind,"train":len(train),"validation":len(validation),
           "heldout":len(heldout),"selected":selected,"validation_loss":scores,
           "results":result}
    q["history"].append(entry)
    del q["history"][:-LIMIT]
    q["worlds"]+=1
    q["steps"]+=1
    return entry


def summary(state):
    return copy.deepcopy(init(state))


def self_test():
    from unittest.mock import patch
    s=genesis.fresh()
    s["identity"]="generation-exam-v49"
    source={a:list(range(36)) for a in dw.ACTIONS}
    rows=[[x,c,x] for c in em.COMMANDS for x in range(6)]
    with patch.object(dw,"make_world",side_effect=AssertionError("Selection inspected hidden rules")):
        selected,_=select(source,options(source,rows),[[7,c,7] for c in em.COMMANDS])
        assert all(p in BASE for p in selected.values())
    for _ in range(WORLDS):
        trial(s)
    q=summary(s)
    assert q["worlds"]==WORLDS and len(q["history"])==LIMIT
    for kind,totals in q["totals"].items():
        for p,r in totals.items():
            assert r["correct"]+r["incorrect"]+r["unknown"]==8*4*(36-TRAIN-VALIDATION)
            assert r["loss"]==3*r["incorrect"]+r["unknown"]
            assert r["achieved"]+r["failed"]+r["abstained"]==8*em.TASKS
    restored=json.loads(json.dumps(s))
    assert trial(s)==trial(restored) and summary(s)==summary(restored)
    print("PASS prospective arbitration, matched validation, frozen evaluation, persistence")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
