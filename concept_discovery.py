"""GENESIS 4.2: discover outcome categories from unlabelled toy episodes.

Observed transition deltas are grouped without teacher-supplied category
labels. Bounded feature conjunctions describe when each category occurs.
All rules are inert data; predictions are hypotheses within the simulation.
"""
import copy
import itertools
import json
import random

import dynamic_world as dw
import generalization as gen
import episodic_memory as episodic
import exam

POLICY="conceptual"
MIN_SUPPORT=3
MAX_CATEGORIES=36
MAX_TERMS=2


def change(s,y):
    return tuple(gen.delta(s,y,i) for i in range(4))


def matches(conditions,s):
    values=gen.features(s)
    return all(values[i]==v for i,v in conditions)


def discover(agent):
    q=agent.get("episodic",{})
    latest={}
    for row in q.get("episodes",[]):
        a=row["action"]
        if row["version"]==q["versions"][a]:
            latest[(a,row["state"])]=row
    model={}
    for a in dw.ACTIONS:
        rows=[r for (action,s),r in latest.items() if action==a]
        groups={}
        for r in rows:
            groups.setdefault(change(r["state"],r["result"]),[]).append(r)
        concepts=[]
        for effect,positive in sorted(groups.items()):
            if len(positive)<MIN_SUPPORT:
                continue
            candidates=set()
            for r in positive:
                features=gen.features(r["state"])
                for n in range(MAX_TERMS+1):
                    for indices in itertools.combinations(range(len(features)),n):
                        candidates.add(tuple((i,features[i]) for i in indices))
            # Require no observed counterexample and at least three
            # distinct supporting states. Prefer broad, simple descriptions.
            ranked=[]
            for conditions in candidates:
                selected=[r for r in rows if matches(conditions,r["state"])]
                if len(selected)<MIN_SUPPORT or any(
                        change(r["state"],r["result"])!=effect for r in selected):
                    continue
                ranked.append((-len(selected),len(conditions),conditions,selected))
            if not ranked:
                continue
            _,_,conditions,selected=min(ranked,key=lambda r:r[:3])
            identifier=a+":"+str(q["versions"][a])+":"+"".join(map(str,effect))
            concepts.append({"id":identifier,"action":a,"version":q["versions"][a],
                "effect":list(effect),"conditions":[list(c) for c in conditions],
                "support":len(selected),"group_size":len(positive),
                "episode_ids":sorted(r["id"] for r in selected)})
        model[a]=concepts[:MAX_CATEGORIES]
    return model


def predict(model,s,a):
    applicable=[c for c in model[a] if matches(c["conditions"],s)]
    effects={tuple(c["effect"]) for c in applicable}
    if len(effects)!=1:
        return None,[]
    delta=next(iter(effects))
    return dw.encode([(v+d)%m for v,d,m in zip(dw.decode(s),delta,gen.MODULI)]),[
        c["id"] for c in applicable]


def forecast(agent,model,fitted,s,a):
    p,name,links=episodic.predict(agent,fitted,s,a)
    if p is not None:
        return p,name,links,[]
    v,ids=predict(model,s,a)
    return (v,"concept",[],ids) if v is not None else (p,name,links,[])


def init(agent):
    return agent.setdefault("concept_discovery",{"used":0,"correct":0,"wrong":0})


def account(agent,ids,pred,actual):
    if ids:
        q=init(agent)
        q["used"]+=1
        q["correct" if pred==actual else "wrong"]+=1


def summary(agent):
    model=discover(agent)
    return {"categories":sum(len(c) for c in model.values()),
            "definitions":model,**copy.deepcopy(init(agent))}


def benchmark():
    totals={p:dict(correct=0,incorrect=0,unknown=0) for p in
            ("concepts","projection","constant","association")}
    example=None
    for i in range(16):
        rules=(dw.make_world if i<8 else exam.shifted)("concept-discovery:"+str(i))
        rng=random.Random(i+420)
        agent={"id":"A","own":[],"received":[]}
        calibration=[]
        heldout=[]
        for a in dw.ACTIONS:
            states=list(dw.STATES)
            rng.shuffle(states)
            for s in states[:12]:
                y=rules[a][s]
                calibration.append([s,a,y])
                episodic.remember(agent,s,a,y,a[-1].upper(),len(calibration),None,None,None,False)
            heldout.extend((s,a) for s in states[12:])
        model=discover(agent)
        projection=gen.fit(calibration)
        constant=gen.fit(calibration,[()])
        if example is None:
            example=model
        for s,a in heldout:
            options={"concepts":predict(model,s,a)[0],
                     "projection":gen.predict(projection,s,a,allow_exact=False),
                     "constant":gen.predict(constant,s,a,allow_exact=False),
                     "association":episodic.recall(agent,s,a)[0]}
            y=rules[a][s]
            for p,v in options.items():
                totals[p]["unknown" if v is None else "correct" if v==y else "incorrect"]+=1
    return {"worlds":16,"heldout_per_world":96,"totals":totals,"example":example}


def self_test():
    from unittest.mock import patch
    agent={"id":"A","own":[],"received":[]}
    for s in range(12):
        # A category distinguished by a single observable bit.
        y=s^2 if s%2==0 else s
        episodic.remember(agent,s,"touch_a",y,"A",s,None,None,None,False)
    with patch.object(dw,"make_world",side_effect=AssertionError("Learner inspected hidden world")):
        m=discover(agent)
        assert len(m["touch_a"])==2
        assert predict(m,12,"touch_a")[0]==14
        assert predict(m,13,"touch_a")[0]==13
    episodic.remember(agent,0,"touch_a",0,"A",12,None,None,2,True)
    assert not discover(agent)["touch_a"]
    assert summary(json.loads(json.dumps(agent)))==summary(agent)
    q=benchmark()
    assert all(sum(r.values())==16*96 for r in q["totals"].values())
    assert q["totals"]["concepts"]["correct"]>0
    print("PASS: unlabelled outcome groups, evidence-linked categories, heldout predictions, revision isolation")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
