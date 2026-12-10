"""GENESIS 4.5: bounded counterfactual simulation in the shared toy world.

Forecasts remain separate from observations. A partner's public action
history supplies a simple empirical distribution, not access to its mind.
"""
import copy
from functools import lru_cache
import json
import random

import dynamic_world as dw
import society
import metacognition as meta
import exam

POLICY="imagination"
DEPTH=4
WINDOW=24
LIMIT=8


def init(agent):
    return agent.setdefault("future",{"partner_actions":[],"decisions":0,
        "changed":0,"checks":0,"correct":0,"wrong":0,"unknown":0,"recent":[]})


def observe_partner(agent,action):
    other=society.ACTORS[1-society.ACTORS.index(agent["id"])]
    if action not in society.ACTIONS[other]+("wait",):
        raise ValueError("Invalid toy action")
    h=init(agent)["partner_actions"]
    h.append(action)
    del h[:-WINDOW]


def imagine(agent,start,target,baseline,predictor=None,uniform=False,depth=DEPTH,context_weights=None):
    if not 1<=depth<=DEPTH:
        raise ValueError("Invalid horizon")
    actor=agent["id"]
    other=society.ACTORS[1-society.ACTORS.index(actor)]
    fitted=meta.fit(agent)
    history=agent.get("future",{}).get("partner_actions",[])
    own=society.ACTIONS[actor]+("wait",)
    foreign=society.ACTIONS[other]+("wait",)
    weights={a:1+(0 if uniform else history.count(a)) for a in foreign}
    if context_weights is not None:
        if set(context_weights)!=set(foreign) or any(type(v) is not int or v<1 or v>49 for v in context_weights.values()):
            raise ValueError("Invalid bounded partner weights")
        weights=dict(context_weights)
    total=sum(weights.values())

    @lru_cache(None)
    def transition(s,a):
        if a=="wait":
            return s
        return predictor(agent,fitted,s,a) if predictor else meta.predict(agent,fitted,s,a)[0]

    @lru_cache(None)
    def value(s,turn,left):
        if s==target:
            return 1.0
        if not left:
            return 0.0
        if turn==actor:
            return max(edge(s,a,other,left) for a in own)
        return sum(weights[a]*edge(s,a,actor,left) for a in foreign)/total

    def edge(s,a,next_turn,left):
        y=transition(s,a)
        # Unknown transitions contribute no predicted success; they are
        # not treated as actual failures or filled with fabricated facts.
        return 0.0 if y is None else value(y,next_turn,left-1)

    alternatives=[]
    for a in own:
        y=transition(start,a)
        branches=[]
        if y is not None and y!=target and depth>=2:
            for b in foreign:
                z=transition(y,b)
                branches.append({"partner_action":b,"weight":weights[b]/total,
                    "imagined_state":z,"goal_value":edge(y,b,actor,depth-1)})
        alternatives.append({"action":a,"imagined_state":y,
            "goal_value":edge(start,a,other,depth),"branches":branches})
    best=max(r["goal_value"] for r in alternatives)
    selected=baseline if best==0 or any(r["action"]==baseline and r["goal_value"]==best
        for r in alternatives) else next(r["action"] for r in alternatives if r["goal_value"]==best)
    return selected,{"source":"imagined","start":start,"target":target,"horizon":depth,
        "baseline":baseline,"selected":selected,"alternatives":alternatives,
        "nodes":value.cache_info().currsize,"partner_weights":weights}


def account(agent,frame,actual):
    q=init(agent)
    q["decisions"]+=1
    q["changed"]+=int(frame["selected"]!=frame["baseline"])
    predicted=next(r["imagined_state"] for r in frame["alternatives"] if r["action"]==frame["selected"])
    q["checks"]+=1
    q["unknown" if predicted is None else "correct" if predicted==actual else "wrong"]+=1
    q["recent"].append({**copy.deepcopy(frame),"observed_next":actual})
    del q["recent"][:-LIMIT]


def summary(agent):
    return copy.deepcopy(init(agent))


def benchmark():
    totals={p:dict(tasks=0,achieved=0,actions=0,changed=0,checks=0,correct=0,wrong=0,unknown=0)
            for p in ("optimistic","uniform","learned")}
    example=None
    for i in range(12):
        seed="future:"+str(i)
        rules=(dw.make_world if i<6 else exam.shifted)(seed)
        rng=random.Random(i+450)
        base={"id":"A","own":[],"received":[]}
        for a in dw.ACTIONS:
            source=a[-1].upper()
            for s in rng.sample(list(dw.STATES),16):
                base["own" if source=="A" else "received"].append(society.report(source,[s,a,rules[a][s]]))
        foreign=society.ACTIONS["B"]+("wait",)
        habit=rng.choice(foreign)
        def partner_action():
            return habit if rng.random()<.75 else rng.choice(foreign)
        for _ in range(WINDOW):
            observe_partner(base,partner_action())
        tasks=rng.sample([(s,t) for s in dw.STATES for t in dw.STATES if s!=t],16)
        for start,target in tasks:
            sequence=[partner_action() for _ in range(4)]
            for policy,r in totals.items():
                agent=copy.deepcopy(base)
                s=start
                r["tasks"]+=1
                for j in range(8):
                    frame=None
                    if j%2==0:
                        baseline=meta.choose(agent,s,target)[0]
                        a=baseline
                        if policy!="optimistic":
                            a,frame=imagine(agent,s,target,baseline,uniform=policy=="uniform",depth=min(DEPTH,8-j))
                    else:
                        a=sequence[j//2]
                        observe_partner(agent,a)
                    y=s if a=="wait" else rules[a][s]
                    if frame is not None:
                        account(agent,frame,y)
                        if example is None and a!=baseline:
                            example=copy.deepcopy(frame)
                    s=y
                    r["actions"]+=1
                    if s==target:
                        r["achieved"]+=1
                        break
                q=summary(agent)
                for k in ("changed","checks","correct","wrong","unknown"):
                    r[k]+=q[k]
    return {"worlds":12,"tasks_per_world":16,"totals":totals,"example":example}


def self_test():
    from unittest.mock import patch
    agent={"id":"A","own":[],"received":[]}
    rules=dw.make_world("future-fixture")
    for a in dw.ACTIONS:
        source=a[-1].upper()
        for s in dw.STATES:
            agent["own" if source=="A" else "received"].append(society.report(source,[s,a,rules[a][s]]))
    before=copy.deepcopy(agent)
    with patch.object(dw,"make_world",side_effect=AssertionError("Planner inspected hidden world")):
        a,frame=imagine(agent,0,35,"wait")
        assert agent==before
        assert a in society.ACTIONS["A"]+("wait",)
        assert frame["source"]=="imagined" and len(frame["alternatives"])==3
        assert all(0<=r["goal_value"]<=1.000000001 for r in frame["alternatives"])
    account(agent,frame,0 if a=="wait" else rules[a][0])
    assert society.memory(agent)==society.memory(before)
    assert summary(json.loads(json.dumps(agent)))==summary(agent)
    q=benchmark()
    assert all(r["tasks"]==192 and r["achieved"]<=192 for r in q["totals"].values())
    assert all(r["checks"]==r["correct"]+r["wrong"]+r["unknown"] for r in q["totals"].values())
    assert q["totals"]["learned"]["changed"]>0
    print("PASS: bounded counterfactual branches, partner history, memory isolation, prospective checks")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
