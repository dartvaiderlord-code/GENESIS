"""GENESIS 2.6: learning and planning in a finite dynamic object world.

Two simulated objects with positions and binary properties. The learner sees
only the current state, target, action labels and observed transitions.
All actions are mathematical simulation, with no external effects.
"""
import copy
from collections import deque
import itertools
import json
import random

import genesis

STATES = tuple(range(36))
ACTIONS = ("move_a", "move_b", "touch_a", "touch_b")
BUDGET = 12
TASKS = 12
HISTORY_LIMIT = 12


def decode(s):
    if type(s) is not int or s not in STATES:
        raise ValueError("Invalid simulated state")
    return [s//12,(s//4)%3,(s//2)%2,s%2]


def encode(v):
    return v[0]*12+v[1]*4+v[2]*2+v[3]


def transition(s, rule):
    p=decode(s)
    actor,delta,condition,changed=rule
    p[actor]=(p[actor]+delta)%3
    # Coupling is evaluated after movement.
    trigger=condition=="always" or (condition=="same" and p[0]==p[1]) or (
        condition=="apart" and p[0]!=p[1])
    if trigger and changed!=-1:
        p[2+changed]^=1
    return encode(p)


def candidates(action):
    actor=0 if action.endswith("_a") else 1
    deltas=(-1,1) if action.startswith("move") else (0,)
    return [list(x) for x in itertools.product((actor,),deltas,
                    ("always","same","apart"),(-1,0,1))]


TABLES={a:sorted(set(tuple(transition(s,r) for s in STATES)
                     for r in candidates(a))) for a in ACTIONS}


def make_world(seed):
    rng=random.Random(seed)
    # Both positions can change; touch actions allow both properties to
    # change. At least one move has a coupled effect on the other object.
    rules={
        "move_a":[0,rng.choice((-1,1)),"same",1],
        "move_b":[1,rng.choice((-1,1)),rng.choice(("same","apart")),0],
        "touch_a":[0,0,"always",0],
        "touch_b":[1,0,"always",1]}
    return {a:tuple(transition(s,r) for s in STATES) for a,r in rules.items()}


def fit(observations, generalize):
    seen={a:{} for a in ACTIONS}
    for s,a,y in observations:
        seen[a][s]=y
    models={a:[t for t in TABLES[a] if all(t[s]==y for s,y in seen[a].items())]
               for a in ACTIONS} if generalize else {}
    return seen,models


def possible(fitted,s,a):
    seen,models=fitted
    if s in seen[a]:
        return {seen[a][s]}
    if a in models and models[a]:
        return {t[s] for t in models[a]}
    return set(STATES)


def choose(observations,start,target,policy,seed):
    if policy=="random":
        return random.Random(seed).choice(ACTIONS),"random",None
    fitted=fit(observations,policy=="model")
    queue=deque([(start,())])
    seen={start}
    probes=[]
    while queue:
        s,path=queue.popleft()
        if s==target and path:
            action=path[0]
            return action,"plan",next(iter(possible(fitted,start,action)))
        for a in ACTIONS:
            outputs=possible(fitted,s,a)
            if len(outputs)==1:
                nxt=next(iter(outputs))
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt,path+(a,)))
            else:
                probes.append((len(path),-len(outputs),path+(a,)))
    if probes:
        action=min(probes)[2][0]
        options=possible(fitted,start,action)
        return action,"explore",next(iter(options)) if len(options)==1 else None
    return ACTIONS[0],"recheck",None


def init(state):
    return state.setdefault("dynamic_world",{"introduced_at":state["age"],"worlds":0,
        "steps":0,"active":None,"history":[],"totals":{}})


def new_world(state):
    n=init(state)["worlds"]+1
    seed=state["identity"]+":dynamic:"+str(n)
    rng=random.Random(seed+":tasks")
    tasks=rng.sample([(s,t) for s in STATES for t in STATES if s!=t],TASKS)
    return {"id":n,"seed":seed,"tasks":[list(x) for x in tasks],
        "agents":{p:{"observations":[],"current":tasks[0][0],"task":0,
                      "presses":0,"solved":0,"total_actions":0,"trace":[],
                      "certain":0,"correct":0,"novel_predictions":0}
                  for p in ("model","table","random")}}


def tick(agent,policy,tasks,rules,seed):
    if agent["task"]==len(tasks):
        return
    start,target=tasks[agent["task"]]
    s=agent["current"]
    a,reason,pred=choose(agent["observations"],s,target,policy,
                         seed+":"+str(agent["total_actions"]))
    novel=not any(x[0]==s and x[1]==a for x in agent["observations"])
    y=rules[a][s]
    if novel:
        agent["observations"].append([s,a,y])
    agent["presses"]+=1
    agent["total_actions"]+=1
    if pred is not None:
        agent["certain"]+=1
        agent["correct"]+=int(pred==y)
        agent["novel_predictions"]+=int(novel)
    agent["trace"].append({"task":agent["task"],"before":s,"action":a,
        "predicted":pred,"after":y,"reason":reason,"novel_transition":novel})
    agent["current"]=y
    if y==target or agent["presses"]==BUDGET:
        agent["solved"]+=int(y==target)
        agent["task"]+=1
        agent["presses"]=0
        if agent["task"]<len(tasks):
            agent["current"]=tasks[agent["task"]][0]


def step(state):
    inner=init(state)
    if inner["active"] is None:
        inner["active"]=new_world(state)
    w=inner["active"]
    rules=make_world(w["seed"])
    for policy,agent in w["agents"].items():
        tick(agent,policy,w["tasks"],rules,w["seed"])
    inner["steps"]+=1
    if all(a["task"]==TASKS for a in w["agents"].values()):
        for p,a in w["agents"].items():
            total=inner["totals"].setdefault(p,{"tasks":0,"solved":0,"total_actions":0,
                "certain":0,"correct":0,"novel_predictions":0})
            total["tasks"]+=TASKS
            for k in total:
                if k!="tasks":
                    total[k]+=a[k]
        inner["history"].append(copy.deepcopy(w))
        del inner["history"][:-HISTORY_LIMIT]
        inner["worlds"]+=1
        inner["active"]=None
    return inner["steps"]


def summary(state):
    inner=init(state)
    w=inner["active"]
    agents={}
    if w:
        for p,a in w["agents"].items():
            agents[p]={k:a[k] for k in ("task","solved","total_actions","certain","correct","novel_predictions")}
            agents[p]["current"]=decode(a["current"])
            agents[p]["target"]=decode(w["tasks"][a["task"]][1]) if a["task"]<TASKS else None
            agents[p]["recent"]=copy.deepcopy(a["trace"][-6:])
    return {"introduced_at":inner["introduced_at"],"steps":inner["steps"],
            "worlds":inner["worlds"],"totals":copy.deepcopy(inner["totals"]),
            "active":None if w is None else {"id":w["id"],"agents":agents}}


def self_test():
    from unittest.mock import patch
    import sys
    assert all(encode(decode(s))==s for s in STATES)
    assert decode(transition(encode([0,1,0,0]),[0,1,"same",1]))==[1,1,0,1]
    assert decode(transition(encode([0,2,0,0]),[0,1,"same",1]))==[1,2,0,0]
    with patch.object(sys.modules[__name__],"make_world",side_effect=AssertionError("Learner read hidden rules")):
        a,reason,p=choose([],0,35,"model","fixture")
        assert a in ACTIONS
    s=genesis.fresh()
    s["identity"]="dynamic-test-v26"
    for _ in range(5):
        step(s)
    restored=json.loads(json.dumps(s))
    assert step(s)==step(restored) and s==restored
    while init(s)["worlds"]<8:
        step(s)
        assert init(s)["steps"]<=8*TASKS*BUDGET
    q=summary(s)
    assert q["worlds"]==8
    for p,r in q["totals"].items():
        assert r["tasks"]==96 and r["total_actions"]<=96*BUDGET
        assert r["certain"]==r["correct"]
    assert q["totals"]["model"]["novel_predictions"]>0
    for w in init(s)["history"]:
        rules=make_world(w["seed"])
        for a in w["agents"].values():
            assert all(rules[t["action"]][t["before"]]==t["after"] for t in a["trace"])
            assert all(sum(t["task"]==i for t in a["trace"])<=BUDGET for i in range(TASKS))
    assert not s["observations"] and s["age"]==0
    assert summary(json.loads(json.dumps(s)))==q
    print("PASS: dynamic coupled objects, predictive planning, equal action limits, persistence")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
