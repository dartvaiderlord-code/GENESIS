"""GENESIS 2.7: two bounded learners in a shared mathematical world.

A and B have separate memories and can act only on their own simulated
object. A fixed alternating scheduler and an optional observation channel
are supplied by the experiment. No network, external actions or code exchange.
"""
from collections import deque
import copy
import json
import random

import dynamic_world as dw
import genesis

ACTORS = ("A","B")
ACTIONS = {"A":("move_a","touch_a"),"B":("move_b","touch_b")}
TASKS = 12
BUDGET = 16
HISTORY_LIMIT = 8


def memory(agent):
    return [r["transition"] for r in agent["own"]+agent["received"]]


def report(sender, row):
    return {"sender":sender,"transition":list(row)}


def receive(agent, packet):
    # A message describes one observed transition, not an instruction.
    if not isinstance(packet,dict) or set(packet)!={"sender","transition"}:
        raise ValueError("Invalid observation packet")
    sender=packet["sender"]
    row=packet["transition"]
    if sender not in ACTORS or sender==agent["id"] or not isinstance(row,list) or len(row)!=3:
        raise ValueError("Invalid sender or observation")
    s,a,y=row
    if type(s) is not int or type(y) is not int or s not in dw.STATES or y not in dw.STATES or a not in ACTIONS[sender]:
        raise ValueError("Invalid simulated transition")
    if any(r["transition"]==row for r in agent["received"]):
        return False
    if len(agent["received"])>=len(dw.STATES)*2:
        return False
    agent["received"].append(copy.deepcopy(packet))
    return True


def choose(agent,start,target):
    # The next actor is a state variable in search. Wait is a no-op, costs
    # one action, and lets the other participant take its scheduled turn.
    fitted=dw.fit(memory(agent),True)
    actor=agent["id"]
    queue=deque([(start,actor,())])
    seen={(start,actor)}
    probes=[]
    while queue:
        s,turn,path=queue.popleft()
        if s==target and path:
            return path[0],"predicted_plan"
        other=ACTORS[1-ACTORS.index(turn)]
        for a in ACTIONS[turn]+("wait",):
            outputs={s} if a=="wait" else dw.possible(fitted,s,a)
            if len(outputs)==1:
                nxt=next(iter(outputs))
                if (nxt,other) not in seen:
                    seen.add((nxt,other))
                    queue.append((nxt,other,path+(a,)))
            elif turn==actor:
                probes.append((len(path),-len(outputs),path+(a,)))
    if probes:
        return min(probes)[2][0],"probe"
    return "wait","no_known_plan"


def new_pair(tasks):
    return {"current":tasks[0][0],"task":0,"turn":"A","task_actions":0,
            "solved":0,"actions":0,"messages":0,"trace":[],
            "agents":{p:{"id":p,"own":[],"received":[]} for p in ACTORS}}


def new_world(state):
    n=init(state)["worlds"]+1
    seed=state["identity"]+":society:"+str(n)
    tasks=[list(x) for x in random.Random(seed+":tasks").sample(
        [(s,t) for s in dw.STATES for t in dw.STATES if s!=t],TASKS)]
    return {"id":n,"seed":seed,"tasks":tasks,
            "pairs":{p:new_pair(tasks) for p in ("exchange","silent")}}


def tick(pair,tasks,rules,exchange):
    if pair["task"]>=len(tasks):
        return
    actor=pair["turn"]
    other=ACTORS[1-ACTORS.index(actor)]
    agent=pair["agents"][actor]
    s=pair["current"]
    target=tasks[pair["task"]][1]
    action,reason=choose(agent,s,target)
    assert action=="wait" or action in ACTIONS[actor]
    y=s if action=="wait" else rules[action][s]
    delivered=False
    if action!="wait":
        row=[s,action,y]
        if not any(r["transition"]==row for r in agent["own"]):
            packet=report(actor,row)
            agent["own"].append(packet)
            if exchange:
                delivered=receive(pair["agents"][other],packet)
                pair["messages"]+=int(delivered)
    pair["trace"].append({"task":pair["task"],"actor":actor,"before":s,"action":action,
        "after":y,"reason":reason,"observation_shared":delivered})
    pair["current"]=y
    pair["actions"]+=1
    pair["task_actions"]+=1
    pair["turn"]=other
    if y==target or pair["task_actions"]==BUDGET:
        pair["solved"]+=int(y==target)
        pair["task"]+=1
        pair["task_actions"]=0
        pair["turn"]="A"
        if pair["task"]<len(tasks):
            pair["current"]=tasks[pair["task"]][0]


def init(state):
    return state.setdefault("society",{"introduced_at":state["age"],"worlds":0,
        "steps":0,"active":None,"history":[],"totals":{}})


def step(state):
    inner=init(state)
    if inner["active"] is None:
        inner["active"]=new_world(state)
    w=inner["active"]
    rules=dw.make_world(w["seed"])
    for policy,pair in w["pairs"].items():
        tick(pair,w["tasks"],rules,policy=="exchange")
    inner["steps"]+=1
    if all(p["task"]==TASKS for p in w["pairs"].values()):
        for policy,pair in w["pairs"].items():
            total=inner["totals"].setdefault(policy,{"tasks":0,"solved":0,"actions":0,"messages":0})
            total["tasks"]+=TASKS
            for key in ("solved","actions","messages"):
                total[key]+=pair[key]
        inner["history"].append(copy.deepcopy(w))
        del inner["history"][:-HISTORY_LIMIT]
        inner["worlds"]+=1
        inner["active"]=None
    return inner["steps"]


def summary(state):
    inner=init(state)
    w=inner["active"]
    active=None
    if w:
        active={"id":w["id"],"pairs":{}}
        for policy,p in w["pairs"].items():
            active["pairs"][policy]={"task":p["task"],"solved":p["solved"],
                "current":dw.decode(p["current"]),"turn":p["turn"],
                "target":dw.decode(w["tasks"][p["task"]][1]) if p["task"]<TASKS else None,
                "messages":p["messages"],"memory":{a:{"own":len(m["own"]),
                    "received":len(m["received"])} for a,m in p["agents"].items()},
                "recent":copy.deepcopy(p["trace"][-6:])}
    return {"introduced_at":inner["introduced_at"],"steps":inner["steps"],
            "worlds":inner["worlds"],"totals":copy.deepcopy(inner["totals"]),"active":active}


def self_test():
    from unittest.mock import patch
    s=genesis.fresh()
    s["identity"]="society-test-v27"
    with patch.object(dw,"make_world",side_effect=AssertionError("Learner inspected hidden rules")):
        assert choose({"id":"A","own":[],"received":[]},0,35)[0] in ACTIONS["A"]+("wait",)
    for _ in range(5):
        step(s)
    restored=json.loads(json.dumps(s))
    assert step(s)==step(restored) and s==restored
    while init(s)["worlds"]<8:
        step(s)
        assert init(s)["steps"]<=8*TASKS*BUDGET
    q=summary(s)
    assert q["worlds"]==8 and q["totals"]["exchange"]["messages"]>0
    assert q["totals"]["silent"]["messages"]==0
    for p,r in q["totals"].items():
        assert r["tasks"]==96 and r["actions"]<=96*BUDGET
    for w in init(s)["history"]:
        rules=dw.make_world(w["seed"])
        for policy,p in w["pairs"].items():
            assert p["messages"]==sum(len(a["received"]) for a in p["agents"].values())
            for a in p["agents"].values():
                assert all(r["sender"]==a["id"] for r in a["own"])
                assert all(r["sender"]!=a["id"] for r in a["received"])
                if policy=="silent":
                    assert not a["received"]
                for r in a["received"]:
                    assert r in p["agents"][r["sender"]]["own"]
            for t in p["trace"]:
                assert t["action"] in ACTIONS[t["actor"]]+("wait",)
                assert t["after"]==(t["before"] if t["action"]=="wait" else rules[t["action"]][t["before"]])
            for i,(start,target) in enumerate(w["tasks"]):
                rows=[t for t in p["trace"] if t["task"]==i]
                assert 1<=len(rows)<=BUDGET and rows[0]["before"]==start
                assert all(x["after"]==y["before"] for x,y in zip(rows,rows[1:]))
                assert all(t["actor"]==ACTORS[j%2] for j,t in enumerate(rows))
                assert rows[-1]["after"]==target or len(rows)==BUDGET
    assert not s["observations"] and s["age"]==0
    assert summary(json.loads(json.dumps(s)))==q
    print("PASS: shared state, private memory, bounded data exchange, matched tasks, persistence")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
