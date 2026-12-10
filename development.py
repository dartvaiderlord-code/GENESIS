"""GENESIS 3.0: experience-derived planning skills.

Plans are sequences of existing simulated actions, not executable programs.
A bounded comparison of search strategies uses only an agent's own model.
No host actions, permissions, self-modification or network operations.
"""
from collections import deque
import copy
import itertools
import json

import dynamic_world as dw
import society

MAX_SKILLS=12
MAX_HISTORY=48
MAX_EXPANSIONS=192
MIN_COMPARISONS=4
FAILURE_COST=1000


def init(agent):
    return agent.setdefault("development",{"skills":{},"comparisons":[],
        "decisions":0,"macro_selected":0,"changed":0,"learned":0})


def available(agent):
    inner=init(agent)
    rows=[r for r in inner["skills"].values() if r["examples"]>=2]
    return sorted(rows,key=lambda r:(-r["examples"],-len(r["actions"]),r["actor"],r["actions"]))[:MAX_SKILLS]


def advance(fitted,s,actor,actions):
    for a in actions:
        if a not in society.ACTIONS[actor]+("wait",):
            return None
        options={s} if a=="wait" else dw.possible(fitted,s,a)
        if len(options)!=1:
            return None
        s=next(iter(options))
        actor=society.ACTORS[1-society.ACTORS.index(actor)]
    return s,actor


def search(fitted,start,target,actor,budget,skills=()):
    queue=deque([(start,actor,[],[])])
    # Record the best primitive length reaching a node. A later shorter
    # route must be reconsidered, even if it uses more macro decisions.
    best={(start,actor):0}
    expansions=0
    while queue and expansions<MAX_EXPANSIONS:
        s,turn,path,decisions=queue.popleft()
        if len(path)>best[(s,turn)]:
            continue
        if s==target and path:
            return {"found":True,"path":path,"decisions":len(decisions),
                    "expansions":expansions,"macro_uses":sum(len(x)>1 for x in decisions)}
        expansions+=1
        moves=[r["actions"] for r in skills if r["actor"]==turn]
        moves += [[a] for a in society.ACTIONS[turn]+("wait",)]
        for actions in moves:
            length=len(path)+len(actions)
            if length>budget:
                continue
            end=advance(fitted,s,turn,actions)
            if end is None or length>=best.get(end,budget+1):
                continue
            best[end]=length
            queue.append((end[0],end[1],path+actions,decisions+[actions]))
    return {"found":False,"path":[],"decisions":0,"expansions":expansions,"macro_uses":0}


def cost(result):
    return (result["expansions"]+4*len(result["path"])) if result["found"] else FAILURE_COST+result["expansions"]


def learn(agent,path):
    inner=init(agent)
    # Learn from a previously computed model-based plan, not from
    # an imagined claim of successful execution. Provenance is explicit.
    observed=set()
    for length in (2,3,4):
        for i in range(len(path)-length+1):
            actions=path[i:i+length]
            if all(a=="wait" for a in actions):
                continue
            actor=society.ACTORS[(society.ACTORS.index(agent["id"])+i)%2]
            key=actor+":"+",".join(actions)
            if key in observed:
                continue
            observed.add(key)
            if key not in inner["skills"]:
                if len(inner["skills"])>=96:
                    victim=min(inner["skills"],key=lambda k:(inner["skills"][k]["examples"],k))
                    del inner["skills"][victim]
                inner["skills"][key]={"actor":actor,"actions":actions[:],"examples":0,
                                      "source":"previous_model_based_plan"}
                inner["learned"]+=1
            inner["skills"][key]["examples"]+=1


def select(agent,start,target,budget,record=True):
    inner=init(agent)
    skills=available(agent)
    # Selection is frozen before either search; earlier same-budget
    # comparisons only. Both searches are run to audit the selected policy.
    prior=inner["comparisons"][-MAX_HISTORY:]
    comparable=[r for r in prior if r["had_skills"]]
    selected="macro" if skills and len(comparable)>=MIN_COMPARISONS and (
        sum(r["macro_cost"] for r in comparable)<sum(r["primitive_cost"] for r in comparable)) else "primitive"
    fitted=dw.fit(society.memory(agent),True)
    primitive=search(fitted,start,target,agent["id"],budget)
    macro=search(fitted,start,target,agent["id"],budget,skills) if skills else copy.deepcopy(primitive)
    result=macro if selected=="macro" else primitive
    reference=primitive["path"][0] if primitive["found"] else None
    action=result["path"][0] if result["found"] else None
    if action is None:
        action,reason=society.choose(agent,start,target)
        reason="fallback_"+reason
    else:
        reason="predicted_plan"
    if reference is None:
        reference=society.choose(agent,start,target)[0]
    entry={"selected":selected,"prior_comparisons":len(comparable),
        "had_skills":bool(skills),"skill_count":len(skills),
        "primitive_cost":cost(primitive),"macro_cost":cost(macro),
        "primitive":primitive,"macro":macro,"chosen_action":action,
        "chosen_macro_uses":result["macro_uses"],
        "reference_action":reference,"changed":action!=reference}
    if not record:
        return action,reason,entry
    inner["decisions"]+=1
    inner["macro_selected"]+=int(selected=="macro")
    inner["changed"]+=int(entry["changed"])
    inner["comparisons"].append(copy.deepcopy(entry))
    del inner["comparisons"][:-MAX_HISTORY]
    if result["found"]:
        learn(agent,result["path"])
    return action,reason,entry


def summary(agent):
    inner=init(agent)
    return {"decisions":inner["decisions"],"macro_selected":inner["macro_selected"],
            "changed":inner["changed"],"learned":inner["learned"],
            "available":copy.deepcopy(available(agent)),
            "recent":copy.deepcopy(inner["comparisons"][-3:])}


def self_test():
    from unittest.mock import patch
    agent={"id":"A","own":[],"received":[]}
    rules=dw.make_world("development-fixture")
    for a in dw.ACTIONS:
        sender="A" if a.endswith("_a") else "B"
        key="own" if sender=="A" else "received"
        for s in dw.STATES:
            agent[key].append(society.report(sender,[s,a,rules[a][s]]))
    with patch.object(dw,"make_world",side_effect=AssertionError("Planner inspected hidden world")):
        for i,(s,t) in enumerate(itertools.islice(((s,t) for s in dw.STATES for t in dw.STATES if s!=t),80)):
            a,reason,e=select(agent,s,t,16)
            assert a in society.ACTIONS["A"]+("wait",)
            for k in ("primitive","macro"):
                r=e[k]
                assert r["expansions"]<=MAX_EXPANSIONS
                if r["found"]:
                    assert len(r["path"])<=16
                    assert advance(dw.fit(society.memory(agent),True),s,"A",r["path"])[0]==t
            assert e["prior_comparisons"]<=MAX_HISTORY
    q=summary(agent)
    assert q["learned"]>0 and q["available"]
    assert summary(json.loads(json.dumps(agent)))==q
    print("PASS: bounded learned skills, prior-only strategy choice, model-based replay, persistence")
    print(json.dumps({k:v for k,v in q.items() if k not in ("available","recent")},indent=2))


if __name__=="__main__":
    self_test()
