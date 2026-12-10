"""GENESIS 3.9: integrated exam in a changing finite simulated world.

Matched observation streams compare adaptive model selection, targeted
memory revision, a specialized control and a frozen control. Learned world
predictions feed the existing functional self-model and bounded planner.
No real-world actions or generated executable code.
"""
import copy
import json
import random

import genesis
import dynamic_world as dw
import metacognition as meta
import experience_profiles as profiles
import functional_self as fs

METHODS=("adaptive","retain","structured","frozen")
CALIBRATION=12
PHASE_STEPS=4*CALIBRATION
HISTORY_LIMIT=8


def init(state):
    return state.setdefault("exam",{"introduced_at":state["age"],"steps":0,
        "worlds":0,"active":None,"history":[],"totals":{}})


def learner():
    return {"agent":profiles.learner(),"revisions":0,"revision_log":[]}


def observe(learner,s,a,y,policy,index):
    agent=learner["agent"]
    fitted=meta.fit(agent)
    pred,name,options=meta.predict(agent,fitted,s,a)
    if policy=="structured":
        pred=options["structured"]
        name="structured"
    prior=[r for r in agent["own"]+agent["received"] if r["transition"][:2]==[s,a]]
    conflict=any(r["transition"][2]!=y for r in prior)
    both_wrong=all(v is not None and v!=y for v in options.values())
    revise=policy in ("adaptive","structured") and (conflict or both_wrong)
    if revise:
        for key in ("own","received"):
            agent[key]=[r for r in agent[key] if r["transition"][1]!=a]
        meta.init(agent)["history"][a]=[]
        learner["revisions"]+=1
        learner["revision_log"].append({"index":index,"action":a,"exact_conflict":conflict,
                                         "prediction":pred,"observed":y})
    else:
        for key in ("own","received"):
            agent[key]=[r for r in agent[key] if r["transition"][:2]!=[s,a]]
    meta.account(agent,a,name,options,y)
    profiles.observe(agent,s,a,y,score=False)
    return pred


def shifted(seed):
    # A previously unseen conjunction affects two properties; the
    # specialized grammar does not contain this rule.
    rules=dw.make_world(seed)
    values=[]
    for s in dw.STATES:
        v=dw.decode(s)
        trigger=v[2] and v[0]==v[1]
        v[3]^=int(trigger)
        values.append(dw.encode(v))
    rules["touch_a"]=tuple(values)
    # Another rule changes independently, within the original grammar.
    original=rules["move_b"]
    delta=(dw.decode(original[0])[1]-dw.decode(0)[1])%3
    rules["move_b"]=tuple(dw.transition(s,[1,1 if delta==2 else -1,"apart",0])
                           for s in dw.STATES)
    return rules


def new_world(state):
    n=init(state)["worlds"]+1
    seed=state["identity"]+":exam:"+str(n)
    rng=random.Random(seed)
    calibration={}
    test={}
    for a in dw.ACTIONS:
        order=list(dw.STATES)
        rng.shuffle(order)
        calibration[a]=order[:CALIBRATION]
        test[a]=order[CALIBRATION:]
    schedule=[[s,a] for a,states in calibration.items() for s in states]
    rng.shuffle(schedule)
    second=copy.deepcopy(schedule)
    rng.shuffle(second)
    tasks=[list(x) for x in rng.sample([(s,t) for s in dw.STATES for t in dw.STATES if s!=t],24)]
    return {"id":n,"seed":seed,"schedule":schedule+second,"test":test,
        "learners":{p:learner() for p in METHODS},"trace":[],"phase_results":[],
        "mapping":rng.randrange(len(fs.MAPPINGS)),"tasks":tasks,
        "command_states":rng.sample(list(dw.STATES),2)}


def model_table(learner,policy):
    agent=learner["agent"]
    fitted=meta.fit(agent)
    seen={a:{} for a in dw.ACTIONS}
    for a in dw.ACTIONS:
        for s in dw.STATES:
            p,_,options=meta.predict(agent,fitted,s,a)
            if policy=="structured":
                p=options["structured"]
            if p is not None:
                seen[a][s]=p
    return seen,{}


def score(w,rules,phase):
    result={}
    mapping=w["mapping"]
    truth=fs.MAPPINGS[mapping]
    # The same isolated command evidence is available to every learner.
    command_rows=[[s,c,fs.apply(rules,s,truth[i])]
                  for s in w["command_states"] for i,c in enumerate(fs.COMMANDS)]
    oracle=dw.fit([[s,a,rules[a][s]] for a in dw.ACTIONS for s in dw.STATES],True)
    for p,l in w["learners"].items():
        fitted=model_table(l,p)
        counts={"correct":0,"incorrect":0,"unknown":0,"mapping_identified":0,
                "mapping_excluded":0,"plans_achieved":0,"plans_failed":0,
                "plans_unknown":0,"feasible":0,"false_capability":0}
        for a,states in w["test"].items():
            for s in states:
                v=fitted[0][a].get(s)
                counts["unknown" if v is None else "correct" if v==rules[a][s] else "incorrect"]+=1
        hypotheses=fs.infer(fitted,command_rows)
        counts["mapping_identified"]=int(hypotheses==[mapping])
        counts["mapping_excluded"]=int(mapping not in hypotheses)
        for start,target in w["tasks"]:
            feasible=fs.plan(oracle,[mapping],start,target) is not None
            counts["feasible"]+=int(feasible)
            actions=fs.plan(fitted,hypotheses,start,target) if hypotheses else None
            if actions is None:
                counts["plans_unknown"]+=1
                continue
            counts["false_capability"]+=int(not feasible)
            current=start
            for c in actions:
                current=fs.apply(rules,current,truth[fs.COMMANDS.index(c)])
            counts["plans_achieved" if current==target else "plans_failed"]+=1
        result[p]=counts
    return {"phase":phase,"scores":result}


def step(state):
    inner=init(state)
    if inner["active"] is None:
        inner["active"]=new_world(state)
    w=inner["active"]
    index=len(w["trace"])
    phase=0 if index<PHASE_STEPS else 1
    rules=(dw.make_world if phase==0 else shifted)(w["seed"])
    s,a=w["schedule"][index]
    y=rules[a][s]
    predictions={}
    for p,l in w["learners"].items():
        if p=="frozen" and phase==1:
            predictions[p]=meta.predict(l["agent"],meta.fit(l["agent"]),s,a)[0]
        else:
            predictions[p]=observe(l,s,a,y,p,index)
    w["trace"].append({"index":index,"state":s,"action":a,"observed":y,
                       "predictions":predictions,"phase":phase})
    inner["steps"]+=1
    if len(w["trace"])%PHASE_STEPS==0:
        w["phase_results"].append(score(w,rules,phase))
    if len(w["trace"])==2*PHASE_STEPS:
        for entry in w["phase_results"]:
            key="before" if entry["phase"]==0 else "after"
            totals=inner["totals"].setdefault(key,{})
            for p,r in entry["scores"].items():
                t=totals.setdefault(p,{k:0 for k in r})
                for k,v in r.items():
                    t[k]+=v
        revisions=inner["totals"].setdefault("revisions",{p:0 for p in METHODS})
        for p,l in w["learners"].items():
            revisions[p]+=l["revisions"]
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
        "active":None if w is None else {"id":w["id"],"observations":len(w["trace"]),
            "revisions":{p:l["revisions"] for p,l in w["learners"].items()},
            "recent":copy.deepcopy(w["trace"][-3:])},
        "recent":[{"id":h["id"],"phase_results":copy.deepcopy(h["phase_results"]),
                   "revision_log":copy.deepcopy(h["learners"]["adaptive"]["revision_log"])}
                  for h in inner["history"][-2:]]}


def self_test():
    from unittest.mock import patch
    s=genesis.fresh()
    s["identity"]="exam-test-v39"
    for _ in range(5):
        step(s)
    restored=json.loads(json.dumps(s))
    assert step(s)==step(restored) and s==restored
    with patch.object(dw,"make_world",side_effect=AssertionError("Learner inspected hidden rules")):
        assert observe(learner(),0,"touch_a",2,"adaptive",0) is None
    while init(s)["worlds"]<8:
        step(s)
    q=summary(s)
    assert q["steps"]==8*2*PHASE_STEPS
    for phase in ("before","after"):
        for p,r in q["totals"][phase].items():
            assert r["correct"]+r["incorrect"]+r["unknown"]==8*96
            assert r["plans_achieved"]+r["plans_failed"]+r["plans_unknown"]==8*24
    assert q["totals"]["revisions"]["adaptive"]>0
    assert q["totals"]["revisions"]["frozen"]==0
    assert q["totals"]["after"]["adaptive"]["correct"]>q["totals"]["after"]["frozen"]["correct"]
    for w in init(s)["history"]:
        assert all(not set(w["test"][a])&{s for s,b in w["schedule"] if a==b} for a in dw.ACTIONS)
        assert w["phase_results"][0]["scores"]["adaptive"]==w["phase_results"][0]["scores"]["frozen"]
    assert not s["observations"] and s["age"]==0
    assert summary(json.loads(json.dumps(s)))==q
    print("PASS: hidden shift, matched evidence, model revision, self-model planning, persistence")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
