"""GENESIS 3.5: controlled experience-dependent model preferences.

Identical learners receive different simulated histories. Frozen comparison
uses identical current evidence and tasks; only prior scores differ.
All activities are finite, local mathematical experiments.
"""
import copy
import json
import random

import genesis
import dynamic_world as dw
import society
import metacognition as meta

TRAIN=24
CALIBRATION=8
HISTORY_LIMIT=12
PROFILES=("A","B","fresh")


def init(state):
    return state.setdefault("experience_profiles",{"introduced_at":state["age"],
        "worlds":0,"steps":0,"active":None,"history":[],"totals":{
        "preference_differences":0,"different_predictions":0,"different_actions":0,
        "forecast_cases":0,"planning_cases":0,"scores":{p:{"correct":0,"incorrect":0,"unknown":0} for p in PROFILES},
        "touch_scores":{p:{"correct":0,"incorrect":0,"unknown":0} for p in PROFILES}}})


def learner():
    # Identical role, memory structure and initial preference.
    a={"id":"A","own":[],"received":[]}
    meta.init(a)
    return a


def observe(agent,s,a,y,score=True):
    if score:
        _,name,predictions=meta.predict(agent,meta.fit(agent),s,a)
        meta.account(agent,a,name,predictions,y)
    sender="A" if a.endswith("_a") else "B"
    agent["own" if sender=="A" else "received"].append(society.report(sender,[s,a,y]))


def new_world(state):
    n=init(state)["worlds"]+1
    seed=state["identity"]+":profiles:"+str(n)
    rng=random.Random(seed)
    train=rng.sample(list(dw.STATES),TRAIN)
    calibration={}
    test={}
    for a in dw.ACTIONS:
        order=list(dw.STATES)
        rng.shuffle(order)
        calibration[a]=order[:CALIBRATION]
        test[a]=order[CALIBRATION:]
    tasks=[list(x) for x in rng.sample([(s,t) for s in dw.STATES for t in dw.STATES if s!=t],12)]
    return {"id":n,"seed":seed,"common_kind":"standard" if n%2 else "novel",
            "train":train,"calibration":calibration,"test":test,"tasks":tasks,
            "agents":{"A":learner(),"B":learner()},"trace":[]}


def frozen_compare(w):
    # The test environment is identical for both agents, and neither
    # learner receives a test result. Only model-selection history is
    # carried into the new context, never the old transition observations.
    rules=(dw.make_world if w["common_kind"]=="standard" else meta.novel_world)(w["seed"]+":common")
    common=learner()
    for a,states in w["calibration"].items():
        for s in states:
            observe(common,s,a,rules[a][s],score=False)
    agents={"fresh":common}
    for p,old in w["agents"].items():
        agent=copy.deepcopy(common)
        agent["metacognition"]=copy.deepcopy(old["metacognition"])
        agents[p]=agent
    assert all(society.memory(a)==society.memory(common) for a in agents.values())
    before=copy.deepcopy(agents)
    fitted=meta.fit(common)
    preferences={p:{a:meta.selection(agent,a) for a in dw.ACTIONS} for p,agent in agents.items()}
    predictions=[]
    for a,states in w["test"].items():
        for s in states:
            ps={p:meta.predict(agent,fitted,s,a)[0] for p,agent in agents.items()}
            predictions.append({"state":s,"action":a,"predictions":ps,"actual":rules[a][s]})
    plans=[]
    for s,t in w["tasks"]:
        choices={p:meta.choose(agent,s,t)[0] for p,agent in agents.items()}
        plans.append({"start":s,"target":t,"actions":choices})
    assert agents==before
    # Swap the prior scores and verify that the preferences follow the
    # history rather than a name or identity. Current evidence stays fixed.
    swapped=copy.deepcopy(agents["A"])
    swapped["metacognition"]=copy.deepcopy(agents["B"]["metacognition"])
    assert all(meta.selection(swapped,a)==preferences["B"][a] for a in dw.ACTIONS)
    assert all(meta.choose(swapped,r["start"],r["target"])[0]==r["actions"]["B"] for r in plans)
    def score(rows):
        totals={p:{"correct":0,"incorrect":0,"unknown":0} for p in PROFILES}
        for row in rows:
            for p,pred in row["predictions"].items():
                totals[p]["unknown" if pred is None else "correct" if pred==row["actual"] else "incorrect"]+=1
        return totals
    return {"preferences":preferences,"preference_differences":sum(preferences["A"][a]!=preferences["B"][a] for a in dw.ACTIONS),
            "different_predictions":sum(r["predictions"]["A"]!=r["predictions"]["B"] for r in predictions),
            "different_actions":sum(r["actions"]["A"]!=r["actions"]["B"] for r in plans),
            "forecast_cases":len(predictions),"planning_cases":len(plans),
            "scores":score(predictions),"touch_scores":score([r for r in predictions if r["action"]=="touch_a"]),
            "prediction_examples":[r for r in predictions if r["predictions"]["A"]!=r["predictions"]["B"]][:3],
            "action_examples":[r for r in plans if r["actions"]["A"]!=r["actions"]["B"]][:3],
            "history_swap_verified":True}


def step(state):
    inner=init(state)
    if inner["active"] is None:
        inner["active"]=new_world(state)
    w=inner["active"]
    index=len(w["trace"])
    s=w["train"][index]
    row={"state":s,"action":"touch_a","observed":{}}
    # The only experimental treatment is the hidden transition rule.
    for p,generator in (("A",dw.make_world),("B",meta.novel_world)):
        rules=generator(w["seed"]+":training")
        y=rules["touch_a"][s]
        observe(w["agents"][p],s,"touch_a",y)
        row["observed"][p]=y
    w["trace"].append(row)
    inner["steps"]+=1
    if len(w["trace"])==TRAIN:
        result=frozen_compare(w)
        w["result"]=result
        total=inner["totals"]
        for k in ("preference_differences","different_predictions","different_actions","forecast_cases","planning_cases"):
            total[k]+=result[k]
        for kind in ("scores","touch_scores"):
            for p in PROFILES:
                for k,v in result[kind][p].items():
                    total[kind][p][k]+=v
        inner["history"].append(copy.deepcopy(w))
        del inner["history"][:-HISTORY_LIMIT]
        inner["worlds"]+=1
        inner["active"]=None
    return row


def summary(state):
    inner=init(state)
    w=inner["active"]
    return {"introduced_at":inner["introduced_at"],"steps":inner["steps"],
        "worlds":inner["worlds"],"totals":copy.deepcopy(inner["totals"]),
        "active":None if w is None else {"id":w["id"],"observations":len(w["trace"]),
            "profiles":{p:meta.summary(a) for p,a in w["agents"].items()}},
        "recent":[{"id":h["id"],"common_kind":h["common_kind"],"result":copy.deepcopy(h["result"])}
                  for h in inner["history"][-2:]]}


def self_test():
    assert learner()==learner()
    s=genesis.fresh()
    s["identity"]="individuality-test-v35"
    for _ in range(5):
        step(s)
    restored=json.loads(json.dumps(s))
    assert step(s)==step(restored) and s==restored
    while init(s)["worlds"]<12:
        step(s)
    q=summary(s)
    assert q["steps"]==12*TRAIN
    t=q["totals"]
    assert t["forecast_cases"]==12*4*(36-CALIBRATION)
    assert t["planning_cases"]==144
    assert t["preference_differences"]>0
    assert t["different_predictions"]>0
    for p in PROFILES:
        assert sum(t["scores"][p].values())==t["forecast_cases"]
        assert sum(t["touch_scores"][p].values())==12*(36-CALIBRATION)
    for w in init(s)["history"]:
        assert w["result"]["history_swap_verified"]
        assert all(not set(w["calibration"][a])&set(w["test"][a]) for a in dw.ACTIONS)
        assert [r["state"] for r in w["trace"]]==w["train"]
    assert not s["observations"] and s["age"]==0
    assert summary(json.loads(json.dumps(s)))==q
    print("PASS: identical initial agents, distinct histories, common frozen evidence, history swap")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
