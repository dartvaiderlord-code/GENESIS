"""GENESIS 3.6: infer a simulated partner's hidden knowledge and preferences.

The observer compares six predefined partner hypotheses using only public
calibration possibilities and observed first actions. All queries and
hypothetical actions are bounded, local mathematical simulations.
"""
import copy
import itertools
import json
import random

import genesis
import dynamic_world as dw
import society
import metacognition as meta
import experience_profiles as profiles

TRAIN=24
QUERIES=8
POOL=24
TEST=24
MODES=("current","missing","stale")
HYPOTHESES=tuple((m,p) for m in MODES for p in meta.NAMES)
METHODS=("active","fixed","default")
HISTORY_LIMIT=12


def init(state):
    return state.setdefault("partner_model",{"introduced_at":state["age"],"steps":0,
        "worlds":0,"active":None,"history":[],"totals":{}})


def knowledge(public,mode):
    a=profiles.learner()
    for row in public["common"]+public[mode]:
        profiles.observe(a,*row,score=False)
    return a


def preferences(name):
    return {a:name if a=="touch_a" else "structured" for a in dw.ACTIONS}


def simulate(public,hypothesis,task):
    mode,name=HYPOTHESES[hypothesis]
    return meta.choose(knowledge(public,mode),*task,preferences(name))[0]


def candidate_belief(public,hypothesis,s):
    mode,name=HYPOTHESES[hypothesis]
    fitted=meta.fit(knowledge(public,mode))
    return meta.options(fitted,s,"touch_a")[name]


def choose_query(table,remaining,available,policy):
    if policy=="fixed":
        return min(available)
    def score(i):
        # Count separated pairs of still-consistent hypotheses.
        predictions=[table[i][h] for h in remaining]
        return sum(a!=b for a,b in itertools.combinations(predictions,2))
    return min(available,key=lambda i:(-score(i),i))


def update(remaining,predictions,observed):
    return [h for h in remaining if predictions[h]==observed]


def consensus(values):
    return next(iter(values)) if len(values)==1 else None


def new_world(state):
    n=init(state)["worlds"]+1
    seed=state["identity"]+":partner:"+str(n)
    rng=random.Random(seed)
    current_kind="novel" if (n-1)//6%2==0 else "standard"
    current=(meta.novel_world if current_kind=="novel" else dw.make_world)(seed+":current")
    stale=(dw.make_world if current_kind=="novel" else meta.novel_world)(seed+":current")
    common=[]
    for a in dw.ACTIONS:
        if a!="touch_a":
            common.extend([s,a,current[a][s]] for s in rng.sample(list(dw.STATES),8))
    sample=rng.sample(list(dw.STATES),8)
    public={"common":common,"current":[[s,"touch_a",current["touch_a"][s]] for s in sample],
            "stale":[[s,"touch_a",stale["touch_a"][s]] for s in sample],"missing":[]}
    tasks=[list(x) for x in rng.sample([(s,t) for s in dw.STATES for t in dw.STATES if s!=t],POOL+TEST)]
    return {"id":n,"seed":seed,"current_kind":current_kind,
            "training_kind":"standard" if n%2 else "novel",
            "hidden_mode":MODES[((n-1)//2)%len(MODES)],
            "training_states":rng.sample(list(dw.STATES),TRAIN),
            "learner":profiles.learner(),"training_done":0,"public":public,
            "pool":tasks[:POOL],"test":tasks[POOL:],
            "belief_states":[s for s in dw.STATES if s not in sample],
            "table":None,"arms":{p:{"remaining":list(range(len(HYPOTHESES))),"used":[],"trace":[]}
                                  for p in ("active","fixed")}}


def prepare(w):
    # Hidden partner is created by the harness. Public hypotheses never
    # access its actual observations, training history or identity.
    partner=knowledge(w["public"],w["hidden_mode"])
    partner["metacognition"]=copy.deepcopy(w["learner"]["metacognition"])
    w["partner"]=partner
    w["table"]=[[simulate(w["public"],h,t) for h in range(len(HYPOTHESES))] for t in w["pool"]]


def evaluate(w):
    true_partner=w["partner"]
    actual_name=meta.selection(true_partner,"touch_a")
    true_h=HYPOTHESES.index((w["hidden_mode"],actual_name))
    truth=(meta.novel_world if w["current_kind"]=="novel" else dw.make_world)(w["seed"]+":current")
    true_fitted=meta.fit(true_partner)
    scores={}
    for policy in METHODS:
        remaining=w["arms"][policy]["remaining"] if policy!="default" else [0]
        action_counts={"correct":0,"incorrect":0,"unknown":0}
        belief_counts={"correct":0,"incorrect":0,"unknown":0}
        wrong_beliefs=0
        recovered_wrong=0
        for task in w["test"]:
            expected=meta.choose(true_partner,*task)[0]
            p=consensus({simulate(w["public"],h,task) for h in remaining})
            action_counts["unknown" if p is None else "correct" if p==expected else "incorrect"]+=1
        for s in w["belief_states"]:
            expected=meta.predict(true_partner,true_fitted,s,"touch_a")[0]
            values={candidate_belief(w["public"],h,s) for h in remaining}
            # Distinguish predicting an abstention from observer uncertainty.
            unique=len(values)==1
            p=consensus(values)
            belief_counts["unknown" if not unique else "correct" if p==expected else "incorrect"]+=1
            if expected is not None and expected!=truth["touch_a"][s]:
                wrong_beliefs+=1
                recovered_wrong+=int(unique and p==expected)
        scores[policy]={"actions":action_counts,"beliefs":belief_counts,
            "hypotheses_left":len(remaining),"exact_profile":int(remaining==[true_h]),
            "true_in_set":int(true_h in remaining),"wrong_beliefs":wrong_beliefs,
            "recovered_wrong_beliefs":recovered_wrong}
    return {"true_profile":list(HYPOTHESES[true_h]),"scores":scores}


def step(state):
    inner=init(state)
    if inner["active"] is None:
        inner["active"]=new_world(state)
    w=inner["active"]
    if w["training_done"]<TRAIN:
        s=w["training_states"][w["training_done"]]
        generator=dw.make_world if w["training_kind"]=="standard" else meta.novel_world
        y=generator(w["seed"]+":training")["touch_a"][s]
        profiles.observe(w["learner"],s,"touch_a",y)
        w["training_done"]+=1
        if w["training_done"]==TRAIN:
            prepare(w)
    else:
        for policy,arm in w["arms"].items():
            i=choose_query(w["table"],arm["remaining"],
                [i for i in range(POOL) if i not in arm["used"]],policy)
            prediction=consensus({w["table"][i][h] for h in arm["remaining"]})
            observed=meta.choose(w["partner"],*w["pool"][i])[0]
            before=len(arm["remaining"])
            arm["remaining"]=update(arm["remaining"],w["table"][i],observed)
            arm["used"].append(i)
            arm["trace"].append({"query":i,"task":w["pool"][i],"prediction":prediction,
                "observed":observed,"before":before,"after":len(arm["remaining"])})
        if len(w["arms"]["active"]["used"])==QUERIES:
            result=evaluate(w)
            w["result"]=result
            for policy,r in result["scores"].items():
                t=inner["totals"].setdefault(policy,{"actions":dict(correct=0,incorrect=0,unknown=0),
                    "beliefs":dict(correct=0,incorrect=0,unknown=0),"hypotheses_left":0,
                    "exact_profile":0,"true_in_set":0,"wrong_beliefs":0,"recovered_wrong_beliefs":0})
                for k,v in r.items():
                    if isinstance(v,dict):
                        for label,value in v.items():
                            t[k][label]+=value
                    else:
                        t[k]+=v
            inner["history"].append(copy.deepcopy(w))
            del inner["history"][:-HISTORY_LIMIT]
            inner["worlds"]+=1
            inner["active"]=None
    inner["steps"]+=1
    return inner["steps"]


def summary(state):
    inner=init(state)
    w=inner["active"]
    return {"introduced_at":inner["introduced_at"],"steps":inner["steps"],"worlds":inner["worlds"],
        "totals":copy.deepcopy(inner["totals"]),
        "active":None if w is None else {"id":w["id"],"training_done":w["training_done"],
            "observers":{p:{"remaining":[list(HYPOTHESES[h]) for h in arm["remaining"]],
                "queries":len(arm["used"]),"recent":copy.deepcopy(arm["trace"][-3:])}
                for p,arm in w["arms"].items()}},
        "recent":[{"id":h["id"],"result":copy.deepcopy(h["result"])} for h in inner["history"][-2:]]}


def self_test():
    from unittest.mock import patch
    assert choose_query([["a","a"],["a","b"]],[0,1],[0,1],"active")==1
    assert update([0,1],["a","b"],"b")==[1]
    s=genesis.fresh()
    s["identity"]="partner-test-v36"
    for _ in range(TRAIN+2):
        step(s)
    restored=json.loads(json.dumps(s))
    assert step(s)==step(restored) and s==restored
    w=init(s)["active"]
    with patch.object(dw,"make_world",side_effect=AssertionError("Observer inspected hidden rules")):
        assert simulate(w["public"],0,w["pool"][0]) in society.ACTIONS["A"]+("wait",)
    while init(s)["worlds"]<12:
        step(s)
    q=summary(s)
    assert q["steps"]==12*(TRAIN+QUERIES)
    for p,r in q["totals"].items():
        assert sum(r["actions"].values())==12*TEST
        assert sum(r["beliefs"].values())==12*28
        assert r["recovered_wrong_beliefs"]<=r["wrong_beliefs"]
    assert q["totals"]["active"]["true_in_set"]==q["totals"]["fixed"]["true_in_set"]==12
    assert q["totals"]["active"]["wrong_beliefs"]>0
    for w in init(s)["history"]:
        assert not {tuple(t) for t in w["pool"]}&{tuple(t) for t in w["test"]}
        for arm in w["arms"].values():
            assert len(set(arm["used"]))==QUERIES
            assert all(t["after"]<=t["before"] for t in arm["trace"])
    assert not s["observations"] and s["age"]==0
    assert summary(json.loads(json.dumps(s)))==q
    print("PASS: hidden partner inference, matched queries, frozen tests, false-belief scoring, persistence")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
