"""GENESIS 3.7: hierarchical concepts learned from simulated episodes.

Inert, bounded Boolean graphs over observed trajectory comparisons.
Learning is supervised by a finite experimental curriculum. No generated
code, external actions, or access to hidden transition rules by the learner.
"""
import copy
import itertools
import json
import random

import genesis
import dynamic_world as dw

NAMES=("position_restored","property_restored","first_stationary",
       "changed_without_displacement","fully_restored","stationary_then_changed")
ATOMS=tuple(f"{when}_{i}" for when in ("first","last") for i in range(4))
HISTORY_LIMIT=12


def row(rules,s,actions):
    first=rules[actions[0]][s]
    end=first
    for a in actions[1:]:
        end=rules[a][end]
    return {"start":s,"first":first,"last":end}


def atoms(episode):
    x=dw.decode(episode["start"])
    return {f"{when}_{i}":x[i]==v for when in ("first","last")
            for i,v in enumerate(dw.decode(episode[when]))}


def labels(episode):
    # Curriculum labels are provided to the learner, not their formulas.
    a=atoms(episode)
    p=a["last_0"] and a["last_1"]
    q=a["last_2"] and a["last_3"]
    r=a["first_0"] and a["first_1"]
    return dict(zip(NAMES,(p,q,r,p and not q,p and q,r and p and not q)))


def candidates(refs):
    for a in refs:
        yield ["ref",a]
        yield ["not",a]
    for a,b in itertools.combinations(refs,2):
        yield ["and",a,b]
        yield ["or",a,b]
        yield ["and_not",a,b]
        yield ["and_not",b,a]


def signature(expr,values,mask):
    op,a,*rest=expr
    x=values[a]
    if op=="ref":
        return x
    if op=="not":
        return mask^x
    y=values[rest[0]]
    if op=="and":
        return x&y
    if op=="or":
        return x|y
    if op=="and_not":
        return x&(mask^y)
    raise ValueError("Invalid concept operator")


def learn(rows,targets,reuse=True):
    mask=(1<<len(rows))-1
    values={a:sum(1<<i for i,r in enumerate(rows) if atoms(r)[a]) for a in ATOMS}
    model={}
    audit={}
    for name in NAMES:
        truth=sum(1<<i for i,y in enumerate(targets) if y[name])
        pool=list(candidates(tuple(values) if reuse else ATOMS))
        best=min(pool,key=lambda e:((signature(e,values,mask)^truth).bit_count(),
                                   len(e),tuple(e)))
        pred=signature(best,values,mask)
        model[name]=best
        audit[name]={"training_errors":(pred^truth).bit_count(),"candidates":len(pool)}
        if reuse:
            values[name]=pred
    return {"definitions":model,"training":audit}


def evaluate(model,episode):
    values=atoms(episode)
    for name in NAMES:
        expr=model["definitions"][name]
        if len(expr) not in (2,3) or any(r not in values for r in expr[1:]):
            raise ValueError("Invalid or forward concept reference")
        values[name]=bool(signature(expr,values,1))
    return {n:values[n] for n in NAMES}


def depth(model):
    levels={a:0 for a in ATOMS}
    for n,e in model["definitions"].items():
        levels[n]=1+max(levels[r] for r in e[1:])
    return max(levels.values())


def score(model,rows):
    totals={n:{"correct":0,"wrong":0,"positive":0,"true_positive":0,
               "true_negative":0,"negative":0} for n in NAMES}
    for r in rows:
        pred=evaluate(model,r)
        truth=labels(r)
        for n in NAMES:
            t=totals[n]
            t["correct"]+=int(pred[n]==truth[n])
            t["wrong"]+=int(pred[n]!=truth[n])
            t["positive"]+=int(truth[n])
            t["negative"]+=int(not truth[n])
            t["true_positive"]+=int(pred[n] and truth[n])
            t["true_negative"]+=int(not pred[n] and not truth[n])
    return totals


def plan(model,fitted,start,goal,sequences):
    # The concept graph evaluates imagined trajectories using only the
    # calibrated transition model. The actual environment is not read.
    for actions in sequences:
        s=start
        first=None
        for a in actions:
            options=dw.possible(fitted,s,a)
            if len(options)!=1:
                break
            s=next(iter(options))
            if first is None:
                first=s
        else:
            if evaluate(model,{"start":start,"first":first,"last":s})[goal]:
                return list(actions)
    return None


def planning_test(models,rules,calibration_states,starts,sequences):
    observations=[[s,a,rules[a][s]] for a in dw.ACTIONS for s in calibration_states]
    fitted=dw.fit(observations,True)
    result={p:{"requests":0,"attempted":0,"achieved":0,"failed":0,"abstained":0}
            for p in models}
    example=None
    for s in starts:
        for goal in ("changed_without_displacement","stationary_then_changed"):
            for p,m in models.items():
                actions=plan(m,fitted,s,goal,sequences)
                counts=result[p]
                counts["requests"]+=1
                if actions is None:
                    counts["abstained"]+=1
                    continue
                actual=row(rules,s,actions)
                achieved=labels(actual)[goal]
                counts["attempted"]+=1
                counts["achieved"]+=int(achieved)
                counts["failed"]+=int(not achieved)
                if p=="hierarchy" and achieved and example is None:
                    example={"start":s,"goal":goal,"actions":actions,"observed":actual}
    return result,example


def init(state):
    return state.setdefault("concept_hierarchy",{"introduced_at":state["age"],
        "worlds":0,"steps":0,"history":[],"totals":{},"planning_totals":{}})


def trial(state):
    inner=init(state)
    n=inner["worlds"]+1
    seed=state["identity"]+":hierarchy:"+str(n)
    rng=random.Random(seed)
    source=dw.make_world(seed+":source")
    target=dw.make_world(seed+":target")
    states=list(dw.STATES)
    rng.shuffle(states)
    sequences=list(itertools.product(dw.ACTIONS,repeat=3))
    longer=rng.sample(list(itertools.product(dw.ACTIONS,repeat=4)),64)
    train=[row(source,s,a) for s in states[:18] for a in sequences]
    test=[row(target,s,a) for s in states[18:] for a in longer]
    targets=[labels(r) for r in train]
    models={p:learn(train,targets,p=="hierarchy") for p in ("hierarchy","flat")}
    result={p:score(m,test) for p,m in models.items()}
    planning,example=planning_test(models,target,states[:8],states[18:],longer)
    entry={"id":n,"cycle":state["age"],"training_rows":len(train),"test_rows":len(test),
           "source_states":states[:18],"target_states":states[18:],
           "source_sequence_length":3,"target_sequence_length":4,
           "changed_rules":source!=target,"models":models,
           "depth":depth(models["hierarchy"]),"scores":result,"planning":planning,"planning_example":example}
    for p,scores in result.items():
        total=inner["totals"].setdefault(p,{name:{k:0 for k in scores[name]} for name in NAMES})
        for name,counts in scores.items():
            for k,v in counts.items():
                total[name][k]+=v
    for p,r in planning.items():
        total=inner.setdefault("planning_totals",{}).setdefault(p,{k:0 for k in r})
        for k,v in r.items():
            total[k]+=v
    inner["history"].append(entry)
    del inner["history"][:-HISTORY_LIMIT]
    inner["worlds"]+=1
    inner["steps"]+=1
    return entry


def summary(state):
    inner=init(state)
    return {"introduced_at":inner["introduced_at"],"steps":inner["steps"],
            "worlds":inner["worlds"],"totals":copy.deepcopy(inner["totals"]),
            "planning_totals":copy.deepcopy(inner.get("planning_totals",{})),
            "recent":copy.deepcopy(inner["history"][-2:])}


def self_test():
    from unittest.mock import patch
    import sys
    rules=dw.make_world("hierarchy-fixture")
    rows=[row(rules,s,a) for s in dw.STATES for a in itertools.product(dw.ACTIONS,repeat=3)]
    y=[labels(r) for r in rows]
    with patch.object(dw,"make_world",side_effect=AssertionError("Learner inspected world")), \
         patch.object(sys.modules[__name__],"labels",side_effect=AssertionError("Learner accessed teacher")):
        m=learn(rows,y)
        assert depth(m)>=3
        assert all(evaluate(m,r)==t for r,t in zip(rows,y))
    s=genesis.fresh()
    s["identity"]="hierarchy-test-v37"
    for _ in range(12):
        e=trial(s)
        assert not set(e["source_states"])&set(e["target_states"])
        assert e["depth"]>=3
    q=summary(s)
    assert q["worlds"]==12
    assert all(t["correct"]+t["wrong"]==12*1152 for p in q["totals"].values() for t in p.values())
    assert sum(t["wrong"] for t in q["totals"]["hierarchy"].values())<sum(t["wrong"] for t in q["totals"]["flat"].values())
    for p,r in q["planning_totals"].items():
        assert r["requests"]==12*18*2
        assert r["attempted"]+r["abstained"]==r["requests"]
        assert r["achieved"]+r["failed"]==r["attempted"]
    assert q["planning_totals"]["hierarchy"]["achieved"]>0
    assert not s["observations"] and s["age"]==0
    assert summary(json.loads(json.dumps(s)))==q
    print("PASS: bounded concept graph, reused definitions, unseen states and longer trajectories")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
