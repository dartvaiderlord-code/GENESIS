"""GENESIS 5.1: bounded hypothesis search over alternative representations.

A hypothesis predicts answers to finite inert queries. The same selection,
elimination and consensus routines work with temporal machines and Boolean
relations. Environment implementations are used only by the examiner.
"""
import copy
from itertools import product
import json
import random
import reason_core as core

LIMIT=8
ACTIONS=("q","r")
WORDS=tuple(w for n in range(1,6) for w in product(range(2),repeat=n))
TEST_WORDS=tuple(product(range(2),repeat=6))
METHODS=("active","random","fixed")
BUDGET=10


def answer_machine(h,word):
    outputs,edges=h
    state=0
    out=[]
    for a in word:
        state=edges[state*2+a]
        out.append(outputs[state])
    return tuple(out)


def machines():
    # Canonical numbering in first-reach order eliminates equivalent
    # state renamings. No environmental rule or hidden state count given.
    for n in range(1,4):
        for edges in product(range(n),repeat=2*n):
            reached=[0]
            for s in reached:
                for a in range(2):
                    y=edges[2*s+a]
                    if y not in reached:
                        reached.append(y)
            if reached!=list(range(n)):
                continue
            for tail in product(range(2),repeat=n-1):
                yield ((0,)+tail,edges)


def catalogue(hypotheses,queries,answer):
    # Precompute predictions for a bounded, public query set.
    return [{q:answer(h,q) for q in queries} for h in hypotheses]


def filter_ids(ids,catalog,q,y):
    return [i for i in ids if catalog[i][q]==y]


def consensus(ids,catalog,q):
    outcomes={catalog[i][q] for i in ids}
    return next(iter(outcomes)) if len(outcomes)==1 else None


def choose(ids,catalog,available,policy,rng,weights=None):
    if policy=="random":
        return rng.choice(available)
    if policy=="fixed":
        return available[0]
    def rank(q):
        counts={}
        for i in ids:
            y=catalog[i][q]
            counts[y]=counts.get(y,0)+(1 if weights is None else weights[i])
        # Minimize expected surviving hypotheses under a uniform prior.
        return (sum(n*n for n in counts.values()),len(q),q)
    return min(available,key=rank)


def metrics(ids,catalog,test,answer):
    r=dict(correct=0,wrong=0,unknown=0)
    for q in test:
        y=consensus(ids,catalog,q)
        r["unknown" if y is None else "correct" if y==answer(q) else "wrong"]+=1
    return r


def run_queries(catalog,queries,test,answer,policy,seed,budget):
    ids=list(range(len(catalog)))
    rng=random.Random(seed)
    available=list(queries)
    trace=[]
    for _ in range(budget):
        q=choose(ids,catalog,available,policy,rng)
        available.remove(q)
        y=answer(q)
        before=len(ids)
        ids=filter_ids(ids,catalog,q,y)
        trace.append({"query":list(q),"answer":y,"before":before,"after":len(ids)})
    return ids,trace,metrics(ids,catalog,test,answer)


def temporal_benchmark(seed):
    # Two distinct order-sensitive three-state machines and an unseen
    # four-state machine outside the hypothesis class.
    examples=[
        ((0,0,1),(1,0,2,0,0,1)),
        ((0,1,0),(1,0,2,1,0,0)),
        ((0,0,0,1),(1,0,2,0,3,0,0,0))]
    rng=random.Random(seed)
    h=list(machines())
    catalog=catalogue(h,WORDS+TEST_WORDS,answer_machine)
    results={}
    for label,truth in zip(("order_sensitive","conditional_cycle","outside_class"),examples):
        # Randomize the two action labels for every independent trial.
        flip=rng.randrange(2)
        def oracle(q):
            return answer_machine(truth,tuple(a^flip for a in q))
        goals=((0,1),(1,0),(1,1),(0,0,1))
        results[label]={}
        for p in METHODS:
            ids,trace,r=run_queries(catalog,WORDS,TEST_WORDS,oracle,p,seed+label,BUDGET)
            r.update(survivors=len(ids),solved=0,failed=0,abstained=0,feasible=0,
                     experiments=BUDGET,executed_actions=sum(len(x["query"]) for x in trace))
            for goal in goals:
                feasible=any(oracle(q)[-len(goal):]==goal for q in WORDS if len(q)>=len(goal))
                r["feasible"]+=int(feasible)
                choices=[q for q in WORDS if len(q)>=len(goal) and
                    (y:=consensus(ids,catalog,q)) is not None and y[-len(goal):]==goal]
                if not choices:
                    r["abstained"]+=1
                else:
                    q=min(choices,key=lambda w:(len(w),w))
                    r["solved" if oracle(q)[-len(goal):]==goal else "failed"]+=1
            r["example"]=trace[:3]
            r["minimum_states"]=min((len(h[i][0]) for i in ids),default=None)
            results[label][p]=r
            if p=="active":
                spec=core.schema([2],list(ACTIONS))
                agent=core.fresh(spec)
                for row in trace:
                    previous=0
                    for a,y in zip(row["query"],row["answer"]):
                        core.observe(agent,(previous,),ACTIONS[a],(y,))
                        previous=y
                model=core.fit(agent)
                def rollout(word):
                    s=(0,)
                    out=[]
                    for a in word:
                        s=core.predict(spec,model,s,ACTIONS[a])
                        if s is None:
                            return None
                        out.append(s[0])
                    return tuple(out)
                base=dict(correct=0,wrong=0,unknown=0,solved=0,failed=0,abstained=0,feasible=r["feasible"])
                for word in TEST_WORDS:
                    y=rollout(word)
                    base["unknown" if y is None else "correct" if y==oracle(word) else "wrong"]+=1
                for goal in goals:
                    choices=[w for w in WORDS if len(w)>=len(goal) and (y:=rollout(w)) is not None and y[-len(goal):]==goal]
                    if not choices:
                        base["abstained"]+=1
                    else:
                        w=min(choices,key=lambda w:(len(w),w))
                        base["solved" if oracle(w)[-len(goal):]==goal else "failed"]+=1
                results[label]["core_matched"]=base
    return results


def boolean_hypotheses(n=3):
    # Derive truth tables by composing generic Boolean operations, not
    # by supplying the examiner's formula. Smallest expression cost first.
    inputs=tuple(product(range(2),repeat=n))
    mask=(1<<len(inputs))-1
    levels=[{0,mask}|{sum(x[j]<<i for i,x in enumerate(inputs)) for j in range(n)}]
    seen=set(levels[0])
    costs={v:0 for v in seen}
    for cost in range(1,7):
        new={mask^a for a in levels[cost-1]}
        for i in range(cost):
            j=cost-1-i
            for a in levels[i]:
                for b in levels[j]:
                    new.update((a&b,a|b,a^b))
        new-=seen
        levels.append(new)
        seen|=new
        costs.update({v:cost for v in new})
        if len(seen)==1<<len(inputs):
            break
    return sorted(seen),inputs,costs


def boolean_benchmark(seed):
    h,queries,costs=boolean_hypotheses()
    weights=[2**(6-costs[v]) for v in h]
    catalog=catalogue(h,queries,lambda m,q:(m>>queries.index(q))&1)
    results={}
    # Different qualitative relations; observations are deliberately
    # confounded initially. No formula reaches the learner.
    for label,oracle in (
        ("conditional",lambda x:x[1] if x[0] else x[2]),
        ("majority",lambda x:int(sum(x)>=2)),
        ("parity",lambda x:x[0]^x[1]^x[2])):
        initial=[(0,0,0),(1,1,1)]
        ids=list(range(len(h)))
        for q in initial:
            ids=filter_ids(ids,catalog,q,oracle(q))
        r={}
        for p in METHODS:
            remaining=[q for q in queries if q not in initial]
            test_ids=list(ids)
            rng=random.Random(seed+label)
            trace=[]
            for _ in range(3):
                q=choose(test_ids,catalog,remaining,p,rng,weights)
                remaining.remove(q)
                test_ids=filter_ids(test_ids,catalog,q,oracle(q))
                trace.append(list(q))
            best=min((costs[h[i]] for i in test_ids),default=None)
            simple=[i for i in test_ids if costs[h[i]]==best]
            r[p]={**metrics(simple,catalog,remaining,oracle),
                  "survivors":len(test_ids),"preferred_hypotheses":len(simple),"queries":trace}
            if p=="active":
                spec=core.schema([2,2,2,2],["test"])
                agent=core.fresh(spec)
                for x in initial+[tuple(q) for q in trace]:
                    core.observe(agent,(*x,0),"test",(*x,oracle(x)))
                model=core.fit(agent)
                baseline=dict(correct=0,wrong=0,unknown=0)
                for x in remaining:
                    y=core.predict(spec,model,(*x,0),"test")
                    baseline["unknown" if y is None else "correct" if y[-1]==oracle(x) else "wrong"]+=1
                r["core_matched"]=baseline
        baseline=r["active"].pop("core_matched")
        r["core_matched"]=baseline
        results[label]=r
    return results


def trial(state):
    q=state.setdefault("representation",{"worlds":0,"history":[],"totals":{}})
    seed=state["identity"]+":representation:"+str(q["worlds"])
    result={"temporal":temporal_benchmark(seed),"logic":boolean_benchmark(seed)}
    for group,tests in result.items():
        for label,arms in tests.items():
            for method,r in arms.items():
                t=q["totals"].setdefault(group,{}).setdefault(label,{}).setdefault(method,{})
                for k,v in r.items():
                    if type(v) is int:
                        t[k]=t.get(k,0)+v
    q["worlds"]+=1
    q["history"].append(result)
    del q["history"][:-LIMIT]
    return result


def summary(state):
    return copy.deepcopy(state.get("representation",{"worlds":0,"history":[],"totals":{}}))


def self_test():
    from unittest.mock import patch
    import genesis
    h=list(machines())
    assert len(h)<3000 and any(len(x[0])==3 for x in h)
    q=(0,1)
    catalog=[{q:(0,1)},{q:(1,0)}]
    assert consensus([0,1],catalog,q) is None
    assert filter_ids([0,1],catalog,q,(0,1))==[0]
    assert consensus([],catalog,q) is None
    s=genesis.fresh()
    s["identity"]="representation-v51"
    for _ in range(8):
        trial(s)
    r=summary(s)
    for label,arms in r["totals"]["temporal"].items():
        for method,v in arms.items():
            assert v["correct"]+v["wrong"]+v["unknown"]==8*64
            assert v["solved"]+v["failed"]+v["abstained"]==8*4
    for arms in r["totals"]["logic"].values():
        for v in arms.values():
            assert v["correct"]+v["wrong"]+v["unknown"]==24
    print("PASS bounded alternative representations and prospective experiment selection")
    print(json.dumps(r["totals"],indent=2))


if __name__=="__main__":
    self_test()
