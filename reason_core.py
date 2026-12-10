"""GENESIS 5.0: a shared finite-state learning and reasoning kernel.

The kernel accepts bounded categorical observations and action labels. It
has no access to the environment's hidden transition function, network,
host execution or source modification. All plans are inert toy actions.
"""
import copy
from collections import deque
from itertools import combinations, product
import json
import random

MAX_STATES=128
MAX_ACTIONS=8
MAX_FEATURES=5
MAX_DEPTH=6
LIMIT=8
METHODS=("kernel","constant","table")


def schema(domains,actions):
    if not 1<=len(domains)<=MAX_FEATURES or any(type(n) is not int or not 2<=n<=8 for n in domains):
        raise ValueError("Invalid categorical dimensions")
    if not 1<=len(actions)<=MAX_ACTIONS or len(set(actions))!=len(actions) or any(
        not isinstance(a,str) or not 1<=len(a)<=24 for a in actions):
        raise ValueError("Invalid simulated labels")
    states=list(product(*(range(n) for n in domains)))
    if len(states)>MAX_STATES:
        raise ValueError("State space exceeds limit")
    return {"domains":list(domains),"actions":list(actions)}


def states(spec):
    return list(product(*(range(n) for n in spec["domains"])))


def fresh(spec):
    return {"schema":schema(spec["domains"],spec["actions"]),"observations":[],
            "checks":0,"correct":0,"wrong":0,"unknown":0}


def valid(spec,s):
    return len(s)==len(spec["domains"]) and all(type(v) is int and 0<=v<n
        for v,n in zip(s,spec["domains"]))


def observe(agent,s,a,y):
    spec=agent["schema"]
    if a not in spec["actions"] or not valid(spec,s) or not valid(spec,y):
        raise ValueError("Invalid simulated observation")
    s,y=list(s),list(y)
    old=next((r for r in agent["observations"] if r[:2]==[s,a]),None)
    if old is not None and old[2]!=y:
        # A conflicting exact observation invalidates the affected action
        # only; unrelated facts remain intact.
        agent["observations"]=[r for r in agent["observations"] if r[1]!=a]
    elif old is not None:
        return
    agent["observations"].append([s,a,y])


def value(row,c,n,mode):
    s,_,y=row
    return y[c] if mode=="absolute" else (y[c]-s[c])%n


def component(rows,c,n,projections):
    if len(rows)<3:
        return None
    ranked=[]
    for p in projections:
        for mode in ("delta","absolute"):
            buckets={}
            for r in rows:
                k=tuple(r[0][i] for i in p)
                buckets.setdefault(k,[]).append(value(r,c,n,mode))
            if any(len(set(v))!=1 for v in buckets.values()):
                continue
            supported={k:v[0] for k,v in buckets.items() if len(v)>=2}
            coverage=sum(len(buckets[k]) for k in supported)
            if coverage*2<len(rows):
                continue
            ranked.append((-coverage,len(p),mode!="delta",p,mode,supported))
    if not ranked:
        return None
    _,_,_,p,mode,table=min(ranked,key=lambda r:r[:4])
    return {"features":p,"mode":mode,"table":table}


def fit(agent,method="kernel"):
    spec=agent["schema"]
    n=len(spec["domains"])
    projections=[p for k in range(min(2,n)+1) for p in combinations(range(n),k)]
    if method=="constant":
        projections=[()]
    elif method=="table":
        projections=[]
    elif method!="kernel":
        raise ValueError("Unknown model")
    seen={}
    rules={}
    for a in spec["actions"]:
        rows=[r for r in agent["observations"] if r[1]==a]
        seen[a]={tuple(s):tuple(y) for s,_,y in rows}
        rules[a]=[component(rows,c,m,projections) for c,m in enumerate(spec["domains"])]
    return seen,rules


def predict(spec,model,s,a):
    seen,rules=model
    s=tuple(s)
    if s in seen[a]:
        return seen[a][s]
    result=[]
    for c,r in enumerate(rules[a]):
        if r is None:
            return None
        k=tuple(s[i] for i in r["features"])
        if k not in r["table"]:
            return None
        v=r["table"][k]
        result.append(v if r["mode"]=="absolute" else (s[c]+v)%spec["domains"][c])
    return tuple(result)


def plan(spec,model,start,target):
    start,target=tuple(start),tuple(target)
    if start==target:
        return []
    queue=deque([(start,[])])
    seen={start}
    while queue:
        s,path=queue.popleft()
        if len(path)>=MAX_DEPTH:
            continue
        for a in spec["actions"]:
            y=predict(spec,model,s,a)
            if y is None:
                continue
            if y==target:
                return path+[a]
            if y not in seen:
                seen.add(y)
                queue.append((y,path+[a]))
    return None


def account(agent,pred,actual):
    agent["checks"]+=1
    agent["unknown" if pred is None else "correct" if tuple(pred)==tuple(actual) else "wrong"]+=1


def init(state):
    return state.setdefault("reason_core",{"introduced_at":state["age"],"steps":0,
        "worlds":0,"history":[],"totals":{}})


def world(seed,index):
    # These three environment adapters are experimenter-only. The learner
    # never receives the functions or family label.
    rng=random.Random(seed)
    family=("register","grid","switches")[index%3]
    if family=="register":
        spec=schema([8],["ka","lo","mi"])
        d=rng.choice((1,3,5,7))
        def effect(s,a):
            x=s[0]
            return ((x+d)%8,) if a=="ka" else ((2*x)%8,) if a=="lo" else (0,)
    elif family=="grid":
        spec=schema([4,3],["pa","qu","ri"])
        d=rng.choice((1,3))
        def effect(s,a):
            x,y=s
            return ((x+d)%4,y) if a=="pa" else (x,(y+1)%3) if a=="qu" else (x,0 if x%2==0 else y)
    else:
        spec=schema([2,2,2,2],["tu","ve","wo","xi"])
        j=rng.randrange(4)
        def effect(s,a):
            v=list(s)
            k=spec["actions"].index(a)
            v[k]^=1
            if k!=j and s[j]:
                v[j]^=1
            return tuple(v)
    return family,spec,{a:{s:effect(s,a) for s in states(spec)} for a in spec["actions"]}


def trial(state):
    q=init(state)
    i=q["worlds"]
    seed=state["identity"]+":reason-core:"+str(i)
    rng=random.Random(seed+":split")
    family,spec,truth=world(seed,i)
    universe=states(spec)
    agent=fresh(spec)
    heldout=[]
    for a in spec["actions"]:
        order=list(universe)
        rng.shuffle(order)
        n=len(order)//2
        for s in order[:n]:
            observe(agent,s,a,truth[a][s])
        heldout.extend((s,a) for s in order[n:])
    tasks=rng.sample([(s,t) for s in universe for t in universe if s!=t],16)
    oracle=fresh(spec)
    for a in spec["actions"]:
        for s in universe:
            observe(oracle,s,a,truth[a][s])
    oracle_model=fit(oracle,"table")
    results={}
    for p in METHODS:
        model=fit(agent,p)
        r=dict(correct=0,incorrect=0,unknown=0,achieved=0,failed=0,abstained=0,feasible=0)
        for s,a in heldout:
            v=predict(spec,model,s,a)
            actual=truth[a][s]
            r["unknown" if v is None else "correct" if v==actual else "incorrect"]+=1
            if p=="kernel":
                account(agent,v,actual)
        for start,target in tasks:
            r["feasible"]+=int(plan(spec,oracle_model,start,target) is not None)
            path=plan(spec,model,start,target)
            if path is None:
                r["abstained"]+=1
                continue
            y=start
            for a in path:
                y=truth[a][y]
            r["achieved" if y==target else "failed"]+=1
        results[p]=r
        total=q["totals"].setdefault(family,{}).setdefault(p,dict.fromkeys(r,0))
        for k,v in r.items():
            total[k]+=v
    entry={"id":i+1,"family":family,"schema":spec,"training":len(agent["observations"]),
        "heldout":len(heldout),"results":results}
    q["history"].append(entry)
    del q["history"][:-LIMIT]
    q["worlds"]+=1
    q["steps"]+=1
    return entry


def summary(state):
    return copy.deepcopy(init(state))


def self_test():
    from unittest.mock import patch
    import genesis
    spec=schema([4],["a","b"])
    agent=fresh(spec)
    with patch(__name__+".world",side_effect=AssertionError("Learner inspected hidden world")):
        for s in range(3):
            observe(agent,[s],"a",[(s+1)%4])
        model=fit(agent)
        assert predict(spec,model,[3],"a")== (0,)
        assert plan(spec,model,[3],[1])==["a","a"]
        assert predict(spec,model,[0],"b") is None
        observe(agent,[0],"a",[0])
        assert len(agent["observations"])==1
    assert fresh(spec)==json.loads(json.dumps(fresh(spec)))
    s=genesis.fresh()
    s["identity"]="reason-core-v50"
    for _ in range(24):
        trial(s)
    q=summary(s)
    assert q["worlds"]==24 and len(q["history"])==LIMIT
    for family,totals in q["totals"].items():
        for r in totals.values():
            assert r["achieved"]+r["failed"]+r["abstained"]==128
            assert r["correct"]+r["incorrect"]+r["unknown"]>0
    restored=json.loads(json.dumps(s))
    assert trial(s)==trial(restored) and summary(s)==summary(restored)
    print("PASS shared schema, learned component rules, bounded plans, revision, three environments")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
