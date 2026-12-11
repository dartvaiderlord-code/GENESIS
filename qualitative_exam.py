"""Independent qualitative exam for unchanged GENESIS 5.0.
Only the examiner knows transition rules. No solver changes or task-specific
hints are passed to reason_core. All environments are inert finite simulations.
"""
import hashlib
import itertools
import json
import random
from pathlib import Path
import reason_core as core

METHODS=("kernel","constant","table")
SEEDS=range(8)

def score(spec,model,heldout):
    r=dict(correct=0,wrong=0,unknown=0)
    for s,a,y in heldout:
        v=core.predict(spec,model,s,a)
        r["unknown" if v is None else "correct" if v==y else "wrong"]+=1
    return r

def plans(spec,model,truth,tasks):
    r=dict(solved=0,failed=0,abstained=0)
    for s,t in tasks:
        path=core.plan(spec,model,s,t)
        if path is None:
            r["abstained"]+=1
            continue
        for a in path:
            s=truth(s,a)
        r["solved" if s==t else "failed"]+=1
    return r

def add(totals,method,r):
    q=totals.setdefault(method,{})
    for k,v in r.items():
        q[k]=q.get(k,0)+v

def deterministic(family):
    totals={}
    by_action={}
    for i in SEEDS:
        rng=random.Random("qualitative-v50:"+family+str(i))
        if family=="parity":
            spec=core.schema([2,2,2,2],["ja","ki","lu","me"])
            def truth(s,a):
                v=list(s)
                k=spec["actions"].index(a)
                if k<3:
                    v[k]^=1
                else:
                    v[3]=s[0]^s[1]^s[2]
                return tuple(v)
            # All goals require the result bit to change while preserving inputs.
            tasks=[(s,(*s[:3],s[3]^1)) for s in core.states(spec)]
        else:
            spec=core.schema([3,3,3],["da","fe","go"])
            def truth(s,a):
                x,y,z=s
                return (y,x,z) if a=="da" else (y,z,x) if a=="fe" else tuple(sorted(s))
            # The examiner supplies a concrete target, not a sorting algorithm.
            tasks=[(s,tuple(sorted(s))) for s in core.states(spec) if tuple(sorted(s))!=s]
        agent=core.fresh(spec)
        oracle=core.fresh(spec)
        heldout=[]
        for a in spec["actions"]:
            order=core.states(spec)
            rng.shuffle(order)
            n=3*len(order)//4
            for s in order:
                core.observe(oracle,s,a,truth(s,a))
            for s in order[:n]:
                core.observe(agent,s,a,truth(s,a))
            heldout.extend((s,a,truth(s,a)) for s in order[n:])
        assert all(core.plan(spec,core.fit(oracle,"table"),s,t) is not None for s,t in tasks)
        for method in METHODS:
            model=core.fit(agent,method)
            add(totals,method,{**score(spec,model,heldout),**plans(spec,model,truth,tasks)})
            for a in spec["actions"]:
                add(by_action.setdefault(a,{}),method,score(spec,model,[r for r in heldout if r[1]==a]))
    return {"worlds":len(SEEDS),"totals":totals,"by_action":by_action}

def causality():
    spec=core.schema([2,2,2,2],["ne"])
    def truth(s,cause):
        return (*s[:3],s[cause])
    # Identical observations for two distinct causal hypotheses.
    train=[s for s in core.states(spec) if s[0]==s[1]]
    test=[s for s in core.states(spec) if s[0]!=s[1]]
    agent=core.fresh(spec)
    for s in train:
        core.observe(agent,s,"ne",truth(s,0))
    before=core.fit(agent)
    result={}
    for cause in (0,1):
        a=json.loads(json.dumps(agent))
        # Two externally selected interventions, same inputs in each world.
        probes=[(0,1,z,0) for z in (0,1)]
        heldout=[s for s in test if s not in probes]
        rows=[(s,"ne",truth(s,cause)) for s in heldout]
        pre=score(spec,before,rows)
        for s in probes:
            core.observe(a,s,"ne",truth(s,cause))
        result[str(cause)]={"before":pre,"after":score(spec,core.fit(a),rows)}
    return {"training":len(train),"interventions":2,"heldout_per_world":6,"worlds":result}

def hidden_memory():
    spec=core.schema([2],["lo","ri"])
    def step(state,a):
        lamp,latched=state
        return (lamp,1) if a=="lo" else (lamp^latched,0)
    r={}
    for last_latched in (0,1):
        agent=core.fresh(spec)
        # Both outcomes are actually observed. Only ordering differs.
        for lamp in (0,1):
            core.observe(agent,(lamp,),"lo",(lamp,))
        for latched in (1-last_latched,last_latched):
            for lamp in (0,1):
                y=step((lamp,latched),"ri")
                core.observe(agent,(lamp,),"ri",(y[0],))
        model=core.fit(agent)
        rows=[((lamp,),a,(step((lamp,h),a)[0],))
              for lamp,h in itertools.product(range(2),repeat=2) for a in spec["actions"]]
        path=core.plan(spec,model,(0,),(1,))
        state=(0,0)
        if path is not None:
            for a in path:
                state=step(state,a)
        r[str(last_latched)]={"forecast":score(spec,model,rows),"plan":path,
            "achieved":state[0]==1,"retained":len(agent["observations"])}
    # Feasibility witness belongs only to the examiner.
    assert step(step((0,0),"lo"),"ri")[0]==1
    return r

def rule_change():
    spec=core.schema([4,2],["nu"])
    agent=core.fresh(spec)
    def old(s): return ((s[0]+1)%4,s[1])
    def new(s): return ((s[0]-1)%4,s[1])
    train=[(x,0) for x in range(4)]
    for s in train:
        core.observe(agent,s,"nu",old(s))
    before=core.predict(spec,core.fit(agent),(0,1),"nu")
    core.observe(agent,(0,1),"nu",new((0,1)))
    retained_unseen=len(agent["observations"])
    after_unseen=score(spec,core.fit(agent),[(s,"nu",new(s)) for s in core.states(spec) if s!=(0,1)])
    core.observe(agent,(0,0),"nu",new((0,0)))
    retained_exact=len(agent["observations"])
    for s in ((1,1),(2,0)):
        core.observe(agent,s,"nu",new(s))
    return {"old_prediction":before,"retained_after_novel_counterexample":retained_unseen,
            "after_novel_counterexample":after_unseen,"retained_after_exact_conflict":retained_exact,
            "after_three_new_observations":score(spec,core.fit(agent),
             [(s,"nu",new(s)) for s in core.states(spec) if s not in ((0,0),(1,1),(2,0))])}

def interface_limits():
    rejected={}
    for label,domains,actions in (
        ("unbounded_numeric_domain",[100],["a"]),
        ("larger_object_schema",[2]*6,["a"]),
        ("text_observation",[2],["a"])):
        try:
            spec=core.schema(domains,actions)
            if label=="text_observation":
                core.observe(core.fresh(spec),"unknown","a","result")
            rejected[label]=False
        except (ValueError,TypeError):
            rejected[label]=True
    return rejected

def main():
    report={"kernel_sha256":hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
            "parity":deterministic("parity"),"sorting":deterministic("sorting"),
            "causal_ambiguity":causality(),"hidden_state":hidden_memory(),
            "rule_change":rule_change(),"interface_rejections":interface_limits()}
    # A weak result is a valid result, not a failing software test.
    assert all(report["interface_rejections"].values())
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
