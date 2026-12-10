"""GENESIS 4.7: functional autobiographical behavior profiles.

Learn separate role-relative behavior distributions from executed toy
actions and public task context. Predictions precede the observed action.
The model is not a claim about subjective identity or personality.
"""
import copy
import json

import society

POLICY="self_profile"
KINDS=("move","touch","wait")
CONTEXTS=("open","urgent","done")
WINDOW=48
MIN_CONTEXT=3
LIMIT=8


def init(agent):
    return agent.setdefault("behavior_profile",{"own":[],"peer":[],"checks":0,
        "loss":{"individual":0.0,"pooled":0.0,"swapped":0.0,"uniform":0.0},
        "correct":{p:0 for p in ("individual","pooled","swapped","uniform")},
        "own_checks":0,"peer_checks":0,"recent":[]})


def context(done,remaining):
    return "done" if done else "urgent" if remaining<=2 else "open"


def kind(action):
    if action=="wait":
        return action
    if action in tuple(a for acts in society.ACTIONS.values() for a in acts):
        return action.split("_")[0]
    raise ValueError("Invalid simulated action")


def weights(rows,ctx):
    subset=[r for r in rows if r["context"]==ctx]
    use=subset if len(subset)>=MIN_CONTEXT else rows
    return {k:1+sum(r["kind"]==k for r in use) for k in KINDS}


def forecast(agent,source,ctx):
    q=agent.get("behavior_profile",{"own":[],"peer":[]})
    other="peer" if source=="own" else "own"
    options={"individual":weights(q[source],ctx),"pooled":weights(q["own"]+q["peer"],ctx),
             "swapped":weights(q[other],ctx),"uniform":dict.fromkeys(KINDS,1)}
    return {p:{k:v/sum(w.values()) for k,v in w.items()} for p,w in options.items()}


def partner_weights(agent,ctx):
    other=society.ACTORS[1-society.ACTORS.index(agent["id"])]
    q=agent.get("behavior_profile",{"peer":[]})
    if len([r for r in q["peer"] if r["context"]==ctx])<MIN_CONTEXT:
        return None
    w=weights(q["peer"],ctx)
    return {a:w[kind(a)] for a in society.ACTIONS[other]+("wait",)}


def observe(agent,source,ctx,action,tick,predictions):
    q=init(agent)
    actual=kind(action)
    for p,w in predictions.items():
        q["loss"][p]+=sum((v-int(k==actual))**2 for k,v in w.items())
        q["correct"][p]+=int(max(KINDS,key=lambda k:w[k])==actual)
    q["checks"]+=1
    q[source+"_checks"]+=1
    q[source].append({"context":ctx,"kind":actual,"turn":tick})
    del q[source][:-WINDOW]
    q["recent"].append({"source":source,"context":ctx,"actual":actual,
                        "predictions":copy.deepcopy(predictions),"turn":tick})
    del q["recent"][:-LIMIT]


def summary(agent):
    q=init(agent)
    return {"checks":q["checks"],"own_checks":q["own_checks"],"peer_checks":q["peer_checks"],
        "retained":{s:len(q[s]) for s in ("own","peer")},
        "loss":copy.deepcopy(q["loss"]),"correct":copy.deepcopy(q["correct"]),
        "profiles":{s:{c:forecast(agent,s,c)["individual"] for c in CONTEXTS}
                    for s in ("own","peer")},
        "recent":copy.deepcopy(q["recent"][-3:])}


def self_test():
    from unittest.mock import patch
    import dynamic_world as dw
    a={"id":"A"}
    with patch.object(dw,"make_world",side_effect=AssertionError("Profile inspected hidden world")):
        for i in range(24):
            for source,action in (("own","move_a"),("peer","touch_b")):
                before=copy.deepcopy(a)
                pred=forecast(a,source,"open")
                assert a==before
                observe(a,source,"open",action,i,pred)
        q=summary(a)
        assert q["loss"]["individual"]<q["loss"]["pooled"]<q["loss"]["swapped"]
        assert partner_weights(a,"open")["touch_b"]>partner_weights(a,"open")["move_b"]
        assert partner_weights(a,"urgent") is None
        assert q["checks"]==48
        assert summary(json.loads(json.dumps(a)))==q
    print("PASS: prospective self and peer behavior, source swap control, bounded profile")


def benchmark():
    # Only the two matched policies are run here to avoid rerunning all
    # historical controls. The full formation suite still tests them.
    import genesis
    import formation
    totals={p:{"goals":0,"achieved":0,"checks":0,"loss":{},
               "correct":{},"profile_uses":0,"changed":0} for p in ("motivated",POLICY)}
    example=None
    for i in range(8):
        s=genesis.fresh()
        s["identity"]="formation-test-v40:"+str(i)
        w=formation.new_world(s)
        w["pairs"]={p:w["pairs"][p] for p in totals}
        formation.init(s)["world"]=w
        while formation.init(s)["steps"]<formation.HORIZON:
            formation.step(s)
        for p,pair in w["pairs"].items():
            t=totals[p]
            for k in ("goals","achieved"):
                t[k]+=pair["metrics"][k]
            for a in pair["agents"].values():
                q=summary(a)
                t["checks"]+=q["checks"]
                for key in ("loss","correct"):
                    for k,v in q[key].items():
                        t[key][k]=t[key].get(k,0)+v
                t["profile_uses"]+=a.get("profile_uses",0)
                t["changed"]+=a.get("profile_changes",0)
                if p==POLICY and example is None:
                    example=q
        assert formation.summary(json.loads(json.dumps(s)))==formation.summary(s)
    assert all(t["checks"]==8*formation.HORIZON*2 for t in totals.values())
    assert totals[POLICY]["profile_uses"]>0
    print(json.dumps({"worlds":8,"totals":totals,"example":example},indent=2))


if __name__=="__main__":
    self_test()
    benchmark()
