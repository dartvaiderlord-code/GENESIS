"""GENESIS 3.4: bounded metacognition for simulated transition models.

Compare two existing representations prospectively. Scores never authorize
anything beyond the finite toy action vocabulary.
"""
from collections import deque
import copy
import json
import random

import dynamic_world as dw
import generalization as gen
import society

POLICY="goal_meta"
NAMES=("structured","projection")
WINDOW=16


def init(agent):
    return agent.setdefault("metacognition",{"history":{a:[] for a in dw.ACTIONS},
        "selected":{n:0 for n in NAMES},"switches":0,"last":{},
        "disagreements":0,"evaluated":0,"errors":0})


def losses(history,name):
    # A wrong prediction costs 2, abstention 1, correct 0.
    return sum(1 if r[name] is None else 2*int(r[name]!=r["actual"]) for r in history)


def selection(agent,a):
    rows=agent.get("metacognition",{}).get("history",{}).get(a,[])
    # Small fixed prior favors the specialized model when evidence is tied.
    return min(NAMES,key=lambda n:(losses(rows,n)+(n=="projection"),NAMES.index(n)))


def fit(agent):
    rows=society.memory(agent)
    return dw.fit(rows,True),gen.fit(rows)


def options(fitted,s,a):
    possible=dw.possible(fitted[0],s,a)
    p=gen.predict(fitted[1],s,a)
    return {"structured":next(iter(possible)) if len(possible)==1 else None,
            "projection":p}


def predict(agent,fitted,s,a):
    predictions=options(fitted,s,a)
    selected=selection(agent,a)
    return predictions[selected],selected,predictions


def account(agent,a,selected,predictions,actual):
    inner=init(agent)
    prior=inner["last"].get(a)
    inner["switches"]+=int(prior is not None and prior!=selected)
    inner["last"][a]=selected
    inner["selected"][selected]+=1
    inner["disagreements"]+=int(predictions["structured"]!=predictions["projection"])
    inner["evaluated"]+=1
    inner["errors"]+=int(predictions[selected] is not None and predictions[selected]!=actual)
    rows=inner["history"][a]
    rows.append({**predictions,"actual":actual})
    del rows[:-WINDOW]


def choose(agent,start,target,preferences=None):
    fitted=fit(agent)
    actor=agent["id"]
    queue=deque([(start,actor,())])
    seen={(start,actor)}
    probes=[]
    while queue:
        s,turn,path=queue.popleft()
        if s==target and path:
            return path[0],"predicted_plan"
        other=society.ACTORS[1-society.ACTORS.index(turn)]
        for a in society.ACTIONS[turn]+("wait",):
            if a=="wait":
                outputs={s}
            elif (preferences[a] if preferences is not None else selection(agent,a))=="structured":
                outputs=dw.possible(fitted[0],s,a)
            else:
                p=gen.predict(fitted[1],s,a)
                outputs={p} if p is not None else set(dw.STATES)
            if len(outputs)==1:
                nxt=next(iter(outputs))
                if (nxt,other) not in seen:
                    seen.add((nxt,other))
                    queue.append((nxt,other,path+(a,)))
            elif turn==actor:
                probes.append((len(path),-len(outputs),path+(a,)))
    return (min(probes)[2][0],"probe") if probes else ("wait","no_known_plan")


def summary(agent):
    inner=init(agent)
    return {"selected":copy.deepcopy(inner["selected"]),"switches":inner["switches"],
            "disagreements":inner["disagreements"],"evaluated":inner["evaluated"],
            "errors":inner["errors"],"preferred":{a:selection(agent,a) for a in dw.ACTIONS},
            "recent_losses":{a:{n:losses(rows,n) for n in NAMES}
                             for a,rows in inner["history"].items()}}


def novel_world(seed):
    rules=dw.make_world(seed)
    # Outside the structured grammar: touch A toggles B conditional on A's
    # property, not on equality of positions. Projection can learn this.
    rows=[]
    for s in dw.STATES:
        v=dw.decode(s)
        v[3]^=v[2]
        rows.append(dw.encode(v))
    rules["touch_a"]=tuple(rows)
    return rules


def benchmark():
    result={}
    for kind in ("standard","novel"):
        totals={p:{"correct":0,"incorrect":0,"unknown":0} for p in NAMES+("adaptive",)}
        switches=0
        selected={n:0 for n in NAMES}
        for seed in range(12):
            rules=(dw.make_world if kind=="standard" else novel_world)("meta:"+str(seed))
            agent={"id":"A","own":[],"received":[]}
            order=[(s,a) for a in dw.ACTIONS for s in dw.STATES]
            random.Random(seed+340).shuffle(order)
            # All three policies receive the same unique observations; each
            # prediction precedes the corresponding observation.
            for s,a in order:
                p,name,predictions=predict(agent,fit(agent),s,a)
                y=rules[a][s]
                for policy,v in {**predictions,"adaptive":p}.items():
                    totals[policy]["unknown" if v is None else "correct" if v==y else "incorrect"]+=1
                account(agent,a,name,predictions,y)
                sender="A" if a.endswith("_a") else "B"
                agent["own" if sender=="A" else "received"].append(society.report(sender,[s,a,y]))
            q=summary(agent)
            switches+=q["switches"]
            for n in NAMES:
                selected[n]+=q["selected"][n]
        result[kind]={"worlds":12,"totals":totals,"switches":switches,"selected":selected}
    return result


def self_test():
    from unittest.mock import patch
    agent={"id":"A","own":[],"received":[]}
    with patch.object(dw,"make_world",side_effect=AssertionError("Learner inspected hidden rules")):
        assert selection(agent,"touch_a")=="structured"
        for _ in range(4):
            account(agent,"touch_a","structured",{"structured":0,"projection":1},1)
        assert selection(agent,"touch_a")=="projection"
        account(agent,"touch_a","projection",{"structured":None,"projection":1},1)
        assert summary(agent)["switches"]==1
        assert choose(agent,0,35)[0] in society.ACTIONS["A"]+("wait",)
    assert summary(json.loads(json.dumps(agent)))==summary(agent)
    q=benchmark()
    assert all(sum(r.values())==1728 for k in q.values() for r in k["totals"].values())
    assert q["novel"]["selected"]["projection"]>0
    assert q["novel"]["switches"]>0
    print("PASS: prior-only model selection, prospective scores, model-family mismatch")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
