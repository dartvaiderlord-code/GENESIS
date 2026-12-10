"""GENESIS 4.1: bounded associative episode memory for the shared simulation.

Episodes link perceived transitions to source, goal, question and forecast.
Old episodes remain inspectable but cannot supply current predictions after
a local revision. All retrieval and planning concern toy states only.
"""
import copy
from collections import deque
import dynamic_world as dw
import generalization as gen
import metacognition as meta
import society

LIMIT=96
POLICY="associative"


def init(agent):
    return agent.setdefault("episodic",{"next_id":1,"versions":{a:0 for a in dw.ACTIONS},
        "episodes":[],"retrievals":0,"correct":0,"wrong":0})


def remember(agent,s,a,y,source,tick,goal,question,forecast,revision):
    q=init(agent)
    if revision:
        q["versions"][a]+=1
    prior=next((r["id"] for r in reversed(q["episodes"]) if r["action"]==a),None)
    r={"id":q["next_id"],"turn":tick,"source":source,"state":s,"action":a,
        "result":y,"goal":goal,"question":copy.deepcopy(question),"forecast":forecast,
        "version":q["versions"][a],"previous_related":prior,"revision":bool(revision)}
    q["next_id"]+=1
    q["episodes"].append(r)
    del q["episodes"][:-LIMIT]
    return r


def distance(s,t):
    return sum(a!=b for a,b in zip(gen.features(s),gen.features(t)))


def recall(agent,s,a):
    q=agent.get("episodic")
    if not q:
        return None,[]
    # Latest episode per state; repeated reports do not inflate support.
    latest={}
    for r in q["episodes"]:
        if r["action"]==a and r["version"]==q["versions"][a]:
            latest[r["state"]]=r
    candidates=[(distance(s,r["state"]),r) for r in latest.values() if r["state"]!=s]
    if not candidates:
        return None,[]
    nearest=min(d for d,_ in candidates)
    if nearest>2:
        return None,[]
    rows=[r for d,r in candidates if d==nearest]
    changes={tuple(gen.delta(r["state"],r["result"],i) for i in range(4)) for r in rows}
    if len(rows)<2 or len(changes)!=1:
        return None,[]
    delta=next(iter(changes))
    y=dw.encode([(v+d)%m for v,d,m in zip(dw.decode(s),delta,gen.MODULI)])
    return y,[r["id"] for r in rows]


def predict(agent,fitted,s,a):
    p,name,options=meta.predict(agent,fitted,s,a)
    if all(v is None for v in options.values()):
        y,links=recall(agent,s,a)
        if y is not None:
            return y,"association",links
    return p,name,[]


def choose(agent,start,target,predictor=None):
    fitted=meta.fit(agent)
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
                p=s
                options={s}
            else:
                p,name,_=(predictor or predict)(agent,fitted,s,a)
                options=dw.possible(fitted[0],s,a) if name=="structured" else set(dw.STATES)
            if p is not None:
                if (p,other) not in seen:
                    seen.add((p,other))
                    queue.append((p,other,path+(a,)))
            elif turn==actor:
                probes.append((len(path),-len(options),path+(a,)))
    return (min(probes)[2][0],"probe") if probes else ("wait","no_known_plan")


def account(agent,links,pred,actual):
    if links:
        q=init(agent)
        q["retrievals"]+=1
        q["correct" if pred==actual else "wrong"]+=1


def summary(agent):
    q=init(agent)
    return {"episodes":len(q["episodes"]),"lifetime_episodes":q["next_id"]-1,
            "versions":copy.deepcopy(q["versions"]),"retrievals":q["retrievals"],
            "correct":q["correct"],"wrong":q["wrong"],
            "recent":copy.deepcopy(q["episodes"][-3:])}


def self_test():
    import json
    a={"id":"A","own":[],"received":[]}
    # Two distinct nearest observations with the same property change.
    for s in (1,2):
        remember(a,s,"touch_a",s^2,"A",0,35,None,None,False)
    p,links=recall(a,0,"touch_a")
    assert p==2 and len(links)==2
    account(a,links,p,2)
    remember(a,0,"touch_a",0,"A",1,35,None,2,True)
    assert recall(a,3,"touch_a")== (None,[])
    assert summary(a)["episodes"]==3 and summary(a)["versions"]["touch_a"]==1
    for i in range(120):
        remember(a,i%36,"move_a",i%36,"A",i,35,None,None,False)
    assert summary(a)["episodes"]==LIMIT
    assert summary(json.loads(json.dumps(a)))==summary(a)
    print("PASS: associative retrieval, source links, revision isolation, bounded history")


if __name__=="__main__":
    self_test()
