"""GENESIS 4.6: experience-based allocation of finite toy-world turns.

The agent learns the observed utility of several predefined cognitive
activities. No new external objectives, privileges, or executable actions.
"""
import copy
import math
import json

POLICY="motivated"
MODES=("solve","research","recheck","teach")
CONTEXTS=("open","done")
LIMIT=16


def init(agent):
    return agent.setdefault("priorities",{"contexts":{c:{m:{"count":0,"reward":0.0}
        for m in MODES} for c in CONTEXTS},"decisions":0,"recent":[]})


def choose(agent,done,remaining):
    q=init(agent)
    context="done" if done else "open"
    rows=q["contexts"][context]
    available=MODES[1:] if done else MODES
    # Reserve the final two turns for the assigned task when still open.
    if not done and remaining<=2:
        available=("solve",)
    n=sum(v["count"] for v in rows.values())
    scores={}
    for m in available:
        r=rows[m]
        scores[m]=None if not r["count"] else (
            r["reward"]/r["count"]+0.65*math.sqrt(math.log(n+1)/r["count"]))
    unexplored=[m for m in available if scores[m] is None]
    selected=unexplored[0] if unexplored else max(available,key=lambda m:scores[m])
    return {"context":context,"mode":selected,"scores":scores,
            "remaining":remaining,"forced":len(available)==1}


def utility(goal_achieved,progress,own_gain,peer_gain,wrong):
    # All activities use the same explicit bounded objective.
    # Coverage measures definite predictions, not verified truth.
    knowledge=max(-1.0,min(1.0,(own_gain+peer_gain)/24))
    return max(-2.0,min(3.0,2*int(goal_achieved)+0.25*max(-1,min(1,progress))
                        +knowledge-0.5*int(wrong)))


def account(agent,decision,reward,feedback):
    if not math.isfinite(reward) or not -2<=reward<=3:
        raise ValueError("Invalid bounded reward")
    q=init(agent)
    r=q["contexts"][decision["context"]][decision["mode"]]
    r["count"]+=1
    r["reward"]+=reward
    q["decisions"]+=1
    q["recent"].append({**copy.deepcopy(decision),"reward":reward,
                         "feedback":copy.deepcopy(feedback)})
    del q["recent"][:-LIMIT]


def summary(agent):
    q=init(agent)
    return {"decisions":q["decisions"],"contexts":copy.deepcopy(q["contexts"]),
            "preferred":{c:choose(agent,c=="done",12)["mode"] for c in CONTEXTS},
            "recent":copy.deepcopy(q["recent"][-3:])}


def self_test():
    a={}
    b={}
    assert choose(a,False,12)==choose(b,False,12)
    # Controlled feedback fixture: the learning rule is the same, only
    # observed rewards differ. This is not a world-performance benchmark.
    for _ in range(72):
        for agent,good in ((a,"research"),(b,"teach")):
            d=choose(agent,False,12)
            account(agent,d,1.0 if d["mode"]==good else -0.5,{})
    assert summary(a)["preferred"]["open"]=="research"
    assert summary(b)["preferred"]["open"]=="teach"
    assert choose(a,False,2)["mode"]=="solve"
    assert choose(a,True,12)["mode"]!="solve"
    assert summary(json.loads(json.dumps(a)))==summary(a)
    assert len(init(a)["recent"])==LIMIT
    assert -2<=utility(True,1,100,100,False)<=3
    assert -2<=utility(False,-1,-100,-100,True)<=3
    print("PASS: identical priors, distinct feedback, bounded reward and history, persistence")


if __name__=="__main__":
    self_test()
