"""GENESIS 4.4: targeted teaching in a finite local simulation.

The learner reports uncertainty about public candidate questions, not its
private memory. The teacher selects an observed example, or a permitted
live demonstration. No external actions or generated executable code.
"""
import copy
import json
import random

import dynamic_world as dw
import generalization as gen
import metacognition as meta
import society
import symbol_language as lang
import unity
import exam

POLICIES=("teaching","teaching_fixed")
BUDGET=8


def init(agent):
    return agent.setdefault("teaching",{"lessons":0,"unknown_before":0,
        "resolved":0,"coverage_gain":0,"recent":[]})


def questions(agent,candidates):
    fitted=meta.fit(agent)
    out=[]
    for s,a in candidates:
        possible=dw.possible(fitted[0],s,a)
        p,_,predictions=meta.predict(agent,fitted,s,a)
        out.append({"state":s,"action":a,"unknown":p is None,
                    "possibilities":len(possible),
                    "disagreement":predictions["structured"]!=predictions["projection"]})
    return out


def select(reports,policy,index):
    if not reports:
        return None
    if policy=="teaching_fixed":
        return reports[index%len(reports)]
    return min(reports,key=lambda r:(not r["unknown"],-r["possibilities"],
                                     not r["disagreement"],r["state"],r["action"]))


def coverage(agent):
    fitted=meta.fit(agent)
    return sum(meta.predict(agent,fitted,s,a)[0] is not None
               for s in dw.STATES for a in dw.ACTIONS)


def assess(teacher,report,before,after,learned):
    q=init(teacher)
    q["lessons"]+=1
    q["unknown_before"]+=int(report["unknown"])
    q["resolved"]+=int(report["unknown"] and learned)
    q["coverage_gain"]+=after-before
    q["recent"].append({"question":copy.deepcopy(report),"coverage_before":before,
                         "coverage_after":after,"resolved":bool(report["unknown"] and learned)})
    del q["recent"][:-8]


def summary(agent):
    return copy.deepcopy(init(agent))


def learner(actor):
    return {"id":actor,"own":[],"received":[],"examples":[]}


def learn(agent,s,a,y,source):
    if any(r[:2]==[s,a] for r in society.memory(agent)):
        return
    fitted=meta.fit(agent)
    _,name,options=meta.predict(agent,fitted,s,a)
    meta.account(agent,a,name,options,y)
    agent["own" if source==agent["id"] else "received"].append(society.report(source,[s,a,y]))


def benchmark():
    totals={p:dict(correct=0,incorrect=0,unknown=0,lessons=0,
                   coverage_gain=0,resolved=0) for p in POLICIES+("random",)}
    example=None
    for i in range(16):
        rules=(dw.make_world if i<8 else exam.shifted)("teaching:"+str(i))
        rng=random.Random(i+440)
        teacher=learner("A")
        teacher["speaker"]=lang.speaker("teaching:"+str(i))
        base=learner("B")
        for r in lang.REFERENTS:
            base["examples"].append({"message":lang.speak(teacher["speaker"],r),"referent":list(r)})
        available=[]
        test=[]
        for a in society.ACTIONS["A"]:
            states=list(dw.STATES)
            rng.shuffle(states)
            for s in states[:16]:
                y=rules[a][s]
                learn(teacher,s,a,y,"A")
                available.append([s,a])
            for s in states[16:20]:
                learn(base,s,a,rules[a][s],"A")
            test.extend([s,a] for s in states[20:])
        rng.shuffle(available)
        observed={(s,a):y for s,a,y in society.memory(teacher)}
        for policy in totals:
            pupil=copy.deepcopy(base)
            tutor=copy.deepcopy(teacher)
            pool=copy.deepcopy(available)
            for j in range(BUDGET):
                reports=questions(pupil,pool)
                report=rng.choice(reports) if policy=="random" else select(reports,policy,j)
                s,a=report["state"],report["action"]
                pool.remove([s,a])
                before=coverage(pupil)
                _,decoded=unity.transmit(tutor["speaker"],pupil["examples"],[s,a,observed[s,a]])
                assert decoded==[s,a,observed[s,a]]
                learn(pupil,*decoded,"A")
                after=coverage(pupil)
                resolved=meta.predict(pupil,meta.fit(pupil),s,a)[0] is not None
                assess(tutor,report,before,after,resolved)
            q=summary(tutor)
            for k in ("lessons","coverage_gain","resolved"):
                totals[policy][k]+=q[k]
            if example is None and policy=="teaching":
                example=q["recent"][0]
            fitted=meta.fit(pupil)
            for s,a in test:
                p=meta.predict(pupil,fitted,s,a)[0]
                totals[policy]["unknown" if p is None else "correct" if p==rules[a][s] else "incorrect"]+=1
    return {"worlds":16,"messages_per_world":BUDGET,"heldout_per_world":32,
            "totals":totals,"example":example}


def self_test():
    from unittest.mock import patch
    teacher=learner("A")
    pupil=learner("B")
    with patch.object(dw,"make_world",side_effect=AssertionError("Teacher inspected hidden rules")):
        reports=questions(pupil,[[0,"touch_a"],[0,"move_a"]])
        assert all(r["unknown"] for r in reports)
        assert select(reports,"teaching",0) in reports
        assert select(reports,"teaching_fixed",1)==reports[1]
        assess(teacher,reports[0],0,1,True)
        assert summary(teacher)["resolved"]==1
    assert summary(json.loads(json.dumps(teacher)))==summary(teacher)
    q=benchmark()
    assert all(r["correct"]+r["incorrect"]+r["unknown"]==16*32 for r in q["totals"].values())
    assert all(r["lessons"]==16*BUDGET for r in q["totals"].values())
    print("PASS: uncertainty dialogue, matched teaching budget, heldout evaluation")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
