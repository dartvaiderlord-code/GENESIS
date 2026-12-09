"""GENESIS 1.6: experience-derived cognitive profiles.

Profiles describe measured experience, not personality or emotions.
No random personality traits, external actions or self-modification.
"""
import copy
import json

import genesis
import invention
import reflection

WINDOW = 64
MIN_EXPERIENCE = 4


def profile(state):
    episodes = invention.init(state)["episodes"][-WINDOW:]
    groups = {}
    for e in episodes:
        ctx = reflection.context(e["start"],e["target"])
        key = ("up" if ctx[0] else "down")+":"+str(ctx[1])
        g = groups.setdefault(key,{"tasks":0,"strategies":{}})
        g["tasks"] += 1
        for strategy in reflection.STRATEGIES:
            result = reflection.outcome(e,strategy)
            if result is None:
                continue
            r = g["strategies"].setdefault(strategy,{"checks":0,"successes":0,"cost_sum":0.0})
            r["checks"] += 1
            r["successes"] += int(result["solved"])
            r["cost_sum"] += reflection.cost(result)
    for g in groups.values():
        for r in g["strategies"].values():
            r["success_rate"] = r["successes"]/r["checks"]
            r["mean_cost"] = r.pop("cost_sum")/r["checks"]
        eligible = [s for s,r in g["strategies"].items() if r["checks"]>=MIN_EXPERIENCE]
        g["preferred_strategy"] = min(eligible,key=lambda s:(g["strategies"][s]["mean_cost"],s)) if eligible else None
    skills = invention.available(state)
    return {"experience_count":len(episodes),"contexts":groups,"available_skills":skills}


def snapshot(state):
    inner = state.setdefault("individuality",{"introduced_at":state["age"],"history":[]})
    entry = {"cycle":state["age"],"profile":profile(state)}
    if not inner["history"] or inner["history"][-1] != entry:
        inner["history"].append(entry)
        del inner["history"][:-16]
    return entry


def summary(state):
    return {"profile":profile(state),"recent_profiles":copy.deepcopy(state.get("individuality",{}).get("history",[])[-4:])}


def compare(a,b,tasks):
    """Same test cases, distinct frozen histories, no learning on test cases."""
    results = []
    for state in (a,b):
        skills = invention.available(state)
        past = invention.init(state)["episodes"]
        rows=[]
        for start,target in tasks:
            choice=reflection.select(past,start,target,skills)
            if choice["strategy"]=="association":
                import association
                result=association.compare(past,start,target)["result"]
            else:
                result=invention.solve(start,target,skills if choice["strategy"]=="candidate" else ())
            if result["solved"]:
                assert invention.replay(start,result["path"])==target
            rows.append({"strategy":choice["strategy"],"cost":reflection.cost(result),"solved":result["solved"]})
        results.append(rows)
    return {"tasks":len(tasks),"different_strategy_choices":sum(x["strategy"]!=y["strategy"] for x,y in zip(*results)),
            "different_costs":sum(x["cost"]!=y["cost"] for x,y in zip(*results)),
            "solved":[sum(r["solved"] for r in rows) for rows in results]}


def self_test():
    # Identical algorithms, different experience sequences.
    a,b=genesis.fresh(),genesis.fresh()
    a["identity"]="individuality-test-A"
    b["identity"]="individuality-test-B"
    for _ in range(64):
        reflection.trial(a)
        reflection.trial(b)
    assert profile(a)!=profile(b)
    assert profile(a)==profile(json.loads(json.dumps(a)))
    tasks=[(x,(x+17)%64) for x in range(64)]
    # Evaluation does not add experiences or update either individual's skills.
    before=copy.deepcopy((a,b))
    result=compare(a,b,tasks)
    assert (a,b)==before
    assert result["tasks"]==64
    snapshot(a)
    snapshot(b)
    assert summary(a)==summary(json.loads(json.dumps(a)))
    print("PASS: experience-derived profiles, independent histories, frozen common evaluation")
    print(json.dumps(result))


if __name__=="__main__":
    self_test()
