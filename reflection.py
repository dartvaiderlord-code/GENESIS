"""GENESIS 1.5: prospective reflection on bounded arithmetic strategies.

The selector is a fixed empirical policy, not a self-modifying runtime.
All strategies act only on the abstract integer register. No external
actions, resource management, networking or arbitrary code.
"""
import copy
import json

import association
import genesis
import invention

STRATEGIES = ("baseline", "candidate", "association")
WINDOW = 64
MIN_PEERS = 4
FAILURE_COST = 1000


def outcome(episode, strategy):
    if strategy == "association":
        return episode.get("association", {}).get("result")
    return episode.get(strategy)


def cost(result):
    # Explicit bounded objective, not measured CPU time.
    if not result["solved"]:
        return FAILURE_COST
    return (len(result["path"]) + 2*len(result["decisions"])
            + result["expansions"]/16)


def context(start, target):
    d = abs(target-start)
    return (int(target>start), 0 if d<=8 else 1 if d<=24 else 2)


def select(episodes, start, target, skills):
    """Pure choice from prior results, with no search on the current task."""
    recent = [e for e in episodes[-WINDOW:] if all(outcome(e,s) is not None for s in STRATEGIES)
              and (e["start"],e["target"]) != (start,target)]
    peers = [e for e in recent if context(e["start"],e["target"])==context(start,target)
             and bool(e["skills_before"])==bool(skills)]
    if len(peers)<MIN_PEERS:
        peers = [e for e in recent if bool(e["skills_before"])==bool(skills)]
        scope = "skill_availability"
    else:
        scope = "direction_and_distance"
    if len(peers)<MIN_PEERS:
        return {"strategy":"baseline","reason":"insufficient_evidence","scope":scope,
                "source_tasks":[e["id"] for e in peers],"scores":{}}
    scores = {s:sum(cost(outcome(e,s)) for e in peers)/len(peers) for s in STRATEGIES}
    choice = min(STRATEGIES,key=lambda s:(scores[s],STRATEGIES.index(s)))
    return {"strategy":choice,"reason":"lowest_prior_mean_cost","scope":scope,
            "source_tasks":[e["id"] for e in peers],"scores":scores}


def assess(episode, choice):
    results = {s:outcome(episode,s) for s in STRATEGIES}
    if any(v is None for v in results.values()):
        raise ValueError("Reflection requires all comparison arms")
    selected = results[choice["strategy"]]
    costs = {s:cost(r) for s,r in results.items()}
    return {"selection":copy.deepcopy(choice),
            "selected_result":copy.deepcopy(selected),
            "costs":costs,
            "regret":costs[choice["strategy"]]-min(costs.values()),
            "delta_vs_baseline":costs[choice["strategy"]]-costs["baseline"],
            "novel_pair":episode["association"]["novel_pair"],
            "source":"abstract_strategy_comparison"}


def trial(state, task=None):
    return invention.trial(state, associate=association.compare,
                           select_strategy=select, assess_strategy=assess, task=task)


def summary(state):
    episodes = [e for e in invention.init(state)["episodes"] if "reflection" in e]
    rows = [e["reflection"] for e in episodes]
    novel = [r for r in rows if r["novel_pair"]]
    scored = [r for r in novel if r["selection"]["scores"]]
    n = len(scored)
    return {"tasks":len(rows),"novel_tasks":len(novel),
            "evidence_based_choices":n,
            "selected_counts":{s:sum(r["selection"]["strategy"]==s for r in rows) for s in STRATEGIES},
            "solved":sum(r["selected_result"]["solved"] for r in rows),
            "better_than_baseline":sum(r["delta_vs_baseline"]<0 for r in scored),
            "worse_than_baseline":sum(r["delta_vs_baseline"]>0 for r in scored),
            "equal_to_baseline":sum(r["delta_vs_baseline"]==0 for r in scored),
            "mean_regret":sum(r["regret"] for r in scored)/n if n else None,
            "mean_delta_vs_baseline":sum(r["delta_vs_baseline"] for r in scored)/n if n else None,
            "recent":copy.deepcopy([{"task":e["id"],"start":e["start"],"target":e["target"],
                                     **e["reflection"]} for e in episodes[-6:]])}


def self_test():
    from unittest.mock import patch
    def r(n):
        return {"solved":True,"path":["inc"]*n,"decisions":[["inc"]]*n,"expansions":n}
    # Synthetic outcome fixture: only tests the decision rule.
    peers = [{"id":i+1,"start":i,"target":i+6,"skills_before":[["inc","inc"]],
              "baseline":r(6),"candidate":r(5),"association":{"result":r(2)}}
             for i in range(4)]
    before = copy.deepcopy(peers)
    with patch.object(invention,"solve",side_effect=AssertionError("Selection ran current search")):
        choice = select(peers,10,16,[["inc","inc"]])
    assert choice["strategy"]=="association" and peers==before
    assert select([],10,16,[])["strategy"]=="baseline"
    # Real arithmetic simulation with frozen decisions and verified execution.
    s=genesis.fresh()
    s["identity"]="reflection-test-v1"
    for _ in range(64):
        e=trial(s)
        ref=e["reflection"]
        assert ref["selection"]==select(invention.init(s)["episodes"][:-1],
                                        e["start"],e["target"],e["skills_before"])
        assert all(i<e["id"] for i in ref["selection"]["source_tasks"])
        result=ref["selected_result"]
        assert ref["regret"]>=0
        if result["solved"]:
            assert invention.replay(e["start"],result["path"])==e["target"]
    q=summary(s)
    assert q["tasks"]==64 and q["evidence_based_choices"]>0
    assert sum(q["selected_counts"].values())==64
    assert q["better_than_baseline"]+q["worse_than_baseline"]+q["equal_to_baseline"]==q["evidence_based_choices"]
    assert s["age"]==0 and not s["observations"]
    assert summary(json.loads(json.dumps(s)))==q
    legacy=genesis.fresh()
    association.trial(legacy)
    assert summary(legacy)["tasks"]==0
    trial(legacy)
    assert summary(legacy)["tasks"]==1
    print("PASS: prospective reflection, verified selection, comparative outcomes, isolation, migration")
    print(json.dumps({k:v for k,v in q.items() if k!="recent"}))


if __name__=="__main__":
    self_test()
