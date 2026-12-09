"""GENESIS 1.3: episodic retrieval and analogical skill transfer.

Only arithmetic tasks in the existing abstract register world. Similarity
features are fixed; associations are drawn from the individual's own solved
episodes. No external actions or arbitrary code.
"""
from collections import Counter
import copy
import json

import genesis
import invention

MAX_HISTORY = 128
NEIGHBORS = 5


def features(start, target):
    return (int(target > start), abs(target-start), start % 2, target % 2,
            (target+1)*8//(start+1))


def distance(a, b):
    # Fixed heuristic; no outcome of the new task participates.
    return (12*abs(a[0]-b[0]) + abs(a[1]-b[1]) +
            3*abs(a[2]-b[2]) + 3*abs(a[3]-b[3]) +
            min(24, abs(a[4]-b[4])))


def retrieve(episodes, start, target):
    query = features(start, target)
    ranked = []
    # Exclude exact previous task pairs and repeated source pairs.
    seen = set()
    for e in reversed(episodes[-MAX_HISTORY:]):
        pair = (e["start"], e["target"])
        if pair == (start,target) or pair in seen or not e["baseline"]["solved"]:
            continue
        seen.add(pair)
        path = e["baseline"]["path"]
        if invention.replay(pair[0],path) != pair[1]:
            continue
        ranked.append({"episode":e["id"], "start":pair[0], "target":pair[1],
                       "distance":distance(query, features(*pair)), "path":path[:]})
    return sorted(ranked,key=lambda e:(e["distance"],-e["episode"]))[:NEIGHBORS]


def skills_from(neighbors):
    counts = Counter()
    best_distance = {}
    for e in neighbors:
        path = e["path"]
        segments = {tuple(path[i:i+n]) for n in (2,3) for i in range(len(path)-n+1)}
        for s in segments:
            counts[s] += 1
            best_distance[s] = min(best_distance.get(s,e["distance"]),e["distance"])
    ranked = sorted(counts,key=lambda s:(-counts[s],best_distance[s],-len(s),s))
    return [list(s) for s in ranked[:invention.MAX_SKILLS]]


def compare(episodes, start, target):
    neighbors = retrieve(episodes,start,target)
    skills = skills_from(neighbors)
    result = invention.solve(start,target,skills)
    if result["solved"]:
        assert invention.replay(start,result["path"]) == target
        assert len(result["path"]) <= invention.MAX_STEPS
    return {"source":"prior_abstract_episodes",
            "novel_pair":not any(e["start"]==start and e["target"]==target for e in episodes),
            "neighbors":neighbors,"skills":skills,"result":result}


def trial(state):
    return invention.trial(state, associate=compare)


def summary(state):
    rows = [e for e in invention.init(state)["episodes"] if "association" in e]
    eligible = [e for e in rows if e["association"]["novel_pair"] and e["association"]["skills"]]
    result = {"tasks":len(rows),"novel_transfer_tasks":len(eligible),
              "retrieved_memories":sum(len(e["association"]["neighbors"]) for e in rows),
              "associated_skills_used":sum(any(len(d)>1 for d in e["association"]["result"]["decisions"])
                                           for e in eligible),
              "solved_with_associations":sum(e["association"]["result"]["solved"] for e in rows),
              "recent":copy.deepcopy([{"task":e["id"],"start":e["start"],"target":e["target"],
                                        **e["association"]} for e in rows[-6:]])}
    for name in ("baseline","candidate"):
        both = [e for e in eligible if e[name]["solved"] and e["association"]["result"]["solved"]]
        result["versus_"+name] = {
            "both_solved":len(both),
            "fewer_decisions":sum(len(e["association"]["result"]["decisions"])<len(e[name]["decisions"]) for e in both),
            "more_decisions":sum(len(e["association"]["result"]["decisions"])>len(e[name]["decisions"]) for e in both),
            "fewer_expansions":sum(e["association"]["result"]["expansions"]<e[name]["expansions"] for e in both),
            "more_primitive_steps":sum(len(e["association"]["result"]["path"])>len(e[name]["path"]) for e in both),
            "associated_only_solved":sum(e["association"]["result"]["solved"] and not e[name]["solved"] for e in eligible),
            "reference_only_solved":sum(e[name]["solved"] and not e["association"]["result"]["solved"] for e in eligible)}
    return result


def self_test():
    from unittest.mock import patch
    past = [{"id":1,"start":3,"target":7,"baseline":invention.solve(3,7)},
            {"id":2,"start":5,"target":11,"baseline":invention.solve(5,11)},
            {"id":3,"start":6,"target":13,"baseline":invention.solve(6,13)}]
    neighbors = retrieve(past,5,11)
    assert all(n["episode"]!=2 for n in neighbors)
    assert ["double","inc"] in skills_from(neighbors)
    old = copy.deepcopy(past)
    result = compare(past,4,9)
    assert past == old and result["novel_pair"] and result["result"]["solved"]
    assert invention.replay(4,result["result"]["path"])==9
    state = genesis.fresh()
    state["identity"] = "association-test-v1"
    for _ in range(64):
        e = trial(state)
        a = e["association"]
        assert all(n["episode"] < e["id"] for n in a["neighbors"])
        assert all((n["start"],n["target"])!=(e["start"],e["target"]) for n in a["neighbors"])
    info = summary(state)
    assert info["tasks"]==64 and info["novel_transfer_tasks"]>0
    assert info["associated_skills_used"]>0
    assert not state["observations"] and state["age"]==0
    assert summary(json.loads(json.dumps(state)))==info
    # Previous versions have episodes but no association results.
    legacy = genesis.fresh()
    invention.trial(legacy)
    assert summary(legacy)["tasks"]==0
    trial(legacy)
    assert summary(legacy)["tasks"]==1
    print("PASS: episodic retrieval, novel transfer, provenance, isolation, persistence")
    print(json.dumps({k:v for k,v in info.items() if k!="recent"}))


if __name__=="__main__":
    self_test()
