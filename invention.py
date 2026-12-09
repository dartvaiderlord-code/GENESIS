"""GENESIS 1.2: bounded invention and transfer in an abstract planning world.

The world is an integer register, not a host or network. A learned skill is
only a short sequence of fixed arithmetic moves. No executable source code,
external actions, self-modification or resource acquisition is possible.
"""
import copy
from collections import deque
import json
import random

import genesis

MOVES = ("inc", "dec", "double", "half")
MAX_VALUE = 63
MAX_STEPS = 12
MAX_EXPANSIONS = 128
MAX_SKILLS = 6


def init(state):
    return state.setdefault("invention", {"introduced_at": state["age"],
                                         "episodes": [], "skills": {}})


def apply(value, move):
    if move == "inc":
        result = value + 1
    elif move == "dec":
        result = value - 1
    elif move == "double":
        result = value * 2
    elif move == "half":
        result = value // 2 if value % 2 == 0 else -1
    else:
        raise ValueError("Unknown abstract move")
    return result if 0 <= result <= MAX_VALUE else None


def replay(start, path):
    value = start
    for move in path:
        value = apply(value, move)
        if value is None:
            return None
    return value


def solve(start, target, skills=()):
    if any(type(x) is not int or not 0 <= x <= MAX_VALUE for x in (start, target)):
        raise ValueError("Invalid abstract state")
    skills = tuple(tuple(s) for s in skills)
    if len(skills) > MAX_SKILLS or any(not 2 <= len(s) <= 3 or
            any(m not in MOVES for m in s) for s in skills):
        raise ValueError("Invalid skill")
    # Search by number of decisions with a separate primitive-step budget.
    actions = skills + tuple((m,) for m in MOVES)
    queue = deque([(start, (), ())])
    best = {start: 0}
    expansions = 0
    while queue and expansions < MAX_EXPANSIONS:
        value, path, decisions = queue.popleft()
        if value == target:
            return {"solved": True, "path": list(path),
                    "decisions": [list(d) for d in decisions],
                    "expansions": expansions}
        if len(path) > best[value]:
            continue
        expansions += 1
        for action in actions:
            if len(path)+len(action) > MAX_STEPS:
                continue
            new = replay(value, action)
            if new is None or best.get(new, MAX_STEPS+1) <= len(path)+len(action):
                continue
            best[new] = len(path)+len(action)
            queue.append((new, path+action, decisions+(action,)))
    return {"solved": False, "path": [], "decisions": [], "expansions": expansions}


def available(state):
    entries = init(state)["skills"]
    ranked = sorted((s for s in entries.values() if s["examples"] >= 2),
                    key=lambda s: (-s["examples"], -len(s["moves"]), s["moves"]))
    return [s["moves"][:] for s in ranked[:MAX_SKILLS]]


def learn(state, path, number):
    skills = init(state)["skills"]
    # Each sequence counts at most once per solved task.
    sequences = {tuple(path[i:i+n]) for n in (2,3) for i in range(len(path)-n+1)}
    for seq in sorted(sequences):
        key = ",".join(seq)
        if key not in skills:
            skills[key] = {"moves": list(seq), "examples": 0, "discovered_at": number}
        skills[key]["examples"] += 1


def assess(episodes, start, target, skills):
    """Empirical forecast of own task success from earlier comparable tasks."""
    distance = abs(start-target)
    band = 0 if distance <= 8 else 1 if distance <= 24 else 2
    mode = bool(skills)
    peers = []
    for e in episodes:
        d = abs(e["start"]-e["target"])
        b = 0 if d <= 8 else 1 if d <= 24 else 2
        if b == band and bool(e["skills_before"]) == mode:
            peers.append(e)
    successes = sum(e["candidate"]["solved"] for e in peers)
    # Laplace-smoothed frequency, not a trained neural parameter.
    return {"distance_band": band, "skills_available": mode,
            "prior_tasks": len(peers), "prior_successes": successes,
            "probability": (successes+1)/(len(peers)+2)}


def trial(state, associate=None, select_strategy=None, assess_strategy=None, task=None):
    inner = init(state)
    number = len(inner["episodes"])+1
    if task is None:
        rng = random.Random(state["identity"]+":abstract-task:"+str(number))
        start = rng.randrange(MAX_VALUE+1)
        target = rng.randrange(MAX_VALUE)
        if target >= start:
            target += 1
    else:
        if not isinstance(task, (tuple,list)) or len(task) != 2 or any(
                type(x) is not int or not 0 <= x <= MAX_VALUE for x in task):
            raise ValueError("Invalid training task")
        start, target = task
        if start == target:
            raise ValueError("Training task must require a transformation")
    # Freeze all skills BEFORE seeing the solution to this task.
    skills = available(state)
    assessment = assess(inner["episodes"], start, target, skills)
    selection = select_strategy(inner["episodes"], start, target, skills) if select_strategy else None
    associated = associate(inner["episodes"], start, target) if associate else None
    baseline = solve(start, target)
    candidate = solve(start, target, skills)
    for result in (baseline, candidate):
        if result["solved"]:
            assert replay(start, result["path"]) == target
            assert len(result["path"]) <= MAX_STEPS
    # A shorter decision sequence can still have more primitive moves.
    # Retain both results; do not claim a CPU speedup from decision counts.
    episode = {"id": number, "after_cycle": state["age"], "source": "abstract_simulation",
               "start": start, "target": target, "skills_before": copy.deepcopy(skills),
               "baseline": baseline, "candidate": candidate, "assessment": assessment,
               "forecast_error": (assessment["probability"]-int(candidate["solved"]))**2}
    if associated is not None:
        episode["association"] = associated
    if selection is not None:
        if assess_strategy is None:
            raise ValueError("Missing strategy assessment")
        episode["reflection"] = assess_strategy(episode, selection)
    inner["episodes"].append(episode)
    learning_result = episode["reflection"]["selected_result"] if selection is not None else baseline
    if learning_result["solved"]:
        learn(state, learning_result["path"], number)
    return episode


def summary(state):
    inner = init(state)
    episodes = inner["episodes"]
    transfer = [e for e in episodes if e["skills_before"]]
    both = [e for e in transfer if e["baseline"]["solved"] and e["candidate"]["solved"]]
    def used(e):
        return any(len(d)>1 for d in e["candidate"]["decisions"])
    assessed = [e for e in episodes if "assessment" in e]
    return {"introduced_at": inner["introduced_at"], "simulated_tasks": len(episodes),
            "self_assessment_count": len(assessed),
            "mean_brier_error": sum(e["forecast_error"] for e in assessed)/len(assessed) if assessed else None,
            "solved": sum(e["candidate"]["solved"] for e in episodes),
            "skills_discovered": len(inner["skills"]), "available_skills": available(state),
            "transfer_tasks": len(transfer), "skills_used": sum(used(e) for e in transfer),
            "fewer_decisions": sum(len(e["candidate"]["decisions"])<len(e["baseline"]["decisions"]) for e in both),
            "longer_primitive_paths": sum(len(e["candidate"]["path"])>len(e["baseline"]["path"]) for e in both),
            "fewer_expansions": sum(e["candidate"]["expansions"]<e["baseline"]["expansions"] for e in both),
            "recent_tasks": copy.deepcopy(episodes[-8:])}


def self_test():
    assert replay(3,["double","inc"])==7
    assert replay(63,["inc"]) is None
    assert replay(3,["half"]) is None
    a=solve(3,7)
    b=solve(3,7,[["double","inc"]])
    assert a["solved"] and b["solved"]
    assert len(b["decisions"])==1 and len(b["path"])==2
    assert len(a["decisions"])==2
    try:
        solve(3,7,[["shell","inc"]])
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid skill accepted")
    s=genesis.fresh()
    for _ in range(64):
        before=available(s)
        e=trial(s)
        assert e["skills_before"]==before
        assert e["source"]=="abstract_simulation"
        assert e["assessment"] == assess(init(s)["episodes"][:-1],e["start"],e["target"],before)
        assert 0 <= e["forecast_error"] <= 1
    result=summary(s)
    assert result["simulated_tasks"]==64
    assert result["solved"]>0 and result["skills_discovered"]>0
    assert result["transfer_tasks"]>0
    assert s["age"]==0 and not s["observations"]
    assert summary(json.loads(json.dumps(s)))==result
    print("PASS: abstract invention, verified plans, frozen skills, transfer, persistence")
    print(json.dumps({k:v for k,v in result.items() if k!="recent_tasks"}))


if __name__=="__main__":
    self_test()
