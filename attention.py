"""GENESIS 1.4: bounded shared attention for local research.

Competing evidence is scored by a fixed policy. Attention selects only
existing local research goals, never external actions. It cannot interrupt
an unfinished goal or bypass the existing fairness rule.
"""
import copy
import json

import genesis
import motivation

MEMORY_LIMIT = 4
HISTORY_LIMIT = 128


def init(state):
    return state.setdefault("attention", {"introduced_at": state["age"],
                                         "history": [], "total": 0,
                                         "new_goals": 0, "changed_choices": 0,
                                         "by_domain": {}, "switches": 0})


def signals(state, candidate):
    kind, effect = candidate["kind"], candidate["effect"]
    key = candidate["knowledge"]["relation"]
    episodes = state.get("self_model", {}).get("episodes", [])
    recent = [{"event": e["event"], "error": e["outcomes"][key]["relative_error"]}
              for e in episodes[-16:] if key in e["outcomes"]]
    error = sum(x["error"] for x in recent)/len(recent) if recent else 0
    # Claims are untrusted hypotheses, not instructions. Their contribution is
    # small, only breaks ties within the same epistemic priority class.
    claims = state.get("teacher", {}).get("claims", {})
    pending = sorted(c["id"] for c in claims.values()
                     if c["status"] in ("pending","mixed") and
                     (c["message"]["experiment"],c["message"]["effect"]) == (kind,effect))
    # Factorial memory probes are contextual evidence, not elementary observations.
    changes = sorted(e["id"] for e in state.get("cognition", {}).get("edges", {}).values()
                     if kind == "memory" and effect == "cpu_ns" and
                     e["outcome"] == "cpu_ns" and e["changed"])
    score = candidate["uncertainty"] + min(1.0,error) + .2*bool(pending) + .3*bool(changes)
    return {"kind":kind,"effect":effect,"priority":candidate["priority"],
            "idle_cycles":candidate["idle_cycles"],"score":score,
            "knowledge":copy.deepcopy(candidate["knowledge"]),
            "recent_errors":recent,"pending_claims":pending[:4],
            "changed_relations":changes[:4]}


def prepare(state):
    inner = init(state)
    candidates = motivation.opportunities(state)
    proposals = [signals(state,c) for c in candidates]
    def rank(p):
        return (-int(p["idle_cycles"] >= motivation.FAIRNESS_WINDOW),
                -p["priority"],-p["score"],-p["idle_cycles"],p["kind"],p["effect"])
    proposals.sort(key=rank)
    active = motivation.init(state)["active"]
    reference = min(candidates,key=motivation.rank)
    default = [reference["kind"],reference["effect"]]
    if active is not None:
        goal = active
        reason = "continue_active_goal"
    else:
        selected = proposals[0]
        goal = motivation.choose(state,focus=(selected["kind"],selected["effect"]))
        reason = "attention_selection"
    focus = [goal["kind"],goal["effect"]]
    # Keep the actual active focus in the limited workspace even when a
    # different signal ranks highest. No new goal interrupts an existing one.
    current = next(p for p in proposals if [p["kind"],p["effect"]]==focus)
    workspace = [current]+[p for p in proposals if p is not current]
    prior_tasks = state.get("invention",{}).get("episodes",[])
    context = None
    if prior_tasks:
        last = prior_tasks[-1]
        context = {"source":"abstract_simulation","task":last["id"],
                   "solved":last["candidate"]["solved"],
                   "retrieved_episodes":[n["episode"] for n in
                       last.get("association",{}).get("neighbors",[])]}
    samples = state.get("perception", {}).get("samples", [])
    sensor_context = None
    if samples:
        last_sample = samples[-1]
        sensor_context = {"source":"local_read_only_sensor","sample":last_sample["id"],
                          "cycle":last_sample["cycle"],"changes":copy.deepcopy(last_sample["changes"])}
    return {"before_cycle":state["age"],"goal":goal["id"],"focus":focus,
            "reason":reason,"default_focus":default,
            "workspace":copy.deepcopy(workspace[:MEMORY_LIMIT]),
            "abstract_context":context,"sensor_context":sensor_context}


def account(state, frame, event):
    inner = init(state)
    if event["id"] != frame["before_cycle"]+1 or event["experiment"] != frame["focus"][0]:
        raise ValueError("Attention and measured action diverged")
    history = inner["history"]
    if history and event["id"] <= history[-1]["event"]:
        raise ValueError("Attention event must be fresh")
    entry = copy.deepcopy(frame)
    entry["event"] = event["id"]
    inner["total"] += 1
    kind = frame["focus"][0]
    inner["by_domain"][kind] = inner["by_domain"].get(kind,0)+1
    if frame["reason"] == "attention_selection":
        inner["new_goals"] += 1
        inner["changed_choices"] += int(frame["focus"] != frame["default_focus"])
    if history and history[-1]["focus"] != frame["focus"]:
        inner["switches"] += 1
    history.append(entry)
    del history[:-HISTORY_LIMIT]
    return entry


def step(state):
    import digital_body
    frame = prepare(state)
    event = digital_body.step(state)
    account(state,frame,event)
    return event


def summary(state):
    inner = init(state)
    return {"introduced_at":inner["introduced_at"],"cycles":inner["total"],
            "new_goals":inner["new_goals"],"different_from_previous_policy":inner["changed_choices"],
            "focus_switches":inner["switches"],"by_domain":copy.deepcopy(inner["by_domain"]),
            "latest":copy.deepcopy(inner["history"][-1]) if inner["history"] else None,
            "recent":copy.deepcopy(inner["history"][-4:])}


def self_test():
    s = genesis.fresh()
    # With equal missing-model priorities, a pending local claim supplies
    # a weak tie-breaking signal; it cannot change the action vocabulary.
    import teacher
    claim = {"protocol":teacher.PROTOCOL,"type":"claim","teacher":"fixture",
             "experiment":"compute","cause":"iterations","effect":"wall_ns","relation":"increases"}
    teacher.accept(s,claim)
    f = prepare(s)
    assert f["focus"] == ["compute","wall_ns"]
    assert f["focus"] != f["default_focus"]
    assert len(f["workspace"]) <= MEMORY_LIMIT
    assert prepare(s)["reason"] == "continue_active_goal"
    assert not s["observations"]
    # Complete the selected goal with actual local evidence.
    for _ in range(4):
        e = step(s)
        assert e["experiment"] == "compute"
    assert motivation.init(s)["active"] is None
    for _ in range(28):
        step(s)
    q = summary(s)
    assert q["cycles"] == 32 and sum(q["by_domain"].values()) == 32
    assert set(q["by_domain"]) == set(genesis.FIELDS)
    assert all(len(e["workspace"]) <= MEMORY_LIMIT for e in init(s)["history"])
    assert [e["event"] for e in init(s)["history"]] == list(range(1,33))
    assert summary(json.loads(json.dumps(s))) == json.loads(json.dumps(q))
    # An overdue domain cannot be displaced even by a high-scoring claim.
    f = genesis.fresh()
    f["age"] = 20
    m = motivation.init(f)
    m["introduced_at"] = 0
    m["last_served"] = {"compute":19,"memory":0}
    teacher.accept(f,claim)
    assert prepare(f)["focus"][0] == "memory"
    print("PASS: shared attention, real action binding, goal continuity, fairness, persistence")
    print(json.dumps({k:v for k,v in q.items() if k not in ("latest","recent")}))


if __name__ == "__main__":
    self_test()
