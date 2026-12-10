"""GENESIS 2.8: grounded symbolic communication in a finite toy world.

Two learners invent local token labels and infer each other's lexicon from
demonstrations. Compositional grammar and grounding protocol are predefined.
Messages are inert tokens, not executable instructions or external actions.
"""
import copy
import itertools
import json
import random

import genesis

REFERENTS = tuple(itertools.product(range(3),repeat=3))
ACTORS = ("A","B")
HISTORY_LIMIT = 12


def init(state):
    return state.setdefault("language",{"introduced_at":state["age"],
        "worlds":0,"steps":0,"active":None,"history":[],"totals":{}})


def speaker(seed):
    rng=random.Random(seed)
    order=list(range(3))
    rng.shuffle(order)
    pool=["g"+format(x,"04x") for x in rng.sample(range(65536),9)]
    return {"order":order,"pool":pool,"words":{}}


def speak(agent,referent,learn=True):
    message=[]
    for field in agent["order"]:
        key=str(field)+":"+str(referent[field])
        if key not in agent["words"]:
            if not learn:
                raise ValueError("Unknown lexical primitive")
            agent["words"][key]=agent["pool"][len(agent["words"])]
        message.append(agent["words"][key])
    return message


def valid_message(message):
    return isinstance(message,list) and len(message)==3 and all(
        isinstance(t,str) and len(t)==5 and t[0]=="g" and
        all(c in "0123456789abcdef" for c in t[1:]) for t in message) and len(set(message))==3


def bindings(examples):
    # Infer a slot-to-feature permutation and one-to-one token meanings.
    # No access to sender vocabulary or hidden referent at prediction time.
    models=[]
    for order in itertools.permutations(range(3)):
        maps=[{}, {}, {}]
        consistent=True
        for e in examples:
            for slot,token in enumerate(e["message"]):
                value=e["referent"][order[slot]]
                m=maps[slot]
                if (token in m and m[token]!=value) or (token not in m and value in m.values()):
                    consistent=False
                    break
                m[token]=value
            if not consistent:
                break
        if consistent:
            models.append((order,maps))
    return models


def interpret(examples,message):
    if not valid_message(message):
        raise ValueError("Invalid symbolic message")
    possibilities=set()
    for order,maps in bindings(examples):
        for r in REFERENTS:
            if all((t in m and m[t]==r[order[i]]) or
                   (t not in m and r[order[i]] not in m.values())
                   for i,(t,m) in enumerate(zip(message,maps))):
                possibilities.add(r)
    return list(next(iter(possibilities))) if len(possibilities)==1 else None


def memorize(examples,message):
    values={tuple(e["referent"]) for e in examples if e["message"]==message}
    return list(next(iter(values))) if len(values)==1 else None


def new_world(state):
    n=init(state)["worlds"]+1
    seed=state["identity"]+":language:"+str(n)
    rng=random.Random(seed)
    residue=rng.randrange(3)
    train=[list(r) for r in REFERENTS if sum(r)%3!=residue]
    test=[list(r) for r in REFERENTS if sum(r)%3==residue]
    rng.shuffle(train)
    rng.shuffle(test)
    return {"id":n,"train":train,"test":test,
        "agents":{p:{"speaker":speaker(seed+":"+p),"examples":[]} for p in ACTORS},
        "index":0,"trace":[],"test_rows":[]}


def step(state):
    inner=init(state)
    if inner["active"] is None:
        inner["active"]=new_world(state)
    w=inner["active"]
    index=w["index"]
    training=index<len(w["train"])
    r=w["train"][index] if training else w["test"][index-len(w["train"])]
    event={"index":index,"cycle":state["age"],"phase":"grounding" if training else "test",
           "source":"abstract_simulation","dialogues":[]}
    # Each agent has its own vocabulary and receives only demonstrations
    # from its partner. Both directions use the same referent curriculum.
    for sender,receiver in (("A","B"),("B","A")):
        message=speak(w["agents"][sender]["speaker"],r,learn=training)
        examples=w["agents"][receiver]["examples"]
        prediction=interpret(examples,message)
        baseline=memorize(examples,message)
        entry={"sender":sender,"receiver":receiver,"message":message,
               "prediction":prediction,"whole_message_baseline":baseline,
               "referent":r[:],"clarification":training and prediction!=r}
        if training:
            # Grounding feedback is provided by the test environment.
            examples.append({"message":message[:],"referent":r[:]})
            entry["after_feedback"]=interpret(examples,message)
        else:
            w["test_rows"].append(copy.deepcopy(entry))
        event["dialogues"].append(entry)
    w["trace"].append(event)
    w["index"]+=1
    inner["steps"]+=1
    if w["index"]==len(w["train"])+len(w["test"]):
        results={}
        for policy,key in (("compositional","prediction"),("memorize","whole_message_baseline")):
            rows=w["test_rows"]
            result={"correct":sum(e[key]==e["referent"] for e in rows),
                    "incorrect":sum(e[key] is not None and e[key]!=e["referent"] for e in rows),
                    "unknown":sum(e[key] is None for e in rows)}
            results[policy]=result
            totals=inner["totals"].setdefault(policy,{"correct":0,"incorrect":0,"unknown":0})
            for k,v in result.items():
                totals[k]+=v
        w["results"]=results
        inner["history"].append(copy.deepcopy(w))
        del inner["history"][:-HISTORY_LIMIT]
        inner["worlds"]+=1
        inner["active"]=None
    return event


def summary(state):
    inner=init(state)
    w=inner["active"]
    return {"introduced_at":inner["introduced_at"],"steps":inner["steps"],
        "worlds":inner["worlds"],"totals":copy.deepcopy(inner["totals"]),
        "active":None if w is None else {"id":w["id"],"index":w["index"],
            "words":{a:copy.deepcopy(v["speaker"]["words"]) for a,v in w["agents"].items()},
            "received_examples":{a:len(v["examples"]) for a,v in w["agents"].items()},
            "recent":copy.deepcopy(w["trace"][-3:])},
        "recent_completed":copy.deepcopy([{"id":h["id"],"results":h["results"],
            "clarifications":sum(d["clarification"] for e in h["trace"] for d in e["dialogues"]),
            "example":h["test_rows"][0]} for h in inner["history"][-2:]])}


def self_test():
    from unittest.mock import patch
    import sys
    s=genesis.fresh()
    s["identity"]="language-test-v28"
    assert interpret([],["g0001","g0002","g0003"]) is None
    with patch.object(sys.modules[__name__],"speak",side_effect=AssertionError("Listener inspected speaker")):
        assert interpret([{"message":["g0001","g0002","g0003"],"referent":[0,1,2]}],
                         ["g0001","g0002","g0003"])==[0,1,2]
    for _ in range(5):
        step(s)
    restored=json.loads(json.dumps(s))
    assert step(s)==step(restored) and s==restored
    while init(s)["worlds"]<8:
        step(s)
    q=summary(s)
    assert q["steps"]==216
    assert q["totals"]["compositional"]=={"correct":144,"incorrect":0,"unknown":0}
    assert q["totals"]["memorize"]=={"correct":0,"incorrect":0,"unknown":144}
    for w in init(s)["history"]:
        assert not {tuple(x) for x in w["train"]}&{tuple(x) for x in w["test"]}
        for a in w["agents"].values():
            assert len(a["examples"])==18 and len(a["speaker"]["words"])==9
        assert all(d["after_feedback"]==d["referent"] for e in w["trace"]
                   if e["phase"]=="grounding" for d in e["dialogues"])
        for d in w["test_rows"]:
            assert d["message"] not in [e["message"] for e in w["agents"][d["receiver"]]["examples"]]
    assert not s["observations"] and s["age"]==0
    assert summary(json.loads(json.dumps(s)))==q
    print("PASS: private lexicons, grounding, unseen combinations, no test feedback, persistence")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
