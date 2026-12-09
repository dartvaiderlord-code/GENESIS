"""GENESIS 2.4: persistent active learning in a bounded simulated world.

An individual selects mathematical observations, never host actions.
The held-out evaluator is separate from the learner. All data is simulated.
"""
import copy
import itertools
import json
import random

import genesis

STATES = tuple(range(16))
BUDGET = 8
HISTORY_LIMIT = 24
KINDS = ("affine", "quadratic", "cubic")


def features(s):
    bits = [(s >> b) & 1 for b in range(4)]
    values = [1] + bits + [bits[a]*bits[b] for a,b in itertools.combinations(range(4),2)]
    return sum(v << i for i,v in enumerate(values))


# A coefficient mask denotes a Boolean polynomial, not executable code.
FEATURES = [features(s) for s in STATES]
TABLES = [sum(((mask & f).bit_count() & 1) << s for s,f in enumerate(FEATURES))
          for mask in range(2048)]


def fit(examples, limit):
    candidates = []
    for bit in range(4):
        candidates.append([m for m in range(limit) if all(
            ((TABLES[m] >> s) & 1) == ((y >> bit) & 1) for s,y in examples)])
    return candidates


def models(examples):
    linear = fit(examples,32)
    quadratic = fit(examples,2048)
    return linear,quadratic


def possibilities(candidates,s):
    if not all(candidates):
        return None
    return [{(TABLES[m] >> s) & 1 for m in group} for group in candidates]


def predict(fitted,s):
    for name,candidates in zip(("affine","quadratic"),fitted):
        options=possibilities(candidates,s)
        if options is None:
            continue
        if all(len(x)==1 for x in options):
            return sum(next(iter(x)) << i for i,x in enumerate(options)),name
        return None,name
    return None,"unresolved"


def uncertainty(candidates,s):
    options=possibilities(candidates,s)
    return sum(len(x)>1 for x in options) if options is not None else 0


def choose(available,fitted):
    # Prefer inputs that distinguish surviving explanations. When simple
    # predictions agree, probe remaining uncertainty in the broader class.
    if not available:
        raise ValueError("No unseen calibration input")
    return min(available,key=lambda s:(-uncertainty(fitted[0],s),
                                        -uncertainty(fitted[1],s),s))


def world(kind,seed):
    rng=random.Random(seed)
    masks=[rng.randrange(32) for _ in range(4)]
    if kind=="quadratic":
        masks[rng.randrange(4)] ^= 1 << rng.randrange(5,11)
    rows=[sum(((m & f).bit_count() & 1)<<i for i,m in enumerate(masks)) for f in FEATURES]
    if kind=="cubic":
        bit=rng.randrange(4)
        control=rng.choice([7,11,13,14])
        rows=[y ^ (1<<bit if s&control==control else 0) for s,y in enumerate(rows)]
    return rows


def init(state):
    return state.setdefault("curiosity",{"introduced_at":state["age"],
        "worlds_completed":0,"steps":0,"active":None,"history":[],"totals":{}})


def new_world(state):
    inner=init(state)
    number=inner["worlds_completed"]+1
    seed=state["identity"]+":curiosity:"+str(number)
    order=list(STATES)
    random.Random(seed+":split").shuffle(order)
    return {"id":number,"seed":seed,"kind":KINDS[(number-1)%len(KINDS)],
            "calibration":sorted(order[:12]),"heldout":sorted(order[12:]),
            "agents":{"active":[],"random":[]},"trace":[]}


def probe(available,examples,policy,seed):
    fitted=models(examples)
    selected=choose(available,fitted) if policy=="active" else random.Random(seed).choice(available)
    forecast,family=predict(fitted,selected)
    return selected,forecast,family


def evaluate(examples,heldout,truth):
    fitted=models(examples)
    predictions=[predict(fitted,s)[0] for s in heldout]
    return {"correct":sum(p==y for p,y in zip(predictions,truth) if p is not None),
            "incorrect":sum(p!=y for p,y in zip(predictions,truth) if p is not None),
            "unknown":sum(p is None for p in predictions),"predictions":predictions}


def step(state):
    inner=init(state)
    if inner["active"] is None:
        inner["active"]=new_world(state)
    experiment=inner["active"]
    # The harness reconstructs only this finite simulated world.
    truth=world(experiment["kind"],experiment["seed"])
    index=len(experiment["trace"])+1
    event={"step":index,"cycle":state["age"],"source":"abstract_simulation","probes":{}}
    for policy,examples in experiment["agents"].items():
        available=[s for s in experiment["calibration"] if s not in {e[0] for e in examples}]
        s,pred,family=probe(available,examples,policy,experiment["seed"]+":"+str(index))
        y=truth[s]
        examples.append([s,y])
        event["probes"][policy]={"input":s,"forecast":pred,"observed":y,"family":family,
            "contradiction":pred is not None and pred!=y}
    experiment["trace"].append(event)
    inner["steps"]+=1
    if index==BUDGET:
        heldout=experiment["heldout"]
        # Evaluation happens once, after all training queries are frozen.
        # Scores are reported, never passed back into the query policy.
        results={p:evaluate(examples,heldout,[truth[s] for s in heldout])
                 for p,examples in experiment["agents"].items()}
        completed=copy.deepcopy(experiment)
        completed["results"]=results
        inner["history"].append(completed)
        del inner["history"][:-HISTORY_LIMIT]
        inner["worlds_completed"]+=1
        for p,r in results.items():
            total=inner["totals"].setdefault(experiment["kind"],{}).setdefault(p,
                        {"correct":0,"incorrect":0,"unknown":0})
            for k in total:
                total[k]+=r[k]
        inner["active"]=None
    return event


def summary(state):
    inner=init(state)
    return {"introduced_at":inner["introduced_at"],"steps":inner["steps"],
            "worlds_completed":inner["worlds_completed"],"totals":copy.deepcopy(inner["totals"]),
            "active":copy.deepcopy(inner["active"]),
            "recent":copy.deepcopy(inner["history"][-2:])}


def self_test():
    from unittest.mock import patch
    import sys
    s=genesis.fresh()
    s["identity"]="curiosity-test-v24"
    # The selection mechanism is unable to inspect hidden world outputs.
    with patch.object(sys.modules[__name__],"world",side_effect=AssertionError("Learner inspected world")):
        selected,forecast,family=probe(list(STATES),[],"active","fixture")
        assert selected in STATES and forecast is None
    for _ in range(3):
        step(s)
    restored=json.loads(json.dumps(s))
    assert step(s)==step(restored)
    assert s==restored
    for _ in range(8*12-4):
        step(s)
    q=summary(s)
    assert q["worlds_completed"]==12 and q["steps"]==96
    for e in init(s)["history"]:
        assert not set(e["calibration"])&set(e["heldout"])
        for p,examples in e["agents"].items():
            assert len(examples)==BUDGET and len({x[0] for x in examples})==BUDGET
            assert not {x[0] for x in examples}&set(e["heldout"])
            r=e["results"][p]
            assert sum(r[k] for k in ("correct","incorrect","unknown"))==4
    assert q["totals"]["affine"]["active"]["correct"]>0
    assert s["age"]==0 and not s["observations"]
    assert summary(json.loads(json.dumps(s)))==q
    print("PASS: active inquiry, equal query budget, unseen tests, resume, simulation isolation")
    print(json.dumps({k:v for k,v in q.items() if k not in ("active","recent")},indent=2))


if __name__=="__main__":
    self_test()
