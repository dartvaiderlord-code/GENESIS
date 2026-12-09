"""GENESIS 2.3: evidence-limited revision of abstract world models.

The experiment learns one four-bit mathematical mapping from examples.
It cannot generate executable code, act on the host or modify itself.
"""
import copy
import json
import random

import alien_lab
import genesis

STATES = tuple(range(16))
HISTORY_LIMIT = 32
OBSERVATION_LIMIT = 8
FAMILIES = ("original", "affine", "table")


def parity(x):
    return x.bit_count() & 1


def affine_candidates(examples):
    # Fit each output bit independently to a constant plus an XOR of
    # input bits. Each coefficient mask is an inert mathematical value.
    return [[mask for mask in range(32) if all(
        parity(mask & (s | 16)) == ((y >> bit) & 1)
        for s, y in examples.items())] for bit in range(4)]


def affine_predict(candidates, state):
    if not all(candidates):
        return None
    bits = [{parity(mask & (state | 16)) for mask in masks}
            for masks in candidates]
    if any(len(values) != 1 for values in bits):
        return None
    return sum(next(iter(values)) << bit for bit, values in enumerate(bits))


class Model:
    def __init__(self, mode="adaptive"):
        if mode not in ("adaptive", "original", "affine", "table"):
            raise ValueError("Invalid experiment mode")
        self.mode = mode
        self.examples = {}
        self.family = "original" if mode == "adaptive" else mode
        self.original = alien_lab.HYPOTHESES[:]
        self.affine = affine_candidates({})
        self.revisions = []

    def learn(self, state, observed):
        if type(state) is not int or state not in STATES or type(observed) is not int or observed not in STATES:
            raise ValueError("Invalid abstract observation")
        if state in self.examples:
            raise ValueError("Duplicate calibration state")
        self.examples[state] = observed
        self.original = [t for t in self.original if t[state] == observed]
        self.affine = affine_candidates(self.examples)
        if self.mode == "adaptive":
            old = self.family
            if old == "original" and not self.original:
                self.family = "affine" if all(self.affine) else "table"
            elif old == "affine" and not all(self.affine):
                self.family = "table"
            if old != self.family:
                self.revisions.append({"after_examples":len(self.examples),
                    "from":old,"to":self.family,
                    "reason":"no_consistent_model","counterexample":[state,observed]})

    def predict(self, state):
        if state in self.examples:
            return self.examples[state]
        if self.family == "original":
            values = {t[state] for t in self.original}
            return next(iter(values)) if len(values) == 1 else None
        if self.family == "affine":
            return affine_predict(self.affine,state)
        return None


def make_world(kind, rng):
    # Only the test harness sees the complete mapping.
    if kind == "original":
        return list(rng.choice(alien_lab.HYPOTHESES))
    if kind == "affine":
        shift = rng.randrange(1,4)
        mask = rng.randrange(16)
        return [(((s << shift) | (s >> (4-shift))) & 15) ^ mask for s in STATES]
    if kind == "nonlinear":
        # A bijection outside the affine family: flip a bit conditionally
        # on two independent bits, then apply a fixed XOR translation.
        mask = rng.randrange(16)
        return [(s ^ (1 if s & 6 == 6 else 0)) ^ mask for s in STATES]
    raise ValueError("Unknown simulated world")


def experiment(kind, seed):
    rng = random.Random(seed)
    world = make_world(kind,rng)
    order = list(STATES)
    rng.shuffle(order)
    calibration,heldout = order[:OBSERVATION_LIMIT],order[OBSERVATION_LIMIT:]
    models = {mode:Model(mode) for mode in ("adaptive","original","affine","table")}
    # Give every model exactly the same observations; freeze predictions
    # before accessing held-out outputs. No re-fitting on test states.
    for s in calibration:
        for model in models.values():
            model.learn(s,world[s])
    predictions = {mode:[model.predict(s) for s in heldout] for mode,model in models.items()}
    truth = [world[s] for s in heldout]
    results = {}
    for mode,model in models.items():
        pred = predictions[mode]
        results[mode] = {"family":model.family,
            "correct":sum(p == y for p,y in zip(pred,truth) if p is not None),
            "incorrect":sum(p != y for p,y in zip(pred,truth) if p is not None),
            "unknown":sum(p is None for p in pred),
            "predictions":pred,"revisions":copy.deepcopy(model.revisions)}
    return {"world":kind,"seed":seed,"calibration":[[s,world[s]] for s in calibration],
            "heldout_states":heldout,"heldout_truth":truth,"results":results,
            "source":"abstract_simulation"}


def init(state):
    return state.setdefault("model_revision",{"introduced_at":state["age"],
        "total":0,"episodes":[],"counts":{}})


def trial(state):
    inner=init(state)
    number=inner["total"]+1
    kind=("original","affine","nonlinear")[(number-1)%3]
    seed=state["identity"]+":revision:"+str(number)
    entry=experiment(kind,seed)
    entry["id"]=number
    entry["cycle"]=state["age"]
    inner["total"]=number
    inner["episodes"].append(entry)
    del inner["episodes"][:-HISTORY_LIMIT]
    for mode,r in entry["results"].items():
        c=inner["counts"].setdefault(kind,{}).setdefault(mode,
            {"correct":0,"incorrect":0,"unknown":0,"revisions":0})
        for key in ("correct","incorrect","unknown"):
            c[key]+=r[key]
        c["revisions"]+=len(r["revisions"])
    return entry


def summary(state):
    inner=init(state)
    return {"introduced_at":inner["introduced_at"],"trials":inner["total"],
            "counts":copy.deepcopy(inner["counts"]),
            "recent":copy.deepcopy(inner["episodes"][-3:])}


def self_test():
    # A rotation is not one of the old toggle hypotheses.
    model=Model()
    for s in (0,1,2,4,8):
        model.learn(s,((s<<1)|(s>>3))&15)
    assert model.family=="affine"
    assert model.predict(13)==11
    # A nonlinear rule breaks both original and affine families.
    model=Model()
    for s in range(8):
        model.learn(s,s^(1 if s&6==6 else 0))
    assert model.family=="table"
    assert model.predict(9) is None
    state=genesis.fresh()
    state["identity"]="revision-test-v23"
    for _ in range(24):
        e=trial(state)
        assert not {p[0] for p in e["calibration"]}&set(e["heldout_states"])
        for r in e["results"].values():
            assert r["correct"]+r["incorrect"]+r["unknown"]==8
    q=summary(state)
    assert q["trials"]==24
    assert q["counts"]["affine"]["adaptive"]["correct"]>q["counts"]["affine"]["original"]["correct"]
    assert q["counts"]["nonlinear"]["adaptive"]["unknown"]>0
    assert state["age"]==0 and not state["observations"]
    assert summary(json.loads(json.dumps(state)))==q
    print("PASS: new model family, explicit unknown, held-out tests, isolation, persistence")
    print(json.dumps({k:v for k,v in q.items() if k!="recent"},indent=2))


if __name__=="__main__":
    self_test()
