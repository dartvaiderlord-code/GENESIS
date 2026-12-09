"""GENE 2: bounded multivariable symbolic regression over local measurements."""
import copy
import functools
import itertools
import json
import random
from statistics import median_low

import cognition
import gene

OPS = gene.OPS + ("min", "max")
DEPTH = 4
VARIABLES = ("amount", "repetitions")
MIN_TRIALS = 8


def evaluate(t, inputs, depth=0):
    if depth > DEPTH or not isinstance(t, (list, tuple)) or not t:
        raise ValueError("Invalid expression")
    op = t[0]
    if op == "v" and len(t) == 2 and t[1] in VARIABLES:
        v = inputs[t[1]]
        if type(v) is not int:
            raise ValueError("Invalid input")
    elif op == "c" and len(t) == 2 and type(t[1]) is int:
        v = t[1]
    elif op in OPS and len(t) == 3:
        a, b = (evaluate(x, inputs, depth+1) for x in t[1:])
        if op == "add": v = a+b
        elif op == "sub": v = a-b
        elif op == "mul": v = a*b
        elif op == "div": v = a//b if b else 0
        elif op == "min": v = min(a,b)
        else: v = max(a,b)
    else:
        raise ValueError("Unsupported GENE2 operation")
    return max(-gene.LIMIT, min(gene.LIMIT, v))


def size(t):
    return 1 if t[0] in ("v", "c") else 1+size(t[1])+size(t[2])


def paths(t, prefix=()):
    yield prefix
    if t[0] in OPS:
        for i in (1,2):
            yield from paths(t[i], prefix+(i,))


def data(trials, outcome):
    return [(dict(amount=t["amounts"][r["a"]], repetitions=t["repetitions"][r["r"]]),
             r["outcomes"][outcome]) for t in trials for r in t["rows"]]


def loss(t, rows):
    return sum(abs(evaluate(t,x)-y)/max(1,abs(y)) for x,y in rows)/len(rows)


def evolve(trials, outcome, seed=0):
    if len(trials) < MIN_TRIALS:
        return None
    if outcome not in cognition.OUTCOMES:
        raise ValueError("Invalid outcome")
    cut = len(trials)*3//4
    train, validation = data(trials[:cut],outcome), data(trials[cut:],outcome)
    base = ("c", median_low([y for _,y in train]))
    leaves = [("v",v) for v in VARIABLES]
    # Infer constants from training residuals of elementary expressions only.
    primitive = set(leaves)
    for op,a,b in itertools.product(OPS, leaves, leaves):
        primitive.add((op,a,b))
    constants = {0,1,2,base[1]}
    for t in sorted(primitive):
        constants.add(median_low([y-evaluate(t,x) for x,y in train]))
        constants.add(median_low([y//max(1,abs(evaluate(t,x))) for x,y in train]))
    # Include residuals normalized by either input; allows discovery of offsets
    # inside products without specifying an outcome's true formula.
    for t,v in itertools.product(sorted(primitive),VARIABLES):
        constants.add(median_low([(y-evaluate(t,x))//max(1,abs(x[v])) for x,y in train]))
    constants = sorted(c for c in constants if abs(c)<=gene.LIMIT)
    atoms = leaves+[("c",c) for c in constants]
    rng = random.Random(seed)

    @functools.lru_cache(maxsize=20000)
    def rank(t):
        return loss(t,train),size(t),repr(t)

    population = set(atoms)|primitive
    for op,a,b in itertools.product(("add","sub","mul","div"),leaves,atoms):
        population.add((op,a,b))
    elite = sorted(population,key=rank)[:20]
    archive = set(elite)
    # Compose useful expressions with variables and learned constants.
    for t,a,op in itertools.product(elite,leaves,("add","sub","mul","div")):
        population.add((op,t,a))
        population.add((op,a,t))
    elite = sorted(population,key=rank)[:20]
    archive.update(elite)
    for _ in range(12):
        children = set(elite)
        for _ in range(48):
            parent = rng.choice(elite)
            p = rng.choice(list(paths(parent)))
            donor = rng.choice(elite)
            new = (gene.subtree(donor,rng.choice(list(paths(donor))))
                   if rng.random()<.4 else rng.choice(atoms))
            child = gene.replace(parent,p,new)
            if rng.random()<.35:
                child = (rng.choice(OPS),child,rng.choice(atoms))
            try:
                evaluate(child,train[0][0])
            except ValueError:
                continue
            children.add(child)
        elite = sorted(children,key=rank)[:20]
        archive.update(elite)
    winner = min(archive|{base},key=lambda t:(loss(t,validation),size(t),repr(t)))
    return {"program":winner,"baseline":base,"outcome":outcome,
            "train_trials":[t["id"] for t in trials[:cut]],
            "validation_trials":[t["id"] for t in trials[cut:]],
            "validation_error":loss(winner,validation),
            "baseline_validation_error":loss(base,validation),
            "created_trial":trials[-1]["id"],
            "checks":[]}


def init(state):
    return state.setdefault("gene2",{"introduced_at":state["age"],"models":{}})


def forecast(state, amounts, repetitions):
    models=init(state)["models"]
    return {outcome:{"version":m["created_trial"],"rows":[
        {"a":a,"r":r,"value":evaluate(m["program"],dict(amount=amounts[a],repetitions=repetitions[r])),
         "baseline":evaluate(m["baseline"],dict(amount=amounts[a],repetitions=repetitions[r]))}
        for a,r in itertools.product((0,1),repeat=2)]}
        for outcome,m in sorted(models.items())}


def run_trial(state):
    trial=cognition.run_trial(state,forecast=lambda a,r:forecast(state,a,r))
    models=init(state)["models"]
    actual={(r["a"],r["r"]):r["outcomes"] for r in trial["rows"]}
    for outcome,p in trial["forecast"].items():
        m=models[outcome]
        if trial["id"]<=m["created_trial"]:
            raise ValueError("Nonprospective check")
        def err(field):
            return sum(abs(row[field]-actual[row["a"],row["r"]][outcome])/
                       max(1,abs(actual[row["a"],row["r"]][outcome])) for row in p["rows"])/4
        m["checks"].append({"trial":trial["id"],"error":err("value"),"baseline_error":err("baseline")})
    history=cognition.init(state)["trials"]
    if len(history)>=MIN_TRIALS:
        for outcome in cognition.OUTCOMES:
            if outcome not in models:
                models[outcome]=evolve(history[-24:],outcome,state["identity"]+outcome)
    return trial


def summary(state):
    models=init(state)["models"]
    result=[]
    for name,m in sorted(models.items()):
        n=len(m["checks"])
        result.append({"outcome":name,"program":m["program"],"created_trial":m["created_trial"],
                       "future_trials":n,"mean_error":sum(c["error"] for c in m["checks"])/n if n else None,
                       "baseline_error":sum(c["baseline_error"] for c in m["checks"])/n if n else None})
    return {"models":result}


def self_test():
    import genesis
    from unittest.mock import patch
    state=genesis.fresh()
    for _ in range(12):
        run_trial(state)
    models=init(state)["models"]
    assert len(models)==3
    assert all(len(m["checks"])==4 for m in models.values())
    assert all(c["trial"]>m["created_trial"] for m in models.values() for c in m["checks"])
    assert all(not t["forecast"] for t in cognition.init(state)["trials"][:8])
    assert len(cognition.init(state)["trials"][8]["forecast"])==3
    assert state["age"]==0 and not state["observations"]
    before=copy.deepcopy(state)
    with patch.object(cognition,"measure",side_effect=AssertionError("forecast measured reality")):
        forecast(state,[100,200],[1,3])
    assert state==before
    assert evaluate(("mul",("v","amount"),("v","repetitions")),{"amount":7,"repetitions":3})==21
    try:
        evaluate(("shell","x"),{})
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid operation accepted")
    restored=json.loads(json.dumps(state))
    assert json.loads(json.dumps(summary(state)))==summary(restored)
    print("PASS: multivariable GENE, prospective forecasts, bounded operations, persistence")
    print(json.dumps(summary(state),ensure_ascii=True))


if __name__=="__main__":
    self_test()
