"""GENESIS 1.9: reproducible two-individual cooperative benchmark.

The benchmark runs only in an abstract integer register. All exchanged
skills are bounded lists of known arithmetic moves, not executable code.
It does not load or modify an existing individual, use a network, or
perform any action on another computer.
"""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import random

import association
import genesis
import invention
import reflection

PROTOCOL = "genesis.abstract-skills.v1"
MAX_SYMBOLS = invention.MAX_SKILLS


def symbol(moves):
    return "skill-"+hashlib.sha256(",".join(moves).encode("ascii")).hexdigest()[:16]


def export_skills(state):
    return {"protocol":PROTOCOL,"sender":state["identity"],
            "symbols":[{"symbol":symbol(m),"moves":m[:]} for m in invention.available(state)]}


def read_skills(packet, recipient):
    if (not isinstance(packet,dict) or set(packet)!={"protocol","sender","symbols"}
            or packet["protocol"]!=PROTOCOL or not isinstance(packet["sender"],str)
            or packet["sender"]==recipient or not isinstance(packet["symbols"],list)
            or len(packet["symbols"])>MAX_SYMBOLS):
        raise ValueError("Invalid skill packet")
    seen=set()
    out=[]
    for item in packet["symbols"]:
        if not isinstance(item,dict) or set(item)!={"symbol","moves"}:
            raise ValueError("Invalid skill symbol")
        moves=item["moves"]
        if (not isinstance(moves,list) or not 2<=len(moves)<=3 or
                any(not isinstance(m,str) or m not in invention.MOVES for m in moves)):
            raise ValueError("Invalid abstract skill")
        ident=symbol(moves)
        if item["symbol"]!=ident or ident in seen:
            raise ValueError("Invalid or repeated symbol")
        seen.add(ident)
        out.append(moves[:])
    return out


def pool(own,other):
    # Equal contribution opportunity, identical limit to solo search.
    skills=[]
    for i in range(max(len(own),len(other))):
        for source in (own,other):
            if i<len(source) and source[i] not in skills:
                skills.append(source[i][:])
                if len(skills)==invention.MAX_SKILLS:
                    return skills
    return skills


def verify(start,target,result):
    if result["solved"]:
        assert len(result["path"])<=invention.MAX_STEPS
        assert invention.replay(start,result["path"])==target
        assert [m for d in result["decisions"] for m in d]==result["path"]
    return result


def independent(state,start,target):
    own=invention.available(state)
    past=invention.init(state)["episodes"]
    choice=reflection.select(past,start,target,own)
    if choice["strategy"]=="association":
        result=association.compare(past,start,target)["result"]
    else:
        result=invention.solve(start,target,own if choice["strategy"]=="candidate" else ())
    return verify(start,target,result)


def cooperate(a,b,start,target):
    # A predeclared division of work. No hindsight selection of midpoint.
    middle=(start+target)//2
    first=independent(a,start,middle)
    second=independent(b,middle,target)
    path=first["path"]+second["path"]
    decisions=first["decisions"]+second["decisions"]
    expansions=first["expansions"]+second["expansions"]
    solved=first["solved"] and second["solved"] and len(path)<=invention.MAX_STEPS
    # Charge both searches, even if the combined plan fails.
    return verify(start,target,{"solved":solved,"path":path if solved else [],
                   "decisions":decisions if solved else [],"expansions":expansions})


def stats(rows):
    n=len(rows)
    return {"tasks":n,"solved":sum(r["solved"] for r in rows),
            "mean_cost":sum(reflection.cost(r) for r in rows)/n,
            "total_expansions":sum(r["expansions"] for r in rows)}


def run(seed=190,train_count=48,test_count=64):
    if type(seed) is not int or not 8<=train_count<=96 or not 2<=test_count<=128 or test_count%2:
        raise ValueError("Invalid benchmark size")
    rng=random.Random(seed)
    up=[(x,y) for x in range(64) for y in range(x+1,64)]
    down=[(y,x) for x,y in up]
    rng.shuffle(up)
    rng.shuffle(down)
    a,b=genesis.fresh(),genesis.fresh()
    # Deterministic independent test identities, not real persistent individuals.
    a["identity"]="benchmark-A-"+str(seed)
    b["identity"]="benchmark-B-"+str(seed)
    for i in range(train_count):
        reflection.trial(a,task=up[i])
        reflection.trial(b,task=down[i])
    tasks=up[train_count:train_count+test_count//2]+down[train_count:train_count+test_count//2]
    rng.shuffle(tasks)
    trained={(e["start"],e["target"]) for s in (a,b) for e in invention.init(s)["episodes"]}
    assert len(set(tasks))==test_count and not trained.intersection(tasks)
    own_a,own_b=invention.available(a),invention.available(b)
    received_a=read_skills(export_skills(b),a["identity"])
    received_b=read_skills(export_skills(a),b["identity"])
    shared_a=pool(own_a,received_a)
    shared_b=pool(own_b,received_b)
    frozen=copy.deepcopy((a,b))
    rows={name:[] for name in ("no_skills","a_own","b_own","a_shared","b_shared",
                                "a_reflective","b_reflective","cooperative")}
    for start,target in tasks:
        for name,skills in (("no_skills",()),("a_own",own_a),("b_own",own_b),
                            ("a_shared",shared_a),("b_shared",shared_b)):
            rows[name].append(verify(start,target,invention.solve(start,target,skills)))
        rows["a_reflective"].append(independent(a,start,target))
        rows["b_reflective"].append(independent(b,start,target))
        rows["cooperative"].append(cooperate(a,b,start,target))
    assert (a,b)==frozen
    def transfer(shared,own):
        pairs=list(zip(rows[shared],rows[own]))
        return {"better":sum(reflection.cost(x)<reflection.cost(y) for x,y in pairs),
                "worse":sum(reflection.cost(x)>reflection.cost(y) for x,y in pairs),
                "equal":sum(reflection.cost(x)==reflection.cost(y) for x,y in pairs)}
    team=rows["cooperative"]
    independent_best=[min(reflection.cost(x),reflection.cost(y)) for x,y in
                      zip(rows["a_reflective"],rows["b_reflective"])]
    return {"version":"1.9","seed":seed,"training_per_individual":train_count,
            "training_contexts":{"A":"increasing","B":"decreasing"},
            "unseen_tasks":len(tasks),"all_results_verified":True,
            "vocabulary":{"A":export_skills(a)["symbols"],"B":export_skills(b)["symbols"],
                          "shared_symbols":len(set(map(symbol,own_a))&set(map(symbol,own_b)))},
            "strategies":{name:stats(results) for name,results in rows.items()},
            "transfer":{"A":transfer("a_shared","a_own"),"B":transfer("b_shared","b_own")},
            "cooperation_vs_best_independent":{"better":sum(reflection.cost(x)<y for x,y in zip(team,independent_best)),
                "worse":sum(reflection.cost(x)>y for x,y in zip(team,independent_best)),
                "equal":sum(reflection.cost(x)==y for x,y in zip(team,independent_best))},
            "notes":["unseen integer pairs, same arithmetic environment",
                     "conditional search cost, not CPU time",
                     "cooperation uses two bounded searches; not equal total search budget",
                     "no learning on evaluation tasks, no external actions"]}


def self_test():
    sample={"protocol":PROTOCOL,"sender":"A","symbols":[{"symbol":symbol(["inc","double"]),
                                                         "moves":["inc","double"]}]}
    assert read_skills(sample,"B")==[["inc","double"]]
    for bad in (dict(sample,sender="B"),dict(sample,command="invalid"),
                dict(sample,symbols=[{"symbol":"invalid","moves":["inc","exec"]}])):
        try:
            read_skills(bad,"B")
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid skill packet accepted")
    result=run()
    assert result==run()
    assert result["unseen_tasks"]==64
    for s in result["strategies"].values():
        assert s["tasks"]==64 and 0<=s["solved"]<=64
    for group in list(result["transfer"].values())+[result["cooperation_vs_best_independent"]]:
        assert sum(group.values())==64
    print("PASS: disjoint curricula, held-out tasks, bounded skill exchange, cooperation, reproducibility")
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--seed",type=int,default=190)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=self_test() if args.self_test else run(seed=args.seed)
    data=json.dumps(result,ensure_ascii=True,indent=2)
    if args.output:
        # Never overwrite an existing individual or other user file.
        with args.output.open("x",encoding="utf-8") as f:
            f.write(data+"\n")
    print(data)


if __name__=="__main__":
    main()
