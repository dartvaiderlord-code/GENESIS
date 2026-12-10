"""GENESIS 3.1: bounded cross-world memory of simulated planning skills.

Only action sequences are retained. Old world transitions, language
bindings and strategy scores are never imported as evidence in a new world.
Every reuse is checked against the current model by development.search.
"""
import copy
import development
import society

MAX_ARCHIVE=24


def export_skills(agent,world,previous=()):
    if type(world) is not int or world<1:
        raise ValueError("Invalid source world")
    records={}
    for row in previous:
        records[(row["actor"],tuple(row["actions"]))]=copy.deepcopy(row)
    for row in development.available(agent):
        # Imported frequency is a prior, not evidence from this world.
        if row.get("source_worlds") and row["examples"]<=2:
            continue
        key=(row["actor"],tuple(row["actions"]))
        record=records.setdefault(key,{"actor":row["actor"],"actions":row["actions"][:],
            "source_worlds":[],"last_world":world})
        if world not in record["source_worlds"]:
            record["source_worlds"].append(world)
            record["source_worlds"]=record["source_worlds"][-8:]
        record["last_world"]=world
    return sorted(records.values(),key=lambda r:(-len(r["source_worlds"]),-r["last_world"],
                   -len(r["actions"]),r["actor"],r["actions"]))[:MAX_ARCHIVE]


def import_skills(agent,archive,world):
    inner=development.init(agent)
    if agent["own"] or agent["received"] or inner["skills"] or inner["comparisons"]:
        raise ValueError("Transfer requires a fresh world learner")
    if len(archive)>MAX_ARCHIVE:
        raise ValueError("Archive exceeds limit")
    for row in archive:
        actor=row["actor"]
        actions=row["actions"]
        sources=row["source_worlds"]
        if actor not in society.ACTORS or not 2<=len(actions)<=4 or not sources or len(sources)>8 or any(
                type(n) is not int or not 1<=n<world for n in sources):
            raise ValueError("Invalid skill provenance")
        turn=actor
        for action in actions:
            if action not in society.ACTIONS[turn]+("wait",):
                raise ValueError("Invalid simulated skill")
            turn=society.ACTORS[1-society.ACTORS.index(turn)]
        key=actor+":"+",".join(actions)
        inner["skills"][key]={"actor":actor,"actions":actions[:],"examples":2,
            "source":"previous_world_model_based_plans","source_worlds":sources[:]}
    return len(inner["skills"])


def compare(agent,start,target,budget,archive):
    """Same-state ablation: remove imported skills but keep current evidence.
    This measures an immediate choice difference, not a causal effect of
    memory on all earlier experience.
    """
    control=copy.deepcopy(agent)
    inner=development.init(control)
    imported={(r["actor"],tuple(r["actions"])) for r in archive}
    for key,row in list(inner["skills"].items()):
        if (row["actor"],tuple(row["actions"])) in imported and row["examples"]<=2:
            del inner["skills"][key]
    return development.select(control,start,target,budget,record=False)[0]


def self_test():
    import json
    import dynamic_world as dw
    a={"id":"A","own":[],"received":[]}
    for _ in range(2):
        development.learn(a,["move_a","touch_b","touch_a"])
    archive=export_skills(a,1)
    b={"id":"A","own":[],"received":[]}
    assert import_skills(b,archive,2)>0
    assert b["own"]==b["received"]==b["development"]["comparisons"]==[]
    assert all(r["source_worlds"]==[1] for r in b["development"]["skills"].values())
    # No imported skill can turn an unknown transition into a certain one.
    fitted=dw.fit(society.memory(b),True)
    assert development.advance(fitted,0,"A",["move_a","touch_b"]) is None
    assert export_skills(a,1,archive)==archive
    assert export_skills(a,2,archive)[0]["source_worlds"]==[1,2]
    restored=json.loads(json.dumps(b))
    assert development.summary(restored)==development.summary(b)
    print("PASS: cross-world skill provenance, no old transition evidence, bounded archive")


if __name__=="__main__":
    self_test()
