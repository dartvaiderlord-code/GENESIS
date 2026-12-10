"""GENESIS 2.9: integrated perception, symbolic learning and action.

Two local simulated agents share a finite mathematical environment. The
language is grounded through a fixed curriculum, not a network or command
channel. All possible actions are bounded simulated transitions.
"""
import copy
import json
import random

import dynamic_world as dw
import society
import symbol_language as lang
import genesis
import development
import long_memory
import inquiry_goals
import generalization
import metacognition

TASKS = society.TASKS
BUDGET = society.BUDGET
HISTORY_LIMIT = 6
GOAL_POLICIES = inquiry_goals.POLICIES + (generalization.POLICY, metacognition.POLICY)
POLICIES = ("integrated", "raw", "silent", "development", "transfer") + GOAL_POLICIES


def init(state):
    return state.setdefault("unity",{"introduced_at":state["age"],"steps":0,
        "worlds":0,"active":None,"history":[],"totals":{}})


def state_words(s):
    a,b,p,q=dw.decode(s)
    return [[a,p,0],[b,q,1]]


def encode_transition(s,a,y):
    actor=0 if a.endswith("_a") else 1
    kind=0 if a.startswith("move") else 1
    return state_words(s)+[[actor,kind,2]]+state_words(y)


def decode_transition(refs):
    if not isinstance(refs,list) or len(refs)!=5 or any(
        not isinstance(r,list) or len(r)!=3 or any(type(x) is not int or x not in range(3) for x in r)
        for r in refs):
        return None
    a,b,act,c,d=refs
    if [a[2],b[2],act[2],c[2],d[2]]!=[0,1,2,0,1] or any(
            x[1]>1 for x in (a,b,c,d,act)) or act[0]>1:
        return None
    action=("move" if act[1]==0 else "touch")+("_a" if act[0]==0 else "_b")
    return [dw.encode([a[0],b[0],a[1],b[1]]),action,
            dw.encode([c[0],d[0],c[1],d[1]])]


def transmit(speaker,examples,row):
    # Only tokens cross the communication interface. The receiver gets
    # neither the original transition nor the speaker's dictionary.
    message=[lang.speak(speaker,r) for r in encode_transition(*row)]
    decoded=[lang.interpret(examples,m) for m in message]
    return message,decode_transition(decoded)


def new_world(state):
    n=init(state)["worlds"]+1
    seed=state["identity"]+":unity:"+str(n)
    rng=random.Random(seed+":tasks")
    tasks=[list(x) for x in rng.sample([(s,t) for s in dw.STATES
                                       for t in dw.STATES if s!=t],TASKS)]
    curriculum=[list(r) for r in lang.REFERENTS if sum(r)%3!=0]
    rng.shuffle(curriculum)
    pairs={}
    for policy in POLICIES:
        pair=society.new_pair(tasks)
        pair.update({"grounded":0,"attempted_messages":0,"unresolved_messages":0,
                     "wrong_messages":0,"memory_changes":0,"certain":0,"correct":0,
                     "novel_predictions":0,"planned":0,"probes":0,"sent":0})
        for actor,agent in pair["agents"].items():
            agent["speaker"]=lang.speaker(seed+":"+actor)
            agent["examples"]=[]
            agent["pending"]=[]
        if policy=="transfer":
            archive=init(state).get("skill_archive",{})
            pair["imported_skills"]=sum(long_memory.import_skills(agent,archive.get(actor,[]),n)
                                        for actor,agent in pair["agents"].items())
        if policy in GOAL_POLICIES:
            pair.update({"research_turns":0,"research_resolved":0,"research_gain":0,"research_coverage":0})
        pairs[policy]=pair
    return {"id":n,"seed":seed,"tasks":tasks,"curriculum":curriculum,"pairs":pairs}


def ground(pair,curriculum):
    i=pair["grounded"]
    if i>=len(curriculum):
        return
    r=curriculum[i]
    for sender,receiver in (("A","B"),("B","A")):
        message=lang.speak(pair["agents"][sender]["speaker"],r)
        pair["agents"][receiver]["examples"].append({"message":message,"referent":r[:]})
    pair["grounded"]+=1


def forecast(agent,s,action):
    if action=="wait":
        return s
    options=dw.possible(dw.fit(society.memory(agent),True),s,action)
    return next(iter(options)) if len(options)==1 else None


def tick(pair,tasks,rules,policy,curriculum):
    if pair["task"]>=len(tasks):
        return
    if policy in ("integrated","development","transfer")+GOAL_POLICIES:
        ground(pair,curriculum)
    actor=pair["turn"]
    other=society.ACTORS[1-society.ACTORS.index(actor)]
    agent=pair["agents"][actor]
    partner=pair["agents"][other]
    s=pair["current"]
    target=tasks[pair["task"]][1]
    # The counterfactual removes current received evidence but retains
    # already learned skills and strategy history.
    own_only={"id":actor,"own":agent["own"],"received":[]}
    growth=None
    goal=None
    researching=policy in GOAL_POLICIES and pair["research_turns"]<inquiry_goals.RESEARCH_TURNS
    if researching:
        chooser=inquiry_goals.choose if policy!="goal_fixed" else lambda a,s:inquiry_goals.fixed(a,s,pair["research_turns"])
        solo_action,solo_goal=chooser(own_only,s)
        action,goal=chooser(agent,s)
        reason=goal["reason"]
        solo_reason=solo_goal["reason"]
    elif policy in ("development","transfer"):
        own_only["development"]=development.init(agent)
        solo_action,solo_reason,_=development.select(own_only,s,target,
                        BUDGET-pair["task_actions"],record=False)
        action,reason,growth=development.select(agent,s,target,BUDGET-pair["task_actions"])
    elif policy==metacognition.POLICY:
        own_only["metacognition"]=metacognition.init(agent)
        action,reason=metacognition.choose(agent,s,target)
        solo_action,solo_reason=metacognition.choose(own_only,s,target)
    elif policy==generalization.POLICY:
        action,reason=generalization.choose(agent,s,target)
        solo_action,solo_reason=generalization.choose(own_only,s,target)
    else:
        action,reason=society.choose(agent,s,target)
        solo_action,solo_reason=society.choose(own_only,s,target)
    changed=action!=solo_action
    pair["memory_changes"]+=int(changed)
    abstract=policy==generalization.POLICY and not researching
    pred=(s if action=="wait" else generalization.predict(generalization.fit(society.memory(agent)),s,action)) if abstract else forecast(agent,s,action)
    meta=None
    if policy==metacognition.POLICY and action!="wait":
        candidate,selected,predictions=metacognition.predict(agent,metacognition.fit(agent),s,action)
        meta={"selected":selected,"predictions":predictions}
        if not researching:
            pred=candidate
    novel=not any(r[0]==s and r[1]==action for r in society.memory(agent)) if action!="wait" else False
    # The forecast and provenance are fixed before executing the action.
    frame={"task":pair["task"],"actor":actor,"before":s,"target":target,
           "action":action,"reason":reason,"predicted":pred,
           "own_only_action":solo_action,"own_only_reason":solo_reason,
           "received_evidence":len(agent["received"]),"decision_changed":changed,
           "novel_transition":novel}
    assert action=="wait" or action in society.ACTIONS[actor]
    y=s if action=="wait" else rules[action][s]
    pair["certain"]+=int(pred is not None)
    pair["correct"]+=int(pred is not None and pred==y)
    pair["novel_predictions"]+=int(novel and pred is not None)
    pair["planned"]+=int(reason=="predicted_plan")
    pair["probes"]+=int(reason=="probe")
    if action!="wait":
        row=[s,action,y]
        if not any(r["transition"]==row for r in agent["own"]):
            packet=society.report(actor,row)
            agent["own"].append(packet)
            if policy!="silent":
                agent["pending"].append(row)
    if policy!="silent" and agent["pending"]:
        row=agent["pending"][0]
        pair["attempted_messages"]+=1
        if policy in ("integrated","development","transfer")+GOAL_POLICIES:
            tokens,decoded=transmit(agent["speaker"],partner["examples"],row)
            frame["tokens"]=tokens
            frame["decoded"]=decoded
            if decoded is None:
                pair["unresolved_messages"]+=1
            else:
                # The harness scores interpretation; the receiver itself
                # is never supplied the true row as a decoding hint.
                pair["wrong_messages"]+=int(decoded!=row)
        else:
            decoded=row[:]
        if decoded is not None:
            delivered=society.receive(partner,society.report(actor,decoded))
            pair["messages"]+=int(delivered)
            agent["pending"].pop(0)
            pair["sent"]+=1
    if meta is not None and novel:
        metacognition.account(agent,action,meta["selected"],meta["predictions"],y)
        frame["metacognition"]=meta
    if growth is not None:
        frame["development"]={k:growth[k] for k in ("selected","skill_count","prior_comparisons","primitive_cost","macro_cost","changed","chosen_macro_uses")}
    if researching:
        outcome=inquiry_goals.assess(agent,goal,s,action)
        frame["research_goal"]=goal
        frame["research_outcome"]=outcome
        pair["research_resolved"]+=int(outcome["question_resolved"])
        pair["research_gain"]+=outcome["gain"]
    if abstract:
        frame["representation"]="learned_projection"
    frame["after"]=y
    frame["prediction_correct"]=None if pred is None else pred==y
    pair["trace"].append(frame)
    pair["current"]=y
    pair["actions"]+=1
    pair["turn"]=other
    if researching:
        pair["research_turns"]+=1
        if pair["research_turns"]==inquiry_goals.RESEARCH_TURNS:
            pair["research_coverage"]=sum(inquiry_goals.known(dw.fit(society.memory(m),True))
                                          for m in pair["agents"].values())
            pair["current"]=tasks[0][0]
            pair["turn"]="A"
        return
    pair["task_actions"]+=1
    if y==target or pair["task_actions"]==BUDGET:
        pair["solved"]+=int(y==target)
        pair["task"]+=1
        pair["task_actions"]=0
        pair["turn"]="A"
        if pair["task"]<len(tasks):
            pair["current"]=tasks[pair["task"]][0]


METRICS=("solved","actions","messages","attempted_messages","unresolved_messages",
         "wrong_messages","memory_changes","certain","correct","novel_predictions",
         "planned","probes","grounded")


def step(state):
    inner=init(state)
    if inner["active"] is None:
        inner["active"]=new_world(state)
    w=inner["active"]
    rules=dw.make_world(w["seed"])
    for policy,pair in w["pairs"].items():
        tick(pair,w["tasks"],rules,policy,w["curriculum"])
    inner["steps"]+=1
    if all(p["task"]==TASKS for p in w["pairs"].values()):
        for policy,p in w["pairs"].items():
            total=inner["totals"].setdefault(policy,dict(tasks=0,**{k:0 for k in METRICS}))
            total["tasks"]+=TASKS
            for k in METRICS:
                total[k]+=p[k]
        if "development" in w["pairs"]:
            growth=inner.setdefault("development_totals",{"decisions":0,"macro_selected":0,"changed":0,"learned":0})
            for a in w["pairs"]["development"]["agents"].values():
                q=development.summary(a)
                for k in growth:
                    growth[k]+=q[k]
        if "transfer" in w["pairs"]:
            pair=w["pairs"]["transfer"]
            archive=inner.setdefault("skill_archive",{})
            comparison=inner.setdefault("transfer_totals",{"worlds":0,"imported_skills":0,
                "transfer_solved":0,"fresh_solved":0,"transfer_actions":0,"fresh_actions":0,
                "macro_uses":0,"better_worlds":0,"worse_worlds":0})
            if pair["imported_skills"]:
                reference=w["pairs"]["development"]
                comparison["worlds"]+=1
                comparison["imported_skills"]+=pair["imported_skills"]
                comparison["transfer_solved"]+=pair["solved"]
                comparison["fresh_solved"]+=reference["solved"]
                comparison["transfer_actions"]+=pair["actions"]
                comparison["fresh_actions"]+=reference["actions"]
                comparison["macro_uses"]+=sum(t.get("development",{}).get("chosen_macro_uses",0) for t in pair["trace"])
                a=(pair["solved"],-pair["actions"])
                b=(reference["solved"],-reference["actions"])
                comparison["better_worlds"]+=int(a>b)
                comparison["worse_worlds"]+=int(a<b)
            for actor,agent in pair["agents"].items():
                archive[actor]=long_memory.export_skills(agent,w["id"],archive.get(actor,[]))
        if all(p in w["pairs"] for p in inquiry_goals.POLICIES):
            goals=inner.setdefault("goal_totals",{})
            for policy in GOAL_POLICIES:
                if policy not in w["pairs"]:
                    continue
                pair=w["pairs"][policy]
                total=goals.setdefault(policy,{"worlds":0,"research_turns":0,
                    "questions_resolved":0,"research_gain":0,"coverage_after_research":0,
                    "tasks":0,"solved":0,"task_actions":0})
                total["worlds"]+=1
                total["research_turns"]+=pair["research_turns"]
                total["questions_resolved"]+=pair["research_resolved"]
                total["research_gain"]+=pair["research_gain"]
                total["coverage_after_research"]+=pair["research_coverage"]
                total["tasks"]+=TASKS
                total["solved"]+=pair["solved"]
                total["task_actions"]+=pair["actions"]-pair["research_turns"]
        if metacognition.POLICY in w["pairs"]:
            totals=inner.setdefault("meta_totals",{"selected":{n:0 for n in metacognition.NAMES},
                "switches":0,"disagreements":0,"evaluated":0,"errors":0})
            for a in w["pairs"][metacognition.POLICY]["agents"].values():
                q=metacognition.summary(a)
                for k in ("switches","disagreements","evaluated","errors"):
                    totals[k]+=q[k]
                for n in metacognition.NAMES:
                    totals["selected"][n]+=q["selected"][n]
        inner["history"].append(copy.deepcopy(w))
        del inner["history"][:-HISTORY_LIMIT]
        inner["worlds"]+=1
        inner["active"]=None
    return inner["steps"]


def summary(state):
    inner=init(state)
    w=inner["active"]
    active=None
    if w:
        active={"id":w["id"],"pairs":{}}
        for policy,p in w["pairs"].items():
            active["pairs"][policy]={"task":p["task"],"current":dw.decode(p["current"]),
                "turn":p["turn"],"metrics":{k:p[k] for k in METRICS},
                "agents":{a:{"own":len(m["own"]),"received":len(m["received"]),
                    "pending":len(m["pending"]),"grounding_examples":len(m["examples"])}
                    for a,m in p["agents"].items()},"recent":copy.deepcopy(p["trace"][-4:])}
    return {"introduced_at":inner["introduced_at"],"steps":inner["steps"],
            "worlds":inner["worlds"],"totals":copy.deepcopy(inner["totals"]),"active":active,
            "development_totals":copy.deepcopy(inner.get("development_totals",{})),
            "transfer_totals":copy.deepcopy(inner.get("transfer_totals",{})),
            "goal_totals":copy.deepcopy(inner.get("goal_totals",{})),
            "goal_active":None if not w or "goal_active" not in w["pairs"] else
                {p:{**{k:w["pairs"][p][k] for k in ("research_turns","research_resolved","research_gain","research_coverage")},
                    "recent":copy.deepcopy([t for t in w["pairs"][p]["trace"] if "research_goal" in t][-3:])}
                    for p in GOAL_POLICIES if p in w["pairs"]},
            "meta_totals":copy.deepcopy(inner.get("meta_totals",{})),
            "meta_active":None if not w or metacognition.POLICY not in w["pairs"] else
                {a:metacognition.summary(m) for a,m in w["pairs"][metacognition.POLICY]["agents"].items()},
            "abstraction_active":None if not w or generalization.POLICY not in w["pairs"] else
                {a:generalization.describe(generalization.fit(society.memory(m)))
                 for a,m in w["pairs"][generalization.POLICY]["agents"].items()},
            "skill_archive":copy.deepcopy(inner.get("skill_archive",{})),
            "transfer_active":None if not w or "transfer" not in w["pairs"] else
                {"imported_skills":w["pairs"]["transfer"]["imported_skills"],
                 "agents":{a:development.summary(m) for a,m in w["pairs"]["transfer"]["agents"].items()}},
            "development_active":None if not w or "development" not in w["pairs"] else
                {a:development.summary(m) for a,m in w["pairs"]["development"]["agents"].items()}}


def self_test():
    from unittest.mock import patch
    for s in dw.STATES:
        for a in dw.ACTIONS:
            assert decode_transition(encode_transition(s,a,35-s))==[s,a,35-s]
    speaker=lang.speaker("fixture")
    with patch.object(dw,"make_world",side_effect=AssertionError("Communication read hidden rules")):
        message,decoded=transmit(speaker,[],[0,"move_a",12])
        assert decoded is None and len(message)==5
        examples=[{"message":lang.speak(speaker,r),"referent":list(r)} for r in lang.REFERENTS
                  if sum(r)%3!=0]
        assert transmit(speaker,examples,[0,"move_a",12])[1]==[0,"move_a",12]
    s=genesis.fresh()
    s["identity"]="unity-test-v29"
    for _ in range(5):
        step(s)
    restored=json.loads(json.dumps(s))
    assert step(s)==step(restored) and s==restored
    while init(s)["worlds"]<6:
        step(s)
        assert init(s)["steps"]<=6*(TASKS*BUDGET+inquiry_goals.RESEARCH_TURNS)
    q=summary(s)
    assert q["worlds"]==6
    assert q["totals"]["integrated"]["messages"]>0
    assert q["totals"]["integrated"]["memory_changes"]>0
    assert q["totals"]["silent"]["messages"]==q["totals"]["silent"]["memory_changes"]==0
    assert q["totals"]["integrated"]["wrong_messages"]==0
    assert q["totals"]["development"]["wrong_messages"]==0
    assert q["development_totals"]["learned"]>0
    assert q["totals"]["transfer"]["wrong_messages"]==0
    assert q["transfer_totals"]["worlds"]==5
    assert q["transfer_totals"]["imported_skills"]>0
    assert all(len(rows)<=long_memory.MAX_ARCHIVE for rows in q["skill_archive"].values())
    first=init(s)["history"][0]["pairs"]
    assert first["transfer"]["trace"]==first["development"]["trace"]
    for w in init(s)["history"]:
        for a in w["pairs"]["transfer"]["agents"].values():
            assert all(all(n<w["id"] for n in r.get("source_worlds",[]))
                       for r in development.init(a)["skills"].values())
    assert q["development_totals"]["decisions"]==q["totals"]["development"]["actions"]
    for p,r in q["totals"].items():
        assert r["tasks"]==72 and r["actions"]<=72*BUDGET+(6*inquiry_goals.RESEARCH_TURNS if p in GOAL_POLICIES else 0)
        if p not in (generalization.POLICY,metacognition.POLICY):
            assert r["certain"]==r["correct"]
        else:
            assert 0<=r["correct"]<=r["certain"]<=r["actions"]
    for w in init(s)["history"]:
        rules=dw.make_world(w["seed"])
        for policy,p in w["pairs"].items():
            assert p["messages"]==sum(len(a["received"]) for a in p["agents"].values())
            for a in p["agents"].values():
                for r in a["received"]:
                    assert r in p["agents"][r["sender"]]["own"]
            for t in p["trace"]:
                assert t["after"]==(t["before"] if t["action"]=="wait" else rules[t["action"]][t["before"]])
                if t["decision_changed"]:
                    assert t["received_evidence"]>0
    for p,r in q["goal_totals"].items():
        assert r["worlds"]==6 and r["research_turns"]==6*inquiry_goals.RESEARCH_TURNS
        assert r["tasks"]==72 and r["task_actions"]<=72*BUDGET
        assert r["coverage_after_research"]<=6*2*len(dw.STATES)*len(dw.ACTIONS)
    assert q["goal_totals"]["goal_active"]["questions_resolved"]>0
    assert q["meta_totals"]["evaluated"]>0
    assert sum(q["meta_totals"]["selected"].values())==q["meta_totals"]["evaluated"]
    assert q["totals"][metacognition.POLICY]["wrong_messages"]==0
    assert q["totals"][generalization.POLICY]["wrong_messages"]==0
    assert q["totals"][generalization.POLICY]["novel_predictions"]>0
    for w in init(s)["history"]:
        a=w["pairs"]["goal_active"]["trace"][:inquiry_goals.RESEARCH_TURNS]
        b=w["pairs"][generalization.POLICY]["trace"][:inquiry_goals.RESEARCH_TURNS]
        assert a==b
    for w in init(s)["history"]:
        for p in GOAL_POLICIES:
            pair=w["pairs"][p]
            rows=[t for t in pair["trace"] if "research_goal" in t]
            assert len(rows)==inquiry_goals.RESEARCH_TURNS
            assert all(t["research_outcome"]["gain"]>=0 for t in rows)
            assert all(rows[i]["after"]==rows[i+1]["before"] for i in range(len(rows)-1))
    assert not s["observations"] and s["age"]==0
    assert summary(json.loads(json.dumps(s)))==q
    print("PASS: grounded communication affects planning, matched controls, persistence")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
