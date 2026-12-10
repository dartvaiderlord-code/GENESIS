"""GENESIS 4.0: persistent shared simulated environment.

Two bounded learners retain separate memories, grounded symbol vocabularies,
model preferences and histories across tasks and unannounced rule changes.
No network, host commands, self-modification or automatic external actions.
"""
import copy
import json
import random

import genesis
import dynamic_world as dw
import society
import symbol_language as lang
import unity
import metacognition as meta
import inquiry_goals
import exam
import episodic_memory as episodic
import concept_discovery as concepts
import concept_language as words
import social_learning as teach
import future_simulation as future
import cognitive_priorities as priorities
import behavior_profile as profile

PROFILE_POLICIES=(priorities.POLICY,profile.POLICY)

TEACHING_POLICIES=teach.POLICIES+(future.POLICY,)+PROFILE_POLICIES

POLICIES=("adaptive","retain","silent",episodic.POLICY,concepts.POLICY,words.POLICY)+TEACHING_POLICIES
BLOCK=12
EPOCH=48
HORIZON=144
TRACE_LIMIT=48
METRICS=("turns","research","planned","correct","wrong","unknown","messages",
         "ambiguous","wrong_messages","revisions","goals","achieved")


def init(state):
    return state.setdefault("formation",{"introduced_at":state["age"],"steps":0,
        "world":None})


def counts():
    return {k:0 for k in METRICS}


def new_world(state):
    seed=state["identity"]+":formation"
    rng=random.Random(seed)
    curriculum=[list(r) for r in lang.REFERENTS if sum(r)%3!=0]
    rng.shuffle(curriculum)
    pairs={}
    start=rng.choice(dw.STATES)
    targets=rng.sample(list(dw.STATES),HORIZON//BLOCK)
    for p in POLICIES:
        pair={"current":start,"grounded":0,"agents":{},"metrics":counts(),
              "epochs":[counts() for _ in range(HORIZON//EPOCH)],
              "trace":[],"goal_done":False}
        for actor in society.ACTORS:
            pair["agents"][actor]={"id":actor,"own":[],"received":[],
                "speaker":lang.speaker(seed+":"+actor),"examples":[],
                "last_probe":{},"revisions":0,"recent_revisions":[]}
        pairs[p]=pair
    return {"seed":seed,"start":start,"targets":targets,"curriculum":curriculum,
            "pairs":pairs,"turn":0}


def world_rules(seed,epoch):
    if epoch==0:
        return dw.make_world(seed)
    if epoch==1:
        return exam.shifted(seed)
    return dw.make_world(seed+":third")


def record(agent,s,a,y,source,revise,tick):
    # Observations are separately attributed, and each state/action retains
    # at most one current value. The past remains in the bounded audit log.
    fitted=meta.fit(agent)
    pred,name,options=meta.predict(agent,fitted,s,a)
    prior=[r for r in agent["own"]+agent["received"] if r["transition"][:2]==[s,a]]
    conflict=any(r["transition"][2]!=y for r in prior)
    both_wrong=all(v is not None and v!=y for v in options.values())
    changed=bool(revise and (conflict or both_wrong))
    if changed:
        for key in ("own","received"):
            agent[key]=[r for r in agent[key] if r["transition"][1]!=a]
        meta.init(agent)["history"][a]=[]
        agent["revisions"]+=1
        agent["recent_revisions"].append({"turn":tick,"action":a,"predicted":pred,
                                          "observed":y,"source":source})
        del agent["recent_revisions"][:-8]
    else:
        for key in ("own","received"):
            agent[key]=[r for r in agent[key] if r["transition"][:2]!=[s,a]]
    meta.account(agent,a,name,options,y)
    agent["own" if source==agent["id"] else "received"].append(society.report(source,[s,a,y]))
    return changed


def choose(agent,s,target,research,tick,associative=False,concept_model=None,foreign_model=None):
    if research:
        a,question=inquiry_goals.choose(agent,s)
        if a!="wait":
            return a,"inquiry",question
        # A known world is not necessarily a permanent world. Use a
        # fixed bounded recheck heuristic instead of ceasing observation.
        a=min(society.ACTIONS[agent["id"]],key=lambda x:(
            agent["last_probe"].get(x,-1),x))
        return a,"recheck",{"question":{"state":s,"action":a}}
    if concept_model is not None:
        def predictor(a,f,s,act):
            if foreign_model is not None:
                return words.forecast(a,concept_model,foreign_model,f,s,act)[:3]
            return concepts.forecast(a,concept_model,f,s,act)[:3]
        a,reason=episodic.choose(agent,s,target,predictor)
    else:
        a,reason=(episodic.choose if associative else meta.choose)(agent,s,target)
    return a,reason,None


def tick_pair(pair,policy,w,rules,index):
    epoch=index//EPOCH
    actor=society.ACTORS[index%2]
    other=society.ACTORS[1-index%2]
    agent=pair["agents"][actor]
    partner=pair["agents"][other]
    if policy!="silent":
        unity.ground(pair,w["curriculum"])
    s=pair["current"]
    target=w["targets"][index//BLOCK]
    m=counts()
    m["turns"]=1
    if index%BLOCK==0:
        pair["goal_done"]=False
        m["goals"]=1
    if s==target and not pair["goal_done"]:
        pair["goal_done"]=True
        m["achieved"]=1
    research=pair["goal_done"] or index%6 in (0,1)
    decision=None
    own_before=peer_before=None
    if policy in PROFILE_POLICIES:
        decision=priorities.choose(agent,pair["goal_done"],BLOCK-index%BLOCK)
        research=decision["mode"]!="solve"
        own_before=teach.coverage(agent)
        peer_before=teach.coverage(partner)
    was_done=pair["goal_done"]
    behavior_context=profile.context(was_done,BLOCK-index%BLOCK)
    own_forecast=profile.forecast(agent,"own",behavior_context) if policy in PROFILE_POLICIES else None
    peer_forecast=profile.forecast(partner,"peer",behavior_context) if policy in PROFILE_POLICIES else None
    concept_model=concepts.discover(agent) if policy in (concepts.POLICY,words.POLICY)+TEACHING_POLICIES else None
    foreign_model=words.validated(agent,index) if policy in (words.POLICY,)+TEACHING_POLICIES else None
    action,reason,question=choose(agent,s,target,research,index,policy==episodic.POLICY,concept_model,foreign_model)
    lesson=None
    before_coverage=None
    if decision is not None and decision["mode"]=="recheck":
        action=min(society.ACTIONS[actor],key=lambda a:(agent["last_probe"].get(a,-1),a))
        reason="priority_recheck"
        question={"question":{"state":s,"action":action}}
    if (decision is not None and decision["mode"]=="teach") or (decision is None and policy in TEACHING_POLICIES and index%6 in (0,1)):
        reports=teach.questions(partner,[[s,a] for a in society.ACTIONS[actor]])
        lesson=teach.select(reports,"teaching_fixed" if policy in (future.POLICY,)+PROFILE_POLICIES else policy,index//6)
        action=lesson["action"]
        reason="teaching_probe"
        question=None
        before_coverage=teach.coverage(partner)
    imagined=None
    if policy in (future.POLICY,)+PROFILE_POLICIES and not research:
        def predictor(a,f,s,act):
            return words.forecast(a,concept_model,foreign_model,f,s,act)[0]
        depth=min(future.DEPTH,BLOCK-index%BLOCK)
        baseline=action
        action,imagined=future.imagine(agent,s,target,baseline,predictor,depth=depth)
        if policy==profile.POLICY:
            # Estimate the next public context without reading the partner\x27s policy.
            weights=profile.partner_weights(agent,profile.context(False,BLOCK-index%BLOCK-1))
            if weights is not None:
                before_profile=action
                action,imagined=future.imagine(agent,s,target,baseline,predictor,depth=depth,context_weights=weights)
                agent["profile_uses"]=agent.get("profile_uses",0)+1
                agent["profile_changes"]=agent.get("profile_changes",0)+int(action!=before_profile)
        if action!=imagined["baseline"]:
            reason="imagined_plan"
    assert action in society.ACTIONS[actor]+("wait",)
    m["research"]=int(research)
    m["planned"]=int(reason in ("predicted_plan","imagined_plan"))
    links=[]
    concept_ids=[]
    word_ids=[]
    announcement=None
    if action=="wait":
        pred=s
    elif foreign_model is not None:
        pred,_,links,concept_ids,word_ids=words.forecast(agent,concept_model,foreign_model,meta.fit(agent),s,action)
    elif concept_model is not None:
        pred,_,links,concept_ids=concepts.forecast(agent,concept_model,meta.fit(agent),s,action)
    elif policy==episodic.POLICY:
        pred,_,links=episodic.predict(agent,meta.fit(agent),s,action)
    else:
        pred=meta.predict(agent,meta.fit(agent),s,action)[0]
    y=s if action=="wait" else rules[action][s]
    if imagined is not None:
        future.account(agent,imagined,y)
    future.observe_partner(partner,action)
    if own_forecast is not None:
        profile.observe(agent,"own",behavior_context,action,index,own_forecast)
        profile.observe(partner,"peer",behavior_context,action,index,peer_forecast)
    if action!="wait":
        m["unknown" if pred is None else "correct" if pred==y else "wrong"]=1
        changed=record(agent,s,action,y,actor,policy!="retain",index)
        m["revisions"]+=int(changed)
        episodic.account(agent,links,pred,y)
        concepts.account(agent,concept_ids,pred,y)
        words.account(agent,word_ids,pred,y)
        episodic.remember(agent,s,action,y,actor,index,target,question,pred,changed)
        agent["last_probe"][action]=index
        if policy!="silent":
            tokens,decoded=unity.transmit(agent["speaker"],partner["examples"],[s,action,y])
            if decoded is None:
                m["ambiguous"]=1
            else:
                # The receiver receives only decoded data. Invalid sender
                # action labels are rejected at the protocol boundary.
                m["wrong_messages"]=int(decoded!=[s,action,y])
                if decoded[1] in society.ACTIONS[actor]:
                    m["messages"]=1
                    peer_pred=meta.predict(partner,meta.fit(partner),decoded[0],decoded[1])[0]
                    changed=record(partner,*decoded,actor,policy!="retain",index)
                    m["revisions"]+=int(changed)
                    episodic.remember(partner,*decoded,actor,index,target,None,peer_pred,changed)
                    if lesson is not None:
                        after_coverage=teach.coverage(partner)
                        resolved=meta.predict(partner,meta.fit(partner),s,action)[0] is not None
                        teach.assess(agent,lesson,before_coverage,after_coverage,resolved)
    if policy in (words.POLICY,)+TEACHING_POLICIES and index%6 in (0,1):
        announcement=words.exchange(agent,partner,index)
    if y==target and not pair["goal_done"]:
        pair["goal_done"]=True
        m["achieved"]=1
    if decision is not None:
        distance_before=sum(a!=b for a,b in zip(dw.decode(s),dw.decode(target)))
        distance_after=sum(a!=b for a,b in zip(dw.decode(y),dw.decode(target)))
        progress=0 if was_done else distance_before-distance_after
        feedback={"goal_achieved":not was_done and pair["goal_done"],"progress":progress,
            "own_gain":teach.coverage(agent)-own_before,"peer_gain":teach.coverage(partner)-peer_before,
            "wrong":pred is not None and pred!=y}
        priorities.account(agent,decision,priorities.utility(**feedback),feedback)
    pair["current"]=y
    for k,v in m.items():
        pair["metrics"][k]+=v
        pair["epochs"][epoch][k]+=v
    pair["trace"].append({"turn":index,"actor":actor,"before":s,"action":action,
        "target":target,"after":y,"predicted":pred,"reason":reason,
        "question":question,"recalled_episode_ids":links,"concept_ids":concept_ids,"word_ids":word_ids,"announcement":announcement,"lesson":lesson,"imagined":imagined,"priority":decision,"increments":m})
    del pair["trace"][:-TRACE_LIMIT]


def step(state):
    inner=init(state)
    if inner["world"] is None:
        inner["world"]=new_world(state)
    w=inner["world"]
    index=w["turn"]
    if index>=HORIZON:
        return inner["steps"]
    rules=world_rules(w["seed"],index//EPOCH)
    for p,pair in w["pairs"].items():
        tick_pair(pair,p,w,rules,index)
    w["turn"]+=1
    inner["steps"]+=1
    return inner["steps"]


def summary(state):
    inner=init(state)
    w=inner["world"]
    result={"introduced_at":inner["introduced_at"],"steps":inner["steps"],
            "horizon":HORIZON,"completed":inner["steps"]>=HORIZON,"pairs":{}}
    if w:
        for p,pair in w["pairs"].items():
            result["pairs"][p]={"current":dw.decode(pair["current"]),
                "metrics":copy.deepcopy(pair["metrics"]),"epochs":copy.deepcopy(pair["epochs"]),
                "agents":{a:{"own":len(m["own"]),"received":len(m["received"]),
                    "grounded_examples":len(m["examples"]),"model":meta.summary(m),
                    "recent_revisions":copy.deepcopy(m["recent_revisions"]),"episodic":episodic.summary(m),"concepts":concepts.summary(m),"concept_language":words.summary(m,w["turn"]),"teaching":teach.summary(m),"future":future.summary(m),"priorities":priorities.summary(m),"behavior_profile":profile.summary(m),"profile_uses":m.get("profile_uses",0),"profile_changes":m.get("profile_changes",0)}
                    for a,m in pair["agents"].items()},
                "recent":copy.deepcopy(pair["trace"][-3:])}
    return result


def self_test():
    from unittest.mock import patch
    aggregate={p:counts() for p in POLICIES}
    epoch_totals={p:[counts() for _ in range(3)] for p in POLICIES}
    retrievals={p:dict(retrievals=0,correct=0,wrong=0) for p in POLICIES}
    concept_totals={p:dict(used=0,correct=0,wrong=0,categories=0) for p in POLICIES}
    language_totals={p:dict(received=0,ambiguous=0,rejected=0,clarifications=0,used=0,correct=0,wrong=0,validated=0) for p in POLICIES}
    teaching_totals={p:dict(lessons=0,unknown_before=0,resolved=0,coverage_gain=0) for p in POLICIES}
    future_totals={p:dict(decisions=0,changed=0,checks=0,correct=0,wrong=0,unknown=0) for p in POLICIES}
    priority_totals={m:0 for m in priorities.MODES}
    different_preferences=0
    for i in range(8):
        s=genesis.fresh()
        s["identity"]="formation-test-v40:"+str(i)
        step(s)
        restored=json.loads(json.dumps(s))
        assert step(s)==step(restored) and s==restored
        with patch.object(dw,"make_world",side_effect=AssertionError("Planner inspected hidden rules")):
            assert choose(init(s)["world"]["pairs"]["adaptive"]["agents"]["A"],0,35,True,0)[0] in society.ACTIONS["A"]
        while init(s)["steps"]<HORIZON:
            w=init(s)["world"]
            prior={p:a["current"] for p,a in w["pairs"].items()}
            step(s)
            for p,pair in w["pairs"].items():
                assert pair["trace"][-1]["before"]==prior[p]
                assert pair["trace"][-1]["actor"]==society.ACTORS[(w["turn"]-1)%2]
        q=summary(s)
        assert q["completed"] and step(s)==HORIZON
        for p,r in q["pairs"].items():
            assert r["metrics"]["turns"]==HORIZON
            assert r["metrics"]["goals"]==HORIZON//BLOCK
            assert r["metrics"]["achieved"]<=r["metrics"]["goals"]
            for k,v in r["metrics"].items():
                aggregate[p][k]+=v
                assert v==sum(e[k] for e in r["epochs"])
            for j,e in enumerate(r["epochs"]):
                for k,v in e.items():
                    epoch_totals[p][j][k]+=v
        pa=q["pairs"][priorities.POLICY]["agents"]
        different_preferences+=int(pa["A"]["priorities"]["preferred"]["open"]!=pa["B"]["priorities"]["preferred"]["open"])
        for p,pair in init(s)["world"]["pairs"].items():
            for a,m in pair["agents"].items():
                assert all(x["sender"]==a for x in m["own"])
                assert all(x["sender"]!=a for x in m["received"])
                episode_summary=episodic.summary(m)
                assert episode_summary["episodes"]<=episodic.LIMIT
                assert episode_summary["retrievals"]==episode_summary["correct"]+episode_summary["wrong"]
                for k in retrievals[p]:
                    retrievals[p][k]+=episode_summary[k]
                cs=concepts.summary(m)
                assert cs["used"]==cs["correct"]+cs["wrong"]
                for k in concept_totals[p]:
                    concept_totals[p][k]+=cs[k]
                ls=words.summary(m,HORIZON)
                assert ls["used"]==ls["correct"]+ls["wrong"]
                assert ls["words"]<=words.LIMIT
                for k in language_totals[p]:
                    language_totals[p][k]+=ls[k]
                ts=teach.summary(m)
                assert ts["resolved"]<=ts["unknown_before"]<=ts["lessons"]
                for k in teaching_totals[p]:
                    teaching_totals[p][k]+=ts[k]
                fs=future.summary(m)
                assert fs["checks"]==fs["correct"]+fs["wrong"]+fs["unknown"]
                assert len(fs["recent"])<=future.LIMIT
                for k in future_totals[p]:
                    future_totals[p][k]+=fs[k]
                ps=priorities.summary(m)
                assert ps["decisions"]==sum(v["count"] for r in ps["contexts"].values() for v in r.values())
                if p==priorities.POLICY:
                    assert ps["decisions"]==HORIZON//2
                    for mode in priorities.MODES:
                        priority_totals[mode]+=sum(r[mode]["count"] for r in ps["contexts"].values())
                rows=society.memory(m)
                assert len(rows)==len({(r[0],r[1]) for r in rows})<=144
        assert not s["observations"] and s["age"]==0
        assert summary(json.loads(json.dumps(s)))==q
    assert aggregate["adaptive"]["revisions"]>0
    assert aggregate["retain"]["revisions"]==0
    assert aggregate["silent"]["messages"]==0
    assert all(r["wrong_messages"]==0 for r in aggregate.values())
    print("PASS: persistent shared state, unannounced changes, symbolic experience, bounded session")
    print(json.dumps({"worlds":8,"totals":aggregate,"epochs":epoch_totals,"associative_retrievals":retrievals,"concept_totals":concept_totals,"language_totals":language_totals,"teaching_totals":teaching_totals,"future_totals":future_totals,"priority_totals":priority_totals,"different_preferences":different_preferences},indent=2))


if __name__=="__main__":
    self_test()
