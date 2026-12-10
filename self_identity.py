"""GENESIS 1.8: evidence-linked functional self model.

Identity is a stored identifier, not consciousness or proof of physical
continuity. All actions remain in the existing bounded local laboratory.
"""
import copy
import hashlib
import json

import genesis

HISTORY_LIMIT = 64


def init(state):
    return state.setdefault("self_identity", {"introduced_at":state["age"],
        "identity":state["identity"], "frames":[], "continuity":[],
        "checks":0,"matches":0,"last_checkpoint":None})


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=True,
                                     separators=(",",":")).encode("utf-8")).hexdigest()


def checkpoint(state):
    # Fingerprint actual elementary experience, not a reconstruction.
    return {"identity":state["identity"],"age":state["age"],
            "observations":len(state["observations"]),
            "experience_digest":digest(state["observations"])}


def start_session(state,session):
    inner=init(state)
    previous=inner["last_checkpoint"]
    current=checkpoint(state)
    status="first_recorded_session" if previous is None else (
        "matching_checkpoint" if previous==current else "unverified_change")
    if inner["identity"]!=state["identity"]:
        status="identity_changed"
    entry={"session":session,"status":status,"previous":copy.deepcopy(previous),
           "current":current}
    inner["continuity"].append(entry)
    del inner["continuity"][:-HISTORY_LIMIT]
    return entry


def seal(state):
    inner=init(state)
    inner["last_checkpoint"]=checkpoint(state)


def predict(state):
    """Describe the next elementary cycle before executing it."""
    active=state.get("motivation",{}).get("active")
    return {"identity":state["identity"],"next_cycle":state["age"]+1,
            "next_observation_count":len(state["observations"])+1,
            "known_active_goal":active["id"] if active else None,
            "expected_domain":active["kind"] if active else None,
            "source":"prospective_self_prediction"}


def account(state,forecast,event):
    inner=init(state)
    episodes=state.get("self_model",{}).get("episodes",[])
    ep=episodes[-1] if episodes else None
    attention=state.get("attention",{}).get("history",[])
    frame=attention[-1] if attention else None
    checks={
        "identity_unchanged":forecast["identity"]==state["identity"],
        "cycle_advanced":forecast["next_cycle"]==state["age"]==event["id"],
        "observation_added":forecast["next_observation_count"]==len(state["observations"]),
        "own_action_link":bool(ep and ep["identity"]==state["identity"]
                              and ep["event"]==event["id"]
                              and ep["action"]["experiment"]==event["experiment"]),
        "attention_action_link":bool(frame and frame["event"]==event["id"]
                                    and frame["focus"][0]==event["experiment"])}
    if forecast["expected_domain"] is not None:
        checks["active_goal_continued"]=forecast["expected_domain"]==event["experiment"]
        checks["active_goal_identity"]=bool(frame and frame["goal"]==forecast["known_active_goal"])
    if inner["frames"] and event["id"]<=inner["frames"][-1]["event"]:
        raise ValueError("Self observation must be fresh")
    entry={"event":event["id"],"forecast":copy.deepcopy(forecast),"checks":checks}
    inner["frames"].append(entry)
    del inner["frames"][:-HISTORY_LIMIT]
    inner["checks"]+=len(checks)
    inner["matches"]+=sum(checks.values())
    return entry


def sources(state):
    # Separate evidence classes even when numeric values happen to agree.
    own=state.get("self_model",{}).get("episodes",[])
    samples=state.get("perception",{}).get("samples",[])
    tasks=state.get("invention",{}).get("episodes",[])
    imagined=state.get("imagination",{}).get("episodes",[])
    peer=state.get("peers",{})
    return {
        "own_measured_actions":{"count":len(own),"last_event":own[-1]["event"] if own else None},
        "local_passive_readings":{"count":state.get("perception",{}).get("total",0),
                                  "last_sample":samples[-1]["id"] if samples else None,
                                  "causal_origin":"not_established"},
        "abstract_simulations":{"count":len(tasks)},
        "integrated_simulation":{"steps":state.get("unity",{}).get("steps",0),
                                 "completed_worlds":state.get("unity",{}).get("worlds",0),
                                 "source":"abstract_simulation",
                                 "not_elementary_observations":True},
        "imagined_plans":{"count":len(imagined),"not_all_executed":True},
        "external_claims":{"count":len(peer.get("claims",{})),
                           "sender_labels":sorted(peer.get("senders",{})),
                           "sender_identity_verified":False},
        "imported_device_reports":{"count":len(state.get("digital_body",{}).get("reports",{})),
                                   "available_for_execution":False}}


def knowledge(state):
    known=[]
    uncertain=[]
    models=state.get("models",{})
    for kind,fields in sorted(genesis.FIELDS.items()):
        for effect in fields[1:]:
            key=":".join((kind,fields[0],effect))
            m=models.get(key)
            p=m.get("prospective",{}) if m else {}
            n=p.get("events",0)
            item={"relation":key,"future_pairs":n}
            if n>=8 and p["loss_sum"]<p["baseline_loss_sum"]:
                known.append(item)
            else:
                item["reason"]="no_model" if not m else "insufficient_evidence" if n<8 else "not_better_than_baseline"
                uncertain.append(item)
    return {"models_with_provisional_evidence":known,"unresolved_models":uncertain}


def summary(state):
    inner=init(state)
    body=state.get("digital_body",{})
    life=state.get("life",{})
    active=state.get("motivation",{}).get("active")
    return {"identity":state["identity"],"cycle":state["age"],
            "introduced_at":inner["introduced_at"],
            "sources":sources(state),"knowledge":knowledge(state),
            "local_body":copy.deepcopy(body.get("local")),
            "local_context":body.get("context_id"),
            "session_count":len(life.get("sessions",[])),
            "active_goal":None if not active else {k:active[k] for k in ("id","kind","effect","reason")},
            "checks":inner["checks"],"matches":inner["matches"],
            "recent_frames":copy.deepcopy(inner["frames"][-4:]),
            "recent_continuity":copy.deepcopy(inner["continuity"][-4:]),
            "limitations":["stored_identity_not_proof_of_subjective_continuity",
                           "local_measurements_only","no_remote_execution"]}


def self_test():
    import attention
    import invention
    import peers
    import perception
    from pathlib import Path
    import tempfile
    a,b=genesis.fresh(),genesis.fresh()
    assert start_session(a,"one")["status"]=="first_recorded_session"
    for _ in range(8):
        f=predict(a)
        e=attention.step(a)
        assert all(account(a,f,e)["checks"].values())
    seal(a)
    restored=json.loads(json.dumps(a))
    assert start_session(restored,"two")["status"]=="matching_checkpoint"
    altered=copy.deepcopy(restored)
    altered["observations"][0]["time"]+=1
    assert start_session(altered,"altered")["status"]=="unverified_change"
    altered=copy.deepcopy(restored)
    altered["identity"]=b["identity"]
    assert start_session(altered,"other")["status"]=="identity_changed"
    count=len(restored["observations"])
    invention.trial(restored)
    with tempfile.TemporaryDirectory() as d:
        perception.sample(restored,Path(d),"two")
    peers.receive(restored,{"protocol":peers.PROTOCOL,"sender":b["identity"],"claims":[
        {"experiment":"memory","cause":"requested_bytes","effect":"buffer_bytes","relation":"increases"}]})
    q=summary(restored)
    assert q["sources"]["own_measured_actions"]["count"]==8
    assert q["sources"]["abstract_simulations"]["count"]==1
    assert q["sources"]["local_passive_readings"]["count"]==1
    assert q["sources"]["external_claims"]["count"]==1
    assert len(restored["observations"])==count
    assert q["matches"]==q["checks"] and q["checks"]>0
    assert summary(json.loads(json.dumps(restored)))==q
    print("PASS: self-model provenance, prospective consistency, checkpoint continuity, independent identities")
    print(json.dumps({"checks":q["checks"],"matches":q["matches"]}))


if __name__=="__main__":
    self_test()
