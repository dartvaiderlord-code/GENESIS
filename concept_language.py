"""GENESIS 4.3: communicate learned toy concepts as inert symbolic data.

A recipient treats definitions as hypotheses, validates them against its
own current observations, and never inserts inferred examples as facts.
"""
import copy
import hashlib
import json
import random

import dynamic_world as dw
import generalization as gen
import concept_discovery as cd
import episodic_memory as ep
import symbol_language as lang
import society

POLICY="linguistic"
LIMIT=24
MIN_CHECKS=2
TTL=24


def init(agent):
    return agent.setdefault("concept_language",{"lexicon":{},"received":0,"ambiguous":0,
        "rejected":0,"clarifications":0,"used":0,"correct":0,"wrong":0})


def meaning(c):
    return {"action":c["action"],"effect":list(c["effect"]),
            "conditions":sorted([list(t) for t in c["conditions"]])}


def encode(c):
    m=meaning(c)
    action=dw.ACTIONS.index(m["action"])
    return [[action//3,action%3,len(m["conditions"])],
            [*m["effect"][:2],m["effect"][2]],[m["effect"][3],0,0]]+[
            [i//3,i%3,v] for i,v in m["conditions"]]


def decode(rows):
    if not isinstance(rows,list) or not 3<=len(rows)<=5 or any(
        not isinstance(r,list) or len(r)!=3 or any(type(v) is not int or v not in range(3) for v in r)
        for r in rows):
        return None
    h,d,e,*terms=rows
    a=h[0]*3+h[1]
    effect=d+[e[0]]
    if a>=len(dw.ACTIONS) or h[2]!=len(terms) or e[1:]!=[0,0] or any(
        v>=m for v,m in zip(effect,gen.MODULI)):
        return None
    conditions=[[i*3+j,v] for i,j,v in terms]
    if any(i>=len(gen.FEATURES) or v>=(2 if i in (2,3) else 3) for i,v in conditions):
        return None
    if len({i for i,v in conditions})!=len(conditions):
        return None
    return {"action":dw.ACTIONS[a],"effect":effect,"conditions":sorted(conditions)}


def word(speaker,c):
    # The opaque label is local to the speaker's vocabulary. A changed
    # definition receives a different label, rather than silently changing meaning.
    raw=json.dumps(meaning(c),sort_keys=True,separators=(",",":"))
    return "k"+hashlib.sha256(("".join(speaker["pool"])+raw).encode()).hexdigest()[:16]


def offer(speaker,c,brief=False):
    return {"word":word(speaker,c),"definition":None if brief else
            [lang.speak(speaker,r) for r in encode(c)]}


def receive(agent,sender,packet,tick):
    q=init(agent)
    token=packet.get("word")
    if not isinstance(token,str) or len(token)!=17 or token[0]!="k" or any(
        c not in "0123456789abcdef" for c in token[1:]):
        q["rejected"]+=1
        return False
    key=sender+":"+token
    definition=packet.get("definition")
    if definition is None:
        if key not in q["lexicon"]:
            q["clarifications"]+=1
            return False
        return True
    if not isinstance(definition,list) or not 3<=len(definition)<=5 or not all(
        lang.valid_message(m) for m in definition):
        q["rejected"]+=1
        return False
    decoded=decode([lang.interpret(agent["examples"],m) for m in definition])
    if decoded is None:
        q["ambiguous"]+=1
        q["clarifications"]+=1
        return False
    if key in q["lexicon"] and q["lexicon"][key]["meaning"]!=decoded:
        q["rejected"]+=1
        return False
    if key not in q["lexicon"]:
        if len(q["lexicon"])>=LIMIT:
            oldest=min(q["lexicon"],key=lambda k:(q["lexicon"][k]["turn"],k))
            del q["lexicon"][oldest]
        q["received"]+=1
    versions=ep.init(agent)["versions"]
    q["lexicon"][key]={"meaning":decoded,"turn":tick,
        "version":versions[decoded["action"]],"sender":sender}
    return True


def validated(agent,tick):
    q=init(agent)
    memory=ep.init(agent)
    latest={}
    for r in memory["episodes"]:
        if r["source"]==agent["id"] and r["version"]==memory["versions"][r["action"]]:
            latest[(r["action"],r["state"])]=r
    model={a:[] for a in dw.ACTIONS}
    for key,r in q["lexicon"].items():
        c=r["meaning"]
        a=c["action"]
        if tick-r["turn"]>TTL or r["version"]!=memory["versions"][a]:
            continue
        examples=[v for (action,s),v in latest.items() if action==a and cd.matches(c["conditions"],s)]
        if len(examples)<MIN_CHECKS or any(cd.change(v["state"],v["result"])!=tuple(c["effect"]) for v in examples):
            continue
        model[a].append({**c,"id":key,"support":len(examples)})
    return model


def exchange(sender,receiver,tick):
    # A partner can validate claims about its own actions. Announce a
    # discovered definition, subsequently use its shorter opaque name,
    # and resend the definition if the listener requests clarification.
    candidates=[c for a,items in cd.discover(sender).items()
                  if a in society.ACTIONS[receiver["id"]] for c in items]
    if not candidates:
        return None
    history=sender.setdefault("concept_announcements",{})
    c=min(candidates,key=lambda x:(history.get(word(sender["speaker"],x),-1),
                                   word(sender["speaker"],x)))
    token=word(sender["speaker"],c)
    previous=history.get(token)
    packet=offer(sender["speaker"],c,previous is not None and tick-previous<TTL//2)
    accepted=receive(receiver,sender["id"],packet,tick)
    clarified=False
    if not accepted and packet["definition"] is None:
        clarified=True
        packet=offer(sender["speaker"],c)
        accepted=receive(receiver,sender["id"],packet,tick)
    if packet["definition"] is not None:
        history[token]=tick
    while len(history)>LIMIT:
        del history[min(history,key=lambda k:(history[k],k))]
    return {"word":token,"accepted":accepted,"clarified":clarified,
            "definition_sent":packet["definition"] is not None}


def forecast(agent,local,foreign,fitted,s,a):
    p,name,links,ids=cd.forecast(agent,local,fitted,s,a)
    if p is not None:
        return p,name,links,ids,[]
    y,words=cd.predict(foreign,s,a)
    return (y,"foreign_concept",[],[],words) if y is not None else (p,name,links,ids,[])


def account(agent,words,pred,actual):
    if words:
        q=init(agent)
        q["used"]+=1
        q["correct" if pred==actual else "wrong"]+=1


def summary(agent,tick):
    q=init(agent)
    return {**{k:v for k,v in q.items() if k!="lexicon"},
        "words":len(q["lexicon"]),"validated":sum(map(len,validated(agent,tick).values())),
        "recent":copy.deepcopy(list(q["lexicon"].items())[-3:])}


def benchmark():
    totals={p:dict(correct=0,incorrect=0,unknown=0) for p in ("local","raw","concept")}
    sent=0
    valid=0
    symbol_tokens=0
    raw_tokens=0
    example=None
    for i in range(16):
        rules=dw.make_world("concept-language:"+str(i))
        rng=random.Random(i+430)
        sender={"id":"A","speaker":lang.speaker(str(i))}
        receiver={"id":"B","examples":[]}
        for r in lang.REFERENTS:
            receiver["examples"].append({"message":lang.speak(sender["speaker"],r),"referent":list(r)})
            local_rows=[]
        raw_rows=[]
        test=[]
        for a in dw.ACTIONS:
            states=list(dw.STATES)
            rng.shuffle(states)
            for s in states[:16]:
                ep.remember(sender,s,a,rules[a][s],"A",0,None,None,None,False)
            for s in states[16:24]:
                y=rules[a][s]
                local_rows.append([s,a,y])
                ep.remember(receiver,s,a,y,"B",0,None,None,None,False)
            test.extend((s,a) for s in states[24:])
        for a,items in cd.discover(sender).items():
            for c in items:
                packet=offer(sender["speaker"],c)
                assert receive(receiver,"A",packet,0)
                sent+=1
                symbol_tokens+=1+3*len(packet["definition"])
                # Matched message count: one observed transition instead
                # of a concept definition. Raw message uses five triples.
                candidates=[r for r in ep.init(sender)["episodes"] if r["action"]==a
                            and r["state"] not in [s for s,b,y in raw_rows if b==a]]
                r=rng.choice(candidates)
                raw_rows.append([r["state"],a,r["result"]])
                raw_tokens+=15
                if example is None:
                    example={"word":packet["word"],"meaning":meaning(c)}
        model=validated(receiver,0)
        valid+=sum(map(len,model.values()))
        f=gen.fit(local_rows)
        fraw=gen.fit(local_rows+raw_rows)
        for s,a in test:
            p=gen.predict(f,s,a,allow_exact=False)
            options={"local":p,"raw":gen.predict(fraw,s,a,allow_exact=False),
                     "concept":p if p is not None else cd.predict(model,s,a)[0]}
            for method,p in options.items():
                totals[method]["unknown" if p is None else "correct" if p==rules[a][s] else "incorrect"]+=1
    return {"worlds":16,"totals":totals,"definitions_sent":sent,"validated":valid,
            "definition_tokens":symbol_tokens,"raw_tokens":raw_tokens,"example":example}


def self_test():
    from unittest.mock import patch
    speaker=lang.speaker("fixture")
    agent={"id":"B","examples":[{"message":lang.speak(speaker,r),"referent":list(r)} for r in lang.REFERENTS]}
    c={"action":"touch_a","effect":[0,0,1,0],"conditions":[]}
    packet=offer(speaker,c)
    assert not receive(agent,"A",offer(speaker,c,True),0)
    with patch.object(dw,"make_world",side_effect=AssertionError("Listener inspected hidden rules")):
        assert receive(agent,"A",packet,0)
        assert not validated(agent,0)["touch_a"]
        for s in (0,1):
            ep.remember(agent,s,"touch_a",s^2,"B",1,None,None,None,False)
        assert cd.predict(validated(agent,1),10,"touch_a")[0]==8
        assert receive(agent,"A",offer(speaker,c,True),1)
        ep.remember(agent,0,"touch_a",0,"B",2,None,None,None,True)
        assert not validated(agent,2)["touch_a"]
    assert summary(json.loads(json.dumps(agent)),2)==summary(agent,2)
    q=benchmark()
    assert all(sum(r.values())==16*48 for r in q["totals"].values())
    assert q["validated"]>0
    print("PASS: symbolic definitions, clarification, independent validation, revision isolation")
    print(json.dumps(q,indent=2))


if __name__=="__main__":
    self_test()
