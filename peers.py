"""GENESIS 1.6: owner-mediated exchange of independently testable hypotheses.

Messages contain data only. No network, automatic peer discovery, code,
commands, state synchronization, or authority to act on another device.
Sender identifiers and reported evidence are unverified labels.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import uuid

import genesis
import teacher

PROTOCOL = "genesis.peer.v1"
MAX_BYTES = 16384
MAX_CLAIMS = 12
MAX_PEERS = 16


def init(state):
    return state.setdefault("peers", {"introduced_at":state["age"],
                                      "senders":{},"claims":{}})


def identifier(value):
    try:
        return isinstance(value,str) and str(uuid.UUID(value))==value
    except ValueError:
        return False


def export_packet(state):
    claims=[]
    for _,r in sorted(state["rules"].items()):
        yes,no=r["supports"],r["contradictions"]
        if yes+no>=8 and yes*8>=7*(yes+no):
            claims.append({k:r[k] for k in ("experiment","cause","effect","relation")})
    return {"protocol":PROTOCOL,"sender":state["identity"],"claims":claims[:MAX_CLAIMS]}


def validate(packet):
    if not isinstance(packet,dict) or set(packet)!={"protocol","sender","claims"}:
        raise ValueError("Invalid peer packet")
    if packet["protocol"]!=PROTOCOL or not identifier(packet["sender"]):
        raise ValueError("Invalid peer protocol or identity")
    claims=packet["claims"]
    if not isinstance(claims,list) or len(claims)>MAX_CLAIMS:
        raise ValueError("Invalid claim list")
    for c in claims:
        if not isinstance(c,dict) or set(c)!={"experiment","cause","effect","relation"}:
            raise ValueError("Invalid peer claim")
        teacher.validate(dict(c,protocol=teacher.PROTOCOL,type="claim",teacher="peer"))
    return packet


def claim_key(c):
    return hashlib.sha256(json.dumps([c[k] for k in
        ("experiment","cause","effect","relation")]).encode()).hexdigest()


def receive(state,packet):
    validate(packet)
    sender=packet["sender"]
    if sender==state["identity"]:
        raise ValueError("Cannot import own packet as another individual")
    p=init(state)
    if sender not in p["senders"] and len(p["senders"])>=MAX_PEERS:
        raise ValueError("Peer inventory limit")
    p["senders"].setdefault(sender,{"first_received":state["age"]})
    added=0
    for c in packet["claims"]:
        key=claim_key(c)
        if key not in p["claims"]:
            p["claims"][key]={"claim":copy.deepcopy(c),"sources":[],
                              "received_at":state["age"],"last_event":state["age"],
                              "checks":0,"supports":0,"status":"pending"}
            added+=1
        entry=p["claims"][key]
        if sender not in entry["sources"]:
            entry["sources"].append(sender)
    return added


def observe(state,event):
    for entry in init(state)["claims"].values():
        c=entry["claim"]
        if event["experiment"]!=c["experiment"] or event["id"]<=entry["last_event"]:
            continue
        actual=genesis.compare(event["low"][c["effect"]],event["high"][c["effect"]])
        entry["checks"]+=1
        entry["supports"]+=int(actual==c["relation"])
        entry["last_event"]=event["id"]
        n,y=entry["checks"],entry["supports"]
        entry["status"]=("pending" if n<8 else "supported" if 8*y>=7*n
                         else "contradicted" if 8*y<=n else "mixed")


def summary(state):
    p=init(state)
    return {"known_sender_labels":len(p["senders"]),"claims":len(p["claims"]),
            "verdicts":{s:sum(c["status"]==s for c in p["claims"].values())
                        for s in ("pending","supported","contradicted","mixed")},
            "entries":copy.deepcopy(list(p["claims"].values()))}


def read_packet(path):
    with path.open("rb") as f:
        data=f.read(MAX_BYTES+1)
    if len(data)>MAX_BYTES:
        raise ValueError("Peer packet exceeds size limit")
    return validate(json.loads(data.decode("utf-8")))


def self_test():
    a,b=genesis.fresh(),genesis.fresh()
    for _ in range(10):
        genesis.experiment(a,"memory")
    packet=export_packet(a)
    assert packet["claims"]
    old=copy.deepcopy(b)
    assert receive(b,packet)>0
    assert b["observations"]==old["observations"] and b["rules"]==old["rules"]
    assert receive(b,packet)==0
    wrong={"experiment":"memory","cause":"requested_bytes","effect":"buffer_bytes","relation":"decreases"}
    receive(b,dict(packet,claims=[wrong]))
    for _ in range(10):
        event=genesis.experiment(b,"memory")
        observe(b,event)
        observe(b,event)
    claims=init(b)["claims"]
    assert claims[claim_key(wrong)]["status"]=="contradicted"
    good=dict(wrong,relation="increases")
    assert claims[claim_key(good)]["status"]=="supported"
    assert claims[claim_key(good)]["checks"]==10
    assert receive(a,export_packet(b))>0
    assert a["identity"]!=b["identity"]
    for bad in (dict(packet,sender=b["identity"]),dict(packet,command="invalid"),
                dict(packet,claims=[dict(good,code="invalid")])):
        try:
            receive(b,bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid packet accepted")
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"packet.json"
        path.write_text(json.dumps(packet),encoding="utf-8")
        assert read_packet(path)==packet
    assert summary(json.loads(json.dumps(b)))==summary(b)
    print("PASS: bidirectional peer exchange, independent evidence, rejection, deduplication")
    print(json.dumps(summary(b)["verdicts"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state",type=Path,default=Path("genesis-state.json"))
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--export",type=Path)
    group.add_argument("--import-packet",type=Path)
    group.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return
    from life import session_lock
    path=args.state.resolve()
    packet_path=(args.export or args.import_packet).resolve()
    if packet_path in (path,path.with_name(path.name+".tmp"),path.with_name(path.name+".lock")):
        parser.error("Packet must not overlap state files")
    with session_lock(path):
        if not path.is_file():
            parser.error("Run GENESIS first to create its individual state")
        state=genesis.load(path)
        if args.export:
            packet_path.write_text(json.dumps(export_packet(state),ensure_ascii=True,indent=2),encoding="utf-8")
        else:
            receive(state,read_packet(packet_path))
            genesis.save(path,state)
        print(json.dumps(summary(state),ensure_ascii=True,indent=2))


if __name__=="__main__":
    main()
