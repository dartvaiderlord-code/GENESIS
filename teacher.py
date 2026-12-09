"""GENESIS 0.7: offline dialogue and independently checked teacher claims.

Messages are data, not programs. The teacher cannot authorize actions, modify
the runtime, set goals or introduce observations. All tests are local.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import tempfile

import genesis
import motivation

PROTOCOL = "genesis.teacher.v1"
TEST_PAIRS = 8
MAX_MESSAGE = 16384
QUESTION_INTERVAL = 24


def init(state):
    return state.setdefault("teacher", {"introduced_at": state["age"],
                                        "next_question": 1, "questions": {},
                                        "claims": {}, "vocabulary": {}})


def ask(state):
    inner = init(state)
    goal = motivation.choose(state)
    kind, effect = goal["kind"], goal["effect"]
    cause = genesis.FIELDS[kind][0]
    for q in inner["questions"].values():
        if (q["experiment"], q["effect"]) == (kind, effect):
            if q["status"] == "open" or state["age"] - q["created_at"] < QUESTION_INTERVAL:
                return None
    ident = f"q{inner['next_question']}"
    inner["next_question"] += 1
    question = {"protocol": PROTOCOL, "type": "question", "identity": state["identity"],
                "id": ident, "created_at": state["age"], "experiment": kind,
                "cause": cause, "effect": effect, "reason": goal["reason"],
                "knowledge": motivation.knowledge(state, kind, effect),
                "allowed_relations": list(genesis.RELATIONS), "status": "open"}
    inner["questions"][ident] = question
    return question


def validate(message):
    required = {"protocol", "type", "experiment", "cause", "effect", "relation", "teacher"}
    allowed = required | {"question_id", "identity", "note"}
    if not isinstance(message, dict) or not required <= message.keys() or message.keys() - allowed:
        raise ValueError("Invalid lesson fields")
    if any(not isinstance(v, str) for v in message.values()):
        raise ValueError("Lesson values must be strings")
    if message["protocol"] != PROTOCOL or message["type"] != "claim":
        raise ValueError("Invalid lesson protocol")
    if any(len(v) > (2000 if k == "note" else 128) for k, v in message.items()):
        raise ValueError("Lesson field too long")
    if not message["teacher"].strip():
        raise ValueError("Missing teacher label")
    kind = message["experiment"]
    if (kind not in genesis.FIELDS or message["cause"] != genesis.FIELDS[kind][0]
            or message["effect"] not in genesis.FIELDS[kind][1:]
            or message["relation"] not in genesis.RELATIONS):
        raise ValueError("Unsupported claim")
    if ("identity" in message) != ("question_id" in message):
        raise ValueError("A reply must include both identity and question_id")


def accept(state, message):
    validate(message)
    inner = init(state)
    # Ignore notes and teacher labels for semantic deduplication of claims.
    key = hashlib.sha256(json.dumps([message[k] for k in
        ("experiment", "cause", "effect", "relation")]).encode()).hexdigest()
    q = None
    if "question_id" in message:
        q = inner["questions"].get(message["question_id"])
        if message["identity"] != state["identity"] or q is None:
            raise ValueError("Reply belongs to another question or identity")
        if any(q[k] != message[k] for k in ("experiment", "cause", "effect")):
            raise ValueError("Reply does not match question")
        if q["status"] != "open" and q.get("claim_id") != key:
            raise ValueError("Question already answered")
    if key not in inner["claims"]:
        inner["claims"][key] = {
            "id": key, "message": copy.deepcopy(message), "received_at": state["age"],
            "checks": [], "status": "pending", "last_event": state["age"]}
    if q is not None:
        q["status"] = "answered"
        q["claim_id"] = key
    # A claim is not inserted into the learned rule table. Its evidence is separate.
    return key


def observe(state, event):
    inner = init(state)
    for claim in inner["claims"].values():
        m = claim["message"]
        if event["experiment"] != m["experiment"] or event["id"] <= claim["last_event"]:
            continue
        actual = genesis.compare(event["low"][m["effect"]], event["high"][m["effect"]])
        claim["checks"].append({"event": event["id"], "actual": actual,
                                "matches": actual == m["relation"]})
        claim["last_event"] = event["id"]
        n = len(claim["checks"])
        yes = sum(c["matches"] for c in claim["checks"])
        # Evidence can overturn a previous provisional verdict.
        if n < TEST_PAIRS:
            claim["status"] = "pending"
        elif yes * 8 >= n * 7:
            claim["status"] = "supported"
        elif yes * 8 <= n:
            claim["status"] = "contradicted"
        else:
            claim["status"] = "mixed"


def update_vocabulary(state):
    words = init(state)["vocabulary"]
    for key, rule in sorted(state["rules"].items()):
        yes, no = rule["supports"], rule["contradictions"]
        total = yes + no
        ident = "g-" + hashlib.sha256(key.encode()).hexdigest()[:16]
        reliable = total >= TEST_PAIRS and yes * 8 >= total * 7
        if not reliable and ident not in words:
            continue
        words[ident] = {"symbol": ident, "meaning": {
            k: rule[k] for k in ("experiment", "cause", "effect", "relation")},
            "rule": key, "supports": yes, "contradictions": no,
            "status": "supported" if reliable else "uncertain",
            "introduced_at": words.get(ident, {}).get("introduced_at", state["age"])}


def step(state):
    ask(state)
    event = motivation.step(state)
    observe(state, event)
    update_vocabulary(state)
    return event


def packet(state):
    inner = init(state)
    return {"protocol": PROTOCOL, "type": "teacher_packet", "identity": state["identity"],
            "age": state["age"],
            "questions": [copy.deepcopy(q) for q in inner["questions"].values()
                          if q["status"] == "open"],
            "claims": [{"id": c["id"], "status": c["status"],
                        "message": copy.deepcopy(c["message"]), "checks": len(c["checks"]),
                        "supports": sum(x["matches"] for x in c["checks"]),
                        "recent_evidence": copy.deepcopy(c["checks"][-8:])}
                       for c in inner["claims"].values()],
            "vocabulary": copy.deepcopy(list(inner["vocabulary"].values()))}


def summary(state):
    result = motivation.summary(state)
    p = packet(state)
    result["teacher"] = {"open_questions": len(p["questions"]),
                         "claim_counts": {status: sum(c["status"] == status for c in p["claims"])
                                          for status in ("pending", "supported", "contradicted", "mixed")},
                         "symbols": len(p["vocabulary"]), "packet": p}
    return result


def read_lesson(path):
    with path.open("rb") as f:
        data = f.read(MAX_MESSAGE + 1)
    if len(data) > MAX_MESSAGE:
        raise ValueError("Lesson file too large")
    return json.loads(data.decode("utf-8"))


def self_test():
    state = genesis.fresh()
    q = ask(state)
    assert q and q["status"] == "open" and ask(state) is None
    message = {"protocol": PROTOCOL, "type": "claim", "teacher": "test",
               "experiment": q["experiment"], "cause": q["cause"], "effect": q["effect"],
               "relation": "increases", "identity": state["identity"], "question_id": q["id"]}
    bad = dict(message, identity="another")
    try:
        accept(state, bad)
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong identity accepted")
    assert q["status"] == "open"
    key = accept(state, message)
    assert accept(state, message) == key and len(init(state)["claims"]) == 1
    assert q["status"] == "answered" and not state["rules"]
    c = init(state)["claims"][key]
    assert c["status"] == "pending" and not c["checks"]
    for i in range(1, 9):
        e = {"id": i, "experiment": q["experiment"],
             "low": {q["effect"]: 1}, "high": {q["effect"]: 2}}
        observe(state, e)
        observe(state, e)
    assert len(c["checks"]) == 8 and c["status"] == "supported"
    for i in range(9, 65):
        observe(state, {"id": i, "experiment": q["experiment"],
                        "low": {q["effect"]: 2}, "high": {q["effect"]: 1}})
    assert c["status"] == "contradicted"
    # Real memory allocation checks, with a deliberately false negative control.
    real = genesis.fresh()
    for _ in range(4):
        motivation.step(real)
    lesson = {"protocol": PROTOCOL, "type": "claim", "teacher": "test",
              "experiment": "memory", "cause": "requested_bytes",
              "effect": "buffer_bytes", "relation": "increases"}
    good = accept(real, lesson)
    wrong = accept(real, dict(lesson, relation="decreases"))
    for _ in range(40):
        step(real)
    claims = init(real)["claims"]
    assert claims[good]["status"] == "supported"
    assert claims[wrong]["status"] == "contradicted"
    assert min(x["event"] for x in claims[good]["checks"]) > 4
    assert init(real)["vocabulary"]
    assert real["age"] == 44
    assert len(real["self_model"]["episodes"]) == 44
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "state.json"
        genesis.save(path, real)
        restored = genesis.load(path)
        assert packet(restored) == packet(real)
        step(restored)
        assert restored["age"] == 45
    try:
        accept(real, dict(lesson, command="not allowed"))
    except ValueError:
        pass
    else:
        raise AssertionError("Unexpected action field accepted")
    print("PASS: structured dialogue, fresh evidence, refutation, vocabulary, migration")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--state", type=Path, default=Path("genesis-state.json"))
    parser.add_argument("--lesson", type=Path)
    parser.add_argument("--export", type=Path, help="Export questions and evidence for a human teacher")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not 0 <= args.steps <= 200:
        parser.error("--steps must be in 0..200")
    if args.export and args.export.resolve() == args.state.resolve():
        parser.error("Export must not overwrite state")
    state = genesis.load(args.state)
    init(state)
    if args.lesson:
        accept(state, read_lesson(args.lesson))
        genesis.save(args.state, state)
    for _ in range(args.steps):
        step(state)
        genesis.save(args.state, state)
    if args.export:
        args.export.write_text(json.dumps(packet(state), ensure_ascii=False, indent=2), encoding="utf-8")
    # ASCII-safe JSON on legacy Windows terminals; exported files remain UTF-8.
    print(json.dumps(summary(state), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
