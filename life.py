"""GENESIS 0.9: explicitly started, bounded local research sessions.

No service installation, automatic startup, networking or remote execution.
The operator can stop a session; all completed cycles are checkpointed.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import tempfile
import threading
import time
import uuid

import cognition
import gene2
import invention
import association
import attention
import reflection
import individuality
import peers
import perception
import self_identity
import concepts
import concept_induction
import model_revision
import curiosity
import object_world
import dynamic_world
import society
import symbol_language
import unity
import experience_profiles
import partner_model
import concept_hierarchy
import functional_self
import exam
import formation
import emergence
import generation_exam
import reason_core
import representation
import digital_body
import genesis
import teacher

MAX_CYCLES = 10000
MAX_SECONDS = 3600
MAX_STATE_BYTES = 32 * 1024 * 1024
REFLECTION_INTERVAL = 8


def init(state):
    return state.setdefault("life", {"introduced_at": state["age"],
                                     "sessions": [], "reflections": []})


@contextmanager
def session_lock(path):
    lock = path.with_name(path.name + ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise RuntimeError("State is locked by another session; inspect before removing lock") from exc
    try:
        os.write(fd, str(os.getpid()).encode("ascii"))
        yield
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


def reflect(state):
    """Summarize real evidence without generating new observations."""
    life = init(state)
    recent = state["observations"][-REFLECTION_INTERVAL:]
    models = state.get("models", {})
    assessment = {}
    for key, model in sorted(models.items()):
        p = model["prospective"]
        n = p["events"]
        assessment[key] = {"version": model["created_at"], "pairs": n,
                           "mean_error": p["loss_sum"]/n if n else None,
                           "baseline_error": p["baseline_loss_sum"]/n if n else None}
    entry = {"at_cycle": state["age"],
             "observation_ids": [e["id"] for e in recent],
             "counts": {kind: sum(e["experiment"] == kind for e in recent)
                        for kind in genesis.FIELDS},
             "models": assessment,
             "questions_open": sum(q["status"] == "open" for q in
                                   state.get("teacher", {}).get("questions", {}).values())}
    life["reflections"].append(entry)
    return entry


def begin(state):
    life = init(state)
    for old in life["sessions"]:
        if old["status"] == "running":
            old["status"] = "interrupted"
            old["ended_at_cycle"] = old["checkpoint_cycle"]
            old["ended_at"] = None
    session = {"id": str(uuid.uuid4()), "started_at": time.time(),
               "started_at_cycle": state["age"], "checkpoint_cycle": state["age"],
               "status": "running", "cpu_seconds": 0.0, "wall_seconds": 0.0}
    life["sessions"].append(session)
    return session


def summary(state):
    result = digital_body.summary(state)
    result["cognition"] = cognition.summary(state)
    result["gene2"] = gene2.summary(state)
    result["invention"] = invention.summary(state)
    result["association"] = association.summary(state)
    result["attention"] = attention.summary(state)
    result["reflection"] = reflection.summary(state)
    result["individuality"] = individuality.summary(state)
    result["peers"] = peers.summary(state)
    result["perception"] = perception.summary(state)
    result["self_identity"] = self_identity.summary(state)
    result["concepts2"] = concepts.summary(state)
    result["induced_concepts"] = concept_induction.summary(state)
    result["model_revision"] = model_revision.summary(state)
    result["curiosity"] = curiosity.summary(state)
    result["object_world"] = object_world.summary(state)
    result["dynamic_world"] = dynamic_world.summary(state)
    result["society"] = society.summary(state)
    result["language"] = symbol_language.summary(state)
    result["unity"] = unity.summary(state)
    result["experience_profiles"] = experience_profiles.summary(state)
    result["partner_model"] = partner_model.summary(state)
    result["concept_hierarchy"] = concept_hierarchy.summary(state)
    result["functional_self"] = functional_self.summary(state)
    result["exam"] = exam.summary(state)
    result["formation"] = formation.summary(state)
    result["emergence"] = emergence.summary(state)
    result["generation_exam"] = generation_exam.summary(state)
    result["reason_core"] = reason_core.summary(state)
    result["representation"] = representation.summary(state)
    life = init(state)
    result["life"] = {"introduced_at": life["introduced_at"],
                      "session_count": len(life["sessions"]),
                      "reflection_count": len(life["reflections"]),
                      "latest_session": life["sessions"][-1] if life["sessions"] else None,
                      "recent_reflections": life["reflections"][-12:]}
    return result


def pacing_delay(cpu_seconds, elapsed_seconds, duty, min_interval):
    return max(0.0, min_interval-elapsed_seconds, cpu_seconds/duty-elapsed_seconds)


def write_report(state, path):
    import observer
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(observer.render(state), encoding="utf-8")
    temporary.replace(path)


def run(path, report=None, *, cycles=64, seconds=300, duty=0.15,
        interval=0.5, stop=None, lesson=None, notify=None):
    if (type(cycles) is not int or not 1 <= cycles <= MAX_CYCLES
            or not 0 < seconds <= MAX_SECONDS
            or not 0.01 <= duty <= 0.5 or not 0.05 <= interval <= 60):
        raise ValueError("Invalid session limits")
    path = Path(path).resolve()
    report = Path(report).resolve() if report else None
    if report and (report == path or report.with_name(report.name + ".tmp") == path
                   or report == path.with_name(path.name + ".tmp")
                   or report == path.with_name(path.name + ".lock")
                   or report.with_name(report.name + ".tmp") == path.with_name(path.name + ".lock")):
        raise ValueError("Report must not overlap state or lock")
    stop = stop if stop is not None else threading.Event()
    with session_lock(path):
        if path.exists() and path.stat().st_size >= MAX_STATE_BYTES:
            raise RuntimeError("Research state exceeds session size limit")
        state = genesis.load(path)
        session = begin(state)
        self_identity.start_session(state, session["id"])
        if lesson is not None:
            teacher.accept(state, lesson)
        digital_body.sample_local(state)
        perception.sample(state, path.parent, session["id"])
        start = time.monotonic()
        cpu_start = time.process_time()
        self_identity.seal(state)
        genesis.save(path, state)
        count = 0
        reason = "cycle_limit"
        while count < cycles:
            if stop.is_set():
                reason = "operator_stop"
                break
            if time.monotonic()-start >= seconds:
                reason = "time_limit"
                break
            if path.stat().st_size >= MAX_STATE_BYTES:
                reason = "state_size_limit"
                break
            tick = time.monotonic()
            cpu = time.process_time()
            # If a step raises, leave the last committed checkpoint intact.
            self_forecast = self_identity.predict(state)
            event = attention.step(state)
            self_identity.account(state, self_forecast, event)
            peers.observe(state, event)
            count += 1
            if state["age"] % REFLECTION_INTERVAL == 0:
                gene2.run_trial(state)
                reflection.trial(state)
                concepts.trial(state)
                concept_induction.trial(state)
                model_revision.trial(state)
                curiosity.step(state)
                object_world.step(state)
                dynamic_world.step(state)
                society.step(state)
                symbol_language.step(state)
                unity.step(state)
                experience_profiles.step(state)
                partner_model.step(state)
                concept_hierarchy.trial(state)
                functional_self.step(state)
                exam.step(state)
                formation.step(state)
                emergence.trial(state)
                generation_exam.trial(state)
                reason_core.trial(state)
                representation.trial(state)
                individuality.snapshot(state)
                perception.sample(state, path.parent, session["id"])
                reflect(state)
            session["checkpoint_cycle"] = state["age"]
            session["cpu_seconds"] = time.process_time()-cpu_start
            session["wall_seconds"] = time.monotonic()-start
            self_identity.seal(state)
            genesis.save(path, state)
            if report and (count == 1 or count % 4 == 0):
                write_report(state, report)
            if notify:
                notify({"identity": state["identity"], "age": state["age"],
                        "cycles": count, "reflections": len(init(state)["reflections"]),
                        "status": "running"})
            if count == cycles:
                break
            remaining = max(0.0, seconds-(time.monotonic()-start))
            delay = pacing_delay(time.process_time()-cpu, time.monotonic()-tick, duty, interval)
            stop.wait(min(delay, remaining))
        session["status"] = reason
        session["ended_at"] = time.time()
        session["ended_at_cycle"] = state["age"]
        session["cpu_seconds"] = time.process_time()-cpu_start
        session["wall_seconds"] = time.monotonic()-start
        genesis.save(path, state)
        if report:
            write_report(state, report)
        if notify:
            notify({"identity": state["identity"], "age": state["age"], "cycles": count,
                    "reflections": len(init(state)["reflections"]), "status": reason})
        return state


def self_test():
    assert abs(pacing_delay(.2, .2, .2, .05)-.8) < 1e-9
    assert pacing_delay(.01, .02, .5, .1) == .08
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "state.json"
        report = Path(d) / "report.html"
        old = genesis.fresh()
        teacher.step(old)
        genesis.save(path, old)
        state = run(path, report, cycles=7, seconds=30, duty=.5, interval=.05)
        assert state["identity"] == old["identity"] and state["age"] == 8
        assert len(init(state)["reflections"]) == 1
        assert cognition.summary(state)["trials"] == 1
        assert init(state)["reflections"][0]["observation_ids"] == list(range(1,9))
        assert report.exists()
        assert init(state)["sessions"][-1]["status"] == "cycle_limit"
        assert not path.with_name(path.name+".lock").exists()
        stop = threading.Event()
        def notify(info):
            if info["status"] == "running":
                stop.set()
        resumed = run(path, report, cycles=20, seconds=30, duty=.5, interval=.05,
                      stop=stop, notify=notify)
        assert resumed["identity"] == state["identity"] and resumed["age"] == 9
        assert init(resumed)["sessions"][-1]["status"] == "operator_stop"
        assert len(init(resumed)["sessions"]) == 2
        assert len(resumed["observations"]) == resumed["age"]
        with session_lock(path):
            try:
                run(path, cycles=1, seconds=1)
            except RuntimeError:
                pass
            else:
                raise AssertionError("Concurrent writer accepted")
        # A previous interrupted session remains distinguishable from a clean stop.
        begin(resumed)
        genesis.save(path, resumed)
        recovered = run(path, cycles=1, seconds=30, duty=.5, interval=.05)
        assert init(recovered)["sessions"][-2]["status"] == "interrupted"
        assert recovered["age"] == 10
        assert genesis.load(path) == json.loads(json.dumps(recovered))
        try:
            run(path, report=path, cycles=1, seconds=1)
        except ValueError:
            pass
        else:
            raise AssertionError("State overwrite accepted")
    print("PASS: session limits, operator stop, checkpoints, exclusive lock, recovery, reflection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path("genesis-state.json"))
    parser.add_argument("--report", type=Path, default=Path("genesis-report.html"))
    parser.add_argument("--cycles", type=int, default=64)
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--duty", type=float, default=.15)
    parser.add_argument("--interval", type=float, default=.5)
    parser.add_argument("--lesson", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    stop = threading.Event()
    def request_stop(signum, frame):
        stop.set()
    signal.signal(signal.SIGINT, request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, request_stop)
    lesson = teacher.read_lesson(args.lesson) if args.lesson else None
    result = run(args.state, args.report, cycles=args.cycles, seconds=args.seconds,
                 duty=args.duty, interval=args.interval, stop=stop, lesson=lesson)
    print(json.dumps(summary(result)["life"], ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
