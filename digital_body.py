"""GENESIS 0.8: observable local body and explicitly imported device reports.

A report describes equipment, not authority to use it. Remote reports are
unverified snapshots, never active resources. No network or remote execution.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import platform
import statistics
import tempfile
import time
import uuid

import genesis
import teacher

PROTOCOL = "genesis.device.v1"
MAX_REPORT = 8192
MAX_NODES = 64
FIELDS = {"protocol", "node_id", "captured_at_ns", "platform", "architecture",
          "logical_cpus", "compute_cpu_ns", "memory_buffer_bytes"}
PROBE_ITERATIONS = 24000
PROBE_BYTES = 16384


def init(state):
    return state.setdefault("digital_body", {
        "introduced_at": state["age"], "context_id": str(uuid.uuid4()),
        "local": None, "reports": {}, "history": []})


def valid_id(value):
    if not isinstance(value, str) or len(value) != 36:
        return False
    try:
        return str(uuid.UUID(value)) == value
    except ValueError:
        return False


def validate(report):
    if not isinstance(report, dict) or set(report) != FIELDS:
        raise ValueError("Invalid device report fields")
    if report["protocol"] != PROTOCOL:
        raise ValueError("Unsupported device protocol")
    if not valid_id(report["node_id"]):
        raise ValueError("Invalid device identifier")
    for field in ("platform", "architecture"):
        if not isinstance(report[field], str) or not 1 <= len(report[field]) <= 128:
            raise ValueError("Invalid platform description")
    for field, lo, hi in (("captured_at_ns", 1, 10**20), ("compute_cpu_ns", 0, 10**15),
                          ("memory_buffer_bytes", 1, 10**9)):
        v = report[field]
        if type(v) is not int or not lo <= v <= hi:
            raise ValueError("Invalid numeric device field")
    cpus = report["logical_cpus"]
    if cpus is not None and (type(cpus) is not int or not 1 <= cpus <= 1000000):
        raise ValueError("Invalid logical CPU count")
    return report


def probe(node_id):
    # Fixed local workload; no discovered or imported action can change it.
    durations = [genesis.observe("compute", PROBE_ITERATIONS)["cpu_ns"] for _ in range(3)]
    buffer_size = genesis.observe("memory", PROBE_BYTES)["buffer_bytes"]
    return validate({
        "protocol": PROTOCOL, "node_id": node_id, "captured_at_ns": time.time_ns(),
        "platform": platform.system() or "unknown",
        "architecture": platform.machine() or "unknown",
        "logical_cpus": os.cpu_count(),
        "compute_cpu_ns": int(statistics.median(durations)),
        "memory_buffer_bytes": buffer_size,
    })


def inventory(local, reports):
    observed = local["logical_cpus"] if local else None
    values = [r["logical_cpus"] for r in reports.values()]
    return {"local_logical_cpus": observed,
            "reported_devices": len(values),
            "reported_cpu_counts_known": sum(v is not None for v in values),
            "reported_logical_cpu_sum": sum(v for v in values if v is not None),
            "remote_executable_devices": 0}


def inventory_now(state):
    b = init(state)
    return inventory(b["local"], b["reports"])


def record_change(state, kind, before, detail):
    b = init(state)
    b["history"].append({"sequence": len(b["history"]) + 1,
                         "cycle": state["age"], "type": kind, "detail": detail,
                         "before": before, "after": inventory_now(state)})


def sample_local(state):
    b = init(state)
    before = inventory_now(state)
    old = b["local"]
    new = probe(b["context_id"])
    b["local"] = new
    record_change(state, "local_measurement", before,
                  {"previous": copy.deepcopy(old), "observed": copy.deepcopy(new)})
    return new


def import_report(state, report):
    validate(report)
    b = init(state)
    ident = report["node_id"]
    if ident == b["context_id"]:
        raise ValueError("Cannot enroll own execution context as a remote report")
    previous = b["reports"].get(ident)
    if previous == report:
        return False
    if previous and report["captured_at_ns"] <= previous["captured_at_ns"]:
        raise ValueError("Stale or conflicting device snapshot")
    if previous is None and len(b["reports"]) >= MAX_NODES:
        raise ValueError("Device inventory limit reached")
    before = inventory_now(state)
    b["reports"][ident] = copy.deepcopy(report)
    record_change(state, "report_updated" if previous else "report_enrolled", before,
                  {"previous": copy.deepcopy(previous), "reported": copy.deepcopy(report),
                   "provenance": "owner_imported_unverified"})
    return True


def remove_report(state, ident):
    b = init(state)
    if ident not in b["reports"]:
        raise ValueError("Unknown device report")
    before = inventory_now(state)
    removed = b["reports"].pop(ident)
    record_change(state, "report_removed", before, {"removed": copy.deepcopy(removed)})
    return removed


def scenarios(state):
    """Pure inventory counterfactuals. No hardware is contacted or changed."""
    b = init(state)
    before = inventory_now(state)
    out = []
    for ident in sorted(b["reports"]):
        after = inventory(b["local"], {k: v for k, v in b["reports"].items() if k != ident})
        out.append({"type": "hypothetical_report_removal", "node_id": ident,
                    "before": copy.deepcopy(before), "after": after,
                    "local_execution_affected_by_inventory_change": False})
    if b["local"]:
        out.append({"type": "hypothetical_loss_of_local_context",
                    "node_id": b["context_id"], "before": copy.deepcopy(before),
                    "after": inventory(None, b["reports"]),
                    "local_execution_available": False,
                    "automatic_failover_available": False})
    return out


def read_report(path):
    with path.open("rb") as f:
        data = f.read(MAX_REPORT + 1)
    if len(data) > MAX_REPORT:
        raise ValueError("Device report too large")
    return validate(json.loads(data.decode("utf-8")))


def step(state):
    event = teacher.step(state)
    if state["age"] % 16 == 0:
        sample_local(state)
    return event


def summary(state):
    result = teacher.summary(state)
    b = init(state)
    result["digital_body"] = {
        "introduced_at": b["introduced_at"], "context_id": b["context_id"],
        "local": copy.deepcopy(b["local"]), "inventory": inventory_now(state),
        "reported_devices": [{"provenance": "owner_imported_unverified",
                              "snapshot": copy.deepcopy(r)}
                             for _, r in sorted(b["reports"].items())],
        "history_count": len(b["history"]), "recent_history": copy.deepcopy(b["history"][-12:]),
        "hypothetical_changes": scenarios(state),
    }
    return result


def self_test():
    state = genesis.fresh()
    for _ in range(4):
        teacher.step(state)
    assert init(state)["introduced_at"] == 4
    local = sample_local(state)
    assert local["node_id"] == init(state)["context_id"]
    assert local["memory_buffer_bytes"] >= PROBE_BYTES
    ident = str(uuid.uuid4())
    remote = dict(local, node_id=ident, logical_cpus=8)
    assert import_report(state, remote)
    assert not import_report(state, remote)
    assert inventory_now(state)["reported_logical_cpu_sum"] == 8
    assert inventory_now(state)["remote_executable_devices"] == 0
    before = copy.deepcopy(state)
    predictions = scenarios(state)
    assert state == before
    predicted = next(p for p in predictions if p["node_id"] == ident)
    assert predicted["after"]["reported_devices"] == 0
    assert predicted["after"]["local_logical_cpus"] == local["logical_cpus"]
    newer = dict(remote, captured_at_ns=remote["captured_at_ns"]+1, logical_cpus=12)
    assert import_report(state, newer)
    for invalid in (remote, dict(newer, node_id=local["node_id"]),
                    dict(newer, command="not allowed"), dict(newer, logical_cpus=True)):
        try:
            import_report(state, invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid or stale report accepted")
    assert remove_report(state, ident) == newer
    assert not init(state)["reports"]
    assert len(init(state)["history"]) == 4
    assert state["age"] == 4 and len(state["observations"]) == 4
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "state.json"
        report_path = Path(d) / "device.json"
        report_path.write_text(json.dumps(remote), encoding="utf-8")
        assert read_report(report_path) == remote
        genesis.save(path, state)
        restored = genesis.load(path)
        assert summary(restored) == json.loads(json.dumps(summary(state)))
        step(restored)
        assert restored["age"] == 5
    print("PASS: real local probe, explicit report inventory, counterfactual isolation, persistence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--state", type=Path, default=Path("genesis-state.json"))
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--probe", type=Path, help="Export a local device report without loading a mind")
    parser.add_argument("--node-id", help="Reuse a previously assigned report UUID")
    parser.add_argument("--import-node", type=Path)
    parser.add_argument("--remove-node")
    parser.add_argument("--lesson", type=Path)
    parser.add_argument("--export", type=Path, help="Export teacher packet")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not 0 <= args.steps <= 200:
        parser.error("--steps must be in 0..200")
    if args.probe:
        if args.steps or args.sample or args.import_node or args.remove_node or args.lesson or args.export:
            parser.error("--probe is a separate operation")
        if args.probe.resolve() == args.state.resolve():
            parser.error("Probe must not overwrite state")
        ident = args.node_id or str(uuid.uuid4())
        if not valid_id(ident):
            parser.error("Invalid node UUID")
        args.probe.write_text(json.dumps(probe(ident), ensure_ascii=False, indent=2), encoding="utf-8")
        print(ident)
        return
    if args.node_id:
        parser.error("--node-id requires --probe")
    if args.export and args.export.resolve() == args.state.resolve():
        parser.error("Export must not overwrite state")
    state = genesis.load(args.state)
    init(state)
    if args.lesson:
        teacher.accept(state, teacher.read_lesson(args.lesson))
        genesis.save(args.state, state)
    if args.sample or args.steps:
        sample_local(state)
        genesis.save(args.state, state)
    if args.import_node:
        import_report(state, read_report(args.import_node))
        genesis.save(args.state, state)
    if args.remove_node:
        remove_report(state, args.remove_node)
        genesis.save(args.state, state)
    for _ in range(args.steps):
        step(state)
        genesis.save(args.state, state)
    if args.export:
        args.export.write_text(json.dumps(teacher.packet(state), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary(state), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
