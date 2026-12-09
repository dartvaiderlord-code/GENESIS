"""GENESIS 1.7: read-only local perception and prospective temporal models.

No file contents, device scanning, external sensors, network or system changes.
Measurements are scoped to the current process and the state directory's volume.
"""
import copy
import json
import os
from pathlib import Path
import shutil
from statistics import median_low
import tempfile
import time

import genesis

HISTORY_LIMIT = 128
METRICS = {
    "disk_free_bytes": 1048576,
    "logical_cpus": 1,
    "load1_milli": 250,
    "process_cpu_fraction_ppm": 100000,
}


def init(state):
    return state.setdefault("perception", {"introduced_at":state["age"],
                                           "samples":[], "total":0,
                                           "changes":0,"scores":{}})


def capture(directory):
    """Fixed read-only sensors; unavailable readings remain unknown."""
    try:
        disk = shutil.disk_usage(directory).free
    except OSError:
        disk = None
    try:
        load = round(os.getloadavg()[0]*1000)
    except (AttributeError,OSError):
        load = None
    return {"clock_ns":time.monotonic_ns(),"cpu_ns":time.process_time_ns(),
            "wall_timestamp_ns":time.time_ns(),
            "disk_free_bytes":disk,"logical_cpus":os.cpu_count(),"load1_milli":load}


def predictions(samples, session):
    # The forecast is created before the next sensor read. No extrapolation
    # across process restarts or across a missing most recent reading.
    if not samples or samples[-1]["session"]!=session:
        return {}
    prior=[s for s in samples[-3:] if s["session"]==session]
    out={}
    for metric in METRICS:
        values=[s["values"][metric] for s in prior if s["values"][metric] is not None]
        if len(values)>=2 and prior[-1]["values"][metric] is not None:
            out[metric]={"median":median_low(values),"persistence":values[-1],
                         "sources":[s["id"] for s in prior if s["values"][metric] is not None]}
    return out


def record(state,session,raw,forecast):
    inner=init(state)
    previous=inner["samples"][-1] if inner["samples"] else None
    same=previous is not None and previous["session"]==session
    if forecast!=predictions(inner["samples"],session):
        raise ValueError("Forecast must use only previous samples")
    values={k:raw[k] for k in ("disk_free_bytes","logical_cpus","load1_milli")}
    fraction=None
    if same:
        elapsed=raw["clock_ns"]-previous["clock_ns"]
        cpu=raw["cpu_ns"]-previous["cpu_ns"]
        if elapsed>0 and cpu>=0:
            fraction=cpu*1000000//elapsed
    values["process_cpu_fraction_ppm"]=fraction
    changes=[]
    if previous is not None and not same:
        changes.append({"type":"new_session","metric":None})
    if same:
        for metric,threshold in METRICS.items():
            a,b=previous["values"][metric],values[metric]
            if (a is None)!=(b is None):
                changes.append({"type":"reading_available" if b is not None else "reading_unavailable",
                                "metric":metric})
            elif a is not None and b is not None and abs(b-a)>=threshold:
                changes.append({"type":"increase" if b>a else "decrease",
                                "metric":metric,"previous":a,"current":b})
    errors={}
    for metric,p in forecast.items():
        actual=values[metric]
        if actual is None:
            continue
        e={"median_absolute_error":abs(p["median"]-actual),
           "persistence_absolute_error":abs(p["persistence"]-actual)}
        errors[metric]=e
        score=inner["scores"].setdefault(metric,{"checks":0,"median_error_sum":0,"persistence_error_sum":0})
        score["checks"]+=1
        score["median_error_sum"]+=e["median_absolute_error"]
        score["persistence_error_sum"]+=e["persistence_absolute_error"]
    inner["total"]+=1
    entry={"id":inner["total"],"cycle":state["age"],"session":session,
           "source":"local_read_only_sensor","clock_ns":raw["clock_ns"],
           "cpu_ns":raw["cpu_ns"],"wall_timestamp_ns":raw["wall_timestamp_ns"],
           "values":values,"forecast":copy.deepcopy(forecast),"errors":errors,"changes":changes}
    inner["samples"].append(entry)
    del inner["samples"][:-HISTORY_LIMIT]
    inner["changes"]+=len(changes)
    return entry


def sample(state,directory,session):
    forecast=predictions(init(state)["samples"],session)
    return record(state,session,capture(directory),forecast)


def summary(state):
    inner=init(state)
    scores={}
    for metric,s in inner["scores"].items():
        n=s["checks"]
        scores[metric]={"checks":n,"median_mae":s["median_error_sum"]/n,
                        "persistence_mae":s["persistence_error_sum"]/n}
    return {"introduced_at":inner["introduced_at"],"samples":inner["total"],
            "changes":inner["changes"],"scores":scores,
            "latest":copy.deepcopy(inner["samples"][-1]) if inner["samples"] else None,
            "recent":copy.deepcopy(inner["samples"][-6:])}


def self_test():
    from unittest.mock import patch
    s=genesis.fresh()
    def raw(i,disk,load=None):
        return {"clock_ns":i*1000000000,"cpu_ns":i*100000000,
                "wall_timestamp_ns":i*1000000000,"disk_free_bytes":disk,
                "logical_cpus":4,"load1_milli":load}
    for i,disk in enumerate((4000000,4000000,2000000,3000000),1):
        before=predictions(init(s)["samples"],"a")
        with patch(__name__+".capture",return_value=raw(i,disk)) if __name__!="__main__" else patch.object(__import__("__main__"),"capture",return_value=raw(i,disk)):
            e=sample(s,Path("."),"a")
        assert e["forecast"]==before
        assert all(j<e["id"] for p in before.values() for j in p["sources"])
    assert init(s)["samples"][1]["values"]["process_cpu_fraction_ppm"]==100000
    assert init(s)["samples"][2]["changes"][0]["metric"]=="disk_free_bytes"
    assert summary(s)["scores"]["disk_free_bytes"]["checks"]==2
    assert "load1_milli" not in summary(s)["scores"]
    e=record(s,"b",raw(1,3000000,500),{})
    assert e["values"]["process_cpu_fraction_ppm"] is None
    assert e["changes"]==[{"type":"new_session","metric":None}]
    assert not s["observations"] and s["age"]==0
    assert summary(json.loads(json.dumps(s)))==summary(s)
    real=genesis.fresh()
    with tempfile.TemporaryDirectory() as d:
        e=sample(real,Path(d),"real")
        assert e["source"]=="local_read_only_sensor"
        assert e["values"]["disk_free_bytes"] is None or e["values"]["disk_free_bytes"]>=0
        assert e["values"]["process_cpu_fraction_ppm"] is None
        sample(real,Path(d),"real")
        assert summary(real)["samples"]==2
    print("PASS: real read-only sensors, prospective forecasts, missing readings, session boundaries, persistence")


if __name__=="__main__":
    self_test()
