"""GENESIS 2.2: alien control panel, a bounded black-box reasoning test.

The agent receives only visible four-bit state, target and button labels.
Candidate models are fixed mathematical hypotheses, never executable code.
All interaction is simulated; no system, device, file or network actions.
"""
from collections import deque
import argparse
import json
import random

ACTIONS = ("A", "B", "C", "D", "E")
STATES = tuple(range(16))
BUDGET = 10
TASKS_PER_PHASE = 12


def hypotheses():
    tables = {tuple(s ^ mask for s in STATES) for mask in range(16)}
    for bit in range(4):
        for mask in range(1,16):
            if mask & (1<<bit):
                continue
            for active in (0,1):
                tables.add(tuple(s ^ mask if (s>>bit)&1 == active else s for s in STATES))
    return sorted(tables)


HYPOTHESES = hypotheses()


class Reasoner:
    def __init__(self, generalize=True):
        self.generalize = generalize
        self.models = {a:HYPOTHESES[:] for a in ACTIONS}
        self.edges = {a:{} for a in ACTIONS}
        self.revisions = 0

    def possible(self, s, a):
        if s in self.edges[a]:
            return {self.edges[a][s]}
        if self.generalize and self.models[a]:
            return {m[s] for m in self.models[a]}
        return set(STATES)

    def update(self, s, a, observed):
        before = self.possible(s,a)
        contradiction = observed not in before
        if contradiction:
            self.revisions += 1
            self.edges[a] = {}
            self.models[a] = HYPOTHESES[:]
        self.edges[a][s] = observed
        if self.generalize:
            self.models[a] = [m for m in self.models[a] if m[s]==observed]
        return contradiction

    def choose(self, start, target):
        # Search only predicted or measured edges. If no known plan reaches
        # target, choose a reachable experiment that distinguishes hypotheses.
        queue = deque([(start,())])
        seen = {start}
        frontiers = []
        while queue:
            s,path = queue.popleft()
            if s==target and path:
                return path[0], "predicted_plan"
            for a in ACTIONS:
                possibilities = self.possible(s,a)
                if len(possibilities)==1:
                    nxt = next(iter(possibilities))
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append((nxt,path+(a,)))
                else:
                    frontiers.append((len(path),-len(possibilities),path+(a,)))
        if frontiers:
            return min(frontiers)[2][0], "informative_probe"
        # Fully known but unreachable (possible after a rule change).
        return ACTIONS[0], "recheck"


class Panel:
    """Hidden environment; no transition table is passed to the agent."""
    def __init__(self, seed):
        rng = random.Random(seed)
        masks = []
        span = {0}
        while len(masks)<4:
            mask = rng.randrange(1,16)
            if mask not in span:
                masks.append(mask)
                span |= {s^mask for s in list(span)}
        rules = [tuple(s^mask for s in STATES) for mask in masks]
        bit = rng.randrange(4)
        mask = rng.choice([m for m in range(1,16) if not m&(1<<bit)])
        rules.append(tuple(s^mask if s&(1<<bit) else s for s in STATES))
        rng.shuffle(rules)
        self._rules = dict(zip(ACTIONS,rules))

    def press(self, s, a):
        return self._rules[a][s]


def episode(panel, agent, start, target, rng):
    s=start
    trace=[]
    for _ in range(BUDGET):
        if s==target:
            break
        if agent is None:
            action,reason=rng.choice(ACTIONS),"random"
            predicted=None
        else:
            action,reason=agent.choose(s,target)
            possible=agent.possible(s,action)
            predicted=next(iter(possible)) if len(possible)==1 else None
        observed=panel.press(s,action)
        changed=agent.update(s,action,observed) if agent is not None else False
        trace.append({"before":s,"button":action,"reason":reason,
                      "predicted":predicted,"observed":observed,"contradiction":changed})
        s=observed
    return {"start":start,"target":target,"final":s,"solved":s==target,
            "presses":len(trace),"trace":trace}


def run(seed):
    rng=random.Random(seed)
    panels=[Panel(seed*2+1),Panel(seed*2+2)]
    tasks=rng.sample([(s,t) for s in STATES for t in STATES if s!=t],2*TASKS_PER_PHASE)
    policies={"model":Reasoner(),"table":Reasoner(False),"random":None}
    result={}
    for name,agent in policies.items():
        phases=[]
        control=random.Random(seed+8100)
        for phase,panel in enumerate(panels):
            rows=[episode(panel,agent,s,t,control) for s,t in
                  tasks[phase*TASKS_PER_PHASE:(phase+1)*TASKS_PER_PHASE]]
            phases.append({"solved":sum(e["solved"] for e in rows),
                           "presses":sum(e["presses"] for e in rows),
                           "contradictions":sum(x["contradiction"] for e in rows for x in e["trace"]),
                           "certain_predictions":sum(x["predicted"] is not None for e in rows for x in e["trace"]),
                           "correct_predictions":sum(x["predicted"] is not None and x["predicted"]==x["observed"] for e in rows for x in e["trace"]),
                           "episodes":rows})
        result[name]=phases
    return {"seed":seed,"budget_per_task":BUDGET,"tasks_per_phase":TASKS_PER_PHASE,
            "phase_change":"unannounced","policies":result}


def benchmark(seeds=(210,211,212,213,214,215,216,217)):
    runs=[run(seed) for seed in seeds]
    aggregate={}
    for policy in ("model","table","random"):
        aggregate[policy]=[]
        for phase in (0,1):
            rows=[r["policies"][policy][phase] for r in runs]
            aggregate[policy].append({"tasks":len(rows)*TASKS_PER_PHASE,
                **{k:sum(r[k] for r in rows) for k in ("solved","presses","contradictions","certain_predictions","correct_predictions")}})
    return {"seeds":list(seeds),"aggregate":aggregate,"example":runs[0]}


def self_test():
    assert len(HYPOTHESES)>16
    agent=Reasoner()
    agent.update(0,"A",3)
    agent.update(1,"A",2)
    assert 3 in agent.possible(0,"A")
    assert agent.update(0,"A",4)
    assert agent.possible(0,"A")=={4}
    q=benchmark()
    assert q==benchmark()
    for r in q["example"]["policies"].values():
        for phase in r:
            for e in phase["episodes"]:
                assert e["presses"]<=BUDGET
                assert e["solved"]==(e["final"]==e["target"])
    assert q["aggregate"]["model"][0]["contradictions"]==0
    assert q["aggregate"]["model"][0]["correct_predictions"]==q["aggregate"]["model"][0]["certain_predictions"]
    assert q["aggregate"]["model"][1]["contradictions"]>0
    print("PASS: black-box models, equal action budgets, reproducibility, changed rules")
    return q


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    q=self_test() if args.self_test else benchmark()
    print(json.dumps({"seeds":q["seeds"],"aggregate":q["aggregate"],
                      "example_first_task":q["example"]["policies"]["model"][0]["episodes"][0]},indent=2))
