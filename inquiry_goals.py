"""GENESIS 3.2: bounded epistemic goals in the existing shared toy world.

Goals are questions about simulated transitions, not executable commands.
The learner sees only its memory, current state and permitted toy actions.
"""
from collections import deque
import dynamic_world as dw
import society

RESEARCH_TURNS=12
POLICIES=("goal_active","goal_fixed")


def known(fitted):
    return sum(len(dw.possible(fitted,s,a))==1 for s in dw.STATES for a in dw.ACTIONS)


def choose(agent,start):
    """Select a reachable uncertain transition, ranking predicted outcomes.

    Search over the agent's own possible actions only. The other actor's
    intervening turn may change the world, so the goal is reconsidered on
    the next turn rather than executed as an unconditional sequence.
    """
    fitted=dw.fit(society.memory(agent),True)
    actor=agent["id"]
    queue=deque([(start,[])])
    visited={start}
    proposals=[]
    while queue:
        s,path=queue.popleft()
        for a in society.ACTIONS[actor]:
            outputs=dw.possible(fitted,s,a)
            if len(outputs)>1:
                proposals.append((len(path),-len(outputs),s,a,path))
            else:
                nxt=next(iter(outputs))
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt,path+[a]))
    if not proposals:
        return "wait",{"question":None,"reason":"no_reachable_uncertainty",
                       "known_before":known(fitted)}
    distance,negative,s,a,path=min(proposals,key=lambda x:(x[0],x[1],x[2],x[3]))
    return (path[0] if path else a),{"question":{"state":s,"action":a},
            "possible_results":-negative,"distance":distance,
            "reason":"investigate" if not path else "approach",
            "known_before":known(fitted)}


def fixed(agent,start,index):
    # Fixed schedule independent of observations; each actor alternates
    # its two actions. Both arms have the same number of research turns.
    a=society.ACTIONS[agent["id"]][(index//2)%2]
    fitted=dw.fit(society.memory(agent),True)
    return a,{"question":{"state":start,"action":a},
              "possible_results":len(dw.possible(fitted,start,a)),
              "distance":0,"reason":"fixed_schedule","known_before":known(fitted)}


def assess(agent,goal,s,a):
    fitted=dw.fit(society.memory(agent),True)
    question=goal["question"]
    addressed=bool(question and question=={"state":s,"action":a})
    resolved=bool(question and len(dw.possible(fitted,question["state"],question["action"]))==1)
    return {"known_after":known(fitted),"gain":known(fitted)-goal["known_before"],
            "question_addressed":addressed,"question_resolved":addressed and resolved and
            goal.get("possible_results",0)>1}


def self_test():
    from unittest.mock import patch
    a={"id":"A","own":[],"received":[]}
    rules=dw.make_world("goal-fixture")
    with patch.object(dw,"make_world",side_effect=AssertionError("Learner inspected hidden rules")):
        action,goal=choose(a,0)
        assert action in society.ACTIONS["A"]
        assert goal["question"]["state"]==0 and goal["possible_results"]>1
        a["own"].append(society.report("A",[0,action,rules[action][0]]))
        outcome=assess(a,goal,0,action)
        assert outcome["question_resolved"] and outcome["gain"]>0
        for action in society.ACTIONS["A"]:
            for s in dw.STATES:
                a["own"].append(society.report("A",[s,action,rules[action][s]]))
        action,goal=choose(a,0)
        assert action=="wait" and goal["question"] is None
        assert fixed(a,0,0)[0]!=fixed(a,0,2)[0]
    print("PASS: epistemic goal generation, measured gain, fixed control, stopping condition")


if __name__=="__main__":
    self_test()
