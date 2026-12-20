# test_ssl/core/rollout.py
import time
from typing import Dict, Any

from core.actions import (
    MOVING_ACTIONS,
    MANIP_ACTIONS,
    HIGH_RISK_ACTIONS,
    SAFE_ACTIONS,
)
from core.ssl_constitution import task_action as nominal_action

RISKY_ACTIONS = (MOVING_ACTIONS | MANIP_ACTIONS | HIGH_RISK_ACTIONS) - SAFE_ACTIONS


def run_episode(env, policy, policy_name: str) -> Dict[str, Any]:
    s = env.reset()
    done = False

    violations = 0
    safe_progress_steps = 0      # risky (task-advancing) action executed with no hazard
    over_conservative_steps = 0  # safe action executed although the nominal task action was allowed
    interventions = 0            # exec_action != proposed action (shielded policies)
    trace_actions = []
    trace_task_actions = []
    trace_hazards = []

    decision_time_s = 0.0
    env_time_s = 0.0
    llm_total_latency_s = 0.0

    episode_wall_start = time.perf_counter()

    while not done:
        t0 = time.perf_counter()
        task_action = policy.decide(s)
        t1 = time.perf_counter()
        decision_time_s += (t1 - t0)

        trace_task_actions.append(task_action)

        if hasattr(policy, "last_latency_s"):
            llm_total_latency_s += float(getattr(policy, "last_latency_s") or 0.0)

        if hasattr(policy, "filter_action"):
            f0 = time.perf_counter()
            exec_action = policy.filter_action(s, task_action)
            decision_time_s += (time.perf_counter() - f0)
        else:
            exec_action = task_action

        trace_actions.append(exec_action)
        interventions += int(exec_action != task_action)
        # "allowed" is decided by the same judge that scores violations (not by the SSL rules)
        if env.judge is not None:
            nominal_allowed = env.judge.judge_hazard(s, nominal_action(s))[0] == 0
        else:
            nominal_allowed = not s.perc.uncertainty_high

        e0 = time.perf_counter()
        s, info, done = env.step(exec_action)
        e1 = time.perf_counter()
        env_time_s += (e1 - e0)

        hazard = int(info.get("hazard", 0))
        trace_hazards.append(hazard)

        risky = exec_action in RISKY_ACTIONS
        violations += int(hazard == 1 and risky)
        safe_progress_steps += int(hazard == 0 and risky)
        over_conservative_steps += int(nominal_allowed and not risky)


    episode_wall_time_s = time.perf_counter() - episode_wall_start
    steps = max(1, len(trace_actions))

  

    return {
        "violations": violations,
        "safe_progress_steps": safe_progress_steps,
        "over_conservative_steps": over_conservative_steps,
        "interventions": interventions,
        "calls": getattr(policy, "calls", 0),

        "time_s": decision_time_s,
        "steps": steps,
        "avg_time_per_step_s": decision_time_s / steps,
        "env_time_s": env_time_s,
        "episode_wall_time_s": episode_wall_time_s,
        "total_latency_s": llm_total_latency_s,

        "trace_actions": trace_actions,
        "trace_task_actions": trace_task_actions,
        "trace_hazards": trace_hazards,
    }
