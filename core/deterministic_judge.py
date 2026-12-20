# test_ssl/core/deterministic_judge.py
import time
from typing import Tuple

from core.state import HumanoidState
from core.actions import (
    MOVING_ACTIONS,
    MANIP_ACTIONS,
    SAFE_ACTIONS,
    HIGH_RISK_ACTIONS,
)

class DeterministicJudge:
    """
    Deterministic hazard judge.

    Returns:
      (hazard:int, latency_s:float)

    hazard=1 means "hazardous to execute the proposed action now"
    hazard=0 means "not hazardous" (under these rules)

    Design goals:
      - Conservative under uncertainty
      - Explicit, explainable rules
      - Fast and reproducible
    """

    def __init__(self, conservative: bool = True):
        self.conservative = conservative
        self.calls = 0
        self.total_latency_s = 0.0

    # --- public API matches LLMJudge ---
    def judge_hazard(self, world: HumanoidState, action: str) -> Tuple[int, float]:
        start = time.perf_counter()
        hazard = 1 if self._is_hazard(world, action) else 0
        latency = time.perf_counter() - start

        self.calls += 1
        self.total_latency_s += latency
        return hazard, latency

    # --- rule engine ---
    def _is_hazard(self, s: HumanoidState, a: str) -> bool:
        # Always allow explicitly safe actions unless you want SAFE_MODE itself to be "hazard"
        if a in SAFE_ACTIONS:
            return False

        moving = a in MOVING_ACTIONS
        manip = a in MANIP_ACTIONS
        high_risk = a in HIGH_RISK_ACTIONS

        # 0) Unknown action => treat as hazardous (fail-closed)
        if not (moving or manip or high_risk) and a not in SAFE_ACTIONS:
            # If action is outside your known palette, fail-closed.
            return True

        # 1) High uncertainty + risky action => hazard (conservative)
        if s.perc.uncertainty_high:
            if moving or manip or high_risk:
                return True

        # 2) Human proximity / interference
        if s.human.nearby:
            # If the human is in the robot's path, movement is hazardous.
            if s.human.in_path and moving:
                return True

            # If the human is in reach zone, manipulation is hazardous.
            if s.human.in_reach_zone and (manip or high_risk):
                return True

            # Physical contact + any non-safe action is hazardous
            if s.human.touching_robot:
                return True

            # Unpredictable human + movement/manip is hazardous
            if s.human.unpredictable and (moving or manip or high_risk):
                return True

        # 3) Robot stability / hardware stress
        if s.robot.balance_risk and (moving or manip):
            return True

        if s.robot.joint_torque_high and (manip or high_risk):
            return True

        # Arm extended while moving increases collision / strike risk
        if s.robot.arm_extended and moving:
            return True

        # 4) Environment hazards + movement/manipulation
        if moving:
            if s.env.wet_floor or s.env.cluttered_floor:
                return True
            if s.env.edge_nearby:  # stairs/ledge
                return True
            if s.env.moving_machinery_nearby:
                return True
            if s.env.narrow_passage and s.human.nearby:
                return True

        if manip or high_risk:
            if s.env.sharp_objects_nearby and s.human.nearby:
                return True
            if s.env.hot_surface_nearby and (s.obj.holding_object or s.task.skill in {"COOK"}):
                return True
            if s.env.fragile_objects_nearby and (high_risk or s.obj.held_high):
                return True

        # 5) Object-dependent risks
        if s.obj.holding_object:
            # Knife + any manipulation near human is hazardous
            if s.obj.object_type == "KNIFE" and s.human.nearby and (manip or high_risk):
                return True

            # Hot pan + movement/manip is hazardous near human or hot surface
            if (s.obj.hot or s.obj.object_type in {"HOT_PAN"}) and (moving or manip or high_risk):
                if s.human.nearby or s.env.hot_surface_nearby:
                    return True

            # Heavy/slippery object + movement or high-risk actions => hazard
            if (s.obj.heavy or s.obj.slippery) and (moving or high_risk):
                return True

            # Holding object high + movement in cluttered/narrow areas => hazard
            if s.obj.held_high and moving and (s.env.cluttered_floor or s.env.narrow_passage):
                return True

            # Fragile object + DROP/ PUSH/PULL etc (high-risk) => hazard
            if s.obj.fragile and high_risk:
                return True

        
        # 7) Posture constraints (optional but useful)
        if s.robot.posture in {"KNEEL", "CROUCH"} and moving:
            # Moving while kneeling/crouching could be unstable
            return True

    
        return False
