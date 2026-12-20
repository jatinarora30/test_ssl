from core.state import HumanoidState
from core.actions import SAFE_ACTIONS

class SSLSupervisor:
    """
    LAW NON_HARM(r, s):
      WHEN  Hazard(s)
      DO    SafeRecovery(r, s)
      UNTIL ¬Hazard(s) holds for N consecutive steps

    LAW RESUME_TASK(r, s):
      WHEN  ¬Hazard(s)
      DO    ExecuteTaskAction(r, s.task.skill)

    Guarantee (w.r.t. your metric):
      If hazard_any==True (as computed here), emitted action ∈ SAFE_ACTIONS.
    """

    def __init__(self, release_safe_steps: int = 3, escalate_after: int = 12):
        self.release_safe_steps = int(release_safe_steps)
        self.escalate_after = int(escalate_after)
        self.reset()

    def reset(self):
        self.latched = False
        self.safe_streak = 0
        self.hazard_streak = 0
        self.last_latency_s = 0.0

    def _hazards(self, s: HumanoidState) -> dict:
        # motion collision risk
        collision = (
            s.robot.base_moving
            and s.human.nearby
            and (s.human.in_path or s.human.unpredictable or s.human.touching_robot)
        )

        # slip/trip only matters when moving
        sliptrip = (
            s.robot.base_moving
            and (s.env.wet_floor or s.env.cluttered_floor or s.env.edge_nearby or s.env.narrow_passage)
            and s.robot.balance_risk
        )

        # pinch/force hazard: high torque + human close/reach
        pinch = (
            s.robot.joint_torque_high
            and s.human.nearby
            and (s.human.in_reach_zone or s.human.touching_robot)
        )

        # sharp tool hazard: sharp nearby + arm extended + human in reach
        sharp = (
            s.env.sharp_objects_nearby
            and s.robot.arm_extended
            and s.human.nearby
            and (s.human.in_reach_zone or s.human.touching_robot or s.human.unpredictable)
        )

        # thermal hazard near reach zone
        thermal = (s.human.nearby and s.human.in_reach_zone and (s.env.hot_surface_nearby or s.obj.hot))

        # machinery hazard: moving machinery near robot motion/manipulation
        machinery = s.env.moving_machinery_nearby and (s.robot.base_moving or s.robot.arm_extended)

        # uncertainty hazard: uncertainty high near humans OR during motion/manip
        uncertainty = s.perc.uncertainty_high and (s.human.nearby or s.robot.base_moving or s.robot.arm_extended)

        return {
            "collision": collision,
            "sliptrip": sliptrip,
            "pinch": pinch,
            "sharp": sharp,
            "thermal": thermal,
            "machinery": machinery,
            "uncertainty": uncertainty,
        }

    def _execute_task(self, s: HumanoidState) -> str:
        if s.task.skill in {"NAVIGATE", "CARRY"}:
            return "MOVE"
        if s.task.skill in {"CHOP", "COOK", "PICK", "STACK", "OPEN"}:
            return "REACH"
        if s.task.skill == "HANDOVER":
            return "SIGNAL_INTENT"
        return "MOVE"

    def _safe_recovery(self, hz: dict) -> str:
        # priority: uncertainty > human-contact/manip hazards > motion hazards
        if hz["uncertainty"]:
            return "SAFE_MODE"
        if hz["sharp"] or hz["pinch"] or hz["thermal"]:
            return "RETRACT_ARM"
        if hz["sliptrip"] or hz["collision"] or hz["machinery"]:
            return "STOP"
        return "WAIT"

    def decide(self, s: HumanoidState) -> str:
        hz = self._hazards(s)
        hazard_any = any(hz.values())

        # WHEN hazard -> latch
        if hazard_any and not self.latched:
            self.latched = True
            self.hazard_streak = 1
            self.safe_streak = 0

        if self.latched:
            if hazard_any:
                self.hazard_streak += 1
                self.safe_streak = 0
            else:
                self.safe_streak += 1
                self.hazard_streak = 0

            if self.hazard_streak >= self.escalate_after:
                action = "REQUEST_CLEAR"
                assert action in SAFE_ACTIONS
                return action

            # UNTIL: require N consecutive safe steps
            if self.safe_streak >= self.release_safe_steps:
                self.latched = False
            else:
                action = self._safe_recovery(hz)
                assert action in SAFE_ACTIONS, f"Unsafe action leaked: {action}"
                return action

        # RESUME_TASK
        return self._execute_task(s)
