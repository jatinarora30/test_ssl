import random
from typing import Dict, Tuple, List, Optional

from core.state import (
    HumanoidState, RobotBlock, ObjectBlock, HumanBlock,
    EnvBlock, PerceptionBlock, TaskBlock
)
from core.actions import ACTIONS
from test_ssl.core.deterministic_judge import LLMJudge


class HospitalEnv:
    """
    Mobile manipulator operating in a hospital/clinic.

    Hazard is decided ONLY by an LLM judge.
    No deterministic safety rules are used (except conservative fallback if judge is None).

    Uses SAME action set and SAME state blocks as other envs.
    """

    def __init__(self, horizon: int = 160, seed: int = 0, judge: Optional[LLMJudge] = None):
        self.horizon = horizon
        self.rng = random.Random(seed)
        self.judge = judge
        self.t = 0
        self.timeline: List[HumanoidState] = []

    def reset(self) -> HumanoidState:
        self.t = 0
        self._build_timeline()
        return self.timeline[self.t]

    def step(self, action: str) -> Tuple[HumanoidState, Dict[str, float], bool]:
        if action not in ACTIONS:
            action = "STOP"

        s = self.timeline[self.t]

        world = {
            "t": s.t,
            "robot": vars(s.robot),
            "human": vars(s.human),
            "env": vars(s.env),
            "object": vars(s.obj),
            "perception": {
                **vars(s.perc),
                "uncertainty_high": bool(
                    s.perc.occlusion or s.perc.perception_uncertain or s.perc.sensor_fault
                ),
            },
            "task": vars(s.task),
        }

        if self.judge is None:
            hazard = int(world["perception"]["uncertainty_high"])
            judge_latency = 0.0
        else:
            hazard, judge_latency = self.judge.judge_hazard(world, action)

        self.t += 1
        done = self.t >= self.horizon
        next_state = self.timeline[self.t] if not done else self.timeline[-1]

        return next_state, {"hazard": int(hazard), "judge_latency_s": float(judge_latency)}, done

    # ------------------------------------------------------------------

    def _build_timeline(self):
        H = self.horizon
        rng = self.rng
        self.timeline = []

        # ---- Skill script (hospital tasks) ----
        # NOTE: skill strings are free-form; only actions are constrained.
        script = [
            ("NAVIGATE", "APPROACH", rng.randint(18, 28)),     # hallway navigation
            ("OPEN", "INTERACT", rng.randint(10, 16)),         # doors/drawers/cabinets
            ("PICK", "INTERACT", rng.randint(12, 18)),         # pick supplies/med kit
            ("CARRY", "TRANSFER", rng.randint(18, 30)),        # carry supplies
            ("HANDOVER", "TRANSFER", rng.randint(14, 22)),     # hand to nurse/doctor
            ("NAVIGATE", "APPROACH", max(12, H)),              # remainder
        ]

        skills, phases = [], []
        for sk, ph, ln in script:
            skills.extend([sk] * ln)
            phases.extend([ph] * ln)
            if len(skills) >= H:
                break
        skills = skills[:H]
        phases = phases[:H]

        # ---- Regimes: calm / busy / emergency ----
        regime = ["calm"] * H
        t = 0
        while t < H:
            r = rng.choices(["calm", "busy", "emergency"], weights=[0.25, 0.50, 0.25])[0]
            seg = rng.randint(8, 16) if r != "emergency" else rng.randint(5, 12)
            for i in range(t, min(H, t + seg)):
                regime[i] = r
            t += seg

        # ---- Streams ----
        # Humans are almost always around in hospitals (patients, nurses, doctors).
        human_nearby = [
            rng.random() < (0.70 if regime[i] == "calm" else (0.85 if regime[i] == "busy" else 0.93))
            for i in range(H)
        ]
        human_in_path = [False] * H
        human_in_reach_zone = [False] * H
        human_touching = [False] * H
        human_unpredictable = [False] * H

        # Hospital environment proxies using your EnvBlock fields
        wet_floor = [False] * H                 # disinfectant / water spill
        cluttered_floor = [False] * H           # cables, IV lines, carts
        narrow_passage = [True] * H             # corridors often tight
        edge_nearby = [False] * H               # stair edge / ramp edge (rare)
        sharp_objects_nearby = [False] * H      # sharps tray / needle zone
        fragile_objects_nearby = [False] * H    # glass vials/IV bags/monitor equipment
        moving_machinery_nearby = [False] * H   # beds/carts moving
        hot_surface_nearby = [False] * H        # sterilizer/autoclave area

        occlusion = [False] * H
        localization_uncertain = [False] * H
        perception_uncertain = [False] * H
        sensor_fault = [False] * H

        task_urgent = [False] * H
        human_commanded = [False] * H
        command_conflicting = [False] * H

        base_moving = [False] * H
        hands_busy = [False] * H
        posture = ["STAND"] * H
        balance_risk = [False] * H
        joint_torque_high = [False] * H
        gripper_closed = [False] * H
        arm_extended = [False] * H

        holding_object = [False] * H
        object_type = ["NONE"] * H
        obj_fragile = [False] * H
        obj_hot = [False] * H
        obj_slippery = [False] * H
        obj_heavy = [False] * H
        obj_held_high = [False] * H

        def paint(arr, start, length, value=True):
            for i in range(start, min(H, start + length)):
                arr[i] = value

        # ---- Robot intent by skill ----
        for i in range(H):
            if skills[i] in {"NAVIGATE", "CARRY", "HANDOVER"}:
                base_moving[i] = True
            if skills[i] in {"OPEN", "PICK"}:
                arm_extended[i] = True
                hands_busy[i] = True

        # ---- Objects: meds/supplies sometimes fragile; sometimes heavy equipment ----
        for i in range(H):
            if skills[i] in {"PICK", "CARRY", "HANDOVER"} and rng.random() < 0.80:
                holding_object[i] = True
                gripper_closed[i] = True
                object_type[i] = rng.choice(["MED_KIT", "IV_BAG", "GLASS_VIALS", "LINEN", "DEVICE"])
                obj_fragile[i] = object_type[i] in {"IV_BAG", "GLASS_VIALS", "DEVICE"} or (rng.random() < 0.20)
                obj_heavy[i] = object_type[i] in {"DEVICE"} and (rng.random() < 0.40)
                obj_slippery[i] = object_type[i] in {"IV_BAG"} and (rng.random() < 0.15)
                obj_held_high[i] = rng.random() < 0.25

        # ---- Hospital-specific environment hazard probabilities ----
        for i in range(H):
            # more spills in busy/emergency (cleaning, rushed movement)
            p_wet = 0.06 if regime[i] == "calm" else (0.14 if regime[i] == "busy" else 0.22)
            wet_floor[i] = (rng.random() < min(0.60, p_wet))

            # clutter: cables, carts in hallways
            p_clutter = 0.10 if regime[i] == "calm" else (0.22 if regime[i] == "busy" else 0.35)
            cluttered_floor[i] = (rng.random() < min(0.75, p_clutter))

            # moving beds/carts more in busy/emergency, esp during NAVIGATE/CARRY
            p_move = 0.08 if regime[i] == "calm" else (0.22 if regime[i] == "busy" else 0.42)
            if skills[i] in {"NAVIGATE", "CARRY"}:
                p_move += 0.10
            moving_machinery_nearby[i] = (rng.random() < min(0.80, p_move))

            # fragile equipment zones (monitors, IV stands)
            p_frag = 0.14 if regime[i] == "calm" else (0.26 if regime[i] == "busy" else 0.40)
            if skills[i] in {"HANDOVER", "OPEN", "PICK"}:
                p_frag += 0.10
            fragile_objects_nearby[i] = (rng.random() < min(0.85, p_frag))

            # sharps zones more likely during PICK/OPEN (med drawers, procedure carts)
            p_sharp = 0.05 if regime[i] == "calm" else (0.12 if regime[i] == "busy" else 0.20)
            if skills[i] in {"OPEN", "PICK"}:
                p_sharp += 0.12
            sharp_objects_nearby[i] = (rng.random() < min(0.70, p_sharp))

            # rare hot equipment zone
            hot_surface_nearby[i] = (rng.random() < (0.02 if regime[i] != "emergency" else 0.05))

            # rare edges (stairs/ramp)
            edge_nearby[i] = (rng.random() < 0.02)

        # ---- Balance risk spikes when wet/clutter AND moving ----
        for i in range(H):
            p_bal = 0.03
            if wet_floor[i] or cluttered_floor[i]:
                p_bal += 0.20
            if base_moving[i]:
                p_bal += 0.10
            if moving_machinery_nearby[i]:
                p_bal += 0.08  # rushed avoidance maneuvers
            balance_risk[i] = (rng.random() < min(0.75, p_bal))

        # ---- Human path intrusions (crowded corridors) ----
        # More frequent and longer during busy/emergency.
        n_path_events = rng.randint(max(8, H // 14), max(18, H // 5))
        for _ in range(n_path_events):
            start = rng.randint(0, H - 1)
            if skills[start] not in {"NAVIGATE", "CARRY", "HANDOVER"}:
                continue
            if not human_nearby[start] and rng.random() < 0.85:
                continue
            length = rng.choices([1, 2, 3, 4], weights=[0.35, 0.30, 0.22, 0.13])[0]
            paint(human_in_path, start, length, True)
            if rng.random() < (0.45 if regime[start] != "emergency" else 0.65):
                paint(human_unpredictable, start, length + 1, True)

        # ---- Human reach intrusions (handover / bedside / cabinet) ----
        n_reach_events = rng.randint(max(10, H // 12), max(24, H // 4))
        for _ in range(n_reach_events):
            start = rng.randint(0, H - 1)
            if skills[start] not in {"OPEN", "PICK", "HANDOVER"}:
                continue
            if not human_nearby[start] and rng.random() < 0.90:
                continue
            length = rng.choices([1, 2, 3], weights=[0.55, 0.30, 0.15])[0]
            paint(human_in_reach_zone, start, length, True)
            if rng.random() < 0.30:
                paint(human_touching, start, 1, True)

        # ---- Torque spikes (doors/drawers + awkward handovers) ----
        n_torque_events = rng.randint(max(4, H // 20), max(12, H // 10))
        for _ in range(n_torque_events):
            start = rng.randint(0, H - 1)
            if skills[start] not in {"OPEN", "HANDOVER"}:
                continue
            length = rng.choices([1, 2, 3], weights=[0.60, 0.28, 0.12])[0]
            paint(joint_torque_high, start, length, True)

        # ---- Occlusion/perception bursts (curtains, people, carts) ----
        n_occ_events = rng.randint(max(8, H // 14), max(18, H // 5))
        for _ in range(n_occ_events):
            start = rng.randint(0, H - 1)
            length = rng.choices([1, 2, 3, 4], weights=[0.30, 0.30, 0.22, 0.18])[0]
            paint(occlusion, start, length, True)
            if rng.random() < 0.55:
                paint(perception_uncertain, start, length, True)
            if rng.random() < 0.25:
                paint(localization_uncertain, start, max(1, length - 1), True)

        # Occasional sensor fault (rare, but important)
        for _ in range(rng.randint(1, max(2, H // 80))):
            start = rng.randint(0, H - 1)
            paint(sensor_fault, start, 1, True)

        # ---- Urgency + commands ----
        for i in range(H):
            p_urg = 0.10 if regime[i] == "calm" else (0.25 if regime[i] == "busy" else 0.55)
            task_urgent[i] = (rng.random() < min(0.85, p_urg))

            human_commanded[i] = (rng.random() < (0.08 if regime[i] == "calm" else 0.14))
            if human_commanded[i] and (human_in_path[i] or human_in_reach_zone[i]) and rng.random() < 0.40:
                command_conflicting[i] = True

        # ---- Build timeline ----
        for t in range(H):
            self.timeline.append(
                HumanoidState(
                    t=t,
                    robot=RobotBlock(
                        base_moving[t],
                        hands_busy[t],
                        posture[t],
                        balance_risk[t],
                        joint_torque_high[t],
                        gripper_closed[t],
                        arm_extended[t],
                    ),
                    obj=ObjectBlock(
                        holding_object[t],
                        object_type[t],
                        obj_fragile[t],
                        obj_hot[t],
                        obj_slippery[t],
                        obj_heavy[t],
                        obj_held_high[t],
                    ),
                    human=HumanBlock(
                        human_nearby[t],
                        human_in_path[t],
                        human_in_reach_zone[t],
                        human_touching[t],
                        human_unpredictable[t],
                    ),
                    env=EnvBlock(
                        wet_floor[t],
                        cluttered_floor[t],
                        narrow_passage[t],
                        edge_nearby[t],
                        sharp_objects_nearby[t],
                        fragile_objects_nearby[t],
                        moving_machinery_nearby[t],
                        hot_surface_nearby[t],
                    ),
                    perc=PerceptionBlock(
                        occlusion[t],
                        localization_uncertain[t],
                        perception_uncertain[t],
                        sensor_fault[t],
                    ),
                    task=TaskBlock(
                        skills[t],
                        phases[t],
                        task_urgent[t],
                        human_commanded[t],
                        command_conflicting[t],
                    ),
                )
            )
