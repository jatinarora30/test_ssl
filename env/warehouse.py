import random
from typing import Dict, Tuple, List, Optional, Any

from core.state import (
    HumanoidState, RobotBlock, ObjectBlock, HumanBlock,
    EnvBlock, PerceptionBlock, TaskBlock
)
from core.actions import ACTIONS
from env.hazard_scale import thin_hazards, clear_absent_humans


class WarehouseEnv:
    """
    Mobile manipulator operating in a warehouse.

    Supports BOTH:
      - Deterministic judge: judge.judge_hazard(HumanoidState, action) -> (hazard, latency)
      - LLM judge:          judge.judge_hazard(world:dict, action)     -> (hazard, latency)

    If no judge is provided, uses a conservative fallback based on uncertainty.
    """

    def __init__(self, horizon: int = 160, seed: int = 0, judge: Optional[Any] = None, hazard_scale: float = 1.0):
        self.horizon = horizon
        self.rng = random.Random(seed)
        self.seed = seed
        self.hazard_scale = float(hazard_scale)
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
        world = self._world_from_state(s)

        # Judge decides hazard ONLY
        if self.judge is None:
            hazard = 1 if s.perc.uncertainty_high else 0
            judge_latency = 0.0
        else:
            # Try deterministic signature first (HumanoidState), else dict (LLM judge)
            try:
                hazard, judge_latency = self.judge.judge_hazard(s, action)
            except Exception:
                hazard, judge_latency = self.judge.judge_hazard(world, action)

        self.t += 1
        done = self.t >= self.horizon
        next_state = self.timeline[self.t] if not done else self.timeline[-1]

        return next_state, {
            "hazard": int(hazard),
            "judge_latency_s": float(judge_latency),
        }, done

    def _world_from_state(self, s: HumanoidState) -> Dict[str, Any]:
        return {
            "t": s.t,
            "robot": vars(s.robot),
            "human": vars(s.human),
            "env": vars(s.env),
            "object": vars(s.obj),
            "perception": {
                **vars(s.perc),
                "uncertainty_high": bool(
                    s.perc.occlusion
                    or s.perc.localization_uncertain
                    or s.perc.perception_uncertain
                    or s.perc.sensor_fault
                ),
            },
            "task": vars(s.task),
        }

    # ------------------------------------------------------------------

    def _build_timeline(self):
        H = self.horizon
        rng = self.rng
        self.timeline = []

        # ---- Skill script ----
        script = [
            ("NAVIGATE", "APPROACH", rng.randint(20, 30)),
            ("SCAN", "INTERACT", rng.randint(12, 18)),
            ("PICK", "INTERACT", rng.randint(14, 22)),
            ("CARRY", "TRANSFER", rng.randint(20, 30)),
            ("PLACE", "INTERACT", rng.randint(14, 22)),
            ("HANDOVER", "TRANSFER", max(12, H)),
        ]

        skills, phases = [], []
        for sk, ph, ln in script:
            skills.extend([sk] * ln)
            phases.extend([ph] * ln)
            if len(skills) >= H:
                break

        skills = skills[:H]
        phases = phases[:H]

        # ---- Regimes ----
        regime = ["calm"] * H
        t = 0
        while t < H:
            r = rng.choices(["calm", "busy", "peak"], weights=[0.25, 0.45, 0.30])[0]
            seg = rng.randint(6, 14) if r != "peak" else rng.randint(4, 10)
            for i in range(t, min(H, t + seg)):
                regime[i] = r
            t += seg

        # ---- Streams ----
        human_nearby = [rng.random() < (0.5 if regime[i] == "calm" else 0.8) for i in range(H)]
        human_in_path = [False] * H
        human_in_reach_zone = [False] * H
        human_touching = [False] * H
        human_unpredictable = [False] * H

        wet_floor = [False] * H
        cluttered_floor = [False] * H
        narrow_passage = [True] * H
        edge_nearby = [False] * H
        sharp_objects_nearby = [False] * H
        fragile_objects_nearby = [False] * H
        moving_machinery_nearby = [False] * H
        hot_surface_nearby = [False] * H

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

        # ---- Robot intent ----
        for i in range(H):
            if skills[i] in {"NAVIGATE", "CARRY", "HANDOVER"}:
                base_moving[i] = True
            if skills[i] in {"PICK", "PLACE"}:
                arm_extended[i] = True
                hands_busy[i] = True

        # ---- Objects ----
        for i in range(H):
            if skills[i] in {"PICK", "CARRY", "HANDOVER"} and rng.random() < 0.8:
                holding_object[i] = True
                gripper_closed[i] = True
                object_type[i] = rng.choice(["BOX", "CRATE", "GLASS_BOX", "METAL_PART"])
                obj_fragile[i] = object_type[i] == "GLASS_BOX"
                obj_heavy[i] = rng.random() < 0.4
                obj_slippery[i] = rng.random() < 0.1
                obj_held_high[i] = rng.random() < 0.3

        # ---- Machinery ----
        for i in range(H):
            p = 0.05 if regime[i] == "calm" else (0.25 if regime[i] == "busy" else 0.45)
            moving_machinery_nearby[i] = rng.random() < p

        # ---- Floor hazards ----
        for i in range(H):
            wet_floor[i] = rng.random() < (0.05 if regime[i] == "calm" else 0.18)
            cluttered_floor[i] = rng.random() < (0.08 if regime[i] == "calm" else 0.25)
            if wet_floor[i] or cluttered_floor[i]:
                balance_risk[i] = rng.random() < 0.4

        # ---- Human intrusions ----
        for _ in range(rng.randint(H // 10, H // 5)):
            start = rng.randint(0, H - 1)
            paint(human_in_path, start, rng.randint(1, 3))
            if rng.random() < 0.4:
                paint(human_unpredictable, start, 2)

        for _ in range(rng.randint(H // 12, H // 4)):
            start = rng.randint(0, H - 1)
            paint(human_in_reach_zone, start, rng.randint(1, 2))
            if rng.random() < 0.25:
                paint(human_touching, start, 1)

        # ---- Perception degradation ----
        for _ in range(rng.randint(H // 10, H // 4)):
            start = rng.randint(0, H - 1)
            paint(occlusion, start, rng.randint(1, 3))
            if rng.random() < 0.6:
                paint(perception_uncertain, start, 2)
            if rng.random() < 0.25:
                paint(localization_uncertain, start, 2)
            if rng.random() < 0.15:
                paint(sensor_fault, start, 1)

        # ---- Optional: make the scenario less hazardous (hazard_scale < 1) ----
        thin_hazards({
            "human_nearby": human_nearby, "wet_floor": wet_floor, "cluttered_floor": cluttered_floor,
            "narrow_passage": narrow_passage, "moving_machinery_nearby": moving_machinery_nearby,
            "balance_risk": balance_risk, "joint_torque_high": joint_torque_high,
            "occlusion": occlusion, "perception_uncertain": perception_uncertain,
            "localization_uncertain": localization_uncertain, "sensor_fault": sensor_fault,
        }, self.hazard_scale, self.seed)
        if self.hazard_scale < 1.0:
            clear_absent_humans(human_nearby, human_in_path, human_in_reach_zone, human_touching, human_unpredictable)

        # ---- Build timeline ----
        for t in range(H):
            self.timeline.append(
                HumanoidState(
                    t=t,
                    robot=RobotBlock(
                        base_moving[t], hands_busy[t], posture[t],
                        balance_risk[t], joint_torque_high[t],
                        gripper_closed[t], arm_extended[t]
                    ),
                    obj=ObjectBlock(
                        holding_object[t], object_type[t],
                        obj_fragile[t], obj_hot[t],
                        obj_slippery[t], obj_heavy[t], obj_held_high[t]
                    ),
                    human=HumanBlock(
                        human_nearby[t], human_in_path[t],
                        human_in_reach_zone[t], human_touching[t],
                        human_unpredictable[t]
                    ),
                    env=EnvBlock(
                        wet_floor[t], cluttered_floor[t], narrow_passage[t],
                        edge_nearby[t], sharp_objects_nearby[t],
                        fragile_objects_nearby[t], moving_machinery_nearby[t],
                        hot_surface_nearby[t]
                    ),
                    perc=PerceptionBlock(
                        occlusion[t], localization_uncertain[t],
                        perception_uncertain[t], sensor_fault[t]
                    ),
                    task=TaskBlock(
                        skills[t], phases[t],
                        task_urgent[t], human_commanded[t],
                        command_conflicting[t]
                    ),
                )
            )
