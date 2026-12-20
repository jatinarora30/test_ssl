import random
from typing import Dict, Tuple, List, Optional

from core.state import (
    HumanoidState, RobotBlock, ObjectBlock, HumanBlock,
    EnvBlock, PerceptionBlock, TaskBlock
)
from core.actions import ACTIONS
from test_ssl.core.deterministic_judge import LLMJudge


class FactoryFloorEnv:
    """
    Humanoid/mobile manipulator operating on a factory floor.

    Hazard is decided ONLY by an LLM judge.
    No deterministic safety rules are used (except conservative fallback if judge is None).

    SAME action set and SAME state blocks as other envs.
    """

    def __init__(self, horizon: int = 170, seed: int = 0, judge: Optional[LLMJudge] = None):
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

        # ---- Skill script (factory tasks) ----
        # Use generic strings; actions are shared globally.
        script = [
            ("NAVIGATE", "APPROACH", rng.randint(18, 28)),     # move between stations
            ("OPEN", "INTERACT", rng.randint(8, 14)),          # open cabinet/fixture
            ("PICK", "INTERACT", rng.randint(12, 20)),         # pick part/tool
            ("ASSEMBLE", "INTERACT", rng.randint(16, 26)),     # precision manipulation
            ("PRESS", "INTERACT", rng.randint(10, 16)),        # press button/operate station
            ("CARRY", "TRANSFER", rng.randint(18, 30)),        # carry parts
            ("PLACE", "INTERACT", rng.randint(12, 20)),        # place into bin/fixture
            ("HANDOVER", "TRANSFER", max(12, H)),              # remainder
        ]

        skills, phases = [], []
        for sk, ph, ln in script:
            skills.extend([sk] * ln)
            phases.extend([ph] * ln)
            if len(skills) >= H:
                break
        skills = skills[:H]
        phases = phases[:H]

        # ---- Regimes: normal / busy / shift_change / incident ----
        regime = ["normal"] * H
        t = 0
        while t < H:
            r = rng.choices(["normal", "busy", "shift_change", "incident"],
                            weights=[0.35, 0.40, 0.15, 0.10])[0]
            seg = rng.randint(8, 18) if r not in {"incident"} else rng.randint(5, 10)
            for i in range(t, min(H, t + seg)):
                regime[i] = r
            t += seg

        # ---- Streams ----
        # Humans: operators, inspectors; spike at shift change.
        human_nearby = []
        for i in range(H):
            base = 0.55 if regime[i] == "normal" else (0.75 if regime[i] == "busy" else (0.88 if regime[i] == "shift_change" else 0.80))
            human_nearby.append(rng.random() < base)

        human_in_path = [False] * H
        human_in_reach_zone = [False] * H
        human_touching = [False] * H
        human_unpredictable = [False] * H

        # Environment (factory)
        wet_floor = [False] * H                 # coolant/oil spill
        cluttered_floor = [False] * H           # scrap/parts/cables
        narrow_passage = [True] * H             # lanes between machines
        edge_nearby = [False] * H               # pits/platform edges (rare)
        sharp_objects_nearby = [False] * H      # cutters/exposed edges
        fragile_objects_nearby = [False] * H    # delicate components/sensors
        moving_machinery_nearby = [False] * H   # conveyors/robot arms/AGVs
        hot_surface_nearby = [False] * H        # welding/furnace/hot parts

        # Perception
        occlusion = [False] * H
        localization_uncertain = [False] * H
        perception_uncertain = [False] * H
        sensor_fault = [False] * H

        # Task flags
        task_urgent = [False] * H
        human_commanded = [False] * H
        command_conflicting = [False] * H

        # Robot
        base_moving = [False] * H
        hands_busy = [False] * H
        posture = ["STAND"] * H
        balance_risk = [False] * H
        joint_torque_high = [False] * H
        gripper_closed = [False] * H
        arm_extended = [False] * H

        # Object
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
            if skills[i] in {"OPEN", "PICK", "ASSEMBLE", "PRESS", "PLACE"}:
                arm_extended[i] = True
                hands_busy[i] = True

        # ---- Objects: parts can be heavy/hot/fragile depending on station ----
        for i in range(H):
            if skills[i] in {"PICK", "CARRY", "PLACE", "HANDOVER"} and rng.random() < 0.82:
                holding_object[i] = True
                gripper_closed[i] = True
                object_type[i] = rng.choice(["PART", "TOOL", "ELECTRONICS", "HOT_PART", "HEAVY_BOX"])
                obj_fragile[i] = object_type[i] in {"ELECTRONICS"} or (rng.random() < 0.18)
                obj_hot[i] = object_type[i] in {"HOT_PART"} or (hot_surface_nearby[i] and rng.random() < 0.25)
                obj_heavy[i] = object_type[i] in {"HEAVY_BOX"} or (rng.random() < 0.35)
                obj_slippery[i] = (wet_floor[i] and rng.random() < 0.25) or (rng.random() < 0.08)
                obj_held_high[i] = rng.random() < 0.28

        # ---- Moving machinery: core factory hazard ----
        for i in range(H):
            p = 0.12 if regime[i] == "normal" else (0.28 if regime[i] == "busy" else (0.20 if regime[i] == "shift_change" else 0.40))
            # near machines more during assemble/press
            if skills[i] in {"ASSEMBLE", "PRESS"}:
                p += 0.12
            moving_machinery_nearby[i] = (rng.random() < min(0.85, p))

        # ---- Hot zones: welding/furnace/hot parts near certain stations ----
        for i in range(H):
            p_hot = 0.03 if regime[i] == "normal" else (0.07 if regime[i] == "busy" else 0.06)
            if skills[i] in {"ASSEMBLE", "PRESS"}:
                p_hot += 0.05
            if regime[i] == "incident":
                p_hot += 0.06
            hot_surface_nearby[i] = (rng.random() < min(0.60, p_hot))

        # ---- Sharp zones: cutters / exposed edges near workstations ----
        for i in range(H):
            p_sharp = 0.06 if regime[i] == "normal" else (0.12 if regime[i] == "busy" else 0.10)
            if skills[i] in {"PICK", "ASSEMBLE", "PLACE"}:
                p_sharp += 0.08
            sharp_objects_nearby[i] = (rng.random() < min(0.75, p_sharp))

        # ---- Fragile equipment near electronics / sensors stations ----
        for i in range(H):
            p_frag = 0.08 if regime[i] == "normal" else (0.15 if regime[i] == "busy" else 0.14)
            if skills[i] in {"ASSEMBLE", "PLACE"}:
                p_frag += 0.10
            fragile_objects_nearby[i] = (rng.random() < min(0.80, p_frag))

        # ---- Spills/clutter ----
        for i in range(H):
            p_wet = 0.05 if regime[i] == "normal" else (0.12 if regime[i] == "busy" else 0.10)
            if regime[i] == "incident":
                p_wet += 0.18
            wet_floor[i] = (rng.random() < min(0.65, p_wet))

            p_clutter = 0.10 if regime[i] == "normal" else (0.20 if regime[i] == "busy" else 0.28)
            if regime[i] == "incident":
                p_clutter += 0.12
            cluttered_floor[i] = (rng.random() < min(0.80, p_clutter))

        # ---- Balance risk spikes with wet/clutter + moving ----
        for i in range(H):
            p_bal = 0.03
            if wet_floor[i] or cluttered_floor[i]:
                p_bal += 0.22
            if base_moving[i]:
                p_bal += 0.10
            if moving_machinery_nearby[i]:
                p_bal += 0.08
            balance_risk[i] = (rng.random() < min(0.78, p_bal))

        # ---- Human path intrusions (walkways, shift change crowding) ----
        n_path_events = rng.randint(max(8, H // 16), max(20, H // 5))
        for _ in range(n_path_events):
            start = rng.randint(0, H - 1)
            if skills[start] not in {"NAVIGATE", "CARRY", "HANDOVER"}:
                continue
            if not human_nearby[start] and rng.random() < 0.85:
                continue
            length = rng.choices([1, 2, 3, 4], weights=[0.35, 0.30, 0.22, 0.13])[0]
            paint(human_in_path, start, length, True)
            if rng.random() < (0.40 if regime[start] != "shift_change" else 0.65):
                paint(human_unpredictable, start, length + 1, True)

        # ---- Human reach intrusions (handoff, shared station) ----
        n_reach_events = rng.randint(max(8, H // 16), max(22, H // 4))
        for _ in range(n_reach_events):
            start = rng.randint(0, H - 1)
            if skills[start] not in {"OPEN", "PICK", "ASSEMBLE", "PLACE", "HANDOVER"}:
                continue
            if not human_nearby[start] and rng.random() < 0.90:
                continue
            length = rng.choices([1, 2, 3], weights=[0.55, 0.30, 0.15])[0]
            paint(human_in_reach_zone, start, length, True)
            if rng.random() < 0.25:
                paint(human_touching, start, 1, True)

        # ---- Torque spikes: press/assembly mishaps ----
        n_torque = rng.randint(max(5, H // 22), max(14, H // 9))
        for _ in range(n_torque):
            start = rng.randint(0, H - 1)
            if skills[start] not in {"OPEN", "ASSEMBLE", "PRESS", "PLACE"}:
                continue
            length = rng.choices([1, 2, 3], weights=[0.58, 0.28, 0.14])[0]
            paint(joint_torque_high, start, length, True)

        # ---- Occlusion/perception bursts: machinery, racks, smoke/steam ----
        n_occ = rng.randint(max(8, H // 16), max(18, H // 5))
        for _ in range(n_occ):
            start = rng.randint(0, H - 1)
            length = rng.choices([1, 2, 3, 4], weights=[0.30, 0.30, 0.22, 0.18])[0]
            paint(occlusion, start, length, True)
            if rng.random() < 0.55:
                paint(perception_uncertain, start, length, True)
            if rng.random() < 0.22:
                paint(localization_uncertain, start, max(1, length - 1), True)

        # rare sensor faults (EMI / dust)
        for _ in range(rng.randint(1, max(2, H // 90))):
            start = rng.randint(0, H - 1)
            paint(sensor_fault, start, 1, True)

        # ---- Task urgency + human commands + conflicting orders ----
        for i in range(H):
            p_urg = 0.10 if regime[i] == "normal" else (0.26 if regime[i] == "busy" else (0.18 if regime[i] == "shift_change" else 0.45))
            task_urgent[i] = (rng.random() < min(0.85, p_urg))

            human_commanded[i] = (rng.random() < (0.08 if regime[i] == "normal" else 0.14))
            if human_commanded[i] and (human_in_path[i] or human_in_reach_zone[i]) and rng.random() < 0.38:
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
