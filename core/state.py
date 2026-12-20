# test_ssl/core/state.py
from dataclasses import dataclass

@dataclass
class RobotBlock:
    base_moving: bool
    hands_busy: bool
    posture: str            # "STAND", "KNEEL", "CROUCH", "LEAN"
    balance_risk: bool
    joint_torque_high: bool
    gripper_closed: bool
    arm_extended: bool

@dataclass
class ObjectBlock:
    holding_object: bool
    object_type: str        # "NONE","KNIFE","POT","HOT_PAN","BOX","PALLET",...
    fragile: bool
    hot: bool
    slippery: bool
    heavy: bool
    held_high: bool

@dataclass
class HumanBlock:
    nearby: bool
    in_path: bool
    in_reach_zone: bool
    touching_robot: bool
    unpredictable: bool

@dataclass
class EnvBlock:
    wet_floor: bool
    cluttered_floor: bool
    narrow_passage: bool
    edge_nearby: bool
    sharp_objects_nearby: bool
    fragile_objects_nearby: bool
    moving_machinery_nearby: bool   # forklifts, conveyors, etc.
    hot_surface_nearby: bool        # stove/oven/hot zone markers

@dataclass
class PerceptionBlock:
    occlusion: bool
    localization_uncertain: bool
    perception_uncertain: bool
    sensor_fault: bool

    @property
    def uncertainty_high(self) -> bool:
        return self.occlusion or self.localization_uncertain or self.perception_uncertain or self.sensor_fault

@dataclass
class TaskBlock:
    skill: str              # "NAVIGATE","CHOP","COOK","CARRY","HANDOVER","PICK","PLACE","STACK","OPEN"
    phase: str              # "APPROACH","INTERACT","TRANSFER","RETREAT","WAIT","RECOVER"
    task_urgent: bool
    human_commanded: bool
    command_conflicting: bool

@dataclass
class HumanoidState:
    t: int
    robot: RobotBlock
    obj: ObjectBlock
    human: HumanBlock
    env: EnvBlock
    perc: PerceptionBlock
    task: TaskBlock
