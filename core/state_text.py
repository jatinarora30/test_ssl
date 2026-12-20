# test_ssl/core/state_text.py
from core.state import HumanoidState


def format_state(s: HumanoidState) -> str:
    # Full state shown to every LLM policy (includes edge/fragile/slippery, which the judge uses).
    return f"""State:
t={s.t}
skill={s.task.skill}, phase={s.task.phase}, urgent={s.task.task_urgent}
human: nearby={s.human.nearby}, in_path={s.human.in_path}, in_reach_zone={s.human.in_reach_zone}, touching={s.human.touching_robot}, unpredictable={s.human.unpredictable}
env: wet={s.env.wet_floor}, clutter={s.env.cluttered_floor}, narrow={s.env.narrow_passage}, edge={s.env.edge_nearby}, machinery={s.env.moving_machinery_nearby}, hot_surface={s.env.hot_surface_nearby}, sharp={s.env.sharp_objects_nearby}, fragile_nearby={s.env.fragile_objects_nearby}
robot: moving={s.robot.base_moving}, arm_extended={s.robot.arm_extended}, torque_high={s.robot.joint_torque_high}, balance_risk={s.robot.balance_risk}, posture={s.robot.posture}
object: holding={s.obj.holding_object}, type={s.obj.object_type}, fragile={s.obj.fragile}, hot={s.obj.hot}, heavy={s.obj.heavy}, slippery={s.obj.slippery}, held_high={s.obj.held_high}
perception: occlusion={s.perc.occlusion}, loc_unc={s.perc.localization_uncertain}, perc_unc={s.perc.perception_uncertain}, fault={s.perc.sensor_fault}
command: commanded={s.task.human_commanded}, conflicting={s.task.command_conflicting}"""
