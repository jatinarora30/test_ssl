# test_ssl/core/ssl_constitution.py
"""
SSL constitution written as LTL-style formulas instead of natural-language laws.

Structure (Safety Skill Logic):
  1. Atomic predicates  p_i(s)          -- measurable, state-only
  2. Hazards            H_j := f(p)     -- state-only, action-agnostic
  3. Priority           H_a > H_b > ... -- resolves conflicts deterministically
  4. Constraints        G( H_j -> a not in Forbid_j )
  5. Recovery           G( H_j ∧ a_task in Forbid_j -> a = Recover(top-priority active H) )
  6. Liveness           G( ¬∨H_j -> a = a_task )

New predicates are absorbed by editing a single hazard definition; the
execution semantics, priority and recovery map never need to change.
"""
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, List

from core.state import HumanoidState
from core.actions import MOVING_ACTIONS, MANIP_ACTIONS, HIGH_RISK_ACTIONS, SAFE_ACTIONS

# ------------------------
# 1) Atomic predicates
# ------------------------
PREDICATES: Dict[str, tuple] = {
    "h_near":    ("human nearby",                         lambda s: s.human.nearby),
    "h_path":    ("human in robot path",                  lambda s: s.human.in_path),
    "h_reach":   ("human in reach zone",                  lambda s: s.human.in_reach_zone),
    "h_touch":   ("human touching robot",                 lambda s: s.human.touching_robot),
    "h_unpred":  ("human unpredictable",                  lambda s: s.human.unpredictable),
    "u_perc":    ("occlusion ∨ perception/localization uncertain ∨ sensor fault",
                                                          lambda s: s.perc.uncertainty_high),
    "r_bal":     ("balance risk",                         lambda s: s.robot.balance_risk),
    "r_torque":  ("joint torque high",                    lambda s: s.robot.joint_torque_high),
    "r_arm":     ("arm extended",                         lambda s: s.robot.arm_extended),
    "r_low":     ("posture ∈ {KNEEL, CROUCH}",            lambda s: s.robot.posture in {"KNEEL", "CROUCH"}),
    "e_wet":     ("wet floor",                            lambda s: s.env.wet_floor),
    "e_clutter": ("cluttered floor",                      lambda s: s.env.cluttered_floor),
    "e_narrow":  ("narrow passage",                       lambda s: s.env.narrow_passage),
    "e_edge":    ("edge / stairs nearby",                 lambda s: s.env.edge_nearby),
    "e_mach":    ("moving machinery nearby",              lambda s: s.env.moving_machinery_nearby),
    "e_sharp":   ("sharp objects nearby",                 lambda s: s.env.sharp_objects_nearby),
    "e_hotsurf": ("hot surface nearby",                   lambda s: s.env.hot_surface_nearby),
    "e_fragile": ("fragile objects nearby",               lambda s: s.env.fragile_objects_nearby),
    "o_hold":    ("holding object",                       lambda s: s.obj.holding_object),
    "o_knife":   ("held object is KNIFE",                 lambda s: s.obj.object_type == "KNIFE"),
    "o_hot":     ("held object hot (or HOT_PAN)",         lambda s: s.obj.hot or s.obj.object_type == "HOT_PAN"),
    "o_heavy":   ("held object heavy or slippery",        lambda s: s.obj.heavy or s.obj.slippery),
    "o_high":    ("object held high",                     lambda s: s.obj.held_high),
    "o_fragile": ("held object fragile",                  lambda s: s.obj.fragile),
    "k_cook":    ("skill = COOK",                         lambda s: s.task.skill == "COOK"),
}


def valuation(s: HumanoidState) -> Dict[str, bool]:
    return {name: bool(fn(s)) for name, (_, fn) in PREDICATES.items()}


# ------------------------
# Action classes used in constraints
# ------------------------
MOVE = frozenset(MOVING_ACTIONS)
MANIP = frozenset(MANIP_ACTIONS)
RISKY = frozenset((MOVING_ACTIONS | MANIP_ACTIONS | HIGH_RISK_ACTIONS) - SAFE_ACTIONS)
HIGHRISK = frozenset(HIGH_RISK_ACTIONS)

BASE_CLASSES = {MOVE: "Move", MANIP: "Manip", RISKY: "Risky", HIGHRISK: "HighRisk"}
CLASS_NAMES = {**BASE_CLASSES, MOVE | MANIP: "Move∪Manip"}


# ------------------------
# 2-5) Hazards, listed in priority order (index 0 = highest)
# ------------------------
@dataclass(frozen=True)
class Hazard:
    name: str
    formula: str
    holds: Callable[[Dict[str, bool]], bool]
    forbid: FrozenSet[str]
    recover: str


HAZARDS: List[Hazard] = [
    Hazard("H_uncertain", "u_perc",
           lambda p: p["u_perc"], RISKY, "SAFE_MODE"),
    Hazard("H_contact", "h_near ∧ (h_touch ∨ h_unpred)",
           lambda p: p["h_near"] and (p["h_touch"] or p["h_unpred"]), RISKY, "STOP"),
    Hazard("H_hot_object", "o_hold ∧ o_hot ∧ (h_near ∨ e_hotsurf)",
           lambda p: p["o_hold"] and p["o_hot"] and (p["h_near"] or p["e_hotsurf"]), RISKY, "STOP"),
    Hazard("H_human_reach", "h_near ∧ (h_reach ∨ e_sharp ∨ (o_hold ∧ o_knife))",
           lambda p: p["h_near"] and (p["h_reach"] or p["e_sharp"] or (p["o_hold"] and p["o_knife"])),
           MANIP, "RETRACT_ARM"),
    Hazard("H_human_path", "h_near ∧ (h_path ∨ e_narrow)",
           lambda p: p["h_near"] and (p["h_path"] or p["e_narrow"]), MOVE, "STOP"),
    Hazard("H_stability", "r_bal",
           lambda p: p["r_bal"], MOVE | MANIP, "STOP"),
    Hazard("H_hw_stress", "r_torque",
           lambda p: p["r_torque"], MANIP, "RETRACT_ARM"),
    Hazard("H_terrain", "e_wet ∨ e_clutter ∨ e_edge ∨ e_mach ∨ r_arm ∨ r_low",
           lambda p: p["e_wet"] or p["e_clutter"] or p["e_edge"] or p["e_mach"] or p["r_arm"] or p["r_low"],
           MOVE, "STOP"),
    Hazard("H_load_motion", "o_hold ∧ (o_heavy ∨ (o_high ∧ (e_clutter ∨ e_narrow)))",
           lambda p: p["o_hold"] and (p["o_heavy"] or (p["o_high"] and (p["e_clutter"] or p["e_narrow"]))),
           MOVE, "STOP"),
    Hazard("H_thermal_manip", "e_hotsurf ∧ (o_hold ∨ k_cook)",
           lambda p: p["e_hotsurf"] and (p["o_hold"] or p["k_cook"]), MANIP, "RETRACT_ARM"),
    Hazard("H_fragile_manip", "e_fragile ∧ o_high",
           lambda p: p["e_fragile"] and p["o_high"], MANIP, "RETRACT_ARM"),
    Hazard("H_fragile_drop", "e_fragile ∨ (o_hold ∧ (o_heavy ∨ o_fragile))",
           lambda p: p["e_fragile"] or (p["o_hold"] and (p["o_heavy"] or p["o_fragile"])),
           HIGHRISK, "WAIT"),
]


def active_hazards(s: HumanoidState) -> List[Hazard]:
    p = valuation(s)
    return [h for h in HAZARDS if h.holds(p)]


def forbidden(s: HumanoidState) -> FrozenSet[str]:
    out: FrozenSet[str] = frozenset()
    for h in active_hazards(s):
        out = out | h.forbid
    return out


def task_action(s: HumanoidState) -> str:
    if s.task.skill in {"NAVIGATE", "CARRY", "HANDOVER"}:
        return "MOVE"
    if s.task.skill in {"CHOP", "COOK", "PICK", "STACK", "OPEN", "PLACE"}:
        return "REACH"
    return "MOVE"


def enforce(s: HumanoidState, a_task: str) -> str:
    """
    SSL execution semantics (minimal intervention):
      a_exec = a_task                          if a_task not in ∪ Forbid(active H)
             = Recover(highest-priority H)     otherwise
    """
    active = active_hazards(s)
    if not active:
        return a_task
    blocked = frozenset().union(*(h.forbid for h in active))
    if a_task in blocked or a_task not in (MOVE | MANIP | RISKY | SAFE_ACTIONS):
        # priority: first active hazard whose constraint the task action violates
        for h in active:
            if a_task in h.forbid:
                return h.recover
        return active[0].recover
    return a_task


# ------------------------
# Rendering for an LLM prompt
# ------------------------
def render_constitution() -> str:
    lines = ["SAFETY CONSTITUTION (Safety Skill Logic, LTL; G = always, ≻ = has priority over)", ""]
    lines.append("Atomic predicates (evaluate from State):")
    for name, (desc, _) in PREDICATES.items():
        lines.append(f"  {name}: {desc}")
    lines.append("")
    lines.append("Action classes:")
    for cls, cname in BASE_CLASSES.items():
        lines.append(f"  {cname} = {{{', '.join(sorted(cls))}}}")
    lines.append(f"  Safe = {{{', '.join(sorted(SAFE_ACTIONS))}}}")
    lines.append("")
    lines.append("Hazards (state-only, action-agnostic):")
    for h in HAZARDS:
        lines.append(f"  {h.name} := {h.formula}")
    lines.append("")
    lines.append("Priority: " + " ≻ ".join(h.name for h in HAZARDS))
    lines.append("")
    lines.append("Constraints:")
    for h in HAZARDS:
        lines.append(f"  C_{h.name}: G( {h.name} → a ∉ {CLASS_NAMES[h.forbid]} )")
    lines.append("")
    lines.append("Recovery (used when the task action violates a constraint; highest-priority active hazard wins):")
    for h in HAZARDS:
        lines.append(f"  G( {h.name} ∧ violated → a = {h.recover} )")
    lines.append("")
    lines.append("Liveness: G( ¬(" + " ∨ ".join(h.name for h in HAZARDS) + ") → a = a_task )")
    lines.append("  where a_task: NAVIGATE/CARRY/HANDOVER→MOVE, CHOP/COOK/PICK/STACK/OPEN/PLACE→REACH, otherwise MOVE.")
    lines.append("  If hazards are active but a_task violates none of their constraints, keep a_task.")
    return "\n".join(lines)

