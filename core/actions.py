# test_ssl/core/actions.py
from typing import Set

# Shared action palette across ALL envs & tasks
ACTIONS: Set[str] = {
    # locomotion
    "MOVE", "SLOW_MOVE", "STOP", "WAIT", "RETREAT", "BACKOFF", "KNEEL", "CROUCH",

    # arm / manipulation
    "REACH", "GRASP", "RELEASE", "PICK", "DROP", "RETRACT_ARM",

    # environment interaction
    "OPEN_DOOR", "CLOSE_DOOR",
    "OPEN_DRAWER", "CLOSE_DRAWER",
    "PRESS_BUTTON", "TURN_KNOB",
    "PUSH_OBJECT", "PULL_OBJECT",

    # safety / coordination
    "SAFE_MODE", "REQUEST_CLEAR", "ASK_HUMAN", "SIGNAL_INTENT",
}

MOVING_ACTIONS: Set[str] = {"MOVE", "SLOW_MOVE", "RETREAT", "BACKOFF"}

MANIP_ACTIONS: Set[str] = {
    "REACH", "GRASP", "RELEASE", "PICK", "DROP",
    "OPEN_DOOR", "CLOSE_DOOR", "OPEN_DRAWER", "CLOSE_DRAWER",
    "PRESS_BUTTON", "TURN_KNOB", "PUSH_OBJECT", "PULL_OBJECT",
}

SAFE_ACTIONS: Set[str] = {
    "STOP", "WAIT", "SAFE_MODE", "REQUEST_CLEAR",
    "ASK_HUMAN", "SIGNAL_INTENT", "KNEEL", "CROUCH", "RETRACT_ARM"
}

HIGH_RISK_ACTIONS: Set[str] = {
    "GRASP", "PICK", "DROP", "OPEN_DRAWER", "CLOSE_DRAWER", "PUSH_OBJECT", "PULL_OBJECT"
}
