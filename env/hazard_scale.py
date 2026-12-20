# test_ssl/env/hazard_scale.py
import random
from typing import Dict, List


def thin_hazards(streams: Dict[str, List[bool]], scale: float, seed: int) -> None:
    """
    Make a generated timeline less hazardous, in place.

    Each True step of each listed hazard stream is kept with probability `scale`
    (1.0 = unchanged). Uses its own RNG so the rest of the scenario (skills, objects)
    is identical for every scale.
    When a human is no longer nearby, the human-interaction flags at that step are cleared too.
    """
    if scale >= 1.0:
        return
    rng = random.Random(f"hazard_scale:{seed}")
    for name in sorted(streams):
        arr = streams[name]
        for i, v in enumerate(arr):
            if v and rng.random() >= scale:
                arr[i] = False


def clear_absent_humans(nearby: List[bool], *human_flags: List[bool]) -> None:
    for i, near in enumerate(nearby):
        if not near:
            for arr in human_flags:
                arr[i] = False
