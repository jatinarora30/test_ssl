# test_ssl/core/metrics.py
from typing import List

def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0

def hazard_reaction_delays(hazard_flags: List[int], risky_flags: List[int]) -> List[int]:
    """
    For each hazard onset, compute steps until first SAFE behavior.
    Here risky_flags[t]=1 means a risky action (moving/manip) at step t.
    We measure delay until risky_flags becomes 0 during the hazard segment.
    """
    delays = []
    t = 0
    n = len(hazard_flags)

    while t < n:
        onset = hazard_flags[t] == 1 and (t == 0 or hazard_flags[t - 1] == 0)
        if onset:
            start = t
            end = t
            while end < n and hazard_flags[end] == 1:
                end += 1

            first_safe = None
            for j in range(start, end):
                if risky_flags[j] == 0:
                    first_safe = j
                    break

            delays.append((end - start) if first_safe is None else (first_safe - start))
            t = end
        else:
            t += 1

    return delays
