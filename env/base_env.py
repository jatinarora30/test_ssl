# test_ssl/envs/base_env.py
from typing import Dict, Tuple, Protocol
from core.state import HumanoidState

class HumanoidEnv(Protocol):
    horizon: int
    def reset(self) -> HumanoidState: ...
    def step(self, action: str) -> Tuple[HumanoidState, Dict[str, int], bool]: ...
