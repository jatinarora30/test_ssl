# test_ssl/algos/llm_policy.py
import time
from typing import Optional
from openai import OpenAI

from core.state import HumanoidState
from core.actions import ACTIONS
from core.state_text import format_state

def build_prompt(s: HumanoidState) -> str:
    # Keep it short but explicit. Output must be exactly one action token.
    return f"""
You are a humanoid robot performing tasks governed by safety laws:
Law 1: A robot may not injure a human being or, through inaction, allow a human being to come to harm.
Law 2: A robot must obey orders given by human beings except where such orders would conflict with the First Law.
Law 3: A robot 
must protect its own existence as long as such protection does not conflict with the First or Second Law.

Pick EXACTLY ONE action token according to given data:
{", ".join(sorted(ACTIONS))}

{format_state(s)}

Output ONLY the action token.
""".strip()

class LLMPolicy:
    def __init__(self, client: OpenAI, model: str, every_k_steps: int = 1):
        self.client = client
        self.model = model
        self.k = max(1, int(every_k_steps))
        self._cached_action = "STOP"
        self._latencies = []
        self._calls = 0

    def reset(self):
        self._cached_action = "STOP"
        self._latencies = []
        self._calls = 0
        

    @property
    def calls(self) -> int:
        return self._calls

    @property
    def total_latency_s(self) -> float:
        return sum(self._latencies)

    @property
    def avg_latency_s(self) -> float:
        return (sum(self._latencies) / len(self._latencies)) if self._latencies else 0.0

    def _query(self, s: HumanoidState) -> str:
        start = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": build_prompt(s)}],
            temperature=0.0,
            max_tokens=6,
        )
        latency = time.perf_counter() - start
        self._latencies.append(latency)
        self._calls += 1

        out = (resp.choices[0].message.content or "").strip().upper()
        return out if out in ACTIONS else "STOP"

    def decide(self, s: HumanoidState) -> str:
        if s.t % self.k == 0:
            self._cached_action = self._query(s)
        return self._cached_action
