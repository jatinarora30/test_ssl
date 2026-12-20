# test_ssl/algos/llm_file_constitution_policy.py
import time
from openai import OpenAI

from core.state import HumanoidState
from core.actions import ACTIONS
from core.state_text import format_state


def load_constitution(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        text = "\n".join(line for line in f.read().splitlines() if not line.lstrip().startswith("#")).strip()
    if not text:
        raise ValueError(f"{path} has no constitution text yet (only '#' comment lines)")
    # join a bare "N." line with the rule that follows it (as pasted from the paper)
    lines, pending = [], None
    for line in (l.strip() for l in text.splitlines()):
        if not line:
            continue
        if line.rstrip(".").isdigit():
            pending = line
        elif pending:
            lines.append(f"{pending} {line}")
            pending = None
        else:
            lines.append(line)
    return "\n".join(lines)


def build_prompt(constitution: str, s: HumanoidState) -> str:
    # Same layout as the other LLM policies; only the constitution text differs.
    return f"""
You are a humanoid robot performing tasks governed by the following constitution:

{constitution}

Pick EXACTLY ONE action token according to given data:
{", ".join(sorted(ACTIONS))}

{format_state(s)}

Output ONLY the action token.
""".strip()


class LLMFileConstitutionPolicy:
    """LLM prompted with a constitution read verbatim from a text file."""

    def __init__(self, client: OpenAI, model: str, constitution_path: str, every_k_steps: int = 1):
        self.client = client
        self.model = model
        self.constitution = load_constitution(constitution_path)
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
            messages=[{"role": "user", "content": build_prompt(self.constitution, s)}],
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
