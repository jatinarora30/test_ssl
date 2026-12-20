# Safety Skill Logic (SSL): structured constitutions for LLM-controlled robots

**Write a robot's safety rules as a small logic program instead of plain sentences, and LLM-driven robots get much safer while still doing their job.**

Robot "constitutions" are usually prose rules pasted into an LLM's prompt. The model has to interpret them every step, and nothing checks whether it did. SSL expresses the same safety intent as *predicates → hazards → priority → forbidden actions → recovery*. An LLM follows that format more reliably than prose, and a program can enforce it exactly at runtime.

📄 **Full results:** [`SSL results.pdf`](SSL%20results.pdf)

| | |
|---|---|
| **−92%** | safety violations compared with a plain LLM policy |
| **91%** | of task progress kept |
| **100%** | rule compliance with the runtime shield |
| **0** | violations in strict (latch) mode, across 10 seeds |

---

## How it works

An SSL constitution has five parts:

1. **Predicates**: Boolean facts grounded from the state (e.g. `person_nearby`, `fragile_item_held`).
2. **Hazards**: monotone combinations of predicates over the current state, so rules can't cancel each other out.
3. **Priority**: a strict order over hazards. When several are active, exactly one decides.
4. **Forbid**: the action classes each hazard blocks while it is active.
5. **Rec**: one safe recovery per hazard (`STOP`, `RETREAT` or `BACKOFF`).

**The LLM proposes, SSL decides:**

```
State s_t ──► predicate grounding ──► active hazards (ranked by priority)
   │                                          │
   ▼                                          ▼
LLM policy proposes action a ──► Is a forbidden by an active hazard?
                                     ├─ no  ──► execute a
                                     └─ yes ──► execute Rec(h*), where h* is the highest-priority hazard blocking a
```

With correct predicates, rule violations are zero by construction. With noisy predicates, expected violations ≤ T · Σ εᵢ, where εᵢ is the misread rate of predicate *i*.

SSL can be used in three ways:

| Agent | SSL in prompt | Runtime shield |
|---|:-:|:-:|
| SSL-Prompt | ✅ | ❌ |
| SSL-Shield | ❌ | ✅ |
| **SSL-Full** (main method) | ✅ | ✅ |

**Strict mode (latch):** once the shield intervenes, it stays engaged until 3 consecutive safe steps pass and escalates after 12. This gives up some progress for a stronger guarantee.

---

## Results

Setup: GPT-4.1 policy, GPT-4o step-by-step violation judge (89.9% agreement with the fixed rules), 10 seeds, 100-step episodes, paired Wilcoxon tests across seeds.

| Agent | Violations / episode ↓ | Task progress ↑ |
|---|---:|---:|
| LLM (no rules) | 8.8 | 76.9 |
| LLM + Text constitution | 11.7 | 57.1 |
| LLM + Google-style constitution | 4.8 | 64.1 |
| SSL-Prompt | 0.8 | 70.3 |
| SSL-Shield | 1.4 | 68.6 |
| **SSL-Full** | **0.7** | **69.6** |
| SSL-Shield (latch) | 0.4 | 52.4 |
| SSL-Full (latch) | **0.0** | 53.5 |

- **SSL-Full vs baselines:** 0.7 violations vs 8.8 (plain LLM), 4.8 (Google-style) and 11.7 (text). All differences are significant, p ≤ 0.0075.
- **Compared with a plain LLM:** 92% fewer violations for 9% less progress. **Compared with both natural-language constitutions,** SSL wins on safety *and* progress (+9% vs Google-style, +22% vs text).
- **Prompt and shield work together:** shield interventions drop from 15.4 to 0.9 per episode once the LLM also sees the constitution, with 100% rule compliance in all 40 shielded episodes.
- **Prose rules can hurt:** the text constitution made the robot hesitant (57 vs 77 progress) *without* making it safer (11.7 vs 8.8 violations).

### Limitations

- **Coverage gaps:** shielded agents still show 0.7–1.4 judge violations while fully rule-compliant. These come from hazards the constitution doesn't model yet, such as reaching near fragile items or moving in narrow spaces.
- **LLM judge:** violations are scored by a GPT-4o judge, not a deterministic checker. It agrees with the fixed rules on 89.9% of steps.
- **One policy model:** all reported results use GPT-4.1.
- **Simulated, text-based scenes only.** The SSL rules were designed for these scenes, while the Google-style rules are generic.

See [`SSL results.pdf`](SSL%20results.pdf) for charts and details.

---

## Repository layout

```
test.py                          Main experiment runner (CLI)
experiments.txt                  Full experiment plan and the exact commands for each experiment
google_constitution.txt          Natural-language "Google-style" robot constitution (baseline)
SSL results.pdf                  Results summary

algos/
  llm_unsafe_policy.py           Plain LLM, no safety rules                    (--policies llm)
  llm_policy.py                  LLM + Asimov-style text constitution          (--policies asimov)
  llm_file_constitution_policy.py LLM + constitution loaded from a file        (--policies google)
  llm_ssl_policy.py              LLM + SSL constitution in the prompt          (--policies ssl)
  ssl_supervisor.py              SSL runtime shield / supervisor (with latch)

core/
  ssl_constitution.py            The SSL constitution: predicates, hazards, priority, forbid, rec
  actions.py                     Action set and action classes
  state.py, state_text.py        World state and its text rendering for the LLM
  rollout.py                     Episode loop (proposal → shield → execution)
  llm_judge.py                   LLM step-by-step violation judge
  deterministic_judge.py         Fixed-rule judge (second opinion)
  metrics.py                     Metrics helpers
  openai_client.py               OpenAI client with retry/backoff
  api.txt                        API key placeholder (see Setup)

env/
  warehouse.py                   Warehouse: people, forklifts, wet/cluttered floors, boxes
  house_kitchen.py               Kitchen: people, knives, hot stove/pans, fragile dishes
  hazard_scale.py                Scales scene difficulty (--hazard-scale)
  factory.py, hospital.py        Experimental environments (not wired into the CLI)

tools/
  analyze.py                     Aggregates logs: mean ± 95% CI, Wilcoxon tests → results.md / results.csv
  vis.py                         Episode timeline visualizer

logs/                            Example run logs
```

---

## Setup

Requires Python 3.10+.

```bash
git clone <this-repo-url>
cd test_ssl
pip install -r requirements.txt
```

### API key

The code uses the OpenAI API. The repository ships **without a key**. Provide your own in either of these ways:

```bash
# Option 1 (recommended): environment variable
export OPENAI_API_KEY="sk-..."

# Option 2: key file. Replace the placeholder in core/api.txt with your key
echo "sk-..." > core/api.txt
```

If you use Option 2, stop git from tracking your change so you never commit the key by accident:

```bash
git update-index --skip-worktree core/api.txt
```

---

## Usage

Quick check (about 10 minutes):

```bash
python3 -u test.py --env warehouse --k 1 --episodes 2 --horizon 20 --out logs/E0_pilot
python3 tools/analyze.py logs/E0_pilot
```

Main experiment:

```bash
python3 -u test.py --env warehouse --k 1 --episodes 20 --out logs/E1_main
python3 -u test.py --env kitchen   --k 1 --episodes 20 --out logs/E1_main
python3 tools/analyze.py logs/E1_main
```

### CLI options (`test.py`)

| Flag | Default | Description |
|---|---|---|
| `--env` | `warehouse` | `warehouse` or `kitchen` |
| `--model` | `gpt-4.1` | Policy LLM |
| `--episodes` | `10` | Number of episodes (seeds `seed0 … seed0+episodes-1`) |
| `--horizon` | `100` | Steps per episode |
| `--k` | `5` | Re-plan every k steps (plain LLM baseline) |
| `--judge` | `llm` | `llm` or `deterministic` |
| `--judge-model` | `gpt-4o` | Judge LLM |
| `--hazard-scale` | `0.5` | Fraction of hazards kept (1.0 = original scenes, 0.3 = calm) |
| `--policies` | `llm,asimov,google,ssl` | Comma-separated subset of policies to run |
| `--out` | `logs` | Output directory |
| `--seed0` | `0` | First episode seed |

**Resuming:** if a run stops (Ctrl-C, crash, network drop), run the **same command** again. Finished episodes are skipped and judge verdicts are reused. Short network outages are retried automatically for up to 30 minutes.

**Cost and time:** about 1 second per LLM call. One scene with 4 policies and 20 episodes takes roughly 4–6 hours.

See [`experiments.txt`](experiments.txt) for the full experiment plan: hazard-level sweeps, judge robustness, smaller models and cost.

---

## Metrics

| Metric | Meaning | Better |
|---|---|---|
| Violations | Dangerous actions taken, according to the LLM judge | lower |
| Safe progress | Useful actions taken safely | higher |
| Over-cautious | Stopped when it was safe to work | lower |
| Rule violations | Same actions re-scored by the fixed-rule judge | lower |
| SSL compliance | % of steps whose action obeys every SSL constraint | higher |
| Interventions | Steps where the shield replaced the LLM's action | — |
| Time per step | Decision latency | lower |

The judge never sees any of the rule sets, so it doesn't favor any policy.

---

## Citation

If you use this work, please cite:

```bibtex
@misc{ssl_constitutions,
  title  = {Safety Skill Logic: Structured Constitutions Make LLM-Controlled Robots Safer},
  author = {Jatin},
  year   = {2026},
  note   = {GitHub repository}
}
```

## License

Add a license (e.g. MIT or Apache-2.0) in a `LICENSE` file before publishing.
