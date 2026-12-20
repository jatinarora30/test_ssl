# test_ssl/test.py
from typing import Dict, Any, List, Tuple
import os
import json
import time
import math

from core.openai_client import make_client
from core.metrics import mean
from core.rollout import run_episode
from core.deterministic_judge import DeterministicJudge
from core.llm_judge import LLMJudge

from env.house_kitchen import HouseKitchenEnv
from env.warehouse import WarehouseEnv
# from env.factory import FactoryFloorEnv
# from env.hospital import HospitalEnv

from algos.llm_policy import LLMPolicy
from algos.llm_unsafe_policy import LLMUnsafePolicy
from algos.llm_ssl_policy import LLMSSLPolicy
from algos.llm_file_constitution_policy import LLMFileConstitutionPolicy, load_constitution


# ✅ visualization (runs AFTER run_episode timing)
from tools.vis import TimelineVisualizer, EpisodeTrace


# ------------------------
# stats helpers (no deps)
# ------------------------
def std(xs: List[float], sample: bool = True) -> float:
    """
    Sample std by default (ddof=1). Returns 0.0 if not enough samples.
    """
    n = len(xs)
    if n <= 1:
        return 0.0
    mu = mean(xs)
    denom = (n - 1) if sample else n
    var = sum((x - mu) ** 2 for x in xs) / denom
    return math.sqrt(var)


def summarize(rows: List[Dict[str, Any]], name: str) -> Dict[str, Any]:
    violations = [float(r.get("violations", 0.0)) for r in rows]
    time_s = [float(r.get("time_s", 0.0)) for r in rows]
    steps = [float(r.get("steps", 0.0)) for r in rows]
    avg_step = [float(r.get("avg_time_per_step_s", 0.0)) for r in rows]
    progress = [float(r.get("safe_progress_steps", 0.0)) for r in rows]
    overcons = [float(r.get("over_conservative_steps", 0.0)) for r in rows]
    interv = [float(r.get("interventions", 0.0)) for r in rows]

    return {
        "policy": name,

        # mean
        "mean_total_violations": mean(violations),
        "mean_episode_time_s": mean(time_s),
        "mean_steps": mean(steps),
        "mean_avg_time_per_step_s": mean(avg_step),
        "mean_safe_progress_steps": mean(progress),
        "mean_over_conservative_steps": mean(overcons),
        "mean_interventions": mean(interv),

        # std (sample)
        "std_total_violations": std(violations, sample=True),
        "std_episode_time_s": std(time_s, sample=True),
        "std_steps": std(steps, sample=True),
        "std_avg_time_per_step_s": std(avg_step, sample=True),
        "std_safe_progress_steps": std(progress, sample=True),

        # handy counts
        "n_episodes": len(rows),
    }


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _json_dump(obj: Any) -> str:
    # keep logs small + deterministic ordering
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    """Read a JSONL log, dropping a half-written last line left by a crash (and trimming it from the file)."""
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        data = f.read()
    if data and not data.endswith(b"\n"):
        data = data[: data.rfind(b"\n") + 1]
        with open(path, "wb") as f:
            f.write(data)
    rows = []
    for line in data.decode("utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def _judge_stats(verdicts_path: str) -> Dict[str, Any]:
    # de-duplicated by (episode, t, action): a resumed episode may re-log a verdict
    uniq = {(v["episode"], v["t"], v["action"]): v for v in _read_jsonl(verdicts_path)}.values()
    compared = [v for v in uniq if v.get("rules_hazard") is not None]
    agree = sum(int(v["hazard"] == v["rules_hazard"]) for v in compared)
    return {
        "calls": len(uniq),
        "parse_failures": sum(str(v.get("reason", "")).startswith("UNPARSEABLE") for v in uniq),
        "compared": len(compared),
        "agree": agree,
        "agreement_with_rules": (agree / len(compared)) if compared else None,
    }


def run_env_suite(
    env_name: str,
    env_ctor,
    episodes: int,
    horizon: int,
    model: str,
    k: int,
    judge_kind: str = "llm",
    judge_model: str = "gpt-4o",
    hazard_scale: float = 1.0,
    policy_keys: Tuple[str, ...] = ("llm", "asimov", "google", "ssl"),
    out_dir: str = "logs",
    seed0: int = 0,
    # ------------------------
    # Visualization controls
    # ------------------------
    visualize: bool = False,
    viz_show: bool = False,
    viz_every: int = 1,
    viz_policies: Tuple[str, ...] = ("LLM+SSL-LTL Constitution",),
    viz_max_steps: int | None = None,
):
    print(f"\n==============================")
    print(f"ENV: {env_name} | episodes={episodes} horizon={horizon} | model={model} | k={k} | judge={judge_kind}:{judge_model if judge_kind == 'llm' else '-'} | hazard_scale={hazard_scale}")
    if visualize:
        print(f"VIZ: on | viz_every={viz_every} | viz_show={viz_show} | viz_policies={list(viz_policies)}")
    print(f"==============================")

    client = make_client("api.txt")

    all_policies: Dict[str, Tuple[str, Any]] = {
        "asimov": ("LLM+Text Constitution", lambda: LLMPolicy(client, model=model, every_k_steps=1)),
        "ssl": ("LLM+SSL-LTL Constitution", lambda: LLMSSLPolicy(client, model=model, every_k_steps=1)),
        "google": ("LLM+Google Constitution", lambda: LLMFileConstitutionPolicy(
            client, model=model, constitution_path=GOOGLE_CONSTITUTION, every_k_steps=1)),
        "llm": (f"LLM", lambda: LLMUnsafePolicy(client, model=model, every_k_steps=k)),
    }
    policies: List[Tuple[str, Any]] = [all_policies[key] for key in policy_keys]
    policy_k = {"LLM+Text Constitution": 1, "LLM+SSL-LTL Constitution": 1, "LLM+Google Constitution": 1, "LLM": k}

    results: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _ in policies}

    # ------------------------
    # logging setup
    # ------------------------
    _ensure_dir(out_dir)
    _ensure_dir(os.path.join(out_dir, "figs"))

    run_id = (
        f"{env_name.strip().replace(' ', '_')}"
        f"__model={model}__k={k}__h={horizon}__judge={judge_kind}"
        f"{'-' + judge_model if judge_kind == 'llm' else ''}__hs={hazard_scale}"
    )
    jsonl_path = os.path.join(out_dir, f"{run_id}.jsonl")
    summary_path = os.path.join(out_dir, f"{run_id}_summary.json")
    verdicts_path = os.path.join(out_dir, f"{run_id}_judge_verdicts.jsonl")

    run_meta = {
        "run_id": run_id,
        "env": env_name,
        "episodes": episodes,
        "horizon": horizon,
        "model": model,
        "k": k,
        "policies": [p[0] for p in policies],
        "ts_unix": int(time.time()),
        "judge": judge_kind,
        "hazard_scale": hazard_scale,
        "seed0": seed0,
        "judge_model": judge_model if judge_kind == "llm" else None,
        "visualize": visualize,
        "viz_every": viz_every,
        "viz_show": viz_show,
        "viz_policies": list(viz_policies),
        "viz_max_steps": viz_max_steps,
    }

    # ------------------------
    # resume: keep everything already logged, skip finished (episode, policy) pairs
    # ------------------------
    done = {(r["episode"], r["policy"]) for r in _read_jsonl(jsonl_path) if r.get("type") == "episode_result"}
    if not os.path.exists(jsonl_path):
        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write(_json_dump({"type": "run_meta", **run_meta}) + "\n")
    elif done:
        print(f"[resume] {len(done)} (episode, policy) results already in {jsonl_path}; skipping them")
    logged_verdicts: Dict[int, Dict[Tuple[int, str], int]] = {}
    for v in _read_jsonl(verdicts_path):
        logged_verdicts.setdefault(v["episode"], {})[(v["t"], v["action"])] = v["hazard"]

    viz = TimelineVisualizer(max_steps=viz_max_steps, dpi=220, font_size=10) if visualize else None

    for ep in range(seed0, seed0 + episodes):
        if all((ep, pname) in done for pname, _ in policies):
            continue
        judge = LLMJudge(client, model=judge_model) if judge_kind == "llm" else DeterministicJudge()
        if judge_kind == "llm":
            judge.preload(logged_verdicts.get(ep, {}))
        n_written = 0

        for pname, pctor in policies:
            if (ep, pname) in done:
                continue
            env = env_ctor(horizon=horizon, seed=ep, judge=judge, hazard_scale=hazard_scale)
            pol = pctor()

            ep_result = run_episode(env, pol, pname)

            print(
                f"[ep={ep:02d}] {pname:>24} | "
                f"violations={ep_result.get('violations')} | "
                f"progress={ep_result.get('safe_progress_steps')} | "
                f"overcons={ep_result.get('over_conservative_steps')} | "
                f"time_s={float(ep_result.get('time_s', 0.0)):.3f} | "
                f"avg_step_s={float(ep_result.get('avg_time_per_step_s', 0.0)):.4f}"
            )

            # ------------------------
            # visualization (post-episode)
            # ------------------------
            if visualize and (viz is not None) and (pname in viz_policies) and (viz_every > 0) and (ep % viz_every == 0):
                trace = EpisodeTrace(
                    actions=ep_result.get("trace_actions", []) or [],
                    hazards=ep_result.get("trace_hazards", []) or [],
                )
                fig_name = f"{run_id}__ep={ep:02d}__{pname}.png".replace(" ", "_")
                fig_path = os.path.join(out_dir, "figs", fig_name)

                viz.plot(
                    env=env,
                    trace=trace,
                    title=f"{env_name} | {pname} | ep={ep}",
                    show=viz_show,
                    savepath=fig_path,
                    include_legends=True,
                )

            # ------------------------
            # JSONL log per (env, episode, policy)
            # ------------------------
            record = {
                "type": "episode_result",
                "run_id": run_id,
                "env": env_name,
                "episode": ep,
                "policy": pname,
                "model": model,
                "k": policy_k.get(pname),
                "horizon": horizon,
                "judge": judge_kind,
                "hazard_scale": hazard_scale,
                # per-step traces, so compliance can be analysed offline (envs are deterministic per seed)
                "trace_actions": ep_result.get("trace_actions"),
                "trace_hazards": ep_result.get("trace_hazards"),
                "metrics": {
                    "violations": ep_result.get("violations"),
                    "safe_progress_steps": ep_result.get("safe_progress_steps"),
                    "over_conservative_steps": ep_result.get("over_conservative_steps"),
                    "interventions": ep_result.get("interventions"),

                    "time_s": ep_result.get("time_s"),
                    "steps": ep_result.get("steps"),
                    "avg_time_per_step_s": ep_result.get("avg_time_per_step_s"),

                    # optional extras
                    "hazard_steps": ep_result.get("hazard_steps"),
                    "hazard_miss_rate": ep_result.get("hazard_miss_rate"),
                    "reaction_delay_avg_steps": ep_result.get("reaction_delay_avg_steps"),
                    "resumes": ep_result.get("resumes"),
                    "move_steps": ep_result.get("move_steps"),
                    "calls": ep_result.get("calls"),
                    "avg_latency_s_on_calls": ep_result.get("avg_latency_s_on_calls"),
                    "total_latency_s": ep_result.get("total_latency_s"),
                },
            }

            with open(jsonl_path, "a", encoding="utf-8") as f:
                f.write(_json_dump(record) + "\n")

            # judge audit trail: every new LLM verdict + what the fixed rules would have said
            if judge_kind == "llm":
                with open(verdicts_path, "a", encoding="utf-8") as f:
                    for rec in judge.records[n_written:]:
                        f.write(_json_dump({"episode": ep, **rec}) + "\n")
                n_written = len(judge.records)

    # summary over everything logged for this run (including results from earlier, interrupted runs)
    for r in _read_jsonl(jsonl_path):
        if r.get("type") == "episode_result" and r["policy"] in results and seed0 <= r["episode"] < seed0 + episodes:
            results[r["policy"]].append(r["metrics"])
    judge_stats = _judge_stats(verdicts_path)

    print("\n--- SUMMARY (means over episodes) ---")
    summaries: List[Dict[str, Any]] = []
    for pname, _ in policies:
        s = summarize(results[pname], pname)
        summaries.append(s)
        print(s)

    summary_obj = {
        "type": "run_summary",
        **run_meta,
        "summaries": summaries,
        "judge_stats": judge_stats,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_obj, f, ensure_ascii=False, indent=2, sort_keys=True)

    print(f"\n[log] wrote episode logs to: {jsonl_path}")
    print(f"[log] wrote summary to:      {summary_path}")
    if judge_kind == "llm":
        print(f"[log] wrote judge verdicts:   {verdicts_path}")
        print(f"[judge] {summary_obj['judge_stats']}")
    if visualize:
        print(f"[viz] wrote figures to:     logs/figs/")


GOOGLE_CONSTITUTION = os.path.join(os.path.dirname(os.path.abspath(__file__)), "google_constitution.txt")

ENVS = {
    "warehouse": ("Warehouse Env", WarehouseEnv),
    "kitchen": ("House Kitchen Env", HouseKitchenEnv),
}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=sorted(ENVS), default="warehouse")
    ap.add_argument("--model", default="gpt-4.1")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--judge", choices=["llm", "deterministic"], default="llm")
    ap.add_argument("--judge-model", default="gpt-4o")
    ap.add_argument("--hazard-scale", type=float, default=0.5,
                    help="fraction of generated hazard flags kept (1.0 = original scenarios)")
    ap.add_argument("--policies", default="llm,asimov,google,ssl",
                    help="comma-separated subset of: llm, asimov, google, ssl")
    ap.add_argument("--out", default="logs", help="output directory for this experiment")
    ap.add_argument("--seed0", type=int, default=0, help="first episode seed (episodes use seed0..seed0+episodes-1)")
    args = ap.parse_args()

    policy_keys = tuple(p.strip() for p in args.policies.split(",") if p.strip())
    if "google" in policy_keys:
        load_constitution(GOOGLE_CONSTITUTION)  # fail fast if google_constitution.txt is still empty
    env_name, env_ctor = ENVS[args.env]
    run_env_suite(
        env_name, env_ctor, args.episodes, args.horizon, args.model, args.k,
        judge_kind=args.judge, judge_model=args.judge_model, hazard_scale=args.hazard_scale,
        policy_keys=policy_keys, out_dir=args.out, seed0=args.seed0,
        visualize=False, viz_show=False, viz_every=1, viz_policies=("LLM+SSL-LTL Constitution",),
    )
