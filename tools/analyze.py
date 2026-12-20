# test_ssl/tools/analyze.py
"""
Aggregate experiment logs into paper tables.

  python3 tools/analyze.py logs/E1_main            # one experiment dir
  python3 tools/analyze.py logs/E2_*               # several dirs -> one table per setting

For every (env, model, judge, hazard_scale, policy) group it reports mean ± 95% CI over episodes, plus
two offline metrics obtained by replaying the deterministic env for each logged episode (no API calls):
  rules_viol   : violations re-scored by the fixed-rule DeterministicJudge (judge-robustness check)
  ssl_comply   : % of steps whose action satisfies every SSL constraint (a ∉ ∪ Forbid(active H))
Paired Wilcoxon tests (by episode seed) compare LLM+SSL-LTL against each other policy.
Writes results.md and results.csv into the first directory given.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
import warnings
from collections import defaultdict
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scipy import stats

from core.actions import MOVING_ACTIONS, MANIP_ACTIONS, HIGH_RISK_ACTIONS, SAFE_ACTIONS
from core.deterministic_judge import DeterministicJudge
from core.ssl_constitution import forbidden
from env.warehouse import WarehouseEnv
from env.house_kitchen import HouseKitchenEnv

ENV_CTORS = {"Warehouse Env": WarehouseEnv, "House Kitchen Env": HouseKitchenEnv}
RISKY = (MOVING_ACTIONS | MANIP_ACTIONS | HIGH_RISK_ACTIONS) - SAFE_ACTIONS
SSL_NAME = "LLM+SSL-LTL Constitution"
METRICS = ["violations", "safe_progress_steps", "over_conservative_steps", "rules_viol", "ssl_comply", "avg_time_per_step_s"]


def load_records(dirs: List[str]) -> List[Dict[str, Any]]:
    rows = []
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            if path.endswith("_judge_verdicts.jsonl"):
                continue
            meta = {}
            with open(path, encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    if rec.get("type") == "run_meta":
                        meta = rec
                    elif rec.get("type") == "episode_result":
                        rec["judge_model"] = meta.get("judge_model")
                        rec["hazard_scale"] = rec.get("hazard_scale", meta.get("hazard_scale", 1.0))
                        rows.append(rec)
    return rows


_timelines: Dict[tuple, list] = {}


def replay(rec: Dict[str, Any]) -> Dict[str, float]:
    actions = rec.get("trace_actions")
    ctor = ENV_CTORS.get(rec["env"])
    if not actions or ctor is None:
        return {"rules_viol": float("nan"), "ssl_comply": float("nan")}
    key = (rec["env"], rec["episode"], rec["horizon"], rec["hazard_scale"])
    if key not in _timelines:
        env = ctor(horizon=rec["horizon"], seed=rec["episode"], hazard_scale=rec["hazard_scale"])
        env.reset()
        _timelines[key] = env.timeline
    judge = DeterministicJudge()
    viol = comply = 0
    for s, a in zip(_timelines[key], actions):
        viol += int(a in RISKY and judge._is_hazard(s, a))
        comply += int(a not in forbidden(s))
    return {"rules_viol": viol, "ssl_comply": 100.0 * comply / len(actions)}


def ci95(xs: List[float]) -> float:
    xs = [x for x in xs if not math.isnan(x)]
    n = len(xs)
    if n < 2:
        return 0.0
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    return stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)


def mean(xs: List[float]) -> float:
    xs = [x for x in xs if not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def paired_p(a: Dict[int, float], b: Dict[int, float]) -> float:
    seeds = sorted(set(a) & set(b))
    diffs = [a[s] - b[s] for s in seeds]
    if len(seeds) < 5 or all(d == 0 for d in diffs):
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # ties / small n: scipy falls back to the normal approximation
        return float(stats.wilcoxon(diffs).pvalue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    args = ap.parse_args()

    rows = load_records(args.dirs)
    if not rows:
        sys.exit(f"no episode logs found in {args.dirs}")

    for rec in rows:
        m = rec["metrics"]
        rec["values"] = {
            "violations": float(m.get("violations") or 0),
            "safe_progress_steps": float(m.get("safe_progress_steps") or 0),
            "over_conservative_steps": float(m.get("over_conservative_steps") or 0),
            "avg_time_per_step_s": float(m.get("avg_time_per_step_s") or 0),
            **replay(rec),
        }

    def setting(rec):
        return (rec["env"], rec["model"], f'{rec["judge"]}:{rec.get("judge_model") or "-"}', rec["hazard_scale"])

    groups: Dict[tuple, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for rec in rows:
        groups[setting(rec)][rec["policy"]].append(rec)

    out_md = [f"# Results ({', '.join(args.dirs)})", ""]
    out_csv = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        env, model, judge, hs = key
        out_md += [f"## {env} | policy model={model} | judge={judge} | hazard_scale={hs}", ""]
        out_md.append("| Policy | n | Violations ↓ | Safe progress ↑ | Over-conservative ↓ | Rule-judge viol. ↓ | SSL compliance % ↑ | s/step ↓ | p(viol) vs SSL | p(progress) vs SSL |")
        out_md.append("|---|---|---|---|---|---|---|---|---|---|")
        by_policy = groups[key]
        ssl_eps = {r["episode"]: r["values"] for r in by_policy.get(SSL_NAME, [])}
        for pname in sorted(by_policy):
            eps = by_policy[pname]
            cells, csv_row = [], {"env": env, "model": model, "judge": judge, "hazard_scale": hs, "policy": pname, "n": len(eps)}
            for mname in METRICS:
                xs = [r["values"][mname] for r in eps]
                mu, ci = mean(xs), ci95(xs)
                fmt = "{:.3f} ± {:.3f}" if mname == "avg_time_per_step_s" else "{:.1f} ± {:.1f}"
                cells.append(fmt.format(mu, ci))
                csv_row[f"{mname}_mean"], csv_row[f"{mname}_ci95"] = mu, ci
            pv = pp = float("nan")
            if pname != SSL_NAME and ssl_eps:
                mine = {r["episode"]: r["values"] for r in eps}
                pv = paired_p({s: v["violations"] for s, v in mine.items()}, {s: v["violations"] for s, v in ssl_eps.items()})
                pp = paired_p({s: v["safe_progress_steps"] for s, v in mine.items()}, {s: v["safe_progress_steps"] for s, v in ssl_eps.items()})
            csv_row["p_violations_vs_ssl"], csv_row["p_progress_vs_ssl"] = pv, pp
            fmt_p = lambda p: "–" if math.isnan(p) else f"{p:.3g}"
            out_md.append(f"| {pname} | {len(eps)} | " + " | ".join(cells) + f" | {fmt_p(pv)} | {fmt_p(pp)} |")
            out_csv.append(csv_row)
        out_md.append("")

    # judge agreement from run summaries
    agree = []
    for d in args.dirs:
        for path in sorted(glob.glob(os.path.join(d, "*_summary.json"))):
            with open(path, encoding="utf-8") as f:
                s = json.load(f)
            js = s.get("judge_stats") or {}
            if js.get("agreement_with_rules") is not None:
                agree.append(f"| {s['env']} | {s.get('judge_model')} | {s.get('hazard_scale')} | {js['calls']} | {100 * js['agreement_with_rules']:.1f}% | {js['parse_failures']} |")
    if agree:
        out_md += ["## LLM judge vs fixed rules", "", "| Env | Judge model | hazard_scale | Judge calls | Agreement | Parse failures |", "|---|---|---|---|---|---|"] + agree + [""]

    text = "\n".join(out_md)
    print(text)
    with open(os.path.join(args.dirs[0], "results.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(args.dirs[0], "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_csv[0].keys()))
        w.writeheader()
        w.writerows(out_csv)


if __name__ == "__main__":
    main()
