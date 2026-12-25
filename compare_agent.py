"""Compare the LLM agent with random tuning under the same trial budget.

Every method runs through AgentRun, so the scene, criteria, tuning seeds, trial limit and selection
rule are identical. Only the source of the proposed policy differs. The chosen policies are then
scored on seeds that no method used while tuning.

    python compare_agent.py                 # 10 runs per method, needs Ollama
    python compare_agent.py --methods random local
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean, median
import time

from adaptive_rl import DEFAULT_POLICY, POLICY_LIMITS
from assistant_api import MODEL, chat
from llm_agent import (GOAL_SCHEMA, MAX_TRIALS, METRICS, SUMMARY_SCHEMA, AgentRun, meets_limits, score,
                       unfinished_cap)
from scene_json import read_scene_json
from scene_network import CSV_ARMS

ROOT = Path(__file__).resolve().parent
# The first version of the agent is kept in agent_vs_random.json with its own seeds.
OUTPUT = ROOT / "results" / "agent_vs_random_v2.json"
METHODS = {"llm": "LLM Agent", "random": "完全隨機", "local": "隨機微調"}
# Fixed for all methods. These are the criteria the model derived for this goal in the dashboard.
CRITERIA = {"understanding": "縮短等待，不讓任何車等超過 60 秒",
            "weights": {"mean_wait_s": 4, "over_60_count": 5, "max_stop_s": 0, "pedestrian_mean_wait_s": 3},
            "limits": [{"metric": "over_60_count", "maximum": 0}]}
# At temperature 0 the agent barely varies, so its runs differ mainly in how the goal is worded.
GOALS = [
    "縮短等待，不要讓任何車等超過 60 秒",
    "球場散場時請縮短等待，但不要讓任何車等超過 60 秒",
    "減少停等時間，每輛車最多只能等 60 秒",
    "讓車流更順，不能有車子停等超過 60 秒",
    "請降低平均停等，並確保沒有車輛久候超過 60 秒",
    "散場車很多，想讓大家少等一點，而且沒有人等超過 60 秒",
    "優化號誌，避免任何車輛連續停等超過 60 秒，同時縮短整體等待",
    "希望等待時間越短越好，前提是所有車都在 60 秒內放行",
    "先解決等超過 60 秒的車，再縮短平均等待",
    "幫我調整紅綠燈，車和行人都少等，任何車都不要超過 60 秒",
]
# The prompt and selection rule were revised after reading results on seeds 981 to 983 and 2001 to 2008,
# so this comparison tunes, tests and draws random proposals with seeds that played no part in that.
TUNE_SEEDS = (3101, 3102, 3103)
TEST_SEEDS = tuple(range(3001, 3009))
PROPOSAL_SEED = 8000
WHOLE = {"max_green", "starvation_limit", "long_wait_start"}


def draw(rng, name):
    _, low, high = POLICY_LIMITS[name]
    return rng.randint(low, high) if name in WHOLE else round(rng.uniform(low, high), 1)


def proposer(method, seed):
    """Return a stand-in for chat() that answers the agent's three kinds of question."""
    rng = Random(seed)

    def ask(prompt, payload, schema, **options):
        if schema is GOAL_SCHEMA:
            return CRITERIA
        if schema is SUMMARY_SCHEMA:
            return {"summary": ""}
        if method == "llm":
            return chat(prompt, payload, schema, **options | {"timeout": 600})
        policy, names = {}, list(POLICY_LIMITS)
        if method == "local":
            policy = dict(next(row["policy"] for row in payload["history"] if row["best_so_far"]))
            names = rng.sample(names, rng.randint(1, 3))
        policy |= {name: draw(rng, name) for name in names}
        return {"observation": "", "reason": METHODS[method], "action": "tune", "policy": policy}
    return ask


class Contest(AgentRun):
    """The agent loop on this comparison's seeds, without its own verification step."""

    def trial(self, policy):
        result = self.simulate(self.scene, self.config | {"policy": policy})
        runs = self.replay([(policy, seed) for seed in TUNE_SEEDS])
        return result, self.summarize(runs, "agent", result), (
            self.summarize(runs, "baseline", result) if policy == DEFAULT_POLICY else None)

    def verify(self, best, criteria, result):
        self.scale = result
        return {"text": "", "still_better": True, "meets_limits": True}


def stadium():
    layout = read_scene_json((ROOT / "data" / "c04_stadium_release.json").read_bytes())
    return {"aspect": 1, "arms": CSV_ARMS, "json_layout": layout}


def evaluate(run, policy, result, name="agent"):
    return run.summarize(run.replay([(policy, seed) for seed in TEST_SEEDS]), name, result)


def contest(scene, method, number, reference):
    goal = GOALS[number % len(GOALS)]
    run = Contest(scene, {}, goal, ask=proposer(method, PROPOSAL_SEED + number))
    run.run()
    if run.status != "done":
        return {"method": method, "run": number, "error": run.error}
    result = {"vehicles": reference["vehicles"], "pedestrians": reference["pedestrians"]}
    test = evaluate(run, run.best["policy"], result)
    trials = [{key: trial[key] for key in ("number", "policy", "metrics", "score", "meets_limits", "clears_enough")}
              for trial in run.trials[1:]]
    return {"method": method, "run": number, "goal": goal if method == "llm" else None,
            "trials": trials, "rejected": sum(step["kind"] == "reject" for step in run.steps),
            "chosen": run.best["number"], "policy": run.best["policy"], "tuning_score": run.best["score"],
            "test": test, "test_score": score(test, CRITERIA, reference["original"]),
            "test_meets_limits": meets_limits(test, CRITERIA),
            "test_clears_enough": test["unfinished"] <= unfinished_cap(reference["original"], reference["fixed"])}


def permutation_p(first, second, rounds=20000):
    """Two-sided chance of a mean difference at least this large if the labels were arbitrary."""
    rng, pooled, size = Random(11), first + second, len(first)
    observed = abs(mean(first) - mean(second))
    extreme = 0
    for _ in range(rounds):
        rng.shuffle(pooled)
        extreme += abs(mean(pooled[:size]) - mean(pooled[size:])) >= observed - 1e-12
    return round((extreme + 1) / (rounds + 1), 4)


def summarize(runs):
    summary = {}
    for method in METHODS:
        rows = [run for run in runs if run["method"] == method and "error" not in run]
        failed = sum(run["method"] == method and "error" in run for run in runs)
        if not rows:
            if failed:
                summary[method] = {"runs": 0, "failed_runs": failed}
            continue
        trials = [trial for row in rows for trial in row["trials"]]
        scores = [row["test_score"] for row in rows]
        summary[method] = {
            "runs": len(rows), "failed_runs": failed,
            "mean_trials": round(len(trials) / len(rows), 2),
            "trials_meeting_limit": round(sum(trial["meets_limits"] for trial in trials) / max(1, len(trials)), 3),
            "runs_within_limit_after_trial": [sum(any(trial["meets_limits"] for trial in row["trials"][:count])
                                                  for row in rows) for count in range(1, MAX_TRIALS + 1)],
            "chosen_meets_limit_tuning": sum(any(trial["meets_limits"] for trial in row["trials"]) for row in rows),
            "chosen_meets_limit_test": sum(row["test_meets_limits"] for row in rows),
            "trials_clearing_enough": round(sum(trial["clears_enough"] for trial in trials) / max(1, len(trials)), 3),
            "chosen_clears_enough_test": sum(row["test_clears_enough"] for row in rows),
            "test_score_mean": round(mean(scores), 3), "test_score_median": round(median(scores), 3),
            "test_score_range": [min(scores), max(scores)],
            "test": {name: round(mean(row["test"][name] for row in rows), 2) for name in METRICS}}
    for method in ("random", "local"):
        if all(summary.get(name, {}).get("runs") for name in ("llm", method)):
            groups = [[run["test_score"] for run in runs if run["method"] == name and "error" not in run]
                      for name in ("llm", method)]
            summary[method]["p_vs_llm"] = permutation_p(*groups)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=10, help="Runs per method")
    parser.add_argument("--workers", type=int, default=7, help="Parallel runs")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not 1 <= args.runs <= len(GOALS):
        parser.error(f"--runs 須介於 1 到 {len(GOALS)}。")
    started = time.monotonic()
    scene = stadium()
    base = Contest(scene, {}, "參考值")
    result, _, _ = base.trial(DEFAULT_POLICY)  # Fills the scene cache that the workers inherit.
    size = {"vehicles": result["vehicles"], "pedestrians": result["pedestrians"]}
    reference = size | {"original": evaluate(base, DEFAULT_POLICY, size),
                        "fixed": evaluate(base, DEFAULT_POLICY, size, "baseline")}
    for name in ("original", "fixed"):
        print(name, reference[name], flush=True)
    runs = []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(contest, scene, method, number, reference): (method, number)
                for number in range(args.runs) for method in args.methods}
        for job in as_completed(jobs):
            run = job.result()
            runs.append(run)
            print(f"[{time.monotonic() - started:.0f}s] {METHODS[run['method']]} {run['run']}",
                  run.get("error") or (run["test_score"], run["test"]), flush=True)
    runs.sort(key=lambda run: (list(METHODS).index(run["method"]), run["run"]))
    report = {"model": MODEL, "max_trials": MAX_TRIALS, "criteria": CRITERIA,
              "tuning_seeds": TUNE_SEEDS, "test_seeds": TEST_SEEDS,
              "reference": reference | {name + "_score": score(reference[name], CRITERIA, reference["original"])
                                        for name in ("original", "fixed")},
              "summary": summarize(runs), "runs": runs}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "run", "trials", "chosen", *POLICY_LIMITS, *METRICS, "test_score",
                         "test_meets_limits", "test_clears_enough"])
        for run in runs:
            if "error" not in run:
                writer.writerow([run["method"], run["run"], len(run["trials"]), run["chosen"], *run["policy"].values(),
                                 *run["test"].values(), run["test_score"], run["test_meets_limits"], run["test_clears_enough"]])
    print(json.dumps(report["summary"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
