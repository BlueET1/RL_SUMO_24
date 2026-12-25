import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_rl import DEFAULT_POLICY, POLICY_LIMITS, SEED, check_policy, phase_choices
from assistant_api import builtin
from llm_agent import GOAL_SCHEMA, MAX_TRIALS, SUMMARY_SCHEMA, UNSEEN_SEEDS, AgentRun, combine, rank, readable, score, score_parts, unfinished_cap, verdict
from scene_json import read_scene_json
from scene_network import CSV_ARMS, executable, simulate_scene

GOAL = {"understanding": "縮短等待", "limits": [{"metric": "over_60_count", "maximum": 0}],
        "weights": {"mean_wait_s": 3, "over_60_count": 5, "max_stop_s": 1, "pedestrian_mean_wait_s": 1}}


def fake_simulate(scene, config, seed=SEED):
    """Lower starvation limits remove long waits and raise the mean stop."""
    limit = config["policy"]["starvation_limit"]
    row = {"arrived": 100, "pedestrians_arrived": 10, "mean_wait_s": 14 + (60 - limit) / 10,
           "over_60_count": max(0, limit - 50), "max_stop_s": limit + 8, "pedestrian_mean_wait_s": 12}
    return {"vehicles": 100, "pedestrians": 10,
            "comparison": {"agent": row, "baseline": row | {"mean_wait_s": 18}, "other_seed": {"agent": row, "baseline": row | {"mean_wait_s": 18}} if seed != SEED else None}}


class Script:
    """Replay prepared decisions and keep what the model was shown."""

    def __init__(self, *decisions, goal=GOAL):
        self.decisions, self.goal, self.seen = list(decisions), goal, []

    def __call__(self, prompt, payload, schema, **options):
        json.dumps(payload)
        if schema is GOAL_SCHEMA:
            return self.goal
        if schema is SUMMARY_SCHEMA:
            return {"summary": "完成"}
        self.seen.append(payload)
        return self.decisions.pop(0)


def decide(action="tune", **policy):
    return {"observation": "久候偏多", "reason": "降低門檻", "action": action, "policy": DEFAULT_POLICY | policy}


def finish(ask, simulate=fake_simulate):
    run = AgentRun({}, {"percent": 100, "commands": [[1, 0]], "policy": {}}, "縮短等待", "scene", ask, simulate)
    run.run()
    return run.snapshot()


class LlmAgentTest(unittest.TestCase):
    def test_agent_reads_results_then_stops_and_keeps_the_best_trial(self):
        ask = Script(decide(starvation_limit=55), decide(starvation_limit=45), decide(starvation_limit=30), decide("stop"))
        state = finish(ask)
        self.assertEqual(state["status"], "done", state["error"])
        self.assertEqual([step["kind"] for step in state["steps"]],
                         ["observe", "goal", "trial", "trial", "trial", "stop", "choose", "verify", "summary"])
        self.assertEqual(state["best"]["number"], 2)
        self.assertEqual([len(seen["history"]) for seen in ask.seen], [1, 2, 3, 4])
        self.assertTrue(ask.seen[3]["history"][2]["best_so_far"])
        self.assertIn("平均停等", state["steps"][-1]["tradeoff"])
        self.assertTrue(state["steps"][-1]["verdict"].startswith("達成目標"))
        json.dumps(state, allow_nan=False)

    def test_invalid_and_repeated_proposals_are_returned_to_the_model(self):
        ask = Script(decide(starvation_limit=5), decide(), decide(starvation_limit=45), decide("stop"),
                     decide(starvation_limit=40), decide("stop"))
        state = finish(ask)
        kinds = [step["kind"] for step in state["steps"]]
        self.assertEqual(kinds.count("reject"), 2)
        self.assertIn("20", ask.seen[1]["feedback"])
        self.assertIn("相同", ask.seen[2]["feedback"])
        self.assertIsNone(ask.seen[3]["feedback"])
        self.assertEqual(kinds.count("trial"), 1)

    def test_stopping_early_is_refused_while_a_limit_is_unmet(self):
        ask = Script(decide("stop"), decide(starvation_limit=45), decide("stop"))
        state = finish(ask)
        self.assertEqual(state["steps"][2]["kind"], "reject")
        self.assertEqual(state["best"]["number"], 1)

    def test_loop_is_bounded(self):
        ask = Script(*[decide(starvation_limit=59 - i) for i in range(20)])
        state = finish(ask)
        self.assertEqual(sum(step["kind"] == "trial" for step in state["steps"]), MAX_TRIALS)

    def test_original_policy_is_kept_when_nothing_improves(self):
        goal = GOAL | {"limits": [], "weights": GOAL["weights"] | {"mean_wait_s": 5, "over_60_count": 0, "max_stop_s": 0}}
        state = finish(Script(decide(starvation_limit=30), decide("stop"), goal=goal))
        self.assertEqual(state["best"]["number"], 0)
        self.assertNotIn("verify", [step["kind"] for step in state["steps"]])

    def test_missing_model_reports_an_error(self):
        def offline(*args, **options):
            raise ConnectionRefusedError
        state = finish(offline)
        self.assertEqual(state["status"], "error")
        self.assertIn("Ollama", state["error"])
        self.assertIsNone(state["best"])

    def test_stop_keeps_the_best_finished_trial(self):
        run = None

        def simulate(scene, config, seed=SEED):
            if config["policy"]["starvation_limit"] == 45:
                run.stop()
            return fake_simulate(scene, config, seed)
        run = AgentRun({}, {}, "縮短等待", "", Script(decide(starvation_limit=45)), simulate)
        run.run()
        self.assertEqual((run.status, run.best["number"]), ("stopped", 1))

    def test_unmet_limit_raises_the_score(self):
        original = {"mean_wait_s": 10, "over_60_count": 10, "max_stop_s": 70, "pedestrian_mean_wait_s": 10, "unfinished": 0}
        fewer = original | {"mean_wait_s": 11, "over_60_count": 0}
        self.assertLess(score(fewer, GOAL, original), score(original, GOAL, original))

    def test_trials_inside_the_limits_come_first(self):
        outside = {"clears_enough": True, "meets_limits": False, "score": 5}
        inside = {"clears_enough": True, "meets_limits": True, "score": 9}
        stranding = {"clears_enough": False, "meets_limits": True, "score": 1}
        self.assertEqual(sorted([stranding, outside, inside], key=rank), [inside, outside, stranding])

    def test_a_plan_that_strands_traffic_is_never_chosen(self):
        def simulate(scene, config, seed=SEED):
            result = fake_simulate(scene, config, seed)
            if config["policy"]["starvation_limit"] < 40:
                for row in (result["comparison"]["agent"], (result["comparison"]["other_seed"] or {}).get("agent")):
                    if row:
                        row["arrived"] = 60
            return result
        ask = Script(decide(starvation_limit=20), decide("stop"), decide(starvation_limit=55), decide("stop"))
        state = finish(ask, simulate)
        trials = [step for step in state["steps"] if step["kind"] == "trial"]
        self.assertEqual([step["clears_enough"] for step in trials], [False, True])
        self.assertTrue(trials[0]["meets_limits"])
        self.assertEqual(state["best"]["number"], 2)
        shown = ask.seen[1]["history"]
        self.assertEqual([row["best_so_far"] for row in shown], [True, False])
        self.assertFalse(shown[1]["clears_enough"])
        self.assertGreater(shown[1]["score_parts"]["unfinished"], 10)
        self.assertEqual((ask.seen[1]["max_unfinished"], ask.seen[1]["weights"]["unfinished"]), (5, 2))

    def test_unfinished_cap_follows_the_worse_existing_controller(self):
        self.assertEqual(unfinished_cap({"unfinished": 10}, {"unfinished": 19}), 19)
        self.assertEqual(unfinished_cap({"unfinished": 0}, {"unfinished": 1}), 5)

    def test_score_parts_add_up_to_the_score(self):
        original = {"mean_wait_s": 10, "over_60_count": 10, "max_stop_s": 70, "pedestrian_mean_wait_s": None, "unfinished": 8}
        values = original | {"mean_wait_s": 12, "over_60_count": 4, "unfinished": 20}
        parts = score_parts(values, GOAL, original)
        self.assertEqual(round(sum(parts.values()), 3), score(values, GOAL, original))
        self.assertEqual(parts["unfinished"], 5)
        self.assertEqual(score(values | {"mean_wait_s": None}, GOAL, original), float("inf"))

    def test_verdict_follows_the_unseen_seeds(self):
        best = {"number": 2, "meets_limits": True}
        self.assertTrue(verdict(best, GOAL, {"still_better": True, "meets_limits": False}).startswith("部分達成"))
        self.assertTrue(verdict(best, GOAL, {"still_better": False, "meets_limits": False}).startswith("未確認改善"))
        self.assertTrue(verdict(best | {"meets_limits": False}, GOAL, {"still_better": True, "meets_limits": False})
                        .startswith("部分達成"))
        self.assertIn("保留原始策略", verdict({"number": 0, "meets_limits": False}, GOAL, None))

    def test_seeds_are_averaged_and_the_worst_stop_is_kept(self):
        row = {"mean_wait_s": 10, "over_60_count": 0, "max_stop_s": 40, "pedestrian_mean_wait_s": None, "unfinished": 1}
        self.assertEqual(combine([row, row | {"mean_wait_s": 12, "over_60_count": 1, "max_stop_s": 90}]),
                         row | {"mean_wait_s": 11, "over_60_count": .5, "max_stop_s": 90})

    def test_policy_ranges_and_effect_on_choices(self):
        for policy in ({"yellow": 1}, {"max_green": 1000}, {"max_green": True}, {"max_green": float("nan")}, []):
            with self.assertRaises(ValueError):
                check_policy(policy)
        self.assertEqual(check_policy({}), {name: limits[0] for name, limits in POLICY_LIMITS.items()})
        phases = [{(0, 2)}, {(1, 3)}]
        demand = {(0, 2): 5, (1, 3): 2}, {(1, 3): 40}
        self.assertIn(0, phase_choices(phases, 0, 20, *demand)[1])
        self.assertEqual(phase_choices(phases, 0, 20, *demand, DEFAULT_POLICY | {"starvation_limit": 35})[1], {2: 1})

    def test_field_names_are_shown_in_chinese(self):
        self.assertEqual(readable("降低starvation_limit，pedestrian_mean_wait_s會改善"), "降低強制放行門檻，行人平均停等會改善")

    def test_builtin_recognizes_a_tuning_goal(self):
        self.assertEqual(builtin("自動調整：縮短等待")["tool"], "optimize")

    def test_sumo_applies_policy_and_replays_unseen_seed(self):
        try:
            executable("sumo")
        except ValueError as error:
            self.skipTest(str(error))
        vehicles = [{"arrival_s": i, "from": "NESW"[i % 4], "to": "SWNE"[i % 4]} for i in range(40)]
        layout = read_scene_json(json.dumps({"version": 1, "junction": {
            "lanes": {arm: [1, 1] for arm in "NESW"}, "crosswalks": []}, "vehicles": vehicles, "pedestrians": []}).encode())
        scene = {"aspect": 1, "arms": CSV_ARMS, "json_layout": layout}
        first = simulate_scene(scene, {})["comparison"]
        policy = {"starvation_limit": 20, "max_green": 15}
        tuned = simulate_scene(scene, {"policy": policy})["comparison"]
        self.assertEqual(tuned["policy"], DEFAULT_POLICY | policy)
        self.assertEqual(tuned["baseline"], first["baseline"])
        unseen = simulate_scene(scene, {"policy": policy}, seed=UNSEEN_SEEDS[0])["comparison"]
        self.assertEqual(unseen["agent"], tuned["agent"])
        self.assertEqual(unseen["other_seed"]["agent"]["arrived"], 40)
        self.assertIsNone(unseen["other_seed"]["baseline"])
        replay = simulate_scene(scene, {}, seed=UNSEEN_SEEDS[0])["comparison"]
        self.assertEqual(replay["agent"], first["agent"])
        self.assertEqual(replay["other_seed"]["baseline"]["arrived"], 40)


if __name__ == "__main__":
    unittest.main()
