from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_rl import DEFAULT_POLICY, check_policy
from compare_agent import CRITERIA, TEST_SEEDS, TUNE_SEEDS, Contest, contest, permutation_p, proposer, summarize
from llm_agent import DECISION_SCHEMA, MAX_TRIALS, TUNING_SEEDS, UNSEEN_SEEDS
from tests.test_llm_agent import fake_simulate


class CompareAgentTest(unittest.TestCase):
    def test_random_proposals_are_legal_repeatable_and_local_ones_stay_near_the_best(self):
        history = [{"policy": DEFAULT_POLICY, "best_so_far": True}]
        for method in ("random", "local"):
            first, again = proposer(method, 3), proposer(method, 3)
            for _ in range(50):
                policy = first("", {"history": history}, DECISION_SCHEMA)["policy"]
                self.assertEqual(policy, again("", {"history": history}, DECISION_SCHEMA)["policy"])
                self.assertEqual(check_policy(policy), policy)
                if method == "local":
                    self.assertLessEqual(sum(policy[name] != DEFAULT_POLICY[name] for name in policy), 3)

    def test_random_methods_spend_the_whole_budget(self):
        for method in ("random", "local"):
            run = Contest({}, {}, "目標", ask=proposer(method, 1), simulate=fake_simulate)
            run.run()
            self.assertEqual((run.status, len(run.trials) - 1), ("done", MAX_TRIALS), run.error)

    def test_test_seeds_are_unused_while_tuning(self):
        used = {981, *TUNING_SEEDS, *UNSEEN_SEEDS, *range(1200, 1212), *range(2001, 2009)}
        self.assertFalse(set(TEST_SEEDS) & {*used, *TUNE_SEEDS})
        self.assertFalse(set(TUNE_SEEDS) & used)

    def test_tuning_uses_the_comparison_seeds(self):
        seen = []

        def simulate(scene, config, seed=981):
            seen.append(seed)
            return fake_simulate(scene, config, seed)
        Contest({}, {}, "目標", ask=proposer("random", 1), simulate=simulate).run()
        self.assertEqual(set(seen), {981, *TUNE_SEEDS})

    def test_permutation_test(self):
        self.assertLess(permutation_p([1, 2, 1, 2, 1, 2], [8, 9, 8, 9, 8, 9]), .02)
        self.assertGreater(permutation_p([1, 2, 3, 4], [1, 2, 3, 4]), .9)

    def test_failed_runs_are_counted(self):
        self.assertEqual(summarize([{"method": "llm", "run": 0, "error": "x"}]),
                         {"llm": {"runs": 0, "failed_runs": 1}})


if __name__ == "__main__":
    unittest.main()
