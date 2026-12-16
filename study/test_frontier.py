import itertools
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from frontier import Problem, decide, scores, optimum, hindsight
from check import partition, witness, antichains


class Tests(unittest.TestCase):
    def test_results_rebuild_rejects_missing_and_changed_tables(self):
        from report import verify_tables

        with tempfile.TemporaryDirectory() as directory:
            actual = Path(directory) / "rebuilt"
            expected = Path(directory) / "published"
            actual.mkdir()
            expected.mkdir()
            (expected / "paired.csv").write_text("wins,losses\n1,0\n")
            with self.assertRaisesRegex(ValueError, "paired.csv"):
                verify_tables(actual, expected)
            (actual / "paired.csv").write_text("wins,losses\n0,1\n")
            with self.assertRaisesRegex(ValueError, "paired.csv"):
                verify_tables(actual, expected)

    def test_conditional_law_keeps_both_policies_in_the_same_world(self):
        from redraw import change_law

        # Majority, with panels xy and yz. If x != z only one panel resolves.
        row = {
            "problem": {"plans": [3, 5, 6], "probs": [0.9, 0.4, 0.1]},
            "variants": {"complete": {"q": 3}, "resolve": {"q": 6}},
        }
        coverage, loss = change_law(row)
        for actual, expected in zip(coverage, (0.33, 0.18, 0.49), strict=True):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(loss, (0.004, 0.672, 0.324), strict=True):
            self.assertAlmostEqual(actual, expected)
        tied = {**row, "variants": {"complete": {"q": 3}, "resolve": {"q": 3}}}
        for law in change_law(tied):
            self.assertAlmostEqual(law[1], 1)

    def test_secondary_contrasts_use_resolution_minus_completion(self):
        from report import decision_effect

        rows = [
            {
                "variants": {
                    "complete": {"q": 1, "trials": [[a]]},
                    "resolve": {"q": 2, "trials": [[b]]},
                },
                "scores": {"1": [0.4, 0.1], "2": [0.2, 0.5]},
            }
            for a, b in ("PD", "DR", "DR", "RR")
        ]
        coverage = decision_effect(rows, "coverage")
        self.assertEqual((coverage["Wins"], coverage["Losses"]), (2, 1))
        self.assertEqual((coverage["Delta"], coverage["Expected"]), ("25.00", "20.00"))
        refusal = decision_effect(rows, "refusal")
        self.assertEqual((refusal["Wins"], refusal["Losses"], refusal["Prob"]), (2, 0, 0.5))

    def test_resolutions_can_rise_while_completions_fall(self):
        from report import decision_counts

        def trial(verdict):
            return {"trials": [[verdict, 0 if verdict == "P" else None], ["D", None]]}

        rows = [
            {"variants": {"complete": trial(a), "resolve": trial(b)}}
            for a, b in ("PD", "DR", "DR", "RR")
        ]
        counts = decision_counts(rows)
        self.assertEqual((counts["ExtraResolved"], counts["FewerCompleted"]), (1, 1))
        self.assertEqual((counts["PairPD"], counts["PairDR"], counts["PairDP"]), (1, 2, 0))
        self.assertEqual((counts["DeferredA"], counts["DeferredB"]), (2, 1))

    def test_hindsight_is_not_a_policy(self):
        p = Problem((0.5, 0.5), (1, 2), ((1, 1), (2, 1)))
        self.assertAlmostEqual(hindsight(p, 1), 0.75)
        self.assertAlmostEqual(optimum(p, 1), 0.5)
        self.assertAlmostEqual(optimum(p, 2), 0.75)

    def test_commit_requires_a_common_plan(self):
        self.assertEqual(decide((3, 6), 2, 2), "D")
        self.assertEqual(decide((3, 6), 2, 0), "R")
        self.assertEqual(decide((3, 6), 3, 3), "P")

    def test_nonconformal_and_path(self):
        for menu in ((3, 6), (3, 5, 6), (7, 11, 13, 14)):
            for weight in (Fraction(1, 4), Fraction(1), Fraction(4)):
                example = witness(menu, weight)
                self.assertGreater(example["gap"], float(weight / (1 + weight)) - 0.02)
        self.assertIsNone(witness((1, 2, 4), Fraction(1)))

    def test_independent_cells(self):
        p = Problem((0.2, 0.6, 0.3), (3, 5, 6), ((3, 1), (6, 1)))
        for q, c in p.queries:
            observed = scores(p, 0, 0, q)
            expected = partition([sum(k >> j & 1 for j in range(3)) >= 2 for k in range(8)], q, p.probs)
            for a, b in zip(observed, expected, strict=True):
                self.assertAlmostEqual(a, b)

    def test_two_read_continuation(self):
        from diagnostics import panel_values
        from frontier import answers

        for n in (1, 2, 3):
            plans = tuple(3 << (2 * i) for i in range(n))
            first = sum(1 << (2 * i) for i in range(n))
            queries = tuple((first | plan, 1) for plan in plans)
            p = Problem((0.8, 0.4, 0.6, 0.5, 0.2, 0.7)[: 2 * n], plans, queries)
            for i, (mask, _) in enumerate(queries):
                pos, neg = panel_values(p.probs, i, 2)
                for weight in (0, 1, 4):
                    best = 0
                    for yes, mass in answers(p, mask):
                        alternatives = [scores(p, mask, yes, q) for q, _ in queries]
                        best += mass * max(a + weight * b for a, b in alternatives)
                    self.assertAlmostEqual(pos + weight * neg, best)
                for a, b in zip(panel_values(p.probs, i, 1), scores(p, 0, 0, mask), strict=True):
                    self.assertAlmostEqual(a, b)

    def test_twin_enumeration(self):
        from diagnostics import twin_gap

        self.assertEqual(twin_gap([3, 5, 6], 3, 6), 0)
        self.assertEqual(twin_gap([3, 5, 10], 7, 13), Fraction(1, 3))

    def test_exhaustive_menus(self):
        self.assertEqual(len(list(antichains(4))), 166)


if __name__ == "__main__":
    unittest.main()
