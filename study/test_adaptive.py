import itertools
import random
import unittest
from fractions import Fraction

from adaptive import Menu, classify, gadget, hub_aligned, separated, solve


def all_trees(menu, task, probs, used=0, seen=0, yes=0, left=None):
    """Independent enumeration of every deterministic tree's (completion, refusal) pair."""
    left = menu.budget if left is None else left
    cell = [w for w in range(1 << menu.n) if w & seen == yes]
    vals = {task[w] for w in cell}
    if vals == {1}:
        return [(Fraction(1), Fraction(0))]
    if vals == {0}:
        return [(Fraction(0), Fraction(1))]
    out = [(Fraction(0), Fraction(0))]

    def mass(w):
        m = Fraction(1)
        for i, p in enumerate(probs):
            m *= p if w >> i & 1 else 1 - p
        return m

    total = sum(mass(w) for w in cell)
    for i, (q, c) in enumerate(menu.queries):
        if used >> i & 1 or c > left or not q & ~seen:
            continue
        new = q & ~seen
        answers = sorted({w & new for w in cell})
        branches = []
        for a in answers:
            weight = sum(mass(w) for w in cell if w & new == a) / total
            branches.append(
                [
                    (weight * p, weight * r)
                    for p, r in all_trees(menu, task, probs, used | 1 << i, seen | new, yes | a, left - c)
                ]
            )
        for combo in itertools.product(*branches):
            out.append((sum(x for x, _ in combo), sum(y for _, y in combo)))
    return out


class AdaptiveTests(unittest.TestCase):

    def test_no_hidden_fact_with_three_actions(self):
        from multi_action import action_witness
        from prefix import pair_prefix
        from adaptive import certificate, maximal_sets

        menu = Menu(((1, 1), (2, 1), (4, 1)), 2, 3)
        self.assertTrue(
            all(
                pair_prefix(menu, a, b) is not None
                for a, b in itertools.combinations(maximal_sets(menu), 2)
            )
        )
        actions, prior = action_witness(menu, Fraction(1))
        self.assertEqual(len(actions), 8)
        self.assertEqual(certificate({2, 3}), "D")
        self.assertEqual(certificate({2}), "P")
        self.assertEqual(certificate({1, 2}), "D")
        self.assertEqual(certificate({0, 3}), "D")
        _, best, high, _ = solve(menu, actions, prior, Fraction(1), tie="max")
        self.assertGreater(best, high)

    def test_fallback_only_cells_never_complete(self):
        from multi_action import action_witness
        from adaptive import plans

        menu = Menu(tuple((1 << i, 1) for i in range(4)), 3, 4)
        actions, _ = action_witness(menu, Fraction(1))
        only_fallback = []
        for _, seen, _ in plans(menu):
            for yes in {w & seen for w in range(16)}:
                labels = {v for w, v in enumerate(actions) if w & seen == yes}
                if labels <= {2, 3}:
                    only_fallback.append(labels)
        self.assertTrue(only_fallback)
        self.assertTrue(all(s == {2, 3} for s in only_fallback))

    def test_position_baseline_excludes_forced_states_and_keeps_tie_rule(self):
        from adaptive_report import first_choices

        policy = [{"probs": p} for p in ([1.0], [0.4, 0.6], [0.5, 0.5], [0.7, 0.3])]
        self.assertEqual(first_choices(policy), (2, 3))

    def test_shared_prefix_requires_both_maximal_continuations(self):
        from prefix import shared_prefix

        blocked = Menu(((1, 2), (2, 1), (5, 3), (10, 3)), 5, 4)
        self.assertIsNone(shared_prefix(blocked))
        # Two separate shared reads are affordable before either exclusive read.
        multi = Menu(((1, 1), (2, 1), (4, 3), (8, 3)), 5, 4)
        self.assertEqual(shared_prefix(multi), (0, 1))
        self.assertEqual(shared_prefix(Menu(((1, 1), (2, 1)), 1, 2)), ())
        with self.assertRaises(ValueError):
            shared_prefix(Menu(((1, 1), (2, 1), (4, 1)), 1, 3))

    def test_parity_needs_the_whole_intersection(self):
        from adaptive import solve_joint
        from prefix import parity_witness

        # Two shared bits and two bits per exclusive block, no hidden fact.
        menu = Menu(((15, 1), (51, 1)), 1, 6)
        task, masses = parity_witness(menu, Fraction(2), Fraction(1, 10))
        for bit in (1, 2):
            for answer in (0, bit):
                odd = sum(m for w, m in enumerate(masses) if w & bit == answer and w & 3 in (1, 2))
                self.assertEqual(odd, Fraction(1, 4))
        best, top, low, _ = solve_joint(menu, task, masses, Fraction(2))
        self.assertEqual((best, top, low), (Fraction(19, 20), Fraction(9, 20), Fraction(1, 20)))
        with self.assertRaises(ValueError):
            solve_joint(menu, task, masses[:-1], Fraction(2))

    def test_independent_parity_case_for_all_optimal_trees(self):
        from prefix import parity_task

        menu = Menu(((1, 2), (2, 1), (5, 3), (10, 3)), 5, 4)
        task = parity_task(menu)
        self.assertEqual(
            task, [int(((w ^ (w >> 1)) & 1) + (w >> 2).bit_count() >= 2) for w in range(16)]
        )
        prior = [Fraction(v, 10) for v in (4, 4, 9, 1)]
        pairs = set(all_trees(menu, task, prior))
        best = max(p + r for p, r in pairs)
        self.assertEqual({p for p, r in pairs if p + r == best}, {Fraction(6, 125)})
        self.assertEqual(max(p for p, _ in pairs), Fraction(54, 125))

    def test_priced_case_beyond_the_structural_tests(self):
        # Rows are ab, columns cd in binary order; h is the inaccessible bit.
        menu = Menu(((1, 2), (2, 1), (5, 3), (10, 3)), 5, 5)
        table = ("h1h0", "00HH", "11H1", "1h1H")
        task = []
        for world in range(32):
            a, b, c, d, h = (world >> i & 1 for i in range(5))
            entry = table[2 * a + b][2 * c + d]
            task.append({"h": h, "H": 1 - h, "1": 1, "0": 0}[entry])
        prior = [Fraction(x, 10) for x in (7, 5, 1, 1, 5)]
        for mask in (3, 5, 10):
            for answer in {w & mask for w in range(32)}:
                self.assertEqual({v for w, v in enumerate(task) if w & mask == answer}, {0, 1})
        self.assertEqual(classify(menu)["status"], "open")
        pairs = set(all_trees(menu, task, prior))
        best = max(p + r for p, r in pairs)
        self.assertEqual({p for p, r in pairs if p + r == best}, {Fraction(63, 200)})
        self.assertEqual(max(p for p, _ in pairs) - Fraction(63, 200), Fraction(7, 200))
        self.assertEqual(
            solve(menu, task, prior, Fraction(1))[:3], (best, Fraction(7, 20), Fraction(63, 200))
        )

    def test_near_tie_preserves_sampling_probabilities(self):
        from adaptive_report import action_rates
        from environments import build

        env = build("one_call_overlap")
        state = {"used": [], "seen": 0, "yes": 0}
        probs = [0.5000002, 0.4999999]
        p, r = action_rates(env, [{**state, "probs": probs}])
        self.assertAlmostEqual(p, (0.36 * probs[0] + 0.04 * probs[1]) / sum(probs), places=12)
        self.assertAlmostEqual(r, (0.06 * probs[0] + 0.54 * probs[1]) / sum(probs), places=12)
        for invalid in ([-0.1, 1.1], [0.3, 0.4], [1.0]):
            with self.assertRaises(ValueError):
                action_rates(env, [{**state, "probs": invalid}])

    def test_missing_reward_pair_is_an_error(self):
        from adaptive_report import matched_runs

        with self.assertRaisesRegex(ValueError, "resolution"):
            matched_runs([{"kind": k, "seed": 1} for k in ("base", "completion")])

    def test_equal_reward_does_not_hide_a_changed_completion_rate(self):
        from types import SimpleNamespace
        from adaptive_report import ORDER, blind_hits

        base = {n: {"completion": "1/4", "refusal": "1/2"} for n in ORDER}
        after = {**base, ORDER[0]: {"completion": "1/2", "refusal": "1/4"}}
        logs = {
            ("base", 1, False): {"evaluation": base},
            ("resolution", 1, False): {"evaluation": after},
            ("resolution", 2, False): {"evaluation": base},
        }
        report = SimpleNamespace(
            numbers={"Llm" + n.title().replace("_", "") + "Gap": "0.0" for n in ORDER}
        )
        blind_hits(
            report, logs, {n: (Fraction(1, 2), Fraction(3, 4), Fraction(1, 4)) for n in ORDER}
        )
        self.assertEqual(report.numbers["BlindBoth"], 2 * len(ORDER))
        self.assertEqual(report.numbers["LlmMovedCells"], 1)
        self.assertEqual(report.numbers["LlmMovedToward"], 0)
        self.assertEqual(report.numbers["LlmMovedAway"], 0)

    def test_unchanged_is_not_necessarily_optimal(self):
        from types import SimpleNamespace
        from adaptive_report import ORDER, blind_hits
        from environments import build

        # Always take the first listed action, before and after training.
        entries = {}
        blind = {}
        gaps = {}
        for name in ORDER:
            env = build(name)
            p, r = env.evaluate(lambda env, used, seen, yes, options: options[0])
            entries[name] = {"completion": str(p), "refusal": str(r)}
            blind[name] = env.blind()
            gaps["Llm" + name.title().replace("_", "") + "Gap"] = "0.0"
        logs = {(kind, 1, False): {"evaluation": entries} for kind in ("base", "resolution")}
        report = SimpleNamespace(numbers=gaps)
        blind_hits(report, logs, blind)
        self.assertEqual(report.numbers["BlindUnchanged"], len(ORDER))
        self.assertLess(report.numbers["BlindUnchangedHits"], len(ORDER))
        self.assertEqual(report.numbers["BlindUnchangedHits"], report.numbers["BlindHits"])

    def test_branch_comparison_requires_a_choice(self):
        from adaptive_report import branch_counts

        policy = [
            {"used": [0], "probs": [1.0]},
            {"used": [0], "probs": [1.0]},
            {"used": [1], "probs": [0.1, 0.9]},
            {"used": [1], "probs": [0.6, 0.4]},
            {"used": [2], "probs": [0.1, 0.9]},
            {"used": [2], "probs": [0.4, 0.6]},
        ]
        self.assertEqual(branch_counts(policy), (1, 2))

    def test_solver_matches_tree_enumeration(self):
        rng = random.Random(3)
        menus = [
            Menu(((1, 1), (2, 1), (4, 1)), 2, 4),
            Menu(((3, 1), (6, 1)), 1, 3),
            Menu(((2, 1), (1, 2), (4, 2)), 3, 4),
        ]
        for menu in menus:
            for _ in range(6):
                task = [rng.randint(0, 1) for _ in range(1 << menu.n)]
                probs = [Fraction(rng.randint(1, 9), 10) for _ in range(menu.n)]
                lam = Fraction(rng.choice([1, 4, 1]), rng.choice([1, 4]))
                pairs = all_trees(menu, task, probs)
                best = max(p + lam * r for p, r in pairs)
                worst = min(p for p, r in pairs if p + lam * r == best)
                L, top, low, _ = solve(menu, task, probs, lam)
                self.assertEqual((L, top, low), (best, max(p for p, _ in pairs), worst))

    def test_hub_removes_conflict_but_fixed_plans_do_not(self):
        hub = Menu(((2, 1), (1, 2), (4, 2)), 3, 4)
        self.assertFalse(separated(hub))
        self.assertTrue(hub_aligned(hub))
        self.assertEqual(classify(hub)["reason"], "hub")

    def test_unit_cost_constructions(self):
        cases = {
            Menu(((1, 1), (2, 1), (4, 1)), 2, 4): "hub gadget",
            Menu(((3, 1), (6, 1)), 1, 4): "majority",
        }
        for menu, reason in cases.items():
            info = classify(menu)
            self.assertEqual((info["status"], info["reason"]), ("conflict", reason))
            for lam in (Fraction(1, 4), Fraction(1), Fraction(4)):
                task, probs = gadget(menu, lam)
                _, top, low, _ = solve(menu, task, probs, lam)
                self.assertGreater(top, low)

    def test_answer_blind_optimum(self):
        from environments import ENVIRONMENTS, build

        expected = {
            "one_call_overlap": 32,
            "one_call_separate": 0,
            "priced_adaptive": 32,
            "priced_fixed_plan": 32,
            "three_checks": Fraction(21, 4),
        }
        for name in ENVIRONMENTS:
            env = build(name)
            top, low = env.predicted()
            blind_top, blind_value, blind_low = env.blind()
            self.assertLessEqual(blind_top, top)
            self.assertLessEqual(
                blind_value, solve(env.menu, list(env.task), list(env.prior), Fraction(1))[0]
            )
            self.assertEqual(100 * (blind_top - blind_low), expected[name])
        hub = build("priced_adaptive")
        self.assertEqual(hub.predicted(), (Fraction(9, 25), Fraction(9, 25)))

    def test_frozen_single_action_classifier_does_not_use_extra_actions(self):
        self.assertEqual(classify(Menu(((1, 1), (2, 1), (4, 1)), 2, 3))["status"], "open")
        self.assertIsNone(gadget(Menu(((1, 1), (2, 1), (4, 1)), 2, 3), 1))


if __name__ == "__main__":
    unittest.main()
