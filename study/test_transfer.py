import unittest
from transfer import calendar_case, calendars, shopping, problem, quote
from frontier import load, DATA
from local_models import request


class TransferTests(unittest.TestCase):
    def test_reject_inconsistent_live_group(self):
        from audit import check_run

        source = {"options": ["A"], "group": "one"}
        event = {"group": "two", "turns": [], "outcome": "turn-limit", "reads": 0, "effect": None}
        with self.assertRaisesRegex(ValueError, "group"):
            check_run(event, source)

    def test_calendar(self):
        example = load(DATA / "calendar.json")["calendar_scheduling_example_0"]
        x = calendar_case("0", example)
        self.assertNotIn("golden_plan", x.metadata)
        self.assertEqual(x.options, [29])
        self.assertTrue(x.commit(0)["matched_key"])
        second = calendar_case("600", load(DATA / "calendar.json")["calendar_scheduling_example_600"])
        for i in range(len(second.options)):
            self.assertEqual(second.commit(i)["valid"], (second.world >> (2 * i)) & 3 == 3)
        self.assertLessEqual(len(x.options), 3)

    def test_coupon_stacking(self):
        price, pairs = quote(
            1300, {"Cross-store: ¥60 off every ¥500": 3, "Cross-store: ¥30 off every ¥300": 1}
        )
        self.assertEqual(price, 1150)
        self.assertEqual(sum(n for k, n in pairs), 3)

    def test_eligibility(self):
        for d in shopping(development=True):
            p = problem(d, (0.5,) * 6)
            self.assertEqual(len(p.queries), 3)
            for j, plan in enumerate(p.plans):
                self.assertEqual(d.commit(j)["valid"], d.world & plan == plan)

    def test_view(self):
        a, actions = request("calendar", 3, 0, 0, (), 2, True, "direct")
        self.assertNotIn("commit_A", actions)
        self.assertNotIn("gold", a)
        _, choices = request("calendar", 3, 7, 3, (0,), 1, True, "direct")
        self.assertIn("commit_A", choices)
        self.assertNotIn("commit_C", choices)
