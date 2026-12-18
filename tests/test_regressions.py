"""Regression tests for input-handling defects fixed in the core package."""
import unittest

from verification.evaluate import compare, evaluate
from verification.metrics import calibrate
from verification.schema import Bound, Metric, Task, number

M = Metric("v", "max", 0, 99, 1)
A = Task("A", ["one"], [M])
SUB = {"method": "x", "results": [{"task": "A", "settings": [{"id": "one", "values": {"v": 90}}]}]}


class CoreRegressionTest(unittest.TestCase):
    def test_huge_integers_are_rejected_as_values(self):
        for bad in (10**400, -10**400):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                number(bad)
        with self.assertRaises(ValueError):
            Metric("m", "max", 0, 10**400, 1)
        self.assertEqual(number(10**300), 1e300)
        self.assertEqual(number(-3), -3.0)

    def test_one_shot_task_iterables(self):
        listed = evaluate([A], SUB)
        self.assertEqual(evaluate(iter([A]), SUB), listed)
        self.assertEqual(evaluate((t for t in [A]), SUB), listed)
        rows = compare(iter([A]), [SUB, {**SUB, "method": "y"}], {"x"})
        self.assertEqual([r["method"] for r in rows], ["x", "y"])
        self.assertEqual(rows[1]["tasks"]["A"]["margin"], 0.0)

    def test_string_references_are_rejected(self):
        one = {**SUB, "method": "a"}
        two = {**SUB, "method": "b"}
        with self.assertRaises(ValueError):
            compare([A], [one, two], "ab")
        self.assertEqual(len(compare([A], [one, two], {"a"})), 2)

    def test_task_requires_metric_and_bound_objects(self):
        for metrics, bounds in (([object()], []), ([{"name": "v"}], []),
                                ([M], [object()]), ([M], [M])):
            with self.subTest(metrics=metrics, bounds=bounds), self.assertRaises(ValueError):
                Task("x", ["s"], metrics, bounds)
        self.assertEqual(Task("x", ["s"], [M], [Bound("c", "upper", 1, 1)]).bounds[0].name, "c")

    def test_calibrate_returns_float(self):
        value = calibrate([0, 0], 1)
        self.assertIs(type(value), float)
        self.assertEqual(value, 1.0)
        self.assertIs(type(calibrate([0, 0], 0, epsilon=2)), float)
        with self.assertRaises(ValueError):
            calibrate([0, 0], True)


if __name__ == "__main__":
    unittest.main()
