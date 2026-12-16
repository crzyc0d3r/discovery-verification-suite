import math
import unittest
from verification.metrics import calibrate, term
from verification.schema import Metric, Bound, Task
from verification.evaluate import setting


class MetricTest(unittest.TestCase):
    def test_anchor_points(self):
        m = Metric("a", "max", 0, 99, 1)
        self.assertEqual(term(m, 0), (0, False))
        self.assertAlmostEqual(term(m, 90)[0], .5)
        self.assertEqual(term(m, 99), (1, False))
        self.assertEqual(term(m, 100), (1, True))
        self.assertAlmostEqual(term(Metric("b", "min", 99, 0, 1), 9)[0], .5)

    def test_units_and_finiteness(self):
        for factor in [1e-80, 1., 1000.]:
            m = Metric("m", "max", 0, 99 * factor, factor)
            self.assertAlmostEqual(term(m, factor * 90)[0], .5)
        m = Metric("m", "max", 0, 1, 1e-320)
        values = [term(m, x)[0] for x in [-1., 0., 1e-10, .5, 1 - 1e-12, 1., 2.]]
        self.assertTrue(all(math.isfinite(x) for x in values))
        self.assertEqual(sorted(values), values)

    def test_bounds(self):
        t = Task("x", ["s"], [Metric("a", "max", 0, 99, 1, 3),
                               Metric("b", "min", 99, 0, 1)],
                 [Bound("cost", "upper", 2, 1), Bound("recall", "lower", 4, 2)])
        for i in range(3):
            v = dict(a=99, b=9, cost=2 + int(i > 0), recall=4 - 2 * int(i > 1))
            r = setting(t, v)
            self.assertAlmostEqual(r["base"], .875)
            self.assertAlmostEqual(r["score"], .875 * math.exp(-i))

    def test_floor(self):
        self.assertEqual(calibrate([1, 2, 3], .2), 1)
        self.assertEqual(calibrate([0, 0], .1), .1)
        with self.assertRaises(ValueError):
            calibrate([3], 1)

    def test_invalid_anchors_and_data(self):
        for args in [("max", 1, 1, 1), ("min", 0, 4, 1), ("bad", 0, 1, 3),
                     ("max", 0, 1, 0), ("max", 0, 1, math.nan), ("max", 0, 1, 1, 0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                Metric("m", *args)
        with self.assertRaises(ValueError):
            Bound("cost", "upper", 1, 0)
        with self.assertRaises(ValueError):
            term(Metric("m", "max", 0, 1, 1), math.nan)
