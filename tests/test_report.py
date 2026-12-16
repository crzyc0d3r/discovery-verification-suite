import json
import math
import subprocess
import sys
import unittest
from verification.schema import Metric, Task
from verification.evaluate import compare, evaluate
from verification.__main__ import unique_keys

M = Metric("v", "max", 0, 99, 1)
A = Task("A", ["one", "two"], [M])
B = Task("B", ["one"], [M])


def result(name, *scores):
    return {"method": name, "results": [
        {"task": "A", "settings": [
            {"id": k, "values": {"v": s}} for k, s in zip(A.settings, scores)]},
        {"task": "B", "settings": [{"id": "one", "values": {"v": 99}}]}]}


class ReportTest(unittest.TestCase):
    def test_hierarchy_and_failure(self):
        for data in [result("x", 99), result("x", 99, None), result("x", 99, math.nan),
                     result("x", 99, "bad"), result("x", 99, False)]:
            r = evaluate([A, B], data)
            self.assertEqual(r["score"], 75)
            self.assertIn("failure", r["tasks"]["A"]["settings"]["two"])

    def test_best_setting_bias(self):
        x = 100 - math.sqrt(10)
        r = compare([A, B], [result("specialist", 99, 0), result("steady", x, x)], {"steady"})
        self.assertEqual(r[0]["method"], "steady")
        self.assertAlmostEqual(r[0]["tasks"]["A"]["score"], 75)
        self.assertLess(r[0]["naive"], r[1]["naive"])

    def test_changing_reference(self):
        methods = [result("weak", 0, 0), result("test", 90, 90), result("strong", 99, 99)]
        left, right = [compare([A, B], methods, refs) for refs in ({"weak"}, {"weak", "strong"})]
        self.assertEqual([r["score"] for r in left], [r["score"] for r in right])
        self.assertNotEqual(left[1]["tasks"]["A"]["margin"], right[1]["tasks"]["A"]["margin"])

    def test_invalid_ids_and_overrides(self):
        with self.assertRaises(ValueError):
            Task("A", ["x", "x"], [M])
        with self.assertRaises(ValueError):
            evaluate([A, B], {**result("x"), "score": 100})
        with self.assertRaises(ValueError):
            evaluate([A, B], {**result("x"), "rubric": {}})
        for key in ["one", "other"]:
            bad = result("x", 99, 10)
            bad["results"][0]["settings"][1]["id"] = key
            with self.assertRaises(ValueError):
                evaluate([A, B], bad)
        with self.assertRaises(ValueError):
            evaluate([A, A], result("x"))
        with self.assertRaises(ValueError):
            json.loads('{"x":1,"x":2}', object_pairs_hook=unique_keys)

    def test_unknown_and_duplicate_tasks(self):
        for k in ["A", "bad"]:
            bad = result("x")
            bad["results"][1]["task"] = k
            with self.assertRaises(ValueError):
                evaluate([A, B], bad)

    def test_cli_json(self):
        rows = json.loads(subprocess.check_output(
            [sys.executable, "-B", "-m", "verification", "--json"]))
        self.assertEqual(rows[0]["method"], "balanced")
        self.assertEqual(max(rows, key=lambda r: r["naive"])["method"], "specialist")
