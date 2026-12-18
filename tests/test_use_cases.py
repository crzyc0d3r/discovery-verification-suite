"""Tests for the practical use cases and their benchmark harness.

The reference implementations below (``ref_term``, ``ref_overall``) are written
directly from the README formulas, independently of ``verification``, so a
change to the core log-gap, penalty or aggregation rules fails these tests.
"""
import copy
import json
import math
import os
import subprocess
import sys
import tracemalloc
import unittest
from pathlib import Path

from benchmarks import bench_use_cases as bench
from use_cases import floor_calibration as fc
from use_cases import leaderboard_intake as li
from use_cases import run_all
from use_cases._stats import kendall_tau_scores, materialize, percentile
from verification.evaluate import evaluate
from verification.schema import parse_tasks

ROOT = Path(__file__).resolve().parents[1]


def ref_term(direction, skill, limit, floor, x):
    gap = max(0.0, limit - x) if direction == "max" else max(0.0, x - limit)
    span = abs(limit - skill)
    if gap >= span:
        return 0.0
    return max(0.0, min(1.0, 1.0 - math.log1p(gap / floor) / math.log1p(span / floor)))


def ref_overall(rubric, submission):
    """Score a valid submission from the README rules alone (0-100 scale)."""
    reported = {(r["task"], s["id"]): s.get("values")
                for r in submission["results"] for s in r["settings"]}
    task_scores = []
    for task in rubric:
        settings = []
        for sid in task["settings"]:
            values = reported.get((task["name"], sid))
            names = [m["name"] for m in task["metrics"]] + [b["name"] for b in task["bounds"]]
            if not isinstance(values, dict) or set(values) != set(names) or any(
                    type(values[n]) not in (int, float) or not math.isfinite(values[n])
                    for n in names):
                settings.append(0.0)
                continue
            weights = [m.get("weight", 1.0) for m in task["metrics"]]
            terms = [ref_term(m["direction"], m["skill"], m["limit"], m["floor"],
                              values[m["name"]]) for m in task["metrics"]]
            base = sum(w * t for w, t in zip(weights, terms)) / sum(weights)
            over = 0.0
            for b in task["bounds"]:
                sign = 1.0 if b["side"] == "upper" else -1.0
                over += max(0.0, sign * (values[b["name"]] - b["limit"]) / b["tolerance"])
            settings.append(base * math.exp(-over))
        task_scores.append(100.0 * sum(settings) / len(settings))
    return sum(task_scores) / len(task_scores)


def env(hashseed="0"):
    out = {k: v for k, v in os.environ.items()
           if not any(s in k.upper() for s in ("API_KEY", "TOKEN", "SECRET"))}
    out.update(PYTHONHASHSEED=hashseed, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    return out


def cli(*args, hashseed="0"):
    return subprocess.run([sys.executable, "-B", *args], cwd=ROOT, env=env(hashseed),
                          capture_output=True, text=True, encoding="utf-8", timeout=300)


def small_rubric():
    return [{"name": "t", "settings": ["a", "b"],
             "metrics": [{"name": "acc", "direction": "max", "skill": 0, "limit": 99,
                          "floor": 1}],
             "bounds": [{"name": "cost", "side": "upper", "limit": 10, "tolerance": 2}]}]


def small_sub(method, a=90, b=90, cost=5):
    return {"method": method, "results": [{"task": "t", "settings": [
        {"id": "a", "values": {"acc": a, "cost": cost}},
        {"id": "b", "values": {"acc": b, "cost": cost}}]}]}


class LeaderboardIntakeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = li.run()
        cls.metrics = cls.report["metrics"]
        cls.board = {r["method"]: r for r in cls.report["result"]["leaderboard"]}
        cls.scenario = li.build_scenario(li.DEFAULT_SEED)

    def test_intake_counts_and_quarantine_reasons(self):
        m = self.metrics
        self.assertEqual((m["submissions_received"], m["accepted"], m["quarantined"]), (14, 12, 2))
        self.assertEqual((m["missing_settings"], m["failed_settings"], m["penalized_settings"],
                          m["review_flags"]), (6, 1, 14, 0))
        q = self.report["result"]["quarantined"]
        self.assertEqual([(e["index"], e["method"]) for e in q], [(12, "kestrel"), (13, "lumen")])
        self.assertIn("expected precisely", q[0]["reason"])
        self.assertEqual(q[1]["reason"], "duplicate or unknown setting")

    def test_scores_match_independent_formula(self):
        subs = {s["method"]: s for s in self.scenario["submissions"]}
        for method, row in self.board.items():
            with self.subTest(method=method):
                self.assertAlmostEqual(row["score"], ref_overall(li.RUBRIC, subs[method]), places=9)
        self.assertAlmostEqual(self.board["frontier_2026"]["score"], 63.993074903038654, places=9)
        self.assertAlmostEqual(self.board["harbor"]["score"], 26.721044045079505, places=9)
        self.assertAlmostEqual(self.board["isle"]["score"], 24.650602279062667, places=9)
        # Overspenders actively violate the lower-bound catalog_coverage constraint (< 60).
        for name in ("harbor", "isle"):
            recs = next(r for r in subs[name]["results"] if r["task"] == "product_recs")
            for item in recs["settings"]:
                self.assertLess(item["values"]["catalog_coverage"], 60.0)

    def test_per_setting_evidence(self):
        ember = self.board["ember"]["tasks"]["ticket_routing"]
        self.assertEqual((ember["missing"], ember["failed"], ember["penalized"]), (0, 1, 0))
        for name in ("fjord", "glacier"):
            self.assertEqual([t["missing"] for t in self.board[name]["tasks"].values()], [1, 1, 1])
        for name in ("harbor", "isle"):
            self.assertEqual([t["penalized"] for t in self.board[name]["tasks"].values()], [4, 3, 0])

    def test_full_rule_versus_naive_rules(self):
        orders = self.report["result"]["orders"]
        self.assertEqual(orders["full_evaluation"],
                         ["frontier_2026", "atlas", "borealis", "cinder", "ember", "dune",
                          "juniper", "public_baseline", "fjord", "harbor", "glacier", "isle"])
        self.assertEqual(orders["raw_reported_mean"][:3], ["frontier_2026", "harbor", "atlas"])
        self.assertEqual(orders["best_setting_only"][0], "juniper")
        m = self.metrics
        self.assertEqual(m["gaming_paid_off"],
                         {"full_evaluation": 0, "raw_reported_mean": 2, "best_setting_only": 0})
        self.assertEqual(m["mean_rank_gain_from_gaming"],
                         {"full_evaluation": -4.0, "raw_reported_mean": 2.5,
                          "best_setting_only": -1.75})
        self.assertEqual(m["gaming_agents_in_top3"],
                         {"full_evaluation": 0, "raw_reported_mean": 1, "best_setting_only": 0})
        self.assertEqual(m["specialist_rank"],
                         {"full_evaluation": 7, "raw_reported_mean": 12, "best_setting_only": 1})
        self.assertEqual(m["top_method"], "frontier_2026")

    def test_gaming_never_pays_under_full_rule(self):
        incentive = self.report["result"]["incentive"]
        self.assertEqual(sorted(incentive), ["fjord", "glacier", "harbor", "isle"])
        for method, rules in incentive.items():
            full = rules["full_evaluation"]
            self.assertGreater(full["gamed_rank"], full["honest_rank"], method)
        self.assertEqual(incentive["harbor"]["raw_reported_mean"],
                         {"gamed_rank": 2, "honest_rank": 8})
        self.assertEqual(incentive["fjord"]["full_evaluation"],
                         {"gamed_rank": 9, "honest_rank": 6})
        self.assertEqual(incentive["harbor"]["full_evaluation"],
                         {"gamed_rank": 10, "honest_rank": 6})

    def test_cherry_picking_cannot_raise_full_score(self):
        honest = self.scenario["honest"]["fjord"]
        gamed = next(s for s in self.scenario["submissions"] if s["method"] == "fjord")
        tasks = parse_tasks(copy.deepcopy(list(li.RUBRIC)))
        self.assertLess(evaluate(tasks, gamed)["score"], evaluate(tasks, honest)["score"])
        # Dropping a setting never helps: remove each reported setting in turn.
        full = evaluate(tasks, honest)["score"]
        for t, row in enumerate(honest["results"]):
            for i in range(len(row["settings"])):
                fewer = copy.deepcopy(honest)
                del fewer["results"][t]["settings"][i]
                self.assertLess(evaluate(tasks, fewer)["score"], full)

    def test_reference_addition_keeps_absolute_scores(self):
        shift = self.metrics["reference_addition_max_score_shift"]
        self.assertEqual(shift["full_evaluation"], 0.0)
        self.assertAlmostEqual(shift["percent_of_best_reference"], 18.1721, places=4)
        subs = self.scenario["submissions"]
        early = li.intake(li.RUBRIC, [s for s in subs if s["method"] != "frontier_2026"],
                          ["public_baseline"])
        late = li.intake(li.RUBRIC, subs, li.LATE_REFERENCES)
        late_rows = {r["method"]: r for r in late["leaderboard"]}
        early_rows = {r["method"]: r for r in early["leaderboard"]}
        for task in ("ticket_routing", "product_recs", "intent_detection"):
            early_anchor = early_rows["public_baseline"]["tasks"][task]["score"]
            late_anchor = max(late_rows[r]["tasks"][task]["score"] for r in li.LATE_REFERENCES)
            self.assertGreater(late_anchor, early_anchor)
            for method, row in early_rows.items():
                self.assertEqual(row["score"], late_rows[method]["score"])
                self.assertEqual(row["tasks"][task]["score"], late_rows[method]["tasks"][task]["score"])
                self.assertAlmostEqual(row["tasks"][task]["margin"], row["tasks"][task]["score"]
                                       - early_anchor, places=12)
                self.assertAlmostEqual(late_rows[method]["tasks"][task]["margin"],
                                       row["tasks"][task]["score"] - late_anchor, places=12)
        self.assertGreater(early_rows["atlas"]["tasks"]["ticket_routing"]["margin"], 0)
        self.assertLess(late_rows["atlas"]["tasks"]["ticket_routing"]["margin"], 0)

    def test_raw_percentage_baseline(self):
        subs = self.scenario["submissions"]
        table = dict(li.raw_percentage_leaderboard(li.RUBRIC, subs))
        self.assertEqual(len(table), 14)
        harbor = next(s for s in subs if s["method"] == "harbor")
        limits = {"macro_f1": 98, "recall_at_20": 95, "accuracy": 99}
        values = [100 * v / limits[k] for r in harbor["results"] for s in r["settings"]
                  for k, v in s["values"].items() if k in limits]
        self.assertAlmostEqual(table["harbor"], sum(values) / len(values), places=12)
        self.assertAlmostEqual(table["harbor"], 94.76120532210757, places=9)
        ember_values = next(s for s in subs if s["method"] == "ember")
        self.assertEqual(ember_values["results"][0]["settings"][1]["values"]["macro_f1"], "n/a")

    def test_raw_percentage_unhashable_and_extreme_values(self):
        rubric = small_rubric()
        unhashable = {"method": "u", "results": [{"task": ["list"], "settings": []}]}
        extreme = small_sub("big", a=1e307, b=-1e307)
        extreme_pos = small_sub("pos", a=1e307, b=1e307)
        fsum_overflow = small_sub("ovf", a=9e307, b=9e307)
        table = dict(li.raw_percentage_leaderboard(
            rubric, [unhashable, extreme, extreme_pos, fsum_overflow]))
        self.assertIsNone(table["u"])
        self.assertIsNone(table["ovf"])
        self.assertTrue(table["big"] is None or math.isfinite(table["big"]))
        self.assertTrue(table["pos"] is None or math.isfinite(table["pos"]))
        json.dumps(table, allow_nan=False)
        min_rubric = [{"name": "t", "settings": ["a", "b"],
                       "metrics": [{"name": "loss", "direction": "min", "skill": 99, "limit": 0,
                                    "floor": 1}], "bounds": []}]
        min_ovf = {"method": "minovf", "results": [{"task": "t", "settings": [
            {"id": "a", "values": {"loss": -1e308}}, {"id": "b", "values": {"loss": -1e308}}]}]}
        self.assertIsNone(dict(li.raw_percentage_leaderboard(min_rubric, [min_ovf]))["minovf"])
        out = li.intake(rubric, [extreme, extreme_pos, fsum_overflow], ["pos"])
        json.dumps(out, allow_nan=False)
        # Quarantined duplicate sharing a method name must not overwrite the accepted raw mean.
        dup_batch = [small_sub("alice", a=95, b=95),
                     {**small_sub("alice", a=10, b=10), "score": 999}]
        dup_res = li.intake(rubric, dup_batch, ["alice"])
        raw_means = li._accepted_raw_means(rubric, dup_batch, dup_res["accepted"],
                                           dup_res["quarantined"])
        self.assertAlmostEqual(raw_means["alice"], 100.0 * 95 / 99, places=9)
        with self.assertRaises(ValueError):
            li.raw_percentage_leaderboard(
                [{"name": "t", "settings": ["a"], "metrics": [{"bogus": 1}], "bounds": []}],
                [small_sub("x")])

    def test_intake_edge_and_invalid_inputs(self):
        rubric = small_rubric()
        with self.assertRaises(ValueError):
            li.intake(rubric, [], ["x"])
        with self.assertRaises(ValueError):
            li.intake(rubric, "not a list", ["x"])
        with self.assertRaises(ValueError):
            li.intake(rubric, {"method": "x"}, ["x"])
        with self.assertRaises(ValueError):
            li.intake(rubric, [small_sub("x")], "x")
        with self.assertRaises(ValueError):
            li.intake(rubric, [small_sub("x")], [])
        with self.assertRaises(ValueError):
            li.intake(rubric, [small_sub("x")], ["x", "x"])
        with self.assertRaises(ValueError):
            li.intake(rubric, [small_sub("x")], ["missing"])
        with self.assertRaises(ValueError):
            li.intake(rubric, [small_sub("x")], [7])
        bad_rubric = copy.deepcopy(rubric)
        bad_rubric[0]["metrics"][0]["limit"] = 0
        with self.assertRaises(ValueError):
            li.intake(bad_rubric, [small_sub("x")], ["x"])
        extra_key = copy.deepcopy(rubric)
        extra_key[0]["metrics"][0]["bogus"] = 1
        with self.assertRaises(ValueError):
            li.intake(extra_key, [small_sub("x")], ["x"])
        with self.assertRaises(ValueError):
            li.intake(rubric, [{"method": "x", "score": 1, "results": []}], ["x"])

    def test_quarantine_rules(self):
        rubric = small_rubric()
        generator_inside = small_sub("gen")
        generator_inside["results"][0]["settings"][0]["values"]["acc"] = (i for i in [1])
        batch = [small_sub("ok"), "text", None, small_sub(["unhashable"]), small_sub(True),
                 small_sub("   "), small_sub(" OK "), generator_inside, small_sub("other", a=50)]
        out = li.intake(rubric, batch, ["ok"])
        self.assertEqual(out["accepted"], ["ok", "other"])
        reasons = {e["index"]: e["reason"] for e in out["quarantined"]}
        self.assertEqual(sorted(reasons), [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(reasons[1], "submission must be a JSON object")
        self.assertEqual(reasons[6], "duplicate method identifier")
        self.assertIn("generator", reasons[7])
        self.assertEqual([e["method"] for e in out["quarantined"]],
                         [None, None, None, None, "   ", " OK ", "gen"])
        other = out["leaderboard"][1]
        self.assertAlmostEqual(other["score"], 100 * (ref_term("max", 0, 99, 1, 50)
                                                      + ref_term("max", 0, 99, 1, 90)) / 2,
                               places=12)

    def test_malformed_values_fail_only_their_setting(self):
        rubric = small_rubric()
        for bad in (math.nan, math.inf, True, "90", None, 10**400):
            with self.subTest(bad=bad):
                out = li.intake(rubric, [small_sub("x", b=bad)], ["x"])
                row = out["leaderboard"][0]
                self.assertEqual(row["tasks"]["t"]["failed"], 1)
                self.assertAlmostEqual(row["score"], 50 * ref_term("max", 0, 99, 1, 90), places=12)

    def test_upper_and_lower_bound_penalties_are_exponential(self):
        rubric = small_rubric()
        base = li.intake(rubric, [small_sub("x", cost=10)], ["x"])["leaderboard"][0]["score"]
        one = li.intake(rubric, [small_sub("x", cost=12)], ["x"])["leaderboard"][0]["score"]
        two = li.intake(rubric, [small_sub("x", cost=14)], ["x"])["leaderboard"][0]["score"]
        self.assertAlmostEqual(one, base * math.exp(-1), places=12)
        self.assertAlmostEqual(two, base * math.exp(-2), places=12)
        self.assertAlmostEqual(base, 100 * ref_term("max", 0, 99, 1, 90), places=12)

        lower_rubric = [{"name": "t", "settings": ["a"],
                         "metrics": [{"name": "acc", "direction": "max", "skill": 0, "limit": 99,
                                      "floor": 1}],
                         "bounds": [{"name": "coverage", "side": "lower", "limit": 80,
                                     "tolerance": 10}]}]

        def cov_sub(cov):
            return {"method": "x", "results": [{"task": "t", "settings": [
                {"id": "a", "values": {"acc": 90, "coverage": cov}}]}]}

        ok_row = li.intake(lower_rubric, [cov_sub(80)], ["x"])["leaderboard"][0]
        drop1 = li.intake(lower_rubric, [cov_sub(70)], ["x"])["leaderboard"][0]
        drop2 = li.intake(lower_rubric, [cov_sub(60)], ["x"])["leaderboard"][0]
        self.assertEqual(ok_row["tasks"]["t"]["penalized"], 0)
        self.assertEqual(drop1["tasks"]["t"]["penalized"], 1)
        self.assertEqual(drop2["tasks"]["t"]["penalized"], 1)
        self.assertAlmostEqual(drop1["score"], ok_row["score"] * math.exp(-1), places=12)
        self.assertAlmostEqual(drop2["score"], ok_row["score"] * math.exp(-2), places=12)

    def test_beyond_limit_sets_review_flag_and_clamps_score(self):
        rubric = small_rubric()
        out = li.intake(rubric, [small_sub("x", a=99.5, b=99.0)], ["x"])
        row = out["leaderboard"][0]
        self.assertEqual(row["score"], 100.0)
        self.assertEqual(row["tasks"]["t"]["review_flags"], 1)

    def test_generator_inputs_match_lists(self):
        subs = self.scenario["submissions"]
        a = li.intake(li.RUBRIC, subs, li.LATE_REFERENCES)
        b = li.intake(iter(li.RUBRIC), (s for s in subs), iter(li.LATE_REFERENCES))
        self.assertEqual(a, b)

    def test_inputs_not_mutated_and_outputs_isolated(self):
        subs = li.build_scenario(li.DEFAULT_SEED)["submissions"]
        rubric = copy.deepcopy(list(li.RUBRIC))
        snapshot, rubric_snapshot = copy.deepcopy(subs), copy.deepcopy(rubric)
        first = li.intake(rubric, subs, li.LATE_REFERENCES)
        self.assertEqual(subs, snapshot)
        self.assertEqual(rubric, rubric_snapshot)
        expected = copy.deepcopy(first)
        # Mutating the inputs afterwards must not change the returned report ...
        subs[2]["results"][0]["settings"][0]["values"]["macro_f1"] = 0
        rubric[0]["metrics"][0]["limit"] = 50
        self.assertEqual(first, expected)
        # ... and mutating nested outputs must not leak into a later call.
        first["leaderboard"][0]["tasks"]["ticket_routing"]["score"] = -1
        first["quarantined"].clear()
        again = li.intake(li.RUBRIC, snapshot, li.LATE_REFERENCES)
        self.assertEqual(again, expected)

    def test_run_isolation_and_determinism(self):
        first = li.run()
        first["result"]["leaderboard"][0]["tasks"]["ticket_routing"]["settings"] = None
        first["metrics"]["gaming_paid_off"]["full_evaluation"] = 99
        first["result"]["orders"]["full_evaluation"].reverse()
        second = li.run()
        self.assertEqual(second, self.report)
        self.assertEqual(li.RUBRIC[0]["metrics"][0]["limit"], 98)
        self.assertNotEqual(li.run(7)["result"]["leaderboard"], self.report["result"]["leaderboard"])

    def test_seed_validation(self):
        for bad in (True, -1, 1.5, "1", None, 2**63):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                li.run(bad)


class FloorCalibrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = fc.run()
        cls.metrics = cls.report["metrics"]
        cls.policies = cls.report["result"]["policies"]

    def test_sampling_error_and_floor_rule(self):
        self.assertAlmostEqual(fc.sampling_error(98.0, 1000), 100 * math.sqrt(.98 * .02 / 1000))
        self.assertEqual(fc.sampling_error(100.0, 50), 0.0)
        out = fc.calibrate_floor({"a": [98.0, 98.5, 97.5], "b": [97.9, 98.1]},
                                 {"a": 1000, "b": 100000})
        self.assertAlmostEqual(out["per_setting"]["a"]["floor"], 0.5, places=12)
        self.assertAlmostEqual(out["per_setting"]["b"]["floor"], math.sqrt(0.02), places=12)
        self.assertAlmostEqual(out["floor"], 0.5, places=12)
        # Sampling error dominates when repeats agree.
        tight = fc.calibrate_floor({"a": [98.0, 98.0]}, {"a": 100})
        self.assertAlmostEqual(tight["floor"], 100 * math.sqrt(.98 * .02 / 100), places=12)

    def test_calibrated_floors_and_frozen_rubric(self):
        cal = self.report["result"]["calibration"]
        self.assertEqual(self.metrics["calibrated_floor"],
                         {"document_triage": 0.381423, "spam_screening": 0.162645})
        for task, info in cal.items():
            self.assertEqual(info["floor"], max(v["floor"] for v in info["per_setting"].values()))
            for v in info["per_setting"].values():
                self.assertEqual(v["floor"], max(1e-9, v["pilot_sd"], v["sampling_error"]))
        rubric = self.report["result"]["frozen_rubric"]
        tasks = parse_tasks(copy.deepcopy(rubric))
        self.assertEqual([t.name for t in tasks], ["document_triage", "spam_screening"])
        self.assertEqual(tasks[0].metrics[0].floor, cal["document_triage"]["floor"])
        self.assertEqual(tasks[1].settings, ("newsletters", "transactional"))

    def test_policy_audit_exact_values(self):
        m = self.metrics
        self.assertEqual(m["frontier_rerun_sd"],
                         {"epsilon": 11.0605, "calibrated": 2.7204, "near_linear": 0.1655})
        self.assertEqual(m["frontier_spread"],
                         {"epsilon": 41.6372, "calibrated": 50.0074, "near_linear": 10.0763})
        self.assertEqual(m["min_adjacent_snr"],
                         {"epsilon": 1.1818, "calibrated": 3.1762, "near_linear": 3.1437})
        self.assertEqual(m["adjacent_flip_rate"],
                         {"epsilon": 0.016, "calibrated": 0.004, "near_linear": 0.009})
        self.assertEqual(m["beyond_limit_rate"], 0.0705)
        self.assertEqual(self.policies["calibrated"]["mean_score"]["orion"], 94.2752)

    def test_calibration_tradeoff_invariants(self):
        eps, cal, lin = (self.policies[p] for p in ("epsilon", "calibrated", "near_linear"))
        self.assertGreater(eps["frontier_rerun_sd"], 3 * cal["frontier_rerun_sd"])
        self.assertGreater(cal["min_adjacent_snr"], 2 * eps["min_adjacent_snr"])
        self.assertLess(cal["adjacent_flip_rate"], eps["adjacent_flip_rate"])
        self.assertGreater(cal["frontier_spread"], 4 * lin["frontier_spread"])
        self.assertGreaterEqual(cal["min_adjacent_snr"], 0.9 * lin["min_adjacent_snr"])
        for policy in self.policies.values():
            means = list(policy["mean_score"].values())
            self.assertEqual(means, sorted(means, reverse=True))

    def test_scores_match_independent_formula(self):
        spec = fc._check_spec(fc.SPEC)
        systems = fc._check_systems(fc.SYSTEMS, spec)
        draws = fc.simulate_reruns(spec, systems, 3, 11)
        rubric = fc.freeze_rubric(spec, {"document_triage": 0.4, "spam_screening": 0.15})
        tasks = parse_tasks(copy.deepcopy(rubric))
        for batch in draws:
            for sub in batch:
                self.assertAlmostEqual(evaluate(tasks, sub)["score"], ref_overall(rubric, sub),
                                       places=9)

    def test_audit_policy_on_hand_made_draws_and_ties(self):
        rubric = fc.freeze_rubric(fc._check_spec(fc.SPEC[:1]), {"document_triage": 1.0})
        tasks = parse_tasks(rubric)

        def sub(name, acc):
            return {"method": name, "results": [{"task": "document_triage", "settings": [
                {"id": s, "values": {"accuracy": acc}} for s in ("contracts", "emails", "invoices")]}]}

        draws = [[sub("a", 99.5), sub("b", 90.0)], [sub("a", 89.0), sub("b", 90.0)]]
        out = fc.audit_policy(tasks, draws, ["a", "b"])
        a = [100 * ref_term("max", 0, 99, 1, 99.5), 100 * ref_term("max", 0, 99, 1, 89.0)]
        self.assertAlmostEqual(out["mean_score"]["a"], round(sum(a) / 2, 4))
        self.assertEqual(out["adjacent_flip_rate"], 0.5)
        self.assertEqual(out["mean_kendall_tau"], 0.0)
        self.assertEqual(out["beyond_limit_rate"], 0.25)
        steady = fc.audit_policy(tasks, [[sub("a", 98.0), sub("b", 90.0)]] * 2, ["a", "b"])
        self.assertIsNone(steady["min_adjacent_snr"])
        self.assertEqual(steady["frontier_rerun_sd"], 0.0)
        # Exact score ties must not depend on alphabetical name order.
        tied_ab = fc.audit_policy(tasks, [[sub("alpha", 99.0), sub("beta", 99.0)]] * 2,
                                  ["alpha", "beta"])
        tied_za = fc.audit_policy(tasks, [[sub("zeta", 99.0), sub("alpha", 99.0)]] * 2,
                                  ["zeta", "alpha"])
        self.assertEqual(tied_ab["mean_kendall_tau"], 0.0)
        self.assertEqual(tied_za["mean_kendall_tau"], 0.0)
        # One-shot generators for tasks, draws, and true_order must match list inputs.
        gen_out = fc.audit_policy((t for t in tasks), (iter(b) for b in draws), iter(["a", "b"]))
        self.assertEqual(gen_out, out)

    def test_audit_policy_rejects_malformed_draws(self):
        rubric = fc.freeze_rubric(fc._check_spec(fc.SPEC[:1]), {"document_triage": 1.0})
        tasks = parse_tasks(rubric)

        def sub(name, acc):
            return {"method": name, "results": [{"task": "document_triage", "settings": [
                {"id": s, "values": {"accuracy": acc}} for s in ("contracts", "emails", "invoices")]}]}

        # Duplicate method inside a batch must raise ValueError instead of misaligning draws.
        dup_draws = [[sub("a", 99.0), sub("a", 10.0), sub("b", 90.0)],
                     [sub("a", 99.0), sub("b", 90.0)]]
        for bad_tasks, bad_draws, bad_order in (
                ([], [[sub("a", 99.0), sub("b", 90.0)]], ["a", "b"]),
                (tasks, [], ["a", "b"]),
                (tasks, dup_draws, ["a", "b"]),
                (tasks, [[sub("a", 99.0)]], ["a", "b"]),
                (tasks, [[sub("a", 99.0), sub("b", 90.0), sub("c", 80.0)]], ["a", "b"]),
                (tasks, [[sub("a", 99.0), "not_a_dict"]], ["a", "b"]),
                (tasks, [[sub("a", 99.0), sub("b", 90.0)]], ["a"]),
                (tasks, [[sub("a", 99.0), sub("b", 90.0)]], ["a", "a"])):
            with self.subTest(bad_order=bad_order), self.assertRaises(ValueError):
                fc.audit_policy(bad_tasks, bad_draws, bad_order)

    def test_invalid_inputs(self):
        for bad in (True, 1, 0, -5, 2.0, "200", None, 100_001):
            with self.subTest(runs=bad), self.assertRaises(ValueError):
                fc.audit(runs=bad)
        for bad in (False, -1, 3.0):
            with self.subTest(seed=bad), self.assertRaises(ValueError):
                fc.audit(seed=bad)
        with self.assertRaises(ValueError):
            fc.audit(spec=[])
        with self.assertRaises(ValueError):
            fc.audit(spec="spec")
        with self.assertRaises(ValueError):
            fc.audit(spec=[fc.SPEC[0], fc.SPEC[0]])
        for field, value in (("seed_sd", math.nan), ("seed_sd", 0), ("pilot_level", True),
                             ("test_sizes", {"a": True}), ("test_sizes", {"a": 0}),
                             ("test_sizes", {}), ("task", "  ")):
            spec = copy.deepcopy(list(fc.SPEC))
            spec[0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                fc.audit(spec=spec, runs=2)
        missing = copy.deepcopy(list(fc.SPEC))
        del missing[0]["limit"]
        with self.assertRaises(ValueError):
            fc.audit(spec=missing, runs=2)
        for systems in ([fc.SYSTEMS[0]], [fc.SYSTEMS[0], fc.SYSTEMS[0]],
                        [("x", {"document_triage": 98.0}), fc.SYSTEMS[1]],
                        [("x", {"document_triage": math.nan, "spam_screening": 1}), fc.SYSTEMS[1]],
                        [("x",), fc.SYSTEMS[1]], [["", fc.SYSTEMS[0][1]], fc.SYSTEMS[1]]):
            with self.subTest(systems=systems), self.assertRaises(ValueError):
                fc.audit(systems=systems, runs=2)
        for pilot, sizes in (({"a": [1.0]}, {"a": 10}), ({"a": [1.0, 2.0]}, {"b": 10}),
                             ({"a": [1.0, math.nan]}, {"a": 10}), ({}, {}),
                             ({"a": [1.0, 2.0]}, {"a": True}), ({"a": "12"}, {"a": 10}),
                             ([1.0, 2.0], {"a": 10}),
                             ({1: [98.0, 98.1], "a": [98.0, 98.1]}, {1: 10, "a": 10})):
            with self.subTest(pilot=pilot), self.assertRaises(ValueError):
                fc.calibrate_floor(pilot, sizes)
        with self.assertRaises(ValueError):
            fc.sampling_error(101.0, 10)
        gen = fc.calibrate_floor({"a": (x for x in [98.0, 98.5, 97.5])}, {"a": 1000})
        self.assertAlmostEqual(gen["floor"], 0.5, places=12)

    def test_inputs_not_mutated_and_outputs_isolated(self):
        spec = copy.deepcopy(list(fc.SPEC))
        systems = [(n, dict(v)) for n, v in fc.SYSTEMS]
        snap_spec, snap_sys = copy.deepcopy(spec), copy.deepcopy(systems)
        first = fc.audit(spec, systems, 20, 5)
        self.assertEqual((spec, systems), (snap_spec, snap_sys))
        expected = copy.deepcopy(first)
        spec[0]["test_sizes"]["contracts"] = 1
        systems[0][1]["document_triage"] = 10.0
        self.assertEqual(first, expected)
        first["frozen_rubric"][0]["metrics"][0]["floor"] = 99.0
        first["calibration"]["document_triage"]["per_setting"].clear()
        first["policies"]["calibrated"]["mean_score"]["orion"] = -1
        self.assertEqual(fc.audit(snap_spec, snap_sys, 20, 5), expected)
        self.assertEqual(fc.SPEC[0]["test_sizes"]["contracts"], 1500)

    def test_determinism_and_seed_sensitivity(self):
        again = fc.run()
        self.assertEqual(again, self.report)
        other = fc.run(seed=1)
        self.assertNotEqual(other["metrics"]["calibrated_floor"], self.metrics["calibrated_floor"])
        self.assertGreater(other["metrics"]["frontier_volatility_reduction_vs_epsilon"], 3)


class HelpersTest(unittest.TestCase):
    def test_kendall_tau_and_percentile(self):
        self.assertEqual(kendall_tau_scores({"a": 3, "b": 2, "c": 1}, ["a", "b", "c"]), 1.0)
        self.assertEqual(kendall_tau_scores({"a": 1, "b": 2, "c": 3}, ["a", "b", "c"]), -1.0)
        self.assertAlmostEqual(kendall_tau_scores({"a": 3, "b": 4, "c": 2, "d": 1},
                                                  ["a", "b", "c", "d"]), 4 / 6)
        self.assertEqual(kendall_tau_scores({"a": 1, "b": 1}, ["a", "b"]), 0.0)
        self.assertEqual(kendall_tau_scores({"z": 1, "a": 1}, ["z", "a"]), 0.0)
        for mapping, order in (({"a": 1}, ["a"]), ({"a": 1, "b": 2}, ["a", "c"]),
                               ({"a": math.nan, "b": 1.0}, ["a", "b"]),
                               ({"a": math.inf, "b": 1.0}, ["a", "b"]),
                               ({"a": True, "b": 1.0}, ["a", "b"]),
                               ([("a", 1), ("b", 2)], ["a", "b"]),
                               ({"a": 1, "b": 2}, [["x"], ["y"]])):
            with self.subTest(order=order), self.assertRaises(ValueError):
                kendall_tau_scores(mapping, order)
        self.assertEqual(percentile([1, 2, 3, 4], 50), 2)
        self.assertEqual(percentile((x for x in [1, 2, 3, 4]), 95), 4)
        for seq, q in (([], 50), ([1, 2, 3], 0), ([1, 2, 3], -5), ([1, 2, 3], 101),
                       ([1, 2, 3], math.nan), ([1, 2, 3], True)):
            with self.subTest(q=q), self.assertRaises(ValueError):
                percentile(seq, q)
        with self.assertRaises(ValueError):
            materialize(5, "x")


class CommandLineTest(unittest.TestCase):
    def test_use_cases_json_and_hashseed_invariance(self):
        a, b = cli("-m", "use_cases", "--json", hashseed="1"), cli("-m", "use_cases", "--json",
                                                                   hashseed="42")
        self.assertEqual((a.returncode, b.returncode), (0, 0), a.stderr + b.stderr)
        self.assertEqual(a.stdout, b.stdout)
        data = json.loads(a.stdout)
        self.assertEqual([c["slug"] for c in data["use_cases"]],
                         ["leaderboard_intake", "floor_calibration"])
        self.assertEqual(data, json.loads(json.dumps(run_all())))

    def test_use_cases_text_is_ascii_and_seed_validated(self):
        out = cli("-m", "use_cases")
        self.assertEqual(out.returncode, 0, out.stderr)
        out.stdout.encode("cp437")
        out.stdout.encode("ascii")
        self.assertIn("gaming_paid_off: full_evaluation=0", out.stdout)
        for bad in ("-1", "x", "9223372036854775808"):
            res = cli("-m", "use_cases", "--seed", bad)
            self.assertEqual(res.returncode, 2, bad)
            self.assertNotIn("Traceback", res.stderr)
        seeded = json.loads(cli("-m", "use_cases", "--json", "--seed", "7").stdout)
        self.assertEqual([c["seed"] for c in seeded["use_cases"]], [7, 7])


class BenchmarkHarnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = bench.run(runs=2)

    def test_schema_and_timings(self):
        entries = self.report["benchmarks"]
        self.assertEqual([e["slug"] for e in entries], ["leaderboard_intake", "floor_calibration"])
        for e in entries:
            for block in (e, e["baseline"]):
                for k in ("mean_ms", "p50_ms", "p95_ms", "ops_per_sec", "peak_memory_kb"):
                    self.assertTrue(math.isfinite(block[k]) and block[k] > 0, (e["slug"], k))
                self.assertGreaterEqual(block["p95_ms"], block["p50_ms"])
                self.assertEqual(block["runs"], 2)
        self.assertEqual([s["submissions"] for s in entries[0]["scaling"]], [14, 50, 194])
        for row in entries[0]["scaling"]:
            self.assertTrue(math.isfinite(row["baseline_mean_ms"]) and row["baseline_mean_ms"] > 0)
        self.assertEqual([s["scored_files"] for s in entries[1]["scaling"]], [300, 1200, 4800])

    def test_quality_metrics_match_use_cases(self):
        li_q, fc_q = (e["quality_metrics"] for e in self.report["benchmarks"])
        m = li.run()["metrics"]
        for k, v in li_q.items():
            self.assertEqual(v, m[k], k)
        fm = fc.run()["metrics"]
        for k in ("calibrated_floor", "frontier_rerun_sd", "frontier_spread", "min_adjacent_snr",
                  "adjacent_flip_rate"):
            self.assertEqual(fc_q[k], fm[k], k)
        self.assertEqual(bench.run(runs=1)["benchmarks"][1]["quality_metrics"], fc_q)

    def test_measure_and_replicate(self):
        calls = []
        stats, out = bench._measure(lambda: calls.append(1) or len(calls), 4)
        self.assertEqual(len(calls), 6)  # warm-up + 4 timed + 1 memory pass
        self.assertEqual(out, 5)
        self.assertEqual(stats["runs"], 4)
        # _measure must restore tracemalloc when the caller already enabled it.
        tracemalloc.start()
        try:
            bench._measure(lambda: [0] * 10, 2)
            self.assertTrue(tracemalloc.is_tracing())
        finally:
            tracemalloc.stop()
        subs = [small_sub("ref"), small_sub("x")]
        batch = bench._replicate(subs, 3, ("ref",))
        self.assertEqual([s["method"] for s in batch], ["ref", "x", "x-copy1", "x-copy2"])
        batch[2]["results"][0]["settings"][0]["values"]["acc"] = 1
        self.assertEqual(subs[1]["results"][0]["settings"][0]["values"]["acc"], 90)

    def test_invalid_arguments(self):
        for runs in (0, 1001, True, 2.0):
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                bench.run(runs=runs)
        with self.assertRaises(ValueError):
            bench.run(runs=1, seed=-1)

    def test_cli(self):
        out = cli("-m", "benchmarks.bench_use_cases", "--json", "--runs", "2", "--seed", "3")
        self.assertEqual(out.returncode, 0, out.stderr)
        data = json.loads(out.stdout)
        self.assertEqual(len(data["benchmarks"]), 2)
        self.assertEqual(cli("-m", "benchmarks.bench_use_cases", "--runs", "0").returncode, 2)
        text = cli("-m", "benchmarks.bench_use_cases", "--runs", "1")
        self.assertEqual(text.returncode, 0, text.stderr)
        text.stdout.encode("ascii")
        self.assertIn("scaling:", text.stdout)
        self.assertIn("calibration:", text.stdout)


if __name__ == "__main__":
    unittest.main()
