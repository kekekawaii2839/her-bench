"""Aggregation regression against stored per-task results.

HERBENCH_SCORE_FIXTURE points to a JSON file {"runs": [...], "expected": {...}} with, per run: split, builder, version,
paper, type, status, raw_quality, zeroed_missing_deliverable, final_quality; and per "<split>/<builder>/<version>" the
expected module and overall scores under the reporting rule. Skipped if unset.
"""
import json
import os
import unittest
from collections import defaultdict

from her_bench.evaluation import aggregate_version

MODS = {"LIT": "LIT", "IDEA": "IDEA", "EXP": "EXP", "WRITE_CONTENT": "WC", "WRITE_EVIDENCE": "WE"}


@unittest.skipUnless(os.environ.get("HERBENCH_SCORE_FIXTURE"), "HERBENCH_SCORE_FIXTURE not set")
class AggregateRegression(unittest.TestCase):
    def test_reporting_rule_matches_stored_aggregates(self):
        data = json.load(open(os.environ["HERBENCH_SCORE_FIXTURE"], encoding="utf8"))
        groups = defaultdict(list)
        for r in data["runs"]:
            groups["%s/%s/%s" % (r["split"], r["builder"], r["version"])].append(r)
        checked = 0
        for name, runs in groups.items():
            exp = data["expected"][name]
            if exp.get("Overall") is None:
                continue
            tasks, records = [], {}
            for r in runs:
                key = "%s__%s" % (r["paper"], r["type"])
                tasks.append({"key": key, "task_id": key, "paper_id": r["paper"], "task_type": r["type"]})
                if r["raw_quality"] is None:
                    records[key] = {"key": key, "status": "excluded", "no_score_category": "judge_no_score"}
                else:
                    records[key] = {"key": key, "status": "scored", "quality": r["raw_quality"],
                                    "missing_deliverable": "absent" if r["zeroed_missing_deliverable"] else False}
            agg = aggregate_version(tasks, records, missing_deliverable_zero=True)["aggregate"]
            ts = agg["task_type_scores"]
            for typ, m in MODS.items():
                self.assertAlmostEqual(ts[typ], exp[m], places=9, msg="%s %s" % (name, m))
            self.assertAlmostEqual(agg["total_quality"], exp["Overall"], places=9, msg=name)
            checked += 1
        self.assertGreater(checked, 50)


class BuildEvolveIndex(unittest.TestCase):
    def test_formula(self):
        from her_bench.evolution import build_evolve_index
        self.assertEqual(build_evolve_index(0.0, 0.0), 0)
        self.assertEqual(build_evolve_index(2.0, 3.0), 50)
        self.assertEqual(build_evolve_index(2.0, 1.0), 0)
        self.assertEqual(build_evolve_index(4.0, 4.0), 100)


if __name__ == "__main__":
    unittest.main()
