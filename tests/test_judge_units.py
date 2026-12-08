"""Unit tests of the judge's deterministic controller code (no model calls)."""
import io
import json
import tempfile
import unittest
from pathlib import Path

from her_bench import controller_rules, judge, judge_mcp, symbol_check
from her_bench.io import ProtocolError
from her_bench.judging import evidence_record
from her_bench.scoring import validate_grade

WC_DIMS = {"fidelity": 4, "completeness": 3, "comprehensibility": 3, "traceability": 4}
EXP_DIMS = {"test_validity": 3, "rigor": 2, "execution_credibility": 3, "conclusion_credibility": 3, "resource_reasonableness": 2}


def scored(task_type, dims):
    return {"status": "scored", "dimension_scores": dict(dims),
            "quality": validate_grade(task_type, {"status": "scored", "dimension_scores": dims})}


def checks(missing=(), schema_failed=False):
    return {"results": [{"id": "files", "passed": not missing, "detail": {"missing": list(missing)}},
                        {"id": "schema", "passed": not schema_failed, "detail": "invalid"}], "hard_failed": []}


SPEC = [{"id": "files", "type": "exists", "files": ["out/report.md", "out/map.json"], "any_of": []}]


class Paging(unittest.TestCase):
    def test_tail_merge_extends_only_full_pages(self):
        rec = evidence_record("x", "submission", "a" * 13000)
        s = judge_mcp.judge_session([rec], 600000)
        page = s.read_chars("x")
        self.assertEqual((page["end_char"], page["next_char"]), (13000, None))
        targeted = s.read_chars("x", max_chars=5000)
        self.assertEqual(targeted["end_char"], 5000)
        long = judge_mcp.judge_session([evidence_record("y", "submission", "b" * 15000)], 600000).read_chars("y")
        self.assertEqual(long["end_char"], 12000)

    def test_default_session_keeps_6000_pages(self):
        from her_bench.judging import EvidenceSession
        s = EvidenceSession([evidence_record("x", "submission", "a" * 7000)])
        self.assertEqual(s.read_chars("x")["end_char"], 6000)
        with self.assertRaises(ProtocolError):
            s.read_chars("x", max_chars=7000)


class Server(unittest.TestCase):
    def manifest(self, tmp, listed=None):
        recs = [evidence_record("task", "task", "the task text " * 10), evidence_record("other", "reference", "hidden needle here",
                                                                                         visibility="private")]
        return {"records": recs, "state_path": str(Path(tmp) / "state.json"), "max_tool_calls": 5, "max_text_chars": 1000,
                "container": None, "allowed_tools": list(judge_mcp.TOOL_NAMES), "listed_evidence_ids": listed}

    def test_short_refs_inventory_listing_and_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            tools = judge_mcp.EvidenceTools(self.manifest(tmp, listed=["task"]))
            first = json.loads(tools.call("evidence_read", {"evidence_id": "task"})["content"][0]["text"])
            again = json.loads(tools.call("evidence_read", {"evidence_id": "task"})["content"][0]["text"])
            other = json.loads(tools.call("evidence_read", {"evidence_id": "other"})["content"][0]["text"])
            self.assertEqual((first["ref"], again["ref"], other["ref"]), ("R1", "R1", "R2"))
            inv = json.loads(tools.call("evidence_inventory", {})["content"][0]["text"])
            self.assertEqual([x["evidence_id"] for x in inv], ["task"])
            hits = json.loads(tools.call("evidence_search", {"query": "needle"})["content"][0]["text"])
            self.assertEqual(hits["hits"][0]["evidence_id"], "other")
            self.assertNotIn("receipt_id", hits)
            with self.assertRaises(ProtocolError):
                tools.call("evidence_read", {"evidence_id": "task"})  # call cap reached
            mapping = judge.ref_map(tools.session.events)
            self.assertEqual(mapping["R1"], first["receipt_id"])
            self.assertEqual(judge.translate_refs({"a": {"refs": ["R2", "x"]}}, mapping), {"a": {"refs": [other["receipt_id"], "x"]}})

    def test_serve_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            reqs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize"}, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "evidence_read", "arguments": {"evidence_id": "nope"}}}]
            out = io.BytesIO()
            judge_mcp.serve(self.manifest(tmp), io.BytesIO("".join(json.dumps(r) + "\n" for r in reqs).encode()), out)
            rows = [json.loads(x) for x in out.getvalue().decode().splitlines()]
            self.assertEqual(len(rows[1]["result"]["tools"]), 3)
            self.assertTrue(rows[2]["result"]["isError"])


class ControllerRules(unittest.TestCase):
    def artifacts(self, report="word " * 50):
        d = Path(tempfile.mkdtemp())
        (d / "out").mkdir()
        (d / "out/report.md").write_text(report, encoding="utf8")
        (d / "out/map.json").write_text('{"claims": [1]}', encoding="utf8")
        return d

    def test_write_content_caps(self):
        r = judge.apply_controller_rules(scored("WRITE_CONTENT", WC_DIMS), "WRITE_CONTENT", checks(["out/map.json"]), self.artifacts(), SPEC)
        self.assertEqual(r["dimension_scores"], {"fidelity": 4, "completeness": 1, "comprehensibility": 3, "traceability": 1})
        self.assertEqual(r["uncapped_dimension_scores"], WC_DIMS)
        r = judge.apply_controller_rules(scored("WRITE_CONTENT", WC_DIMS), "WRITE_CONTENT", checks(["out/report.md"]), self.artifacts(), SPEC)
        self.assertEqual(set(r["dimension_scores"].values()), {0})
        r = judge.apply_controller_rules(scored("WRITE_CONTENT", WC_DIMS), "WRITE_CONTENT", checks(schema_failed=True), self.artifacts(), SPEC)
        self.assertEqual(r["dimension_scores"]["traceability"], 2)

    def test_placeholder_counts_as_missing(self):
        r = judge.apply_controller_rules(scored("WRITE_CONTENT", WC_DIMS), "WRITE_CONTENT", checks(), self.artifacts("TODO"), SPEC)
        self.assertEqual(set(r["dimension_scores"].values()), {0})
        self.assertEqual(r["controller_caps"]["missing_reason"], {"out/report.md": "placeholder:trivial_text"})

    def test_exp_zero_rule(self):
        r = judge.apply_controller_rules(scored("EXP", EXP_DIMS), "EXP", checks(["out/report.md"]), self.artifacts(), SPEC)
        self.assertEqual(r["quality"], 0)
        r = judge.apply_controller_rules(scored("EXP", EXP_DIMS), "EXP", checks(), self.artifacts(), SPEC)
        self.assertNotIn("controller_caps", r)

    def test_non_score_on_harness_failure_is_rejudged(self):
        out = controller_rules.reject_non_score({"status": "infrastructure_failure"})
        self.assertEqual(out["status"], "judge_attempt_failed")
        self.assertEqual(controller_rules.reject_non_score({"status": "scored"})["status"], "scored")

    def test_classify_file(self):
        d = Path(tempfile.mkdtemp())
        for name, data, want in (("a.csv", "h\n", "empty_table"), ("b.json", '{"x": ""}', "empty_json"),
                                 ("c.md", "results pending, see later work", "declared_placeholder"), ("d.png", "", "empty_file"),
                                 ("e.md", "a complete paragraph " * 20, None)):
            (d / name).write_text(data, encoding="utf8")
            self.assertEqual(controller_rules.classify_file(d / name)[0], want, name)


class Gates(unittest.TestCase):
    def session_and_records(self):
        recs = [evidence_record("task", "task", "t" * 100), evidence_record("submission", "submission", "s" * 20000),
                evidence_record("reference-1", "reference", "r" * 50, visibility="private")]
        return recs, judge_mcp.judge_session(recs, 600000)

    def test_required_reads_and_targeted_support(self):
        recs, s = self.session_and_records()
        a = s.read_chars("task")["receipt_id"]
        s.read_chars("reference-1")
        s.read_chars("submission")
        s.read_chars("submission", start_char=12000)
        judgment = {"dimensions": {"fidelity": {"score": 3, "refs": [a]}, "completeness": {"score": 4, "refs": []}},
                    "checks": [], "serious_issues": [{"affected_dimensions": ["completeness"]}]}
        g = judge.gates("WRITE_CONTENT", recs, s, judgment, SPEC)
        self.assertTrue(g["G1_required_complete_reads"]["passed"])
        self.assertEqual(g["G2_targeted_support"]["dimensions_3_or_4_without_targeted_receipt"], ["completeness"])
        self.assertFalse(g["G5_consistency"]["passed"])

    def test_notation_gates(self):
        recs, s = self.session_and_records()
        sym = {"files": {"a.md": {"candidate_undefined": [{"symbol": "x"}], "candidate_undefined_count": 1,
                                  "candidate_used_before_definition": [], "style_clashes": [{"letter": "A"}]}}}
        recs.append(evidence_record(judge.SYMBOL_CHECK_ID, "program_check", json.dumps(sym)))
        bad = judge.gates("WRITE_CONTENT", recs, s, {"dimensions": {}, "checks": [], "serious_issues": []}, SPEC)
        self.assertFalse(bad["G3_notation_check"]["passed"])
        good = judge.gates("WRITE_CONTENT", recs, s, {"dimensions": {}, "checks": [{"check_id": "notation-c1-r1"}], "serious_issues": []}, SPEC)
        self.assertTrue(good["G3_notation_check"]["passed"] and good["G6_notation_count"]["passed"])

    def test_no_results_cap_superseded_by_zero_rule(self):
        recs, s = self.session_and_records()
        recs.append(evidence_record("controller-output-checks", "program_check", json.dumps(checks(["out/report.md", "out/map.json"]))))
        judgment = {"dimensions": {"rigor": {"score": 3, "refs": []}}, "checks": [], "serious_issues": []}
        g4 = judge.gates("EXP", recs, s, judgment, SPEC)["G4_no_results_cap"]
        self.assertTrue(g4["no_results"])
        self.assertTrue(g4["passed"])
        self.assertEqual(g4["superseded_by"], judge.EXP_ZERO_RULE)


class Prompt(unittest.TestCase):
    def test_rules_and_required_reads(self):
        recs = [evidence_record("task", "task", "x"), evidence_record("submission", "submission", "y")]
        text = judge.make_prompt("t1", "LIT", recs, None, [])
        self.assertIn("26. Feedback refs (LIT).", text)
        self.assertIn("Required complete reads for this task: task, submission.", text)
        self.assertNotIn("HF. Harness-caused failure", text)
        hf = recs + [judge.harness_failure_record("deadline")]
        text = judge.make_prompt("t1", "IDEA", hf, None, [])
        self.assertIn(controller_rules.RULE_HF + "\n{\"task_id\"", text)
        self.assertIn(controller_rules.HARNESS_FAILURE_RECORD_ID + ".", text)
        self.assertNotIn("26. Feedback refs", text)


class SymbolCheck(unittest.TestCase):
    def test_candidates(self):
        filler = " The model is trained on the full data set for many epochs." * 3
        r = symbol_check.check_text("We use $\\alpha$ often." + filler + " Let $\\beta$ denote the rate." + filler + " $\\alpha + \\beta$.")
        names = [x["symbol"] for x in r["candidate_undefined"]]
        self.assertIn("alpha", names)
        self.assertNotIn("beta", names)


if __name__ == "__main__":
    unittest.main()
