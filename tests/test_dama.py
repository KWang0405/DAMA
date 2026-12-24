import json
import unittest
from pathlib import Path
from unittest.mock import patch

from src.ca_client import _validate_and_trim, regime_from_zeta2
from summarize import read_rows


class CoordinationTests(unittest.TestCase):
    def test_regime_boundaries(self):
        self.assertEqual([regime_from_zeta2(x) for x in (.39, .4, .6, .61)],
                         ["down_rec", "bal", "bal", "up_prev"])

    def test_precedence_and_active_ids(self):
        proposal = dict(regime="bal", excluded=["a"], priority_set=["a", "b", "gone"],
                        negotiation_set=["a", "b", "c"])
        ok, _, out = _validate_and_trim(proposal, set("abcde"), .5)
        self.assertTrue(ok)
        self.assertEqual([out[key] for key in ("excluded", "priority_set", "negotiation_set")],
                         [["a"], ["b"], ["c"]])

    def test_exclusion_cap(self):
        ok, _, out = _validate_and_trim(dict(regime="bal", excluded=list("abc")), set("abcde"), .5)
        self.assertTrue(ok)
        self.assertEqual(out["excluded"], ["a"])

    def test_inconsistent_regime(self):
        self.assertFalse(_validate_and_trim(dict(regime="bal"), {"a"}, .9)[0])

    def test_paired_archive(self):
        rows = list(read_rows(Path("benchmarks/scenario_III.csv")))
        self.assertEqual(len(rows), 60)
        for method in {row["method"] for row in rows}:
            seeds = sorted(int(row["seed"]) for row in rows if row["method"] == method)
            self.assertEqual(seeds, [11, 17, 23, 29, 31, 37, 41, 43, 47, 53])


class SimulationTests(unittest.TestCase):
    @patch("openai.resources.chat.completions.Completions.create")
    def test_sumo_with_mock_model(self, create):
        from reproduce_table2 import HERE, METHODS, run_one
        create.return_value.choices = [unittest.mock.Mock()]
        create.return_value.choices[0].message.content = json.dumps({
            "regime": "bal", "density_regime": "free_flow", "queue_dynamics": "balanced",
            "recommended_zeta2": .5, "excluded": [], "priority_set": [], "negotiation_set": [],
            "reasoning": "fixture", "rho_SA": {"verdict": "supported"}, "rho_CA": {"verdict": "partial"},
            "actions": {}, "revisions": {}, "bonuses": {},
        })
        with patch.dict("os.environ", {"OPENAI_API_KEY": "offline-test"}):
            for method in ["demo", *METHODS]:
                with self.subTest(method=method):
                    create.reset_mock()
                    row = run_one(method, "III", 11, 35, 15, HERE, tag_prefix="test")
                    if method in ("demo", "nlc"):
                        create.assert_not_called()
                    else:
                        self.assertTrue(create.called)
                    self.assertEqual(row["n_reflect_fallback"] + row["n_ca_fallback"], 0)
                    if method == "dama_on_sumo":
                        self.assertGreater(row["memory_size"], 0)
                    if method in ("demo", "dama_on_sumo"):
                        self.assertGreater(row["n_ca_calls"], 0)
                        self.assertGreater(row["n_sa_calls"], 0)
                        self.assertEqual(row["n_ca_fallback"] + row["n_sa_fallback"], 0)
