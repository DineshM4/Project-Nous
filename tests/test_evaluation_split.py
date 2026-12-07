"""Invariants for the frozen V1 retrieval allocation and its development pilot."""

import json
import unittest
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "eval"
DIMENSIONS = {"retrieval_timing", "retrieval_unit", "evidence_use", "training_requirements"}
PRIOR_PILOTS = {"2112.04426v3", "2310.11511v1", "2403.14403v2"}


class EvaluationSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split = json.loads((DATA / "retrieval_split.json").read_text())
        cls.pilot = json.loads((DATA / "development_pilot.json").read_text())

    def test_v1_freezes_32_tasks_by_whole_paper(self):
        self.assertCountEqual(self.split["dimension_ids"], DIMENSIONS)
        self.assertCountEqual(self.split["development"], PRIOR_PILOTS | {"2511.05385v2"})
        self.assertCountEqual(
            self.split["final"], ["2512.19134v2", "2607.04008v1", "2609.05152v2", "2611.01910v1"]
        )
        # A new revision of the same arXiv paper must never straddle both sets.
        families = [p.split("v")[0] for side in ("development", "final") for p in self.split[side]]
        self.assertEqual(len(set(families)) * len(DIMENSIONS), 32)

    def test_pilot_only_exposes_development_tasks(self):
        task = self.pilot["label_task"]
        self.assertIn(task["paper_version_id"], self.split["development"])
        self.assertIn(task["dimension_id"], DIMENSIONS)

        cells = self.pilot["cells"]
        papers = {c["paper_version_id"] for c in cells}
        self.assertEqual(len(papers), 2)
        self.assertLessEqual(papers, set(self.split["development"]))
        keys = [(c["paper_version_id"], c["dimension_id"]) for c in cells]
        self.assertCountEqual(keys, [(p, d) for p in papers for d in DIMENSIONS])
        for cell in cells:
            self.assertTrue(cell["claim"].strip())
            self.assertTrue(cell["block_ids"])
            for block_id in cell["block_ids"]:
                self.assertRegex(block_id, r"^[a-f0-9]{64}$")

        self.assertTrue(self.pilot["synthesis"])
        for claim in self.pilot["synthesis"]:
            self.assertTrue(claim["claim"].strip())
            refs = claim["cell_refs"]
            self.assertEqual({r["paper_version_id"] for r in refs}, papers)
            for ref in refs:
                self.assertIn((ref["paper_version_id"], ref["dimension_id"]), keys)
