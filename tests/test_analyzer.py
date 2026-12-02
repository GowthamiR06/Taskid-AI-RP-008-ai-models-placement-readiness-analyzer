"""Unit tests - run with:  python -m unittest discover -s tests -v"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from placement_analyzer import PlacementReadinessAnalyzer, StudentNotFound, reports
from placement_analyzer.config import WEIGHTS
from placement_analyzer.data import generate_students
from placement_analyzer.scoring import categorize, readiness_score

STRONG = dict(age=22, cgpa=9.5, attendance=100, internships=3, projects=6, certifications=4,
              coding_skills="Advanced", soft_skills="High", communication_score=100,
              aptitude_score=100, domain_knowledge="Expert")
WEAK = dict(age=22, cgpa=5.0, attendance=60, internships=0, projects=0, certifications=0,
            coding_skills="Beginner", soft_skills="Low", communication_score=40,
            aptitude_score=40, domain_knowledge="Basic")


class TestScoring(unittest.TestCase):
    def test_weights_sum_to_one(self):
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0)

    def test_score_bounds_and_order(self):
        self.assertGreater(readiness_score(STRONG), readiness_score(WEAK))
        for p in (STRONG, WEAK):
            self.assertTrue(0 <= readiness_score(p) <= 10)

    def test_categories(self):
        self.assertEqual([categorize(x) for x in (3, 5, 7, 9)], ["Low", "Average", "Good", "Excellent"])


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.an = PlacementReadinessAnalyzer(Path(cls.tmp.name) / "students.csv")
        cls.an.load_data()
        cls.an.train_model(tune=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_data(self):
        df = generate_students(50)
        self.assertEqual(len(df), 50)
        self.assertEqual(len(self.an.data), 300)
        self.assertFalse(self.an.data.isna().any().any())

    def test_model_is_better_than_chance(self):
        self.assertGreater(self.an.metrics["accuracy"], 0.6)
        self.assertGreater(self.an.metrics["roc_auc"], 0.7)

    def test_analyze_student(self):
        r = self.an.analyze_student("s001")
        for key in ("readiness_score", "placement_probability", "skill_gaps",
                    "company_readiness", "recommendations", "comparison"):
            self.assertIn(key, r)
        self.assertTrue(0 <= r["placement_probability"] <= 100)

    def test_unknown_student(self):
        with self.assertRaises(StudentNotFound):
            self.an.analyze_student("S9999")

    def test_strong_vs_weak(self):
        s, w = self.an.analyze_profile(STRONG), self.an.analyze_profile(WEAK)
        self.assertGreater(s["placement_probability"], w["placement_probability"])
        self.assertEqual(s["readiness_category"], "Excellent")
        self.assertGreater(len(w["recommendations"]), len(s["recommendations"]))
        self.assertTrue(w["skill_gaps"])

    def test_validation(self):
        bad = dict(STRONG, cgpa=12)
        with self.assertRaises(ValueError):
            self.an.parse_profile(bad)
        with self.assertRaises(ValueError):
            self.an.parse_profile(dict(STRONG, coding_skills="Wizard"))
        self.assertEqual(self.an.parse_profile(STRONG)["cgpa"], 9.5)

    def test_reports_and_exports(self):
        r = self.an.analyze_student("S002")
        self.assertIn("RECOMMENDATIONS", reports.student_report(r))
        self.assertIn("BATCH", reports.batch_report(self.an.batch_analysis(), self.an.metrics))
        with tempfile.TemporaryDirectory() as d:
            files = reports.export_student(r, d)
            self.assertTrue(files["txt"].exists() and files["json"].exists())


if __name__ == "__main__":
    unittest.main()
