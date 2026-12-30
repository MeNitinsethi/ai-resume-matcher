import unittest

from src.matcher import extract_skills, match, tfidf_cosine, SAMPLE_JD, SAMPLE_RESUME


class TestMatcher(unittest.TestCase):
    def test_alias_extraction(self):
        skills = extract_skills("Built ML models and LLM apps with sklearn.")
        self.assertIn("machine learning", skills)
        self.assertIn("generative ai", skills)
        self.assertIn("scikit-learn", skills)

    def test_no_false_positive_substring(self):
        # "javascript" must not count as "java".
        skills = extract_skills("Frontend developer using JavaScript and React.")
        self.assertIn("javascript", skills)
        self.assertNotIn("java", skills)

    def test_perfect_match_scores_high(self):
        text = "Python, SQL, machine learning and Docker engineer."
        report = match(text, text)
        self.assertEqual(report.skill_coverage, 1.0)
        self.assertGreaterEqual(report.score, 90)
        self.assertEqual(report.missing_skills, [])

    def test_missing_skills_are_reported(self):
        report = match(SAMPLE_RESUME, SAMPLE_JD)
        self.assertIn("kubernetes", report.missing_skills)
        self.assertIn("python", report.matched_skills)
        self.assertIn("Missing skills:", report.to_text())

    def test_score_stays_in_bounds(self):
        report = match("Cooking and gardening enthusiast.",
                       "Need Python, Kubernetes and PyTorch.")
        self.assertGreaterEqual(report.score, 0)
        self.assertLessEqual(report.score, 100)
        self.assertEqual(report.matched_skills, [])

    def test_cosine_of_identical_text_is_one(self):
        self.assertAlmostEqual(tfidf_cosine("python data", "python data"), 1.0)

    def test_empty_inputs_do_not_crash(self):
        report = match("", "")
        self.assertEqual(report.score, 0.0)
        self.assertEqual(extract_skills(""), set())


if __name__ == "__main__":
    unittest.main()
