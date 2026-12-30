"""AI resume matcher: compare a resume with a job description (JD).

Two signals are combined into one transparent score:
1. Skill coverage - canonical skills (with aliases such as "ML" for
   "machine learning") extracted from both texts.
2. TF-IDF cosine similarity between the full resume and JD wording.

The output is a gap report: matched skills, missing skills, extra skills,
and a plain-English recommendation. Everything runs offline; no resume
ever leaves the machine.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

# Canonical skill -> aliases that should count as the same skill.
SKILL_LEXICON: dict[str, list[str]] = {
    "python": ["python"], "sql": ["sql", "mysql", "postgresql", "postgres"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "neural networks", "neural network"],
    "nlp": ["nlp", "natural language processing"],
    "generative ai": ["generative ai", "genai", "llm", "llms",
                      "large language models"],
    "rag": ["rag", "retrieval augmented generation",
            "retrieval-augmented generation"],
    "tensorflow": ["tensorflow"], "pytorch": ["pytorch"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "pandas": ["pandas"], "numpy": ["numpy"],
    "data analysis": ["data analysis", "data analytics"],
    "statistics": ["statistics", "statistical analysis"],
    "a/b testing": ["a/b testing", "ab testing", "experimentation"],
    "aws": ["aws", "amazon web services"], "gcp": ["gcp", "google cloud"],
    "azure": ["azure"], "docker": ["docker"], "kubernetes": ["kubernetes", "k8s"],
    "spark": ["spark", "pyspark"], "airflow": ["airflow"],
    "excel": ["excel"], "power bi": ["power bi"], "tableau": ["tableau"],
    "java": ["java"], "javascript": ["javascript", "js"],
    "react": ["react"], "git": ["git", "github"],
    "rest api": ["rest api", "rest apis", "api development"],
    "mlops": ["mlops", "model deployment", "ci/cd"],
    "prompt engineering": ["prompt engineering"],
    "leadership": ["leadership", "team management", "mentoring"],
    "stakeholder management": ["stakeholder management", "stakeholders"],
    "communication": ["communication", "presentation skills"],
}

STOPWORDS = {"a", "an", "the", "and", "or", "of", "to", "in", "for", "with",
             "on", "at", "by", "is", "are", "we", "you", "will", "our",
             "your", "as", "be", "this", "that", "experience", "years"}
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#./-]*")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def extract_skills(text: str) -> set[str]:
    """Return canonical skills mentioned in text (alias-aware)."""
    low = " " + re.sub(r"\s+", " ", text.lower()) + " "
    found = set()
    for canonical, aliases in SKILL_LEXICON.items():
        for alias in aliases:
            pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
            if re.search(pattern, low):
                found.add(canonical)
                break
    return found


def tfidf_cosine(text_a: str, text_b: str) -> float:
    """TF-IDF cosine similarity between two documents, in [0, 1]."""
    docs = [Counter(tokenize(text_a)), Counter(tokenize(text_b))]
    vocab = sorted(set(docs[0]) | set(docs[1]))
    if not vocab:
        return 0.0
    idf = np.array([
        math.log(3 / (1 + sum(1 for d in docs if term in d))) + 1.0
        for term in vocab
    ])
    vectors = []
    for doc in docs:
        vec = np.array([doc.get(term, 0) for term in vocab], dtype=float) * idf
        norm = np.linalg.norm(vec)
        vectors.append(vec / norm if norm else vec)
    return float(np.clip(vectors[0] @ vectors[1], 0.0, 1.0))


@dataclass
class MatchReport:
    score: float                 # 0-100 combined score
    skill_coverage: float        # 0-1 share of JD skills present
    text_similarity: float       # 0-1 TF-IDF cosine
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)
    extra_skills: list[str] = field(default_factory=list)
    recommendation: str = ""

    def to_text(self) -> str:
        lines = [
            f"Match score: {self.score:.1f}/100 "
            f"(skill coverage {self.skill_coverage:.0%}, "
            f"text similarity {self.text_similarity:.0%})",
            f"Matched skills: {', '.join(self.matched_skills) or 'none'}",
            f"Missing skills: {', '.join(self.missing_skills) or 'none'}",
            f"Extra skills on resume: {', '.join(self.extra_skills) or 'none'}",
            f"Recommendation: {self.recommendation}",
        ]
        return "\n".join(lines)


def _recommendation(score: float, missing: list[str]) -> str:
    if score >= 75:
        return "Strong match. Apply, and lead with the matched skills."
    if score >= 50:
        gap = ", ".join(missing[:3]) or "the JD wording"
        return f"Reasonable match. Address the gap in {gap} before applying."
    return "Weak match for this JD. Build the missing skills or target a closer role."


def match(resume: str, job_description: str) -> MatchReport:
    """Score a resume against a JD and explain the gap."""
    resume_skills = extract_skills(resume)
    jd_skills = extract_skills(job_description)
    matched = sorted(resume_skills & jd_skills)
    missing = sorted(jd_skills - resume_skills)
    extra = sorted(resume_skills - jd_skills)
    coverage = len(matched) / len(jd_skills) if jd_skills else 0.0
    similarity = tfidf_cosine(resume, job_description)
    # Skills are the hiring signal, so they carry most of the weight.
    score = round(100 * (0.7 * coverage + 0.3 * similarity), 1)
    return MatchReport(score=score, skill_coverage=round(coverage, 3),
                       text_similarity=round(similarity, 3),
                       matched_skills=matched, missing_skills=missing,
                       extra_skills=extra,
                       recommendation=_recommendation(score, missing))


SAMPLE_RESUME = """
AI Manager with 15 years across consulting and industry. Built machine
learning and NLP solutions in Python and SQL, using scikit-learn, pandas
and NumPy. Led stakeholder management and a data analysis team, deployed
models with Docker on GCP, built LLM prototypes, and use strong
communication with senior leadership.
"""
SAMPLE_JD = """
We need a Senior ML Engineer with strong Python, machine learning, deep
learning and PyTorch experience. You will build RAG systems with LLMs,
deploy on Kubernetes, and own MLOps. SQL and
communication skills are essential.
"""


def demo() -> MatchReport:
    report = match(SAMPLE_RESUME, SAMPLE_JD)
    print(report.to_text())
    return report


if __name__ == "__main__":
    demo()
