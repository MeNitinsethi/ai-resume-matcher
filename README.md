# AI Resume Matcher

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeNitinsethi/ai-resume-matcher/blob/main/notebook.ipynb)

Paste a resume and a job description (JD); get a transparent match score,
the skills that match, the skills that are missing, and a plain-English
recommendation. Runs fully offline, so a resume never leaves the machine.

> Related project: this matcher complements the existing
> **ai-resume-analyzer** repo — that one analyses a single resume, this one
> scores a resume *against a specific JD* and reports the gap.

## The story, in plain words

**Why this is used.** Recruiters and applicant-tracking systems filter
resumes by keywords before a human ever reads them. A strong candidate can
be rejected simply because the resume says "ML" while the JD says "machine
learning", or because one required skill is missing. This tool shows the
gap *before* you apply, so you can fix wording honestly or decide the role
is not the right target.

**Where else it is usable.** Career coaches screening client resumes, HR
teams shortlisting fairly and consistently, students checking which skills
to learn next, and anyone tailoring a CV per application.

**How Nitin can explain he worked on it.** "I combined two signals instead
of one magic number. First, alias-aware skill extraction: a curated lexicon
maps 'ML', 'sklearn' and 'LLMs' to canonical skills, with word-boundary
matching so 'JavaScript' never counts as 'Java'. Second, TF-IDF cosine
similarity over the full texts, which captures how closely the resume
language mirrors the JD. Skills carry 70% of the score because that is the
hiring signal; wording carries 30%. The output is a gap report a candidate
can act on — matched, missing and extra skills — not just a percentage."

## Architecture

```
resume text --+-> skill extraction (lexicon + aliases) --+
              |                                            +-> coverage
JD text ------+-> skill extraction -----------------------+   + TF-IDF cosine
              +-> TF-IDF vectors -------------------------->  -> score + gap report
```

- `src/matcher.py` — skill lexicon, `extract_skills`, `tfidf_cosine`,
  `match` returning a `MatchReport`, sample resume/JD and demo.
- `tests/test_matcher.py` — 7 tests (aliases, false positives, bounds,
  empty inputs).
- `notebook.ipynb` — guided walkthrough with a score breakdown chart.

## Run it

```bash
pip install -r requirements.txt   # numpy only
python3 -m src.matcher            # demo gap report
python3 -m unittest discover -s tests -v
```

```python
from src.matcher import match
print(match(resume_text, jd_text).to_text())
```

## Honest limits

The lexicon covers common data/AI and software skills; extend
`SKILL_LEXICON` for other fields. A keyword score cannot judge depth of
experience — it tells you whether the resume *says* the right things, which
is the first gate, not the whole interview.

## Inspiration credit

Project idea inspired by the "30 AI Projects" list by Instagram
[@jaggs.hq](https://www.instagram.com/jaggs.hq), credited as a reference
only. All code here is original, written for Unwrapping AI.
