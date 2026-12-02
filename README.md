# 📊 AI Placement Readiness Analyzer

**Task ID:** AI-RP-008 · **Domain:** Resume & Placement Solutions · **Programme:** Free Online AI & Data Science Internship – Data Alcott Systems
**Task link:** https://www.freeinternships.in/ai-data-science-internship/ai-data-science-internship-placement-readiness-analyzer-ai-rp-008.php

An intelligent assessment system that evaluates how ready a student is for campus placements using
**multi-dimensional scoring, a Random Forest ML model, skill-gap analytics and a recommendation engine**.
No database is needed – data lives in a CSV file.

## ✨ Features

| Core | Bonus |
|---|---|
| Student data processing (300 synthetic records, validation) | Interactive Flask web interface + dashboard |
| Multi-dimensional assessment (10 weighted dimensions) | Company-specific readiness (service / product / data / startup) |
| Readiness score (0-10) + category (Low / Average / Good / Excellent) | Placement probability from the ML model |
| ML prediction – Random Forest + GridSearch tuning | Comparative analysis (rank, percentile, vs batch, vs placed students) |
| Skill-gap analysis vs. successful (placed) students | Export reports (TXT, JSON, CSV) |
| Prioritised, rule-based recommendations | Radar & gap charts, REST endpoint `/api/student/<id>` |

## 🗂 Project structure

```
placement-readiness-analyzer/
├── main.py                      # CLI demo (train, analyse, report, charts)
├── app.py                       # Flask web app
├── placement_analyzer/          # core package
│   ├── config.py                #   weights, labels, company profiles
│   ├── data.py                  #   synthetic data, CSV load, validation
│   ├── scoring.py               #   normalisation, readiness score, categories
│   ├── model.py                 #   Random Forest pipeline + evaluation
│   ├── recommendations.py       #   recommendation rules
│   ├── analyzer.py              #   PlacementReadinessAnalyzer (orchestrator)
│   ├── reports.py               #   text reports + exports
│   └── visuals.py               #   matplotlib charts
├── templates/                   # HTML templates for Flask
├── tests/test_analyzer.py       # unit tests
├── notebooks/demo.ipynb         # Jupyter walkthrough (Anaconda)
├── data/students.csv            # generated dataset
├── reports/                     # generated reports
├── screenshots/                 # charts / screenshots
├── requirements.txt · environment.yml · .gitignore
```

## 🚀 Quick start (Anaconda)

```bash
conda env create -f environment.yml
conda activate placement-analyzer
python main.py              # CLI demo  (add --fast to skip grid search)
python app.py               # web app -> http://127.0.0.1:5000
python -m unittest discover -s tests -v
```
Using pip instead: `python -m venv venv`, activate it, then `pip install -r requirements.txt`.

Full instructions (Anaconda, GitHub, submission): see [`docs/SETUP_AND_GITHUB_GUIDE.md`](docs/SETUP_AND_GITHUB_GUIDE.md).

## 🧮 How the score works

`Readiness = 10 × Σ (weight × normalised dimension)`

| Dimension | Weight | Dimension | Weight |
|---|---|---|---|
| CGPA | 20% | Communication | 10% |
| Internships | 15% | Aptitude | 10% |
| Attendance | 10% | Coding skills | 10% |
| Projects | 10% | Certifications / Soft skills / Domain | 5% each |

Categories: **Low** < 4 · **Average** 4-6 · **Good** 6-8 · **Excellent** ≥ 8.

## 🧠 Machine learning

* Target: `placed` (0/1). Placement is generated **probabilistically** from the readiness score (plus noise), not by a hard cut-off, so the model learns a realistic problem rather than a trivial rule.
* Pipeline: `StandardScaler → RandomForestClassifier`, tuned with `GridSearchCV` (3-fold).
* Metrics: accuracy, ROC-AUC, classification report, confusion matrix, 5-fold CV and comparison with Gradient Boosting and Logistic Regression.
* Typical result: ~73% test accuracy, ROC-AUC ≈ 0.82 (see `docs/PROJECT_REPORT.md`).

## 🖥 Usage examples

```bash
python main.py --student S010     # analyse one student
python main.py --batch --fast     # only batch report
python main.py --new-data         # regenerate dataset
```
```python
from placement_analyzer import PlacementReadinessAnalyzer
an = PlacementReadinessAnalyzer(); an.load_data(); an.train_model()
print(an.analyze_student("S001")["placement_probability"])
```

## 📸 Screenshots
Add your screenshots to `screenshots/` (CLI output, web home, student result, dashboard, company readiness, reports) and reference them here.

## 📜 Notes
Data is synthetic and for learning purposes only. Scores are guidance, not a guarantee of placement.
