# Project Report – AI Placement Readiness Analyzer (AI-RP-008)

**Student name / Id:** Gowthami R /DAS014515 **Programme:** Free Online AI & Data Science Internship, Data Alcott Systems

## 1. Objective
Build a system that assesses student placement readiness across academic, experience, technical, soft-skill and certification dimensions; predicts placement using machine learning; identifies skill gaps; and produces actionable recommendations.

## 2. Approach
1. **Data** – 300 synthetic student records (CSV) with 11 input attributes. Validated for duplicates, missing values and out-of-range values.
2. **Assessment** – each attribute is normalised to 0-1 and combined using weights (CGPA 20%, internships 15%, attendance/projects/communication/aptitude/coding 10% each, certifications/soft skills/domain 5% each) into a 0-10 score and a category.
3. **ML model** – Random Forest in a scikit-learn pipeline (StandardScaler + RF), tuned with GridSearchCV. Categorical skills are ordinally encoded (Beginner < Intermediate < Advanced) to preserve order.
4. **Skill-gap analysis** – each dimension of a student is compared with the mean of placed students; gaps above 5 percentage points are ranked.
5. **Recommendations** – prioritised (High/Medium/Low) rules plus a data-driven hint for the biggest gap.
6. **Bonus** – company-specific readiness (4 company types), comparative analysis (rank, percentile), Flask web interface, dashboard, exports.

## 3. Results  *(update with your own run)*
| Metric | Value |
|---|---|
| Records | 300 (≈63% placed) |
| Test accuracy | ≈ 73% |
| ROC-AUC | ≈ 0.82 |
| 5-fold CV accuracy | ≈ 70% |
| Algorithm comparison (CV) | RF 72.7%, Logistic Reg. 72.0%, Gradient Boosting 66.7% |

Most important features: internships, attendance, aptitude, CGPA, projects.

## 4. Design decisions & improvements over the sample code
* CGPA is divided by 10 before weighting (the sample multiplied raw CGPA, saturating the score at 10).
* Placement outcome is probabilistic, avoiding **target leakage** where the model simply re-learns a threshold rule (100% accuracy but meaningless).
* Ordinal encoding replaces `LabelEncoder` (which sorts alphabetically: Advanced < Beginner).
* Input validation, unit tests (10), modular package instead of a single class file.

## 5. Limitations
Synthetic data; features are independent and placement noise is simulated, so real-world accuracy will differ. Weights are expert-assigned and should be calibrated with real placement data.

## 6. Future work
Real datasets, resume parsing, XGBoost / neural networks, SHAP explanations, user accounts, PDF reports.



